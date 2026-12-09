//! Native Execution-in-the-Loop Code Verifier & Self-Debug Engine (`glm-5.3-flash-verify` & `/v1/code/verify`):
//! 1. Prefills the prompt ONCE + clones exact KV/KDA state in `<0.5ms` to run 2 parallel candidates.
//! 2. Extracts Python/Rust code and executes it inside a strictly resource-limited `/tmp` sandbox
//!    (`timeout` + `prlimit` memory/CPU/fsize caps + cleared environment + RAII temp-dir cleanup).
//! 3. Supports explicit `test_cases` (stdin/stdout with exact + 1e-6 float tolerance), explicit
//!    `test_code` (Python asserts / Rust `#[test]`), OR automatic extraction of public Sample I/O
//!    cases embedded in coding problem statements.
//! 4. If a candidate passes 100%, returns immediately with zero extra LLM turns.
//!    Otherwise feeds the exact compiler error / failing test diff / TLE back into a Live-KV
//!    prefix-cached self-debug repair round (up to `max_rounds`), returning the highest-scoring
//!    verified solution with clean, uncontaminated reasoning.

use crate::deep_think::{compute_think_budget, DeepResult};
use glm5_engine::chat::{
    format_chat_prompt_full, normalize_reasoning_effort, split_reasoning, ChatMessage, Glm5Tokenizer,
};
use glm5_engine::model::SamplingParams;
use glm5_engine::pipeline::{PipelineEngine, SlotLease};
use glm5_engine::vision::PreparedImage;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct IoTestCase {
    pub input: String,
    pub output: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CodeLang {
    Python,
    Rust,
}

impl CodeLang {
    pub fn from_str_opt(s: Option<&str>) -> Option<Self> {
        match s?.trim().to_ascii_lowercase().as_str() {
            "python" | "python3" | "py" => Some(CodeLang::Python),
            "rust" | "rs" => Some(CodeLang::Rust),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CodeLang::Python => "python",
            CodeLang::Rust => "rust",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CaseOutcome {
    pub name: String,
    pub passed: bool,
    pub status: String,
    pub elapsed_ms: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyEval {
    pub lang: CodeLang,
    pub code: String,
    pub compiled: bool,
    pub passed_tests: usize,
    pub total_tests: usize,
    pub all_passed: bool,
    pub summary: String,
    pub cases: Vec<CaseOutcome>,
}

impl VerifyEval {
    /// Composite ranking score: prioritizes 100% pass > passed test count > compiled > non-empty code.
    pub fn rank_score(&self) -> i64 {
        let mut s = 0i64;
        if !self.code.trim().is_empty() {
            s += 10;
        }
        if self.compiled {
            s += 100;
        }
        s += (self.passed_tests as i64) * 1_000;
        if self.all_passed && self.total_tests > 0 {
            s += 100_000;
        }
        s
    }
}

#[derive(Debug, Clone)]
pub struct CodeVerifySpec {
    pub lang: Option<CodeLang>,
    pub io_cases: Vec<IoTestCase>,
    pub test_code: Option<String>,
    pub max_rounds: usize,
    pub timeout_s: f64,
}

impl Default for CodeVerifySpec {
    fn default() -> Self {
        Self {
            lang: None,
            io_cases: Vec::new(),
            test_code: None,
            max_rounds: 3,
            timeout_s: 3.0,
        }
    }
}

pub struct VerifiedSolveResult {
    pub deep: DeepResult,
    pub eval: VerifyEval,
    pub rounds_used: usize,
}

/// RAII temporary sandbox directory (always cleaned up on drop).
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!("{}_{}", prefix, uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).map_err(|e| format!("create sandbox dir {}: {}", dir.display(), e))?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn find_rustc() -> String {
    if let Ok(p) = std::env::var("RUSTC") {
        if Path::new(&p).is_file() {
            return p;
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let cargo_rustc = PathBuf::from(&home).join(".cargo/bin/rustc");
        if cargo_rustc.is_file() {
            return cargo_rustc.display().to_string();
        }
    }
    for cand in ["/usr/bin/rustc", "/usr/local/bin/rustc"] {
        if Path::new(cand).is_file() {
            return cand.to_string();
        }
    }
    "rustc".to_string()
}

fn safe_path_env() -> String {
    let mut parts = vec!["/usr/local/bin".to_string(), "/usr/bin".to_string(), "/bin".to_string()];
    if let Ok(home) = std::env::var("HOME") {
        let cb = format!("{}/.cargo/bin", home);
        if Path::new(&cb).is_dir() {
            parts.insert(0, cb);
        }
    }
    parts.join(":")
}

struct CmdRun {
    exit_code: Option<i32>,
    timed_out: bool,
    stdout: String,
    stderr: String,
    elapsed_ms: u64,
}

/// Run an untrusted command inside a strictly bounded sandbox using `timeout` + `prlimit`.
fn run_sandboxed(
    workdir: &Path,
    program: &str,
    args: &[&str],
    stdin_data: Option<&str>,
    timeout_s: f64,
    mem_limit_bytes: u64,
    extra_env: &[(&str, String)],
) -> Result<CmdRun, String> {
    let t0 = Instant::now();
    let timeout_str = format!("{:.2}s", timeout_s.clamp(0.5, 30.0));
    let cpu_sec = (timeout_s.ceil() as u64).clamp(1, 30) + 1;
    let as_arg = format!("--as={}", mem_limit_bytes);
    let cpu_arg = format!("--cpu={}", cpu_sec);
    let fsize_arg = "--fsize=33554432"; // 32 MiB max file write

    let has_timeout = Path::new("/usr/bin/timeout").is_file();
    let has_prlimit = Path::new("/usr/bin/prlimit").is_file();

    let mut cmd = if has_timeout && has_prlimit {
        let mut c = Command::new("/usr/bin/timeout");
        c.args(["--kill-after=0.5s", &timeout_str, "/usr/bin/prlimit", &as_arg, &cpu_arg, fsize_arg, "--", program]);
        c.args(args);
        c
    } else if has_timeout {
        let mut c = Command::new("/usr/bin/timeout");
        c.args(["--kill-after=0.5s", &timeout_str, program]);
        c.args(args);
        c
    } else {
        let mut c = Command::new(program);
        c.args(args);
        c
    };

    cmd.current_dir(workdir)
        .env_clear()
        .env("PATH", safe_path_env())
        .env("HOME", workdir)
        .env("TMPDIR", workdir)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONHASHSEED", "0");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.stdin(if stdin_data.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| format!("spawn {}: {}", program, e))?;
    if let Some(input) = stdin_data {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(input.as_bytes());
        }
    }
    let output = child.wait_with_output().map_err(|e| format!("wait {}: {}", program, e))?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let code = output.status.code();
    let timed_out = code == Some(124) || code == Some(137);
    let stdout = truncate_bytes_utf8(&output.stdout, 16_384);
    let stderr = truncate_bytes_utf8(&output.stderr, 8_192);
    Ok(CmdRun {
        exit_code: code,
        timed_out,
        stdout,
        stderr,
        elapsed_ms,
    })
}

fn truncate_bytes_utf8(bytes: &[u8], max_bytes: usize) -> String {
    if bytes.len() <= max_bytes {
        String::from_utf8_lossy(bytes).into_owned()
    } else {
        let mut s = String::from_utf8_lossy(&bytes[..max_bytes]).into_owned();
        s.push_str("\n...[truncated]...");
        s
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push_str("...[truncated]");
    out
}

/// Normalize whitespace per line and compare stdout with exact match OR 1e-6 float tolerance.
pub fn outputs_match(actual: &str, expected: &str) -> bool {
    let norm = |s: &str| -> String {
        let cleaned = s.replace("\r\n", "\n");
        let lines: Vec<&str> = cleaned.lines().map(|l| l.trim_end()).collect();
        let end = lines.iter().rposition(|l| !l.is_empty()).map(|i| i + 1).unwrap_or(0);
        lines[..end].join("\n")
    };
    let a = norm(actual);
    let e = norm(expected);
    if a == e {
        return true;
    }
    // Token-by-token comparison allowing 1e-6 relative/absolute tolerance on numeric tokens
    let ta: Vec<&str> = a.split_whitespace().collect();
    let te: Vec<&str> = e.split_whitespace().collect();
    if ta.len() != te.len() || ta.is_empty() {
        return false;
    }
    for (x, y) in ta.iter().zip(te.iter()) {
        if x == y {
            continue;
        }
        match (x.parse::<f64>(), y.parse::<f64>()) {
            (Ok(fx), Ok(fy)) if fx.is_finite() && fy.is_finite() => {
                // Only apply float tolerance when at least one token looks like a float (contains '.' or 'e'/'E')
                let is_float_tok = x.contains('.') || y.contains('.') || x.contains('e') || x.contains('E') || y.contains('e') || y.contains('E');
                if !is_float_tok {
                    return false;
                }
                let tol = 1e-6 * fx.abs().max(fy.abs()).max(1.0);
                if (fx - fy).abs() > tol {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Extract all fenced code blocks `(lang_tag, body)` from a markdown response.
fn extract_fenced_blocks(text: &str) -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
            let mut body = String::new();
            for inner in lines.by_ref() {
                if inner.trim_start().starts_with("```") {
                    break;
                }
                body.push_str(inner);
                body.push('\n');
            }
            if !body.trim().is_empty() {
                blocks.push((lang, body));
            }
        }
    }
    blocks
}

/// Infer programming language and extract the complete solution code from a model response.
pub fn extract_code_and_lang(response: &str, hint: Option<CodeLang>) -> (CodeLang, String) {
    let blocks = extract_fenced_blocks(response);
    let is_py_tag = |t: &str| matches!(t, "python" | "python3" | "py");
    let is_rs_tag = |t: &str| matches!(t, "rust" | "rs");

    if let Some(pref) = hint {
        // Prefer the last matching fenced block of the requested language
        for (tag, body) in blocks.iter().rev() {
            if (pref == CodeLang::Python && is_py_tag(tag)) || (pref == CodeLang::Rust && is_rs_tag(tag)) {
                return (pref, body.clone());
            }
        }
        // Otherwise pick the longest bare fenced block
        if let Some((_, body)) = blocks
            .iter()
            .filter(|(t, _)| t.is_empty())
            .max_by_key(|(_, b)| b.len())
        {
            return (pref, body.clone());
        }
        if let Some((_, body)) = blocks.iter().max_by_key(|(_, b)| b.len()) {
            return (pref, body.clone());
        }
        return (pref, response.trim().to_string());
    }

    // Auto-detect language from fenced tags first (prefer last substantial python/rust block)
    for (tag, body) in blocks.iter().rev() {
        if is_py_tag(tag) {
            return (CodeLang::Python, body.clone());
        }
        if is_rs_tag(tag) {
            return (CodeLang::Rust, body.clone());
        }
    }
    if let Some((_, body)) = blocks.iter().max_by_key(|(_, b)| b.len()) {
        let lang = guess_lang_from_source(body);
        return (lang, body.clone());
    }
    let trimmed = response.trim().to_string();
    let lang = guess_lang_from_source(&trimmed);
    (lang, trimmed)
}

fn guess_lang_from_source(src: &str) -> CodeLang {
    let rust_hits = ["fn main(", "fn ", "let mut ", "use std::", "impl ", "println!("]
        .iter()
        .filter(|&&k| src.contains(k))
        .count();
    let py_hits = ["def ", "import ", "sys.stdin", "print(", "elif ", "if __name__"]
        .iter()
        .filter(|&&k| src.contains(k))
        .count();
    if rust_hits > py_hits {
        CodeLang::Rust
    } else {
        CodeLang::Python
    }
}

fn infer_lang_from_prompt(prompt: &str) -> Option<CodeLang> {
    let lc = prompt.to_ascii_lowercase();
    let wants_rust = lc.contains("in rust")
        || lc.contains("rust code")
        || lc.contains("rust program")
        || lc.contains("```rust")
        || lc.contains("fn main");
    let wants_py = lc.contains("python")
        || lc.contains("```python")
        || lc.contains("sys.stdin")
        || lc.contains("def ");
    if wants_rust && !wants_py {
        Some(CodeLang::Rust)
    } else if wants_py {
        Some(CodeLang::Python)
    } else {
        None
    }
}

/// Automatically extract public stdin/stdout Sample Input/Output test cases from competitive coding prompts
/// (AtCoder `Sample Input N` / `Sample Output N`, Codeforces `Input` / `Output` blocks).
pub fn extract_sample_io_from_prompt(prompt: &str) -> Vec<IoTestCase> {
    let cleaned = prompt.replace("\r\n", "\n");
    let lines: Vec<&str> = cleaned.lines().collect();
    let mut cases = Vec::new();

    let is_header = |line: &str, kind: &str| -> bool {
        let t = line.trim().trim_start_matches('#').trim().trim_matches('*').trim();
        let lc = t.to_ascii_lowercase();
        if kind == "in" {
            lc.starts_with("sample input")
                || lc == "input"
                || lc == "example input"
                || lc.starts_with("example input ")
                || lc.starts_with("input:")
        } else {
            lc.starts_with("sample output")
                || lc == "output"
                || lc == "example output"
                || lc.starts_with("example output ")
                || lc.starts_with("output:")
        }
    };

    let is_section_boundary = |line: &str| -> bool {
        let t = line.trim();
        if t.starts_with("###") || t.starts_with("## ") {
            return true;
        }
        let lc = t.trim_start_matches('#').trim().trim_matches('*').trim().to_ascii_lowercase();
        lc.starts_with("sample input")
            || lc.starts_with("sample output")
            || lc.starts_with("example ")
            || lc.starts_with("constraints")
            || lc.starts_with("note")
            || lc.starts_with("explanation")
            || lc.starts_with("write a complete")
            || lc == "input"
            || lc == "output"
    };

    // Read block starting right after header line `start_idx`
    let read_block = |start_idx: usize| -> (String, usize) {
        let mut i = start_idx;
        while i < lines.len() && lines[i].trim().is_empty() {
            i += 1;
        }
        if i >= lines.len() {
            return (String::new(), i);
        }
        // Fenced code block right after header
        if lines[i].trim_start().starts_with("```") {
            i += 1;
            let mut body = String::new();
            while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                body.push_str(lines[i]);
                body.push('\n');
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            return (body, i);
        }
        // Plain text block: read non-empty lines until blank line or next section header
        let mut body = String::new();
        while i < lines.len() {
            let l = lines[i];
            if l.trim().is_empty() || is_section_boundary(l) {
                break;
            }
            body.push_str(l);
            body.push('\n');
            i += 1;
        }
        (body, i)
    };

    let mut i = 0usize;
    while i < lines.len() {
        // Avoid matching the prose "Input" section describing input format (usually contains "is given from Standard Input" or "The first line contains")
        if is_header(lines[i], "in") {
            let header_lc = lines[i].trim().trim_start_matches('#').trim().to_ascii_lowercase();
            let is_strict_sample = header_lc.starts_with("sample input") || header_lc.starts_with("example input");
            let (in_body, mut next_i) = read_block(i + 1);
            // Filter out prose descriptions under generic "Input" headings
            let looks_like_prose = !is_strict_sample
                && (in_body.contains("Standard Input")
                    || in_body.contains("first line")
                    || in_body.contains("following format")
                    || in_body.len() > 2000);
            if !in_body.trim().is_empty() && !looks_like_prose {
                // Advance to matching Output header (within next 6 lines)
                let search_end = (next_i + 8).min(lines.len());
                let mut found_out = None;
                for j in next_i..search_end {
                    if is_header(lines[j], "out") {
                        found_out = Some(j);
                        break;
                    }
                    if j > next_i && is_header(lines[j], "in") {
                        break;
                    }
                }
                if let Some(out_hdr) = found_out {
                    let (out_body, after_out) = read_block(out_hdr + 1);
                    if !out_body.trim().is_empty() && out_body.len() <= 4000 {
                        cases.push(IoTestCase {
                            input: in_body,
                            output: out_body,
                        });
                    }
                    next_i = after_out;
                }
            }
            i = next_i.max(i + 1);
        } else {
            i += 1;
        }
    }
    // Cap to at most 8 public sample cases so verification stays blazing fast (<2s)
    cases.truncate(8);
    cases
}

/// Evaluate a candidate's extracted code in a resource-limited sandbox.
pub fn evaluate_candidate(lang: CodeLang, code: &str, spec: &CodeVerifySpec) -> VerifyEval {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return VerifyEval {
            lang,
            code: String::new(),
            compiled: false,
            passed_tests: 0,
            total_tests: spec.io_cases.len().max(1),
            all_passed: false,
            summary: "No runnable code block found in response.".to_string(),
            cases: vec![CaseOutcome {
                name: "extract".to_string(),
                passed: false,
                status: "NO_CODE".to_string(),
                elapsed_ms: 0,
                detail: "Model output did not contain a code block.".to_string(),
            }],
        };
    }

    let tmp = match TempDirGuard::new("glm53f_vfy") {
        Ok(g) => g,
        Err(e) => {
            return VerifyEval {
                lang,
                code: code.to_string(),
                compiled: false,
                passed_tests: 0,
                total_tests: 1,
                all_passed: false,
                summary: format!("Sandbox init error: {}", e),
                cases: Vec::new(),
            };
        }
    };

    match lang {
        CodeLang::Python => eval_python(tmp.path(), code, spec),
        CodeLang::Rust => eval_rust(tmp.path(), code, spec),
    }
}

fn eval_python(dir: &Path, code: &str, spec: &CodeVerifySpec) -> VerifyEval {
    let sol_path = dir.join("solution.py");
    if let Err(e) = fs::write(&sol_path, code) {
        return VerifyEval {
            lang: CodeLang::Python,
            code: code.to_string(),
            compiled: false,
            passed_tests: 0,
            total_tests: 1,
            all_passed: false,
            summary: format!("Failed to write solution.py: {}", e),
            cases: Vec::new(),
        };
    }

    // 1. Syntax check (`python3 -m py_compile solution.py`)
    let py_mem: u64 = 1024 * 1024 * 1024; // 1 GiB virtual address limit
    let comp = run_sandboxed(dir, "python3", &["-m", "py_compile", "solution.py"], None, 5.0, py_mem, &[]);
    match comp {
        Ok(r) if r.exit_code == Some(0) => {}
        Ok(r) => {
            let err = if !r.stderr.trim().is_empty() {
                r.stderr.trim().to_string()
            } else {
                format!("py_compile failed (exit={:?})", r.exit_code)
            };
            return VerifyEval {
                lang: CodeLang::Python,
                code: code.to_string(),
                compiled: false,
                passed_tests: 0,
                total_tests: spec.io_cases.len().max(1),
                all_passed: false,
                summary: format!("Python SyntaxError:\n{}", truncate_chars(&err, 800)),
                cases: vec![CaseOutcome {
                    name: "syntax".to_string(),
                    passed: false,
                    status: "SYNTAX_ERROR".to_string(),
                    elapsed_ms: r.elapsed_ms,
                    detail: truncate_chars(&err, 600),
                }],
            };
        }
        Err(e) => {
            return VerifyEval {
                lang: CodeLang::Python,
                code: code.to_string(),
                compiled: false,
                passed_tests: 0,
                total_tests: 1,
                all_passed: false,
                summary: format!("Failed to invoke python3: {}", e),
                cases: Vec::new(),
            };
        }
    }

    let mut cases = Vec::new();
    let mut passed = 0usize;

    // 2. Stdin/stdout test cases
    if !spec.io_cases.is_empty() {
        for (idx, tc) in spec.io_cases.iter().enumerate() {
            let name = format!("sample_{}", idx + 1);
            match run_sandboxed(dir, "python3", &["solution.py"], Some(&tc.input), spec.timeout_s, py_mem, &[]) {
                Ok(r) if r.timed_out => {
                    cases.push(CaseOutcome {
                        name,
                        passed: false,
                        status: "TLE".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: format!(
                            "Time Limit Exceeded (>{:.1}s). Input:\n{}",
                            spec.timeout_s,
                            truncate_chars(tc.input.trim(), 300)
                        ),
                    });
                }
                Ok(r) if r.exit_code != Some(0) => {
                    cases.push(CaseOutcome {
                        name,
                        passed: false,
                        status: "RE".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: format!(
                            "Runtime Error (exit={:?}). Input:\n{}\nStderr:\n{}",
                            r.exit_code,
                            truncate_chars(tc.input.trim(), 250),
                            truncate_chars(r.stderr.trim(), 500)
                        ),
                    });
                }
                Ok(r) => {
                    if outputs_match(&r.stdout, &tc.output) {
                        passed += 1;
                        cases.push(CaseOutcome {
                            name,
                            passed: true,
                            status: "PASS".to_string(),
                            elapsed_ms: r.elapsed_ms,
                            detail: String::new(),
                        });
                    } else {
                        cases.push(CaseOutcome {
                            name,
                            passed: false,
                            status: "WA".to_string(),
                            elapsed_ms: r.elapsed_ms,
                            detail: format!(
                                "Wrong Answer.\nInput:\n{}\nExpected:\n{}\nGot:\n{}",
                                truncate_chars(tc.input.trim(), 250),
                                truncate_chars(tc.output.trim(), 250),
                                truncate_chars(r.stdout.trim(), 250),
                            ),
                        });
                    }
                }
                Err(e) => {
                    cases.push(CaseOutcome {
                        name,
                        passed: false,
                        status: "EXEC_ERR".to_string(),
                        elapsed_ms: 0,
                        detail: e,
                    });
                }
            }
        }
    }

    // 3. Explicit unit/assert test script
    if let Some(ref tcode) = spec.test_code {
        if !tcode.trim().is_empty() {
            let harness = format!("{}\n\n# --- VERIFIER TESTS ---\n{}\n", code, tcode);
            let test_path = dir.join("test_harness.py");
            let _ = fs::write(&test_path, harness);
            match run_sandboxed(dir, "python3", &["test_harness.py"], None, spec.timeout_s.max(5.0), py_mem, &[]) {
                Ok(r) if r.timed_out => {
                    cases.push(CaseOutcome {
                        name: "test_code".to_string(),
                        passed: false,
                        status: "TLE".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: format!("Test suite timed out (>{:.1}s).", spec.timeout_s.max(5.0)),
                    });
                }
                Ok(r) if r.exit_code == Some(0) => {
                    passed += 1;
                    cases.push(CaseOutcome {
                        name: "test_code".to_string(),
                        passed: true,
                        status: "PASS".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: String::new(),
                    });
                }
                Ok(r) => {
                    let msg = if !r.stderr.trim().is_empty() {
                        r.stderr.trim().to_string()
                    } else {
                        r.stdout.trim().to_string()
                    };
                    cases.push(CaseOutcome {
                        name: "test_code".to_string(),
                        passed: false,
                        status: "FAIL".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: truncate_chars(&msg, 700),
                    });
                }
                Err(e) => {
                    cases.push(CaseOutcome {
                        name: "test_code".to_string(),
                        passed: false,
                        status: "EXEC_ERR".to_string(),
                        elapsed_ms: 0,
                        detail: e,
                    });
                }
            }
        }
    }

    // 4. If no external tests were provided, syntax pass itself is verified (plus self-tests if present)
    if cases.is_empty() {
        let has_self_asserts = code.contains("if __name__") && code.contains("assert ");
        if has_self_asserts {
            match run_sandboxed(dir, "python3", &["solution.py"], Some(""), spec.timeout_s, py_mem, &[]) {
                Ok(r) if r.exit_code == Some(0) && !r.timed_out => {
                    passed = 1;
                    cases.push(CaseOutcome {
                        name: "self_test".to_string(),
                        passed: true,
                        status: "PASS".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: String::new(),
                    });
                }
                Ok(r) => {
                    cases.push(CaseOutcome {
                        name: "self_test".to_string(),
                        passed: false,
                        status: if r.timed_out { "TLE" } else { "FAIL" }.to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: truncate_chars(r.stderr.trim(), 600),
                    });
                }
                Err(e) => {
                    cases.push(CaseOutcome {
                        name: "self_test".to_string(),
                        passed: false,
                        status: "EXEC_ERR".to_string(),
                        elapsed_ms: 0,
                        detail: e,
                    });
                }
            }
        } else {
            passed = 1;
            cases.push(CaseOutcome {
                name: "syntax".to_string(),
                passed: true,
                status: "PASS".to_string(),
                elapsed_ms: 0,
                detail: "Python syntax verified.".to_string(),
            });
        }
    }

    let total = cases.len();
    let all_passed = total > 0 && passed == total;
    let summary = format_eval_summary(passed, total, &cases);
    VerifyEval {
        lang: CodeLang::Python,
        code: code.to_string(),
        compiled: true,
        passed_tests: passed,
        total_tests: total,
        all_passed,
        summary,
        cases,
    }
}

fn eval_rust(dir: &Path, code: &str, spec: &CodeVerifySpec) -> VerifyEval {
    let rustc = find_rustc();
    let compile_mem: u64 = 4u64 * 1024 * 1024 * 1024; // 4 GiB for rustc
    let run_mem: u64 = 1024 * 1024 * 1024; // 1 GiB for compiled binary

    let has_test_code = spec.test_code.as_ref().map(|s| !s.trim().is_empty()).unwrap_or(false);
    let run_as_test_bin = has_test_code || (spec.io_cases.is_empty() && code.contains("#[test]"));
    let src_path = dir.join("main.rs");

    let full_src = if let Some(ref tc) = spec.test_code {
        if !tc.trim().is_empty() {
            format!("{}\n\n{}\n", code, tc)
        } else {
            code.to_string()
        }
    } else {
        code.to_string()
    };
    if let Err(e) = fs::write(&src_path, &full_src) {
        return VerifyEval {
            lang: CodeLang::Rust,
            code: code.to_string(),
            compiled: false,
            passed_tests: 0,
            total_tests: 1,
            all_passed: false,
            summary: format!("Failed to write main.rs: {}", e),
            cases: Vec::new(),
        };
    }

    let is_lib_only = !run_as_test_bin && spec.io_cases.is_empty() && !code.contains("fn main");
    let bin_path = dir.join(if is_lib_only { "libsol.rlib" } else { "sol_bin" });
    let bin_str = bin_path.display().to_string();
    let compile_args: Vec<&str> = if run_as_test_bin {
        vec!["--edition", "2021", "--test", "main.rs", "-o", &bin_str]
    } else if is_lib_only {
        vec!["--edition", "2021", "--crate-type", "lib", "main.rs", "-o", &bin_str]
    } else {
        vec!["--edition", "2021", "-O", "main.rs", "-o", &bin_str]
    };

    let mut rustc_env: Vec<(&str, String)> = Vec::new();
    if let Ok(rh) = std::env::var("RUSTUP_HOME") {
        rustc_env.push(("RUSTUP_HOME", rh));
    } else if let Ok(home) = std::env::var("HOME") {
        rustc_env.push(("RUSTUP_HOME", format!("{}/.rustup", home)));
    }
    if let Ok(ch) = std::env::var("CARGO_HOME") {
        rustc_env.push(("CARGO_HOME", ch));
    } else if let Ok(home) = std::env::var("HOME") {
        rustc_env.push(("CARGO_HOME", format!("{}/.cargo", home)));
    }

    let comp = run_sandboxed(dir, &rustc, &compile_args, None, 15.0, compile_mem, &rustc_env);
    match comp {
        Ok(r) if r.exit_code == Some(0) && !r.timed_out => {}
        Ok(r) => {
            let err = if r.timed_out {
                "rustc compilation timed out (>15s)".to_string()
            } else {
                r.stderr.trim().to_string()
            };
            return VerifyEval {
                lang: CodeLang::Rust,
                code: code.to_string(),
                compiled: false,
                passed_tests: 0,
                total_tests: spec.io_cases.len().max(1),
                all_passed: false,
                summary: format!("Rust Compile Error:\n{}", truncate_chars(&err, 1200)),
                cases: vec![CaseOutcome {
                    name: "compile".to_string(),
                    passed: false,
                    status: "COMPILE_ERROR".to_string(),
                    elapsed_ms: r.elapsed_ms,
                    detail: truncate_chars(&err, 900),
                }],
            };
        }
        Err(e) => {
            return VerifyEval {
                lang: CodeLang::Rust,
                code: code.to_string(),
                compiled: false,
                passed_tests: 0,
                total_tests: 1,
                all_passed: false,
                summary: format!("Failed to invoke rustc: {}", e),
                cases: Vec::new(),
            };
        }
    }

    let mut cases = Vec::new();
    let mut passed = 0usize;

    if run_as_test_bin {
        match run_sandboxed(dir, &bin_str, &["--nocapture"], None, spec.timeout_s.max(5.0), run_mem, &[]) {
            Ok(r) if r.exit_code == Some(0) && !r.timed_out => {
                passed = 1;
                cases.push(CaseOutcome {
                    name: "rust_tests".to_string(),
                    passed: true,
                    status: "PASS".to_string(),
                    elapsed_ms: r.elapsed_ms,
                    detail: String::new(),
                });
            }
            Ok(r) => {
                let msg = format!("{}\n{}", r.stdout.trim(), r.stderr.trim());
                cases.push(CaseOutcome {
                    name: "rust_tests".to_string(),
                    passed: false,
                    status: if r.timed_out { "TLE" } else { "FAIL" }.to_string(),
                    elapsed_ms: r.elapsed_ms,
                    detail: truncate_chars(msg.trim(), 900),
                });
            }
            Err(e) => {
                cases.push(CaseOutcome {
                    name: "rust_tests".to_string(),
                    passed: false,
                    status: "EXEC_ERR".to_string(),
                    elapsed_ms: 0,
                    detail: e,
                });
            }
        }
    } else if !spec.io_cases.is_empty() {
        for (idx, tc) in spec.io_cases.iter().enumerate() {
            let name = format!("sample_{}", idx + 1);
            match run_sandboxed(dir, &bin_str, &[], Some(&tc.input), spec.timeout_s, run_mem, &[]) {
                Ok(r) if r.timed_out => {
                    cases.push(CaseOutcome {
                        name,
                        passed: false,
                        status: "TLE".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: format!("Time Limit Exceeded (>{:.1}s).", spec.timeout_s),
                    });
                }
                Ok(r) if r.exit_code != Some(0) => {
                    cases.push(CaseOutcome {
                        name,
                        passed: false,
                        status: "RE".to_string(),
                        elapsed_ms: r.elapsed_ms,
                        detail: format!(
                            "Runtime Error (exit={:?}): {}",
                            r.exit_code,
                            truncate_chars(r.stderr.trim(), 500)
                        ),
                    });
                }
                Ok(r) => {
                    if outputs_match(&r.stdout, &tc.output) {
                        passed += 1;
                        cases.push(CaseOutcome {
                            name,
                            passed: true,
                            status: "PASS".to_string(),
                            elapsed_ms: r.elapsed_ms,
                            detail: String::new(),
                        });
                    } else {
                        cases.push(CaseOutcome {
                            name,
                            passed: false,
                            status: "WA".to_string(),
                            elapsed_ms: r.elapsed_ms,
                            detail: format!(
                                "Wrong Answer.\nInput:\n{}\nExpected:\n{}\nGot:\n{}",
                                truncate_chars(tc.input.trim(), 250),
                                truncate_chars(tc.output.trim(), 250),
                                truncate_chars(r.stdout.trim(), 250),
                            ),
                        });
                    }
                }
                Err(e) => {
                    cases.push(CaseOutcome {
                        name,
                        passed: false,
                        status: "EXEC_ERR".to_string(),
                        elapsed_ms: 0,
                        detail: e,
                    });
                }
            }
        }
    } else {
        passed = 1;
        cases.push(CaseOutcome {
            name: "compile".to_string(),
            passed: true,
            status: "PASS".to_string(),
            elapsed_ms: 0,
            detail: "Rust compilation succeeded.".to_string(),
        });
    }

    let total = cases.len();
    let all_passed = total > 0 && passed == total;
    let summary = format_eval_summary(passed, total, &cases);
    VerifyEval {
        lang: CodeLang::Rust,
        code: code.to_string(),
        compiled: true,
        passed_tests: passed,
        total_tests: total,
        all_passed,
        summary,
        cases,
    }
}

fn format_eval_summary(passed: usize, total: usize, cases: &[CaseOutcome]) -> String {
    if passed == total && total > 0 {
        return format!("ALL PASSED ({}/{})", passed, total);
    }
    let mut s = format!("Passed {}/{} checks. Failures:\n", passed, total);
    for c in cases.iter().filter(|c| !c.passed).take(3) {
        s.push_str(&format!("- [{} / {}]: {}\n", c.name, c.status, c.detail));
    }
    s
}

fn compose_clean_raw(clean_reason: Option<&str>, visible: &str) -> String {
    let mut s = String::new();
    if let Some(r) = clean_reason {
        s.push_str(r);
    }
    s.push_str("</think>");
    s.push_str(visible);
    s
}

/// Build an automatic `CodeVerifySpec` from chat messages when invoked via `/v1/chat/completions`
/// with `model: "glm-5.3-flash-verify"`.
pub fn auto_spec_from_messages(messages: &[ChatMessage]) -> CodeVerifySpec {
    let mut last_user_text = String::new();
    for m in messages.iter().rev() {
        if m.role == "user" {
            match &m.content {
                serde_json::Value::String(s) => last_user_text = s.clone(),
                serde_json::Value::Array(arr) => {
                    for part in arr {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            last_user_text.push_str(t);
                            last_user_text.push('\n');
                        }
                    }
                }
                _ => {}
            }
            break;
        }
    }
    let lang = infer_lang_from_prompt(&last_user_text);
    let io_cases = extract_sample_io_from_prompt(&last_user_text);
    CodeVerifySpec {
        lang,
        io_cases,
        test_code: None,
        max_rounds: 3,
        timeout_s: 3.0,
    }
}

/// Full Execution-in-the-Loop Verify & Self-Debug Engine:
/// - Round 1: Prefill ONCE + `<0.5ms` `CloneSlot` -> 2 parallel candidates -> sandbox-verify BOTH!
/// - Early exit if either passes 100% of tests!
/// - Rounds 2..=max_rounds: Feed exact failing test diff / compiler error / TLE back into a
///   Live-KV prefix-cached repair pass on `primary_lease`, re-verify, stop as soon as 100% green!
#[allow(clippy::too_many_arguments)]
pub fn run_execution_verify(
    pipeline: &Arc<PipelineEngine>,
    tokenizer: &Arc<Glm5Tokenizer>,
    messages: &[ChatMessage],
    spec: &CodeVerifySpec,
    raw_effort: Option<&str>,
    think_budget_override: Option<usize>,
    max_new: usize,
    mut on_final_tokens: impl FnMut(&[i32]) -> bool,
) -> Result<VerifiedSolveResult, String> {
    pipeline.telemetry.deep_requests.fetch_add(1, Ordering::Relaxed);

    let eff_req = raw_effort.unwrap_or("high");
    let (norm_effort, _) = normalize_reasoning_effort(Some(eff_req), true);
    let (prompt_str, prepared_images): (String, Vec<PreparedImage>) = format_chat_prompt_full(
        messages,
        None,
        None,
        Some(eff_req),
        true,
        pipeline.vision_cfg.as_ref(),
    )?;
    let prompt_ids = tokenizer.encode(&prompt_str)?;
    if prompt_ids.len() + max_new + 128 > pipeline.max_seq_per_slot {
        return Err("prompt exceeds slot context length".to_string());
    }

    // 1. Prefill ONCE on primary slot + <0.5ms KV clone to extra slot for parallel Round 1
    let mut primary_lease = pipeline.acquire_slot_for_prompt(&prompt_ids, true);
    let pre = pipeline.prefill_only_multimodal(
        &mut primary_lease,
        &prompt_ids,
        prepared_images,
        true,
        true,
    )?;

    let mut extra1 = pipeline.try_acquire_extra_slot();
    if let Some(ref mut e1) = extra1 {
        if pipeline.clone_slot_prefix(&primary_lease, e1, true).is_err() {
            extra1 = None;
        }
    }

    let cand_budget = max_new.max(4096);
    let greedy_think_cap = compute_think_budget(
        cand_budget,
        Some(eff_req),
        norm_effort,
        false,
        think_budget_override,
    );
    let alt_think_cap = match greedy_think_cap {
        Some(0) => Some(0),
        Some(c) => Some((c * 65 / 100).clamp(512, 8192).min(cand_budget.saturating_sub(1024))),
        None => None,
    };
    eprintln!(
        "[exec-verify] Round 1/{}: prefill {}/{} cached, effort={}, think_cap={:?}, tests={} io + {} script, paths={}",
        spec.max_rounds.max(1),
        pre.cached_tokens,
        prompt_ids.len(),
        norm_effort,
        greedy_think_cap,
        spec.io_cases.len(),
        spec.test_code.is_some() as usize,
        1 + extra1.is_some() as usize,
    );

    let p_greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
        think_budget: greedy_think_cap,
    };
    let p_alt = SamplingParams {
        temperature: 0.35,
        top_p: 0.90,
        min_p: 0.06,
        top_k: 48,
        repetition_penalty: 1.02,
        seed: Some(0xE1EC_501F_1234_0001u64 ^ (prompt_ids.len() as u64)),
        think_budget: alt_think_cap,
    };

    let (res0, res1) = std::thread::scope(|s| {
        let pipe0 = pipeline.clone();
        let tok0 = tokenizer.clone();
        let pids0 = &prompt_ids;
        let pre0 = &pre;
        let h0 = s.spawn(move || {
            pipe0.telemetry.deep_candidates_run.fetch_add(1, Ordering::Relaxed);
            let out = pipe0.decode_from_prefilled(
                &mut primary_lease,
                pids0,
                pre0,
                cand_budget,
                &p_greedy,
                |t| tok0.is_eos(t),
                |_| true,
            )?;
            let raw = tok0.decode(&out.gen_ids)?;
            Ok::<_, String>((primary_lease, out, raw))
        });

        let h1 = extra1.map(|mut lease1: SlotLease| {
            let pipe1 = pipeline.clone();
            let tok1 = tokenizer.clone();
            let pids1 = &prompt_ids;
            let pre1 = &pre;
            s.spawn(move || {
                pipe1.telemetry.deep_candidates_run.fetch_add(1, Ordering::Relaxed);
                let out = pipe1.decode_from_prefilled(
                    &mut lease1,
                    pids1,
                    pre1,
                    cand_budget,
                    &p_alt,
                    |t| tok1.is_eos(t),
                    |_| true,
                )?;
                let raw = tok1.decode(&out.gen_ids)?;
                Ok::<_, String>((out, raw))
            })
        });

        let r0 = h0.join().map_err(|_| "verify path 0 panicked".to_string())?;
        let r1 = match h1 {
            Some(j) => Some(j.join().map_err(|_| "verify path 1 panicked".to_string())?),
            None => None,
        };
        Ok::<_, String>((r0, r1))
    })?;

    let (mut primary_lease, out0, raw0) = res0?;
    let mut total_comp_tokens = out0.gen_ids.len();
    let (reason0, vis0) = split_reasoning(&raw0, true);
    let (lang0, code0) = extract_code_and_lang(&vis0, spec.lang);

    let cand1_opt = match res1 {
        Some(Ok((out1, raw1))) => {
            total_comp_tokens += out1.gen_ids.len();
            let (r1, v1) = split_reasoning(&raw1, true);
            let (l1, c1) = extract_code_and_lang(&v1, spec.lang);
            Some((out1, raw1, r1, v1, l1, c1))
        }
        _ => None,
    };

    // Execute sandboxed tests on BOTH candidates in parallel!
    let (eval0, eval1_opt) = std::thread::scope(|s| {
        let h0 = s.spawn(|| evaluate_candidate(lang0, &code0, spec));
        let h1 = cand1_opt.as_ref().map(|(_, _, _, _, l1, c1)| {
            let l1 = *l1;
            let c1 = c1.as_str();
            s.spawn(move || evaluate_candidate(l1, c1, spec))
        });
        let e0 = h0.join().unwrap();
        let e1 = h1.map(|j| j.join().unwrap());
        (e0, e1)
    });

    eprintln!(
        "[exec-verify] Round 1 eval: Path1={}/{} (all={}), Path2={}",
        eval0.passed_tests,
        eval0.total_tests,
        eval0.all_passed,
        eval1_opt
            .as_ref()
            .map(|e| format!("{}/{} (all={})", e.passed_tests, e.total_tests, e.all_passed))
            .unwrap_or_else(|| "none".to_string())
    );

    // Pick best Round 1 candidate
    let mut best_eval = eval0;
    let mut best_vis = vis0;
    let mut best_reason = reason0;
    let mut best_raw = raw0;
    let mut best_ids = out0.gen_ids;
    let mut best_fin = out0.finish_reason;
    let mut best_from_primary = true;

    if let (Some(eval1), Some((out1, raw1, r1, v1, _, _))) = (eval1_opt, cand1_opt) {
        if eval1.rank_score() > best_eval.rank_score() {
            best_eval = eval1;
            best_vis = v1;
            best_reason = r1;
            best_raw = raw1;
            best_ids = out1.gen_ids;
            best_fin = out1.finish_reason;
            best_from_primary = false;
        }
    }

    let mut rounds_used = 1usize;
    if best_eval.all_passed {
        pipeline.telemetry.deep_consensus_skips.fetch_add(1, Ordering::Relaxed);
        let _ = on_final_tokens(&best_ids);
        return Ok(VerifiedSolveResult {
            deep: DeepResult {
                raw_text: best_raw,
                completion_tokens: total_comp_tokens,
                finish_reason: best_fin,
                cached_tokens: pre.cached_tokens,
                started_think: true,
                meta_reasoning_prefix: String::new(),
            },
            eval: best_eval,
            rounds_used,
        });
    }

    // 2. Prefix-Cached Self-Debug Repair Loop (Rounds 2..=max_rounds)
    let max_rounds = spec.max_rounds.clamp(1, 5);
    let mut conv_msgs = messages.to_vec();
    let mut cur_vis = best_vis.clone();
    let mut cur_reason = best_reason.clone();
    let mut cur_eval = best_eval.clone();
    let mut first_repair_preserves_live_kv = best_from_primary;

    for round in 2..=max_rounds {
        conv_msgs.push(ChatMessage {
            role: "assistant".to_string(),
            content: serde_json::Value::String(cur_vis.clone()),
            reasoning_content: if first_repair_preserves_live_kv {
                cur_reason.clone()
            } else {
                None
            },
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
        first_repair_preserves_live_kv = false;

        let feedback = format!(
            "Execution verification FAILED on your {} solution above.\n\n{}\n\
             Diagnose the exact root cause (algorithmic mistake, edge case, complexity/TLE, or syntax/type error) \
             in your thinking, fix it cleanly, and output ONLY the complete corrected ```{} ... ``` solution.",
            cur_eval.lang.label(),
            cur_eval.summary,
            cur_eval.lang.label(),
        );
        conv_msgs.push(ChatMessage {
            role: "user".to_string(),
            content: serde_json::Value::String(feedback),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });

        let (rep_prompt, rep_imgs) = format_chat_prompt_full(
            &conv_msgs,
            None,
            None,
            Some(eff_req),
            true,
            pipeline.vision_cfg.as_ref(),
        )?;
        let rep_ids = tokenizer.encode(&rep_prompt)?;
        if rep_ids.len() + max_new + 64 > pipeline.max_seq_per_slot {
            break;
        }

        rounds_used = round;
        pipeline.telemetry.deep_refinements.fetch_add(1, Ordering::Relaxed);
        let rep_think_cap = compute_think_budget(
            cand_budget,
            Some(eff_req),
            norm_effort,
            false,
            think_budget_override,
        )
        .map(|c| if c == 0 { 0 } else { (c * 75 / 100).clamp(512, 8192) });

        eprintln!(
            "[exec-verify] Round {}/{}: Live-KV self-debug repair (prompt={} tok, think_cap={:?})...",
            round, max_rounds, rep_ids.len(), rep_think_cap
        );
        let rep_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: None,
            think_budget: rep_think_cap,
        };
        let rep_out = pipeline.generate_slot_with_params(
            &mut primary_lease,
            &rep_ids,
            rep_imgs,
            cand_budget,
            &rep_params,
            |t| tokenizer.is_eos(t),
            |_| true,
        )?;
        total_comp_tokens += rep_out.gen_ids.len();
        let rep_raw = tokenizer.decode(&rep_out.gen_ids)?;
        let (rep_reason, rep_vis) = split_reasoning(&rep_raw, true);
        let (rep_lang, rep_code) = extract_code_and_lang(&rep_vis, spec.lang.or(Some(cur_eval.lang)));
        let rep_eval = evaluate_candidate(rep_lang, &rep_code, spec);

        eprintln!(
            "[exec-verify] Round {}/{} eval: {}/{} (all={})",
            round, max_rounds, rep_eval.passed_tests, rep_eval.total_tests, rep_eval.all_passed
        );

        cur_vis = rep_vis.clone();
        cur_reason = rep_reason;
        cur_eval = rep_eval.clone();

        if rep_eval.rank_score() >= best_eval.rank_score() {
            best_eval = rep_eval;
            best_vis = rep_vis;
            best_fin = rep_out.finish_reason;
        }
        if best_eval.all_passed {
            break;
        }
    }

    // Emit clean uncontaminated raw text (Round 1 winning reasoning + final verified solution!)
    let clean_raw = compose_clean_raw(best_reason.as_deref(), &best_vis);
    if let Ok(clean_ids) = tokenizer.encode(&clean_raw) {
        let _ = on_final_tokens(&clean_ids);
    }

    Ok(VerifiedSolveResult {
        deep: DeepResult {
            raw_text: clean_raw,
            completion_tokens: total_comp_tokens,
            finish_reason: best_fin,
            cached_tokens: pre.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        },
        eval: best_eval,
        rounds_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_outputs_match_exact_and_float_tol() {
        assert!(outputs_match("42\n", "42"));
        assert!(outputs_match("0.076923076923077\n", "0.076923076923"));
        assert!(!outputs_match("42", "43"));
        assert!(!outputs_match("1.0001", "1.0"));
    }

    #[test]
    fn test_extract_atcoder_sample_io() {
        let prompt = r#"
### Problem Statement
Given two integers A and B, print A + B.

### Input
The input is given from Standard Input in the following format:
A B

### Sample Input 1
2 3

### Sample Output 1
5

In this sample, 2 + 3 = 5.

### Sample Input 2
```
10 20
```

### Sample Output 2
```
30
```
"#;
        let cases = extract_sample_io_from_prompt(prompt);
        assert_eq!(cases.len(), 2, "got cases: {:?}", cases);
        assert_eq!(cases[0].input.trim(), "2 3");
        assert_eq!(cases[0].output.trim(), "5");
        assert_eq!(cases[1].input.trim(), "10 20");
        assert_eq!(cases[1].output.trim(), "30");
    }

    #[test]
    fn test_python_sandbox_pass_fail_and_tle() {
        let spec = CodeVerifySpec {
            lang: Some(CodeLang::Python),
            io_cases: vec![
                IoTestCase { input: "2 3\n".into(), output: "5\n".into() },
                IoTestCase { input: "10 20\n".into(), output: "30\n".into() },
            ],
            test_code: None,
            max_rounds: 2,
            timeout_s: 1.5,
        };
        let ok_code = "a, b = map(int, input().split())\nprint(a + b)\n";
        let ev_ok = evaluate_candidate(CodeLang::Python, ok_code, &spec);
        assert!(ev_ok.all_passed, "expected pass: {:?}", ev_ok);
        assert_eq!(ev_ok.passed_tests, 2);

        let bad_code = "a, b = map(int, input().split())\nprint(a - b)\n";
        let ev_bad = evaluate_candidate(CodeLang::Python, bad_code, &spec);
        assert!(!ev_bad.all_passed);
        assert_eq!(ev_bad.passed_tests, 0);
        assert!(ev_bad.summary.contains("Wrong Answer"));

        let tle_code = "while True:\n    pass\n";
        let ev_tle = evaluate_candidate(CodeLang::Python, tle_code, &spec);
        assert!(!ev_tle.all_passed);
        assert_eq!(ev_tle.cases[0].status, "TLE");
    }

    #[test]
    fn test_rust_sandbox_unit_tests() {
        let spec = CodeVerifySpec {
            lang: Some(CodeLang::Rust),
            io_cases: Vec::new(),
            test_code: Some(
                "#[cfg(test)] mod t { use super::*; #[test] fn ok() { assert_eq!(add(2, 3), 5); } }".into(),
            ),
            max_rounds: 2,
            timeout_s: 3.0,
        };
        let ok_rs = "pub fn add(a: i32, b: i32) -> i32 { a + b }";
        let ev = evaluate_candidate(CodeLang::Rust, ok_rs, &spec);
        assert!(ev.all_passed, "expected rust test pass: {:?}", ev);

        let bad_rs = "pub fn add(a: i32, b: i32) -> i32 { a - b }";
        let ev_bad = evaluate_candidate(CodeLang::Rust, bad_rs, &spec);
        assert!(ev_bad.compiled);
        assert!(!ev_bad.all_passed);
    }
}
