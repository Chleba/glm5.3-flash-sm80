//! Generic Execution-in-the-Loop Code Verifier & Self-Debug Engine (`-verify` & `/v1/code/verify`),
//! powered by `infer_kit::sandbox` (Landlock LSM + Seccomp-BPF + rlimits + killpg) and
//! parameterized over `infer_kit::InferenceBackend`.

use crate::backend::{BackendMessage, DeepResult, GenParams, InferenceBackend};
use crate::budget::compute_think_budget;
use crate::orchestrator::{extract_prompt_preview, OrchestrationTracker, RunGuard};
use crate::sandbox::{run_sandboxed, SandboxMode, SandboxRunConfig, TempDirGuard};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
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
    pub sandbox_mode: SandboxMode,
}

impl Default for CodeVerifySpec {
    fn default() -> Self {
        Self {
            lang: None,
            io_cases: Vec::new(),
            test_code: None,
            max_rounds: 3,
            timeout_s: 3.0,
            sandbox_mode: SandboxMode::Auto,
        }
    }
}

pub struct VerifiedSolveResult {
    pub deep: DeepResult,
    pub eval: VerifyEval,
    pub rounds_used: usize,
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
    let mut parts = vec![
        "/usr/local/bin".to_string(),
        "/usr/bin".to_string(),
        "/bin".to_string(),
    ];
    if let Ok(home) = std::env::var("HOME") {
        let cb = format!("{}/.cargo/bin", home);
        if Path::new(&cb).is_dir() {
            parts.insert(0, cb);
        }
    }
    parts.join(":")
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
                let is_float_tok = x.contains('.')
                    || y.contains('.')
                    || x.contains('e')
                    || x.contains('E')
                    || y.contains('e')
                    || y.contains('E');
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

pub fn extract_code_and_lang(response: &str, hint: Option<CodeLang>) -> (CodeLang, String) {
    let blocks = extract_fenced_blocks(response);
    let is_py_tag = |t: &str| matches!(t, "python" | "python3" | "py");
    let is_rs_tag = |t: &str| matches!(t, "rust" | "rs");

    if let Some(pref) = hint {
        for (tag, body) in blocks.iter().rev() {
            if (pref == CodeLang::Python && is_py_tag(tag)) || (pref == CodeLang::Rust && is_rs_tag(tag)) {
                return (pref, body.clone());
            }
        }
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

    let read_block = |start_idx: usize| -> (String, usize) {
        let mut i = start_idx;
        while i < lines.len() && lines[i].trim().is_empty() {
            i += 1;
        }
        if i >= lines.len() {
            return (String::new(), i);
        }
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
        if is_header(lines[i], "in") {
            let header_lc = lines[i].trim().trim_start_matches('#').trim().to_ascii_lowercase();
            let is_strict_sample = header_lc.starts_with("sample input") || header_lc.starts_with("example input");
            let (in_body, mut next_i) = read_block(i + 1);
            let looks_like_prose = !is_strict_sample
                && (in_body.contains("Standard Input")
                    || in_body.contains("first line")
                    || in_body.contains("following format")
                    || in_body.len() > 2000);
            if !in_body.trim().is_empty() && !looks_like_prose {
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
    cases.truncate(8);
    cases
}

/// Evaluate a candidate's extracted code in our kernel-hardened Landlock+Seccomp+rlimit sandbox.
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

    let tmp = match TempDirGuard::new("infer_kit_vfy") {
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

    let py_mem: u64 = 1024 * 1024 * 1024; // 1 GiB virtual address cap
    let safe_path = "/usr/local/bin:/usr/bin:/bin".to_string();

    // 1. Syntax check (`python3 -I -m py_compile solution.py`)
    let comp = run_sandboxed(&SandboxRunConfig {
        mode: spec.sandbox_mode,
        workdir: dir,
        program: "python3",
        args: &["-I", "-m", "py_compile", "solution.py"],
        stdin_data: None,
        timeout_s: 5.0,
        mem_limit_bytes: py_mem,
        max_open_files: 64,
        extra_ro_dirs: &[],
        extra_env: &[],
        safe_path: safe_path.clone(),
    });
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
            let res = run_sandboxed(&SandboxRunConfig {
                mode: spec.sandbox_mode,
                workdir: dir,
                program: "python3",
                args: &["-I", "solution.py"],
                stdin_data: Some(&tc.input),
                timeout_s: spec.timeout_s,
                mem_limit_bytes: py_mem,
                max_open_files: 64,
                extra_ro_dirs: &[],
                extra_env: &[],
                safe_path: safe_path.clone(),
            });
            match res {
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
            let res = run_sandboxed(&SandboxRunConfig {
                mode: spec.sandbox_mode,
                workdir: dir,
                program: "python3",
                args: &["-I", "test_harness.py"],
                stdin_data: None,
                timeout_s: spec.timeout_s.max(5.0),
                mem_limit_bytes: py_mem,
                max_open_files: 64,
                extra_ro_dirs: &[],
                extra_env: &[],
                safe_path: safe_path.clone(),
            });
            match res {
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

    // 4. Fallback: self-tests if present, else syntax verified
    if cases.is_empty() {
        let has_self_asserts = code.contains("if __name__") && code.contains("assert ");
        if has_self_asserts {
            let res = run_sandboxed(&SandboxRunConfig {
                mode: spec.sandbox_mode,
                workdir: dir,
                program: "python3",
                args: &["-I", "solution.py"],
                stdin_data: Some(""),
                timeout_s: spec.timeout_s,
                mem_limit_bytes: py_mem,
                max_open_files: 64,
                extra_ro_dirs: &[],
                extra_env: &[],
                safe_path,
            });
            match res {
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
    let compile_mem: u64 = 4u64 * 1024 * 1024 * 1024;
    let run_mem: u64 = 1024 * 1024 * 1024;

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

    // Expose ONLY read-only toolchain dirs during `rustc` compilation (NEVER during execution of compiled binary!)
    let mut rustc_env: Vec<(&str, String)> = Vec::new();
    let mut rustc_ro_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(rh) = std::env::var("RUSTUP_HOME") {
        rustc_ro_dirs.push(PathBuf::from(&rh));
        rustc_env.push(("RUSTUP_HOME", rh));
    } else if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(&home).join(".rustup");
        if p.exists() {
            rustc_ro_dirs.push(p.clone());
        }
        rustc_env.push(("RUSTUP_HOME", p.display().to_string()));
    }
    if let Ok(ch) = std::env::var("CARGO_HOME") {
        rustc_ro_dirs.push(PathBuf::from(&ch));
        rustc_env.push(("CARGO_HOME", ch));
    } else if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(&home).join(".cargo");
        if p.exists() {
            rustc_ro_dirs.push(p.clone());
        }
        rustc_env.push(("CARGO_HOME", p.display().to_string()));
    }

    let comp = run_sandboxed(&SandboxRunConfig {
        mode: spec.sandbox_mode,
        workdir: dir,
        program: &rustc,
        args: &compile_args,
        stdin_data: None,
        timeout_s: 15.0,
        mem_limit_bytes: compile_mem,
        max_open_files: 256,
        extra_ro_dirs: &rustc_ro_dirs,
        extra_env: &rustc_env,
        safe_path: safe_path_env(),
    });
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
    let bin_safe_path = "/usr/local/bin:/usr/bin:/bin".to_string();

    if run_as_test_bin {
        let res = run_sandboxed(&SandboxRunConfig {
            mode: spec.sandbox_mode,
            workdir: dir,
            program: &bin_str,
            args: &["--nocapture"],
            stdin_data: None,
            timeout_s: spec.timeout_s.max(5.0),
            mem_limit_bytes: run_mem,
            max_open_files: 64,
            extra_ro_dirs: &[],
            extra_env: &[],
            safe_path: bin_safe_path,
        });
        match res {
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
            let res = run_sandboxed(&SandboxRunConfig {
                mode: spec.sandbox_mode,
                workdir: dir,
                program: &bin_str,
                args: &[],
                stdin_data: Some(&tc.input),
                timeout_s: spec.timeout_s,
                mem_limit_bytes: run_mem,
                max_open_files: 64,
                extra_ro_dirs: &[],
                extra_env: &[],
                safe_path: bin_safe_path.clone(),
            });
            match res {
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

pub fn auto_spec_from_messages(messages: &[BackendMessage], sandbox_mode: SandboxMode) -> CodeVerifySpec {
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
        sandbox_mode,
    }
}

fn eval_short_status(ev: &VerifyEval) -> String {
    if ev.all_passed {
        return "PASS".to_string();
    }
    if !ev.compiled {
        return "COMPILE_ERR".to_string();
    }
    ev.cases
        .iter()
        .find(|c| !c.passed)
        .map(|c| c.status.clone())
        .unwrap_or_else(|| "FAIL".to_string())
}

fn describe_verify_spec(spec: &CodeVerifySpec) -> String {
    match (spec.test_code.is_some(), spec.io_cases.len()) {
        (true, 0) => "test script".to_string(),
        (true, n) => format!("script + {} I/O", n),
        (false, 0) => "syntax / compile".to_string(),
        (false, 1) => "1 sample I/O".to_string(),
        (false, n) => format!("{} sample I/O", n),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_execution_verify<B: InferenceBackend>(
    backend: &B,
    messages: &[BackendMessage],
    spec: &CodeVerifySpec,
    raw_effort: Option<&str>,
    think_budget_override: Option<usize>,
    max_new: usize,
    model_name: &str,
    tracker: Option<&Arc<OrchestrationTracker>>,
    mut on_final_tokens: impl FnMut(&[i32]) -> bool,
) -> Result<VerifiedSolveResult, String> {
    if spec.sandbox_mode == SandboxMode::Off {
        return Err("execution verification is disabled (--sandbox off)".to_string());
    }
    backend.record_deep_request();

    let eff_req = raw_effort.unwrap_or("high");
    let (norm_effort, _) = backend.normalize_effort(Some(eff_req), true);
    let max_rounds = spec.max_rounds.clamp(1, 5);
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

    let tests_desc = describe_verify_spec(spec);
    let guard = RunGuard::from_opt(
        tracker,
        model_name,
        "execution-verify",
        "VERIFY",
        false,
        norm_effort,
        greedy_think_cap,
        0,
        extract_prompt_preview(messages),
        "Prefilling problem prompt once on primary KV slot...",
        vec![
            ("prefill", "Single Prefill"),
            ("clone", "GPU KV Clone"),
            ("r1_gen", "R1 Parallel 2-Path"),
            ("r1_eval", "R1 Sandbox Verify"),
        ],
    );
    guard.set_verify_meta(spec.lang.map(|l| l.label()), Some(tests_desc.clone()), 1, max_rounds);

    let prep = backend.prepare_prompt(messages, Some(eff_req), true)?;
    let plen = backend.prompt_len(&prep);
    if plen + max_new + 128 > backend.max_seq_per_slot() {
        guard.fail("prompt exceeds slot context length");
        return Err("prompt exceeds slot context length".to_string());
    }
    guard.set_prompt_info(plen, 0, greedy_think_cap);

    let mut primary_slot = backend.acquire_slot(&prep, true);
    let slot0 = backend.slot_id(&primary_slot);
    guard.update_stage("prefill", "active", format!("Slot {} · {} tok", slot0, plen), None);
    let t_pre = Instant::now();
    let (pre_state, pre_meta) = backend.prefill_only(&mut primary_slot, &prep, true, true)?;
    let pre_ms = t_pre.elapsed().as_millis() as u64;
    guard.set_prompt_info(plen, pre_meta.cached_tokens, greedy_think_cap);
    guard.update_stage(
        "prefill",
        "done",
        format!("Slot {} · {}/{} cached", slot0, pre_meta.cached_tokens, plen),
        Some(pre_ms),
    );

    guard.set_phase("Cloning GPU KV + recurrent prefix for 2-path Round 1...");
    guard.update_stage("clone", "active", "GPU D2D prefix clone", None);
    let t_clone = Instant::now();
    let mut extra1 = backend.try_acquire_extra_slot();
    let mut slot1_opt: Option<usize> = None;
    if let Some(ref mut e1) = extra1 {
        if backend.clone_slot_prefix(&primary_slot, e1, &prep, &pre_meta, false).is_err() {
            extra1 = None;
        } else {
            slot1_opt = Some(backend.slot_id(e1));
            guard.inc_kv_clone();
        }
    }
    let clone_us = t_clone.elapsed().as_micros();
    if let Some(s1) = slot1_opt {
        let lbl = if clone_us < 1000 {
            format!("Slot {} → Slot {} ({:.2}ms D2D)", slot0, s1, clone_us as f64 / 1000.0)
        } else {
            format!("Slot {} → Slot {} ({}ms)", slot0, s1, clone_us / 1000)
        };
        guard.update_stage("clone", "done", lbl.clone(), Some((clone_us / 1000) as u64));
        guard.event("clone", format!("R1 KV clone {} ({}, up to {} rounds)", lbl, tests_desc, max_rounds));
    } else {
        guard.update_stage("clone", "warn", "No free sibling slot — 1-path R1", Some(0));
    }

    let p_greedy = GenParams::greedy(greedy_think_cap);
    let p_alt = GenParams {
        temperature: 0.35,
        top_p: 0.90,
        min_p: 0.06,
        top_k: 48,
        repetition_penalty: 1.02,
        seed: Some(0xE1EC_501F_1234_0001u64 ^ (plen as u64)),
        think_budget: alt_think_cap,
    };

    guard.set_phase(if let Some(s1) = slot1_opt {
        format!("Round 1/{}: Decoding 2 parallel solutions on Slot {} & Slot {}...", max_rounds, slot0, s1)
    } else {
        format!("Round 1/{}: Decoding solution on Slot {}...", max_rounds, slot0)
    });
    guard.update_stage(
        "r1_gen",
        "active",
        if let Some(s1) = slot1_opt {
            format!("Slot {} & Slot {} racing", slot0, s1)
        } else {
            format!("Slot {} (1 path)", slot0)
        },
        None,
    );
    let ctr0 = guard.start_path(
        "r1_p1",
        "R1 Path 1 · Greedy Spec",
        "primary",
        Some(slot0),
        "T=0.0 · Spec Decode",
        greedy_think_cap,
    );
    let ctr1 = slot1_opt.map(|s1| {
        guard.start_path(
            "r1_p2",
            "R1 Path 2 · Diverse Explorer",
            "parallel",
            Some(s1),
            "T=0.35 · min_p=0.06 · top_k=48",
            alt_think_cap,
        )
    });

    let t_r1 = Instant::now();
    let (res0, res1) = std::thread::scope(|s| {
        let prep_r = &prep;
        let pre_r = &pre_state;
        let guard_ref = &guard;
        let h0 = s.spawn(move || {
            backend.record_deep_candidate();
            let t0 = Instant::now();
            let mut cb0 = |toks: &[i32]| {
                ctr0.add(toks.len());
                true
            };
            let out = backend.decode_from_prefilled(
                &mut primary_slot,
                prep_r,
                pre_r,
                cand_budget,
                &p_greedy,
                &mut cb0,
            )?;
            let ms = t0.elapsed().as_millis() as u64;
            let raw = backend.decode_tokens(&out.gen_ids)?;
            guard_ref.finish_path("r1_p1", "done", out.gen_ids.len(), ms, "Queued for sandbox");
            Ok::<_, String>((primary_slot, out, raw))
        });

        let h1 = extra1.map(|mut slot1| {
            let c1 = ctr1.unwrap_or_default();
            s.spawn(move || {
                backend.record_deep_candidate();
                let t1 = Instant::now();
                let mut cb1 = |toks: &[i32]| {
                    c1.add(toks.len());
                    true
                };
                let out = backend.decode_from_prefilled(
                    &mut slot1,
                    prep_r,
                    pre_r,
                    cand_budget,
                    &p_alt,
                    &mut cb1,
                )?;
                let ms = t1.elapsed().as_millis() as u64;
                let raw = backend.decode_tokens(&out.gen_ids)?;
                guard_ref.finish_path("r1_p2", "done", out.gen_ids.len(), ms, "Queued for sandbox");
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
    let r1_gen_ms = t_r1.elapsed().as_millis() as u64;

    let (mut primary_slot, out0, raw0) = res0?;
    let mut total_comp_tokens = out0.gen_ids.len();
    let (reason0, vis0) = backend.split_reasoning(&raw0, true);
    let (lang0, code0) = extract_code_and_lang(&vis0, spec.lang);

    let cand1_opt = match res1 {
        Some(Ok((out1, raw1))) => {
            total_comp_tokens += out1.gen_ids.len();
            let (r1, v1) = backend.split_reasoning(&raw1, true);
            let (l1, c1) = extract_code_and_lang(&v1, spec.lang);
            Some((out1, raw1, r1, v1, l1, c1))
        }
        _ => None,
    };
    guard.update_stage(
        "r1_gen",
        "done",
        if let Some((ref o1, _, _, _, _, _)) = cand1_opt {
            format!("P1 {} tok · P2 {} tok", out0.gen_ids.len(), o1.gen_ids.len())
        } else {
            format!("P1 {} tok", out0.gen_ids.len())
        },
        Some(r1_gen_ms),
    );
    guard.set_verify_meta(Some(lang0.label()), None, 1, max_rounds);

    guard.set_phase(format!(
        "Round 1/{}: Executing hardened {} sandbox ({}) on candidate(s)...",
        max_rounds,
        lang0.label(),
        tests_desc
    ));
    guard.update_stage("r1_eval", "active", format!("{} · {}", lang0.label(), tests_desc), None);
    let t_eval1 = Instant::now();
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
    let eval1_ms = t_eval1.elapsed().as_millis() as u64;
    guard.inc_sandbox_run();
    if eval1_opt.is_some() {
        guard.inc_sandbox_run();
    }

    let st0 = eval_short_status(&eval0);
    guard.update_path_eval(
        "r1_p1",
        if eval0.all_passed { "done" } else { "failed" },
        None,
        Some(eval0.passed_tests),
        Some(eval0.total_tests),
        Some(st0.clone()),
        format!("{} {}/{} ({})", eval0.lang.label(), eval0.passed_tests, eval0.total_tests, st0),
    );
    if let Some(ref e1) = eval1_opt {
        let st1 = eval_short_status(e1);
        guard.update_path_eval(
            "r1_p2",
            if e1.all_passed { "done" } else { "failed" },
            None,
            Some(e1.passed_tests),
            Some(e1.total_tests),
            Some(st1.clone()),
            format!("{} {}/{} ({})", e1.lang.label(), e1.passed_tests, e1.total_tests, st1),
        );
    }

    let r1_eval_summary = if let Some(ref e1) = eval1_opt {
        format!(
            "P1 {}/{} {} · P2 {}/{} {}",
            eval0.passed_tests,
            eval0.total_tests,
            st0,
            e1.passed_tests,
            e1.total_tests,
            eval_short_status(e1)
        )
    } else {
        format!("P1 {}/{} {}", eval0.passed_tests, eval0.total_tests, st0)
    };
    guard.event("sandbox", format!("R1 Sandbox ({}, {}ms): {}", lang0.label(), eval1_ms, r1_eval_summary));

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
        backend.record_deep_consensus_skip();
        guard.inc_verify_pass_r1();
        guard.update_stage("r1_eval", "pass", r1_eval_summary, Some(eval1_ms));
        let win_id = if best_from_primary { "r1_p1" } else { "r1_p2" };
        let lose_id = if best_from_primary { "r1_p2" } else { "r1_p1" };
        guard.update_path_eval(win_id, "winner", None, None, None, None, "100% verified in Round 1 (early exit!)");
        guard.update_path_eval(lose_id, "eliminated", None, None, None, None, "");
        guard.event(
            "pass",
            format!("100% green ({}/{}) in Round 1 -> early exit (0 repair turns)", best_eval.passed_tests, best_eval.total_tests),
        );
        let _ = on_final_tokens(&best_ids);
        guard.complete(
            format!(
                "Verified {}/{} PASS in Round 1 ({})",
                best_eval.passed_tests,
                best_eval.total_tests,
                if best_from_primary { "Path 1" } else { "Path 2" }
            ),
            total_comp_tokens,
            pre_meta.cached_tokens,
        );
        return Ok(VerifiedSolveResult {
            deep: DeepResult {
                raw_text: best_raw,
                completion_tokens: total_comp_tokens,
                finish_reason: best_fin,
                cached_tokens: pre_meta.cached_tokens,
                started_think: true,
                meta_reasoning_prefix: String::new(),
            },
            eval: best_eval,
            rounds_used,
        });
    }

    guard.update_stage("r1_eval", "warn", r1_eval_summary, Some(eval1_ms));

    let mut conv_msgs = messages.to_vec();
    let mut cur_vis = best_vis.clone();
    let mut cur_reason = best_reason.clone();
    let mut cur_eval = best_eval.clone();
    let mut first_repair_preserves_live_kv = best_from_primary;
    let mut best_path_id = if best_from_primary { "r1_p1".to_string() } else { "r1_p2".to_string() };

    for round in 2..=max_rounds {
        conv_msgs.push(BackendMessage {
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
        conv_msgs.push(BackendMessage {
            role: "user".to_string(),
            content: serde_json::Value::String(feedback),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });

        let rep_prep = backend.prepare_prompt(&conv_msgs, Some(eff_req), true)?;
        if backend.prompt_len(&rep_prep) + max_new + 64 > backend.max_seq_per_slot() {
            guard.event("warn", format!("Stopped before Round {}: context limit reached", round));
            break;
        }

        rounds_used = round;
        backend.record_deep_refinement();
        guard.inc_judge_synthesis();
        let rep_think_cap = compute_think_budget(
            cand_budget,
            Some(eff_req),
            norm_effort,
            false,
            think_budget_override,
        )
        .map(|c| if c == 0 { 0 } else { (c * 75 / 100).clamp(512, 8192) });

        let rep_key = format!("r{}_repair", round);
        let eval_key = format!("r{}_eval", round);
        let path_id = format!("repair_r{}", round);
        let prev_status = eval_short_status(&cur_eval);

        guard.set_verify_meta(Some(cur_eval.lang.label()), None, round, max_rounds);
        guard.set_phase(format!(
            "Round {}/{}: Live-KV self-debug repair (fixing {}/{} {}) on Slot {}...",
            round, max_rounds, cur_eval.passed_tests, cur_eval.total_tests, prev_status, slot0
        ));
        guard.upsert_stage(
            &rep_key,
            &format!("R{} Live-KV Repair", round),
            "active",
            format!("Fixing {} ({}/{})", prev_status, cur_eval.passed_tests, cur_eval.total_tests),
            None,
        );
        guard.upsert_stage(&eval_key, &format!("R{} Sandbox", round), "pending", "", None);
        guard.event(
            "repair",
            format!(
                "Round {}/{}: feeding {}/{} {} error diff into Live-KV self-debug on Slot {}",
                round, max_rounds, cur_eval.passed_tests, cur_eval.total_tests, prev_status, slot0
            ),
        );

        let rep_ctr = guard.start_path(
            &path_id,
            &format!("Repair R{} · Live-KV Debug", round),
            "repair",
            Some(slot0),
            "T=0.0 · Live-KV error feedback",
            rep_think_cap,
        );
        let rep_params = GenParams::greedy(rep_think_cap);
        let t_rep = Instant::now();
        let mut rep_cb = |toks: &[i32]| {
            rep_ctr.add(toks.len());
            true
        };
        let rep_out = backend.generate_slot(&mut primary_slot, &rep_prep, cand_budget, &rep_params, &mut rep_cb)?;
        let rep_ms = t_rep.elapsed().as_millis() as u64;
        total_comp_tokens += rep_out.gen_ids.len();
        guard.finish_path(&path_id, "done", rep_out.gen_ids.len(), rep_ms, "Running sandbox verification...");
        guard.update_stage(&rep_key, "done", format!("{} tok patch", rep_out.gen_ids.len()), Some(rep_ms));

        let rep_raw = backend.decode_tokens(&rep_out.gen_ids)?;
        let (rep_reason, rep_vis) = backend.split_reasoning(&rep_raw, true);
        let (rep_lang, rep_code) = extract_code_and_lang(&rep_vis, spec.lang.or(Some(cur_eval.lang)));

        guard.set_phase(format!("Round {}/{}: Re-running {} sandbox tests...", round, max_rounds, rep_lang.label()));
        guard.update_stage(&eval_key, "active", format!("{} · {}", rep_lang.label(), tests_desc), None);
        let t_reval = Instant::now();
        let rep_eval = evaluate_candidate(rep_lang, &rep_code, spec);
        let reval_ms = t_reval.elapsed().as_millis() as u64;
        guard.inc_sandbox_run();

        let rep_st = eval_short_status(&rep_eval);
        guard.update_path_eval(
            &path_id,
            if rep_eval.all_passed { "winner" } else { "done" },
            None,
            Some(rep_eval.passed_tests),
            Some(rep_eval.total_tests),
            Some(rep_st.clone()),
            format!("{} {}/{} ({})", rep_eval.lang.label(), rep_eval.passed_tests, rep_eval.total_tests, rep_st),
        );
        guard.update_stage(
            &eval_key,
            if rep_eval.all_passed {
                "pass"
            } else if rep_eval.passed_tests > best_eval.passed_tests {
                "warn"
            } else {
                "fail"
            },
            format!("{}/{} {}", rep_eval.passed_tests, rep_eval.total_tests, rep_st),
            Some(reval_ms),
        );
        guard.event(
            if rep_eval.all_passed { "pass" } else { "sandbox" },
            format!(
                "R{} Sandbox ({}ms): {}/{} {} {}",
                round,
                reval_ms,
                rep_eval.passed_tests,
                rep_eval.total_tests,
                rep_st,
                if rep_eval.all_passed { "-> FIXED!" } else { "" }
            ),
        );

        cur_vis = rep_vis.clone();
        cur_reason = rep_reason;
        cur_eval = rep_eval.clone();

        if rep_eval.rank_score() >= best_eval.rank_score() {
            best_eval = rep_eval;
            best_vis = rep_vis;
            best_fin = rep_out.finish_reason;
            best_path_id = path_id;
        }
        if best_eval.all_passed {
            break;
        }
    }

    let clean_raw = compose_clean_raw(best_reason.as_deref(), &best_vis);
    if let Ok(clean_ids) = backend.encode_text(&clean_raw) {
        let _ = on_final_tokens(&clean_ids);
    }

    guard.update_path_eval(&best_path_id, "winner", None, None, None, None, "");
    if best_eval.all_passed {
        guard.inc_verify_pass_repaired();
        guard.complete(
            format!("Self-debugged to {}/{} PASS in Round {}", best_eval.passed_tests, best_eval.total_tests, rounds_used),
            total_comp_tokens,
            pre_meta.cached_tokens,
        );
    } else {
        guard.inc_verify_failed();
        guard.complete(
            format!(
                "Best {}/{} ({}) after {} rounds",
                best_eval.passed_tests,
                best_eval.total_tests,
                eval_short_status(&best_eval),
                rounds_used
            ),
            total_comp_tokens,
            pre_meta.cached_tokens,
        );
    }

    Ok(VerifiedSolveResult {
        deep: DeepResult {
            raw_text: clean_raw,
            completion_tokens: total_comp_tokens,
            finish_reason: best_fin,
            cached_tokens: pre_meta.cached_tokens,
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

### Sample Input 1
2 3

### Sample Output 1
5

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
            sandbox_mode: SandboxMode::Auto,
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
            sandbox_mode: SandboxMode::Auto,
        };
        let ok_rs = "pub fn add(a: i32, b: i32) -> i32 { a + b }";
        let ev = evaluate_candidate(CodeLang::Rust, ok_rs, &spec);
        assert!(ev.all_passed, "expected rust test pass: {:?}", ev);

        let bad_rs = "pub fn add(a: i32, b: i32) -> i32 { a - b }";
        let ev_bad = evaluate_candidate(CodeLang::Rust, bad_rs, &spec);
        assert!(ev_bad.compiled);
        assert!(!ev_bad.all_passed);

        // Adversarial test: compiled Rust binary must be blocked from reading /etc/passwd, /home, and opening TCP sockets!
        let attack_spec = CodeVerifySpec {
            lang: Some(CodeLang::Rust),
            io_cases: vec![IoTestCase { input: "".into(), output: "ALL_BLOCKED\n".into() }],
            test_code: None,
            max_rounds: 1,
            timeout_s: 3.0,
            sandbox_mode: SandboxMode::Auto,
        };
        let attack_rs = r#"
use std::fs;
use std::net::TcpStream;
fn main() {
    assert!(fs::read_to_string("/etc/passwd").is_err(), "escaped /etc/passwd!");
    assert!(fs::read_dir("/home").is_err(), "escaped /home!");
    assert!(TcpStream::connect("127.0.0.1:8000").is_err(), "escaped TCP network!");
    println!("ALL_BLOCKED");
}
"#;
        let ev_atk = evaluate_candidate(CodeLang::Rust, attack_rs, &attack_spec);
        assert!(ev_atk.all_passed, "Rust binary sandbox check failed: {:?}", ev_atk);
    }
}
