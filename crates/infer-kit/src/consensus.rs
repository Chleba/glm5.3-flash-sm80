//! Smart Consensus Fast-Path & Agent Anti-Loop Scoring.
//!
//! Consensus detection compares parallel candidates semantically without sacrificing safety:
//! 1. **Tool calls (`has_tools`)**: exact tool names + canonical JSON arguments + clean text.
//! 2. **Math / STEM `\boxed{...}`**: balanced-brace extraction of the final `\boxed{...}` answer
//!    with safe normalization (whitespace, `$`, `\text{}`, numeric commas, integer leading zeros).
//!    When both independent paths derive the exact same `\boxed{answer}`, the Live-KV Judge is
//!    skipped even if surrounding explanation prose differs!
//! 3. **Fenced code blocks**: extracts the primary fenced code block (` ```lang ... ``` `) and
//!    normalizes CRLF/trailing whitespace while preserving exact code tokens & indentation.
//! 4. **Fallback exact text**: trimmed line-by-line visible text.

use crate::backend::{BackendMessage, ParsedToolCalls};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsensusKey {
    /// `"tools"` | `"boxed"` | `"code"` | `"text"`
    pub kind: &'static str,
    pub key: String,
    /// Human-readable short summary for dashboard/logs (e.g. `\boxed{70}` or `python code`).
    pub display: String,
}

/// Extract all `\boxed{...}` payloads using balanced brace parsing.
pub fn extract_boxed_all(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let marker = b"\\boxed{";
    let mut i = 0usize;
    while i + marker.len() <= bytes.len() {
        if &bytes[i..i + marker.len()] == marker {
            let start = i + marker.len();
            let mut depth = 1usize;
            let mut j = start;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            if depth == 0 {
                out.push(text[start..j - 1].trim().to_string());
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Safely normalize a `\boxed{...}` payload for exact math consensus matching.
/// Preserves mathematical structure (fractions, signs, radicals, symbols) while smoothing
/// purely formatting differences (`\text{70}` vs `70`, `1,024` vs `1024`, `042` vs `42`, `$42$`).
pub fn normalize_boxed_payload(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    // Strip wrapping $...$
    while s.starts_with('$') && s.ends_with('$') && s.len() >= 2 {
        s = s[1..s.len() - 1].trim().to_string();
    }
    // Unwrap outer \text{...} or \mathrm{...} or \mathbf{...}
    for prefix in ["\\text{", "\\mathrm{", "\\mathbf{", "\\textbf{"] {
        if s.starts_with(prefix) && s.ends_with('}') {
            let inner = &s[prefix.len()..s.len() - 1];
            if !inner.contains('}') {
                s = inner.trim().to_string();
            }
        }
    }
    // Collapse whitespace
    let compact: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    // Pure integer normalization: strip grouping commas and leading zeros (e.g. "042" -> "42", "1,024" -> "1024")
    let no_commas = compact.replace(',', "");
    let unsigned = no_commas.strip_prefix('+').unwrap_or(&no_commas);
    if !unsigned.is_empty() && unsigned.bytes().all(|b| b.is_ascii_digit()) {
        let trimmed = unsigned.trim_start_matches('0');
        return if trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        };
    }
    if let Some(neg) = unsigned.strip_prefix('-') {
        if !neg.is_empty() && neg.bytes().all(|b| b.is_ascii_digit()) {
            let trimmed = neg.trim_start_matches('0');
            return if trimmed.is_empty() {
                "0".to_string()
            } else {
                format!("-{}", trimmed)
            };
        }
    }
    // General LaTeX expression: remove spaces around operators/braces for harmless spacing parity
    compact.replace(" ", "")
}

/// Extract the primary (last substantive) fenced code block from markdown output.
/// Returns `Some((lang_lowercase, normalized_code))` when a closed fenced block exists.
pub fn extract_primary_fenced_code(text: &str) -> Option<(String, String)> {
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut in_fence = false;
    let mut cur_lang = String::new();
    let mut cur_lines: Vec<&str> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim_start();
        if !in_fence {
            if let Some(rest) = trimmed.strip_prefix("```") {
                in_fence = true;
                cur_lang = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                cur_lines.clear();
            }
        } else if trimmed.starts_with("```") {
            in_fence = false;
            let norm = normalize_code_lines(&cur_lines);
            if !norm.is_empty() {
                blocks.push((cur_lang.clone(), norm));
            }
        } else {
            cur_lines.push(line);
        }
    }

    // Only use fenced-code consensus when the output cleanly centers on code (1-2 blocks,
    // taking the last substantive block — avoids false consensus on multi-snippet tutorials).
    if blocks.len() == 1 {
        return blocks.pop();
    }
    None
}

fn normalize_code_lines(lines: &[&str]) -> String {
    let mut trimmed: Vec<&str> = lines.iter().map(|l| l.trim_end()).collect();
    while trimmed.first().map(|l| l.is_empty()).unwrap_or(false) {
        trimmed.remove(0);
    }
    while trimmed.last().map(|l| l.is_empty()).unwrap_or(false) {
        trimmed.pop();
    }
    trimmed.join("\n")
}

/// Compute a canonical consensus key for a candidate's visible output.
pub fn canonical_answer_key(visible: &str, has_tools: bool, parsed_tools: Option<&ParsedToolCalls>) -> ConsensusKey {
    if has_tools {
        if let Some(pt) = parsed_tools {
            if !pt.calls.is_empty() {
                let mut key = String::from("TOOLS:");
                let mut names = Vec::with_capacity(pt.calls.len());
                for c in &pt.calls {
                    let norm_args = serde_json::from_str::<serde_json::Value>(&c.arguments)
                        .ok()
                        .and_then(|v| serde_json::to_string(&v).ok())
                        .unwrap_or_else(|| c.arguments.clone());
                    key.push_str(&c.name);
                    key.push('(');
                    key.push_str(&norm_args);
                    key.push_str(");");
                    names.push(c.name.as_str());
                }
                if !pt.clean_content.is_empty() {
                    key.push_str("|TXT:");
                    key.push_str(pt.clean_content.trim());
                }
                return ConsensusKey {
                    kind: "tools",
                    key,
                    display: format!("tool {}", names.join("+")),
                };
            }
        }
    }

    // Priority A: Explicit \boxed{...} final answer (math / Olympiad / STEM)
    if !has_tools {
        let boxed = extract_boxed_all(visible);
        if let Some(last) = boxed.last() {
            let norm = normalize_boxed_payload(last);
            if !norm.is_empty() {
                let disp = if norm.chars().count() <= 24 {
                    format!("\\boxed{{{}}}", norm)
                } else {
                    "\\boxed{...}".to_string()
                };
                return ConsensusKey {
                    kind: "boxed",
                    key: format!("BOXED:{}", norm),
                    display: disp,
                };
            }
        }

        // Priority B: Single clean fenced code block (identical normalized code, ignoring wrapper prose!)
        if let Some((lang, code)) = extract_primary_fenced_code(visible) {
            let disp = if lang.is_empty() {
                "code block".to_string()
            } else {
                format!("{} code", lang)
            };
            return ConsensusKey {
                kind: "code",
                key: format!("CODE:{}:{}", lang, code),
                display: disp,
            };
        }
    }

    // Priority C: Exact trimmed visible text
    let text_key = visible
        .trim()
        .lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n");
    ConsensusKey {
        kind: "text",
        key: text_key,
        display: "exact text".to_string(),
    }
}

/// Extract canonical signature of the most recent assistant turn's tool calls (for anti-loop detection).
pub fn last_assistant_tool_signature(messages: &[BackendMessage]) -> Option<String> {
    for m in messages.iter().rev() {
        if m.role == "assistant" {
            let tcs = m.tool_calls.as_deref()?;
            if tcs.is_empty() {
                return None;
            }
            let mut sig = String::from("TOOLS:");
            for tc in tcs {
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let raw_args = fn_obj.get("arguments");
                let args_norm = match raw_args {
                    Some(serde_json::Value::String(s)) => {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
                            serde_json::to_string(&v).unwrap_or_else(|_| s.clone())
                        } else {
                            s.clone()
                        }
                    }
                    Some(v) => serde_json::to_string(v).unwrap_or_default(),
                    None => "{}".to_string(),
                };
                sig.push_str(name);
                sig.push('(');
                sig.push_str(&args_norm);
                sig.push_str(");");
            }
            return Some(sig);
        }
    }
    None
}

/// Check whether a candidate's parsed tool calls repeat the exact same tool call as the previous assistant turn.
pub fn is_duplicate_tool_call(parsed: &ParsedToolCalls, prev_sig: Option<&str>) -> bool {
    let Some(prev) = prev_sig else {
        return false;
    };
    if parsed.calls.is_empty() {
        return false;
    }
    let mut cur = String::from("TOOLS:");
    for c in &parsed.calls {
        let norm_args = serde_json::from_str::<serde_json::Value>(&c.arguments)
            .ok()
            .and_then(|v| serde_json::to_string(&v).ok())
            .unwrap_or_else(|| c.arguments.clone());
        cur.push_str(&c.name);
        cur.push('(');
        cur.push_str(&norm_args);
        cur.push_str(");");
    }
    cur == prev
}

/// Score an agent candidate (`has_tools == true`): prefers non-empty, valid tool calls/content,
/// cleanly closed `</think>`, and strongly penalizes repeating the exact previous tool call!
pub fn score_agent_candidate(
    raw: &str,
    visible: &str,
    finish_reason: &str,
    prev_tool_sig: Option<&str>,
    parsed: &ParsedToolCalls,
) -> i32 {
    let mut score = 0i32;
    if visible.trim().is_empty() {
        return -100;
    }
    if raw.contains("</think>") {
        score += 20;
    }
    if finish_reason == "stop" {
        score += 15;
    }
    if !parsed.calls.is_empty() {
        let all_valid_json = parsed
            .calls
            .iter()
            .all(|c| serde_json::from_str::<serde_json::Value>(&c.arguments).is_ok());
        if all_valid_json {
            score += 25;
        } else {
            score -= 30;
        }
        if is_duplicate_tool_call(parsed, prev_tool_sig) {
            score -= 80;
        } else {
            score += 15;
        }
    } else if !parsed.clean_content.is_empty() {
        if parsed.clean_content.contains("<tool_call>") {
            score -= 40;
        } else {
            score += 20;
        }
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ToolCallInfo;

    #[test]
    fn test_boxed_math_consensus_ignores_prose_and_formatting() {
        let p1 = "By modular arithmetic, $b \\in \\{10, 14, 46\\}$. Therefore the sum is $\\boxed{070}$.";
        let p2 = "Checking all divisors of $80$, we find $b-9 \\mid 80$ with $b>9$, giving \\boxed{\\text{70}}.";
        let k1 = canonical_answer_key(p1, false, None);
        let k2 = canonical_answer_key(p2, false, None);
        assert_eq!(k1.kind, "boxed");
        assert_eq!(k1.key, k2.key);
        assert_eq!(k1.display, "\\boxed{70}");

        // Divergent boxed answers must NOT match
        let p3 = "Thus the answer is \\boxed{71}.";
        let k3 = canonical_answer_key(p3, false, None);
        assert_ne!(k1.key, k3.key);

        // Nested braces in fractions work properly
        let f1 = "Answer: \\boxed{\\frac{3}{4}}";
        let f2 = "Final: \\boxed{ \\frac{3}{4} }";
        assert_eq!(canonical_answer_key(f1, false, None).key, canonical_answer_key(f2, false, None).key);
    }

    #[test]
    fn test_code_block_consensus_ignores_wrapper_prose() {
        let p1 = "Here is the optimal solution:\n```python\ndef add(a, b):\n    return a + b\n```\nHope this helps!";
        let p2 = "Below is a clean Python implementation:\n```python\n\ndef add(a, b):\n    return a + b   \n\n```";
        let k1 = canonical_answer_key(p1, false, None);
        let k2 = canonical_answer_key(p2, false, None);
        assert_eq!(k1.kind, "code");
        assert_eq!(k1.key, k2.key);

        let p3 = "```python\ndef add(a, b):\n    return a - b\n```";
        assert_ne!(k1.key, canonical_answer_key(p3, false, None).key);
    }

    #[test]
    fn test_agent_anti_loop_scoring() {
        let prev_msgs = vec![BackendMessage {
            role: "assistant".into(),
            content: serde_json::Value::Null,
            reasoning_content: None,
            tool_calls: Some(vec![serde_json::json!({
                "id": "c1",
                "type": "function",
                "function": { "name": "Bash", "arguments": "{\"command\":\"grep foo\"}" }
            })]),
            tool_call_id: None,
            name: None,
        }];
        let prev_sig = last_assistant_tool_signature(&prev_msgs);
        assert!(prev_sig.is_some());

        let dup_parsed = ParsedToolCalls {
            clean_content: String::new(),
            calls: vec![ToolCallInfo {
                name: "Bash".into(),
                arguments: "{\"command\":\"grep foo\"}".into(),
            }],
        };
        let new_parsed = ParsedToolCalls {
            clean_content: String::new(),
            calls: vec![ToolCallInfo {
                name: "Bash".into(),
                arguments: "{\"command\":\"cargo test\"}".into(),
            }],
        };
        let sc_dup = score_agent_candidate("thinking</think>x", "x", "stop", prev_sig.as_deref(), &dup_parsed);
        let sc_new = score_agent_candidate("thinking</think>x", "x", "stop", prev_sig.as_deref(), &new_parsed);
        assert!(sc_new > sc_dup + 50, "Expected progressing tool call ({}) to beat duplicate ({})", sc_new, sc_dup);
    }
}
