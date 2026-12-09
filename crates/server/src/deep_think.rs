//! Zero-Contamination Test-Time Intelligence Scaling Engine for GLM-5.3-Flash:
//! - `glm-5.3-flash`       : Fast single-pass DFlash2 K=7 + Adaptive Thinking-Budget Controller
//! - `glm-5.3-flash-think` :
//!     - Pure coding/chat (`!has_tools`): 2-pass Self-Verify & Refine (never leaks audit meta-talk!)
//!     - Agent tool loop (`has_tools`): High-effort solve with automatic anti-loop / malformed-tool recovery
//! - `glm-5.3-flash-pro`   :
//!     - Agent tool loop (`has_tools`): Parallel 2-path Best-of-N (`<0.5ms` GPU-local KV clone) with
//!       anti-duplicate-tool-call loop breaking + silent winner selection -> returns ONLY the winning
//!       candidate's pure, authentic first-person reasoning & tool call (ZERO meta-prompt leakage!).
//!     - Pure coding/chat (`!has_tools`): Parallel 2-path Differential Synthesis + Live-KV Cross-Examining
//!       Judge (keeps Path 1's clean reasoning so multi-turn chats are never polluted by judge meta-talk!).

use glm5_engine::chat::{
    format_chat_prompt_full, parse_tool_calls, split_reasoning, ChatMessage, Glm5Tokenizer,
    ToolArgTypes,
};
use glm5_engine::model::SamplingParams;
use glm5_engine::pipeline::{PipelineEngine, SlotLease};
use glm5_engine::vision::PreparedImage;
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntelligenceMode {
    Standard,
    SelfVerify,
    ParallelSynthesis,
    ExecutionVerify,
}

impl IntelligenceMode {
    pub fn from_model_name(model: Option<&str>) -> Self {
        let Some(raw) = model else {
            return IntelligenceMode::Standard;
        };
        let m = raw.trim().to_ascii_lowercase();
        if m.ends_with("-verify")
            || m.ends_with("-exec")
            || m.ends_with("-code-verify")
            || m.contains("exec-verify")
        {
            IntelligenceMode::ExecutionVerify
        } else if m.ends_with("-pro")
            || m.ends_with("-deep")
            || m.ends_with("-ultra")
            || m.ends_with("-neon")
            || m.contains("deep-think")
            || m.contains("parallel")
        {
            IntelligenceMode::ParallelSynthesis
        } else if m.ends_with("-think") || m.ends_with("-refine") {
            IntelligenceMode::SelfVerify
        } else {
            IntelligenceMode::Standard
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            IntelligenceMode::Standard => "standard",
            IntelligenceMode::SelfVerify => "self-verify",
            IntelligenceMode::ParallelSynthesis => "parallel-synthesis",
            IntelligenceMode::ExecutionVerify => "execution-verify",
        }
    }
}

/// Compute an adaptive thinking-token budget that allows deep uninterrupted mathematical/algorithmic
/// reasoning (up to 12K–20K tokens on high/max) while ALWAYS reserving enough tokens for the final
/// code/tool-call payload and keeping the pipeline's spiral-loop detector armed.
///
/// Passing `explicit_override == Some(0)` enables uncapped thinking (spiral-guard + minimal answer reserve).
pub fn compute_think_budget(
    max_new: usize,
    raw_effort: Option<&str>,
    norm_effort: &str,
    has_tools: bool,
    explicit_override: Option<usize>,
) -> Option<usize> {
    if max_new < 256 {
        return None;
    }
    if explicit_override == Some(0) {
        return Some(0);
    }
    let answer_reserve = if has_tools {
        if max_new <= 4096 {
            (max_new * 50 / 100).clamp(256, 2048)
        } else {
            (max_new * 40 / 100).clamp(2048, 8192)
        }
    } else if max_new <= 2048 {
        (max_new * 35 / 100).clamp(192, 768)
    } else if max_new <= 8192 {
        (max_new * 28 / 100).clamp(768, 2304)
    } else {
        (max_new * 25 / 100).clamp(2304, 4096)
    };
    let max_cap = max_new.saturating_sub(answer_reserve);
    if max_cap < 64 {
        return None;
    }

    let raw_lc = raw_effort.map(|s| s.trim().to_ascii_lowercase()).unwrap_or_default();
    let is_medium = matches!(raw_lc.as_str(), "medium" | "med" | "moderate");
    let eff_cap = if has_tools {
        if is_medium {
            3072
        } else {
            match norm_effort {
                "Low" => 1536,
                "High" => 6144,
                _ => 10240,
            }
        }
    } else if is_medium {
        6144
    } else {
        match norm_effort {
            "Low" => 2048,
            "High" => 12288,
            _ => 20480,
        }
    };

    let cap = explicit_override.unwrap_or(eff_cap).min(max_cap);
    if cap >= 64 { Some(cap) } else { None }
}

pub struct DeepResult {
    pub raw_text: String,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    pub cached_tokens: usize,
    pub started_think: bool,
    pub meta_reasoning_prefix: String,
}

/// Normalize a candidate's visible output (or parsed tool calls) for fast consensus detection.
fn canonical_answer_key(visible: &str, has_tools: bool, arg_types: &ToolArgTypes) -> String {
    if has_tools {
        let (clean, calls) = parse_tool_calls(visible, arg_types);
        if !calls.is_empty() {
            let mut key = String::from("TOOLS:");
            for c in &calls {
                key.push_str(&c.name);
                key.push('(');
                key.push_str(&c.arguments);
                key.push_str(");");
            }
            if !clean.is_empty() {
                key.push_str("|TXT:");
                key.push_str(clean.trim());
            }
            return key;
        }
    }
    visible
        .trim()
        .lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Extract canonical signature of the most recent assistant turn's tool calls (for anti-loop detection).
fn last_assistant_tool_signature(messages: &[ChatMessage]) -> Option<String> {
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

/// Check whether a candidate's visible output repeats the exact same tool call as the previous assistant turn.
fn is_duplicate_tool_call(visible: &str, prev_sig: Option<&str>, arg_types: &ToolArgTypes) -> bool {
    let Some(prev) = prev_sig else {
        return false;
    };
    let (_, calls) = parse_tool_calls(visible, arg_types);
    if calls.is_empty() {
        return false;
    }
    let mut cur = String::from("TOOLS:");
    for c in &calls {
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
fn score_agent_candidate(
    raw: &str,
    visible: &str,
    finish_reason: &str,
    prev_tool_sig: Option<&str>,
    arg_types: &ToolArgTypes,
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
    let (clean, calls) = parse_tool_calls(visible, arg_types);
    if !calls.is_empty() {
        // Valid parsed tool call(s)
        let all_valid_json = calls
            .iter()
            .all(|c| serde_json::from_str::<serde_json::Value>(&c.arguments).is_ok());
        if all_valid_json {
            score += 25;
        } else {
            score -= 30;
        }
        if is_duplicate_tool_call(visible, prev_tool_sig, arg_types) {
            // Heavily penalize repeating the exact same tool call from the previous turn!
            score -= 80;
        } else {
            score += 15;
        }
    } else if !clean.is_empty() {
        // Substantive final text response (no raw broken `<tool_call>` tag left behind)
        if clean.contains("<tool_call>") {
            score -= 40;
        } else {
            score += 20;
        }
    }
    score
}

/// Truncate a candidate snippet safely on UTF-8 char boundaries.
fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push_str("\n...[truncated]...");
    out
}

/// Rebuild a clean raw `<think>clean_reason</think>visible` string so we NEVER leak judge/audit meta-reasoning!
fn compose_clean_raw(clean_reason: Option<&str>, visible: &str) -> String {
    let mut s = String::new();
    if let Some(r) = clean_reason {
        s.push_str(r);
    }
    s.push_str("</think>");
    s.push_str(visible);
    s
}

/// `glm-5.3-flash-think`:
/// - For agent tool loops (`has_tools`): runs high-effort solve + automatic anti-loop / broken-tool recovery
///   returning pure authentic reasoning (ZERO fake user meta-prompts!).
/// - For pure coding/chat (`!has_tools`): 2-pass Self-Verify & Refine reusing `Live` KV cache (~100ms),
///   returning Pass 2's verified answer paired with clean reasoning (no audit meta-talk leaked!).
#[allow(clippy::too_many_arguments)]
pub fn run_self_verify<F>(
    pipeline: &Arc<PipelineEngine>,
    tokenizer: &Arc<Glm5Tokenizer>,
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    tool_choice: Option<&serde_json::Value>,
    raw_effort: Option<&str>,
    think_budget_override: Option<usize>,
    has_tools: bool,
    arg_types: &ToolArgTypes,
    max_new: usize,
    mut on_status_reasoning: F,
    mut on_final_tokens: impl FnMut(&[i32]) -> bool,
) -> Result<DeepResult, String>
where
    F: FnMut(&str) -> bool,
{
    let _ = &mut on_status_reasoning;
    pipeline.telemetry.deep_requests.fetch_add(1, Ordering::Relaxed);
    pipeline.telemetry.deep_candidates_run.fetch_add(1, Ordering::Relaxed);

    let eff_req = raw_effort.unwrap_or("high");
    let (norm_effort, _) = glm5_engine::chat::normalize_reasoning_effort(Some(eff_req), true);
    let (prompt1, images1) = format_chat_prompt_full(
        messages,
        tools,
        tool_choice,
        Some(eff_req),
        true,
        pipeline.vision_cfg.as_ref(),
    )?;
    let ids1 = tokenizer.encode(&prompt1)?;
    if ids1.len() + max_new + 64 > pipeline.max_seq_per_slot {
        return Err("prompt exceeds slot context length".to_string());
    }

    eprintln!(
        "[self-verify] Pass 1 (prompt={} tok, max_new={}, effort={}, tools={})",
        ids1.len(), max_new, norm_effort, has_tools
    );
    let mut lease = pipeline.acquire_slot_for_prompt(&ids1, true);
    let pass1_budget = max_new.max(2048);
    let p1_think_cap = compute_think_budget(
        pass1_budget,
        Some(eff_req),
        norm_effort,
        has_tools,
        think_budget_override,
    );
    let greedy_p1 = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
        think_budget: p1_think_cap,
    };
    let out1 = pipeline.generate_slot_with_params(
        &mut lease,
        &ids1,
        images1,
        pass1_budget,
        &greedy_p1,
        |t| tokenizer.is_eos(t),
        |_| true,
    )?;
    let raw1 = tokenizer.decode(&out1.gen_ids)?;
    let (reason1, visible1) = split_reasoning(&raw1, true);

    // Agent tool-calling mode: NEVER inject fake user meta-prompts into agent loops!
    // Check for duplicate tool-call loops or malformed output; if bad, re-sample cleanly from ckpt[0]!
    if has_tools {
        let prev_sig = last_assistant_tool_signature(messages);
        let sc1 = score_agent_candidate(&raw1, &visible1, out1.finish_reason, prev_sig.as_deref(), arg_types);
        if sc1 >= 20 {
            let _ = on_final_tokens(&out1.gen_ids);
            return Ok(DeepResult {
                raw_text: raw1,
                completion_tokens: out1.gen_ids.len(),
                finish_reason: out1.finish_reason,
                cached_tokens: out1.cached_tokens,
                started_think: true,
                meta_reasoning_prefix: String::new(),
            });
        }
        // Pass 1 repeated the exact same tool call or failed -> sample a fresh progressing trajectory (hits ckpt[0]!)
        eprintln!("[self-verify] Agent recovery triggered (score={}): sampling fresh trajectory...", sc1);
        pipeline.telemetry.deep_refinements.fetch_add(1, Ordering::Relaxed);
        let retry_params = SamplingParams {
            temperature: 0.55,
            top_p: 0.92,
            min_p: 0.06,
            top_k: 64,
            repetition_penalty: 1.05,
            seed: Some(0xDEAD_BEEF_1234_0001u64 ^ (ids1.len() as u64)),
            think_budget: Some((max_new * 40 / 100).clamp(256, 1280)),
        };
        let out_r = pipeline.generate_slot_with_params(
            &mut lease,
            &ids1,
            Vec::new(),
            max_new,
            &retry_params,
            |t| tokenizer.is_eos(t),
            |_| true,
        )?;
        let raw_r = tokenizer.decode(&out_r.gen_ids)?;
        let (_, vis_r) = split_reasoning(&raw_r, true);
        let sc_r = score_agent_candidate(&raw_r, &vis_r, out_r.finish_reason, prev_sig.as_deref(), arg_types);
        let tot_comp = out1.gen_ids.len() + out_r.gen_ids.len();
        let (win_ids, win_raw, win_fin) = if sc_r > sc1 {
            (out_r.gen_ids, raw_r, out_r.finish_reason)
        } else {
            (out1.gen_ids, raw1, out1.finish_reason)
        };
        let _ = on_final_tokens(&win_ids);
        return Ok(DeepResult {
            raw_text: win_raw,
            completion_tokens: tot_comp,
            finish_reason: win_fin,
            cached_tokens: out1.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    // Pure non-tool coding/chat: 2-pass Self-Verify & Refine!
    if visible1.trim().is_empty() {
        let _ = on_final_tokens(&out1.gen_ids);
        return Ok(DeepResult {
            raw_text: raw1,
            completion_tokens: out1.gen_ids.len(),
            finish_reason: out1.finish_reason,
            cached_tokens: out1.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    let mut msgs2 = messages.to_vec();
    msgs2.push(ChatMessage {
        role: "assistant".to_string(),
        content: serde_json::Value::String(visible1.clone()),
        reasoning_content: reason1.clone(),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    msgs2.push(ChatMessage {
        role: "user".to_string(),
        content: serde_json::Value::String(
            "Critically audit your solution above for ANY subtle bug, off-by-one error, edge case \
             (empty input, single element, negative numbers, overflow, duplicates, boundary conditions, \
             type/syntax errors), or wrong algorithmic complexity. Trace a tricky test case by hand in your thinking. \
             Then output ONLY the complete, verified final answer with NO mention of auditing or revisions."
                .to_string(),
        ),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let (prompt2, images2) = format_chat_prompt_full(
        &msgs2,
        tools,
        tool_choice,
        Some("high"),
        true,
        pipeline.vision_cfg.as_ref(),
    )?;
    let ids2 = tokenizer.encode(&prompt2)?;
    if ids2.len() + max_new + 32 > pipeline.max_seq_per_slot {
        let _ = on_final_tokens(&out1.gen_ids);
        return Ok(DeepResult {
            raw_text: raw1,
            completion_tokens: out1.gen_ids.len(),
            finish_reason: out1.finish_reason,
            cached_tokens: out1.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    eprintln!("[self-verify] Pass 2/2: Live-KV audit & refine (prompt={} tok)...", ids2.len());
    pipeline.telemetry.deep_refinements.fetch_add(1, Ordering::Relaxed);

    let greedy_p2 = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
        think_budget: Some((max_new * 45 / 100).clamp(512, 4096)),
    };
    let out2 = pipeline.generate_slot_with_params(
        &mut lease,
        &ids2,
        images2,
        max_new,
        &greedy_p2,
        |t| tokenizer.is_eos(t),
        |_| true,
    )?;
    let raw2 = tokenizer.decode(&out2.gen_ids)?;
    let (_, visible2) = split_reasoning(&raw2, true);

    // Pair verified answer with Pass 1's clean first-person reasoning (NEVER leak audit meta-talk!)
    let final_vis = if visible2.trim().is_empty() { &visible1 } else { &visible2 };
    let clean_raw = compose_clean_raw(reason1.as_deref(), final_vis);
    if let Ok(clean_ids) = tokenizer.encode(&clean_raw) {
        let _ = on_final_tokens(&clean_ids);
    }

    Ok(DeepResult {
        raw_text: clean_raw,
        completion_tokens: out1.gen_ids.len() + out2.gen_ids.len(),
        finish_reason: out2.finish_reason,
        cached_tokens: out1.cached_tokens,
        started_think: true,
        meta_reasoning_prefix: String::new(),
    })
}

/// `glm-5.3-flash-pro`:
/// 1. Prefills conversation ONCE on primary slot (or hits prefix cache in ~100ms).
/// 2. Clones exact KV + KDA state to a sibling slot in `<0.5ms` GPU-local D2D (`clone_slot_prefix`).
/// 3. Runs 2 independent reasoning paths in parallel across all 4 GPUs (Path 1 greedy DFlash2, Path 2 diverse min_p).
/// 4. **If `has_tools == true` (coding agent loop):**
///    - NEVER injects fake user prompts into the returned reasoning!
///    - Scores both candidates (valid JSON tool calls, anti-duplicate-tool-call loop breaker, clean `</think>`).
///    - If tied & divergent, runs a silent 1-token winner selector (`"1"` vs `"2"`, discarding selector thinking!)
///      and returns ONLY the winning candidate's pure, authentic first-person `reasoning_content` + `tool_calls`!
/// 5. **If `has_tools == false` (pure coding/chat):**
///    - Runs Live-KV Differential Synthesis across both paths and returns the synthesized code paired with
///      Path 1's clean first-person reasoning (ZERO meta-prompt text ever leaked to chat history!).
#[allow(clippy::too_many_arguments)]
pub fn run_parallel_synthesis<F>(
    pipeline: &Arc<PipelineEngine>,
    tokenizer: &Arc<Glm5Tokenizer>,
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    tool_choice: Option<&serde_json::Value>,
    raw_effort: Option<&str>,
    think_budget_override: Option<usize>,
    has_tools: bool,
    arg_types: &ToolArgTypes,
    max_new: usize,
    mut on_status_reasoning: F,
    mut on_final_tokens: impl FnMut(&[i32]) -> bool,
) -> Result<DeepResult, String>
where
    F: FnMut(&str) -> bool,
{
    let _ = &mut on_status_reasoning;
    pipeline.telemetry.deep_requests.fetch_add(1, Ordering::Relaxed);

    let eff_req = raw_effort.unwrap_or("high");
    let (norm_effort, _) = glm5_engine::chat::normalize_reasoning_effort(Some(eff_req), true);
    let (prompt_str, prepared_images): (String, Vec<PreparedImage>) = format_chat_prompt_full(
        messages,
        tools,
        tool_choice,
        Some(eff_req),
        true,
        pipeline.vision_cfg.as_ref(),
    )?;
    let prompt_ids = tokenizer.encode(&prompt_str)?;
    if prompt_ids.len() + max_new + 128 > pipeline.max_seq_per_slot {
        return Err("prompt exceeds slot context length".to_string());
    }

    // 1. Prefill ONCE on primary slot (populates DSA KV + KDA + DFlash2 + first_logits + ckpt[0]/ckpt[1])
    let mut primary_lease = pipeline.acquire_slot_for_prompt(&prompt_ids, true);
    let pre = pipeline.prefill_only_multimodal(
        &mut primary_lease,
        &prompt_ids,
        prepared_images,
        true,
        true,
    )?;

    // 2. Non-blockingly grab 1 extra slot, clone exact KV+KDA+DFlash2 prefix in <0.5ms,
    //    and snapshot ckpt[0] on `extra1` so any silent selector pass hits ckpt[0] in 0.3ms
    //    WITHOUT touching `primary_lease`'s Live/Ckpt[0] cache for Turn N+1!
    let mut extra1 = pipeline.try_acquire_extra_slot();
    if let Some(ref mut e1) = extra1 {
        if pipeline.clone_slot_prefix(&primary_lease, e1, true).is_err() {
            extra1 = None;
        } else if !pre.has_images && prompt_ids.len() >= 32 {
            if pipeline.save_snapshot(e1.meta.slot_id, 0).is_ok() {
                e1.cache_state.ckpt_tokens[0] = prompt_ids.clone();
                e1.cache_state.ckpt_has_dflash[0] = pre.has_dflash;
            }
        }
    }

    let n_paths = 1 + extra1.is_some() as usize;
    let cand_budget = max_new.max(2048);
    let cand_budget_samp = max_new.max(2048);
    let greedy_think_cap = compute_think_budget(
        cand_budget,
        Some(eff_req),
        norm_effort,
        has_tools,
        think_budget_override,
    );
    let alt_think_cap = match greedy_think_cap {
        Some(0) => Some(0),
        Some(c) => {
            let max_alt = if has_tools { 4096 } else { 8192 };
            Some((c * 65 / 100).clamp(512, max_alt).min(cand_budget_samp.saturating_sub(1024)))
        }
        None => None,
    };
    eprintln!(
        "[deep-synthesis] prefill done ({}/{} cached, effort={}, think_cap={:?}/{:?}, tools={}), running {} parallel paths...",
        pre.cached_tokens, prompt_ids.len(), norm_effort, greedy_think_cap, alt_think_cap, has_tools, n_paths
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
        temperature: if has_tools { 0.45 } else { 0.35 },
        top_p: 0.90,
        min_p: 0.06,
        top_k: 48,
        repetition_penalty: 1.02,
        seed: Some(0xA1B2_C3D4_E5F6_0001u64 ^ (prompt_ids.len() as u64)),
        think_budget: alt_think_cap,
    };

    // 3. Decode both independent reasoning paths in PARALLEL across the 4-GPU pipeline!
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
                    cand_budget_samp,
                    &p_alt,
                    |t| tok1.is_eos(t),
                    |_| true,
                )?;
                let raw = tok1.decode(&out.gen_ids)?;
                Ok::<_, String>((lease1, out, raw))
            })
        });

        let r0 = h0.join().map_err(|_| "path 0 panicked".to_string())?;
        let r1 = match h1 {
            Some(j) => Some(j.join().map_err(|_| "path 1 panicked".to_string())?),
            None => None,
        };
        Ok::<_, String>((r0, r1))
    })?;

    let (mut primary_lease, out0, raw0) = res0?;
    let mut total_comp_tokens = out0.gen_ids.len();
    let (reason0, vis0) = split_reasoning(&raw0, true);
    let mut extra1_lease: Option<SlotLease> = None;
    let cand1 = match res1 {
        Some(Ok((lease1, out1, raw1))) => {
            extra1_lease = Some(lease1);
            total_comp_tokens += out1.gen_ids.len();
            let (_, vis1) = split_reasoning(&raw1, true);
            if !vis1.trim().is_empty() {
                Some((out1, raw1, vis1))
            } else {
                None
            }
        }
        _ => None,
    };

    // 4. Smart Consensus Fast-Path: if both independent paths produced the exact same solution/tool-call!
    let key0 = canonical_answer_key(&vis0, has_tools, arg_types);
    if !key0.is_empty() {
        if let Some((_, _, ref v1)) = cand1 {
            if canonical_answer_key(v1, has_tools, arg_types) == key0 {
                pipeline.telemetry.deep_consensus_skips.fetch_add(1, Ordering::Relaxed);
                eprintln!("[deep-synthesis] parallel paths reached exact consensus (fast-path)");
                let _ = on_final_tokens(&out0.gen_ids);
                return Ok(DeepResult {
                    raw_text: raw0,
                    completion_tokens: total_comp_tokens,
                    finish_reason: out0.finish_reason,
                    cached_tokens: pre.cached_tokens,
                    started_think: true,
                    meta_reasoning_prefix: String::new(),
                });
            }
        }
    }

    // 5A. AGENT TOOL-CALLING PATH (`has_tools == true`):
    // NEVER return a Judge's meta-reasoning to a coding harness!
    // Select the winning authentic candidate via anti-loop + validity scoring + silent 1-word selector!
    if has_tools {
        let prev_sig = last_assistant_tool_signature(messages);
        let sc0 = score_agent_candidate(&raw0, &vis0, out0.finish_reason, prev_sig.as_deref(), arg_types);
        let Some((out1, raw1, vis1)) = cand1 else {
            let _ = on_final_tokens(&out0.gen_ids);
            return Ok(DeepResult {
                raw_text: raw0,
                completion_tokens: total_comp_tokens,
                finish_reason: out0.finish_reason,
                cached_tokens: pre.cached_tokens,
                started_think: true,
                meta_reasoning_prefix: String::new(),
            });
        };
        let sc1 = score_agent_candidate(&raw1, &vis1, out1.finish_reason, prev_sig.as_deref(), arg_types);

        let pick_second = if sc1 > sc0 + 5 {
            eprintln!("[deep-synthesis] agent selector picked Path 2 by score ({} > {})", sc1, sc0);
            true
        } else if sc0 > sc1 + 5 {
            eprintln!("[deep-synthesis] agent selector picked Path 1 by score ({} > {})", sc0, sc1);
            false
        } else {
            // Both candidates are valid & non-looping -> silent fast selector (outputs ONLY "1" or "2", thinking discarded!)
            let mut sel_msgs = messages.to_vec();
            sel_msgs.push(ChatMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::String(String::new()),
                reasoning_content: Some(String::new()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            sel_msgs.push(ChatMessage {
                role: "user".to_string(),
                content: serde_json::Value::String(format!(
                    "Two candidate next actions for the task above:\n\n[1]\n{}\n\n[2]\n{}\n\n\
                     Which action makes better forward progress without repeating already-completed work or making mistakes? \
                     Reply with ONLY the single digit `1` or `2`.",
                    truncate_chars(vis0.trim(), 8000),
                    truncate_chars(vis1.trim(), 8000),
                )),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            let mut picked_2 = false;
            if let Ok((sel_str, sel_imgs)) = format_chat_prompt_full(
                &sel_msgs,
                tools,
                tool_choice,
                Some("high"),
                false, // Exact prefix match on ckpt[0] + no thinking -> 1-2 tokens, ~25ms!
                pipeline.vision_cfg.as_ref(),
            ) {
                if let Ok(sel_ids) = tokenizer.encode(&sel_str) {
                    if sel_ids.len() + 16 < pipeline.max_seq_per_slot {
                        pipeline.telemetry.deep_refinements.fetch_add(1, Ordering::Relaxed);
                        let p_sel = SamplingParams {
                            temperature: 0.0,
                            top_p: 1.0,
                            min_p: 0.0,
                            top_k: 0,
                            repetition_penalty: 1.0,
                            seed: None,
                            think_budget: None,
                        };
                        // Run silent selector on `extra1_lease` (keeps `primary_lease`'s Live+Ckpt[0] 100% intact for Turn N+1!)
                        let sel_lease = extra1_lease.as_mut().unwrap_or(&mut primary_lease);
                        if let Ok(sel_out) = pipeline.generate_slot_with_params(
                            sel_lease,
                            &sel_ids,
                            sel_imgs,
                            8,
                            &p_sel,
                            |t| tokenizer.is_eos(t),
                            |_| true,
                        ) {
                            total_comp_tokens += sel_out.gen_ids.len();
                            if let Ok(ans) = tokenizer.decode(&sel_out.gen_ids) {
                                picked_2 = ans.trim().starts_with('2');
                                eprintln!(
                                    "[deep-synthesis] silent agent selector chose Path {} (raw={:?})",
                                    if picked_2 { 2 } else { 1 },
                                    ans.trim()
                                );
                            }
                        }
                    }
                }
            }
            picked_2
        };

        let (win_ids, win_raw, win_fin) = if pick_second {
            (out1.gen_ids, raw1, out1.finish_reason)
        } else {
            (out0.gen_ids, raw0, out0.finish_reason)
        };
        let _ = on_final_tokens(&win_ids);
        return Ok(DeepResult {
            raw_text: win_raw,
            completion_tokens: total_comp_tokens,
            finish_reason: win_fin,
            cached_tokens: pre.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    // 5B. PURE CODING / REASONING PATH (`!has_tools`):
    // Live-KV Differential Synthesis -> returns synthesized answer paired with Path 1's clean reasoning
    // (NEVER leaks judge meta-talk about "alternative solution" into `reasoning_content`!).
    let mut judge_msgs = messages.to_vec();
    judge_msgs.push(ChatMessage {
        role: "assistant".to_string(),
        content: serde_json::Value::String(vis0.clone()),
        reasoning_content: reason0.clone(),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let mut judge_prompt = String::new();
    if let Some((_, _, ref v1)) = cand1 {
        judge_prompt.push_str(
            "An independent second attempt produced this alternative solution:\n\n",
        );
        judge_prompt.push_str(&truncate_chars(v1.trim(), 7000));
        judge_prompt.push_str("\n\n");
    }
    judge_prompt.push_str(
        "In your thinking ONLY, rigorously compare your solution above against the alternative line-by-line: check every requirement, operator precedence, boundary/edge case \
         (empty input, single element, negative/zero, duplicates, ties, overflow, escaping, minimality, strict types), and mentally execute 2 tricky edge-case tests to catch any bug in EITHER version. \
         Then output ONLY the single complete, bug-free final answer (e.g. a clean ```python ... ``` block if code was requested) with ZERO comparison prose and ZERO mention of attempts or alternatives.",
    );

    judge_msgs.push(ChatMessage {
        role: "user".to_string(),
        content: serde_json::Value::String(judge_prompt),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let (judge_str, judge_imgs) = format_chat_prompt_full(
        &judge_msgs,
        tools,
        tool_choice,
        Some("high"),
        true,
        pipeline.vision_cfg.as_ref(),
    )?;
    let judge_ids = tokenizer.encode(&judge_str)?;

    if judge_ids.len() + max_new + 32 > pipeline.max_seq_per_slot {
        let _ = on_final_tokens(&out0.gen_ids);
        return Ok(DeepResult {
            raw_text: raw0,
            completion_tokens: total_comp_tokens,
            finish_reason: out0.finish_reason,
            cached_tokens: pre.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    pipeline.telemetry.deep_refinements.fetch_add(1, Ordering::Relaxed);
    eprintln!("[deep-synthesis] non-tool paths diverged -> running Live-KV differential judge...");

    let p_judge = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
        think_budget: Some((max_new * 40 / 100).clamp(512, 4096)),
    };
    let judge_out = pipeline.generate_slot_with_params(
        &mut primary_lease,
        &judge_ids,
        judge_imgs,
        max_new,
        &p_judge,
        |t| tokenizer.is_eos(t),
        |_| true,
    )?;
    let judge_raw = tokenizer.decode(&judge_out.gen_ids)?;
    total_comp_tokens += judge_out.gen_ids.len();
    let (_, judge_vis) = split_reasoning(&judge_raw, true);

    // Emit clean uncontaminated raw text (Path 1's authentic reasoning + synthesized final answer)
    let final_vis = if judge_vis.trim().is_empty() { &vis0 } else { &judge_vis };
    let clean_raw = compose_clean_raw(reason0.as_deref(), final_vis);
    if let Ok(clean_ids) = tokenizer.encode(&clean_raw) {
        let _ = on_final_tokens(&clean_ids);
    }

    Ok(DeepResult {
        raw_text: clean_raw,
        completion_tokens: total_comp_tokens,
        finish_reason: judge_out.finish_reason,
        cached_tokens: pre.cached_tokens,
        started_think: true,
        meta_reasoning_prefix: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_intelligence_mode_routing() {
        assert_eq!(IntelligenceMode::from_model_name(None), IntelligenceMode::Standard);
        assert_eq!(IntelligenceMode::from_model_name(Some("glm-5.3-flash")), IntelligenceMode::Standard);
        assert_eq!(IntelligenceMode::from_model_name(Some("glm-5.3-flash-think")), IntelligenceMode::SelfVerify);
        assert_eq!(IntelligenceMode::from_model_name(Some("glm-5.3-flash-pro")), IntelligenceMode::ParallelSynthesis);
        assert_eq!(IntelligenceMode::from_model_name(Some("glm-5.3-flash-deep")), IntelligenceMode::ParallelSynthesis);
        assert_eq!(IntelligenceMode::from_model_name(Some("glm-5.3-flash-neon")), IntelligenceMode::ParallelSynthesis);
        assert_eq!(IntelligenceMode::from_model_name(Some("glm-5.3-flash-verify")), IntelligenceMode::ExecutionVerify);
        assert_eq!(IntelligenceMode::from_model_name(Some("glm-5.3-flash-exec")), IntelligenceMode::ExecutionVerify);
    }

    #[test]
    fn test_compute_think_budget_scaling() {
        // High effort on 16K non-tool gives deep 12K reasoning + 4K code reserve
        assert_eq!(compute_think_budget(16384, Some("high"), "High", false, None), Some(12288));
        // Max effort on 32K non-tool gives 20480 reasoning + 12K reserve
        assert_eq!(compute_think_budget(32768, Some("max"), "Max", false, None), Some(20480));
        // 8K non-tool leaves >=28% (2293 tok) for code, giving 5899 tok for thinking
        let b8 = compute_think_budget(8192, Some("high"), "High", false, None).unwrap();
        assert!(b8 >= 5500 && b8 <= 6000, "unexpected 8K think budget: {}", b8);
        // Tool mode preserves >=40% for large file writes
        let bt = compute_think_budget(16384, Some("high"), "High", true, None).unwrap();
        assert_eq!(bt, 6144);
        // Explicit 0 passes through for uncapped spiral-guarded mode
        assert_eq!(compute_think_budget(16384, Some("max"), "Max", false, Some(0)), Some(0));
    }

    #[test]
    fn test_agent_anti_loop_scoring() {
        let prev_msgs = vec![ChatMessage {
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
        let arg_types = ToolArgTypes::new();

        let dup_vis = "<tool_call>Bash<arg_key>command</arg_key><arg_value>grep foo</arg_value></tool_call>";
        let new_vis = "<tool_call>Bash<arg_key>command</arg_key><arg_value>cargo test</arg_value></tool_call>";
        let dup_raw = format!("thinking</think>{}", dup_vis);
        let new_raw = format!("thinking</think>{}", new_vis);

        let sc_dup = score_agent_candidate(&dup_raw, dup_vis, "stop", prev_sig.as_deref(), &arg_types);
        let sc_new = score_agent_candidate(&new_raw, new_vis, "stop", prev_sig.as_deref(), &arg_types);
        assert!(sc_new > sc_dup + 50, "Expected progressing tool call ({}) to beat duplicate ({})", sc_new, sc_dup);
    }
}
