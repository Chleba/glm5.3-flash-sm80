//! Generic Zero-Contamination Test-Time Intelligence Scaling Engine (`-think` & `-pro`),
//! parameterized over `infer_kit::InferenceBackend` so ANY custom inference engine can reuse it!
//!
//! - **`run_self_verify` (`-think`):**
//!   - Pure coding/chat (`!has_tools`): 2-pass Self-Verify & Refine (reuses Live KV cache, zero meta-leak).
//!   - Agent tool loop (`has_tools`): High-effort solve + anti-duplicate-tool recovery from Ckpt[0].
//! - **`run_parallel_synthesis` (`-pro`):**
//!   - Prefills ONCE -> `<0.5ms` GPU KV clone -> 2 parallel reasoning paths (Greedy vs Diverse).
//!   - **Smart Consensus Fast-Path:** skips Judge immediately when both paths match on exact tool calls,
//!     normalized `\boxed{...}` final answers, normalized fenced code blocks, or exact text!
//!   - Diverged agent loop: anti-loop scoring + ~25ms silent 1-token selector on sibling Ckpt[0].
//!   - Diverged coding/math: Live-KV Cross-Examining Differential Judge (returns clean reasoning + answer).

use crate::backend::{BackendMessage, DeepResult, GenParams, InferenceBackend};
use crate::budget::compute_think_budget;
use crate::consensus::{
    canonical_answer_key, is_duplicate_tool_call, last_assistant_tool_signature, score_agent_candidate,
};
use crate::orchestrator::{extract_prompt_preview, OrchestrationTracker, RunGuard};
use std::sync::Arc;
use std::time::Instant;

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push_str("\n...[truncated]...");
    out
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

#[allow(clippy::too_many_arguments)]
pub fn run_self_verify<B, F>(
    backend: &B,
    messages: &[BackendMessage],
    raw_effort: Option<&str>,
    think_budget_override: Option<usize>,
    has_tools: bool,
    max_new: usize,
    model_name: &str,
    tracker: Option<&Arc<OrchestrationTracker>>,
    mut on_status_reasoning: F,
    mut on_final_tokens: impl FnMut(&[i32]) -> bool,
) -> Result<DeepResult, String>
where
    B: InferenceBackend,
    F: FnMut(&str) -> bool,
{
    let _ = &mut on_status_reasoning;
    backend.record_deep_request();
    backend.record_deep_candidate();

    let eff_req = raw_effort.unwrap_or("high");
    let (norm_effort, _) = backend.normalize_effort(Some(eff_req), true);
    let pass1_budget = max_new.max(2048);
    let p1_think_cap = compute_think_budget(
        pass1_budget,
        Some(eff_req),
        norm_effort,
        has_tools,
        think_budget_override,
    );
    let stages = if has_tools {
        vec![
            ("pass1", "Pass 1 · Greedy Solve"),
            ("audit", "Anti-Loop & Tool Audit"),
            ("recovery", "Ckpt[0] Recovery"),
        ]
    } else {
        vec![
            ("pass1", "Pass 1 · Greedy Solve"),
            ("audit", "Pass 2 · Live-KV Audit"),
        ]
    };
    let guard = RunGuard::from_opt(
        tracker,
        model_name,
        "self-verify",
        "THINK",
        has_tools,
        norm_effort,
        p1_think_cap,
        0,
        extract_prompt_preview(messages),
        "Formatting prompt & acquiring KV slot...",
        stages,
    );

    let prep1 = backend.prepare_prompt(messages, Some(eff_req), true)?;
    let plen1 = backend.prompt_len(&prep1);
    if plen1 + max_new + 64 > backend.max_seq_per_slot() {
        guard.fail("prompt exceeds slot context length");
        return Err("prompt exceeds slot context length".to_string());
    }
    guard.set_prompt_info(plen1, 0, p1_think_cap);

    eprintln!(
        "[self-verify] Pass 1 (prompt={} tok, max_new={}, effort={}, tools={})",
        plen1, max_new, norm_effort, has_tools
    );
    let mut slot = backend.acquire_slot(&prep1, true);
    let slot0 = backend.slot_id(&slot);
    guard.set_phase(format!("Pass 1: Greedy solve on Slot {}...", slot0));
    guard.update_stage("pass1", "active", format!("Slot {} · {} prompt tok", slot0, plen1), None);
    let p1_ctr = guard.start_path(
        "pass1",
        "Pass 1 · Greedy Spec",
        "primary",
        Some(slot0),
        "T=0.0 · Spec Decode",
        p1_think_cap,
    );
    let greedy_p1 = GenParams::greedy(p1_think_cap);
    let t_p1 = Instant::now();
    let mut p1_cb = |toks: &[i32]| {
        p1_ctr.add(toks.len());
        true
    };
    let out1 = backend.generate_slot(&mut slot, &prep1, pass1_budget, &greedy_p1, &mut p1_cb)?;
    let p1_ms = t_p1.elapsed().as_millis() as u64;
    let raw1 = backend.decode_tokens(&out1.gen_ids)?;
    let (reason1, visible1) = backend.split_reasoning(&raw1, true);
    guard.set_prompt_info(plen1, out1.cached_tokens, p1_think_cap);
    guard.update_stage(
        "pass1",
        "done",
        format!("{} tok · {}/{} cached", out1.gen_ids.len(), out1.cached_tokens, plen1),
        Some(p1_ms),
    );
    guard.finish_path("pass1", "done", out1.gen_ids.len(), p1_ms, format!("finish={}", out1.finish_reason));

    if has_tools {
        let prev_sig = last_assistant_tool_signature(messages);
        let parsed1 = backend.parse_tool_calls(&visible1);
        let is_dup = is_duplicate_tool_call(&parsed1, prev_sig.as_deref());
        let sc1 = score_agent_candidate(&raw1, &visible1, out1.finish_reason, prev_sig.as_deref(), &parsed1);
        if sc1 >= 20 {
            guard.update_stage("audit", "pass", format!("Score {:+} · clean progress", sc1), Some(0));
            guard.update_stage("recovery", "skipped", "Not needed (score >= 20)", None);
            guard.update_path_eval("pass1", "winner", Some(sc1), None, None, None, "Valid tool/answer · no duplicate loop");
            guard.event("pass", format!("Pass 1 passed agent audit (score {:+}) -> accepted directly", sc1));
            let _ = on_final_tokens(&out1.gen_ids);
            guard.complete(format!("Pass 1 accepted (agent score {:+})", sc1), out1.gen_ids.len(), out1.cached_tokens);
            return Ok(DeepResult {
                raw_text: raw1,
                completion_tokens: out1.gen_ids.len(),
                finish_reason: out1.finish_reason,
                cached_tokens: out1.cached_tokens,
                started_think: true,
                meta_reasoning_prefix: String::new(),
            });
        }
        let why_bad = if is_dup { "duplicate tool call detected" } else { "low validity score" };
        eprintln!("[self-verify] Agent recovery triggered (score={}): sampling fresh trajectory...", sc1);
        backend.record_deep_refinement();
        guard.inc_agent_recovery();
        guard.update_stage("audit", "warn", format!("Score {:+} · {}", sc1, why_bad), Some(0));
        guard.update_path_eval("pass1", "done", Some(sc1), None, None, None, format!("Flagged: {}", why_bad));
        guard.set_phase(format!("Agent recovery triggered ({}) — resampling from Ckpt[0]...", why_bad));
        guard.update_stage("recovery", "active", "Resampling from Ckpt[0] (T=0.55)", None);
        guard.event("warn", format!("Pass 1 flagged (score {:+}, {}) -> launching Ckpt[0] recovery", sc1, why_bad));

        let retry_cap = Some((max_new * 40 / 100).clamp(256, 1280));
        let retry_params = GenParams {
            temperature: 0.55,
            top_p: 0.92,
            min_p: 0.06,
            top_k: 64,
            repetition_penalty: 1.05,
            seed: Some(0xDEAD_BEEF_1234_0001u64 ^ (plen1 as u64)),
            think_budget: retry_cap,
        };
        let r_ctr = guard.start_path(
            "retry",
            "Recovery · Ckpt[0] Resample",
            "retry",
            Some(slot0),
            "T=0.55 · min_p=0.06 · rep=1.05",
            retry_cap,
        );
        let t_r = Instant::now();
        let mut r_cb = |toks: &[i32]| {
            r_ctr.add(toks.len());
            true
        };
        let out_r = backend.generate_slot(&mut slot, &prep1, max_new, &retry_params, &mut r_cb)?;
        let r_ms = t_r.elapsed().as_millis() as u64;
        let raw_r = backend.decode_tokens(&out_r.gen_ids)?;
        let (_, vis_r) = backend.split_reasoning(&raw_r, true);
        let parsed_r = backend.parse_tool_calls(&vis_r);
        let sc_r = score_agent_candidate(&raw_r, &vis_r, out_r.finish_reason, prev_sig.as_deref(), &parsed_r);
        let tot_comp = out1.gen_ids.len() + out_r.gen_ids.len();
        guard.finish_path("retry", "done", out_r.gen_ids.len(), r_ms, format!("score {:+}", sc_r));
        let (win_ids, win_raw, win_fin, outcome) = if sc_r > sc1 {
            guard.update_path_eval("retry", "winner", Some(sc_r), None, None, None, format!("Beat Pass 1 ({:+} > {:+})", sc_r, sc1));
            guard.update_path_eval("pass1", "eliminated", Some(sc1), None, None, None, "");
            guard.update_stage("recovery", "pass", format!("Recovery won ({:+} > {:+})", sc_r, sc1), Some(r_ms));
            (out_r.gen_ids, raw_r, out_r.finish_reason, format!("Agent recovery succeeded ({:+} > {:+})", sc_r, sc1))
        } else {
            guard.update_path_eval("pass1", "winner", Some(sc1), None, None, None, format!("Kept over recovery ({:+} >= {:+})", sc1, sc_r));
            guard.update_path_eval("retry", "eliminated", Some(sc_r), None, None, None, "");
            guard.update_stage("recovery", "done", format!("Kept Pass 1 ({:+} >= {:+})", sc1, sc_r), Some(r_ms));
            (out1.gen_ids, raw1, out1.finish_reason, format!("Kept Pass 1 after recovery check ({:+} vs {:+})", sc1, sc_r))
        };
        let _ = on_final_tokens(&win_ids);
        guard.complete(outcome, tot_comp, out1.cached_tokens);
        return Ok(DeepResult {
            raw_text: win_raw,
            completion_tokens: tot_comp,
            finish_reason: win_fin,
            cached_tokens: out1.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    if visible1.trim().is_empty() {
        guard.update_stage("audit", "skipped", "Empty visible Pass 1", None);
        guard.update_path_eval("pass1", "winner", None, None, None, None, "Returned Pass 1 directly");
        let _ = on_final_tokens(&out1.gen_ids);
        guard.complete("Returned Pass 1 (empty visible answer)", out1.gen_ids.len(), out1.cached_tokens);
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
    msgs2.push(BackendMessage {
        role: "assistant".to_string(),
        content: serde_json::Value::String(visible1.clone()),
        reasoning_content: reason1.clone(),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    msgs2.push(BackendMessage {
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

    let prep2 = backend.prepare_prompt(&msgs2, Some("high"), true)?;
    let plen2 = backend.prompt_len(&prep2);
    if plen2 + max_new + 32 > backend.max_seq_per_slot() {
        guard.update_stage("audit", "skipped", "Context limit reached", None);
        guard.update_path_eval("pass1", "winner", None, None, None, None, "Context full — kept Pass 1");
        let _ = on_final_tokens(&out1.gen_ids);
        guard.complete("Kept Pass 1 (context limit for Pass 2)", out1.gen_ids.len(), out1.cached_tokens);
        return Ok(DeepResult {
            raw_text: raw1,
            completion_tokens: out1.gen_ids.len(),
            finish_reason: out1.finish_reason,
            cached_tokens: out1.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    eprintln!("[self-verify] Pass 2/2: Live-KV audit & refine (prompt={} tok)...", plen2);
    backend.record_deep_refinement();
    guard.inc_judge_synthesis();
    let p2_think_cap = Some((max_new * 45 / 100).clamp(512, 4096));
    guard.set_phase(format!("Pass 2/2: Live-KV edge-case audit & refine on Slot {}...", slot0));
    guard.update_stage("audit", "active", format!("Live-KV reuse · {} tok prompt", plen2), None);
    guard.event("judge", format!("Starting Pass 2 Live-KV audit on Slot {} ({} prompt tok)", slot0, plen2));

    let p2_ctr = guard.start_path(
        "audit",
        "Pass 2 · Live-KV Audit & Refine",
        "audit",
        Some(slot0),
        "T=0.0 · Live-KV prefix reuse",
        p2_think_cap,
    );
    let greedy_p2 = GenParams::greedy(p2_think_cap);
    let t_p2 = Instant::now();
    let mut p2_cb = |toks: &[i32]| {
        p2_ctr.add(toks.len());
        true
    };
    let out2 = backend.generate_slot(&mut slot, &prep2, max_new, &greedy_p2, &mut p2_cb)?;
    let p2_ms = t_p2.elapsed().as_millis() as u64;
    let raw2 = backend.decode_tokens(&out2.gen_ids)?;
    let (_, visible2) = backend.split_reasoning(&raw2, true);

    let used_p2 = !visible2.trim().is_empty();
    let changed = used_p2 && visible2.trim() != visible1.trim();
    let final_vis = if used_p2 { &visible2 } else { &visible1 };
    let clean_raw = compose_clean_raw(reason1.as_deref(), final_vis);
    if let Ok(clean_ids) = backend.encode_text(&clean_raw) {
        let _ = on_final_tokens(&clean_ids);
    }

    let p2_note = if !used_p2 {
        "Empty Pass 2 — kept Pass 1 answer"
    } else if changed {
        "Refined answer · paired with Pass 1's clean reasoning"
    } else {
        "Confirmed Pass 1 answer (zero meta-talk leaked)"
    };
    guard.finish_path("audit", if used_p2 { "winner" } else { "done" }, out2.gen_ids.len(), p2_ms, p2_note);
    guard.update_stage("audit", "pass", format!("{} tok · {}", out2.gen_ids.len(), if changed { "refined" } else { "confirmed" }), Some(p2_ms));
    guard.complete(
        if changed {
            "Pass 2 Live-KV audit refined answer (clean reasoning preserved)"
        } else {
            "Pass 2 Live-KV audit confirmed Pass 1 answer"
        },
        out1.gen_ids.len() + out2.gen_ids.len(),
        out1.cached_tokens,
    );

    Ok(DeepResult {
        raw_text: clean_raw,
        completion_tokens: out1.gen_ids.len() + out2.gen_ids.len(),
        finish_reason: out2.finish_reason,
        cached_tokens: out1.cached_tokens,
        started_think: true,
        meta_reasoning_prefix: String::new(),
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_parallel_synthesis<B, F>(
    backend: &B,
    messages: &[BackendMessage],
    raw_effort: Option<&str>,
    think_budget_override: Option<usize>,
    has_tools: bool,
    max_new: usize,
    model_name: &str,
    tracker: Option<&Arc<OrchestrationTracker>>,
    mut on_status_reasoning: F,
    mut on_final_tokens: impl FnMut(&[i32]) -> bool,
) -> Result<DeepResult, String>
where
    B: InferenceBackend,
    F: FnMut(&str) -> bool,
{
    let _ = &mut on_status_reasoning;
    backend.record_deep_request();

    let eff_req = raw_effort.unwrap_or("high");
    let (norm_effort, _) = backend.normalize_effort(Some(eff_req), true);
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

    let stages = if has_tools {
        vec![
            ("prefill", "Single Prefill"),
            ("clone", "GPU KV Clone"),
            ("parallel", "Parallel 2-Path"),
            ("consensus", "Consensus Check"),
            ("score", "Anti-Loop Score"),
            ("selector", "Silent 1-Tok Selector"),
        ]
    } else {
        vec![
            ("prefill", "Single Prefill"),
            ("clone", "GPU KV Clone"),
            ("parallel", "Parallel 2-Path"),
            ("consensus", "Consensus Check"),
            ("judge", "Live-KV Diff Judge"),
        ]
    };
    let guard = RunGuard::from_opt(
        tracker,
        model_name,
        "parallel-synthesis",
        "PRO",
        has_tools,
        norm_effort,
        greedy_think_cap,
        0,
        extract_prompt_preview(messages),
        "Prefilling prompt once on primary KV slot...",
        stages,
    );

    let prep = backend.prepare_prompt(messages, Some(eff_req), true)?;
    let plen = backend.prompt_len(&prep);
    if plen + max_new + 128 > backend.max_seq_per_slot() {
        guard.fail("prompt exceeds slot context length");
        return Err("prompt exceeds slot context length".to_string());
    }
    guard.set_prompt_info(plen, 0, greedy_think_cap);

    // 1. Prefill ONCE on primary slot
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

    // 2. Non-blockingly grab 1 extra slot & clone exact KV prefix in <0.5ms
    guard.set_phase("Cloning GPU KV + recurrent prefix to sibling slot (<0.5ms D2D)...");
    guard.update_stage("clone", "active", "GPU D2D prefix clone", None);
    let t_clone = Instant::now();
    let mut extra1 = backend.try_acquire_extra_slot();
    let mut slot1_opt: Option<usize> = None;
    if let Some(ref mut e1) = extra1 {
        if backend.clone_slot_prefix(&primary_slot, e1, &prep, &pre_meta, true).is_err() {
            extra1 = None;
        } else {
            slot1_opt = Some(backend.slot_id(e1));
            guard.inc_kv_clone();
        }
    }
    let clone_us = t_clone.elapsed().as_micros();
    if let Some(s1) = slot1_opt {
        let clone_label = if clone_us < 1000 {
            format!("Slot {} → Slot {} ({:.2}ms D2D)", slot0, s1, clone_us as f64 / 1000.0)
        } else {
            format!("Slot {} → Slot {} ({}ms)", slot0, s1, clone_us / 1000)
        };
        guard.update_stage("clone", "done", clone_label.clone(), Some((clone_us / 1000) as u64));
        guard.event("clone", format!("Zero-prefill KV clone {} (exact prefix state)", clone_label));
    } else {
        guard.update_stage("clone", "warn", "No free sibling slot — 1-path fallback", Some(0));
        guard.event("warn", "All sibling KV slots busy; falling back to single-path decode");
    }

    let n_paths = 1 + extra1.is_some() as usize;
    eprintln!(
        "[deep-synthesis] prefill done ({}/{} cached, effort={}, think_cap={:?}/{:?}, tools={}), running {} parallel paths...",
        pre_meta.cached_tokens, plen, norm_effort, greedy_think_cap, alt_think_cap, has_tools, n_paths
    );

    let alt_temp = if has_tools { 0.45 } else { 0.35 };
    let p_greedy = GenParams::greedy(greedy_think_cap);
    let p_alt = GenParams {
        temperature: alt_temp,
        top_p: 0.90,
        min_p: 0.06,
        top_k: 48,
        repetition_penalty: 1.02,
        seed: Some(0xA1B2_C3D4_E5F6_0001u64 ^ (plen as u64)),
        think_budget: alt_think_cap,
    };

    guard.set_phase(if let Some(s1) = slot1_opt {
        format!(
            "Decoding 2 parallel paths concurrently across Slot {} (Greedy) & Slot {} (Diverse T={:.2})...",
            slot0, s1, alt_temp
        )
    } else {
        format!("Decoding Path 1 on Slot {}...", slot0)
    });
    guard.update_stage(
        "parallel",
        "active",
        if let Some(s1) = slot1_opt {
            format!("Slot {} & Slot {} racing", slot0, s1)
        } else {
            format!("Slot {} (1 path)", slot0)
        },
        None,
    );
    guard.event(
        "parallel",
        format!(
            "Launching {} parallel reasoning path(s): Path 1 Greedy{}",
            n_paths,
            if slot1_opt.is_some() {
                format!(" + Path 2 Diverse T={:.2}", alt_temp)
            } else {
                String::new()
            }
        ),
    );

    let ctr0 = guard.start_path(
        "path1",
        "Path 1 · Greedy Spec",
        "primary",
        Some(slot0),
        "T=0.0 · Spec Decode",
        greedy_think_cap,
    );
    let ctr1 = slot1_opt.map(|s1| {
        guard.start_path(
            "path2",
            "Path 2 · Diverse Explorer",
            "parallel",
            Some(s1),
            format!("T={:.2} · min_p=0.06 · top_k=48", alt_temp),
            alt_think_cap,
        )
    });

    // 3. Decode both independent reasoning paths in PARALLEL!
    let t_par = Instant::now();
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
            guard_ref.finish_path("path1", "done", out.gen_ids.len(), ms, format!("finish={}", out.finish_reason));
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
                    cand_budget_samp,
                    &p_alt,
                    &mut cb1,
                )?;
                let ms = t1.elapsed().as_millis() as u64;
                let raw = backend.decode_tokens(&out.gen_ids)?;
                guard_ref.finish_path("path2", "done", out.gen_ids.len(), ms, format!("finish={}", out.finish_reason));
                Ok::<_, String>((slot1, out, raw))
            })
        });

        let r0 = h0.join().map_err(|_| "path 0 panicked".to_string())?;
        let r1 = match h1 {
            Some(j) => Some(j.join().map_err(|_| "path 1 panicked".to_string())?),
            None => None,
        };
        Ok::<_, String>((r0, r1))
    })?;
    let par_ms = t_par.elapsed().as_millis() as u64;

    let (mut primary_slot, out0, raw0) = res0?;
    let mut total_comp_tokens = out0.gen_ids.len();
    let (reason0, vis0) = backend.split_reasoning(&raw0, true);
    let mut extra1_slot = None;
    let cand1 = match res1 {
        Some(Ok((slot1, out1, raw1))) => {
            extra1_slot = Some(slot1);
            total_comp_tokens += out1.gen_ids.len();
            let (_, vis1) = backend.split_reasoning(&raw1, true);
            if !vis1.trim().is_empty() {
                Some((out1, raw1, vis1))
            } else {
                guard.update_path_eval("path2", "eliminated", None, None, None, None, "Empty visible output");
                None
            }
        }
        _ => None,
    };
    guard.update_stage(
        "parallel",
        "done",
        if let Some((ref o1, _, _)) = cand1 {
            format!("P1 {} tok · P2 {} tok", out0.gen_ids.len(), o1.gen_ids.len())
        } else {
            format!("P1 {} tok", out0.gen_ids.len())
        },
        Some(par_ms),
    );

    // 4. Smart Consensus Fast-Path (exact tools, normalized \boxed{...}, normalized code block, or exact text!)
    let parsed0 = if has_tools {
        Some(backend.parse_tool_calls(&vis0))
    } else {
        None
    };
    let key0 = canonical_answer_key(&vis0, has_tools, parsed0.as_ref());
    if !key0.key.is_empty() {
        if let Some((_, _, ref v1)) = cand1 {
            let parsed1 = if has_tools {
                Some(backend.parse_tool_calls(v1))
            } else {
                None
            };
            let key1 = canonical_answer_key(v1, has_tools, parsed1.as_ref());
            if key1.key == key0.key {
                backend.record_deep_consensus_skip();
                guard.inc_consensus_skip();
                eprintln!(
                    "[deep-synthesis] parallel paths reached {} consensus ({}) -> fast-path!",
                    key0.kind, key0.display
                );
                guard.update_stage(
                    "consensus",
                    "pass",
                    format!("Match ({})! Fast-Path", key0.display),
                    Some(0),
                );
                if has_tools {
                    guard.update_stage("score", "skipped", "Skipped by consensus", None);
                    guard.update_stage("selector", "skipped", "Skipped by consensus", None);
                } else {
                    guard.update_stage("judge", "skipped", "Skipped by consensus", None);
                }
                guard.update_path_eval(
                    "path1",
                    "winner",
                    None,
                    None,
                    None,
                    None,
                    format!("Consensus ({}) with Path 2", key0.display),
                );
                guard.update_path_eval(
                    "path2",
                    "done",
                    None,
                    None,
                    None,
                    None,
                    format!("Matched Path 1 ({})", key0.display),
                );
                guard.event(
                    "consensus",
                    format!("Consensus ({}) between Path 1 & Path 2 -> skipped Judge/Selector!", key0.display),
                );
                let _ = on_final_tokens(&out0.gen_ids);
                guard.complete(
                    format!("Consensus fast-path ({}) — saved Judge", key0.display),
                    total_comp_tokens,
                    pre_meta.cached_tokens,
                );
                return Ok(DeepResult {
                    raw_text: raw0,
                    completion_tokens: total_comp_tokens,
                    finish_reason: out0.finish_reason,
                    cached_tokens: pre_meta.cached_tokens,
                    started_think: true,
                    meta_reasoning_prefix: String::new(),
                });
            }
        }
    }

    // 5A. AGENT TOOL-CALLING PATH (`has_tools == true`)
    if has_tools {
        guard.update_stage("consensus", "done", "Paths diverged -> scoring", Some(0));
        let prev_sig = last_assistant_tool_signature(messages);
        let p0 = parsed0.unwrap_or_else(|| backend.parse_tool_calls(&vis0));
        let dup0 = is_duplicate_tool_call(&p0, prev_sig.as_deref());
        let sc0 = score_agent_candidate(&raw0, &vis0, out0.finish_reason, prev_sig.as_deref(), &p0);
        let Some((out1, raw1, vis1)) = cand1 else {
            guard.update_stage("score", "done", format!("P1 only (score {:+})", sc0), Some(0));
            guard.update_stage("selector", "skipped", "Single valid path", None);
            guard.update_path_eval("path1", "winner", Some(sc0), None, None, None, "Sole valid candidate");
            let _ = on_final_tokens(&out0.gen_ids);
            guard.complete(format!("Returned Path 1 (score {:+})", sc0), total_comp_tokens, pre_meta.cached_tokens);
            return Ok(DeepResult {
                raw_text: raw0,
                completion_tokens: total_comp_tokens,
                finish_reason: out0.finish_reason,
                cached_tokens: pre_meta.cached_tokens,
                started_think: true,
                meta_reasoning_prefix: String::new(),
            });
        };
        let p1 = backend.parse_tool_calls(&vis1);
        let dup1 = is_duplicate_tool_call(&p1, prev_sig.as_deref());
        let sc1 = score_agent_candidate(&raw1, &vis1, out1.finish_reason, prev_sig.as_deref(), &p1);
        guard.update_path_eval(
            "path1",
            "done",
            Some(sc0),
            None,
            None,
            None,
            if dup0 { "Penalized: duplicate tool call" } else { "Valid progressing action" },
        );
        guard.update_path_eval(
            "path2",
            "done",
            Some(sc1),
            None,
            None,
            None,
            if dup1 { "Penalized: duplicate tool call" } else { "Valid progressing action" },
        );

        let (pick_second, outcome_msg) = if sc1 > sc0 + 5 {
            eprintln!("[deep-synthesis] agent selector picked Path 2 by score ({} > {})", sc1, sc0);
            guard.inc_agent_score_pick();
            guard.update_stage("score", "pass", format!("P2 {:+} > P1 {:+}", sc1, sc0), Some(0));
            guard.update_stage("selector", "skipped", "Decided by anti-loop score", None);
            guard.event("pass", format!("Anti-loop scorer picked Path 2 ({:+} vs {:+}) — skipped LLM selector", sc1, sc0));
            (true, format!("Agent scorer picked Path 2 ({:+} > {:+})", sc1, sc0))
        } else if sc0 > sc1 + 5 {
            eprintln!("[deep-synthesis] agent selector picked Path 1 by score ({} > {})", sc0, sc1);
            guard.inc_agent_score_pick();
            guard.update_stage("score", "pass", format!("P1 {:+} > P2 {:+}", sc0, sc1), Some(0));
            guard.update_stage("selector", "skipped", "Decided by anti-loop score", None);
            guard.event("pass", format!("Anti-loop scorer picked Path 1 ({:+} vs {:+}) — skipped LLM selector", sc0, sc1));
            (false, format!("Agent scorer picked Path 1 ({:+} > {:+})", sc0, sc1))
        } else {
            guard.update_stage("score", "done", format!("Tied (P1 {:+} vs P2 {:+})", sc0, sc1), Some(0));
            guard.set_phase("Both agent paths valid & divergent — running silent 1-token selector (~25ms on Ckpt[0])...");
            guard.update_stage("selector", "active", "Silent 1-tok choice on Ckpt[0]", None);
            guard.event("judge", format!("Agent paths tied ({:+} vs {:+}) -> invoking silent 1-token selector", sc0, sc1));

            let mut sel_msgs = messages.to_vec();
            sel_msgs.push(BackendMessage {
                role: "assistant".to_string(),
                content: serde_json::Value::String(String::new()),
                reasoning_content: Some(String::new()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            sel_msgs.push(BackendMessage {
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
            let mut sel_ran = false;
            let mut sel_ms = 0u64;
            if let Ok(sel_prep) = backend.prepare_prompt(&sel_msgs, Some("high"), false) {
                if backend.prompt_len(&sel_prep) + 16 < backend.max_seq_per_slot() {
                    backend.record_deep_refinement();
                    guard.inc_agent_selector();
                    let p_sel = GenParams::greedy(None);
                    let sel_slot = extra1_slot.as_mut().unwrap_or(&mut primary_slot);
                    let sel_sid = backend.slot_id(sel_slot);
                    let sel_ctr = guard.start_path(
                        "selector",
                        "Silent 1-Tok Selector",
                        "selector",
                        Some(sel_sid),
                        "T=0.0 · no-think · Ckpt[0] reuse",
                        None,
                    );
                    let t_sel = Instant::now();
                    let mut sel_cb = |toks: &[i32]| {
                        sel_ctr.add(toks.len());
                        true
                    };
                    if let Ok(sel_out) = backend.generate_slot(sel_slot, &sel_prep, 8, &p_sel, &mut sel_cb) {
                        sel_ms = t_sel.elapsed().as_millis() as u64;
                        sel_ran = true;
                        total_comp_tokens += sel_out.gen_ids.len();
                        if let Ok(ans) = backend.decode_tokens(&sel_out.gen_ids) {
                            picked_2 = ans.trim().starts_with('2');
                            eprintln!(
                                "[deep-synthesis] silent agent selector chose Path {} (raw={:?})",
                                if picked_2 { 2 } else { 1 },
                                ans.trim()
                            );
                            guard.finish_path(
                                "selector",
                                "done",
                                sel_out.gen_ids.len(),
                                sel_ms,
                                format!("Chose Path {} (raw={:?}) · primary KV untouched", if picked_2 { 2 } else { 1 }, ans.trim()),
                            );
                        }
                    }
                }
            }
            if sel_ran {
                let chosen = if picked_2 { 2 } else { 1 };
                guard.update_stage("selector", "pass", format!("Picked Path {}", chosen), Some(sel_ms));
                guard.event("pass", format!("Silent selector picked Path {} in {}ms (zero meta-leak)", chosen, sel_ms));
                (picked_2, format!("Silent selector picked Path {} ({}ms)", chosen, sel_ms))
            } else {
                guard.update_stage("selector", "warn", "Skipped (fallback Path 1)", Some(0));
                (false, "Fallback to Path 1 (selector skipped)".to_string())
            }
        };

        if pick_second {
            guard.update_path_eval("path2", "winner", Some(sc1), None, None, None, "Selected winner · authentic reasoning kept");
            guard.update_path_eval("path1", "eliminated", Some(sc0), None, None, None, "");
        } else {
            guard.update_path_eval("path1", "winner", Some(sc0), None, None, None, "Selected winner · authentic reasoning kept");
            guard.update_path_eval("path2", "eliminated", Some(sc1), None, None, None, "");
        }
        let (win_ids, win_raw, win_fin) = if pick_second {
            (out1.gen_ids, raw1, out1.finish_reason)
        } else {
            (out0.gen_ids, raw0, out0.finish_reason)
        };
        let _ = on_final_tokens(&win_ids);
        guard.complete(outcome_msg, total_comp_tokens, pre_meta.cached_tokens);
        return Ok(DeepResult {
            raw_text: win_raw,
            completion_tokens: total_comp_tokens,
            finish_reason: win_fin,
            cached_tokens: pre_meta.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    // 5B. PURE CODING / MATH / REASONING PATH (`!has_tools`)
    guard.update_stage("consensus", "done", "Paths diverged -> Diff Judge", Some(0));
    let mut judge_msgs = messages.to_vec();
    judge_msgs.push(BackendMessage {
        role: "assistant".to_string(),
        content: serde_json::Value::String(vis0.clone()),
        reasoning_content: reason0.clone(),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let mut judge_prompt = String::new();
    if let Some((_, _, ref v1)) = cand1 {
        judge_prompt.push_str("An independent second attempt produced this alternative solution:\n\n");
        judge_prompt.push_str(&truncate_chars(v1.trim(), 7000));
        judge_prompt.push_str("\n\n");
    }
    judge_prompt.push_str(
        "In your thinking ONLY, rigorously compare your solution above against the alternative line-by-line: check every requirement, operator precedence, boundary/edge case \
         (empty input, single element, negative/zero, duplicates, ties, overflow, escaping, minimality, strict types), and mentally execute 2 tricky edge-case tests to catch any bug in EITHER version. \
         Then output ONLY the single complete, bug-free final answer (e.g. a clean ```python ... ``` block if code was requested) with ZERO comparison prose and ZERO mention of attempts or alternatives.",
    );

    judge_msgs.push(BackendMessage {
        role: "user".to_string(),
        content: serde_json::Value::String(judge_prompt),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let judge_prep = backend.prepare_prompt(&judge_msgs, Some("high"), true)?;
    if backend.prompt_len(&judge_prep) + max_new + 32 > backend.max_seq_per_slot() {
        guard.update_stage("judge", "skipped", "Context limit reached", None);
        guard.update_path_eval("path1", "winner", None, None, None, None, "Context full — returned Path 1");
        let _ = on_final_tokens(&out0.gen_ids);
        guard.complete("Returned Path 1 (context limit for Judge)", total_comp_tokens, pre_meta.cached_tokens);
        return Ok(DeepResult {
            raw_text: raw0,
            completion_tokens: total_comp_tokens,
            finish_reason: out0.finish_reason,
            cached_tokens: pre_meta.cached_tokens,
            started_think: true,
            meta_reasoning_prefix: String::new(),
        });
    }

    backend.record_deep_refinement();
    guard.inc_judge_synthesis();
    eprintln!("[deep-synthesis] non-tool paths diverged -> running Live-KV differential judge...");
    let judge_think_cap = Some((max_new * 40 / 100).clamp(512, 4096));
    guard.set_phase(format!("Paths diverged — running Live-KV Cross-Examining Judge on Slot {}...", slot0));
    guard.update_stage("judge", "active", format!("Slot {} · Live-KV cross-exam", slot0), None);
    guard.event("judge", format!("Paths diverged -> cross-examining both solutions via Live-KV Judge on Slot {}", slot0));

    let j_ctr = guard.start_path(
        "judge",
        "Live-KV Differential Judge",
        "judge",
        Some(slot0),
        "T=0.0 · Live-KV cross-exam",
        judge_think_cap,
    );
    let p_judge = GenParams::greedy(judge_think_cap);
    let t_j = Instant::now();
    let mut j_cb = |toks: &[i32]| {
        j_ctr.add(toks.len());
        true
    };
    let judge_out = backend.generate_slot(&mut primary_slot, &judge_prep, max_new, &p_judge, &mut j_cb)?;
    let j_ms = t_j.elapsed().as_millis() as u64;
    let judge_raw = backend.decode_tokens(&judge_out.gen_ids)?;
    total_comp_tokens += judge_out.gen_ids.len();
    let (_, judge_vis) = backend.split_reasoning(&judge_raw, true);

    let used_judge = !judge_vis.trim().is_empty();
    let final_vis = if used_judge { &judge_vis } else { &vis0 };
    let clean_raw = compose_clean_raw(reason0.as_deref(), final_vis);
    if let Ok(clean_ids) = backend.encode_text(&clean_raw) {
        let _ = on_final_tokens(&clean_ids);
    }

    guard.finish_path(
        "judge",
        if used_judge { "winner" } else { "done" },
        judge_out.gen_ids.len(),
        j_ms,
        if used_judge {
            "Synthesized clean answer · paired with Path 1 reasoning"
        } else {
            "Empty judge output — kept Path 1"
        },
    );
    guard.update_stage("judge", "pass", format!("{} tok synthesized", judge_out.gen_ids.len()), Some(j_ms));
    guard.complete(
        "Synthesized clean answer via Live-KV Differential Judge",
        total_comp_tokens,
        pre_meta.cached_tokens,
    );

    Ok(DeepResult {
        raw_text: clean_raw,
        completion_tokens: total_comp_tokens,
        finish_reason: judge_out.finish_reason,
        cached_tokens: pre_meta.cached_tokens,
        started_think: true,
        meta_reasoning_prefix: String::new(),
    })
}
