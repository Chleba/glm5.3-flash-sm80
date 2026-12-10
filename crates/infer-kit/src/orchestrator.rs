//! Lightweight, zero-hot-path-overhead real-time tracker for Intelligence Modes
//! (`standard`, `-think` Self-Verify, `-pro` Parallel Synthesis, `-verify` Execution-in-the-Loop).
//!
//! Performance guarantees:
//! - Live per-path token counts use a single `Relaxed` `AtomicUsize::fetch_add` (~1 ns, lock-free).
//! - Orchestration stage/decision updates occur only at coarse phase boundaries (5-12x per request).
//! - Memory is strictly bounded (fixed ring buffers: 16 recent runs, 48 recent events).
//! - Serialization happens only when a dashboard/client polls `/api/telemetry`.

use crate::backend::{now_epoch_ms, BackendMessage};
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const MAX_RECENT_RUNS: usize = 16;
const MAX_EVENTS: usize = 48;

/// Lock-free live token counter updated inside decode callbacks (~1 ns, zero locks/allocs).
#[derive(Clone, Default)]
pub struct LiveTokenCounter(Option<Arc<AtomicUsize>>);

impl LiveTokenCounter {
    #[inline]
    pub fn add(&self, n: usize) {
        if let Some(ref a) = self.0 {
            a.fetch_add(n, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModeStatsSnapshot {
    pub standard_reqs: u64,
    pub think_reqs: u64,
    pub pro_reqs: u64,
    pub verify_reqs: u64,
    pub kv_clones: u64,
    pub consensus_skips: u64,
    pub agent_score_picks: u64,
    pub agent_selector_calls: u64,
    pub agent_recoveries: u64,
    pub judge_syntheses: u64,
    pub sandbox_runs: u64,
    pub verify_pass_r1: u64,
    pub verify_pass_repaired: u64,
    pub verify_failed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageStepSnapshot {
    pub key: String,
    pub title: String,
    /// "pending" | "active" | "done" | "skipped" | "pass" | "warn" | "fail"
    pub status: String,
    pub detail: String,
    pub elapsed_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PathLiveSnapshot {
    pub id: String,
    pub label: String,
    /// "primary" | "parallel" | "audit" | "retry" | "selector" | "judge" | "repair"
    pub role: String,
    pub slot_id: Option<usize>,
    /// "queued" | "running" | "done" | "winner" | "eliminated" | "skipped" | "failed"
    pub status: String,
    pub sampling_desc: String,
    pub think_budget: Option<usize>,
    pub tokens_generated: usize,
    pub elapsed_ms: u64,
    pub score: Option<i32>,
    pub test_passed: Option<usize>,
    pub test_total: Option<usize>,
    pub test_status: Option<String>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OrchestrationRunSnapshot {
    pub run_id: u64,
    pub model: String,
    pub mode: String,
    pub mode_badge: String,
    pub has_tools: bool,
    pub effort: String,
    pub think_budget: Option<usize>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prompt_preview: String,
    /// "running" | "done" | "error"
    pub status: String,
    pub current_phase: String,
    pub outcome: String,
    pub language: Option<String>,
    pub tests_spec: Option<String>,
    pub round: usize,
    pub max_rounds: usize,
    pub completion_tokens: usize,
    pub started_ms: u64,
    pub updated_ms: u64,
    pub elapsed_ms: u64,
    pub stages: Vec<StageStepSnapshot>,
    pub paths: Vec<PathLiveSnapshot>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OrchestrationEvent {
    pub ts_ms: u64,
    pub run_id: u64,
    pub mode_badge: String,
    /// "info" | "clone" | "parallel" | "consensus" | "judge" | "sandbox" | "pass" | "warn" | "repair" | "done"
    pub kind: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OrchestrationSnapshot {
    pub stats: ModeStatsSnapshot,
    pub active_runs: Vec<OrchestrationRunSnapshot>,
    pub recent_runs: Vec<OrchestrationRunSnapshot>,
    pub events: Vec<OrchestrationEvent>,
}

struct PathState {
    id: String,
    label: String,
    role: String,
    slot_id: Option<usize>,
    status: String,
    sampling_desc: String,
    think_budget: Option<usize>,
    live_tokens: Arc<AtomicUsize>,
    final_tokens: usize,
    started_ms: u64,
    final_elapsed_ms: Option<u64>,
    score: Option<i32>,
    test_passed: Option<usize>,
    test_total: Option<usize>,
    test_status: Option<String>,
    note: String,
}

impl PathState {
    fn to_snapshot(&self, now_ms: u64) -> PathLiveSnapshot {
        let live_tok = self.live_tokens.load(Ordering::Relaxed);
        let tokens_generated = self.final_tokens.max(live_tok);
        let elapsed_ms = self
            .final_elapsed_ms
            .unwrap_or_else(|| now_ms.saturating_sub(self.started_ms));
        PathLiveSnapshot {
            id: self.id.clone(),
            label: self.label.clone(),
            role: self.role.clone(),
            slot_id: self.slot_id,
            status: self.status.clone(),
            sampling_desc: self.sampling_desc.clone(),
            think_budget: self.think_budget,
            tokens_generated,
            elapsed_ms,
            score: self.score,
            test_passed: self.test_passed,
            test_total: self.test_total,
            test_status: self.test_status.clone(),
            note: self.note.clone(),
        }
    }
}

struct RunState {
    run_id: u64,
    model: String,
    mode: String,
    mode_badge: String,
    has_tools: bool,
    effort: String,
    think_budget: Option<usize>,
    prompt_tokens: usize,
    cached_tokens: usize,
    prompt_preview: String,
    status: String,
    current_phase: String,
    outcome: String,
    language: Option<String>,
    tests_spec: Option<String>,
    round: usize,
    max_rounds: usize,
    final_completion_tokens: Option<usize>,
    started_ms: u64,
    updated_ms: u64,
    final_elapsed_ms: Option<u64>,
    stages: Vec<StageStepSnapshot>,
    paths: Vec<PathState>,
}

impl RunState {
    fn to_snapshot(&self, now_ms: u64) -> OrchestrationRunSnapshot {
        let paths: Vec<PathLiveSnapshot> = self.paths.iter().map(|p| p.to_snapshot(now_ms)).collect();
        let live_sum: usize = paths.iter().map(|p| p.tokens_generated).sum();
        let completion_tokens = self.final_completion_tokens.unwrap_or(live_sum).max(live_sum);
        let elapsed_ms = self
            .final_elapsed_ms
            .unwrap_or_else(|| now_ms.saturating_sub(self.started_ms));
        OrchestrationRunSnapshot {
            run_id: self.run_id,
            model: self.model.clone(),
            mode: self.mode.clone(),
            mode_badge: self.mode_badge.clone(),
            has_tools: self.has_tools,
            effort: self.effort.clone(),
            think_budget: self.think_budget,
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached_tokens,
            prompt_preview: self.prompt_preview.clone(),
            status: self.status.clone(),
            current_phase: self.current_phase.clone(),
            outcome: self.outcome.clone(),
            language: self.language.clone(),
            tests_spec: self.tests_spec.clone(),
            round: self.round,
            max_rounds: self.max_rounds,
            completion_tokens,
            started_ms: self.started_ms,
            updated_ms: self.updated_ms,
            elapsed_ms,
            stages: self.stages.clone(),
            paths,
        }
    }
}

#[derive(Default)]
struct ModeStatsAtomics {
    standard_reqs: AtomicU64,
    think_reqs: AtomicU64,
    pro_reqs: AtomicU64,
    verify_reqs: AtomicU64,
    kv_clones: AtomicU64,
    consensus_skips: AtomicU64,
    agent_score_picks: AtomicU64,
    agent_selector_calls: AtomicU64,
    agent_recoveries: AtomicU64,
    judge_syntheses: AtomicU64,
    sandbox_runs: AtomicU64,
    verify_pass_r1: AtomicU64,
    verify_pass_repaired: AtomicU64,
    verify_failed: AtomicU64,
}

impl ModeStatsAtomics {
    fn snapshot(&self) -> ModeStatsSnapshot {
        ModeStatsSnapshot {
            standard_reqs: self.standard_reqs.load(Ordering::Relaxed),
            think_reqs: self.think_reqs.load(Ordering::Relaxed),
            pro_reqs: self.pro_reqs.load(Ordering::Relaxed),
            verify_reqs: self.verify_reqs.load(Ordering::Relaxed),
            kv_clones: self.kv_clones.load(Ordering::Relaxed),
            consensus_skips: self.consensus_skips.load(Ordering::Relaxed),
            agent_score_picks: self.agent_score_picks.load(Ordering::Relaxed),
            agent_selector_calls: self.agent_selector_calls.load(Ordering::Relaxed),
            agent_recoveries: self.agent_recoveries.load(Ordering::Relaxed),
            judge_syntheses: self.judge_syntheses.load(Ordering::Relaxed),
            sandbox_runs: self.sandbox_runs.load(Ordering::Relaxed),
            verify_pass_r1: self.verify_pass_r1.load(Ordering::Relaxed),
            verify_pass_repaired: self.verify_pass_repaired.load(Ordering::Relaxed),
            verify_failed: self.verify_failed.load(Ordering::Relaxed),
        }
    }

    fn reset(&self) {
        self.standard_reqs.store(0, Ordering::Relaxed);
        self.think_reqs.store(0, Ordering::Relaxed);
        self.pro_reqs.store(0, Ordering::Relaxed);
        self.verify_reqs.store(0, Ordering::Relaxed);
        self.kv_clones.store(0, Ordering::Relaxed);
        self.consensus_skips.store(0, Ordering::Relaxed);
        self.agent_score_picks.store(0, Ordering::Relaxed);
        self.agent_selector_calls.store(0, Ordering::Relaxed);
        self.agent_recoveries.store(0, Ordering::Relaxed);
        self.judge_syntheses.store(0, Ordering::Relaxed);
        self.sandbox_runs.store(0, Ordering::Relaxed);
        self.verify_pass_r1.store(0, Ordering::Relaxed);
        self.verify_pass_repaired.store(0, Ordering::Relaxed);
        self.verify_failed.store(0, Ordering::Relaxed);
    }
}

struct TrackerInner {
    active: Vec<RunState>,
    recent: VecDeque<OrchestrationRunSnapshot>,
    events: VecDeque<OrchestrationEvent>,
}

pub struct OrchestrationTracker {
    next_id: AtomicU64,
    stats: ModeStatsAtomics,
    inner: Mutex<TrackerInner>,
}

impl OrchestrationTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            next_id: AtomicU64::new(1),
            stats: ModeStatsAtomics::default(),
            inner: Mutex::new(TrackerInner {
                active: Vec::with_capacity(8),
                recent: VecDeque::with_capacity(MAX_RECENT_RUNS + 1),
                events: VecDeque::with_capacity(MAX_EVENTS + 1),
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin_run(
        self: &Arc<Self>,
        model: &str,
        mode: &str,
        mode_badge: &str,
        has_tools: bool,
        effort: &str,
        think_budget: Option<usize>,
        prompt_tokens: usize,
        prompt_preview: String,
        initial_phase: &str,
        stages: Vec<(&str, &str)>,
    ) -> RunGuard {
        let run_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        match mode {
            "standard" => {
                self.stats.standard_reqs.fetch_add(1, Ordering::Relaxed);
            }
            "self-verify" => {
                self.stats.think_reqs.fetch_add(1, Ordering::Relaxed);
            }
            "parallel-synthesis" => {
                self.stats.pro_reqs.fetch_add(1, Ordering::Relaxed);
            }
            "execution-verify" => {
                self.stats.verify_reqs.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }

        let now = now_epoch_ms();
        let stage_steps = stages
            .into_iter()
            .map(|(k, title)| StageStepSnapshot {
                key: k.to_string(),
                title: title.to_string(),
                status: "pending".to_string(),
                detail: String::new(),
                elapsed_ms: None,
            })
            .collect();

        let state = RunState {
            run_id,
            model: model.to_string(),
            mode: mode.to_string(),
            mode_badge: mode_badge.to_string(),
            has_tools,
            effort: effort.to_string(),
            think_budget,
            prompt_tokens,
            cached_tokens: 0,
            prompt_preview,
            status: "running".to_string(),
            current_phase: initial_phase.to_string(),
            outcome: String::new(),
            language: None,
            tests_spec: None,
            round: 1,
            max_rounds: 1,
            final_completion_tokens: None,
            started_ms: now,
            updated_ms: now,
            final_elapsed_ms: None,
            stages: stage_steps,
            paths: Vec::new(),
        };

        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.active.push(state);
        push_event_locked(
            &mut g.events,
            now,
            run_id,
            mode_badge,
            "info",
            format!(
                "Started {} ({}{}, effort={})",
                model,
                mode,
                if has_tools { ", tools" } else { "" },
                effort
            ),
        );

        RunGuard {
            tracker: Some(self.clone()),
            run_id,
            mode_badge: mode_badge.to_string(),
            finished: false,
        }
    }

    pub fn snapshot(&self, now_ms: u64) -> OrchestrationSnapshot {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let active_runs = g
            .active
            .iter()
            .rev()
            .map(|r| r.to_snapshot(now_ms))
            .collect();
        let recent_runs = g.recent.iter().cloned().collect();
        let events = g.events.iter().cloned().collect();
        OrchestrationSnapshot {
            stats: self.stats.snapshot(),
            active_runs,
            recent_runs,
            events,
        }
    }

    pub fn reset(&self) {
        self.stats.reset();
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.recent.clear();
        g.events.clear();
    }
}

fn push_event_locked(
    events: &mut VecDeque<OrchestrationEvent>,
    ts_ms: u64,
    run_id: u64,
    mode_badge: &str,
    kind: &str,
    message: String,
) {
    if events.len() >= MAX_EVENTS {
        events.pop_back();
    }
    events.push_front(OrchestrationEvent {
        ts_ms,
        run_id,
        mode_badge: mode_badge.to_string(),
        kind: kind.to_string(),
        message,
    });
}

/// RAII handle for an in-flight orchestration run.
pub struct RunGuard {
    tracker: Option<Arc<OrchestrationTracker>>,
    run_id: u64,
    mode_badge: String,
    finished: bool,
}

impl RunGuard {
    pub fn noop() -> Self {
        Self {
            tracker: None,
            run_id: 0,
            mode_badge: String::new(),
            finished: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_opt(
        tracker: Option<&Arc<OrchestrationTracker>>,
        model: &str,
        mode: &str,
        mode_badge: &str,
        has_tools: bool,
        effort: &str,
        think_budget: Option<usize>,
        prompt_tokens: usize,
        prompt_preview: String,
        initial_phase: &str,
        stages: Vec<(&str, &str)>,
    ) -> Self {
        match tracker {
            Some(t) => t.begin_run(
                model,
                mode,
                mode_badge,
                has_tools,
                effort,
                think_budget,
                prompt_tokens,
                prompt_preview,
                initial_phase,
                stages,
            ),
            None => Self::noop(),
        }
    }

    fn with_run<F: FnOnce(&mut RunState, u64)>(&self, f: F) {
        let Some(ref t) = self.tracker else {
            return;
        };
        let now = now_epoch_ms();
        let mut g = t.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(run) = g.active.iter_mut().find(|r| r.run_id == self.run_id) {
            run.updated_ms = now;
            f(run, now);
        }
    }

    pub fn set_phase(&self, phase: impl Into<String>) {
        let p = phase.into();
        self.with_run(|r, _| r.current_phase = p);
    }

    pub fn set_prompt_info(&self, prompt_tokens: usize, cached_tokens: usize, think_budget: Option<usize>) {
        self.with_run(|r, _| {
            r.prompt_tokens = prompt_tokens;
            r.cached_tokens = cached_tokens;
            if think_budget.is_some() {
                r.think_budget = think_budget;
            }
        });
    }

    pub fn set_verify_meta(
        &self,
        language: Option<&str>,
        tests_spec: Option<String>,
        round: usize,
        max_rounds: usize,
    ) {
        let lang_s = language.map(|s| s.to_string());
        self.with_run(|r, _| {
            if lang_s.is_some() {
                r.language = lang_s;
            }
            if tests_spec.is_some() {
                r.tests_spec = tests_spec;
            }
            r.round = round;
            r.max_rounds = max_rounds;
        });
    }

    pub fn upsert_stage(
        &self,
        key: &str,
        title: &str,
        status: &str,
        detail: impl Into<String>,
        elapsed_ms: Option<u64>,
    ) {
        let det = detail.into();
        self.with_run(|r, _| {
            if let Some(st) = r.stages.iter_mut().find(|s| s.key == key) {
                if !title.is_empty() {
                    st.title = title.to_string();
                }
                st.status = status.to_string();
                st.detail = det;
                if elapsed_ms.is_some() {
                    st.elapsed_ms = elapsed_ms;
                }
            } else {
                r.stages.push(StageStepSnapshot {
                    key: key.to_string(),
                    title: title.to_string(),
                    status: status.to_string(),
                    detail: det,
                    elapsed_ms,
                });
            }
        });
    }

    pub fn update_stage(&self, key: &str, status: &str, detail: impl Into<String>, elapsed_ms: Option<u64>) {
        self.upsert_stage(key, "", status, detail, elapsed_ms);
    }

    pub fn start_path(
        &self,
        id: &str,
        label: &str,
        role: &str,
        slot_id: Option<usize>,
        sampling_desc: impl Into<String>,
        think_budget: Option<usize>,
    ) -> LiveTokenCounter {
        let Some(ref t) = self.tracker else {
            return LiveTokenCounter::default();
        };
        let live_tokens = Arc::new(AtomicUsize::new(0));
        let ret = LiveTokenCounter(Some(live_tokens.clone()));
        let now = now_epoch_ms();
        let samp = sampling_desc.into();
        let mut g = t.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(run) = g.active.iter_mut().find(|r| r.run_id == self.run_id) {
            run.updated_ms = now;
            run.paths.push(PathState {
                id: id.to_string(),
                label: label.to_string(),
                role: role.to_string(),
                slot_id,
                status: "running".to_string(),
                sampling_desc: samp,
                think_budget,
                live_tokens,
                final_tokens: 0,
                started_ms: now,
                final_elapsed_ms: None,
                score: None,
                test_passed: None,
                test_total: None,
                test_status: None,
                note: String::new(),
            });
        }
        ret
    }

    pub fn finish_path(&self, id: &str, status: &str, tokens: usize, elapsed_ms: u64, note: impl Into<String>) {
        let note_s = note.into();
        self.with_run(|r, _| {
            if let Some(p) = r.paths.iter_mut().find(|p| p.id == id) {
                p.status = status.to_string();
                p.final_tokens = tokens;
                p.final_elapsed_ms = Some(elapsed_ms);
                if !note_s.is_empty() {
                    p.note = note_s;
                }
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_path_eval(
        &self,
        id: &str,
        status: &str,
        score: Option<i32>,
        test_passed: Option<usize>,
        test_total: Option<usize>,
        test_status: Option<String>,
        note: impl Into<String>,
    ) {
        let note_s = note.into();
        self.with_run(|r, _| {
            if let Some(p) = r.paths.iter_mut().find(|p| p.id == id) {
                if !status.is_empty() {
                    p.status = status.to_string();
                }
                if score.is_some() {
                    p.score = score;
                }
                if test_passed.is_some() {
                    p.test_passed = test_passed;
                }
                if test_total.is_some() {
                    p.test_total = test_total;
                }
                if test_status.is_some() {
                    p.test_status = test_status;
                }
                if !note_s.is_empty() {
                    p.note = note_s;
                }
            }
        });
    }

    pub fn event(&self, kind: &str, message: impl Into<String>) {
        let Some(ref t) = self.tracker else {
            return;
        };
        let now = now_epoch_ms();
        let mut g = t.inner.lock().unwrap_or_else(|e| e.into_inner());
        push_event_locked(&mut g.events, now, self.run_id, &self.mode_badge, kind, message.into());
    }

    pub fn inc_kv_clone(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.kv_clones.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_consensus_skip(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.consensus_skips.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_agent_score_pick(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.agent_score_picks.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_agent_selector(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.agent_selector_calls.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_agent_recovery(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.agent_recoveries.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_judge_synthesis(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.judge_syntheses.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_sandbox_run(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.sandbox_runs.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_verify_pass_r1(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.verify_pass_r1.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_verify_pass_repaired(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.verify_pass_repaired.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn inc_verify_failed(&self) {
        if let Some(ref t) = self.tracker {
            t.stats.verify_failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn complete(mut self, outcome: impl Into<String>, completion_tokens: usize, cached_tokens: usize) {
        self.finished = true;
        let outcome_s = outcome.into();
        let Some(ref t) = self.tracker else {
            return;
        };
        let now = now_epoch_ms();
        let mut g = t.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.active.iter().position(|r| r.run_id == self.run_id) {
            let mut run = g.active.remove(pos);
            run.status = "done".to_string();
            run.current_phase = outcome_s.clone();
            run.outcome = outcome_s.clone();
            run.final_completion_tokens = Some(completion_tokens);
            run.cached_tokens = cached_tokens.max(run.cached_tokens);
            run.updated_ms = now;
            run.final_elapsed_ms = Some(now.saturating_sub(run.started_ms));
            let snap = run.to_snapshot(now);
            let elapsed_ms = snap.elapsed_ms;
            if g.recent.len() >= MAX_RECENT_RUNS {
                g.recent.pop_back();
            }
            g.recent.push_front(snap);
            push_event_locked(
                &mut g.events,
                now,
                self.run_id,
                &self.mode_badge,
                "done",
                format!(
                    "Done in {:.2}s ({} tok) · {}",
                    elapsed_ms as f64 / 1000.0,
                    completion_tokens,
                    outcome_s
                ),
            );
        }
    }

    pub fn fail(mut self, err: impl Into<String>) {
        self.finished = true;
        self.finish_as_error(&err.into());
    }

    fn finish_as_error(&self, err_msg: &str) {
        let Some(ref t) = self.tracker else {
            return;
        };
        let now = now_epoch_ms();
        let mut g = t.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.active.iter().position(|r| r.run_id == self.run_id) {
            let mut run = g.active.remove(pos);
            run.status = "error".to_string();
            run.current_phase = err_msg.to_string();
            run.outcome = err_msg.to_string();
            run.updated_ms = now;
            run.final_elapsed_ms = Some(now.saturating_sub(run.started_ms));
            let snap = run.to_snapshot(now);
            if g.recent.len() >= MAX_RECENT_RUNS {
                g.recent.pop_back();
            }
            g.recent.push_front(snap);
            push_event_locked(
                &mut g.events,
                now,
                self.run_id,
                &self.mode_badge,
                "warn",
                format!("Run aborted: {}", err_msg),
            );
        }
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finish_as_error("Request ended before completion");
        }
    }
}

/// Extract a compact single-line preview of the latest user message (max ~96 chars).
pub fn extract_prompt_preview(messages: &[BackendMessage]) -> String {
    let mut raw = String::new();
    for m in messages.iter().rev() {
        if m.role == "user" {
            match &m.content {
                serde_json::Value::String(s) => {
                    raw = s.clone();
                    break;
                }
                serde_json::Value::Array(arr) => {
                    for part in arr {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            raw.push_str(t);
                            raw.push(' ');
                        }
                    }
                    if !raw.is_empty() {
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let max_chars = 96;
    if compact.chars().count() <= max_chars {
        compact
    } else {
        let mut out: String = compact.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orchestration_lifecycle_and_live_counters() {
        let tracker = OrchestrationTracker::new();
        let guard = tracker.begin_run(
            "glm-5.3-flash-pro",
            "parallel-synthesis",
            "PRO",
            false,
            "High",
            Some(12288),
            512,
            "Write a lock-free ring buffer in Rust".into(),
            "Prefilling prompt...",
            vec![("prefill", "Prefill"), ("clone", "KV Clone"), ("parallel", "Parallel 2-Path")],
        );
        guard.update_stage("prefill", "done", "512/512 cached", Some(12));
        guard.inc_kv_clone();
        let c1 = guard.start_path("path1", "Path 1 · Greedy DFlash2", "primary", Some(0), "T=0.0 · DFlash2 K=7", Some(12288));
        let c2 = guard.start_path("path2", "Path 2 · Diverse", "parallel", Some(1), "T=0.35 · min_p=0.06", Some(7987));
        c1.add(42);
        c2.add(35);

        let mid = tracker.snapshot(now_epoch_ms());
        assert_eq!(mid.stats.pro_reqs, 1);
        assert_eq!(mid.stats.kv_clones, 1);
        assert_eq!(mid.active_runs.len(), 1);
        assert_eq!(mid.active_runs[0].completion_tokens, 77);

        guard.finish_path("path1", "winner", 100, 1200, "Exact consensus");
        guard.finish_path("path2", "done", 98, 1250, "Matched Path 1");
        guard.inc_consensus_skip();
        guard.complete("Exact consensus fast-path (saved Judge)", 198, 512);

        let end = tracker.snapshot(now_epoch_ms());
        assert!(end.active_runs.is_empty());
        assert_eq!(end.recent_runs.len(), 1);
        assert_eq!(end.recent_runs[0].status, "done");
        assert_eq!(end.stats.consensus_skips, 1);
    }

    #[test]
    fn test_drop_guard_cleans_up_on_early_return() {
        let tracker = OrchestrationTracker::new();
        {
            let _guard = tracker.begin_run(
                "glm-5.3-flash-verify",
                "execution-verify",
                "VERIFY",
                false,
                "High",
                None,
                100,
                "Solve problem".into(),
                "Prefilling...",
                vec![("prefill", "Prefill")],
            );
        }
        let snap = tracker.snapshot(now_epoch_ms());
        assert!(snap.active_runs.is_empty());
        assert_eq!(snap.recent_runs.len(), 1);
        assert_eq!(snap.recent_runs[0].status, "error");
    }
}
