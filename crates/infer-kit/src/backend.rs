//! Model-agnostic & hardware-agnostic `InferenceBackend` trait for `infer-kit`.
//!
//! Implement this single trait for any custom inference engine (CUDA, ROCm, Metal, CPU,
//! multi-GPU pipeline, or remote runtime) to immediately unlock:
//! - `-think` (Self-Verify & Refine + Agent Anti-Loop Recovery)
//! - `-pro` (Parallel 2-Path Differential Synthesis + KV Clone + Smart Consensus + Live-KV Judge)
//! - `-verify` (Kernel-Hardened Sandboxed Execution-in-the-Loop + Live-KV Self-Debug Repair)
//! - Lock-free real-time `OrchestrationTracker` telemetry for live dashboards.

use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

/// Current Unix epoch timestamp in milliseconds.
#[inline]
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Minimal OpenAI-compatible chat message representation (independent of any tokenizer/engine crate).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendMessage {
    pub role: String,
    #[serde(default)]
    pub content: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Sampling and thinking-budget parameters passed from `infer-kit` to the backend.
#[derive(Debug, Clone)]
pub struct GenParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    /// `None` = disabled, `Some(0)` = spiral-guard only (uncapped), `Some(n)` = max thinking tokens.
    pub think_budget: Option<usize>,
}

impl GenParams {
    pub fn greedy(think_budget: Option<usize>) -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: None,
            think_budget,
        }
    }
}

/// Result of a single decode or generate call on a backend slot.
#[derive(Debug, Clone)]
pub struct GenOutput {
    pub gen_ids: Vec<i32>,
    pub finish_reason: &'static str,
    pub cached_tokens: usize,
}

/// Metadata returned by a backend prefill call.
#[derive(Debug, Clone)]
pub struct PrefillMeta {
    pub cached_tokens: usize,
    pub has_images: bool,
    pub has_spec: bool,
}

/// Parsed tool call summary used for consensus matching and anti-loop scoring.
#[derive(Debug, Clone)]
pub struct ToolCallInfo {
    pub name: String,
    pub arguments: String,
}

/// Result of parsing tool calls from visible model output.
#[derive(Debug, Clone)]
pub struct ParsedToolCalls {
    pub clean_content: String,
    pub calls: Vec<ToolCallInfo>,
}

/// Final result returned by `-think`, `-pro`, or `-verify`.
#[derive(Debug, Clone)]
pub struct DeepResult {
    pub raw_text: String,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    pub cached_tokens: usize,
    pub started_think: bool,
    pub meta_reasoning_prefix: String,
}

/// Core hardware- and model-agnostic inference engine interface.
///
/// Methods take `&self` so parallel 2-path decoding can run concurrently inside `std::thread::scope`.
pub trait InferenceBackend: Sync {
    type Slot: Send;
    type PreparedPrompt: Send + Sync;
    type PrefillState: Send + Sync;

    /// Maximum sequence length supported per KV slot.
    fn max_seq_per_slot(&self) -> usize;

    /// Normalize a raw reasoning-effort hint (`"low"`, `"medium"`, `"high"`, `"max"`, etc.)
    /// into `(canonical_label, thinking_enabled)`.
    fn normalize_effort(&self, raw_effort: Option<&str>, thinking: bool) -> (&'static str, bool);

    /// Format chat messages (plus any bound tools/images) and tokenize into prompt IDs.
    fn prepare_prompt(
        &self,
        messages: &[BackendMessage],
        raw_effort: Option<&str>,
        enable_thinking: bool,
    ) -> Result<Self::PreparedPrompt, String>;

    /// Token count of a prepared prompt.
    fn prompt_len(&self, prompt: &Self::PreparedPrompt) -> usize;

    /// Encode arbitrary raw text back into token IDs (used to stream final clean merged output).
    fn encode_text(&self, text: &str) -> Result<Vec<i32>, String>;

    /// Decode token IDs into UTF-8 text.
    fn decode_tokens(&self, ids: &[i32]) -> Result<String, String>;

    /// Split raw model output into `(optional_reasoning, visible_answer)`.
    fn split_reasoning(&self, raw: &str, started_in_think: bool) -> (Option<String>, String);

    /// Parse tool calls from visible model output (no-op empty list if no tools bound).
    fn parse_tool_calls(&self, visible: &str) -> ParsedToolCalls;

    /// Acquire the best KV slot for this prepared prompt (preferring prefix-cache hit).
    fn acquire_slot(&self, prompt: &Self::PreparedPrompt, prefer_spec: bool) -> Self::Slot;

    /// Non-blockingly try to grab an additional free KV slot for parallel branching.
    fn try_acquire_extra_slot(&self) -> Option<Self::Slot>;

    /// Numeric slot identifier for telemetry & dashboard display.
    fn slot_id(&self, slot: &Self::Slot) -> usize;

    /// Prefill a prompt onto `slot` without decoding yet.
    fn prefill_only(
        &self,
        slot: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        want_spec: bool,
        save_ckpt: bool,
    ) -> Result<(Self::PrefillState, PrefillMeta), String>;

    /// Clone exact KV/recurrent/spec prefix state from `src` to `dst` (e.g. `<0.5ms` GPU D2D).
    fn clone_slot_prefix(
        &self,
        src: &Self::Slot,
        dst: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        meta: &PrefillMeta,
        save_dst_ckpt0: bool,
    ) -> Result<(), String>;

    /// Decode from an already-prefilled (or KV-cloned) slot.
    fn decode_from_prefilled(
        &self,
        slot: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        prefill: &Self::PrefillState,
        max_new: usize,
        params: &GenParams,
        on_tokens: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenOutput, String>;

    /// Full prefill + decode in one call (reusing Live / Ckpt prefix cache on `slot`).
    fn generate_slot(
        &self,
        slot: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        max_new: usize,
        params: &GenParams,
        on_tokens: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenOutput, String>;

    /// Optional telemetry hooks so engines with internal counters stay in sync.
    fn record_deep_request(&self) {}
    fn record_deep_candidate(&self) {}
    fn record_deep_consensus_skip(&self) {}
    fn record_deep_refinement(&self) {}
}
