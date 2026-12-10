//! `infer-kit`: Reusable, model-agnostic & hardware-agnostic Test-Time Compute,
//! Kernel-Hardened Sandbox, and Live Orchestration Kit for custom LLM inference engines.
//!
//! Zero CUDA, zero GPU-vendor, and zero model-architecture dependencies.
//! Plug any inference backend into [`backend::InferenceBackend`] to unlock:
//! - `-think` ([`deep_think::run_self_verify`])
//! - `-pro` ([`deep_think::run_parallel_synthesis`] + [`consensus`])
//! - `-verify` ([`verifier::run_execution_verify`] + [`sandbox`])
//! - Real-time lock-free dashboard telemetry ([`orchestrator::OrchestrationTracker`])

pub mod backend;
pub mod budget;
pub mod consensus;
pub mod deep_think;
pub mod orchestrator;
pub mod sandbox;
pub mod verifier;
