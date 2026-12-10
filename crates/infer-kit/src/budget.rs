//! Intelligence-mode routing (`standard`, `-think`, `-pro`, `-verify`) and
//! Adaptive Thinking-Budget Controller.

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
/// code/tool-call payload and keeping the backend's spiral-loop detector armed.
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

    let raw_lc = raw_effort
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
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
    if cap >= 64 {
        Some(cap)
    } else {
        None
    }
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
        assert_eq!(IntelligenceMode::from_model_name(Some("my-client-model-verify")), IntelligenceMode::ExecutionVerify);
    }

    #[test]
    fn test_compute_think_budget_scaling() {
        assert_eq!(compute_think_budget(16384, Some("high"), "High", false, None), Some(12288));
        assert_eq!(compute_think_budget(32768, Some("max"), "Max", false, None), Some(20480));
        let b8 = compute_think_budget(8192, Some("high"), "High", false, None).unwrap();
        assert!((5500..=6000).contains(&b8), "unexpected 8K think budget: {}", b8);
        assert_eq!(compute_think_budget(16384, Some("high"), "High", true, None), Some(6144));
        assert_eq!(compute_think_budget(16384, Some("max"), "Max", false, Some(0)), Some(0));
    }
}
