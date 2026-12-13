pub mod circuit;
pub mod retry;

use crate::control::{InstanceOutcome, RetryDecision};
use crate::state::{CircuitConfig, GatewayState};

pub use retry::RetryBudgetConfig;

#[derive(Debug, Clone, Default)]
pub struct ResilienceConfig {
    pub circuit: CircuitConfig,
    pub retry_budget: RetryBudgetConfig,
}

/// Coordinates per-instance circuit state transitions and gateway-wide retry eligibility.
pub struct ResilienceController {
    circuit_cfg: CircuitConfig,
    retry_policy: retry::RetryPolicy,
}

impl ResilienceController {
    pub fn new(config: ResilienceConfig) -> Self {
        Self {
            circuit_cfg: config.circuit,
            retry_policy: retry::RetryPolicy::new(config.retry_budget),
        }
    }

    pub fn report_outcome(
        &self,
        state: &GatewayState,
        instance_id: &str,
        outcome: InstanceOutcome,
    ) -> RetryDecision {
        let now_mono_ms = state.clock().mono_now_ms();
        circuit::apply_outcome(state, instance_id, outcome, now_mono_ms, &self.circuit_cfg);
        self.retry_policy.decide(state, outcome, now_mono_ms)
    }
}
