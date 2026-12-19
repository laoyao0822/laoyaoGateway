use crate::control::InstanceOutcome;
use crate::state::{CircuitConfig, GatewayState};

/// Drive `InstanceRuntime`'s controlled circuit breaker according to backend execution outcome.
pub fn apply_outcome(
    state: &GatewayState,
    instance_id: &str,
    outcome: InstanceOutcome,
    now_mono_ms: u64,
    cfg: &CircuitConfig,
) {
    let Some(rt) = state.runtime.instances.get(instance_id) else {
        return;
    };
    match outcome {
        InstanceOutcome::Success => rt.record_success(),
        InstanceOutcome::RetryableError | InstanceOutcome::UpstreamFailureNoRetry => {
            rt.record_retryable_failure(now_mono_ms, cfg);
        }
        InstanceOutcome::NonRetryableError | InstanceOutcome::Cancelled => {
            rt.release_cancelled_probe();
        }
    }
}
