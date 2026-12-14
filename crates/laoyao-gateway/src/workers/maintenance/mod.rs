pub mod metrics;

use std::sync::Arc;
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::state::GatewayState;

pub use metrics::{build_admin_router, build_metrics_router, render_prometheus};

/// Periodically reclaims expired affinity entries, offline runtimes, and unused model assets.
pub async fn run_gc_loop(
    state: Arc<GatewayState>,
    interval: Duration,
    cancel: CancellationToken,
) {
    let mut ticker = tokio::time::interval(interval.max(Duration::from_secs(1)));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            _ = ticker.tick() => {
                state.gc_stale();
            }
        }
    }
}
