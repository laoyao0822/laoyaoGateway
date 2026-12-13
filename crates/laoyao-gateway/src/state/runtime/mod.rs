pub mod instance;
pub mod pool_view;
pub mod quota;

pub use instance::{
    CircuitAcquire, CircuitConfig, CircuitState, InferDomainLoad, InferLoadPayload,
    InstanceLoadView, InstanceRuntime, RemoteMetrics, RuntimeStore,
};
pub use pool_view::{default_load_score, PoolKey, PoolLoadView, PoolRole, PoolThresholds, PoolViewStore};
pub use quota::{QuotaReject, QuotaStore};

/// Aggregate container for local high-frequency runtime soft state (not replicated across peers).
#[derive(Default)]
pub struct RuntimeRegistry {
    pub instances: RuntimeStore,
    pub pool_views: PoolViewStore,
    pub quotas: QuotaStore,
}

impl RuntimeRegistry {
    pub fn new() -> Self {
        Self::default()
    }
}
