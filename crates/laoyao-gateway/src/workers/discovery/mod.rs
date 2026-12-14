pub mod etcd;
pub mod static_cfg;

use std::sync::Arc;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::execution::transport::ChannelPool;
use crate::state::{GatewayState, PeerLifecycle, TopologyApplyReport};

pub use etcd::EtcdTopologySource;
pub use static_cfg::StaticTopologySource;

/// Control-plane topology source (production `etcd` or local static config).
#[async_trait]
pub trait TopologySource: Send + Sync {
    async fn load_initial(
        &self,
        state: &Arc<GatewayState>,
        channel_pool: &Arc<ChannelPool>,
    ) -> Result<(), String>;

    async fn update_self_lifecycle(&self, lifecycle: PeerLifecycle) -> Result<(), String>;

    async fn run_watch(
        self: Arc<Self>,
        state: Arc<GatewayState>,
        channel_pool: Arc<ChannelPool>,
        cancel: CancellationToken,
    );

    async fn shutdown(&self);
}

pub(crate) fn evict_removed_channels(
    report: &TopologyApplyReport,
    channel_pool: &ChannelPool,
) {
    for addr in &report.removed_grpc_addrs {
        channel_pool.remove_instance(addr);
    }
    for (variant, err) in &report.failed_variants {
        tracing::error!(
            model = %variant.model_id,
            version = %variant.weight_version,
            error = %err,
            "failed to load model assets during topology update"
        );
    }
}
