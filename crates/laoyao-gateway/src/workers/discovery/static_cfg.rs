use std::sync::Arc;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::config::StaticTopologyConfig;
use crate::execution::transport::ChannelPool;
use crate::state::{FullTopology, GatewayState, PeerGateway, PeerLifecycle};
use crate::workers::discovery::{evict_removed_channels, TopologySource};

/// Local static topology source requiring no external etcd cluster.
pub struct StaticTopologySource {
    topology: FullTopology,
}

impl StaticTopologySource {
    pub fn from_config(
        cfg: &StaticTopologyConfig,
        self_peer: Option<PeerGateway>,
    ) -> Result<Self, String> {
        let mut topology = cfg.into_full_topology().map_err(|e| e.to_string())?;
        if let Some(peer) = self_peer {
            if !topology.peers.iter().any(|p| p.node_id == peer.node_id) {
                topology.peers.push(peer);
            }
        }
        Ok(Self { topology })
    }

    pub fn from_topology(topology: FullTopology) -> Self {
        Self { topology }
    }
}

#[async_trait]
impl TopologySource for StaticTopologySource {
    async fn load_initial(
        &self,
        state: &Arc<GatewayState>,
        channel_pool: &Arc<ChannelPool>,
    ) -> Result<(), String> {
        let report = state.replace_topology(1, self.topology.clone()).await;
        evict_removed_channels(&report, channel_pool);
        if !report.failed_variants.is_empty() && state.snapshot().variants.is_empty() {
            return Err(format!(
                "all model variants failed to load: {:?}",
                report.failed_variants
            ));
        }
        Ok(())
    }

    async fn update_self_lifecycle(&self, _lifecycle: PeerLifecycle) -> Result<(), String> {
        Ok(())
    }

    async fn run_watch(
        self: Arc<Self>,
        _state: Arc<GatewayState>,
        _channel_pool: Arc<ChannelPool>,
        cancel: CancellationToken,
    ) {
        cancel.cancelled().await;
    }

    async fn shutdown(&self) {}
}
