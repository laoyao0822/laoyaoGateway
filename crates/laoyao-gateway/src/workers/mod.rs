pub mod discovery;
pub mod maintenance;
pub mod peer_sync;
pub mod poller;

use std::sync::Arc;
use std::time::Duration;

use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::config::WorkersTuningConfig;
use crate::execution::transport::ChannelPool;
use crate::state::{GatewayState, PeerLifecycle};
use crate::workers::discovery::TopologySource;
use crate::workers::peer_sync::PeerSyncConfig;
use crate::workers::poller::{MetricsPoller, MetricsPollerConfig};

#[derive(Debug, Clone)]
pub struct WorkersConfig {
    pub poller: MetricsPollerConfig,
    pub peer_sync: PeerSyncConfig,
    pub gc_interval: Duration,
    pub graceful_shutdown_timeout: Duration,
}

impl From<&WorkersTuningConfig> for WorkersConfig {
    fn from(c: &WorkersTuningConfig) -> Self {
        Self {
            poller: MetricsPollerConfig {
                interval: Duration::from_millis(c.poll_interval_ms),
                timeout: Duration::from_millis(c.poll_timeout_ms),
                max_concurrency: c.poll_max_concurrency,
                unhealthy_threshold: c.poll_unhealthy_threshold,
            },
            peer_sync: PeerSyncConfig {
                flush_interval: Duration::from_millis(c.peer_sync_flush_interval_ms),
                max_batch_records: c.peer_sync_max_batch_records,
                bootstrap_timeout: Duration::from_millis(c.peer_sync_bootstrap_timeout_ms),
                snapshot_chunk_size: c.peer_sync_snapshot_chunk_size,
                connect_timeout: Duration::from_secs(2),
            },
            gc_interval: Duration::from_millis(c.gc_interval_ms),
            graceful_shutdown_timeout: Duration::from_millis(c.graceful_shutdown_timeout_ms),
        }
    }
}

/// Orchestrates cold-start warmup, resident background workers, and graceful drain/shutdown.
pub struct BackgroundWorkers {
    discovery: Arc<dyn TopologySource>,
    state: Arc<GatewayState>,
    cfg: WorkersConfig,
    cancel: CancellationToken,
    tasks: Vec<JoinHandle<()>>,
}

impl BackgroundWorkers {
    /// Execute the 4-step startup warmup before opening `/ready`, then spawn all resident workers:
    /// 1) Load initial topology & text assets (+ register self as `Starting` in etcd);
    /// 2) Run initial concurrent `GET /load` poll & build initial `PoolLoadView`s;
    /// 3) Warm-bootstrap affinity snapshot from oldest `Ready` peer (0ms skip if none);
    /// 4) Mark `Ready` locally and in etcd, then spawn resident watch/poller/peer_sync/gc tasks.
    pub async fn start(
        state: Arc<GatewayState>,
        discovery: Arc<dyn TopologySource>,
        channel_pool: Arc<ChannelPool>,
        peer_sync_enabled: bool,
        cfg: WorkersConfig,
        cancel: CancellationToken,
    ) -> Result<Self, String> {
        discovery.load_initial(&state, &channel_pool).await?;

        let poller = MetricsPoller::new(cfg.poller);
        poller.poll_once(&state).await;

        if peer_sync_enabled {
            let _ = peer_sync::bootstrap_from_peers(
                &state,
                cfg.peer_sync.bootstrap_timeout,
                cfg.peer_sync.snapshot_chunk_size,
            )
            .await;
        }

        state.set_ready();
        if let Err(err) = discovery.update_self_lifecycle(PeerLifecycle::Ready).await {
            tracing::warn!(%err, "failed to publish Ready lifecycle to discovery source");
        }

        let mut tasks = Vec::new();
        {
            let d = discovery.clone();
            let s = state.clone();
            let p = channel_pool.clone();
            let c = cancel.clone();
            tasks.push(tokio::spawn(async move {
                d.run_watch(s, p, c).await;
            }));
        }
        {
            let s = state.clone();
            let c = cancel.clone();
            tasks.push(tokio::spawn(async move {
                poller.run(s, c).await;
            }));
        }
        if peer_sync_enabled {
            let s = state.clone();
            let ps_cfg = cfg.peer_sync;
            let c = cancel.clone();
            tasks.push(tokio::spawn(async move {
                peer_sync::run_peer_fanout(s, ps_cfg, c).await;
            }));
        }
        {
            let s = state.clone();
            let gc_int = cfg.gc_interval;
            let c = cancel.clone();
            tasks.push(tokio::spawn(async move {
                maintenance::run_gc_loop(s, gc_int, c).await;
            }));
        }

        Ok(Self {
            discovery,
            state,
            cfg,
            cancel,
            tasks,
        })
    }

    /// Graceful drain: mark `Draining` (`/ready=503`), wait for in-flight requests to finish
    /// up to `graceful_shutdown_timeout`, cancel all background tasks, and revoke discovery lease.
    pub async fn drain_and_shutdown(self) {
        self.state.start_draining();
        let _ = self
            .discovery
            .update_self_lifecycle(PeerLifecycle::Draining)
            .await;

        let deadline = tokio::time::Instant::now() + self.cfg.graceful_shutdown_timeout;
        while self.state.runtime.quotas.global_inflight() > 0 {
            if tokio::time::Instant::now() >= deadline {
                tracing::warn!(
                    remaining_inflight = self.state.runtime.quotas.global_inflight(),
                    "graceful drain timeout reached; proceeding with shutdown"
                );
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        self.cancel.cancel();
        for task in self.tasks {
            let _ = task.await;
        }
        self.discovery.shutdown().await;
    }
}
