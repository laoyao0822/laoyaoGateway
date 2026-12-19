pub mod affinity;
pub mod runtime;
pub mod sync;
pub mod telemetry;
pub mod topology;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub use affinity::{
    compute_prefix_checkpoints, compute_prefix_checkpoints_with_mm, AffinityStore,
    MultimodalSpanRef, PrefixCheckpoint, PrefixConfig, PrefixIndex, SessionAffinityTable,
    SessionConfig, SessionLookup, PREFIX_DOMAIN_ID, SESSION_DOMAIN_ID,
};
pub use runtime::{
    default_load_score, CircuitAcquire, CircuitConfig, CircuitState, InferDomainLoad,
    InferLoadPayload, InstanceLoadView, InstanceRuntime, PoolKey, PoolLoadView, PoolRole,
    PoolThresholds, PoolViewStore, QuotaReject, QuotaStore, RemoteMetrics, RuntimeRegistry,
    RuntimeStore,
};
pub use sync::{
    fnv1a_64, fnv1a_extend, BoundedOutboundQueue, ClockSnapshot, DeltaBatch, DeltaRingBuffer,
    IngestOutcome, PeerCursor, RingConfig, RingGap, SnapshotChunk, Stamp, SyncConfig, SyncDomain,
    SyncHub, SyncRecord, SyncStats,
};
pub use telemetry::RequestTelemetry;
pub use topology::{
    AssetLoaderFn, AssetSpec, ClusterSnapshot, FullTopology, InstanceEntry, InstanceRole,
    InstanceSpec, InstanceStatus, LogicalModelRoute, LogicalModelSpec, ModelAssetStore,
    PeerGateway, PeerLifecycle, TopologyApplyReport, TopologyDraft, TopologyEvent, TopologyStore,
    VariantPool,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LifecycleState {
    Starting = 0,
    Ready = 1,
    Draining = 2,
}

impl LifecycleState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Ready,
            2 => Self::Draining,
            _ => Self::Starting,
        }
    }
}

/// Dual-clock provider isolating monotonic local timers from wall-clock LWW stamps.
#[derive(Clone)]
pub struct StateClock {
    inner: ClockInner,
}

#[derive(Clone)]
enum ClockInner {
    System {
        boot: Instant,
    },
    Manual {
        mono_ms: Arc<AtomicU64>,
        wall_ms: Arc<AtomicU64>,
    },
}

impl Default for StateClock {
    fn default() -> Self {
        Self::system()
    }
}

impl StateClock {
    pub fn system() -> Self {
        Self {
            inner: ClockInner::System {
                boot: Instant::now(),
            },
        }
    }

    pub fn manual(initial_mono_ms: u64, initial_wall_ms: u64) -> Self {
        Self {
            inner: ClockInner::Manual {
                mono_ms: Arc::new(AtomicU64::new(initial_mono_ms)),
                wall_ms: Arc::new(AtomicU64::new(initial_wall_ms)),
            },
        }
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        if let ClockInner::Manual { mono_ms, wall_ms } = &self.inner {
            mono_ms.fetch_add(delta_ms, Ordering::SeqCst);
            wall_ms.fetch_add(delta_ms, Ordering::SeqCst);
        }
    }

    pub fn set_wall_ms(&self, new_wall_ms: u64) {
        if let ClockInner::Manual { wall_ms, .. } = &self.inner {
            wall_ms.store(new_wall_ms, Ordering::SeqCst);
        }
    }

    pub fn mono_now_ms(&self) -> u64 {
        match &self.inner {
            ClockInner::System { boot } => boot.elapsed().as_millis() as u64,
            ClockInner::Manual { mono_ms, .. } => mono_ms.load(Ordering::SeqCst),
        }
    }

    pub fn wall_now_ms(&self) -> u64 {
        match &self.inner {
            ClockInner::System { .. } => SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
            ClockInner::Manual { wall_ms, .. } => wall_ms.load(Ordering::SeqCst),
        }
    }

    pub fn now(&self) -> ClockSnapshot {
        ClockSnapshot {
            mono_ms: self.mono_now_ms(),
            wall_ms: self.wall_now_ms(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StateConfig {
    pub sync: SyncConfig,
    pub session: SessionConfig,
    pub prefix: PrefixConfig,
    pub pool_thresholds: PoolThresholds,
}

#[derive(Debug, Clone)]
pub struct StateStats {
    pub lifecycle: LifecycleState,
    pub topology_revision: u64,
    pub active_gateways: usize,
    pub global_inflight: usize,
    pub model_inflight: HashMap<String, usize>,
    pub total_instances: usize,
    pub healthy_pool_entries: usize,
    pub draining_instances: usize,
    pub open_circuit_entries: usize,
    pub cached_assets: usize,
    pub sync: SyncStats,
}

/// Top-level unified memory state facade shared across `control/` and `workers/`.
pub struct GatewayState {
    pub node_id: String,
    lifecycle: AtomicU8,
    clock: StateClock,
    pool_thresholds: PoolThresholds,
    pub topology: TopologyStore,
    pub runtime: RuntimeRegistry,
    pub sync: SyncHub,
    pub affinity: AffinityStore,
    pub telemetry: Arc<RequestTelemetry>,
}

impl GatewayState {
    pub fn new(node_id: impl Into<String>, config: StateConfig) -> Self {
        let clock = StateClock::system();
        let boot_epoch = clock.wall_now_ms().max(1);
        Self::with_components(
            node_id,
            boot_epoch,
            config,
            clock,
            ModelAssetStore::new(),
        )
    }

    pub fn with_components(
        node_id: impl Into<String>,
        boot_epoch: u64,
        config: StateConfig,
        clock: StateClock,
        asset_store: ModelAssetStore,
    ) -> Self {
        let node_id = node_id.into();
        let sync = SyncHub::new(node_id.clone(), boot_epoch, config.sync);
        let affinity = AffinityStore::new(&node_id, config.session, config.prefix, &sync);
        Self {
            node_id,
            lifecycle: AtomicU8::new(LifecycleState::Starting as u8),
            clock,
            pool_thresholds: config.pool_thresholds,
            topology: TopologyStore::with_asset_store(asset_store),
            runtime: RuntimeRegistry::new(),
            sync,
            affinity,
            telemetry: Arc::new(RequestTelemetry::new()),
        }
    }

    pub fn clock(&self) -> &StateClock {
        &self.clock
    }

    pub fn now(&self) -> ClockSnapshot {
        self.clock.now()
    }

    pub fn lifecycle(&self) -> LifecycleState {
        LifecycleState::from_u8(self.lifecycle.load(Ordering::Acquire))
    }

    pub fn is_ready(&self) -> bool {
        self.lifecycle() == LifecycleState::Ready
    }

    pub fn set_ready(&self) {
        self.lifecycle
            .store(LifecycleState::Ready as u8, Ordering::Release);
    }

    pub fn start_draining(&self) {
        self.lifecycle
            .store(LifecycleState::Draining as u8, Ordering::Release);
    }

    pub fn snapshot(&self) -> Arc<ClusterSnapshot> {
        self.topology.snapshot()
    }

    pub async fn replace_topology(
        &self,
        revision: u64,
        full: FullTopology,
    ) -> TopologyApplyReport {
        let report = self
            .topology
            .replace_all(revision, full, &self.runtime.instances)
            .await;
        if report.applied {
            self.refresh_pool_views();
        }
        report
    }

    pub async fn apply_topology_events(
        &self,
        revision: u64,
        events: Vec<TopologyEvent>,
    ) -> TopologyApplyReport {
        let report = self
            .topology
            .apply_events(revision, events, &self.runtime.instances)
            .await;
        if report.applied {
            self.refresh_pool_views();
        }
        report
    }

    /// Re-aggregate per-variant `PoolLoadView`s in the background for O(1) hot-path selection.
    pub fn refresh_pool_views(&self) {
        let snap = self.topology.snapshot();
        let now_mono = self.clock.mono_now_ms();
        let mut views = HashMap::new();

        for (variant, pool) in &snap.variants {
            let p_view = PoolLoadView::build(
                snap.revision,
                pool.prefills.iter().map(|i| (i.runtime.as_ref(), i.weight)),
                now_mono,
                &self.pool_thresholds,
            );
            views.insert((variant.clone(), PoolRole::Prefill), Arc::new(p_view));

            if !pool.decodes.is_empty() {
                let d_view = PoolLoadView::build(
                    snap.revision,
                    pool.decodes.iter().map(|i| (i.runtime.as_ref(), i.weight)),
                    now_mono,
                    &self.pool_thresholds,
                );
                views.insert((variant.clone(), PoolRole::Decode), Arc::new(d_view));
            }
        }
        self.runtime.pool_views.replace_all(views);
    }

    /// Reclaim retired instances, expired affinity entries, unused quotas, and unreferenced assets.
    pub fn gc_stale(&self) {
        let now_mono = self.clock.mono_now_ms();
        let (active_instances, active_variants, active_assets) =
            self.topology.with_publish_lock(|snap| {
                let active_instances = snap.active_instance_ids();
                let active_variants = snap.active_variants();
                let active_models = snap.active_models();
                let active_assets = snap.active_asset_specs();
                self.runtime.instances.retain_instances(&active_instances);
                self.runtime.quotas.gc(&active_models, &active_variants);
                (active_instances, active_variants, active_assets)
            });
        self.affinity
            .sessions
            .gc(now_mono, &active_instances, &active_variants);
        self.affinity
            .prefixes
            .gc(now_mono, &active_instances, &active_variants);
        self.topology.assets().retain_specs(&active_assets);
    }

    pub fn stats(&self) -> StateStats {
        let snap = self.topology.snapshot();
        let (healthy_pool_entries, open_circuit_entries) = self.runtime.pool_views.summary_counts();
        StateStats {
            lifecycle: self.lifecycle(),
            topology_revision: snap.revision,
            active_gateways: snap.active_gateway_count(),
            global_inflight: self.runtime.quotas.global_inflight(),
            model_inflight: self.runtime.quotas.model_counts(),
            total_instances: snap.all_instances.len(),
            healthy_pool_entries,
            draining_instances: snap.draining_instance_count(),
            open_circuit_entries,
            cached_assets: self.topology.assets().len(),
            sync: self.sync.stats(),
        }
    }
}
