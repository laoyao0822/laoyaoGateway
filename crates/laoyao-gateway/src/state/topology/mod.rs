pub mod assets;
pub mod draft;
pub mod snapshot;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arc_swap::ArcSwap;
use tokio::sync::Mutex;

pub use assets::{AssetLoaderFn, AssetSpec, ModelAssetStore};
pub use draft::{
    FullTopology, InstanceSpec, LogicalModelSpec, TopologyApplyReport, TopologyDraft, TopologyEvent,
};
pub use snapshot::{
    ClusterSnapshot, InstanceEntry, InstanceRole, InstanceStatus, LogicalModelRoute, PeerGateway,
    PeerLifecycle, VariantPool,
};

use crate::control::ModelAssets;
use crate::protocol::internal::{DeploymentMode, ModelVariant};
use crate::state::runtime::RuntimeStore;

/// Manages serialized topology draft updates, singleflight model asset loading,
/// and lock-free `ArcSwap<ClusterSnapshot>` publication.
pub struct TopologyStore {
    draft: Mutex<TopologyDraft>,
    /// Short synchronous critical section serializing `runtimes.get_or_create` + `snapshot.store`
    /// against `GatewayState::gc_stale` so hot-reloaded instances are never evicted concurrently.
    publish_lock: std::sync::Mutex<()>,
    snapshot: ArcSwap<ClusterSnapshot>,
    assets: ModelAssetStore,
}

impl Default for TopologyStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TopologyStore {
    pub fn new() -> Self {
        Self::with_asset_store(ModelAssetStore::new())
    }

    pub fn with_asset_store(assets: ModelAssetStore) -> Self {
        Self {
            draft: Mutex::new(TopologyDraft::default()),
            publish_lock: std::sync::Mutex::new(()),
            snapshot: ArcSwap::from_pointee(ClusterSnapshot::default()),
            assets,
        }
    }

    pub fn snapshot(&self) -> Arc<ClusterSnapshot> {
        self.snapshot.load_full()
    }

    /// Run a short synchronous operation (such as `gc_stale`) serialized against topology publication.
    pub fn with_publish_lock<R>(&self, f: impl FnOnce(&ClusterSnapshot) -> R) -> R {
        let _guard = self.publish_lock.lock().unwrap();
        let snap = self.snapshot.load_full();
        f(&snap)
    }

    pub fn assets(&self) -> &ModelAssetStore {
        &self.assets
    }

    pub async fn replace_all(
        &self,
        revision: u64,
        full: FullTopology,
        runtimes: &RuntimeStore,
    ) -> TopologyApplyReport {
        self.update_and_publish(runtimes, |d| d.replace_all(revision, full))
            .await
    }

    pub async fn apply_events(
        &self,
        revision: u64,
        events: Vec<TopologyEvent>,
        runtimes: &RuntimeStore,
    ) -> TopologyApplyReport {
        self.update_and_publish(runtimes, |d| d.apply_events(revision, events))
            .await
    }

    async fn update_and_publish(
        &self,
        runtimes: &RuntimeStore,
        mutate: impl FnOnce(&mut TopologyDraft) -> bool,
    ) -> TopologyApplyReport {
        let mut draft = self.draft.lock().await;
        if !mutate(&mut draft) {
            return TopologyApplyReport {
                applied: false,
                revision: draft.revision,
                ..Default::default()
            };
        }
        self.compile_and_publish(&draft, runtimes).await
    }

    async fn compile_and_publish(
        &self,
        draft: &TopologyDraft,
        runtimes: &RuntimeStore,
    ) -> TopologyApplyReport {
        let old_snap = self.snapshot.load_full();

        // 1. Gather required `(ModelVariant, AssetSpec)` from active routes.
        let mut wanted_specs: HashMap<ModelVariant, AssetSpec> = HashMap::new();
        for route in draft.routes.values() {
            for (variant, spec) in &route.variant_assets {
                wanted_specs.insert(variant.clone(), spec.clone());
            }
        }

        // 2. Load assets per variant with partial fault isolation:
        // a broken model never blocks healthy models from updating.
        let mut loaded_assets: HashMap<ModelVariant, (Arc<ModelAssets>, AssetSpec)> =
            HashMap::new();
        let mut failed_variants: Vec<(ModelVariant, String)> = Vec::new();

        for (variant, spec) in wanted_specs {
            match self.assets.get_or_load(&spec).await {
                Ok(assets) => {
                    loaded_assets.insert(variant, (assets, spec));
                }
                Err(err) => {
                    // Retain previous healthy assets for this variant if already active.
                    if let Some(prev) = old_snap.variants.get(&variant) {
                        loaded_assets.insert(
                            variant.clone(),
                            (prev.assets.clone(), prev.asset_spec.clone()),
                        );
                    }
                    failed_variants.push((variant, err));
                }
            }
        }

        // 3. Build `all_instances` (Serving + Draining) and per-variant `Serving`-only pools
        // under `publish_lock` so concurrent `gc_stale` never evicts newly created `InstanceRuntime`s.
        let _pub_guard = self.publish_lock.lock().unwrap();
        let mut all_instances: Vec<InstanceEntry> = Vec::new();
        let mut prefills_by_v: HashMap<ModelVariant, Vec<InstanceEntry>> = HashMap::new();
        let mut decodes_by_v: HashMap<ModelVariant, Vec<InstanceEntry>> = HashMap::new();
        let mut has_hybrid: HashSet<ModelVariant> = HashSet::new();
        let mut page_size_by_v: HashMap<ModelVariant, usize> = HashMap::new();

        for spec in draft.instances.values() {
            if spec.status == InstanceStatus::Starting {
                continue;
            }
            let entry = InstanceEntry {
                instance_id: spec.instance_id.clone(),
                grpc_addr: spec.grpc_addr.clone(),
                metrics_addr: spec.metrics_addr.clone(),
                transfer_addr: spec.transfer_addr.clone(),
                node_id: spec.node_id.clone(),
                role: spec.role,
                variant: spec.variant.clone(),
                status: spec.status,
                weight: spec.weight.max(1),
                kv_page_size: spec.kv_page_size.max(1),
                runtime: runtimes.get_or_create(&spec.instance_id),
            };
            all_instances.push(entry.clone());

            if spec.status != InstanceStatus::Serving {
                continue;
            }
            page_size_by_v
                .entry(spec.variant.clone())
                .or_insert(entry.kv_page_size);
            match spec.role {
                InstanceRole::Prefill => {
                    prefills_by_v
                        .entry(spec.variant.clone())
                        .or_default()
                        .push(entry);
                }
                InstanceRole::Hybrid => {
                    has_hybrid.insert(spec.variant.clone());
                    prefills_by_v
                        .entry(spec.variant.clone())
                        .or_default()
                        .push(entry);
                }
                InstanceRole::Decode => {
                    decodes_by_v
                        .entry(spec.variant.clone())
                        .or_default()
                        .push(entry);
                }
            }
        }
        all_instances.sort_by(|a, b| a.instance_id.cmp(&b.instance_id));

        let mut variants: HashMap<ModelVariant, VariantPool> = HashMap::new();
        for (variant, (assets, asset_spec)) in loaded_assets {
            let mut prefills = prefills_by_v.remove(&variant).unwrap_or_default();
            let mut decodes = decodes_by_v.remove(&variant).unwrap_or_default();
            prefills.sort_by(|a, b| a.instance_id.cmp(&b.instance_id));
            decodes.sort_by(|a, b| a.instance_id.cmp(&b.instance_id));
            let mode = if has_hybrid.contains(&variant) {
                DeploymentMode::Hybrid
            } else {
                DeploymentMode::Disaggregated
            };
            let kv_page_size = page_size_by_v.get(&variant).copied().unwrap_or(64);
            variants.insert(
                variant.clone(),
                VariantPool {
                    variant,
                    mode,
                    prefills,
                    decodes,
                    assets,
                    asset_spec,
                    kv_page_size,
                },
            );
        }

        let mut models = HashMap::new();
        for (name, route) in &draft.routes {
            // Keep weight-0 variants whose assets loaded so dark-launch `x-model-version`
            // and in-flight session version pinning continue working cleanly.
            let valid_weights: Vec<(ModelVariant, u32)> = route
                .weighted_variants
                .iter()
                .filter(|(v, _)| variants.contains_key(v))
                .cloned()
                .collect();
            let resolved_default = if variants.contains_key(&route.default_variant) {
                Some(route.default_variant.clone())
            } else {
                valid_weights
                    .iter()
                    .find(|(_, w)| *w > 0)
                    .or_else(|| valid_weights.first())
                    .map(|(v, _)| v.clone())
            };
            if let Some(default_variant) = resolved_default {
                models.insert(
                    name.clone(),
                    LogicalModelRoute {
                        logical_model: name.clone(),
                        default_variant,
                        weighted_variants: valid_weights,
                        allow_explicit_version: route.allow_explicit_version,
                        created: route.created,
                    },
                );
            }
        }

        let mut peers: Vec<PeerGateway> = draft.peers.values().cloned().collect();
        peers.sort_by(|a, b| a.node_id.cmp(&b.node_id));

        // Diff removed gRPC addresses so caller can evict dead ChannelPool entries.
        let new_addrs: HashSet<&str> = all_instances.iter().map(|i| i.grpc_addr.as_str()).collect();
        let mut removed_grpc_addrs: Vec<String> = old_snap
            .all_instances
            .iter()
            .filter(|old| !new_addrs.contains(old.grpc_addr.as_str()))
            .map(|old| old.grpc_addr.clone())
            .collect();
        removed_grpc_addrs.sort();
        removed_grpc_addrs.dedup();

        let new_snap = ClusterSnapshot {
            revision: draft.revision,
            models,
            variants,
            all_instances,
            peers,
        };
        self.snapshot.store(Arc::new(new_snap));

        TopologyApplyReport {
            applied: true,
            revision: draft.revision,
            removed_grpc_addrs,
            failed_variants,
        }
    }
}
