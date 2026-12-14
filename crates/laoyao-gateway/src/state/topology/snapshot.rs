use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::control::ModelAssets;
use crate::protocol::internal::{DeploymentMode, ModelVariant};
use crate::state::runtime::InstanceRuntime;
use crate::state::topology::assets::AssetSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstanceRole {
    Prefill,
    Decode,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstanceStatus {
    Starting,
    Serving,
    Draining,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerLifecycle {
    Starting,
    Ready,
    Draining,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerGateway {
    pub node_id: String,
    pub sync_grpc_addr: String,
    pub lifecycle: PeerLifecycle,
    pub started_at_ms: u64,
}

/// Immutable per-instance snapshot entry embedding `Arc<InstanceRuntime>` for zero-lookup hot path.
#[derive(Clone)]
pub struct InstanceEntry {
    pub instance_id: String,
    pub grpc_addr: String,
    pub metrics_addr: Option<String>,
    pub transfer_addr: Option<String>,
    pub node_id: Option<String>,
    pub role: InstanceRole,
    pub variant: ModelVariant,
    pub status: InstanceStatus,
    pub weight: u32,
    pub kv_page_size: usize,
    pub runtime: Arc<InstanceRuntime>,
}

/// Per-variant isolated serving pools (strictly `Serving` instances only).
#[derive(Clone)]
pub struct VariantPool {
    pub variant: ModelVariant,
    pub mode: DeploymentMode,
    pub prefills: Vec<InstanceEntry>,
    pub decodes: Vec<InstanceEntry>,
    pub assets: Arc<ModelAssets>,
    pub asset_spec: AssetSpec,
    pub kv_page_size: usize,
}

#[derive(Debug, Clone)]
pub struct LogicalModelRoute {
    pub logical_model: String,
    pub default_variant: ModelVariant,
    pub weighted_variants: Vec<(ModelVariant, u32)>,
    pub allow_explicit_version: bool,
    pub created: u64,
}

/// Immutable cluster-wide topology snapshot published atomically via `ArcSwap`.
#[derive(Default)]
pub struct ClusterSnapshot {
    pub revision: u64,
    pub models: HashMap<String, LogicalModelRoute>,
    pub variants: HashMap<ModelVariant, VariantPool>,
    /// All `Serving` + `Draining` instances (for background metrics polling).
    pub all_instances: Vec<InstanceEntry>,
    pub peers: Vec<PeerGateway>,
}

impl ClusterSnapshot {
    pub fn active_gateway_count(&self) -> usize {
        self.peers
            .iter()
            .filter(|p| p.lifecycle == PeerLifecycle::Ready)
            .count()
            .max(1)
    }

    /// Ready peer gateways excluding self, ordered oldest-first for warm snapshot bootstrap.
    pub fn bootstrap_peers(&self, self_node_id: &str) -> Vec<&PeerGateway> {
        let mut ready: Vec<&PeerGateway> = self
            .peers
            .iter()
            .filter(|p| p.lifecycle == PeerLifecycle::Ready && p.node_id != self_node_id)
            .collect();
        ready.sort_by_key(|p| (p.started_at_ms, p.node_id.as_str()));
        ready
    }

    pub fn active_instance_ids(&self) -> HashSet<String> {
        self.all_instances
            .iter()
            .map(|i| i.instance_id.clone())
            .collect()
    }

    pub fn active_variants(&self) -> HashSet<ModelVariant> {
        self.variants.keys().cloned().collect()
    }

    pub fn active_models(&self) -> HashSet<String> {
        self.models.keys().cloned().collect()
    }

    pub fn active_asset_specs(&self) -> HashSet<AssetSpec> {
        self.variants
            .values()
            .map(|v| v.asset_spec.clone())
            .collect()
    }

    pub fn draining_instance_count(&self) -> usize {
        self.all_instances
            .iter()
            .filter(|i| i.status == InstanceStatus::Draining)
            .count()
    }
}
