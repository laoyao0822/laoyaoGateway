use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::protocol::internal::ModelVariant;
use crate::state::topology::assets::AssetSpec;
use crate::state::topology::snapshot::{InstanceRole, InstanceStatus, PeerGateway};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogicalModelSpec {
    pub logical_model: String,
    pub default_variant: ModelVariant,
    pub weighted_variants: Vec<(ModelVariant, u32)>,
    pub allow_explicit_version: bool,
    pub variant_assets: HashMap<ModelVariant, AssetSpec>,
    pub created: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceSpec {
    pub instance_id: String,
    pub grpc_addr: String,
    pub metrics_addr: Option<String>,
    #[serde(default)]
    pub transfer_addr: Option<String>,
    #[serde(default)]
    pub node_id: Option<String>,
    pub role: InstanceRole,
    pub variant: ModelVariant,
    pub status: InstanceStatus,
    pub weight: u32,
    pub kv_page_size: usize,
}

#[derive(Debug, Clone, Default)]
pub struct FullTopology {
    pub routes: Vec<LogicalModelSpec>,
    pub instances: Vec<InstanceSpec>,
    pub peers: Vec<PeerGateway>,
}

#[derive(Debug, Clone)]
pub enum TopologyEvent {
    PutRoute(LogicalModelSpec),
    DeleteRoute(String),
    PutInstance(InstanceSpec),
    DeleteInstance(String),
    PutPeer(PeerGateway),
    DeletePeer(String),
}

#[derive(Debug, Clone, Default)]
pub struct TopologyApplyReport {
    pub applied: bool,
    pub revision: u64,
    pub removed_grpc_addrs: Vec<String>,
    pub failed_variants: Vec<(ModelVariant, String)>,
}

/// Write-side authoritative topology draft (serialized under write mutex, never touched by hot path).
#[derive(Default)]
pub struct TopologyDraft {
    pub initialized: bool,
    pub revision: u64,
    pub routes: HashMap<String, LogicalModelSpec>,
    pub instances: HashMap<String, InstanceSpec>,
    pub peers: HashMap<String, PeerGateway>,
}

impl TopologyDraft {
    fn accept_revision(&mut self, revision: u64) -> bool {
        if self.initialized && revision <= self.revision {
            return false;
        }
        self.initialized = true;
        self.revision = revision;
        true
    }

    pub fn replace_all(&mut self, revision: u64, full: FullTopology) -> bool {
        if !self.accept_revision(revision) {
            return false;
        }
        self.routes = full
            .routes
            .into_iter()
            .map(|r| (r.logical_model.clone(), r))
            .collect();
        self.instances = full
            .instances
            .into_iter()
            .map(|i| (i.instance_id.clone(), i))
            .collect();
        self.peers = full
            .peers
            .into_iter()
            .map(|p| (p.node_id.clone(), p))
            .collect();
        true
    }

    pub fn apply_events(&mut self, revision: u64, events: Vec<TopologyEvent>) -> bool {
        if !self.accept_revision(revision) {
            return false;
        }
        for ev in events {
            match ev {
                TopologyEvent::PutRoute(r) => {
                    self.routes.insert(r.logical_model.clone(), r);
                }
                TopologyEvent::DeleteRoute(name) => {
                    self.routes.remove(&name);
                }
                TopologyEvent::PutInstance(inst) => {
                    self.instances.insert(inst.instance_id.clone(), inst);
                }
                TopologyEvent::DeleteInstance(id) => {
                    self.instances.remove(&id);
                }
                TopologyEvent::PutPeer(peer) => {
                    self.peers.insert(peer.node_id.clone(), peer);
                }
                TopologyEvent::DeletePeer(node_id) => {
                    self.peers.remove(&node_id);
                }
            }
        }
        true
    }
}
