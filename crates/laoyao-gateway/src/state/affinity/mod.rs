pub mod prefix;
pub mod session;

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

pub use prefix::{
    compute_prefix_checkpoints, compute_prefix_checkpoints_with_mm, MultimodalSpanRef,
    PrefixCheckpoint, PrefixConfig, PrefixIndex, PREFIX_DOMAIN_ID,
};
pub use session::{SessionAffinityTable, SessionConfig, SessionLookup, SESSION_DOMAIN_ID};

use crate::state::sync::{SnapshotChunk, SyncHub, SyncRecord};

/// First-party optional affinity domains plugged into `SyncHub`.
pub struct AffinityStore {
    pub sessions: Arc<SessionAffinityTable>,
    pub prefixes: Arc<PrefixIndex>,
}

impl AffinityStore {
    pub fn new(
        node_id: &str,
        session_cfg: SessionConfig,
        prefix_cfg: PrefixConfig,
        sync_hub: &SyncHub,
    ) -> Self {
        let sessions = Arc::new(SessionAffinityTable::new(node_id, session_cfg));
        let prefixes = Arc::new(PrefixIndex::new(node_id, prefix_cfg));
        sync_hub.register_domain(sessions.clone());
        sync_hub.register_domain(prefixes.clone());
        Self { sessions, prefixes }
    }
}

pub(crate) fn evict_excess_by_expiry<K: Clone + Eq + Hash, V>(
    map: &mut HashMap<K, V>,
    cap: usize,
    expiry_of: impl Fn(&V) -> u64,
) -> usize {
    if map.len() <= cap {
        return 0;
    }
    let excess = map.len() - cap;
    let mut by_exp: Vec<(K, u64)> = map.iter().map(|(k, v)| (k.clone(), expiry_of(v))).collect();
    by_exp.sort_unstable_by_key(|(_, exp)| *exp);
    let mut removed = 0;
    for (k, _) in by_exp.into_iter().take(excess) {
        if map.remove(&k).is_some() {
            removed += 1;
        }
    }
    removed
}

pub(crate) fn chunk_records(
    domain_id: &str,
    records: Vec<SyncRecord>,
    max_per_chunk: usize,
) -> Vec<SnapshotChunk> {
    if records.is_empty() {
        return Vec::new();
    }
    let step = max_per_chunk.max(1);
    let total = records.len().div_ceil(step);
    let mut chunks = Vec::with_capacity(total);
    let mut iter = records.into_iter();
    for idx in 0..total {
        chunks.push(SnapshotChunk {
            domain_id: domain_id.to_string(),
            chunk_index: idx as u64,
            is_last_for_domain: idx + 1 == total,
            records: iter.by_ref().take(step).collect(),
        });
    }
    chunks
}
