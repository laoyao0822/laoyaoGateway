use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

/// Snapshot of both monotonic and wall-clock timestamps at one instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockSnapshot {
    pub mono_ms: u64,
    pub wall_ms: u64,
}

/// Deterministic 64-bit FNV-1a hash (fixed seed, identical across all gateway nodes).
pub const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

pub fn fnv1a_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_extend(FNV1A_OFFSET, bytes)
}

/// Last-Write-Wins stamp ordered by `(wall_ts_ms, node_hash)` for order-independent CRDT merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct Stamp {
    pub wall_ts_ms: u64,
    pub node_hash: u64,
}

impl Stamp {
    pub fn new(wall_ts_ms: u64, node_hash: u64) -> Self {
        Self {
            wall_ts_ms,
            node_hash,
        }
    }

    /// Clamp a remote stamp if its wall clock is abnormally far ahead of this node.
    pub fn clamp_remote(self, local_wall_ms: u64, max_skew_ms: u64) -> (Self, bool) {
        let ceiling = local_wall_ms.saturating_add(max_skew_ms);
        if self.wall_ts_ms > ceiling {
            (
                Self {
                    wall_ts_ms: ceiling,
                    node_hash: self.node_hash,
                },
                true,
            )
        } else {
            (self, false)
        }
    }
}

/// Domain-agnostic replicated record carried across peer sync streams and snapshot chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncRecord {
    pub domain_id: String,
    pub key: Vec<u8>,
    pub value: Vec<u8>,
    pub stamp: Stamp,
    /// Relative remaining TTL in milliseconds (receiver converts to local monotonic deadline).
    pub remaining_ttl_ms: u64,
}

impl SyncRecord {
    pub fn estimated_bytes(&self) -> usize {
        self.domain_id.len() + self.key.len() + self.value.len() + 32
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaBatch {
    pub origin_node_id: String,
    pub boot_epoch: u64,
    pub seq: u64,
    pub records: Vec<SyncRecord>,
}

impl DeltaBatch {
    pub fn estimated_bytes(&self) -> usize {
        self.origin_node_id.len()
            + 24
            + self
                .records
                .iter()
                .map(SyncRecord::estimated_bytes)
                .sum::<usize>()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotChunk {
    pub domain_id: String,
    pub chunk_index: u64,
    pub is_last_for_domain: bool,
    pub records: Vec<SyncRecord>,
}

/// Bounded Drop-Oldest outbound delta queue shared by `SyncDomain` implementations.
pub struct BoundedOutboundQueue {
    max_len: usize,
    queue: Mutex<VecDeque<SyncRecord>>,
    dropped: AtomicU64,
}

impl BoundedOutboundQueue {
    pub fn new(max_len: usize) -> Self {
        Self {
            max_len: max_len.max(1),
            queue: Mutex::new(VecDeque::new()),
            dropped: AtomicU64::new(0),
        }
    }

    pub fn push(&self, record: SyncRecord) {
        let mut guard = self.queue.lock().unwrap();
        if guard.len() >= self.max_len {
            guard.pop_front();
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
        guard.push_back(record);
    }

    pub fn drain(&self, max_items: usize) -> Vec<SyncRecord> {
        let mut guard = self.queue.lock().unwrap();
        let take = max_items.min(guard.len());
        guard.drain(..take).collect()
    }

    pub fn stats(&self) -> (usize, u64) {
        let len = self.queue.lock().unwrap().len();
        (len, self.dropped.load(Ordering::Relaxed))
    }
}

/// Pluggable contract for any state domain replicated asynchronously across peer gateways.
pub trait SyncDomain: Send + Sync {
    fn domain_id(&self) -> &'static str;

    /// Drain locally originated mutations (must NEVER include remotely merged entries).
    fn drain_deltas(&self, max_items: usize) -> Vec<SyncRecord>;

    /// Idempotently merge remotely received deltas without re-enqueuing outbound broadcasts.
    fn apply_remote_deltas(&self, records: &[SyncRecord], clock: ClockSnapshot);

    /// Export currently live entries split into bounded chunks for peer bootstrap/anti-entropy.
    fn export_snapshot(
        &self,
        clock: ClockSnapshot,
        max_records_per_chunk: usize,
    ) -> Vec<SnapshotChunk>;

    /// Merge one bootstrap/anti-entropy snapshot chunk without re-enqueuing broadcasts.
    fn import_snapshot_chunk(&self, chunk: &SnapshotChunk, clock: ClockSnapshot);

    fn entry_count(&self) -> usize;

    fn outbound_stats(&self) -> (usize, u64);
}
