pub mod protocol;
pub mod ring;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub use protocol::{
    fnv1a_64, fnv1a_extend, BoundedOutboundQueue, ClockSnapshot, DeltaBatch, SnapshotChunk, Stamp,
    SyncDomain, SyncRecord, FNV1A_OFFSET,
};
pub use ring::{DeltaRingBuffer, RingConfig, RingGap};

#[derive(Debug, Clone, Copy)]
pub struct SyncConfig {
    pub max_clock_skew_ms: u64,
    pub ring: RingConfig,
    pub snapshot_chunk_records: usize,
}

impl Default for SyncConfig {
    fn default() -> Self {
        Self {
            max_clock_skew_ms: 3_000,
            ring: RingConfig::default(),
            snapshot_chunk_records: 512,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCursor {
    pub boot_epoch: u64,
    pub last_seen_seq: u64,
    /// Highest sequence applied out-of-order while a gap catch-up is in flight, so completing
    /// `PullSnapshot` advances directly past concurrently-arrived batches instead of looping.
    pub highest_seen_seq: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestOutcome {
    Applied { acked_seq: u64, peer_restarted: bool },
    GapDetected { acked_seq: u64, expected_next_seq: u64 },
    IgnoredSelfOrDuplicate { last_seen_seq: u64 },
}

#[derive(Debug, Clone, Default)]
pub struct SyncStats {
    pub boot_epoch: u64,
    pub latest_seq: u64,
    pub domain_entries: HashMap<String, usize>,
    pub queued_deltas: usize,
    pub dropped_deltas: u64,
    pub clock_skew_clamps: u64,
}

/// Central in-memory coordinator for all peer-replicated `SyncDomain`s.
pub struct SyncHub {
    node_id: String,
    boot_epoch: u64,
    config: SyncConfig,
    clock_skew_clamps: AtomicU64,
    domains: RwLock<Vec<Arc<dyn SyncDomain>>>,
    ring: RwLock<DeltaRingBuffer>,
    peer_cursors: RwLock<HashMap<String, PeerCursor>>,
}

impl SyncHub {
    pub fn new(node_id: String, boot_epoch: u64, config: SyncConfig) -> Self {
        Self {
            node_id,
            boot_epoch,
            config,
            clock_skew_clamps: AtomicU64::new(0),
            domains: RwLock::new(Vec::new()),
            ring: RwLock::new(DeltaRingBuffer::new(config.ring)),
            peer_cursors: RwLock::new(HashMap::new()),
        }
    }

    pub fn boot_epoch(&self) -> u64 {
        self.boot_epoch
    }

    pub fn register_domain(&self, domain: Arc<dyn SyncDomain>) {
        let mut guard = self.domains.write().unwrap();
        if !guard.iter().any(|d| d.domain_id() == domain.domain_id()) {
            guard.push(domain);
        }
    }

    /// Seal locally queued mutations across all domains into one strictly ordered `DeltaBatch`.
    pub fn seal_next_batch(&self, max_records: usize) -> Option<Arc<DeltaBatch>> {
        let domains = self.domains.read().unwrap().clone();
        let mut records = Vec::new();
        let mut remaining = max_records.max(1);

        for domain in domains {
            if remaining == 0 {
                break;
            }
            let drained = domain.drain_deltas(remaining);
            remaining = remaining.saturating_sub(drained.len());
            records.extend(drained);
        }
        if records.is_empty() {
            return None;
        }

        // Assign monotonic seq and push under the same ring write lock so entries stay ordered.
        let mut ring = self.ring.write().unwrap();
        let batch = Arc::new(DeltaBatch {
            origin_node_id: self.node_id.clone(),
            boot_epoch: self.boot_epoch,
            seq: ring.next_seq(),
            records,
        });
        ring.push(batch.clone());
        Some(batch)
    }

    /// Serve catch-up batches from the short-term ring buffer for a reconnecting peer.
    pub fn pull_deltas_from(
        &self,
        boot_epoch: u64,
        from_seq: u64,
    ) -> Result<Vec<Arc<DeltaBatch>>, RingGap> {
        let ring = self.ring.read().unwrap();
        if boot_epoch != self.boot_epoch {
            return Err(RingGap {
                oldest_available_seq: ring.oldest_seq(),
                requested_from_seq: from_seq,
            });
        }
        ring.range_from(from_seq)
    }

    /// Apply a remote `DeltaBatch`, enforcing anti-echo, clock-skew clamping, and seq gap detection.
    pub fn ingest_remote_batch(&self, batch: &DeltaBatch, clock: ClockSnapshot) -> IngestOutcome {
        if batch.origin_node_id == self.node_id {
            return IngestOutcome::IgnoredSelfOrDuplicate { last_seen_seq: 0 };
        }

        let (outcome, should_apply) = {
            let mut cursors = self.peer_cursors.write().unwrap();
            match cursors.get_mut(&batch.origin_node_id) {
                None => {
                    cursors.insert(
                        batch.origin_node_id.clone(),
                        PeerCursor {
                            boot_epoch: batch.boot_epoch,
                            last_seen_seq: batch.seq,
                            highest_seen_seq: batch.seq,
                        },
                    );
                    (IngestOutcome::Applied { acked_seq: batch.seq, peer_restarted: false }, true)
                }
                Some(cur) if batch.boot_epoch < cur.boot_epoch => (
                    IngestOutcome::IgnoredSelfOrDuplicate { last_seen_seq: cur.last_seen_seq },
                    false,
                ),
                Some(cur) if batch.boot_epoch > cur.boot_epoch => {
                    *cur = PeerCursor {
                        boot_epoch: batch.boot_epoch,
                        last_seen_seq: batch.seq,
                        highest_seen_seq: batch.seq,
                    };
                    (IngestOutcome::Applied { acked_seq: batch.seq, peer_restarted: true }, true)
                }
                Some(cur) if batch.seq <= cur.last_seen_seq => (
                    IngestOutcome::IgnoredSelfOrDuplicate { last_seen_seq: cur.last_seen_seq },
                    false,
                ),
                Some(cur) if batch.seq == cur.last_seen_seq + 1 => {
                    cur.last_seen_seq = batch.seq;
                    cur.highest_seen_seq = cur.highest_seen_seq.max(batch.seq);
                    (IngestOutcome::Applied { acked_seq: batch.seq, peer_restarted: false }, true)
                }
                Some(cur) => {
                    // Apply idempotently via LWW, keeping `last_seen_seq` at pre-gap watermark until
                    // replay heals, while recording `highest_seen_seq` for PullSnapshot catch-up.
                    cur.highest_seen_seq = cur.highest_seen_seq.max(batch.seq);
                    (
                        IngestOutcome::GapDetected {
                            acked_seq: batch.seq,
                            expected_next_seq: cur.last_seen_seq + 1,
                        },
                        true,
                    )
                }
            }
        };

        if should_apply {
            let clamped = self.clamp_records(&batch.records, clock.wall_ms);
            let domains = self.domains.read().unwrap().clone();
            for domain in domains {
                let matching: Vec<SyncRecord> = clamped
                    .iter()
                    .filter(|r| r.domain_id == domain.domain_id())
                    .cloned()
                    .collect();
                if !matching.is_empty() {
                    domain.apply_remote_deltas(&matching, clock);
                }
            }
        }
        outcome
    }

    /// Advance a peer's cursor after out-of-band snapshot/delta recovery so healed gaps stop
    /// re-triggering. Never rolls back to an older `boot_epoch` or behind concurrently-applied seqs.
    pub fn advance_peer_cursor(&self, origin_node_id: &str, boot_epoch: u64, seq: u64) {
        if origin_node_id == self.node_id {
            return;
        }
        let mut cursors = self.peer_cursors.write().unwrap();
        match cursors.get_mut(origin_node_id) {
            Some(cur) if cur.boot_epoch == boot_epoch => {
                let target = cur.last_seen_seq.max(seq).max(cur.highest_seen_seq);
                cur.last_seen_seq = target;
                cur.highest_seen_seq = target;
            }
            Some(cur) if cur.boot_epoch > boot_epoch => {}
            _ => {
                cursors.insert(
                    origin_node_id.to_string(),
                    PeerCursor {
                        boot_epoch,
                        last_seen_seq: seq,
                        highest_seen_seq: seq,
                    },
                );
            }
        }
    }

    pub fn export_snapshots(
        &self,
        domain_filter: Option<&[String]>,
        clock: ClockSnapshot,
    ) -> Vec<SnapshotChunk> {
        self.export_snapshots_with_chunk_size(
            domain_filter,
            clock,
            self.config.snapshot_chunk_records,
        )
    }

    pub fn export_snapshots_with_chunk_size(
        &self,
        domain_filter: Option<&[String]>,
        clock: ClockSnapshot,
        chunk_size: usize,
    ) -> Vec<SnapshotChunk> {
        let size = if chunk_size == 0 {
            self.config.snapshot_chunk_records
        } else {
            chunk_size
        };
        let domains = self.domains.read().unwrap().clone();
        let mut chunks = Vec::new();
        for domain in domains {
            if domain_filter.map_or(true, |f| f.iter().any(|id| id == domain.domain_id())) {
                chunks.extend(domain.export_snapshot(clock, size));
            }
        }
        chunks
    }

    pub fn import_snapshot_chunk(&self, chunk: &SnapshotChunk, clock: ClockSnapshot) {
        let sanitized = SnapshotChunk {
            domain_id: chunk.domain_id.clone(),
            chunk_index: chunk.chunk_index,
            is_last_for_domain: chunk.is_last_for_domain,
            records: self.clamp_records(&chunk.records, clock.wall_ms),
        };
        let domains = self.domains.read().unwrap().clone();
        if let Some(domain) = domains.into_iter().find(|d| d.domain_id() == chunk.domain_id) {
            domain.import_snapshot_chunk(&sanitized, clock);
        }
    }

    pub fn stats(&self) -> SyncStats {
        let domains = self.domains.read().unwrap().clone();
        let mut domain_entries = HashMap::new();
        let (mut queued_deltas, mut dropped_deltas) = (0, 0);
        for d in domains {
            domain_entries.insert(d.domain_id().to_string(), d.entry_count());
            let (q, drop_cnt) = d.outbound_stats();
            queued_deltas += q;
            dropped_deltas += drop_cnt;
        }
        SyncStats {
            boot_epoch: self.boot_epoch,
            latest_seq: self.ring.read().unwrap().latest_seq(),
            domain_entries,
            queued_deltas,
            dropped_deltas,
            clock_skew_clamps: self.clock_skew_clamps.load(Ordering::Relaxed),
        }
    }

    fn clamp_records(&self, records: &[SyncRecord], local_wall_ms: u64) -> Vec<SyncRecord> {
        records
            .iter()
            .map(|r| {
                let (stamp, clamped) = r
                    .stamp
                    .clamp_remote(local_wall_ms, self.config.max_clock_skew_ms);
                if clamped {
                    self.clock_skew_clamps.fetch_add(1, Ordering::Relaxed);
                }
                SyncRecord { stamp, ..r.clone() }
            })
            .collect()
    }
}
