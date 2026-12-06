use std::collections::{HashMap, HashSet};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};

use crate::protocol::internal::ModelVariant;
use crate::state::affinity::{chunk_records, evict_excess_by_expiry};
use crate::state::sync::{
    fnv1a_64, fnv1a_extend, BoundedOutboundQueue, ClockSnapshot, SnapshotChunk, Stamp, SyncDomain,
    SyncRecord,
};

pub const SESSION_DOMAIN_ID: &str = "session_affinity";
const SHARDS: usize = 16;

#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    pub ttl_ms: u64,
    pub migration_cooldown_ms: u64,
    pub max_entries: usize,
    pub outbound_queue_capacity: usize,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            ttl_ms: 600_000,
            migration_cooldown_ms: 30_000,
            max_entries: 100_000,
            outbound_queue_capacity: 8_192,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionLookup {
    pub variant: ModelVariant,
    pub instance_id: String,
    pub in_cooldown: bool,
}

#[derive(Debug, Clone)]
struct SessionEntry {
    variant: ModelVariant,
    instance_id: String,
    stamp: Stamp,
    expires_at_mono_ms: u64,
    last_migrated_mono_ms: Option<u64>,
    last_broadcast_mono_ms: u64,
}

#[derive(Serialize, Deserialize)]
struct SessionKeyWire {
    logical_model: String,
    session_id: String,
}

#[derive(Serialize, Deserialize)]
struct SessionValWire {
    variant: ModelVariant,
    instance_id: String,
}

/// Sharded dynamic Session affinity & migration table keyed by `(logical_model, session_id)`
/// so canary weight versions stay pinned across turns and migrations propagate via `SyncDomain`.
pub struct SessionAffinityTable {
    node_hash: u64,
    config: SessionConfig,
    shards: [RwLock<HashMap<(String, String), SessionEntry>>; SHARDS],
    outbound: BoundedOutboundQueue,
}

impl SessionAffinityTable {
    pub fn new(node_id: &str, config: SessionConfig) -> Self {
        Self {
            node_hash: fnv1a_64(node_id.as_bytes()),
            config,
            shards: std::array::from_fn(|_| RwLock::new(HashMap::new())),
            outbound: BoundedOutboundQueue::new(config.outbound_queue_capacity),
        }
    }

    fn shard_idx(logical_model: &str, session_id: &str) -> usize {
        let h = fnv1a_extend(fnv1a_64(logical_model.as_bytes()), &[0]);
        (fnv1a_extend(h, session_id.as_bytes()) as usize) % SHARDS
    }

    fn next_stamp(&self, wall_ms: u64, prev: Option<Stamp>) -> Stamp {
        // Strictly advance wall_ts_ms over previous local stamp so sub-ms migrations
        // and minor NTP backward steps are never dropped by LWW on remote peers.
        let ts = prev.map_or(wall_ms, |p| wall_ms.max(p.wall_ts_ms.saturating_add(1)));
        Stamp::new(ts, self.node_hash)
    }

    fn make_record(
        logical_model: &str,
        session_id: &str,
        variant: &ModelVariant,
        instance_id: &str,
        stamp: Stamp,
        remaining_ttl_ms: u64,
    ) -> Option<SyncRecord> {
        Some(SyncRecord {
            domain_id: SESSION_DOMAIN_ID.to_string(),
            key: serde_json::to_vec(&SessionKeyWire {
                logical_model: logical_model.to_string(),
                session_id: session_id.to_string(),
            })
            .ok()?,
            value: serde_json::to_vec(&SessionValWire {
                variant: variant.clone(),
                instance_id: instance_id.to_string(),
            })
            .ok()?,
            stamp,
            remaining_ttl_ms,
        })
    }

    /// Look up active session binding, applying sliding TTL refresh with throttled peer broadcast.
    pub fn lookup(
        &self,
        logical_model: &str,
        session_id: &str,
        clock: ClockSnapshot,
    ) -> Option<SessionLookup> {
        let key = (logical_model.to_string(), session_id.to_string());
        let mut shard = self.shards[Self::shard_idx(logical_model, session_id)].write().unwrap();

        let entry = shard.get_mut(&key)?;
        if clock.mono_ms >= entry.expires_at_mono_ms {
            shard.remove(&key);
            return None;
        }

        entry.expires_at_mono_ms = clock.mono_ms.saturating_add(self.config.ttl_ms);
        let in_cooldown = entry.last_migrated_mono_ms.map_or(false, |t| {
            clock.mono_ms.saturating_sub(t) < self.config.migration_cooldown_ms
        });

        let refresh_interval = (self.config.ttl_ms / 4).max(1);
        let out_record = if clock.mono_ms.saturating_sub(entry.last_broadcast_mono_ms) >= refresh_interval {
            entry.stamp = self.next_stamp(clock.wall_ms, Some(entry.stamp));
            entry.last_broadcast_mono_ms = clock.mono_ms;
            Self::make_record(
                logical_model,
                session_id,
                &entry.variant,
                &entry.instance_id,
                entry.stamp,
                self.config.ttl_ms,
            )
        } else {
            None
        };

        let result = SessionLookup {
            variant: entry.variant.clone(),
            instance_id: entry.instance_id.clone(),
            in_cooldown,
        };
        drop(shard);

        if let Some(rec) = out_record {
            self.outbound.push(rec);
        }
        Some(result)
    }

    /// Record initial placement or migration overwrite and enqueue an outbound peer delta.
    /// Returns `true` if this call migrated an existing live session to a new instance/variant.
    pub fn bind_local(
        &self,
        logical_model: &str,
        session_id: &str,
        variant: ModelVariant,
        instance_id: String,
        clock: ClockSnapshot,
    ) -> bool {
        let key = (logical_model.to_string(), session_id.to_string());
        let expires_at = clock.mono_ms.saturating_add(self.config.ttl_ms);

        let (migrated, stamp) = {
            let mut shard = self.shards[Self::shard_idx(logical_model, session_id)].write().unwrap();
            let prev = shard.get(&key);
            let stamp = self.next_stamp(clock.wall_ms, prev.map(|p| p.stamp));
            let was_migrated = prev.map_or(false, |p| {
                clock.mono_ms < p.expires_at_mono_ms
                    && (p.instance_id != instance_id || p.variant != variant)
            });
            let last_migrated = if was_migrated {
                Some(clock.mono_ms)
            } else {
                prev.and_then(|p| p.last_migrated_mono_ms)
            };
            shard.insert(
                key,
                SessionEntry {
                    variant: variant.clone(),
                    instance_id: instance_id.clone(),
                    stamp,
                    expires_at_mono_ms: expires_at,
                    last_migrated_mono_ms: last_migrated,
                    last_broadcast_mono_ms: clock.mono_ms,
                },
            );
            (was_migrated, stamp)
        };

        if let Some(rec) = Self::make_record(
            logical_model,
            session_id,
            &variant,
            &instance_id,
            stamp,
            self.config.ttl_ms,
        ) {
            self.outbound.push(rec);
        }
        migrated
    }

    pub fn gc(
        &self,
        now_mono_ms: u64,
        active_instances: &HashSet<String>,
        active_variants: &HashSet<ModelVariant>,
    ) -> usize {
        let per_shard_cap = (self.config.max_entries / SHARDS).max(1);
        let mut removed = 0;

        for shard_lock in &self.shards {
            let mut shard = shard_lock.write().unwrap();
            let before = shard.len();
            shard.retain(|_, e| {
                now_mono_ms < e.expires_at_mono_ms
                    && active_instances.contains(&e.instance_id)
                    && active_variants.contains(&e.variant)
            });
            removed += before - shard.len();
            removed += evict_excess_by_expiry(&mut shard, per_shard_cap, |e| e.expires_at_mono_ms);
        }
        removed
    }

    fn merge_record(&self, rec: &SyncRecord, clock: ClockSnapshot) {
        if rec.remaining_ttl_ms == 0 {
            return;
        }
        let (Ok(kw), Ok(vw)) = (
            serde_json::from_slice::<SessionKeyWire>(&rec.key),
            serde_json::from_slice::<SessionValWire>(&rec.value),
        ) else {
            return;
        };
        let key = (kw.logical_model, kw.session_id);
        let expires_at = clock.mono_ms.saturating_add(rec.remaining_ttl_ms);

        let mut shard = self.shards[Self::shard_idx(&key.0, &key.1)].write().unwrap();
        match shard.get_mut(&key) {
            Some(existing) if existing.stamp >= rec.stamp => {}
            Some(existing) => {
                let changed = existing.instance_id != vw.instance_id || existing.variant != vw.variant;
                existing.variant = vw.variant;
                existing.instance_id = vw.instance_id;
                existing.stamp = rec.stamp;
                existing.expires_at_mono_ms = expires_at;
                if changed {
                    existing.last_migrated_mono_ms = Some(clock.mono_ms);
                }
                existing.last_broadcast_mono_ms = clock.mono_ms;
            }
            None => {
                shard.insert(
                    key,
                    SessionEntry {
                        variant: vw.variant,
                        instance_id: vw.instance_id,
                        stamp: rec.stamp,
                        expires_at_mono_ms: expires_at,
                        last_migrated_mono_ms: None,
                        last_broadcast_mono_ms: clock.mono_ms,
                    },
                );
            }
        }
    }
}

impl SyncDomain for SessionAffinityTable {
    fn domain_id(&self) -> &'static str {
        SESSION_DOMAIN_ID
    }

    fn drain_deltas(&self, max_items: usize) -> Vec<SyncRecord> {
        self.outbound.drain(max_items)
    }

    fn apply_remote_deltas(&self, records: &[SyncRecord], clock: ClockSnapshot) {
        for rec in records {
            self.merge_record(rec, clock);
        }
    }

    fn export_snapshot(
        &self,
        clock: ClockSnapshot,
        max_records_per_chunk: usize,
    ) -> Vec<SnapshotChunk> {
        let mut all = Vec::new();
        for shard_lock in &self.shards {
            let shard = shard_lock.read().unwrap();
            for ((model, sess), e) in shard.iter() {
                if clock.mono_ms < e.expires_at_mono_ms {
                    let rem = e.expires_at_mono_ms.saturating_sub(clock.mono_ms);
                    if let Some(rec) =
                        Self::make_record(model, sess, &e.variant, &e.instance_id, e.stamp, rem)
                    {
                        all.push(rec);
                    }
                }
            }
        }
        chunk_records(SESSION_DOMAIN_ID, all, max_records_per_chunk)
    }

    fn import_snapshot_chunk(&self, chunk: &SnapshotChunk, clock: ClockSnapshot) {
        self.apply_remote_deltas(&chunk.records, clock);
    }

    fn entry_count(&self) -> usize {
        self.shards.iter().map(|s| s.read().unwrap().len()).sum()
    }

    fn outbound_stats(&self) -> (usize, u64) {
        self.outbound.stats()
    }
}
