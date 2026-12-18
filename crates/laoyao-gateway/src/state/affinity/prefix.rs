use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};

use crate::protocol::internal::{ModelVariant, TokenId};
use crate::state::affinity::{chunk_records, evict_excess_by_expiry};
use crate::state::sync::{
    fnv1a_64, fnv1a_extend, BoundedOutboundQueue, ClockSnapshot, SnapshotChunk, Stamp, SyncDomain,
    SyncRecord,
};

pub const PREFIX_DOMAIN_ID: &str = "prefix_index";
const SHARDS: usize = 16;

#[derive(Debug, Clone, Copy)]
pub struct PrefixConfig {
    pub dense_block_size: usize,
    pub dense_max_blocks: usize,
    pub sparse_block_size: usize,
    pub sparse_max_blocks: usize,
    pub max_hits_per_block: usize,
    pub ttl_ms: u64,
    pub max_blocks_per_variant: usize,
    pub outbound_queue_capacity: usize,
}

impl Default for PrefixConfig {
    fn default() -> Self {
        Self {
            dense_block_size: 256,
            dense_max_blocks: 32,
            sparse_block_size: 2048,
            sparse_max_blocks: 32,
            max_hits_per_block: 4,
            ttl_ms: 300_000,
            max_blocks_per_variant: 65_536,
            outbound_queue_capacity: 8_192,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCheckpoint {
    pub block_hash: u64,
    pub token_end: usize,
}

/// Compact multimodal span reference used to mix image content hashes into `PrefixIndex`
/// checkpoints so two prompts with different images of identical resolution never collide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultimodalSpanRef {
    pub offset: usize,
    pub length: usize,
    pub mm_hash: [u8; 32],
}

/// Deterministic dense-then-sparse chained block hash checkpoints (fixed seed, <= 64 points).
pub fn compute_prefix_checkpoints(
    variant: &ModelVariant,
    tokens: &[TokenId],
    cfg: &PrefixConfig,
) -> Vec<PrefixCheckpoint> {
    compute_prefix_checkpoints_with_mm(variant, tokens, &[], cfg)
}

/// Same as `compute_prefix_checkpoints`, additionally mixing overlapping multimodal `mm_hash`
/// spans into each block checkpoint (matching `laoyaoInfer`'s `BlockHashChain` non-collision rule).
pub fn compute_prefix_checkpoints_with_mm(
    variant: &ModelVariant,
    tokens: &[TokenId],
    mm_spans: &[MultimodalSpanRef],
    cfg: &PrefixConfig,
) -> Vec<PrefixCheckpoint> {
    let mut h = fnv1a_64(variant.model_id.as_bytes());
    h = fnv1a_extend(h, &[0]);
    h = fnv1a_extend(h, variant.weight_version.as_bytes());
    h = fnv1a_extend(h, &[0]);
    h = fnv1a_extend(h, variant.kv_compat_id.as_bytes());

    let mut out = Vec::new();
    let mut pos = 0;
    let mut mm_idx = 0usize;
    for (step, max_blocks) in [
        (cfg.dense_block_size.max(1), cfg.dense_max_blocks),
        (cfg.sparse_block_size.max(1), cfg.sparse_max_blocks),
    ] {
        for _ in 0..max_blocks {
            let next = pos + step;
            if next > tokens.len() {
                return out;
            }
            for &tok in &tokens[pos..next] {
                h = fnv1a_extend(h, &tok.to_le_bytes());
            }
            if !mm_spans.is_empty() {
                while mm_idx < mm_spans.len()
                    && mm_spans[mm_idx].offset.saturating_add(mm_spans[mm_idx].length) <= pos
                {
                    mm_idx += 1;
                }
                let mut j = mm_idx;
                while j < mm_spans.len() && mm_spans[j].offset < next {
                    let span = &mm_spans[j];
                    let start = span.offset.max(pos);
                    let end = span.offset.saturating_add(span.length).min(next);
                    if start < end {
                        h = fnv1a_extend(h, &[2]);
                        h = fnv1a_extend(h, &span.mm_hash);
                        h = fnv1a_extend(h, &((start - pos) as u64).to_le_bytes());
                        h = fnv1a_extend(h, &((end - start) as u64).to_le_bytes());
                    }
                    j += 1;
                }
            }
            pos = next;
            out.push(PrefixCheckpoint { block_hash: h, token_end: pos });
        }
    }
    out
}

#[derive(Debug, Clone)]
struct PrefixHit {
    instance_id: String,
    stamp: Stamp,
    expires_at_mono_ms: u64,
}

struct VariantPrefixBucket {
    shards: [RwLock<HashMap<u64, Vec<PrefixHit>>>; SHARDS],
}

impl VariantPrefixBucket {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::new())),
        }
    }

    fn shard_idx(hash: u64) -> usize {
        (hash as usize) % SHARDS
    }

    fn insert_hashes(
        &self,
        hashes: &[u64],
        instance_id: &str,
        stamp: Stamp,
        expires_at: u64,
        max_hits: usize,
        now_mono_ms: u64,
    ) {
        for &h in hashes {
            let mut shard = self.shards[Self::shard_idx(h)].write().unwrap();
            let hits = shard.entry(h).or_default();
            hits.retain(|item| now_mono_ms < item.expires_at_mono_ms);

            if let Some(existing) = hits.iter_mut().find(|item| item.instance_id == instance_id) {
                if stamp >= existing.stamp {
                    existing.stamp = stamp;
                    existing.expires_at_mono_ms = expires_at;
                }
            } else {
                hits.push(PrefixHit {
                    instance_id: instance_id.to_string(),
                    stamp,
                    expires_at_mono_ms: expires_at,
                });
                if hits.len() > max_hits {
                    hits.sort_unstable_by(|a, b| b.stamp.cmp(&a.stamp));
                    hits.truncate(max_hits);
                }
            }
        }
    }

    fn evict_hashes(&self, hashes: &[u64], instance_id: &str) {
        for &h in hashes {
            let mut shard = self.shards[Self::shard_idx(h)].write().unwrap();
            if let Some(hits) = shard.get_mut(&h) {
                hits.retain(|item| item.instance_id != instance_id);
                if hits.is_empty() {
                    shard.remove(&h);
                }
            }
        }
    }

    fn block_count(&self) -> usize {
        self.shards.iter().map(|s| s.read().unwrap().len()).sum()
    }
}

#[derive(Serialize, Deserialize)]
struct PrefixKeyWire {
    variant: ModelVariant,
    instance_id: String,
}

#[derive(Serialize, Deserialize)]
struct PrefixValWire {
    block_hashes: Vec<u64>,
}

/// Flat chained-block-hash inverted index isolated per `ModelVariant`.
pub struct PrefixIndex {
    node_hash: u64,
    config: PrefixConfig,
    buckets: RwLock<HashMap<ModelVariant, Arc<VariantPrefixBucket>>>,
    outbound: BoundedOutboundQueue,
}

impl PrefixIndex {
    pub fn new(node_id: &str, config: PrefixConfig) -> Self {
        Self {
            node_hash: fnv1a_64(node_id.as_bytes()),
            config,
            buckets: RwLock::new(HashMap::new()),
            outbound: BoundedOutboundQueue::new(config.outbound_queue_capacity),
        }
    }

    fn get_bucket(&self, variant: &ModelVariant) -> Option<Arc<VariantPrefixBucket>> {
        self.buckets.read().unwrap().get(variant).cloned()
    }

    fn get_or_create_bucket(&self, variant: &ModelVariant) -> Arc<VariantPrefixBucket> {
        if let Some(b) = self.get_bucket(variant) {
            return b;
        }
        self.buckets
            .write()
            .unwrap()
            .entry(variant.clone())
            .or_insert_with(|| Arc::new(VariantPrefixBucket::new()))
            .clone()
    }

    pub fn checkpoints_for(
        &self,
        variant: &ModelVariant,
        tokens: &[TokenId],
    ) -> Vec<PrefixCheckpoint> {
        compute_prefix_checkpoints(variant, tokens, &self.config)
    }

    pub fn checkpoints_for_with_mm(
        &self,
        variant: &ModelVariant,
        tokens: &[TokenId],
        mm_spans: &[MultimodalSpanRef],
    ) -> Vec<PrefixCheckpoint> {
        compute_prefix_checkpoints_with_mm(variant, tokens, mm_spans, &self.config)
    }

    /// Deepest-first match using precomputed checkpoints, returning `instance_id -> matched tokens`.
    pub fn match_checkpoints(
        &self,
        variant: &ModelVariant,
        checkpoints: &[PrefixCheckpoint],
        now_mono_ms: u64,
    ) -> HashMap<String, usize> {
        let Some(bucket) = self.get_bucket(variant) else {
            return HashMap::new();
        };
        let mut matched: HashMap<String, usize> = HashMap::new();

        for cp in checkpoints.iter().rev() {
            let shard = bucket.shards[VariantPrefixBucket::shard_idx(cp.block_hash)]
                .read()
                .unwrap();
            if let Some(hits) = shard.get(&cp.block_hash) {
                for hit in hits {
                    if now_mono_ms < hit.expires_at_mono_ms {
                        matched.entry(hit.instance_id.clone()).or_insert(cp.token_end);
                    }
                }
            }
        }
        matched
    }

    /// Deepest-first match returning `instance_id -> estimated matched prefix token count`.
    pub fn match_prefix_depths(
        &self,
        variant: &ModelVariant,
        tokens: &[TokenId],
        now_mono_ms: u64,
    ) -> HashMap<String, usize> {
        let checkpoints = self.checkpoints_for(variant, tokens);
        self.match_checkpoints(variant, &checkpoints, now_mono_ms)
    }

    /// Record local Prefill placement using precomputed checkpoints (avoids re-hashing long prompts).
    pub fn record_checkpoints(
        &self,
        variant: &ModelVariant,
        checkpoints: &[PrefixCheckpoint],
        instance_id: &str,
        clock: ClockSnapshot,
    ) {
        if checkpoints.is_empty() {
            return;
        }
        let hashes: Vec<u64> = checkpoints.iter().map(|c| c.block_hash).collect();
        let stamp = Stamp::new(clock.wall_ms, self.node_hash);
        let expires_at = clock.mono_ms.saturating_add(self.config.ttl_ms);

        self.get_or_create_bucket(variant).insert_hashes(
            &hashes,
            instance_id,
            stamp,
            expires_at,
            self.config.max_hits_per_block.max(1),
            clock.mono_ms,
        );

        if let Some(rec) = Self::make_record(variant, instance_id, hashes, stamp, self.config.ttl_ms)
        {
            self.outbound.push(rec);
        }
    }

    /// Record local Prefill prefix placement and enqueue 1 compact peer sync record.
    pub fn record_local(
        &self,
        variant: &ModelVariant,
        tokens: &[TokenId],
        instance_id: &str,
        clock: ClockSnapshot,
    ) {
        let checkpoints = self.checkpoints_for(variant, tokens);
        self.record_checkpoints(variant, &checkpoints, instance_id, clock);
    }

    pub fn record_local_with_mm(
        &self,
        variant: &ModelVariant,
        tokens: &[TokenId],
        mm_spans: &[MultimodalSpanRef],
        instance_id: &str,
        clock: ClockSnapshot,
    ) {
        let checkpoints = self.checkpoints_for_with_mm(variant, tokens, mm_spans);
        self.record_checkpoints(variant, &checkpoints, instance_id, clock);
    }

    /// Explicit eviction hook reserved for future `laoyaoInfer` `BlockEvicted` event streams.
    pub fn apply_evict(&self, variant: &ModelVariant, block_hashes: &[u64], instance_id: &str) {
        if let Some(bucket) = self.get_bucket(variant) {
            bucket.evict_hashes(block_hashes, instance_id);
        }
    }

    pub fn gc(
        &self,
        now_mono_ms: u64,
        active_instances: &HashSet<String>,
        active_variants: &HashSet<ModelVariant>,
    ) -> usize {
        let mut removed = {
            let mut guard = self.buckets.write().unwrap();
            let before = guard.len();
            guard.retain(|v, _| active_variants.contains(v));
            before - guard.len()
        };

        let buckets: Vec<Arc<VariantPrefixBucket>> =
            self.buckets.read().unwrap().values().cloned().collect();
        let per_shard_cap = (self.config.max_blocks_per_variant / SHARDS).max(1);

        for bucket in buckets {
            for shard_lock in &bucket.shards {
                let mut shard = shard_lock.write().unwrap();
                let before = shard.len();
                shard.retain(|_, hits| {
                    hits.retain(|h| {
                        now_mono_ms < h.expires_at_mono_ms && active_instances.contains(&h.instance_id)
                    });
                    !hits.is_empty()
                });
                removed += before - shard.len();
                removed += evict_excess_by_expiry(&mut shard, per_shard_cap, |hits| {
                    hits.iter().map(|x| x.expires_at_mono_ms).max().unwrap_or(0)
                });
            }
        }
        removed
    }

    fn make_record(
        variant: &ModelVariant,
        instance_id: &str,
        block_hashes: Vec<u64>,
        stamp: Stamp,
        remaining_ttl_ms: u64,
    ) -> Option<SyncRecord> {
        Some(SyncRecord {
            domain_id: PREFIX_DOMAIN_ID.to_string(),
            key: serde_json::to_vec(&PrefixKeyWire {
                variant: variant.clone(),
                instance_id: instance_id.to_string(),
            })
            .ok()?,
            value: serde_json::to_vec(&PrefixValWire { block_hashes }).ok()?,
            stamp,
            remaining_ttl_ms,
        })
    }

    fn merge_record(&self, rec: &SyncRecord, clock: ClockSnapshot) {
        if rec.remaining_ttl_ms == 0 {
            return;
        }
        let (Ok(kw), Ok(vw)) = (
            serde_json::from_slice::<PrefixKeyWire>(&rec.key),
            serde_json::from_slice::<PrefixValWire>(&rec.value),
        ) else {
            return;
        };
        if vw.block_hashes.is_empty() {
            return;
        }
        self.get_or_create_bucket(&kw.variant).insert_hashes(
            &vw.block_hashes,
            &kw.instance_id,
            rec.stamp,
            clock.mono_ms.saturating_add(rec.remaining_ttl_ms),
            self.config.max_hits_per_block.max(1),
            clock.mono_ms,
        );
    }
}

impl SyncDomain for PrefixIndex {
    fn domain_id(&self) -> &'static str {
        PREFIX_DOMAIN_ID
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
        let buckets: Vec<(ModelVariant, Arc<VariantPrefixBucket>)> = self
            .buckets
            .read()
            .unwrap()
            .iter()
            .map(|(v, b)| (v.clone(), b.clone()))
            .collect();

        let mut records = Vec::new();
        for (variant, bucket) in buckets {
            // Bucket by `(instance_id, 30s TTL bucket)` with conservative min TTL so
            // nearly-expired blocks are never resurrected with stretched TTL on peers.
            let mut grouped: HashMap<(String, u64), (Vec<u64>, Stamp, u64)> = HashMap::new();
            for shard_lock in &bucket.shards {
                let shard = shard_lock.read().unwrap();
                for (&hash, hits) in shard.iter() {
                    for hit in hits {
                        if clock.mono_ms >= hit.expires_at_mono_ms {
                            continue;
                        }
                        let rem = hit.expires_at_mono_ms.saturating_sub(clock.mono_ms);
                        let ttl_bucket = rem / 30_000;
                        let entry = grouped
                            .entry((hit.instance_id.clone(), ttl_bucket))
                            .or_insert_with(|| (Vec::new(), hit.stamp, rem));
                        entry.0.push(hash);
                        entry.1 = entry.1.max(hit.stamp);
                        entry.2 = entry.2.min(rem);
                    }
                }
            }

            for ((instance_id, _), (hashes, stamp, rem)) in grouped {
                for slice in hashes.chunks(64) {
                    if let Some(rec) =
                        Self::make_record(&variant, &instance_id, slice.to_vec(), stamp, rem)
                    {
                        records.push(rec);
                    }
                }
            }
        }
        chunk_records(PREFIX_DOMAIN_ID, records, max_records_per_chunk)
    }

    fn import_snapshot_chunk(&self, chunk: &SnapshotChunk, clock: ClockSnapshot) {
        self.apply_remote_deltas(&chunk.records, clock);
    }

    fn entry_count(&self) -> usize {
        self.buckets.read().unwrap().values().map(|b| b.block_count()).sum()
    }

    fn outbound_stats(&self) -> (usize, u64) {
        self.outbound.stats()
    }
}
