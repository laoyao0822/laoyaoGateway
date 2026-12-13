use crate::control::routing::scorer::LoadScorer;
use crate::control::{fast_rand_u64, SelectedInstance};
use crate::protocol::internal::{GatewayError, RemoteKvHint};
use crate::state::{CircuitAcquire, InstanceEntry, InstanceLoadView, PoolLoadView, PoolRole};

pub struct EvaluatedCandidate<'a> {
    pub entry: &'a InstanceEntry,
    pub view: InstanceLoadView,
    pub load_score: u64,
}

pub struct SampleQuery<'a> {
    pub entries: &'a [InstanceEntry],
    pub pool_view: Option<&'a PoolLoadView>,
    pub snapshot_revision: u64,
    pub role: PoolRole,
    pub incoming_tokens: usize,
    pub excluded: &'a [String],
    pub extra_excluded: Option<&'a str>,
    pub now_mono_ms: u64,
}

/// Shared O(1) candidate sampling, evaluation, circuit acquisition, and `LoadGuard` issuance.
pub struct PoolSampler {
    metrics_stale_ms: u64,
    default_sample_size: usize,
}

impl PoolSampler {
    pub fn new(metrics_stale_ms: u64, default_sample_size: usize) -> Self {
        Self {
            metrics_stale_ms,
            default_sample_size: default_sample_size.max(1),
        }
    }

    pub fn default_sample_size(&self) -> usize {
        self.default_sample_size
    }

    /// Binary search by `instance_id` on sorted `VariantPool` slices (`O(log N)`).
    pub fn find_entry<'a>(
        entries: &'a [InstanceEntry],
        instance_id: &str,
    ) -> Option<&'a InstanceEntry> {
        entries
            .binary_search_by(|e| e.instance_id.as_str().cmp(instance_id))
            .ok()
            .map(|idx| &entries[idx])
    }

    /// Evaluate live load & eligibility of one concrete instance without claiming circuit probe.
    pub fn evaluate_entry<'a>(
        &self,
        entry: &'a InstanceEntry,
        role: PoolRole,
        incoming_tokens: usize,
        now_mono_ms: u64,
        scorer: &dyn LoadScorer,
    ) -> Option<EvaluatedCandidate<'a>> {
        let view = entry.runtime.load_view(now_mono_ms, self.metrics_stale_ms);
        if !view.metrics_healthy || view.circuit_open_blocking {
            return None;
        }
        let load_score = scorer.score(&view, role, incoming_tokens, entry.weight);
        Some(EvaluatedCandidate {
            entry,
            view,
            load_score,
        })
    }

    /// Attempt circuit admission and issue an automatic `LoadGuard` on the winning entry.
    pub fn try_acquire_entry(
        &self,
        entry: &InstanceEntry,
        incoming_tokens: usize,
        now_mono_ms: u64,
        remote_kv_hint: Option<RemoteKvHint>,
    ) -> Option<SelectedInstance> {
        match entry.runtime.try_acquire_circuit(now_mono_ms) {
            CircuitAcquire::Allowed | CircuitAcquire::HalfOpenProbe => {
                let load_guard = entry.runtime.acquire_load_guard(incoming_tokens as u64);
                Some(SelectedInstance {
                    instance_id: entry.instance_id.clone(),
                    grpc_addr: entry.grpc_addr.clone(),
                    remote_kv_hint,
                    load_guard,
                })
            }
            CircuitAcquire::Rejected => None,
        }
    }

    /// Acquire the first circuit-available instance from a pre-ordered candidate slice.
    pub fn acquire_first(
        &self,
        candidates: &[EvaluatedCandidate<'_>],
        incoming_tokens: usize,
        now_mono_ms: u64,
    ) -> Option<SelectedInstance> {
        for cand in candidates {
            if let Some(sel) =
                self.try_acquire_entry(cand.entry, incoming_tokens, now_mono_ms, None)
            {
                return Some(sel);
            }
        }
        None
    }

    /// O(1) sample up to `sample_size` evaluated candidates (preferred tier first, else fallback).
    pub fn sample_candidates<'a>(
        &self,
        q: &SampleQuery<'a>,
        sample_size: usize,
        scorer: &dyn LoadScorer,
    ) -> Vec<EvaluatedCandidate<'a>> {
        if q.entries.is_empty() {
            return Vec::new();
        }
        let k = sample_size.max(1);

        if let Some(view) = q.pool_view.filter(|v| v.snapshot_revision == q.snapshot_revision) {
            let mut pref = self.sample_mapped(q, view.preferred_indices.len(), |p| view.preferred_indices[p], k, scorer);
            if !pref.is_empty() {
                pref.sort_by_key(|c| c.load_score);
                return pref;
            }
            let mut fb = self.sample_mapped(q, view.fallback_indices.len(), |p| view.fallback_indices[p], k, scorer);
            fb.sort_by_key(|c| c.load_score);
            return fb;
        }

        let mut raw = self.sample_mapped(q, q.entries.len(), |p| p, k, scorer);
        raw.sort_by_key(|c| c.load_score);
        raw
    }

    /// Two-tier O(1) sample and acquire (preferred first, falling through to fallback if all rejected).
    pub fn sample_and_acquire(
        &self,
        q: &SampleQuery<'_>,
        sample_size: usize,
        scorer: &dyn LoadScorer,
    ) -> Result<SelectedInstance, GatewayError> {
        self.sample_and_acquire_by(q, sample_size, scorer, |c| c.load_score)
    }

    /// Two-tier O(1) sample and acquire ordered by a caller-supplied ranking function.
    pub fn sample_and_acquire_by(
        &self,
        q: &SampleQuery<'_>,
        sample_size: usize,
        scorer: &dyn LoadScorer,
        rank: impl Fn(&EvaluatedCandidate<'_>) -> u64,
    ) -> Result<SelectedInstance, GatewayError> {
        if q.entries.is_empty() {
            return Err(GatewayError::ServiceUnavailable(format!(
                "no serving {:?} instances",
                q.role
            )));
        }
        let k = sample_size.max(1);

        if let Some(view) = q.pool_view.filter(|v| v.snapshot_revision == q.snapshot_revision) {
            for tier in [&view.preferred_indices, &view.fallback_indices] {
                let mut cands = self.sample_mapped(q, tier.len(), |p| tier[p], k, scorer);
                cands.sort_by_key(&rank);
                if let Some(sel) = self.acquire_first(&cands, q.incoming_tokens, q.now_mono_ms) {
                    return Ok(sel);
                }
            }
        } else {
            let mut cands = self.sample_mapped(q, q.entries.len(), |p| p, k, scorer);
            cands.sort_by_key(&rank);
            if let Some(sel) = self.acquire_first(&cands, q.incoming_tokens, q.now_mono_ms) {
                return Ok(sel);
            }
        }

        Err(GatewayError::ServiceUnavailable(format!(
            "no healthy available {:?} instances",
            q.role
        )))
    }

    fn sample_mapped<'a>(
        &self,
        q: &SampleQuery<'a>,
        len: usize,
        index_at: impl Fn(usize) -> usize,
        k: usize,
        scorer: &dyn LoadScorer,
    ) -> Vec<EvaluatedCandidate<'a>> {
        if len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(k.min(len));

        // For small pools, modular scan from a random start guarantees never missing the sole healthy node.
        if len <= k.saturating_mul(2) {
            let start = (fast_rand_u64() as usize) % len;
            for step in 0..len {
                let entry_idx = index_at((start + step) % len);
                if let Some(cand) = self.try_eval_idx(q, entry_idx, scorer) {
                    out.push(cand);
                    if out.len() >= k {
                        break;
                    }
                }
            }
            return out;
        }

        // For large pools, bounded O(k) distinct random probes avoid ever scanning the full pool.
        let max_probes = k.saturating_mul(3);
        let mut seen = Vec::with_capacity(max_probes);
        for _ in 0..max_probes {
            let pos = (fast_rand_u64() as usize) % len;
            let entry_idx = index_at(pos);
            if seen.contains(&entry_idx) {
                continue;
            }
            seen.push(entry_idx);
            if let Some(cand) = self.try_eval_idx(q, entry_idx, scorer) {
                out.push(cand);
                if out.len() >= k {
                    break;
                }
            }
        }
        out
    }

    fn try_eval_idx<'a>(
        &self,
        q: &SampleQuery<'a>,
        entry_idx: usize,
        scorer: &dyn LoadScorer,
    ) -> Option<EvaluatedCandidate<'a>> {
        let entry = q.entries.get(entry_idx)?;
        if is_excluded(&entry.instance_id, q.excluded, q.extra_excluded) {
            return None;
        }
        self.evaluate_entry(entry, q.role, q.incoming_tokens, q.now_mono_ms, scorer)
    }
}

pub fn is_excluded(instance_id: &str, excluded: &[String], extra_excluded: Option<&str>) -> bool {
    if extra_excluded == Some(instance_id) {
        return true;
    }
    excluded.iter().any(|e| e == instance_id)
}
