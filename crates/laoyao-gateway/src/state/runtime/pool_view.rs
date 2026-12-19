use std::collections::HashMap;
use std::sync::Arc;

use arc_swap::ArcSwap;

use crate::protocol::internal::ModelVariant;
use crate::state::runtime::instance::{CircuitState, InstanceLoadView, InstanceRuntime};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolRole {
    Prefill,
    Decode,
}

pub type PoolKey = (ModelVariant, PoolRole);

#[derive(Debug, Clone, Copy)]
pub struct PoolThresholds {
    pub kv_high_water_bps: u32,
    pub max_preferred_reqs: u32,
    pub metrics_stale_ms: u64,
}

impl Default for PoolThresholds {
    fn default() -> Self {
        Self {
            kv_high_water_bps: 9200,
            max_preferred_reqs: 64,
            metrics_stale_ms: 5_000,
        }
    }
}

/// Pre-aggregated per-pool candidate index built periodically in the background
/// so hot-path selection stays strictly O(1) even with hundreds of backend instances.
#[derive(Debug, Clone, Default)]
pub struct PoolLoadView {
    pub snapshot_revision: u64,
    pub preferred_indices: Vec<usize>,
    pub fallback_indices: Vec<usize>,
    pub p25_load_score: u64,
    pub median_load_score: u64,
    pub healthy_count: usize,
    pub open_circuit_count: usize,
}

pub fn default_load_score(view: &InstanceLoadView, weight: u32) -> u64 {
    let base = (view.effective_reqs as u64) * 100
        + (view.kv_cache_usage_bps as u64) / 10
        + ((view.dram_usage_bps as u64) * 3) / 100
        + (view.effective_tokens / 1024)
        + (view.ema_step_latency_us / 1_000);
    let penalized = if view.metrics_stale {
        base.saturating_add(500)
    } else {
        base
    };
    penalized.saturating_mul(100) / (weight.max(1) as u64)
}

impl PoolLoadView {
    pub fn build<'a>(
        snapshot_revision: u64,
        entries: impl IntoIterator<Item = (&'a InstanceRuntime, u32)>,
        now_mono_ms: u64,
        thresholds: &PoolThresholds,
    ) -> Self {
        let mut preferred = Vec::new();
        let mut fallback = Vec::new();
        let mut scores = Vec::new();
        let mut healthy_count = 0;
        let mut open_circuit_count = 0;

        for (idx, (rt, weight)) in entries.into_iter().enumerate() {
            let view = rt.load_view(now_mono_ms, thresholds.metrics_stale_ms);
            if view.circuit_open_blocking {
                open_circuit_count += 1;
                continue;
            }
            if !view.metrics_healthy {
                continue;
            }
            // Expired Open circuits or HalfOpen circuits enter fallback so control can probe recovery.
            if view.circuit_state != CircuitState::Closed {
                fallback.push(idx);
                continue;
            }
            healthy_count += 1;
            scores.push(default_load_score(&view, weight));

            let overloaded = view.kv_cache_usage_bps >= thresholds.kv_high_water_bps
                || view.effective_reqs >= thresholds.max_preferred_reqs;
            if overloaded {
                fallback.push(idx);
            } else {
                preferred.push(idx);
            }
        }

        scores.sort_unstable();
        let p25 = percentile(&scores, 25);
        let median = percentile(&scores, 50);

        Self {
            snapshot_revision,
            preferred_indices: preferred,
            fallback_indices: fallback,
            p25_load_score: p25,
            median_load_score: median,
            healthy_count,
            open_circuit_count,
        }
    }
}

fn percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx]
}

/// Lock-free store of pre-aggregated `PoolLoadView` entries updated by background pollers.
pub struct PoolViewStore {
    views: ArcSwap<HashMap<PoolKey, Arc<PoolLoadView>>>,
}

impl Default for PoolViewStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PoolViewStore {
    pub fn new() -> Self {
        Self {
            views: ArcSwap::from_pointee(HashMap::new()),
        }
    }

    pub fn get(&self, variant: &ModelVariant, role: PoolRole) -> Option<Arc<PoolLoadView>> {
        self.views
            .load()
            .get(&(variant.clone(), role))
            .cloned()
    }

    pub fn replace_all(&self, views: HashMap<PoolKey, Arc<PoolLoadView>>) {
        self.views.store(Arc::new(views));
    }

    pub fn summary_counts(&self) -> (usize, usize) {
        let map = self.views.load();
        let mut healthy = 0;
        let mut open = 0;
        for v in map.values() {
            healthy += v.healthy_count;
            open += v.open_circuit_count;
        }
        (healthy, open)
    }
}
