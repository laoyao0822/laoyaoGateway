use crate::state::{InstanceLoadView, PoolRole};

/// Pluggable multi-dimensional instance load scorer (lower score = preferred).
pub trait LoadScorer: Send + Sync {
    fn score(
        &self,
        view: &InstanceLoadView,
        role: PoolRole,
        incoming_tokens: usize,
        weight: u32,
    ) -> u64;
}

/// Linear multi-dimensional load weights aligned with `laoyaoInfer` `GET /load` metrics.
#[derive(Debug, Clone, Copy)]
pub struct ScoreWeights {
    pub reqs_mul: u64,
    pub tokens_per_1k_mul: u64,
    /// Score per 1% HBM utilization (`kv_cache_usage_bps / 100`).
    pub hbm_pct_mul: u64,
    /// Score per 1% DRAM utilization (`dram_usage_bps / 100`).
    pub dram_pct_mul: u64,
    /// Score per 1ms EMA step latency (`ema_step_latency_us / 1_000`).
    pub latency_ms_mul: u64,
    pub stale_penalty: u64,
}

impl ScoreWeights {
    /// Matches `PoolLoadView::default_load_score` scale so Session migration comparisons
    /// against `p25_load_score` are directly apples-to-apples.
    pub fn default_prefill() -> Self {
        Self {
            reqs_mul: 100,
            tokens_per_1k_mul: 1,
            hbm_pct_mul: 10,
            dram_pct_mul: 3,
            latency_ms_mul: 1,
            stale_penalty: 500,
        }
    }

    /// Emphasizes HBM/DRAM watermark headroom, `ctx_len` memory footprint, and TPOT step latency.
    pub fn default_decode() -> Self {
        Self {
            reqs_mul: 80,
            tokens_per_1k_mul: 2,
            hbm_pct_mul: 20,
            dram_pct_mul: 6,
            latency_ms_mul: 4,
            stale_penalty: 500,
        }
    }
}

pub struct WeightedLoadScorer {
    prefill: ScoreWeights,
    decode: ScoreWeights,
}

impl WeightedLoadScorer {
    pub fn new(prefill: ScoreWeights, decode: ScoreWeights) -> Self {
        Self { prefill, decode }
    }
}

impl LoadScorer for WeightedLoadScorer {
    fn score(
        &self,
        view: &InstanceLoadView,
        role: PoolRole,
        incoming_tokens: usize,
        weight: u32,
    ) -> u64 {
        let w = match role {
            PoolRole::Prefill => &self.prefill,
            PoolRole::Decode => &self.decode,
        };
        let total_tokens = view.effective_tokens.saturating_add(incoming_tokens as u64);
        let raw = (view.effective_reqs as u64)
            .saturating_mul(w.reqs_mul)
            .saturating_add((total_tokens / 1024).saturating_mul(w.tokens_per_1k_mul))
            .saturating_add(((view.kv_cache_usage_bps as u64) * w.hbm_pct_mul) / 100)
            .saturating_add(((view.dram_usage_bps as u64) * w.dram_pct_mul) / 100)
            .saturating_add((view.ema_step_latency_us / 1_000).saturating_mul(w.latency_ms_mul));
        let penalized = if view.metrics_stale {
            raw.saturating_add(w.stale_penalty)
        } else {
            raw
        };
        let norm_weight = (weight.max(1)) as u64;
        penalized.saturating_mul(100) / norm_weight
    }
}
