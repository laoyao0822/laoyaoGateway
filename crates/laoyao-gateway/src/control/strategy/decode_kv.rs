use crate::control::routing::{DecodeContext, DecodeStrategy, RoutingEnv, SampleQuery};
use crate::control::SelectedInstance;
use crate::protocol::internal::GatewayError;
use crate::state::PoolRole;

#[derive(Debug, Clone, Copy)]
pub struct DecodeKvConfig {
    pub sample_size: Option<usize>,
    /// Context length threshold above which HBM headroom pressure is penalized.
    pub long_ctx_tokens: usize,
    /// Soft HBM watermark (bps) for long-context Decode placement (default 75%).
    pub long_ctx_soft_hbm_bps: u32,
    /// Extra penalty added when placing a long-context request above `long_ctx_soft_hbm_bps`.
    pub long_ctx_hbm_penalty: u64,
}

impl Default for DecodeKvConfig {
    fn default() -> Self {
        Self {
            sample_size: None,
            long_ctx_tokens: 8_192,
            long_ctx_soft_hbm_bps: 7_500,
            long_ctx_hbm_penalty: 1_500,
        }
    }
}

/// Strict same-`ModelVariant` Decode strategy pairing O(1) P2C sampling with
/// long-context HBM headroom steering so large KV transfers avoid tight Decode nodes.
pub struct DecodeKvStrategy {
    cfg: DecodeKvConfig,
}

impl DecodeKvStrategy {
    pub fn new(cfg: DecodeKvConfig) -> Self {
        Self { cfg }
    }
}

impl DecodeStrategy for DecodeKvStrategy {
    fn select(
        &self,
        ctx: &DecodeContext<'_>,
        env: &RoutingEnv<'_>,
    ) -> Result<SelectedInstance, GatewayError> {
        let k = self
            .cfg
            .sample_size
            .unwrap_or_else(|| env.sampler.default_sample_size());
        let q = SampleQuery {
            entries: &ctx.pool.decodes,
            pool_view: ctx.pool_view.as_deref(),
            snapshot_revision: ctx.snapshot_revision,
            role: PoolRole::Decode,
            incoming_tokens: ctx.ctx_len,
            excluded: ctx.excluded,
            extra_excluded: None,
            now_mono_ms: ctx.now.mono_ms,
        };

        let long_ctx = ctx.ctx_len >= self.cfg.long_ctx_tokens;
        env.sampler.sample_and_acquire_by(&q, k, env.scorer, |cand| {
            if long_ctx && cand.view.kv_cache_usage_bps >= self.cfg.long_ctx_soft_hbm_bps {
                cand.load_score
                    .saturating_add(self.cfg.long_ctx_hbm_penalty)
            } else {
                cand.load_score
            }
        })
    }
}
