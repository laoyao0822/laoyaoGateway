use crate::control::routing::{
    DecodeContext, DecodeStrategy, PrefillContext, PrefillStrategy, RoutingEnv, SampleQuery,
};
use crate::control::SelectedInstance;
use crate::protocol::internal::GatewayError;
use crate::state::PoolRole;

/// Stateless O(1) Power-of-Two-Choices load balancer shared across Prefill/Hybrid and Decode.
#[derive(Debug, Clone, Copy, Default)]
pub struct P2cStrategy {
    sample_size: Option<usize>,
}

impl P2cStrategy {
    pub fn new(sample_size: Option<usize>) -> Self {
        Self { sample_size }
    }
}

impl PrefillStrategy for P2cStrategy {
    fn select(
        &self,
        ctx: &PrefillContext<'_>,
        env: &RoutingEnv<'_>,
    ) -> Result<SelectedInstance, GatewayError> {
        let k = self.sample_size.unwrap_or_else(|| env.sampler.default_sample_size());
        let q = SampleQuery {
            entries: &ctx.pool.prefills,
            pool_view: ctx.pool_view.as_deref(),
            snapshot_revision: ctx.snapshot_revision,
            role: PoolRole::Prefill,
            incoming_tokens: ctx.prefix_tokens.len(),
            excluded: ctx.excluded,
            extra_excluded: None,
            now_mono_ms: ctx.now.mono_ms,
        };
        env.sampler.sample_and_acquire(&q, k, env.scorer)
    }
}

impl DecodeStrategy for P2cStrategy {
    fn select(
        &self,
        ctx: &DecodeContext<'_>,
        env: &RoutingEnv<'_>,
    ) -> Result<SelectedInstance, GatewayError> {
        let k = self.sample_size.unwrap_or_else(|| env.sampler.default_sample_size());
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
        env.sampler.sample_and_acquire(&q, k, env.scorer)
    }
}
