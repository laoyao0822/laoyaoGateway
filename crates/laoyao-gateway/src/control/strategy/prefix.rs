use crate::control::routing::{
    is_excluded, PoolSampler, PrefillContext, PrefillStrategy, RoutingEnv, SampleQuery,
};
use crate::control::SelectedInstance;
use crate::protocol::internal::GatewayError;
use crate::state::{CircuitState, PoolRole, PrefixCheckpoint};

#[derive(Debug, Clone, Copy)]
pub struct PrefixStrategyConfig {
    /// Prompts shorter than this skip prefix index lookup/writeback.
    pub min_prefix_tokens: usize,
    /// Max longest-matching prefix candidates considered per request.
    pub top_k: usize,
    /// Baseline O(1) P2C candidates sampled alongside prefix hits to prevent hotspot overload.
    pub sample_size: usize,
    /// Skip prefix-hit reuse on nodes whose HBM exceeds this ceiling (bps).
    pub max_hbm_bps: u32,
    /// Token chunk size per bonus step.
    pub bonus_unit_tokens: usize,
    /// Load score reduction per matched unit chunk.
    pub bonus_per_unit: u64,
    /// Upper cap on prefix bonus so a heavily overloaded node never wins unconditionally.
    pub max_prefix_bonus: u64,
}

impl Default for PrefixStrategyConfig {
    fn default() -> Self {
        Self {
            min_prefix_tokens: 256,
            top_k: 3,
            sample_size: 2,
            max_hbm_bps: 9_000,
            bonus_unit_tokens: 256,
            bonus_per_unit: 80,
            max_prefix_bonus: 800,
        }
    }
}

/// Prefix-cache aware strategy jointly balancing matched prefix length against live node load.
pub struct PrefixAwareStrategy {
    cfg: PrefixStrategyConfig,
}

impl PrefixAwareStrategy {
    pub fn new(cfg: PrefixStrategyConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &PrefixStrategyConfig {
        &self.cfg
    }

    fn prefix_bonus(&self, matched_tokens: usize) -> u64 {
        let unit = self.cfg.bonus_unit_tokens.max(1);
        ((matched_tokens / unit) as u64)
            .saturating_mul(self.cfg.bonus_per_unit)
            .min(self.cfg.max_prefix_bonus)
    }

    /// Select using caller-provided precomputed checkpoints (no prefix writeback performed here).
    pub fn select_with_checkpoints(
        &self,
        ctx: &PrefillContext<'_>,
        env: &RoutingEnv<'_>,
        checkpoints: &[PrefixCheckpoint],
    ) -> Result<SelectedInstance, GatewayError> {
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

        if ctx.prefix_tokens.len() < self.cfg.min_prefix_tokens || checkpoints.is_empty() {
            return env
                .sampler
                .sample_and_acquire(&q, self.cfg.sample_size, env.scorer);
        }

        let matched =
            env.state
                .affinity
                .prefixes
                .match_checkpoints(ctx.variant, checkpoints, ctx.now.mono_ms);
        if matched.is_empty() {
            return env
                .sampler
                .sample_and_acquire(&q, self.cfg.sample_size, env.scorer);
        }

        let mut ranked_hits: Vec<(String, usize)> = matched.into_iter().collect();
        ranked_hits.sort_unstable_by(|a, b| b.1.cmp(&a.1));

        let mut joint: Vec<(&crate::state::InstanceEntry, u64)> =
            Vec::with_capacity(self.cfg.top_k + self.cfg.sample_size);

        for (inst_id, matched_tokens) in ranked_hits {
            if joint.len() >= self.cfg.top_k {
                break;
            }
            if is_excluded(&inst_id, ctx.excluded, None) {
                continue;
            }
            let Some(entry) = PoolSampler::find_entry(&ctx.pool.prefills, &inst_id) else {
                continue;
            };
            let Some(eval) = env.sampler.evaluate_entry(
                entry,
                PoolRole::Prefill,
                ctx.prefix_tokens.len(),
                ctx.now.mono_ms,
                env.scorer,
            ) else {
                continue;
            };
            if eval.view.circuit_state != CircuitState::Closed
                || eval.view.kv_cache_usage_bps >= self.cfg.max_hbm_bps
            {
                continue;
            }
            let effective = eval
                .load_score
                .saturating_sub(self.prefix_bonus(matched_tokens));
            joint.push((entry, effective));
        }

        if joint.is_empty() {
            return env
                .sampler
                .sample_and_acquire(&q, self.cfg.sample_size, env.scorer);
        }

        // Merge O(1) low-load baseline candidates so overloaded prefix hits lose cleanly.
        let baseline = env
            .sampler
            .sample_candidates(&q, self.cfg.sample_size, env.scorer);
        for cand in baseline {
            if !joint
                .iter()
                .any(|(e, _)| e.instance_id == cand.entry.instance_id)
            {
                joint.push((cand.entry, cand.load_score));
            }
        }

        joint.sort_by_key(|(_, score)| *score);
        for (entry, _) in joint {
            if let Some(sel) = env.sampler.try_acquire_entry(
                entry,
                ctx.prefix_tokens.len(),
                ctx.now.mono_ms,
                None,
            ) {
                return Ok(sel);
            }
        }

        env.sampler
            .sample_and_acquire(&q, self.cfg.sample_size, env.scorer)
    }
}

impl PrefillStrategy for PrefixAwareStrategy {
    fn select(
        &self,
        ctx: &PrefillContext<'_>,
        env: &RoutingEnv<'_>,
    ) -> Result<SelectedInstance, GatewayError> {
        let checkpoints = if ctx.prefix_tokens.len() >= self.cfg.min_prefix_tokens {
            env.state
                .affinity
                .prefixes
                .checkpoints_for(ctx.variant, ctx.prefix_tokens)
        } else {
            Vec::new()
        };
        let selected = self.select_with_checkpoints(ctx, env, &checkpoints)?;
        if !checkpoints.is_empty() {
            env.state.affinity.prefixes.record_checkpoints(
                ctx.variant,
                &checkpoints,
                &selected.instance_id,
                ctx.now,
            );
        }
        Ok(selected)
    }
}
