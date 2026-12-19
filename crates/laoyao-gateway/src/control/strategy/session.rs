use crate::control::routing::{is_excluded, PoolSampler, PrefillContext, RoutingEnv, SampleQuery};
use crate::control::SelectedInstance;
use crate::protocol::internal::RemoteKvHint;
use crate::state::{CircuitState, PoolRole};

#[derive(Debug, Clone, Copy)]
pub struct SessionStrategyConfig {
    /// Trigger migration evaluation once HBM reaches this watermark (bps, 8800 = 88%).
    pub migrate_hbm_bps: u32,
    /// Trigger migration evaluation once DRAM offload reaches this watermark (bps).
    pub migrate_dram_bps: u32,
    /// Emergency HBM ceiling bypassing migration cooldown to prevent OOM.
    pub hard_reject_hbm_bps: u32,
    /// Relative overload threshold against `PoolLoadView.p25_load_score` (160 = 1.6x).
    pub migrate_overload_ratio_pct: u64,
    /// Minimum score delta above baseline so idle jitter never triggers migration.
    pub migrate_min_delta: u64,
    /// Required score advantage `score(P2) + hysteresis_margin < score(P1)` to migrate.
    pub hysteresis_margin: u64,
    /// Number of O(1) candidate peers sampled when evaluating migration.
    pub migration_sample_size: usize,
}

impl Default for SessionStrategyConfig {
    fn default() -> Self {
        Self {
            migrate_hbm_bps: 8_800,
            migrate_dram_bps: 8_500,
            hard_reject_hbm_bps: 9_600,
            migrate_overload_ratio_pct: 160,
            migrate_min_delta: 500,
            hysteresis_margin: 250,
            migration_sample_size: 3,
        }
    }
}

pub enum SessionDecision {
    Selected {
        instance: SelectedInstance,
        /// `true` when staying on the already-bound instance (TTL already refreshed by `lookup`).
        bound_already: bool,
    },
    Miss,
}

/// Dynamic Session affinity planner with pool-baseline overload detection, cooldown,
/// hysteresis anti-oscillation, and optional `MODE_PREFIX_PULL` hint on live migration.
pub struct SessionAffinityPlanner {
    cfg: SessionStrategyConfig,
}

impl SessionAffinityPlanner {
    pub fn new(cfg: SessionStrategyConfig) -> Self {
        Self { cfg }
    }

    pub fn try_select(
        &self,
        ctx: &PrefillContext<'_>,
        env: &RoutingEnv<'_>,
        session_id: &str,
    ) -> SessionDecision {
        let Some(lookup) =
            env.state
                .affinity
                .sessions
                .lookup(ctx.logical_model, session_id, ctx.now)
        else {
            return SessionDecision::Miss;
        };
        if lookup.variant != *ctx.variant {
            return SessionDecision::Miss;
        }
        if is_excluded(&lookup.instance_id, ctx.excluded, None) {
            return SessionDecision::Miss;
        }
        let Some(p1_entry) = PoolSampler::find_entry(&ctx.pool.prefills, &lookup.instance_id)
        else {
            return SessionDecision::Miss;
        };
        let Some(p1_eval) = env.sampler.evaluate_entry(
            p1_entry,
            PoolRole::Prefill,
            ctx.prefix_tokens.len(),
            ctx.now.mono_ms,
            env.scorer,
        ) else {
            return SessionDecision::Miss;
        };
        // Never keep sessions pinned onto a recovering suspect node (Open/HalfOpen).
        if p1_eval.view.circuit_state != CircuitState::Closed {
            return SessionDecision::Miss;
        }

        let hard_oom = p1_eval.view.kv_cache_usage_bps >= self.cfg.hard_reject_hbm_bps;
        let hard_overload = p1_eval.view.kv_cache_usage_bps >= self.cfg.migrate_hbm_bps
            || p1_eval.view.dram_usage_bps >= self.cfg.migrate_dram_bps;
        let relative_overload = ctx
            .pool_view
            .as_deref()
            .filter(|v| v.snapshot_revision == ctx.snapshot_revision && v.healthy_count >= 2)
            .is_some_and(|v| {
                let threshold = (v
                    .p25_load_score
                    .saturating_mul(self.cfg.migrate_overload_ratio_pct)
                    / 100)
                    .saturating_add(self.cfg.migrate_min_delta);
                p1_eval.load_score > threshold
            });
        let overloaded = hard_overload || relative_overload;

        if overloaded && (!lookup.in_cooldown || hard_oom) {
            if let Some(migrated) = self.try_migrate(ctx, env, p1_entry, p1_eval.load_score, p1_eval.view.kv_cache_usage_bps, hard_oom) {
                return SessionDecision::Selected {
                    instance: migrated,
                    bound_already: false,
                };
            }
        }

        // Stay on P1 when healthy and not worth migrating (or when whole pool is equally busy).
        match env.sampler.try_acquire_entry(
            p1_entry,
            ctx.prefix_tokens.len(),
            ctx.now.mono_ms,
            None,
        ) {
            Some(sel) => SessionDecision::Selected {
                instance: sel,
                bound_already: true,
            },
            None => SessionDecision::Miss,
        }
    }

    fn try_migrate(
        &self,
        ctx: &PrefillContext<'_>,
        env: &RoutingEnv<'_>,
        p1_entry: &crate::state::InstanceEntry,
        p1_score: u64,
        p1_hbm_bps: u32,
        hard_oom: bool,
    ) -> Option<SelectedInstance> {
        let q = SampleQuery {
            entries: &ctx.pool.prefills,
            pool_view: ctx.pool_view.as_deref(),
            snapshot_revision: ctx.snapshot_revision,
            role: PoolRole::Prefill,
            incoming_tokens: ctx.prefix_tokens.len(),
            excluded: ctx.excluded,
            extra_excluded: Some(&p1_entry.instance_id),
            now_mono_ms: ctx.now.mono_ms,
        };
        let candidates = env
            .sampler
            .sample_candidates(&q, self.cfg.migration_sample_size, env.scorer);

        // Attach MODE_PREFIX_PULL only when source P1 is healthy and publishes a non-empty transfer_addr.
        let pull_hint = p1_entry
            .transfer_addr
            .as_deref()
            .filter(|addr| !addr.is_empty() && p1_entry.runtime.is_transfer_source_healthy())
            .map(RemoteKvHint::prefix_pull);

        for cand in candidates {
            // Never migrate a healthy session onto a recovering HalfOpen/expired-Open node.
            if cand.view.circuit_state != CircuitState::Closed {
                continue;
            }
            let beats_hysteresis =
                cand.load_score.saturating_add(self.cfg.hysteresis_margin) < p1_score;
            let relieves_oom = hard_oom && cand.view.kv_cache_usage_bps < p1_hbm_bps;
            if !beats_hysteresis && !relieves_oom {
                continue;
            }
            if let Some(sel) = env.sampler.try_acquire_entry(
                cand.entry,
                ctx.prefix_tokens.len(),
                ctx.now.mono_ms,
                pull_hint.clone(),
            ) {
                return Some(sel);
            }
        }
        None
    }
}
