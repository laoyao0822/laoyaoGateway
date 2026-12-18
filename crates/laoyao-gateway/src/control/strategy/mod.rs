pub mod decode_kv;
pub mod p2c;
pub mod prefix;
pub mod session;

use std::collections::HashMap;
use std::sync::Arc;

use crate::control::routing::{
    DecodeStrategy, PrefillContext, PrefillStrategy, RoutingConfig, RoutingEngine, RoutingEnv,
};
use crate::control::SelectedInstance;
use crate::protocol::internal::GatewayError;

pub use decode_kv::{DecodeKvConfig, DecodeKvStrategy};
pub use p2c::P2cStrategy;
pub use prefix::{resolve_prefix_pull_hint, PrefixAwareStrategy, PrefixStrategyConfig};
pub use session::{SessionAffinityPlanner, SessionDecision, SessionStrategyConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillStrategyKind {
    /// Default pipeline: Session dynamic affinity/migration -> Prefix cache -> P2C fallback.
    Composite,
    /// Stateless prefix cache aware + P2C fallback (ignores session bindings).
    PrefixOnly,
    /// Pure O(1) Power-of-Two-Choices load balancing.
    P2c,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeStrategyKind {
    /// Strict same-variant HBM/DRAM/EMA-latency aware P2C.
    KvLatencyP2c,
    /// Pure O(1) P2C load balancing.
    P2c,
}

#[derive(Debug, Clone)]
pub struct StrategyConfig {
    pub default_prefill: PrefillStrategyKind,
    pub default_decode: DecodeStrategyKind,
    pub model_prefill_overrides: HashMap<String, PrefillStrategyKind>,
    pub model_decode_overrides: HashMap<String, DecodeStrategyKind>,
    pub session: SessionStrategyConfig,
    pub prefix: PrefixStrategyConfig,
    pub decode_kv: DecodeKvConfig,
}

impl Default for StrategyConfig {
    fn default() -> Self {
        Self {
            default_prefill: PrefillStrategyKind::Composite,
            default_decode: DecodeStrategyKind::KvLatencyP2c,
            model_prefill_overrides: HashMap::new(),
            model_decode_overrides: HashMap::new(),
            session: SessionStrategyConfig::default(),
            prefix: PrefixStrategyConfig::default(),
            decode_kv: DecodeKvConfig::default(),
        }
    }
}

/// Default Prefill/Hybrid orchestrator: Session affinity/migration -> Prefix aware -> P2C,
/// followed by a single unified writeback to `SessionAffinityTable` and `PrefixIndex`.
pub struct CompositePrefillStrategy {
    session: SessionAffinityPlanner,
    prefix: PrefixAwareStrategy,
}

impl CompositePrefillStrategy {
    pub fn new(session_cfg: SessionStrategyConfig, prefix_cfg: PrefixStrategyConfig) -> Self {
        Self {
            session: SessionAffinityPlanner::new(session_cfg),
            prefix: PrefixAwareStrategy::new(prefix_cfg),
        }
    }
}

impl PrefillStrategy for CompositePrefillStrategy {
    fn select(
        &self,
        ctx: &PrefillContext<'_>,
        env: &RoutingEnv<'_>,
    ) -> Result<SelectedInstance, GatewayError> {
        // Hash long prompts at most once and reuse checkpoints/matches for lookup, pull hint, and writeback.
        let checkpoints = if ctx.prefix_tokens.len() >= self.prefix.config().min_prefix_tokens {
            env.state
                .affinity
                .prefixes
                .checkpoints_for_with_mm(ctx.variant, ctx.prefix_tokens, ctx.mm_spans)
        } else {
            Vec::new()
        };
        let matched = if !checkpoints.is_empty() {
            env.state
                .affinity
                .prefixes
                .match_checkpoints(ctx.variant, &checkpoints, ctx.now.mono_ms)
        } else {
            HashMap::new()
        };

        let (selected, already_bound) = if let Some(sid) = ctx.session_id {
            match self.session.try_select(ctx, env, sid) {
                SessionDecision::Selected {
                    mut instance,
                    bound_already,
                } => {
                    // Even when staying on a session-pinned Prefill (or migrating P1→P2), if a
                    // Decode/peer instance holds a strictly deeper KV prefix (e.g. Turn-1 assistant
                    // output on D1), prefer pulling that deeper prefix over RDMA (`D→P` / `P→P`).
                    if !matched.is_empty() {
                        if let Some(deeper_pull) =
                            resolve_prefix_pull_hint(ctx, &instance.instance_id, &matched)
                        {
                            instance.remote_kv_hint = Some(deeper_pull);
                        }
                    }
                    (instance, bound_already)
                }
                SessionDecision::Miss => (
                    self.prefix.select_with_matches(ctx, env, &matched)?,
                    false,
                ),
            }
        } else {
            (self.prefix.select_with_matches(ctx, env, &matched)?, true)
        };

        if let Some(sid) = ctx.session_id {
            if !already_bound {
                env.state.affinity.sessions.bind_local(
                    ctx.logical_model,
                    sid,
                    ctx.variant.clone(),
                    selected.instance_id.clone(),
                    ctx.now,
                );
            }
        }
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

pub fn build_prefill_strategy(
    kind: PrefillStrategyKind,
    cfg: &StrategyConfig,
) -> Arc<dyn PrefillStrategy> {
    match kind {
        PrefillStrategyKind::Composite => Arc::new(CompositePrefillStrategy::new(
            cfg.session,
            cfg.prefix,
        )),
        PrefillStrategyKind::PrefixOnly => Arc::new(PrefixAwareStrategy::new(cfg.prefix)),
        PrefillStrategyKind::P2c => Arc::new(P2cStrategy::default()),
    }
}

pub fn build_decode_strategy(
    kind: DecodeStrategyKind,
    cfg: &StrategyConfig,
) -> Arc<dyn DecodeStrategy> {
    match kind {
        DecodeStrategyKind::KvLatencyP2c => Arc::new(DecodeKvStrategy::new(cfg.decode_kv)),
        DecodeStrategyKind::P2c => Arc::new(P2cStrategy::new(cfg.decode_kv.sample_size)),
    }
}

pub fn build_routing_engine(
    routing_cfg: &RoutingConfig,
    strategy_cfg: &StrategyConfig,
) -> RoutingEngine {
    let default_p = build_prefill_strategy(strategy_cfg.default_prefill, strategy_cfg);
    let default_d = build_decode_strategy(strategy_cfg.default_decode, strategy_cfg);
    let mut engine = RoutingEngine::new(routing_cfg, default_p, default_d);

    for (model, kind) in &strategy_cfg.model_prefill_overrides {
        engine.register_prefill_strategy(model.clone(), build_prefill_strategy(*kind, strategy_cfg));
    }
    for (model, kind) in &strategy_cfg.model_decode_overrides {
        engine.register_decode_strategy(model.clone(), build_decode_strategy(*kind, strategy_cfg));
    }
    engine
}
