pub mod sampler;
pub mod scorer;

use std::collections::HashMap;
use std::sync::Arc;

use crate::control::SelectedInstance;
use crate::protocol::internal::{GatewayError, ModelVariant, TokenId};
use crate::state::{
    ClockSnapshot, GatewayState, MultimodalSpanRef, PoolLoadView, PoolRole, VariantPool,
};

pub use sampler::{is_excluded, EvaluatedCandidate, PoolSampler, SampleQuery};
pub use scorer::{LoadScorer, ScoreWeights, WeightedLoadScorer};

#[derive(Debug, Clone)]
pub struct RoutingConfig {
    pub metrics_stale_ms: u64,
    pub sample_size: usize,
    pub prefill_weights: ScoreWeights,
    pub decode_weights: ScoreWeights,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            metrics_stale_ms: 5_000,
            sample_size: 2,
            prefill_weights: ScoreWeights::default_prefill(),
            decode_weights: ScoreWeights::default_decode(),
        }
    }
}

pub struct PrefillContext<'a> {
    pub logical_model: &'a str,
    pub variant: &'a ModelVariant,
    pub snapshot_revision: u64,
    pub pool: &'a VariantPool,
    pub pool_view: Option<Arc<PoolLoadView>>,
    pub session_id: Option<&'a str>,
    pub prefix_tokens: &'a [TokenId],
    pub mm_spans: &'a [MultimodalSpanRef],
    pub excluded: &'a [String],
    pub now: ClockSnapshot,
}

pub struct DecodeContext<'a> {
    pub variant: &'a ModelVariant,
    pub snapshot_revision: u64,
    pub pool: &'a VariantPool,
    pub pool_view: Option<Arc<PoolLoadView>>,
    pub ctx_len: usize,
    pub excluded: &'a [String],
    pub now: ClockSnapshot,
}

/// Shared read-only routing infrastructure passed into every strategy.
pub struct RoutingEnv<'a> {
    pub state: &'a GatewayState,
    pub sampler: &'a PoolSampler,
    pub scorer: &'a dyn LoadScorer,
}

pub trait PrefillStrategy: Send + Sync {
    fn select(
        &self,
        ctx: &PrefillContext<'_>,
        env: &RoutingEnv<'_>,
    ) -> Result<SelectedInstance, GatewayError>;
}

pub trait DecodeStrategy: Send + Sync {
    fn select(
        &self,
        ctx: &DecodeContext<'_>,
        env: &RoutingEnv<'_>,
    ) -> Result<SelectedInstance, GatewayError>;
}

/// Dispatches Prefill/Hybrid and Decode selection to registered per-model or default strategies.
pub struct RoutingEngine {
    sampler: PoolSampler,
    scorer: Arc<dyn LoadScorer>,
    default_prefill: Arc<dyn PrefillStrategy>,
    default_decode: Arc<dyn DecodeStrategy>,
    prefill_overrides: HashMap<String, Arc<dyn PrefillStrategy>>,
    decode_overrides: HashMap<String, Arc<dyn DecodeStrategy>>,
}

impl RoutingEngine {
    pub fn new(
        config: &RoutingConfig,
        default_prefill: Arc<dyn PrefillStrategy>,
        default_decode: Arc<dyn DecodeStrategy>,
    ) -> Self {
        let scorer: Arc<dyn LoadScorer> = Arc::new(WeightedLoadScorer::new(
            config.prefill_weights,
            config.decode_weights,
        ));
        Self {
            sampler: PoolSampler::new(config.metrics_stale_ms, config.sample_size),
            scorer,
            default_prefill,
            default_decode,
            prefill_overrides: HashMap::new(),
            decode_overrides: HashMap::new(),
        }
    }

    pub fn with_scorer(mut self, scorer: Arc<dyn LoadScorer>) -> Self {
        self.scorer = scorer;
        self
    }

    pub fn register_prefill_strategy(
        &mut self,
        logical_model: impl Into<String>,
        strategy: Arc<dyn PrefillStrategy>,
    ) {
        self.prefill_overrides
            .insert(logical_model.into(), strategy);
    }

    pub fn register_decode_strategy(
        &mut self,
        model_id: impl Into<String>,
        strategy: Arc<dyn DecodeStrategy>,
    ) {
        self.decode_overrides.insert(model_id.into(), strategy);
    }

    pub fn select_prefill(
        &self,
        state: &GatewayState,
        logical_model: &str,
        variant: &ModelVariant,
        session_id: Option<&str>,
        prefix_tokens: &[TokenId],
        mm_spans: &[MultimodalSpanRef],
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError> {
        let snapshot = state.snapshot();
        let pool = snapshot.variants.get(variant).ok_or_else(|| {
            GatewayError::ServiceUnavailable(format!(
                "no variant pool for '{}:{}'",
                variant.model_id, variant.weight_version
            ))
        })?;
        let pool_view = state.runtime.pool_views.get(variant, PoolRole::Prefill);
        let ctx = PrefillContext {
            logical_model,
            variant,
            snapshot_revision: snapshot.revision,
            pool,
            pool_view,
            session_id,
            prefix_tokens,
            mm_spans,
            excluded,
            now: state.now(),
        };
        let env = RoutingEnv {
            state,
            sampler: &self.sampler,
            scorer: self.scorer.as_ref(),
        };
        let strategy = self
            .prefill_overrides
            .get(logical_model)
            .unwrap_or(&self.default_prefill);
        strategy.select(&ctx, &env)
    }

    pub fn select_decode(
        &self,
        state: &GatewayState,
        variant: &ModelVariant,
        ctx_len: usize,
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError> {
        let snapshot = state.snapshot();
        let pool = snapshot.variants.get(variant).ok_or_else(|| {
            GatewayError::ServiceUnavailable(format!(
                "no variant pool for '{}:{}'",
                variant.model_id, variant.weight_version
            ))
        })?;
        let pool_view = state.runtime.pool_views.get(variant, PoolRole::Decode);
        let ctx = DecodeContext {
            variant,
            snapshot_revision: snapshot.revision,
            pool,
            pool_view,
            ctx_len,
            excluded,
            now: state.now(),
        };
        let env = RoutingEnv {
            state,
            sampler: &self.sampler,
            scorer: self.scorer.as_ref(),
        };
        let strategy = self
            .decode_overrides
            .get(&variant.model_id)
            .unwrap_or(&self.default_decode);
        strategy.select(&ctx, &env)
    }
}
