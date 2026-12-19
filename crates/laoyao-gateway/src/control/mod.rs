pub mod admission;
pub mod resilience;
pub mod routing;
pub mod strategy;

use std::cell::Cell;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use async_trait::async_trait;
use laoyao_text::ModelTextAssets;

use crate::control::admission::{AdmissionConfig, AdmissionController};
use crate::control::resilience::{ResilienceConfig, ResilienceController};
use crate::control::routing::{RoutingConfig, RoutingEngine};
use crate::control::strategy::{build_routing_engine, StrategyConfig};
use crate::protocol::internal::{
    DeploymentMode, GatewayError, ModelVariant, RemoteKvHint, TokenId,
};
use crate::state::{GatewayState, MultimodalSpanRef};

struct DropGuard(Option<Box<dyn FnOnce() + Send>>);

impl DropGuard {
    fn new(on_drop: impl FnOnce() + Send + 'static) -> Self {
        Self(Some(Box::new(on_drop)))
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        if let Some(release) = self.0.take() {
            release();
        }
    }
}

/// Automatic release permit returned by `control/` on admission.
pub struct AdmissionPermit {
    _guard: DropGuard,
}

impl AdmissionPermit {
    pub fn new(on_drop: impl FnOnce() + Send + 'static) -> Self {
        Self {
            _guard: DropGuard::new(on_drop),
        }
    }
}

/// Automatic release guard tracking per-instance in-flight load delta.
pub struct LoadGuard {
    _guard: DropGuard,
}

impl LoadGuard {
    pub fn new(on_drop: impl FnOnce() + Send + 'static) -> Self {
        Self {
            _guard: DropGuard::new(on_drop),
        }
    }
}

/// Read-only per-variant text assets shared across requests via `Arc`.
pub struct ModelAssets {
    pub text: Arc<ModelTextAssets>,
}

impl ModelAssets {
    pub fn new(text: Arc<ModelTextAssets>) -> Self {
        Self { text }
    }

    pub fn default_eos_token_ids(&self) -> &[TokenId] {
        &self.text.eos_token_ids
    }

    pub fn max_context_tokens(&self) -> usize {
        self.text.max_context_tokens
    }
}

pub struct ResolvedAdmission {
    pub variant: ModelVariant,
    pub mode: DeploymentMode,
    pub assets: Arc<ModelAssets>,
    pub permit: AdmissionPermit,
}

pub struct SelectedInstance {
    pub instance_id: String,
    pub grpc_addr: String,
    pub remote_kv_hint: Option<RemoteKvHint>,
    pub load_guard: LoadGuard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceOutcome {
    Success,
    /// Upstream/transport error eligible for retry (updates circuit AND consumes retry budget).
    RetryableError,
    /// Upstream/transport error when request cannot retry (updates circuit WITHOUT consuming retry budget).
    UpstreamFailureNoRetry,
    NonRetryableError,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryDecision {
    Retry,
    Stop,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub created: u64,
}

/// Narrow contract between `execution/` and `control/`.
#[async_trait]
pub trait ControlPlane: Send + Sync {
    async fn admit_and_resolve_variant(
        &self,
        logical_model: &str,
        explicit_version: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<ResolvedAdmission, GatewayError>;

    async fn resolve_assets_for_tokenize(
        &self,
        logical_model: &str,
        explicit_version: Option<&str>,
    ) -> Result<(ModelVariant, Arc<ModelAssets>), GatewayError>;

    async fn select_prefill(
        &self,
        logical_model: &str,
        variant: &ModelVariant,
        session_id: Option<&str>,
        prefix_tokens: &[TokenId],
        mm_spans: &[MultimodalSpanRef],
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError>;

    async fn select_decode(
        &self,
        variant: &ModelVariant,
        ctx_len: usize,
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError>;

    fn report_outcome(&self, instance_id: &str, outcome: InstanceOutcome) -> RetryDecision;

    /// Record full `(prompt + emitted)` KV prefix ownership on the instance that finished
    /// generation (Decode in PD mode, Hybrid in Hybrid mode) to enable multi-turn `D→P` / `P→P`
    /// `PrefixPull` across the cluster.
    fn record_completed_turn(
        &self,
        _variant: &ModelVariant,
        _instance_id: &str,
        _prompt_tokens: &[TokenId],
        _emitted_tokens: &[TokenId],
        _mm_spans: &[MultimodalSpanRef],
    ) {
    }

    fn is_ready(&self) -> bool;

    fn list_available_models(&self) -> Vec<ModelInfo>;
}

#[derive(Debug, Clone, Default)]
pub struct ControlConfig {
    pub admission: AdmissionConfig,
    pub routing: RoutingConfig,
    pub strategy: StrategyConfig,
    pub resilience: ResilienceConfig,
}

/// Production `ControlPlane` facade wiring admission, routing/strategies, and resilience over `GatewayState`.
pub struct GatewayControlPlane {
    state: Arc<GatewayState>,
    admission: AdmissionController,
    routing: RoutingEngine,
    resilience: ResilienceController,
    min_prefix_tokens: usize,
}

impl GatewayControlPlane {
    pub fn new(state: Arc<GatewayState>, config: ControlConfig) -> Self {
        let routing = build_routing_engine(&config.routing, &config.strategy);
        Self::with_routing_engine(state, config, routing)
    }

    pub fn with_routing_engine(
        state: Arc<GatewayState>,
        config: ControlConfig,
        routing: RoutingEngine,
    ) -> Self {
        let min_prefix_tokens = config.strategy.prefix.min_prefix_tokens;
        Self {
            state,
            admission: AdmissionController::new(config.admission),
            routing,
            resilience: ResilienceController::new(config.resilience),
            min_prefix_tokens,
        }
    }

    pub fn state(&self) -> &Arc<GatewayState> {
        &self.state
    }
}

#[async_trait]
impl ControlPlane for GatewayControlPlane {
    async fn admit_and_resolve_variant(
        &self,
        logical_model: &str,
        explicit_version: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<ResolvedAdmission, GatewayError> {
        self.admission.admit_and_resolve_variant(
            &self.state,
            logical_model,
            explicit_version,
            session_id,
        )
    }

    async fn resolve_assets_for_tokenize(
        &self,
        logical_model: &str,
        explicit_version: Option<&str>,
    ) -> Result<(ModelVariant, Arc<ModelAssets>), GatewayError> {
        self.admission
            .resolve_assets_for_tokenize(&self.state, logical_model, explicit_version)
    }

    async fn select_prefill(
        &self,
        logical_model: &str,
        variant: &ModelVariant,
        session_id: Option<&str>,
        prefix_tokens: &[TokenId],
        mm_spans: &[MultimodalSpanRef],
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError> {
        self.routing.select_prefill(
            &self.state,
            logical_model,
            variant,
            session_id,
            prefix_tokens,
            mm_spans,
            excluded,
        )
    }

    async fn select_decode(
        &self,
        variant: &ModelVariant,
        ctx_len: usize,
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError> {
        self.routing
            .select_decode(&self.state, variant, ctx_len, excluded)
    }

    fn report_outcome(&self, instance_id: &str, outcome: InstanceOutcome) -> RetryDecision {
        self.resilience
            .report_outcome(&self.state, instance_id, outcome)
    }

    fn record_completed_turn(
        &self,
        variant: &ModelVariant,
        instance_id: &str,
        prompt_tokens: &[TokenId],
        emitted_tokens: &[TokenId],
        mm_spans: &[MultimodalSpanRef],
    ) {
        let total = prompt_tokens.len().saturating_add(emitted_tokens.len());
        if total < self.min_prefix_tokens {
            return;
        }
        let mut full_tokens = Vec::with_capacity(total);
        full_tokens.extend_from_slice(prompt_tokens);
        full_tokens.extend_from_slice(emitted_tokens);
        self.state.affinity.prefixes.record_local_with_mm(
            variant,
            &full_tokens,
            mm_spans,
            instance_id,
            self.state.now(),
        );
    }

    fn is_ready(&self) -> bool {
        self.admission.is_ready(&self.state)
    }

    fn list_available_models(&self) -> Vec<ModelInfo> {
        self.admission.list_available_models(&self.state)
    }
}

/// Zero-contention thread-local xorshift64* PRNG (no external `rand` dependency).
pub(crate) fn fast_rand_u64() -> u64 {
    thread_local! {
        static RNG_STATE: Cell<u64> = Cell::new({
            let mut h = RandomState::new().build_hasher();
            h.write_u64(0x9e37_79b9_7f4a_7c15);
            let s = h.finish();
            if s == 0 { 0xdead_beef_cafe_babe } else { s }
        });
    }
    RNG_STATE.with(|cell| {
        let mut x = cell.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        cell.set(x);
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    })
}
