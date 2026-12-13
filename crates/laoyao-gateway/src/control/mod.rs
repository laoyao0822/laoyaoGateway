use std::sync::Arc;

use async_trait::async_trait;
use laoyao_text::ModelTextAssets;

use crate::protocol::internal::{
    DeploymentMode, GatewayError, ModelVariant, RemoteKvHint, TokenId,
};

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
    RetryableError,
    NonRetryableError,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryDecision {
    Retry,
    Stop,
}

#[derive(Debug, Clone)]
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
        variant: &ModelVariant,
        session_id: Option<&str>,
        prefix_tokens: &[TokenId],
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError>;

    async fn select_decode(
        &self,
        variant: &ModelVariant,
        ctx_len: usize,
        excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError>;

    fn report_outcome(&self, instance_id: &str, outcome: InstanceOutcome) -> RetryDecision;

    fn is_ready(&self) -> bool;

    fn list_available_models(&self) -> Vec<ModelInfo>;
}
