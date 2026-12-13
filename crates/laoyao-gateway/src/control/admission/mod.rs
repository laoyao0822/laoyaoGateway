pub mod quota;
pub mod version;

use std::sync::Arc;

use crate::control::{ModelInfo, ResolvedAdmission};
use crate::protocol::internal::{GatewayError, ModelVariant};
use crate::state::GatewayState;

pub use quota::{ensure_ready, QuotaConfig};

#[derive(Debug, Clone, Default)]
pub struct AdmissionConfig {
    pub quota: QuotaConfig,
}

/// Entry gate combining lifecycle readiness, variant resolution, and dynamic quota admission.
pub struct AdmissionController {
    config: AdmissionConfig,
}

impl AdmissionController {
    pub fn new(config: AdmissionConfig) -> Self {
        Self { config }
    }

    pub fn admit_and_resolve_variant(
        &self,
        state: &GatewayState,
        logical_model: &str,
        explicit_version: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<ResolvedAdmission, GatewayError> {
        ensure_ready(state)?;
        let snapshot = state.snapshot();
        let (variant, pool) = version::resolve_variant_pool(
            state,
            &snapshot,
            logical_model,
            explicit_version,
            session_id,
        )?;
        let permit = quota::acquire(
            state,
            &snapshot,
            logical_model,
            &variant,
            &self.config.quota,
        )?;
        Ok(ResolvedAdmission {
            variant,
            mode: pool.mode,
            assets: Arc::clone(&pool.assets),
            permit,
        })
    }

    pub fn resolve_assets_for_tokenize(
        &self,
        state: &GatewayState,
        logical_model: &str,
        explicit_version: Option<&str>,
    ) -> Result<(ModelVariant, Arc<crate::control::ModelAssets>), GatewayError> {
        ensure_ready(state)?;
        let snapshot = state.snapshot();
        let (variant, pool) =
            version::resolve_variant_pool(state, &snapshot, logical_model, explicit_version, None)?;
        Ok((variant, Arc::clone(&pool.assets)))
    }

    pub fn is_ready(&self, state: &GatewayState) -> bool {
        state.is_ready()
    }

    pub fn list_available_models(&self, state: &GatewayState) -> Vec<ModelInfo> {
        let snapshot = state.snapshot();
        version::list_available_models(&snapshot)
    }
}
