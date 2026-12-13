use std::collections::HashMap;

use crate::control::AdmissionPermit;
use crate::protocol::internal::{GatewayError, ModelVariant};
use crate::state::{ClusterSnapshot, GatewayState, LifecycleState, QuotaReject};

/// Cluster-level concurrency limits dynamically divided by active `Ready` gateway count.
/// A value of `0` disables the limit for that tier.
#[derive(Debug, Clone)]
pub struct QuotaConfig {
    pub cluster_max_global_inflight: usize,
    pub default_cluster_model_inflight: usize,
    pub default_cluster_variant_inflight: usize,
    pub min_local_inflight: usize,
    pub model_overrides: HashMap<String, usize>,
    pub variant_overrides: HashMap<ModelVariant, usize>,
}

impl Default for QuotaConfig {
    fn default() -> Self {
        Self {
            cluster_max_global_inflight: 4096,
            default_cluster_model_inflight: 0,
            default_cluster_variant_inflight: 0,
            min_local_inflight: 1,
            model_overrides: HashMap::new(),
            variant_overrides: HashMap::new(),
        }
    }
}

pub fn ensure_ready(state: &GatewayState) -> Result<(), GatewayError> {
    match state.lifecycle() {
        LifecycleState::Ready => Ok(()),
        LifecycleState::Starting => Err(GatewayError::ServiceUnavailable(
            "gateway is still starting".into(),
        )),
        LifecycleState::Draining => Err(GatewayError::ServiceUnavailable(
            "gateway is draining".into(),
        )),
    }
}

pub fn compute_local_limit(
    cluster_limit: usize,
    active_gateways: usize,
    min_local_inflight: usize,
) -> usize {
    if cluster_limit == 0 {
        return 0;
    }
    let gateways = active_gateways.max(1);
    cluster_limit
        .div_ceil(gateways)
        .max(min_local_inflight.max(1))
        .min(cluster_limit)
}

pub fn acquire(
    state: &GatewayState,
    snapshot: &ClusterSnapshot,
    logical_model: &str,
    variant: &ModelVariant,
    cfg: &QuotaConfig,
) -> Result<AdmissionPermit, GatewayError> {
    let active_gateways = snapshot.active_gateway_count();
    let global_limit = compute_local_limit(
        cfg.cluster_max_global_inflight,
        active_gateways,
        cfg.min_local_inflight,
    );
    let cluster_model = cfg
        .model_overrides
        .get(logical_model)
        .copied()
        .unwrap_or(cfg.default_cluster_model_inflight);
    let model_limit = compute_local_limit(cluster_model, active_gateways, cfg.min_local_inflight);

    let cluster_variant = cfg
        .variant_overrides
        .get(variant)
        .copied()
        .unwrap_or(cfg.default_cluster_variant_inflight);
    let variant_limit =
        compute_local_limit(cluster_variant, active_gateways, cfg.min_local_inflight);

    state
        .runtime
        .quotas
        .try_acquire(
            logical_model,
            variant,
            global_limit,
            model_limit,
            variant_limit,
        )
        .map_err(|rej| match rej {
            QuotaReject::GlobalLimit { current, limit } => GatewayError::RateLimited(format!(
                "global concurrency limit reached ({current}/{limit})"
            )),
            QuotaReject::ModelLimit {
                model,
                current,
                limit,
            } => GatewayError::RateLimited(format!(
                "model '{model}' concurrency limit reached ({current}/{limit})"
            )),
            QuotaReject::VariantLimit {
                variant,
                current,
                limit,
            } => GatewayError::RateLimited(format!(
                "variant '{}:{}' concurrency limit reached ({current}/{limit})",
                variant.model_id, variant.weight_version
            )),
        })
}
