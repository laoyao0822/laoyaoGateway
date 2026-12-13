use crate::control::{fast_rand_u64, ModelInfo};
use crate::protocol::internal::{DeploymentMode, GatewayError, ModelVariant};
use crate::state::{ClusterSnapshot, GatewayState, LogicalModelRoute, VariantPool};

pub fn is_pool_servable(pool: &VariantPool) -> bool {
    match pool.mode {
        DeploymentMode::Hybrid => !pool.prefills.is_empty(),
        DeploymentMode::Disaggregated => !pool.prefills.is_empty() && !pool.decodes.is_empty(),
    }
}

fn route_contains_variant(route: &LogicalModelRoute, variant: &ModelVariant) -> bool {
    &route.default_variant == variant || route.weighted_variants.iter().any(|(v, _)| v == variant)
}

fn find_explicit_variant<'a>(
    route: &'a LogicalModelRoute,
    explicit_version: &str,
) -> Option<&'a ModelVariant> {
    if route.default_variant.weight_version == explicit_version {
        return Some(&route.default_variant);
    }
    route
        .weighted_variants
        .iter()
        .map(|(v, _)| v)
        .find(|v| v.weight_version == explicit_version)
}

/// Resolve logical model to a servable `ModelVariant` & `VariantPool` by strict priority:
/// 1. Explicit `x-model-version` (fail fast if forbidden, missing, or unservable).
/// 2. Active session version pin (if still valid under the route and servable).
/// 3. Weighted canary draw over servable variants (or `default_variant` when weights are empty).
pub fn resolve_variant_pool<'a>(
    state: &GatewayState,
    snapshot: &'a ClusterSnapshot,
    logical_model: &str,
    explicit_version: Option<&str>,
    session_id: Option<&str>,
) -> Result<(ModelVariant, &'a VariantPool), GatewayError> {
    let route = snapshot
        .models
        .get(logical_model)
        .ok_or_else(|| GatewayError::ModelNotFound(logical_model.to_string()))?;

    // 1. Explicit version override (strict fail fast).
    if let Some(explicit) = explicit_version {
        if !route.allow_explicit_version {
            return Err(GatewayError::InvalidRequest(format!(
                "explicit version override is disabled for model '{logical_model}'"
            )));
        }
        let target = find_explicit_variant(route, explicit).ok_or_else(|| {
            GatewayError::ModelNotFound(format!("{logical_model}:{explicit}"))
        })?;
        let pool = snapshot
            .variants
            .get(target)
            .filter(|p| is_pool_servable(p))
            .ok_or_else(|| {
                GatewayError::ServiceUnavailable(format!(
                    "no serving instances for '{logical_model}:{explicit}'"
                ))
            })?;
        return Ok((target.clone(), pool));
    }

    // 2. Session version pinning across turns during canary rollouts.
    if let Some(sid) = session_id {
        if let Some(lookup) = state.affinity.sessions.lookup(logical_model, sid, state.now()) {
            if route_contains_variant(route, &lookup.variant) {
                if let Some(pool) = snapshot
                    .variants
                    .get(&lookup.variant)
                    .filter(|p| is_pool_servable(p))
                {
                    return Ok((lookup.variant, pool));
                }
            }
        }
    }

    // 3. Weighted canary split (no silent fallback to weight-0 variants when weights are configured).
    if !route.weighted_variants.is_empty() {
        let mut candidates: Vec<(&ModelVariant, &'a VariantPool, u64)> = Vec::new();
        let mut total_weight: u64 = 0;

        for (variant, weight) in &route.weighted_variants {
            if *weight == 0 {
                continue;
            }
            if let Some(pool) = snapshot.variants.get(variant).filter(|p| is_pool_servable(p)) {
                total_weight = total_weight.saturating_add(*weight as u64);
                candidates.push((variant, pool, *weight as u64));
            }
        }

        if total_weight == 0 {
            return Err(GatewayError::ServiceUnavailable(format!(
                "no serving instances for model '{logical_model}'"
            )));
        }

        let mut pick = fast_rand_u64() % total_weight;
        for (variant, pool, w) in candidates {
            if pick < w {
                return Ok((variant.clone(), pool));
            }
            pick -= w;
        }
        unreachable!("pick < total_weight guarantees selection")
    }

    let pool = snapshot
        .variants
        .get(&route.default_variant)
        .filter(|p| is_pool_servable(p))
        .ok_or_else(|| {
            GatewayError::ServiceUnavailable(format!(
                "no serving instances for model '{logical_model}'"
            ))
        })?;
    Ok((route.default_variant.clone(), pool))
}

fn route_has_servable_pool(snapshot: &ClusterSnapshot, route: &LogicalModelRoute) -> bool {
    if !route.weighted_variants.is_empty() {
        route.weighted_variants.iter().any(|(v, w)| {
            *w > 0 && snapshot.variants.get(v).is_some_and(is_pool_servable)
        })
    } else {
        snapshot
            .variants
            .get(&route.default_variant)
            .is_some_and(is_pool_servable)
    }
}

pub fn list_available_models(snapshot: &ClusterSnapshot) -> Vec<ModelInfo> {
    let mut models: Vec<ModelInfo> = snapshot
        .models
        .values()
        .filter(|route| route_has_servable_pool(snapshot, route))
        .map(|route| ModelInfo {
            id: route.logical_model.clone(),
            created: route.created,
        })
        .collect();
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models
}
