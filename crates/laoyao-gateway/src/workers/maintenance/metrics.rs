use std::fmt::{Display, Write};
use std::sync::Arc;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::json;

use crate::state::GatewayState;

pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

fn emit(out: &mut String, name: &str, kind: &str, val: impl Display) {
    let _ = writeln!(out, "# TYPE {name} {kind}\n{name} {val}");
}

/// Render zero-dependency Prometheus 0.0.4 exposition text directly from `GatewayState::stats()`.
pub fn render_prometheus(state: &GatewayState) -> String {
    let s = state.stats();
    let mut out = String::with_capacity(2048);

    emit(&mut out, "laoyao_gateway_lifecycle_state", "gauge", s.lifecycle as u8);
    emit(&mut out, "laoyao_gateway_topology_revision", "gauge", s.topology_revision);
    emit(&mut out, "laoyao_gateway_active_gateways", "gauge", s.active_gateways);
    emit(&mut out, "laoyao_gateway_inflight_requests", "gauge", s.global_inflight);

    if !s.model_inflight.is_empty() {
        let _ = writeln!(out, "# TYPE laoyao_gateway_model_inflight_requests gauge");
        let mut models: Vec<(&String, &usize)> = s.model_inflight.iter().collect();
        models.sort_by_key(|(m, _)| m.as_str());
        for (model, count) in models {
            let _ = writeln!(
                out,
                "laoyao_gateway_model_inflight_requests{{model=\"{}\"}} {count}",
                escape_label(model),
            );
        }
    }

    emit(&mut out, "laoyao_gateway_instances_total", "gauge", s.total_instances);
    emit(&mut out, "laoyao_gateway_healthy_pool_entries", "gauge", s.healthy_pool_entries);
    emit(&mut out, "laoyao_gateway_draining_instances", "gauge", s.draining_instances);
    emit(&mut out, "laoyao_gateway_open_circuits", "gauge", s.open_circuit_entries);
    emit(&mut out, "laoyao_gateway_cached_assets", "gauge", s.cached_assets);
    emit(&mut out, "laoyao_gateway_sync_latest_seq", "counter", s.sync.latest_seq);
    emit(&mut out, "laoyao_gateway_sync_queued_deltas", "gauge", s.sync.queued_deltas);
    emit(&mut out, "laoyao_gateway_sync_dropped_deltas_total", "counter", s.sync.dropped_deltas);
    emit(&mut out, "laoyao_gateway_sync_clock_clamped_total", "counter", s.sync.clock_skew_clamps);

    if !s.sync.domain_entries.is_empty() {
        let _ = writeln!(out, "# TYPE laoyao_gateway_sync_domain_records gauge");
        let mut domains: Vec<(&String, &usize)> = s.sync.domain_entries.iter().collect();
        domains.sort_by_key(|(d, _)| d.as_str());
        for (domain, count) in domains {
            let _ = writeln!(
                out,
                "laoyao_gateway_sync_domain_records{{domain=\"{}\"}} {count}",
                escape_label(domain),
            );
        }
    }

    state.telemetry.render_prometheus(&mut out);
    out
}

fn escape_label(raw: &str) -> String {
    raw.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Standalone `/metrics` route for merging onto the public HTTP router when `admin_listen_addr` is omitted.
pub fn build_metrics_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/metrics", get(handle_metrics))
        .with_state(state)
}

/// Optional internal-only HTTP router exposing `/health`, `/ready`, and `/metrics`.
pub fn build_admin_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/ready", get(handle_ready))
        .route("/metrics", get(handle_metrics))
        .with_state(state)
}

async fn handle_health() -> Response {
    (StatusCode::OK, Json(json!({ "status": "ok" }))).into_response()
}

async fn handle_ready(State(state): State<Arc<GatewayState>>) -> Response {
    if state.is_ready() {
        (StatusCode::OK, Json(json!({ "status": "ready" }))).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "not_ready" })),
        )
            .into_response()
    }
}

async fn handle_metrics(State(state): State<Arc<GatewayState>>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)],
        render_prometheus(&state),
    )
        .into_response()
}
