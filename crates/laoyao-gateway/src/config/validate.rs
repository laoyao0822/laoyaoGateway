use std::net::SocketAddr;

use crate::config::{
    parse_decode_strategy, parse_prefill_strategy, ConfigError, GatewayConfig, TopologyModeConfig,
};

fn require_socket_addr(field: &str, raw: &str) -> Result<(), ConfigError> {
    raw.parse::<SocketAddr>().map_err(|_| {
        ConfigError::Validation(format!("{field} must be a valid host:port socket address, got '{raw}'"))
    })?;
    Ok(())
}

/// Fail-fast validation before binding ports or spawning workers.
pub fn validate_config(cfg: &GatewayConfig) -> Result<(), ConfigError> {
    if cfg.node_id.trim().is_empty() {
        return Err(ConfigError::Validation("node_id must be non-empty".into()));
    }
    require_socket_addr("listen_addr", &cfg.listen_addr)?;
    if let Some(admin) = &cfg.admin_listen_addr {
        require_socket_addr("admin_listen_addr", admin)?;
    }
    if let Some(peer) = &cfg.peer_sync_listen_addr {
        require_socket_addr("peer_sync_listen_addr", peer)?;
    }
    if cfg.api_keys.is_empty() || cfg.api_keys.iter().any(|k| k.trim().is_empty()) {
        return Err(ConfigError::Validation(
            "api_keys must contain at least one non-empty API key".into(),
        ));
    }

    parse_prefill_strategy(&cfg.routing.default_prefill_strategy)?;
    parse_decode_strategy(&cfg.routing.default_decode_strategy)?;

    if cfg.routing.sample_size == 0 || cfg.routing.metrics_stale_ms == 0 {
        return Err(ConfigError::Validation(
            "routing.sample_size and metrics_stale_ms must be > 0".into(),
        ));
    }
    if cfg.execution.max_request_body_bytes == 0
        || cfg.execution.text_cpu_threads == 0
        || cfg.execution.text_max_queued_jobs == 0
        || cfg.execution.max_images_per_request == 0
        || cfg.execution.image_fetch_max_concurrency == 0
        || cfg.execution.image_fetch_timeout_ms == 0
        || cfg.execution.max_image_bytes == 0
        || cfg.execution.max_total_image_bytes == 0
    {
        return Err(ConfigError::Validation(
            "execution limits, concurrency, timeouts, and image caps must be > 0".into(),
        ));
    }
    if cfg.workers.poll_interval_ms == 0
        || cfg.workers.poll_timeout_ms == 0
        || cfg.workers.poll_max_concurrency == 0
        || cfg.workers.gc_interval_ms == 0
    {
        return Err(ConfigError::Validation(
            "workers poll/gc intervals and concurrency must be > 0".into(),
        ));
    }

    match &cfg.topology {
        TopologyModeConfig::Static(st) => {
            if st.routes.is_empty() {
                return Err(ConfigError::Validation(
                    "static topology requires at least one route".into(),
                ));
            }
            // Validate variant references immediately so broken static routes fail fast.
            let _ = st.into_full_topology()?;
        }
        TopologyModeConfig::Etcd(etcd) => {
            if etcd.endpoints.is_empty() {
                return Err(ConfigError::Validation(
                    "etcd.endpoints must contain at least one endpoint".into(),
                ));
            }
            if !etcd.key_prefix.starts_with('/') {
                return Err(ConfigError::Validation(
                    "etcd.key_prefix must start with '/'".into(),
                ));
            }
            if etcd.lease_ttl_secs < 3 {
                return Err(ConfigError::Validation(
                    "etcd.lease_ttl_secs must be >= 3".into(),
                ));
            }
        }
    }

    Ok(())
}
