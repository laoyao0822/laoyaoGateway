pub mod validate;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::control::admission::{AdmissionConfig, QuotaConfig};
use crate::control::resilience::{ResilienceConfig, RetryBudgetConfig};
use crate::control::routing::RoutingConfig;
use crate::control::strategy::{DecodeStrategyKind, PrefillStrategyKind, StrategyConfig};
use crate::control::ControlConfig;
use crate::execution::ingress::{
    default_session_headers, IngressConfig, DEFAULT_MAX_REQUEST_BODY_BYTES,
};
use crate::execution::pipeline::{PipelineConfig, TextRunnerConfig};
use crate::execution::transport::TransportConfig;
use crate::protocol::internal::ModelVariant;
use crate::state::{
    AssetSpec, CircuitConfig, FullTopology, InstanceRole, InstanceSpec, InstanceStatus,
    LogicalModelSpec, PeerGateway, StateConfig,
};

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to parse TOML config: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("invalid configuration: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GatewayConfig {
    pub node_id: String,
    pub listen_addr: String,
    /// Optional internal-only HTTP bind address for `/health`, `/ready`, and `/metrics`.
    /// When omitted, `/metrics` is served on `listen_addr` without API key auth.
    #[serde(default)]
    pub admin_listen_addr: Option<String>,
    /// Optional internal gRPC bind address for `PeerSyncService` (multi-gateway sync).
    #[serde(default)]
    pub peer_sync_listen_addr: Option<String>,
    /// Address advertised to peer gateways in etcd; defaults to `peer_sync_listen_addr`.
    #[serde(default)]
    pub peer_sync_advertise_addr: Option<String>,
    pub api_keys: Vec<String>,
    pub topology: TopologyModeConfig,
    #[serde(default)]
    pub limits: LimitsConfig,
    #[serde(default)]
    pub routing: RoutingTuningConfig,
    #[serde(default)]
    pub execution: ExecutionTuningConfig,
    #[serde(default)]
    pub workers: WorkersTuningConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum TopologyModeConfig {
    Static(StaticTopologyConfig),
    Etcd(EtcdDiscoveryConfig),
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StaticTopologyConfig {
    pub routes: Vec<StaticRouteConfig>,
    pub instances: Vec<StaticInstanceConfig>,
    #[serde(default)]
    pub peers: Vec<PeerGateway>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StaticVariantConfig {
    pub model_id: String,
    pub weight_version: String,
    pub kv_compat_id: String,
    #[serde(default = "default_weight")]
    pub weight: u32,
    pub model_dir: PathBuf,
    #[serde(default)]
    pub asset_revision: u64,
    #[serde(default)]
    pub max_model_len: Option<usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StaticRouteConfig {
    pub logical_model: String,
    pub default_weight_version: String,
    #[serde(default = "default_true")]
    pub allow_explicit_version: bool,
    #[serde(default)]
    pub created: u64,
    pub variants: Vec<StaticVariantConfig>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StaticInstanceConfig {
    pub instance_id: String,
    pub grpc_addr: String,
    #[serde(default)]
    pub metrics_addr: Option<String>,
    #[serde(default)]
    pub transfer_addr: Option<String>,
    #[serde(default)]
    pub node_id: Option<String>,
    pub role: InstanceRole,
    pub model_id: String,
    pub weight_version: String,
    pub kv_compat_id: String,
    #[serde(default = "default_serving")]
    pub status: InstanceStatus,
    #[serde(default = "default_weight")]
    pub weight: u32,
    #[serde(default = "default_kv_page_size")]
    pub kv_page_size: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EtcdDiscoveryConfig {
    pub endpoints: Vec<String>,
    #[serde(default = "default_etcd_prefix")]
    pub key_prefix: String,
    #[serde(default = "default_lease_ttl_secs")]
    pub lease_ttl_secs: i64,
    #[serde(default = "default_etcd_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct LimitsConfig {
    pub cluster_max_global_inflight: usize,
    pub default_cluster_model_inflight: usize,
    pub default_cluster_variant_inflight: usize,
    pub min_local_inflight: usize,
    pub model_overrides: HashMap<String, usize>,
    pub default_max_new_tokens: u64,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            cluster_max_global_inflight: 4096,
            default_cluster_model_inflight: 0,
            default_cluster_variant_inflight: 0,
            min_local_inflight: 1,
            model_overrides: HashMap::new(),
            default_max_new_tokens: 1024,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct RoutingTuningConfig {
    pub metrics_stale_ms: u64,
    pub sample_size: usize,
    pub default_prefill_strategy: String,
    pub default_decode_strategy: String,
    pub circuit_failure_threshold: u32,
    pub circuit_open_duration_ms: u64,
    pub retry_budget_enabled: bool,
    pub retry_budget_max_ratio_pct: u32,
    pub retry_budget_min_per_window: u32,
}

impl Default for RoutingTuningConfig {
    fn default() -> Self {
        Self {
            metrics_stale_ms: 5_000,
            sample_size: 2,
            default_prefill_strategy: "composite".into(),
            default_decode_strategy: "kv_latency_p2c".into(),
            circuit_failure_threshold: 3,
            circuit_open_duration_ms: 15_000,
            retry_budget_enabled: true,
            retry_budget_max_ratio_pct: 20,
            retry_budget_min_per_window: 5,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct ExecutionTuningConfig {
    pub max_request_body_bytes: usize,
    pub session_headers: Vec<String>,
    pub session_fallback_to_user: bool,
    pub text_cpu_threads: usize,
    pub text_max_queued_jobs: usize,
    pub max_images_per_request: usize,
    pub image_fetch_max_concurrency: usize,
    pub image_fetch_timeout_ms: u64,
    pub max_image_bytes: usize,
    pub max_total_image_bytes: usize,
    pub max_pre_first_token_retries: usize,
    pub event_channel_capacity: usize,
    pub slow_client_write_timeout_ms: u64,
    pub grpc_connect_timeout_ms: u64,
    pub grpc_keepalive_interval_ms: u64,
    pub grpc_keepalive_timeout_ms: u64,
}

impl Default for ExecutionTuningConfig {
    fn default() -> Self {
        Self {
            max_request_body_bytes: DEFAULT_MAX_REQUEST_BODY_BYTES,
            session_headers: default_session_headers(),
            session_fallback_to_user: true,
            text_cpu_threads: 4,
            text_max_queued_jobs: 256,
            max_images_per_request: 600,
            image_fetch_max_concurrency: 16,
            image_fetch_timeout_ms: 15_000,
            max_image_bytes: 20 * 1024 * 1024,
            max_total_image_bytes: 256 * 1024 * 1024,
            max_pre_first_token_retries: 2,
            event_channel_capacity: 64,
            slow_client_write_timeout_ms: 30_000,
            grpc_connect_timeout_ms: 3_000,
            grpc_keepalive_interval_ms: 10_000,
            grpc_keepalive_timeout_ms: 5_000,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct WorkersTuningConfig {
    pub poll_interval_ms: u64,
    pub poll_timeout_ms: u64,
    pub poll_max_concurrency: usize,
    pub poll_unhealthy_threshold: u32,
    pub peer_sync_flush_interval_ms: u64,
    pub peer_sync_max_batch_records: usize,
    pub peer_sync_bootstrap_timeout_ms: u64,
    pub peer_sync_snapshot_chunk_size: usize,
    pub gc_interval_ms: u64,
    pub graceful_shutdown_timeout_ms: u64,
}

impl Default for WorkersTuningConfig {
    fn default() -> Self {
        Self {
            poll_interval_ms: 250,
            poll_timeout_ms: 200,
            poll_max_concurrency: 64,
            poll_unhealthy_threshold: 3,
            peer_sync_flush_interval_ms: 15,
            peer_sync_max_batch_records: 512,
            peer_sync_bootstrap_timeout_ms: 500,
            peer_sync_snapshot_chunk_size: 256,
            gc_interval_ms: 15_000,
            graceful_shutdown_timeout_ms: 30_000,
        }
    }
}

impl StaticTopologyConfig {
    pub fn into_full_topology(&self) -> Result<FullTopology, ConfigError> {
        let mut routes = Vec::with_capacity(self.routes.len());
        for r in &self.routes {
            let mut weighted_variants = Vec::with_capacity(r.variants.len());
            let mut variant_assets = Vec::with_capacity(r.variants.len());
            let mut default_variant = None;

            for v in &r.variants {
                let mv = ModelVariant {
                    model_id: v.model_id.clone(),
                    weight_version: v.weight_version.clone(),
                    kv_compat_id: v.kv_compat_id.clone(),
                };
                if v.weight_version == r.default_weight_version {
                    default_variant = Some(mv.clone());
                }
                weighted_variants.push((mv.clone(), v.weight));
                let mut spec = AssetSpec::new(v.model_dir.clone());
                spec.asset_revision = v.asset_revision;
                spec.overrides.max_context_tokens = v.max_model_len;
                variant_assets.push((mv, spec));
            }

            let default_variant = default_variant.ok_or_else(|| {
                ConfigError::Validation(format!(
                    "route '{}' default_weight_version '{}' not found in variants",
                    r.logical_model, r.default_weight_version
                ))
            })?;

            routes.push(LogicalModelSpec {
                logical_model: r.logical_model.clone(),
                default_variant,
                weighted_variants,
                allow_explicit_version: r.allow_explicit_version,
                variant_assets,
                created: r.created,
            });
        }

        let instances = self
            .instances
            .iter()
            .map(|i| InstanceSpec {
                instance_id: i.instance_id.clone(),
                grpc_addr: i.grpc_addr.clone(),
                metrics_addr: i.metrics_addr.clone(),
                transfer_addr: i.transfer_addr.clone(),
                node_id: i.node_id.clone(),
                role: i.role,
                variant: ModelVariant {
                    model_id: i.model_id.clone(),
                    weight_version: i.weight_version.clone(),
                    kv_compat_id: i.kv_compat_id.clone(),
                },
                status: i.status,
                weight: i.weight,
                kv_page_size: i.kv_page_size,
            })
            .collect();

        Ok(FullTopology {
            routes,
            instances,
            peers: self.peers.clone(),
        })
    }
}

impl GatewayConfig {
    pub fn from_toml_str(raw: &str) -> Result<Self, ConfigError> {
        let mut cfg: Self = toml::from_str(raw)?;
        cfg.apply_env_overrides();
        validate::validate_config(&cfg)?;
        Ok(cfg)
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&raw)
    }

    fn apply_env_overrides(&mut self) {
        if let Ok(v) = std::env::var("LAOYAO_GATEWAY_NODE_ID") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                self.node_id = trimmed.to_string();
            }
        }
        if let Ok(v) = std::env::var("LAOYAO_GATEWAY_API_KEYS") {
            let keys: Vec<String> = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
            if !keys.is_empty() {
                self.api_keys = keys;
            }
        }
    }

    pub fn effective_peer_advertise_addr(&self) -> Option<String> {
        self.peer_sync_advertise_addr
            .clone()
            .or_else(|| self.peer_sync_listen_addr.clone())
    }

    pub fn to_state_config(&self) -> StateConfig {
        let mut cfg = StateConfig::default();
        cfg.pool_thresholds.metrics_stale_ms = self.routing.metrics_stale_ms;
        cfg.sync.snapshot_chunk_records = self.workers.peer_sync_snapshot_chunk_size.max(1);
        cfg
    }

    pub fn to_control_config(&self) -> Result<ControlConfig, ConfigError> {
        let default_prefill = parse_prefill_strategy(&self.routing.default_prefill_strategy)?;
        let default_decode = parse_decode_strategy(&self.routing.default_decode_strategy)?;

        Ok(ControlConfig {
            admission: AdmissionConfig {
                quota: QuotaConfig {
                    cluster_max_global_inflight: self.limits.cluster_max_global_inflight,
                    default_cluster_model_inflight: self.limits.default_cluster_model_inflight,
                    default_cluster_variant_inflight: self.limits.default_cluster_variant_inflight,
                    min_local_inflight: self.limits.min_local_inflight,
                    model_overrides: self.limits.model_overrides.clone(),
                    variant_overrides: HashMap::new(),
                },
            },
            routing: RoutingConfig {
                metrics_stale_ms: self.routing.metrics_stale_ms,
                sample_size: self.routing.sample_size,
                ..Default::default()
            },
            strategy: StrategyConfig {
                default_prefill,
                default_decode,
                ..Default::default()
            },
            resilience: ResilienceConfig {
                circuit: CircuitConfig {
                    failure_threshold: self.routing.circuit_failure_threshold,
                    open_duration_ms: self.routing.circuit_open_duration_ms,
                },
                retry_budget: RetryBudgetConfig {
                    enabled: self.routing.retry_budget_enabled,
                    max_retry_ratio_pct: self.routing.retry_budget_max_ratio_pct,
                    min_retries_per_window: self.routing.retry_budget_min_per_window,
                    ..Default::default()
                },
            },
        })
    }

    pub fn to_pipeline_config(&self) -> PipelineConfig {
        PipelineConfig {
            node_id: self.node_id.clone(),
            max_retries: self.execution.max_pre_first_token_retries,
            event_channel_capacity: self.execution.event_channel_capacity,
            client_write_timeout: Duration::from_millis(
                self.execution.slow_client_write_timeout_ms,
            ),
            ..Default::default()
        }
    }

    pub fn to_text_runner_config(&self) -> TextRunnerConfig {
        TextRunnerConfig {
            num_threads: self.execution.text_cpu_threads,
            max_queue_depth: self.execution.text_max_queued_jobs,
            max_images_per_request: self.execution.max_images_per_request,
            image_fetch_max_concurrency: self.execution.image_fetch_max_concurrency,
            image_fetch_timeout: Duration::from_millis(self.execution.image_fetch_timeout_ms),
            max_image_bytes: self.execution.max_image_bytes,
            max_total_image_bytes: self.execution.max_total_image_bytes,
        }
    }

    pub fn to_transport_config(&self) -> TransportConfig {
        TransportConfig {
            connect_timeout: Duration::from_millis(self.execution.grpc_connect_timeout_ms),
            keep_alive_interval: Duration::from_millis(self.execution.grpc_keepalive_interval_ms),
            keep_alive_timeout: Duration::from_millis(self.execution.grpc_keepalive_timeout_ms),
            ..Default::default()
        }
    }

    pub fn to_ingress_config(&self) -> IngressConfig {
        IngressConfig {
            default_max_new_tokens: self.limits.default_max_new_tokens,
            max_request_body_bytes: self.execution.max_request_body_bytes,
            session_headers: self.execution.session_headers.clone(),
            session_fallback_to_user: self.execution.session_fallback_to_user,
        }
    }
}

pub(crate) fn parse_prefill_strategy(s: &str) -> Result<PrefillStrategyKind, ConfigError> {
    match s {
        "composite" => Ok(PrefillStrategyKind::Composite),
        "prefix_only" => Ok(PrefillStrategyKind::PrefixOnly),
        "p2c" => Ok(PrefillStrategyKind::P2c),
        other => Err(ConfigError::Validation(format!(
            "unknown default_prefill_strategy '{other}' (expected composite|prefix_only|p2c)"
        ))),
    }
}

pub(crate) fn parse_decode_strategy(s: &str) -> Result<DecodeStrategyKind, ConfigError> {
    match s {
        "kv_latency_p2c" => Ok(DecodeStrategyKind::KvLatencyP2c),
        "p2c" => Ok(DecodeStrategyKind::P2c),
        other => Err(ConfigError::Validation(format!(
            "unknown default_decode_strategy '{other}' (expected kv_latency_p2c|p2c)"
        ))),
    }
}

fn default_true() -> bool {
    true
}
fn default_weight() -> u32 {
    100
}
fn default_kv_page_size() -> usize {
    64
}
fn default_serving() -> InstanceStatus {
    InstanceStatus::Serving
}
fn default_etcd_prefix() -> String {
    "/laoyao".into()
}
fn default_lease_ttl_secs() -> i64 {
    10
}
fn default_etcd_connect_timeout_ms() -> u64 {
    3_000
}
