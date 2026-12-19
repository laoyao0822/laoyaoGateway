use std::pin::Pin;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use laoyao_gateway::control::admission::{AdmissionConfig, QuotaConfig};
use laoyao_gateway::control::resilience::{ResilienceConfig, RetryBudgetConfig};
use laoyao_gateway::control::routing::RoutingConfig;
use laoyao_gateway::control::strategy::{
    DecodeKvConfig, PrefillStrategyKind, PrefixStrategyConfig, SessionStrategyConfig,
};
use laoyao_gateway::control::{
    ControlConfig, ControlPlane, GatewayControlPlane, InstanceOutcome, ModelAssets, RetryDecision,
};
use laoyao_gateway::execution::pipeline::{
    PipelineConfig, PipelineOrchestrator, TextRunner, TextRunnerConfig,
};
use laoyao_gateway::execution::transport::{GrpcInferClient, TransportConfig};
use laoyao_gateway::protocol::internal::{
    CacheTtlTier, ChatMessage, GatewayError, InferenceRequest, ModelVariant, RemoteKvHint,
    RequestInput, SamplingParams, StreamEvent, TokenId,
};
use laoyao_gateway::state::{
    AssetLoaderFn, AssetSpec, CircuitConfig, CircuitState, FullTopology, GatewayState,
    InstanceRole, InstanceSpec, InstanceStatus, LogicalModelSpec, ModelAssetStore, PeerGateway,
    PeerLifecycle, PrefixConfig, RemoteMetrics, SessionConfig, StateClock, StateConfig,
    TopologyEvent,
};
use laoyao_proto::infer::v1 as wire;
use laoyao_proto::infer::v1::request_service_server::{RequestService, RequestServiceServer};
use laoyao_text::{ByteMockTokenizer, KimiK3Template, ModelTextAssets, ParserKind, TokenizerKind};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tokio_stream::Stream;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status, Streaming};

fn dummy_assets() -> Arc<ModelAssets> {
    let text = ModelTextAssets {
        model_type: "kimi_k31".into(),
        tokenizer_kind: TokenizerKind::Tiktoken,
        tokenizer: Arc::new(ByteMockTokenizer::new()),
        template: Arc::new(KimiK3Template),
        parser_kind: ParserKind::Plain,
        eos_token_ids: vec![0],
        max_context_tokens: 32_768,
        thinking_enabled: false,
        vision: None,
    };
    Arc::new(ModelAssets::new(Arc::new(text)))
}

fn stub_asset_store() -> ModelAssetStore {
    let assets = dummy_assets();
    let loader: AssetLoaderFn = Arc::new(move |_spec: &AssetSpec| Ok(assets.clone()));
    ModelAssetStore::with_loader(loader)
}

fn make_variant(model: &str, ver: &str) -> ModelVariant {
    ModelVariant {
        model_id: model.into(),
        weight_version: ver.into(),
        kv_compat_id: format!("kv-{ver}"),
    }
}

fn make_spec(
    id: &str,
    addr: &str,
    transfer_addr: Option<&str>,
    role: InstanceRole,
    variant: ModelVariant,
) -> InstanceSpec {
    InstanceSpec {
        instance_id: id.into(),
        grpc_addr: addr.into(),
        metrics_addr: Some(format!("http://{addr}/load")),
        transfer_addr: transfer_addr.map(Into::into),
        node_id: None,
        role,
        variant,
        status: InstanceStatus::Serving,
        weight: 100,
        kv_page_size: 64,
    }
}

fn make_asset_map(variants: &[ModelVariant]) -> Vec<(ModelVariant, AssetSpec)> {
    variants
        .iter()
        .map(|v| (v.clone(), AssetSpec::new(format!("/models/{}", v.model_id))))
        .collect()
}

fn make_state(clock: StateClock) -> Arc<GatewayState> {
    let mut cfg = StateConfig::default();
    cfg.session = SessionConfig {
        ttl_ms: 60_000,
        migration_cooldown_ms: 10_000,
        max_entries: 1024,
        outbound_queue_capacity: 256,
    };
    cfg.prefix = PrefixConfig {
        dense_block_size: 64,
        dense_max_blocks: 16,
        sparse_block_size: 256,
        sparse_max_blocks: 8,
        ..Default::default()
    };
    Arc::new(GatewayState::with_components(
        "gw-1",
        100,
        cfg,
        clock,
        stub_asset_store(),
    ))
}

#[tokio::test]
async fn admission_lifecycle_dynamic_quota_and_tokenize_bypass() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 100)],
                    allow_explicit_version: true,
                    variant_assets: make_asset_map(&[v1.clone()]),
                    created: 1,
                }],
                instances: vec![make_spec(
                    "h1",
                    "127.0.0.1:50051",
                    None,
                    InstanceRole::Hybrid,
                    v1.clone(),
                )],
                // 3 Ready gateways -> cluster limits split by 3 (ceil).
                peers: vec![
                    PeerGateway {
                        node_id: "gw-1".into(),
                        sync_grpc_addr: "10.0.0.1:6000".into(),
                        lifecycle: PeerLifecycle::Ready,
                        started_at_ms: 1,
                    },
                    PeerGateway {
                        node_id: "gw-2".into(),
                        sync_grpc_addr: "10.0.0.2:6000".into(),
                        lifecycle: PeerLifecycle::Ready,
                        started_at_ms: 2,
                    },
                    PeerGateway {
                        node_id: "gw-3".into(),
                        sync_grpc_addr: "10.0.0.3:6000".into(),
                        lifecycle: PeerLifecycle::Ready,
                        started_at_ms: 3,
                    },
                ],
            },
        )
        .await;

    let mut quota = QuotaConfig::default();
    quota.cluster_max_global_inflight = 6; // local limit = 6 / 3 = 2
    quota.model_overrides.insert("kimi".into(), 4); // local limit = ceil(4 / 3) = 2
    let control = GatewayControlPlane::new(
        state.clone(),
        ControlConfig {
            admission: AdmissionConfig { quota },
            ..Default::default()
        },
    );

    // Starting -> rejected with 503.
    assert!(!control.is_ready());
    let err = control
        .admit_and_resolve_variant("kimi", None, None)
        .await
        .err()
        .unwrap();
    assert!(matches!(err, GatewayError::ServiceUnavailable(_)));

    // Ready -> 2 permits succeed, 3rd returns 429, while /v1/tokenize still succeeds.
    state.set_ready();
    assert!(control.is_ready());
    let p1 = control
        .admit_and_resolve_variant("kimi", None, None)
        .await
        .unwrap();
    let p2 = control
        .admit_and_resolve_variant("kimi", None, None)
        .await
        .unwrap();
    let err = control
        .admit_and_resolve_variant("kimi", None, None)
        .await
        .err()
        .unwrap();
    assert!(matches!(err, GatewayError::RateLimited(_)));

    let (tok_v, _assets) = control
        .resolve_assets_for_tokenize("kimi", None)
        .await
        .unwrap();
    assert_eq!(tok_v, v1);

    // Dropping one permit immediately restores admission capacity.
    drop(p1);
    let _p3 = control
        .admit_and_resolve_variant("kimi", None, None)
        .await
        .unwrap();
    drop(p2);

    // Draining -> is_ready() flips false and new requests fail fast with 503.
    state.start_draining();
    assert!(!control.is_ready());
    let err = control
        .admit_and_resolve_variant("kimi", None, None)
        .await
        .err()
        .unwrap();
    assert!(matches!(err, GatewayError::ServiceUnavailable(_)));
}

#[tokio::test]
async fn version_explicit_fail_fast_session_pinning_and_model_catalog() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");
    let v2 = make_variant("kimi", "v2");
    let broken_v = make_variant("broken-pd", "v1");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![
                    LogicalModelSpec {
                        logical_model: "kimi".into(),
                        default_variant: v1.clone(),
                        // v2 is dark-launched (weight 0) but accessible via explicit header.
                        weighted_variants: vec![(v1.clone(), 100), (v2.clone(), 0)],
                        allow_explicit_version: true,
                        variant_assets: make_asset_map(&[v1.clone(), v2.clone()]),
                        created: 100,
                    },
                    LogicalModelSpec {
                        logical_model: "locked".into(),
                        default_variant: v1.clone(),
                        weighted_variants: vec![(v1.clone(), 100)],
                        allow_explicit_version: false,
                        variant_assets: make_asset_map(&[v1.clone()]),
                        created: 200,
                    },
                    // Disaggregated pool with Prefill only (no Decode) -> unservable!
                    LogicalModelSpec {
                        logical_model: "broken-pd".into(),
                        default_variant: broken_v.clone(),
                        weighted_variants: vec![(broken_v.clone(), 100)],
                        allow_explicit_version: true,
                        variant_assets: make_asset_map(&[broken_v.clone()]),
                        created: 300,
                    },
                ],
                instances: vec![
                    make_spec("h-v1", "127.0.0.1:50051", None, InstanceRole::Hybrid, v1.clone()),
                    make_spec("h-v2", "127.0.0.1:50052", None, InstanceRole::Hybrid, v2.clone()),
                    make_spec(
                        "p-only",
                        "127.0.0.1:50053",
                        None,
                        InstanceRole::Prefill,
                        broken_v.clone(),
                    ),
                ],
                peers: vec![],
            },
        )
        .await;
    state.set_ready();

    let control = GatewayControlPlane::new(state.clone(), ControlConfig::default());

    // /v1/models excludes broken-pd (missing Decode pool).
    let ids: Vec<String> = control
        .list_available_models()
        .into_iter()
        .map(|m| m.id)
        .collect();
    assert_eq!(ids, vec!["kimi", "locked"]);

    // Explicit v2 succeeds despite weight 0; nonexistent version fails fast (404, no fallback).
    let adm = control
        .admit_and_resolve_variant("kimi", Some("v2"), None)
        .await
        .unwrap();
    assert_eq!(adm.variant, v2);
    assert!(matches!(
        control.admit_and_resolve_variant("kimi", Some("v999"), None).await,
        Err(GatewayError::ModelNotFound(_))
    ));
    // Forbidden explicit version fails fast with 400.
    assert!(matches!(
        control.admit_and_resolve_variant("locked", Some("v1"), None).await,
        Err(GatewayError::InvalidRequest(_))
    ));

    // Session pinned to v2 stays pinned across turns even while canary weight is 100% v1.
    state.affinity.sessions.bind_local(
        "kimi",
        "sess-canary",
        v2.clone(),
        "h-v2".into(),
        clock.now(),
    );
    for _ in 0..10 {
        let adm = control
            .admit_and_resolve_variant("kimi", None, Some("sess-canary"))
            .await
            .unwrap();
        assert_eq!(adm.variant, v2);
    }

    // Once v2 loses its serving instance, session naturally re-routes to v1 (and explicit v2 fails fast with 503).
    state
        .apply_topology_events(2, vec![TopologyEvent::DeleteInstance("h-v2".into())])
        .await;
    assert!(matches!(
        control.admit_and_resolve_variant("kimi", Some("v2"), None).await,
        Err(GatewayError::ServiceUnavailable(_))
    ));
    let adm = control
        .admit_and_resolve_variant("kimi", None, Some("sess-canary"))
        .await
        .unwrap();
    assert_eq!(adm.variant, v1);
}

#[tokio::test]
async fn session_affinity_cooldown_hysteresis_migration_and_prefix_pull() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 100)],
                    allow_explicit_version: true,
                    variant_assets: make_asset_map(&[v1.clone()]),
                    created: 1,
                }],
                instances: vec![
                    make_spec(
                        "p1",
                        "10.0.0.1:50051",
                        Some("10.0.0.1:50060"),
                        InstanceRole::Hybrid,
                        v1.clone(),
                    ),
                    make_spec(
                        "p2",
                        "10.0.0.2:50051",
                        Some("10.0.0.2:50060"),
                        InstanceRole::Hybrid,
                        v1.clone(),
                    ),
                ],
                peers: vec![],
            },
        )
        .await;
    state.set_ready();

    let p1_rt = state.runtime.instances.get("p1").unwrap();
    let p2_rt = state.runtime.instances.get("p2").unwrap();
    // Initially p1 is lighter than p2 -> turn 1 lands on p1.
    p1_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 1,
            kv_cache_usage_bps: 1_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    p2_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 5,
            kv_cache_usage_bps: 3_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();

    let mut cfg = ControlConfig::default();
    cfg.strategy.session = SessionStrategyConfig {
        migrate_hbm_bps: 8_800,
        hard_reject_hbm_bps: 9_600,
        hysteresis_margin: 250,
        ..Default::default()
    };
    let control = GatewayControlPlane::new(state.clone(), cfg);

    // Turn 1: initial placement on p1 (no pull hint).
    let s1 = control
        .select_prefill("kimi", &v1, Some("s-1"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(s1.instance_id, "p1");
    assert!(s1.remote_kv_hint.is_none());
    drop(s1);
    let _ = state.sync.seal_next_batch(64); // clear initial bind delta

    // Turn 2: p1 mildly busy (below threshold), p2 idle -> stays on p1, no redundant sync delta.
    p1_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 2,
            kv_cache_usage_bps: 2_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    p2_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 0,
            kv_cache_usage_bps: 500,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let s2 = control
        .select_prefill("kimi", &v1, Some("s-1"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(s2.instance_id, "p1");
    assert!(s2.remote_kv_hint.is_none());
    assert!(state.sync.seal_next_batch(64).is_none());
    drop(s2);

    // Turn 3: p1 spikes to 90% HBM + 10 reqs while p2 is idle -> migrates to p2 with MODE_PREFIX_PULL(p1)!
    p1_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 10,
            kv_cache_usage_bps: 9_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let s3 = control
        .select_prefill("kimi", &v1, Some("s-1"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(s3.instance_id, "p2");
    assert_eq!(
        s3.remote_kv_hint,
        Some(RemoteKvHint::prefix_pull("10.0.0.1:50060"))
    );
    assert!(state.sync.seal_next_batch(64).is_some());
    drop(s3);

    // Turn 4 (inside 10s cooldown): p2 spikes to 90% HBM (< 96% emergency) while p1 recovers -> stays on p2!
    clock.advance_ms(2_000);
    p1_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 0,
            kv_cache_usage_bps: 500,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    p2_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 10,
            kv_cache_usage_bps: 9_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let s4 = control
        .select_prefill("kimi", &v1, Some("s-1"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(s4.instance_id, "p2", "cooldown prevents ping-pong oscillation");
    drop(s4);

    // Turn 5 (still inside cooldown, but p2 hits 97% emergency HBM OOM) -> bypasses cooldown & migrates back to p1!
    p2_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 12,
            kv_cache_usage_bps: 9_700,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let s5 = control
        .select_prefill("kimi", &v1, Some("s-1"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(s5.instance_id, "p1", "emergency HBM bypasses cooldown");
    assert_eq!(
        s5.remote_kv_hint,
        Some(RemoteKvHint::prefix_pull("10.0.0.2:50060"))
    );
    drop(s5);

    // Turn 6 (after cooldown expires, both p1 and p2 equally hot -> hysteresis margin prevents churn).
    clock.advance_ms(12_000);
    p1_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 10,
            kv_cache_usage_bps: 9_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    p2_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 9,
            kv_cache_usage_bps: 8_900,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let s6 = control
        .select_prefill("kimi", &v1, Some("s-1"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(s6.instance_id, "p1", "hysteresis margin prevents churn when whole pool is busy");
    drop(s6);

    // Turn 7: p2 is idle but recovering (expired Open circuit) -> overloaded p1 must NOT migrate onto suspect p2!
    let c_cfg = CircuitConfig {
        failure_threshold: 1,
        open_duration_ms: 1_000,
    };
    p2_rt.record_retryable_failure(clock.mono_now_ms(), &c_cfg);
    clock.advance_ms(1_500);
    p2_rt.apply_remote_metrics(RemoteMetrics::default(), clock.mono_now_ms());
    state.refresh_pool_views();
    let s7 = control
        .select_prefill("kimi", &v1, Some("s-1"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(
        s7.instance_id, "p1",
        "live session must not migrate onto a recovering Open/HalfOpen node"
    );
}

#[tokio::test]
async fn prefix_aware_balances_cache_bonus_against_overload_and_supports_model_override() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![
                    LogicalModelSpec {
                        logical_model: "kimi".into(),
                        default_variant: v1.clone(),
                        weighted_variants: vec![(v1.clone(), 100)],
                        allow_explicit_version: true,
                        variant_assets: make_asset_map(&[v1.clone()]),
                        created: 1,
                    },
                    LogicalModelSpec {
                        logical_model: "kimi-p2c".into(),
                        default_variant: v1.clone(),
                        weighted_variants: vec![(v1.clone(), 100)],
                        allow_explicit_version: true,
                        variant_assets: make_asset_map(&[v1.clone()]),
                        created: 2,
                    },
                ],
                instances: vec![
                    make_spec("p1", "10.0.0.1:50051", None, InstanceRole::Hybrid, v1.clone()),
                    make_spec("p2", "10.0.0.2:50051", None, InstanceRole::Hybrid, v1.clone()),
                ],
                peers: vec![],
            },
        )
        .await;
    state.set_ready();

    let p1_rt = state.runtime.instances.get("p1").unwrap();
    let p2_rt = state.runtime.instances.get("p2").unwrap();
    p1_rt.apply_remote_metrics(RemoteMetrics::default(), clock.mono_now_ms());
    p2_rt.apply_remote_metrics(RemoteMetrics::default(), clock.mono_now_ms());
    state.refresh_pool_views();

    let mut cfg = ControlConfig::default();
    cfg.strategy.prefix = PrefixStrategyConfig {
        min_prefix_tokens: 64,
        bonus_unit_tokens: 64,
        bonus_per_unit: 100,
        max_prefix_bonus: 500,
        ..Default::default()
    };
    cfg.strategy
        .model_prefill_overrides
        .insert("kimi-p2c".into(), PrefillStrategyKind::P2c);
    let control = GatewayControlPlane::new(state.clone(), cfg);

    // Seed a 256-token shared system prefix onto p1 (4 * 64 -> bonus = 400).
    let prompt: Vec<TokenId> = (1..=256).collect();
    state
        .affinity
        .prefixes
        .record_local(&v1, &prompt, "p1", clock.now());

    // Case 1: p1 has 2 reqs (score ~200) vs p2 idle (score 0) -> p1 effective = 200 - 400 = 0 <= p2, wins!
    p1_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 2,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let sel = control
        .select_prefill("kimi", &v1, None, &prompt, &[], &[])
        .await
        .unwrap();
    assert_eq!(sel.instance_id, "p1", "prefix cache bonus wins over mild load");
    drop(sel);

    // Case 2: Model with P2c override ignores prefix bonus and picks idle p2!
    let sel_p2c = control
        .select_prefill("kimi-p2c", &v1, None, &prompt, &[], &[])
        .await
        .unwrap();
    assert_eq!(sel_p2c.instance_id, "p2", "per-model P2c override ignores prefix cache");
    drop(sel_p2c);

    // Case 3: p1 becomes heavily loaded (10 reqs -> score 1000, after max bonus 500 still 500 >> 0) -> moves to p2!
    p1_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 10,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let sel_hot = control
        .select_prefill("kimi", &v1, None, &prompt, &[], &[])
        .await
        .unwrap();
    assert_eq!(sel_hot.instance_id, "p2", "overloaded prefix hit yields to idle peer");
    drop(sel_hot);

    // Case 4: p1 is idle with prefix hit, but circuit is expired Open (recovering) -> healthy Closed p2 still wins!
    let c_cfg = CircuitConfig {
        failure_threshold: 1,
        open_duration_ms: 1_000,
    };
    p1_rt.record_retryable_failure(clock.mono_now_ms(), &c_cfg);
    clock.advance_ms(1_500);
    p1_rt.apply_remote_metrics(RemoteMetrics::default(), clock.mono_now_ms());
    p2_rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 1,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let sel_suspect = control
        .select_prefill("kimi", &v1, None, &prompt, &[], &[])
        .await
        .unwrap();
    assert_eq!(
        sel_suspect.instance_id, "p2",
        "prefix bonus must not elevate a recovering Open/HalfOpen node over healthy Closed node"
    );
}

#[tokio::test]
async fn decode_kv_enforces_variant_isolation_and_long_ctx_hbm_headroom() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");
    let v2 = make_variant("kimi", "v2");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 50), (v2.clone(), 50)],
                    allow_explicit_version: true,
                    variant_assets: make_asset_map(&[v1.clone(), v2.clone()]),
                    created: 1,
                }],
                instances: vec![
                    make_spec("p-v1", "10.0.0.1:50051", None, InstanceRole::Prefill, v1.clone()),
                    make_spec("d1-v1", "10.0.0.2:50051", None, InstanceRole::Decode, v1.clone()),
                    make_spec("d2-v1", "10.0.0.3:50051", None, InstanceRole::Decode, v1.clone()),
                    make_spec("p-v2", "10.0.0.4:50051", None, InstanceRole::Prefill, v2.clone()),
                    make_spec("d1-v2", "10.0.0.5:50051", None, InstanceRole::Decode, v2.clone()),
                ],
                peers: vec![],
            },
        )
        .await;
    state.set_ready();

    // d1-v1 has tight HBM (80%) with 0 reqs; d2-v1 has ample HBM (20%) with 1 req; d1-v2 is another variant.
    state.runtime.instances.get("d1-v1").unwrap().apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 0,
            kv_cache_usage_bps: 8_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.runtime.instances.get("d2-v1").unwrap().apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 1,
            kv_cache_usage_bps: 2_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    state.runtime.instances.get("d1-v2").unwrap().apply_remote_metrics(
        RemoteMetrics::default(),
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();

    let mut cfg = ControlConfig::default();
    cfg.strategy.decode_kv = DecodeKvConfig {
        sample_size: Some(2),
        long_ctx_tokens: 8_192,
        long_ctx_soft_hbm_bps: 7_500,
        long_ctx_hbm_penalty: 2_000,
    };
    let control = GatewayControlPlane::new(state.clone(), cfg);

    // Long context steers away from HBM-tight d1-v1 to d2-v1 and never leaks into v2's d1-v2!
    let sel = control.select_decode(&v1, 16_384, &[]).await.unwrap();
    assert_eq!(sel.instance_id, "d2-v1");
    drop(sel);

    // Excluding d2-v1 selects d1-v1 (still strictly within v1).
    let sel2 = control
        .select_decode(&v1, 16_384, &["d2-v1".into()])
        .await
        .unwrap();
    assert_eq!(sel2.instance_id, "d1-v1");
}

#[tokio::test]
async fn resilience_circuit_breaker_half_open_cancel_and_retry_budget() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 100)],
                    allow_explicit_version: true,
                    variant_assets: make_asset_map(&[v1.clone()]),
                    created: 1,
                }],
                instances: vec![
                    make_spec("p1", "10.0.0.1:50051", None, InstanceRole::Hybrid, v1.clone()),
                    make_spec("p2", "10.0.0.2:50051", None, InstanceRole::Hybrid, v1.clone()),
                ],
                peers: vec![],
            },
        )
        .await;
    state.set_ready();
    state.runtime.instances.get("p1").unwrap().apply_remote_metrics(RemoteMetrics::default(), clock.mono_now_ms());
    state.runtime.instances.get("p2").unwrap().apply_remote_metrics(RemoteMetrics::default(), clock.mono_now_ms());
    state.refresh_pool_views();

    let cfg = ControlConfig {
        resilience: ResilienceConfig {
            circuit: CircuitConfig {
                failure_threshold: 2,
                open_duration_ms: 5_000,
            },
            retry_budget: RetryBudgetConfig {
                enabled: true,
                window_ms: 10_000,
                max_retry_ratio_pct: 20,
                min_retries_per_window: 3,
            },
        },
        ..Default::default()
    };
    let control = GatewayControlPlane::new(state.clone(), cfg);

    // NonRetryableError must not trip breaker and returns Stop.
    assert_eq!(
        control.report_outcome("p1", InstanceOutcome::NonRetryableError),
        RetryDecision::Stop
    );
    assert_eq!(
        state.runtime.instances.get("p1").unwrap().circuit_state(),
        CircuitState::Closed
    );

    // 2 RetryableErrors trip p1 Open and consume 2 of 3 retry budget slots.
    assert_eq!(
        control.report_outcome("p1", InstanceOutcome::RetryableError),
        RetryDecision::Retry
    );
    assert_eq!(
        control.report_outcome("p1", InstanceOutcome::RetryableError),
        RetryDecision::Retry
    );
    assert_eq!(
        state.runtime.instances.get("p1").unwrap().circuit_state(),
        CircuitState::Open
    );

    // While p1 is Open, selection automatically skips p1 -> p2.
    let sel = control.select_prefill("kimi", &v1, None, &[], &[], &[]).await.unwrap();
    assert_eq!(sel.instance_id, "p2");
    drop(sel);

    // Advance past open_duration -> p1 enters HalfOpen fallback; exclude p2 to probe p1.
    clock.advance_ms(5_000);
    state.refresh_pool_views();
    let probe1 = control
        .select_prefill("kimi", &v1, None, &[], &[], &["p2".into()])
        .await
        .unwrap();
    assert_eq!(probe1.instance_id, "p1");
    assert_eq!(
        state.runtime.instances.get("p1").unwrap().circuit_state(),
        CircuitState::HalfOpen
    );
    // Concurrent request while probe1 in-flight must not claim HalfOpen twice.
    assert!(control
        .select_prefill("kimi", &v1, None, &[], &[], &["p2".into()])
        .await
        .is_err());

    // Client disconnects -> Cancelled releases probe token so a new probe can succeed and close circuit!
    assert_eq!(
        control.report_outcome("p1", InstanceOutcome::Cancelled),
        RetryDecision::Stop
    );
    drop(probe1);
    let probe2 = control
        .select_prefill("kimi", &v1, None, &[], &[], &["p2".into()])
        .await
        .unwrap();
    assert_eq!(probe2.instance_id, "p1");
    assert_eq!(
        control.report_outcome("p1", InstanceOutcome::Success),
        RetryDecision::Stop
    );
    assert_eq!(
        state.runtime.instances.get("p1").unwrap().circuit_state(),
        CircuitState::Closed
    );
    drop(probe2);

    // Retry budget storm guard: 3rd retry allowed, 4th blocked; draining always stops retries.
    assert_eq!(
        control.report_outcome("p2", InstanceOutcome::RetryableError),
        RetryDecision::Retry
    );
    assert_eq!(
        control.report_outcome("p2", InstanceOutcome::RetryableError),
        RetryDecision::Stop,
        "retry budget cap stops retry storm"
    );

    // Next window restores budget, then Draining immediately disables retries.
    clock.advance_ms(10_000);
    state.start_draining();
    assert_eq!(
        control.report_outcome("p2", InstanceOutcome::RetryableError),
        RetryDecision::Stop
    );
}

// --- Full-stack Execution + GatewayControlPlane + GatewayState + real gRPC P->D failover E2E ---

#[derive(Clone)]
enum MockMode {
    FailUnavailable,
    PrefillHandoff { source_addr: String, export_id: String, tokens: Vec<i32> },
    DecodeFinish { tokens: Vec<i32> },
}

struct MockInferServer {
    mode: MockMode,
    seen_submits: Arc<Mutex<Vec<wire::SubmitRequest>>>,
}

#[async_trait]
impl RequestService for MockInferServer {
    type RunStream = Pin<Box<dyn Stream<Item = Result<wire::RequestEvent, Status>> + Send + 'static>>;

    async fn run(
        &self,
        request: Request<Streaming<wire::RequestCommand>>,
    ) -> Result<Response<Self::RunStream>, Status> {
        let mut inbound = request.into_inner();
        let Some(Ok(first)) = inbound.message().await.transpose() else {
            return Err(Status::invalid_argument("missing submit"));
        };
        let Some(wire::request_command::Command::Submit(submit)) = first.command else {
            return Err(Status::invalid_argument("expected submit"));
        };
        self.seen_submits.lock().unwrap().push(submit.clone());

        let rid = submit.request_id;
        let (tx, rx) = mpsc::channel(4);
        match self.mode.clone() {
            MockMode::FailUnavailable => {
                return Err(Status::unavailable("prefill overloaded"));
            }
            MockMode::PrefillHandoff {
                source_addr,
                export_id,
                tokens,
            } => {
                tokio::spawn(async move {
                    let _ = tx
                        .send(Ok(wire::RequestEvent {
                            request_id: rid,
                            new_token_ids: tokens,
                            completion: Some(wire::request_event::Completion::HandoffComplete(
                                wire::HandoffComplete {
                                    source_address: source_addr,
                                    export_id,
                                },
                            )),
                            cache_usage: None,
                            token_logprobs: Vec::new(),
                        }))
                        .await;
                });
            }
            MockMode::DecodeFinish { tokens } => {
                tokio::spawn(async move {
                    let _ = tx
                        .send(Ok(wire::RequestEvent {
                            request_id: rid,
                            new_token_ids: tokens,
                            completion: Some(wire::request_event::Completion::FinishReason(
                                wire::FinishReason::FinishEos as i32,
                            )),
                            cache_usage: None,
                            token_logprobs: Vec::new(),
                        }))
                        .await;
                });
            }
        }
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

async fn spawn_mock_infer(mode: MockMode) -> (String, Arc<Mutex<Vec<wire::SubmitRequest>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let svc = MockInferServer {
        mode,
        seen_submits: seen.clone(),
    };
    tokio::spawn(async move {
        let _ = tonic::transport::Server::builder()
            .add_service(RequestServiceServer::new(svc))
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await;
    });
    (addr, seen)
}

#[tokio::test]
async fn full_stack_execution_control_state_pd_failover_e2e() {
    let (p_bad_addr, p_bad_seen) = spawn_mock_infer(MockMode::FailUnavailable).await;
    let (p_ok_addr, p_ok_seen) = spawn_mock_infer(MockMode::PrefillHandoff {
        source_addr: "10.9.0.1:50060".into(),
        export_id: "exp-full-1".into(),
        tokens: b"Hel".iter().map(|&b| b as i32).collect(),
    })
    .await;
    let (d_ok_addr, d_ok_seen) = spawn_mock_infer(MockMode::DecodeFinish {
        tokens: b"lo!".iter().map(|&b| b as i32).collect(),
    })
    .await;

    let clock = StateClock::system();
    let state = make_state(clock);
    let v1 = make_variant("kimi", "v1");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 100)],
                    allow_explicit_version: true,
                    variant_assets: make_asset_map(&[v1.clone()]),
                    created: 1,
                }],
                instances: vec![
                    make_spec("p-bad", &p_bad_addr, None, InstanceRole::Prefill, v1.clone()),
                    make_spec("p-ok", &p_ok_addr, None, InstanceRole::Prefill, v1.clone()),
                    make_spec("d-ok", &d_ok_addr, None, InstanceRole::Decode, v1.clone()),
                ],
                peers: vec![],
            },
        )
        .await;
    state.set_ready();

    // Bias initial metrics so p-bad is attempted first, then pre-first-token retry fails over to p-ok!
    let now = state.clock().mono_now_ms();
    state.runtime.instances.get("p-bad").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 0, ..Default::default() },
        now,
    );
    state.runtime.instances.get("p-ok").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 3, ..Default::default() },
        now,
    );
    state.runtime.instances.get("d-ok").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 0, ..Default::default() },
        now,
    );
    state.refresh_pool_views();

    let mut cfg = ControlConfig::default();
    cfg.resilience.circuit.failure_threshold = 1; // trip p-bad immediately on failure
    cfg.routing = RoutingConfig {
        sample_size: 2,
        ..Default::default()
    };
    let control = Arc::new(GatewayControlPlane::new(state.clone(), cfg));
    let client = Arc::new(GrpcInferClient::new(TransportConfig::default()));
    let pipeline = PipelineOrchestrator::new(
        control,
        client,
        Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap()),
        PipelineConfig::default(),
    );

    let mut started = pipeline
        .start_inference(
            InferenceRequest {
                logical_model: "kimi".into(),
                explicit_version: None,
                session_id: Some("sess-e2e".into()),
                cache_ttl_tier: CacheTtlTier::Ttl5m,
                input: RequestInput::Chat {
                    messages: vec![ChatMessage {
                        role: "user".into(),
                        content: Some("hi".into()),
                        reasoning_content: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    }],
                    tools: vec![],
                    add_generation_prompt: true,
                    thinking: None,
                    tool_choice: None,
                    response_format: None,
                },
                sampling: SamplingParams {
                    max_new_tokens: 16,
                    ..Default::default()
                },
                stream: true,
                include_usage: true,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    let mut text = String::new();
    while let Some(ev) = started.events.recv().await {
        if let StreamEvent::ContentDelta(s) = ev {
            text.push_str(&s);
        }
    }
    assert_eq!(text, "Hello!");

    // Verify p-bad was tried first and tripped Open, then p-ok succeeded and handed off to d-ok!
    assert_eq!(p_bad_seen.lock().unwrap().len(), 1);
    assert_eq!(p_ok_seen.lock().unwrap().len(), 1);
    assert_eq!(
        state.runtime.instances.get("p-bad").unwrap().circuit_state(),
        CircuitState::Open
    );

    let d_submits = d_ok_seen.lock().unwrap();
    assert_eq!(d_submits.len(), 1);
    let rk = d_submits[0].remote_kv.as_ref().expect("handoff remote_kv forwarded");
    assert_eq!(rk.source_address, "10.9.0.1:50060");
    assert_eq!(rk.export_id, "exp-full-1");
    assert_eq!(rk.mode, wire::remote_kv_hint::Mode::RequestHandoff as i32);

    // Zero permit / load guard leaks across all layers.
    assert_eq!(state.runtime.quotas.global_inflight(), 0);
    for id in ["p-bad", "p-ok", "d-ok"] {
        let lv = state.runtime.instances.get(id).unwrap().load_view(now, 5_000);
        assert_eq!(lv.local_inflight_reqs, 0, "{id} leaked LoadGuard");
    }
}

#[tokio::test]
async fn reverse_dp_and_pp_prefix_pull_hints_select_deepest_healthy_kv_holder() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 100)],
                    allow_explicit_version: true,
                    variant_assets: make_asset_map(&[v1.clone()]),
                    created: 1,
                }],
                instances: vec![
                    make_spec(
                        "p1",
                        "10.0.0.1:50051",
                        Some("10.0.0.1:50051"),
                        InstanceRole::Prefill,
                        v1.clone(),
                    ),
                    make_spec(
                        "p2",
                        "10.0.0.2:50051",
                        Some("10.0.0.2:50051"),
                        InstanceRole::Prefill,
                        v1.clone(),
                    ),
                    make_spec(
                        "d1",
                        "10.0.0.10:50051",
                        Some("10.0.0.10:50051"),
                        InstanceRole::Decode,
                        v1.clone(),
                    ),
                ],
                peers: vec![],
            },
        )
        .await;
    state.set_ready();

    let now = clock.mono_now_ms();
    // Make p1 lighter than p2 initially so Turn 1 lands on p1.
    state.runtime.instances.get("p1").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 0, kv_cache_usage_bps: 1_000, ..Default::default() },
        now,
    );
    state.runtime.instances.get("p2").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 4, kv_cache_usage_bps: 3_000, ..Default::default() },
        now,
    );
    state.runtime.instances.get("d1").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 1, kv_cache_usage_bps: 2_000, ..Default::default() },
        now,
    );
    state.refresh_pool_views();

    let control = GatewayControlPlane::new(state.clone(), ControlConfig::default());

    // Turn 1: 300-token prompt lands on p1 (records 256-token checkpoint on p1);
    // Decode d1 generates 300 assistant tokens -> record_completed_turn indexes 512 tokens on d1!
    let turn1_prompt: Vec<i32> = (1..=300).collect();
    let turn1_emitted: Vec<i32> = (1001..=1300).collect();
    let s1 = control
        .select_prefill("kimi", &v1, Some("s-multi"), &turn1_prompt, &[], &[])
        .await
        .unwrap();
    assert_eq!(s1.instance_id, "p1");
    assert!(s1.remote_kv_hint.is_none());
    drop(s1);

    control.record_completed_turn(&v1, "d1", &turn1_prompt, &turn1_emitted, &[]);

    // Turn 2: [turn1_prompt + turn1_emitted + turn2_user]
    let mut turn2_prompt = Vec::with_capacity(650);
    turn2_prompt.extend_from_slice(&turn1_prompt);
    turn2_prompt.extend_from_slice(&turn1_emitted);
    turn2_prompt.extend(2001..=2050);

    // 2a. Session-pinned Turn 2 stays on p1, AND attaches reverse D→P PrefixPull(d1) because
    //     d1 holds 512 matched tokens (> p1's 256)!
    let s2_sess = control
        .select_prefill("kimi", &v1, Some("s-multi"), &turn2_prompt, &[], &[])
        .await
        .unwrap();
    assert_eq!(s2_sess.instance_id, "p1");
    assert_eq!(
        s2_sess.remote_kv_hint,
        Some(RemoteKvHint::prefix_pull("10.0.0.10:50051")),
        "session-pinned Turn 2 must pull deeper Turn-1 assistant KV from Decode d1"
    );
    drop(s2_sess);

    // 2b. Stateless Turn 2 (no session_id) also discovers d1 as deeper source via PrefixIndex.
    //     First simulate a fresh prompt that only d1 has at 512 while p1/p2 have at most 256:
    let mut turn2_fresh = Vec::with_capacity(650);
    turn2_fresh.extend_from_slice(&turn1_prompt);
    turn2_fresh.extend_from_slice(&turn1_emitted);
    turn2_fresh.extend(3001..=3050);
    // Clear p1's newly written 512 block by testing against an idle p2 when p1 is overloaded.
    state.runtime.instances.get("p1").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 30, kv_cache_usage_bps: 9_200, ..Default::default() },
        now,
    );
    state.runtime.instances.get("p2").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 0, kv_cache_usage_bps: 500, ..Default::default() },
        now,
    );
    state.refresh_pool_views();

    let s2_stateless = control
        .select_prefill("kimi", &v1, None, &turn2_fresh, &[], &[])
        .await
        .unwrap();
    assert_eq!(s2_stateless.instance_id, "p2", "overloaded p1 loses to idle p2");
    assert_eq!(
        s2_stateless.remote_kv_hint,
        Some(RemoteKvHint::prefix_pull("10.0.0.10:50051")),
        "idle p2 pulls deepest prefix from healthy Decode d1"
    );
    drop(s2_stateless);

    // 2c. P→P PrefixPull: if d1 becomes unhealthy (circuit Open), stateless offload onto a fresh
    //     Prefill skips dead d1 and pulls from p1 instead!
    let c_cfg = CircuitConfig {
        failure_threshold: 1,
        open_duration_ms: 10_000,
    };
    state
        .runtime
        .instances
        .get("d1")
        .unwrap()
        .record_retryable_failure(now, &c_cfg);
    // Exclude p2 so a new prompt hitting only p1's cached prefix routes to p2 without p2 owning it yet:
    let turn1_alt_prompt: Vec<i32> = (5001..=5300).collect();
    state
        .affinity
        .prefixes
        .record_local(&v1, &turn1_alt_prompt, "p1", state.now());
    let s3_pp = control
        .select_prefill("kimi", &v1, None, &turn1_alt_prompt, &[], &[])
        .await
        .unwrap();
    assert_eq!(s3_pp.instance_id, "p2");
    assert_eq!(
        s3_pp.remote_kv_hint,
        Some(RemoteKvHint::prefix_pull("10.0.0.1:50051")),
        "stateless PrefixAware offload from overloaded p1 to idle p2 attaches P→P PrefixPull(p1)"
    );
}

#[tokio::test]
async fn audit_regression_prefix_pull_no_self_poison_empty_transfer_and_no_retry_budget_waste() {
    let clock = StateClock::manual(10_000, 10_000);
    let state = make_state(clock.clone());
    let v1 = make_variant("kimi", "v1");
    let full = FullTopology {
        routes: vec![LogicalModelSpec {
            logical_model: "kimi".into(),
            default_variant: v1.clone(),
            weighted_variants: vec![(v1.clone(), 100)],
            allow_explicit_version: true,
            variant_assets: make_asset_map(&[v1.clone()]),
            created: 1,
        }],
        instances: vec![
            make_spec("p1", "10.0.0.1:5000", Some(""), InstanceRole::Prefill, v1.clone()),
            make_spec(
                "p2",
                "10.0.0.2:5000",
                Some("10.0.0.2:50051"),
                InstanceRole::Prefill,
                v1.clone(),
            ),
        ],
        peers: Vec::new(),
    };
    state.replace_topology(1, full).await;
    state.set_ready();
    let now = clock.mono_now_ms();
    state.runtime.instances.get("p1").unwrap().apply_remote_metrics(RemoteMetrics::default(), now);
    state.runtime.instances.get("p2").unwrap().apply_remote_metrics(RemoteMetrics::default(), now);
    state.refresh_pool_views();

    let cfg = ControlConfig {
        resilience: ResilienceConfig {
            circuit: CircuitConfig { failure_threshold: 2, open_duration_ms: 5_000 },
            retry_budget: RetryBudgetConfig {
                enabled: true,
                window_ms: 10_000,
                max_retry_ratio_pct: 10,
                min_retries_per_window: 1,
            },
        },
        ..Default::default()
    };
    let control = GatewayControlPlane::new(state.clone(), cfg);

    // #50a: Selecting p1 without completing Prefill must NOT record checkpoints on p1,
    // so retrying with `excluded = [p1]` selects p2 with NO self-poisoned PrefixPull(p1).
    let long_prompt: Vec<i32> = (1..=300).collect();
    let first = control
        .select_prefill("kimi", &v1, None, &long_prompt, &[], &["p2".into()])
        .await
        .unwrap();
    assert_eq!(first.instance_id, "p1");
    drop(first);

    // Even if p2 explicitly owns a prefix, excluding p2 must prevent PrefixPull from pointing to excluded p2.
    control.record_completed_turn(&v1, "p2", &long_prompt, &[], &[]);
    let retry_sel = control
        .select_prefill("kimi", &v1, None, &long_prompt, &[], &["p2".into()])
        .await
        .unwrap();
    assert_eq!(retry_sel.instance_id, "p1");
    assert!(
        retry_sel.remote_kv_hint.is_none(),
        "resolve_prefix_pull_hint must never hint an excluded instance"
    );
    drop(retry_sel);

    // #50b: Empty `transfer_addr: Some("")` on session migration source must produce `None`, not `PrefixPull("")`.
    let sess = control
        .select_prefill("kimi", &v1, Some("s-empty-addr"), &[1, 2, 3], &[], &["p2".into()])
        .await
        .unwrap();
    assert_eq!(sess.instance_id, "p1");
    drop(sess);
    clock.advance_ms(30_000);
    state.runtime.instances.get("p1").unwrap().apply_remote_metrics(
        RemoteMetrics { running_reqs: 40, kv_cache_usage_bps: 9_600, ..Default::default() },
        clock.mono_now_ms(),
    );
    state.runtime.instances.get("p2").unwrap().apply_remote_metrics(
        RemoteMetrics::default(),
        clock.mono_now_ms(),
    );
    state.refresh_pool_views();
    let migrated = control
        .select_prefill("kimi", &v1, Some("s-empty-addr"), &[1, 2, 3], &[], &[])
        .await
        .unwrap();
    assert_eq!(migrated.instance_id, "p2");
    assert!(
        migrated.remote_kv_hint.is_none(),
        "empty transfer_addr must not emit PrefixPull(\"\")"
    );

    // P2 #4: `UpstreamFailureNoRetry` trips circuit breaker WITHOUT consuming retry budget!
    assert_eq!(
        control.report_outcome("p1", InstanceOutcome::UpstreamFailureNoRetry),
        RetryDecision::Stop
    );
    assert_eq!(
        control.report_outcome("p1", InstanceOutcome::UpstreamFailureNoRetry),
        RetryDecision::Stop
    );
    assert_eq!(
        state.runtime.instances.get("p1").unwrap().circuit_state(),
        CircuitState::Open,
        "UpstreamFailureNoRetry must still trip circuit breaker"
    );
    // The 1 retry budget slot must still be intact for an eligible pre-first-token retry!
    assert_eq!(
        control.report_outcome("p2", InstanceOutcome::RetryableError),
        RetryDecision::Retry,
        "UpstreamFailureNoRetry must not have consumed retry budget"
    );
}
