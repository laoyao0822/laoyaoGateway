use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use laoyao_gateway::config::GatewayConfig;
use laoyao_gateway::control::ModelAssets;
use laoyao_gateway::execution::transport::{ChannelPool, TransportConfig};
use laoyao_gateway::protocol::internal::ModelVariant;
use laoyao_gateway::state::{
    AssetLoaderFn, AssetSpec, DeltaBatch, FullTopology, GatewayState, IngestOutcome, InstanceRole,
    InstanceSpec, InstanceStatus, LifecycleState, LogicalModelSpec, ModelAssetStore, PeerGateway,
    PeerLifecycle, PoolRole, PrefixConfig, RingConfig, SessionConfig, StateClock, StateConfig,
    SyncConfig,
};
use laoyao_gateway::workers::discovery::StaticTopologySource;
use laoyao_gateway::workers::maintenance::build_admin_router;
use laoyao_gateway::workers::peer_sync::{
    bootstrap_from_peers, catchup_from_peer, run_peer_fanout, spawn_peer_sync_server,
    PeerSyncConfig,
};
use laoyao_gateway::workers::poller::{MetricsPoller, MetricsPollerConfig};
use laoyao_gateway::workers::{BackgroundWorkers, WorkersConfig};
use laoyao_text::{ByteMockTokenizer, KimiK3Template, ModelTextAssets, ParserKind, TokenizerKind};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

fn mock_assets() -> Arc<ModelAssets> {
    let text = Arc::new(ModelTextAssets {
        model_type: "kimi_k31".into(),
        tokenizer_kind: TokenizerKind::Tiktoken,
        tokenizer: Arc::new(ByteMockTokenizer::new()),
        template: Arc::new(KimiK3Template),
        parser_kind: ParserKind::Plain,
        eos_token_ids: vec![0],
        max_context_tokens: 8192,
        thinking_enabled: false,
    });
    Arc::new(ModelAssets::new(text))
}

fn stub_asset_store() -> ModelAssetStore {
    let assets = mock_assets();
    let loader: AssetLoaderFn = Arc::new(move |_: &AssetSpec| Ok(assets.clone()));
    ModelAssetStore::with_loader(loader)
}

fn variant(model: &str, ver: &str) -> ModelVariant {
    ModelVariant {
        model_id: model.into(),
        weight_version: ver.into(),
        kv_compat_id: format!("{model}-{ver}"),
    }
}

fn make_state(node_id: &str, boot_epoch: u64, max_ring_batches: usize) -> Arc<GatewayState> {
    let cfg = StateConfig {
        sync: SyncConfig {
            ring: RingConfig {
                max_batches: max_ring_batches,
                max_bytes: 1024 * 1024,
            },
            snapshot_chunk_records: 2,
            ..Default::default()
        },
        session: SessionConfig {
            ttl_ms: 60_000,
            migration_cooldown_ms: 10_000,
            max_entries: 1024,
            outbound_queue_capacity: 256,
        },
        prefix: PrefixConfig {
            dense_block_size: 64,
            dense_max_blocks: 8,
            sparse_block_size: 256,
            sparse_max_blocks: 4,
            ..Default::default()
        },
        ..Default::default()
    };
    Arc::new(GatewayState::with_components(
        node_id,
        boot_epoch,
        cfg,
        StateClock::system(),
        stub_asset_store(),
    ))
}

async fn spawn_mock_monitor_http(
    healthy: Arc<AtomicBool>,
    fail_mode: Arc<AtomicBool>,
    hits: Arc<AtomicUsize>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let h = healthy.load(Ordering::SeqCst);
            let fail = fail_mode.load(Ordering::SeqCst);
            hits.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let mut req = [0u8; 512];
                let _ = sock.read(&mut req).await;
                if fail {
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail";
                    let _ = sock.write_all(resp.as_bytes()).await;
                    return;
                }
                let body = format!(
                    r#"{{"version":7,"timestamp_us":1700000000,"healthy":{},"waiting_requests":2,"active_requests":5,"in_flight_steps":1,"dram_free_pages":8000,"dram_total_pages":10000,"dram_used_ratio":0.20,"domains":[{{"domain_id":0,"active_requests":2,"active_tokens":2048,"hbm_free_pages":3000,"hbm_total_pages":4000,"hbm_used_ratio":0.25,"ema_step_latency_us":11000.0}},{{"domain_id":1,"active_requests":3,"active_tokens":4096,"hbm_free_pages":800,"hbm_total_pages":4000,"hbm_used_ratio":0.80,"ema_step_latency_us":22500.0}}]}}"#,
                    if h { "true" } else { "false" }
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });
    addr
}

#[test]
fn config_parses_example_toml_and_validates_fail_fast() {
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../config/gateway.example.toml");
    let cfg = GatewayConfig::load_file(&example_path).expect("example config must be valid");
    assert_eq!(cfg.node_id, "gw-1");
    assert!(cfg.to_control_config().is_ok());

    // Empty api_keys must fail fast.
    let bad_keys = r#"
        node_id = "gw-1"
        listen_addr = "127.0.0.1:8080"
        api_keys = []
        [topology]
        mode = "etcd"
        endpoints = ["http://127.0.0.1:2379"]
    "#;
    assert!(GatewayConfig::from_toml_str(bad_keys).is_err());

    // Etcd lease_ttl_secs < 3 must fail fast.
    let bad_ttl = r#"
        node_id = "gw-1"
        listen_addr = "127.0.0.1:8080"
        api_keys = ["sk-1"]
        [topology]
        mode = "etcd"
        endpoints = ["http://127.0.0.1:2379"]
        lease_ttl_secs = 1
    "#;
    assert!(GatewayConfig::from_toml_str(bad_ttl).is_err());

    // Unknown routing strategy must fail fast.
    let bad_strat = r#"
        node_id = "gw-1"
        listen_addr = "127.0.0.1:8080"
        api_keys = ["sk-1"]
        [topology]
        mode = "etcd"
        endpoints = ["http://127.0.0.1:2379"]
        [routing]
        default_prefill_strategy = "unknown_algo"
    "#;
    assert!(GatewayConfig::from_toml_str(bad_strat).is_err());
}

#[tokio::test]
async fn poller_scrapes_real_http_load_and_handles_unhealthy_threshold() {
    let healthy = Arc::new(AtomicBool::new(true));
    let fail_mode = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let monitor_addr = spawn_mock_monitor_http(healthy.clone(), fail_mode.clone(), hits.clone()).await;

    let state = make_state("gw-1", 1, 64);
    let v1 = variant("kimi", "v1");
    let mut assets = HashMap::new();
    assets.insert(v1.clone(), AssetSpec::new("/models/kimi"));

    state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 100)],
                    allow_explicit_version: true,
                    variant_assets: assets,
                    created: 1,
                }],
                instances: vec![InstanceSpec {
                    instance_id: "h1".into(),
                    grpc_addr: "127.0.0.1:50051".into(),
                    metrics_addr: Some(monitor_addr),
                    transfer_addr: None,
                    node_id: Some("gpu-node-01".into()),
                    role: InstanceRole::Hybrid,
                    variant: v1.clone(),
                    status: InstanceStatus::Serving,
                    weight: 100,
                    kv_page_size: 64,
                }],
                peers: vec![],
            },
        )
        .await;

    let poller = MetricsPoller::new(MetricsPollerConfig {
        interval: Duration::from_millis(50),
        timeout: Duration::from_millis(300),
        max_concurrency: 8,
        unhealthy_threshold: 3,
    });

    // 1. Healthy poll populates multi-DP metrics & preferred PoolLoadView.
    poller.poll_once(&state).await;
    let rt = state.runtime.instances.get("h1").unwrap();
    let lv = rt.load_view(state.clock().mono_now_ms(), 5_000);
    assert!(lv.metrics_healthy);
    assert!(!lv.metrics_stale);
    assert_eq!(lv.effective_reqs, 7);
    assert_eq!(lv.effective_tokens, 6_144);
    assert_eq!(lv.kv_cache_usage_bps, 8_000);
    assert_eq!(lv.dram_usage_bps, 2_000);
    assert_eq!(lv.ema_step_latency_us, 22_500);
    let pv = state.runtime.pool_views.get(&v1, PoolRole::Prefill).unwrap();
    assert_eq!(pv.preferred_indices, vec![0]);

    // 2. Two transient HTTP 503 failures stay below threshold (3) -> still healthy.
    fail_mode.store(true, Ordering::SeqCst);
    poller.poll_once(&state).await;
    poller.poll_once(&state).await;
    assert!(rt.load_view(state.clock().mono_now_ms(), 5_000).metrics_healthy);

    // 3. Third consecutive failure marks unhealthy and removes from PoolLoadView.
    poller.poll_once(&state).await;
    assert!(!rt.load_view(state.clock().mono_now_ms(), 5_000).metrics_healthy);
    assert_eq!(
        state.runtime.pool_views.get(&v1, PoolRole::Prefill).unwrap().healthy_count,
        0
    );

    // 4. Recovery restores healthy, then explicit `healthy: false` JSON immediately marks unhealthy.
    fail_mode.store(false, Ordering::SeqCst);
    poller.poll_once(&state).await;
    assert!(rt.load_view(state.clock().mono_now_ms(), 5_000).metrics_healthy);

    healthy.store(false, Ordering::SeqCst);
    poller.poll_once(&state).await;
    assert!(!rt.load_view(state.clock().mono_now_ms(), 5_000).metrics_healthy);
}

#[tokio::test]
async fn peer_sync_real_grpc_fanout_gap_catchup_and_reboot_bootstrap() {
    let cancel = CancellationToken::new();
    let v1 = variant("kimi", "v1");
    let prompt: Vec<i32> = (1..=128).collect();

    // Launch real PeerSyncService servers for gw-a (ring size 4) and gw-b.
    let gw_a = make_state("gw-a", 1001, 4);
    let gw_b = make_state("gw-b", 2002, 4);
    let ps_cfg = PeerSyncConfig {
        flush_interval: Duration::from_millis(10),
        max_batch_records: 64,
        bootstrap_timeout: Duration::from_millis(1_000),
        snapshot_chunk_size: 4,
        connect_timeout: Duration::from_secs(2),
    };

    let (addr_a, srv_a) =
        spawn_peer_sync_server("127.0.0.1:0", gw_a.clone(), ps_cfg, cancel.clone())
            .await
            .unwrap();
    let (addr_b, srv_b) =
        spawn_peer_sync_server("127.0.0.1:0", gw_b.clone(), ps_cfg, cancel.clone())
            .await
            .unwrap();

    let peers = vec![
        PeerGateway {
            node_id: "gw-a".into(),
            sync_grpc_addr: addr_a.to_string(),
            lifecycle: PeerLifecycle::Ready,
            started_at_ms: 100,
        },
        PeerGateway {
            node_id: "gw-b".into(),
            sync_grpc_addr: addr_b.to_string(),
            lifecycle: PeerLifecycle::Ready,
            started_at_ms: 200,
        },
    ];
    let topo = FullTopology {
        routes: vec![],
        instances: vec![],
        peers: peers.clone(),
    };
    gw_a.replace_topology(1, topo.clone()).await;
    gw_b.replace_topology(1, topo).await;

    // 1. Live StreamDeltas fanout from gw-a -> gw-b over real HTTP/2 gRPC!
    let fanout_a = tokio::spawn(run_peer_fanout(gw_a.clone(), ps_cfg, cancel.clone()));
    gw_a.affinity
        .sessions
        .bind_local("kimi", "sess-live", v1.clone(), "p1".into(), gw_a.now());
    gw_a.affinity
        .prefixes
        .record_local(&v1, &prompt, "p1", gw_a.now());

    let mut synced = false;
    for _ in 0..50 {
        if let Some(lu) = gw_b.affinity.sessions.lookup("kimi", "sess-live", gw_b.now()) {
            if lu.instance_id == "p1" {
                let depths =
                    gw_b.affinity
                        .prefixes
                        .match_prefix_depths(&v1, &prompt, gw_b.clock().mono_now_ms());
                if depths.get("p1") == Some(&128) {
                    synced = true;
                    break;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(synced, "gw-b must receive live Session + Prefix deltas from gw-a via gRPC");

    // 2. Direct PullDeltas catchup (ring hit) AND PullSnapshot fallback (ring overflow OutOfRange)!
    let gw_c = make_state("gw-c", 3003, 4);
    let pulled = catchup_from_peer(
        &gw_c,
        "gw-a",
        &addr_a.to_string(),
        1001,
        1,
        1,
        4,
        Duration::from_secs(2),
    )
    .await
    .unwrap();
    assert!(pulled >= 1);
    assert_eq!(
        gw_c.affinity
            .sessions
            .lookup("kimi", "sess-live", gw_c.now())
            .map(|l| l.instance_id),
        Some("p1".into())
    );

    // Overflow gw-a's tiny 4-batch ring so seq=1 is evicted -> catchup falls back to PullSnapshot!
    let mut last_seq = 1;
    for i in 0..6 {
        gw_a.affinity.sessions.bind_local(
            "kimi",
            &format!("sess-overflow-{i}"),
            v1.clone(),
            "p2".into(),
            gw_a.now(),
        );
        if let Some(b) = gw_a.sync.seal_next_batch(64) {
            last_seq = b.seq;
        }
    }
    let gw_c2 = make_state("gw-c2", 3004, 4);
    let recovered = catchup_from_peer(
        &gw_c2,
        "gw-a",
        &addr_a.to_string(),
        1001,
        1,
        last_seq,
        2,
        Duration::from_secs(2),
    )
    .await
    .unwrap();
    // Verify cursor was advanced to `last_seq` so next sequential batch applies cleanly (no GapDetected loop).
    let next_outcome = gw_c2.sync.ingest_remote_batch(
        &DeltaBatch {
            origin_node_id: "gw-a".into(),
            boot_epoch: 1001,
            seq: last_seq + 1,
            records: vec![],
        },
        gw_c2.now(),
    );
    assert!(matches!(next_outcome, IngestOutcome::Applied { .. }));
    assert!(recovered >= 6);
    assert_eq!(
        gw_c2
            .affinity
            .sessions
            .lookup("kimi", "sess-live", gw_c2.now())
            .map(|l| l.instance_id),
        Some("p1".into())
    );

    // 3. Rebooted gw-d warm-bootstraps from oldest Ready peer (gw-a) via PullSnapshot!
    let gw_d = make_state("gw-d", 4004, 4);
    gw_d.replace_topology(
        1,
        FullTopology {
            routes: vec![],
            instances: vec![],
            peers,
        },
    )
    .await;
    let boot = bootstrap_from_peers(&gw_d, Duration::from_secs(2), 2).await;
    assert!(boot.succeeded);
    assert!(boot.recovered_chunks >= 2);
    assert_eq!(
        gw_d.affinity
            .sessions
            .lookup("kimi", "sess-live", gw_d.now())
            .map(|l| l.instance_id),
        Some("p1".into())
    );
    assert_eq!(
        gw_d.affinity
            .prefixes
            .match_prefix_depths(&v1, &prompt, gw_d.clock().mono_now_ms())
            .get("p1"),
        Some(&128)
    );

    cancel.cancel();
    let _ = fanout_a.await;
    let _ = srv_a.await;
    let _ = srv_b.await;
}

#[tokio::test]
async fn background_workers_warmup_prometheus_metrics_and_graceful_drain() {
    let healthy = Arc::new(AtomicBool::new(true));
    let fail_mode = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let monitor_addr = spawn_mock_monitor_http(healthy, fail_mode, hits.clone()).await;

    let state = make_state("gw-1", 1, 16);
    let v1 = variant("kimi", "v1");
    let mut assets = HashMap::new();
    assets.insert(v1.clone(), AssetSpec::new("/models/kimi"));

    let discovery = Arc::new(StaticTopologySource::from_topology(FullTopology {
        routes: vec![LogicalModelSpec {
            logical_model: "kimi".into(),
            default_variant: v1.clone(),
            weighted_variants: vec![(v1.clone(), 100)],
            allow_explicit_version: true,
            variant_assets: assets,
            created: 1,
        }],
        instances: vec![InstanceSpec {
            instance_id: "h1".into(),
            grpc_addr: "127.0.0.1:50051".into(),
            metrics_addr: Some(monitor_addr),
            transfer_addr: None,
            node_id: Some("gpu-1".into()),
            role: InstanceRole::Hybrid,
            variant: v1.clone(),
            status: InstanceStatus::Serving,
            weight: 100,
            kv_page_size: 64,
        }],
        peers: vec![],
    }));

    assert_eq!(state.lifecycle(), LifecycleState::Starting);
    let admin = build_admin_router(state.clone());
    let pre_ready = admin
        .clone()
        .oneshot(Request::get("/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(pre_ready.status(), StatusCode::SERVICE_UNAVAILABLE);

    let channel_pool = Arc::new(ChannelPool::new(TransportConfig::default()));
    let workers_cfg = WorkersConfig {
        poller: MetricsPollerConfig {
            interval: Duration::from_millis(50),
            timeout: Duration::from_millis(300),
            max_concurrency: 8,
            unhealthy_threshold: 3,
        },
        peer_sync: PeerSyncConfig::default(),
        gc_interval: Duration::from_secs(60),
        graceful_shutdown_timeout: Duration::from_secs(2),
    };

    let workers = BackgroundWorkers::start(
        state.clone(),
        discovery,
        channel_pool,
        false,
        workers_cfg,
        CancellationToken::new(),
    )
    .await
    .unwrap();

    // After warmup: Ready=200, initial /load polled, Prometheus /metrics renders live stats!
    assert_eq!(state.lifecycle(), LifecycleState::Ready);
    assert!(hits.load(Ordering::SeqCst) >= 1);

    let ready_resp = admin
        .clone()
        .oneshot(Request::get("/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(ready_resp.status(), StatusCode::OK);

    let permit = state.runtime.quotas.try_acquire("kimi", &v1, 10, 10, 10).unwrap();
    let metrics_resp = admin
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let body = String::from_utf8(
        metrics_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(body.contains("laoyao_gateway_lifecycle_state 1"));
    assert!(body.contains("laoyao_gateway_inflight_requests 1"));
    assert!(body.contains("laoyao_gateway_model_inflight_requests{model=\"kimi\"} 1"));
    assert!(body.contains("laoyao_gateway_healthy_pool_entries 1"));

    // Graceful drain waits while in-flight permit is held, flips /ready -> 503 immediately,
    // and exits cleanly right after the in-flight request drops its permit.
    let drain_task = tokio::spawn(async move {
        workers.drain_and_shutdown().await;
    });
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(state.lifecycle(), LifecycleState::Draining);
    let draining_ready = admin
        .oneshot(Request::get("/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(draining_ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(!drain_task.is_finished(), "drain must wait for active in-flight request");

    drop(permit);
    tokio::time::timeout(Duration::from_secs(1), drain_task)
        .await
        .expect("drain finishes promptly once inflight hits zero")
        .unwrap();
}
