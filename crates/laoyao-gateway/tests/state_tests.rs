use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use laoyao_gateway::control::ModelAssets;
use laoyao_gateway::protocol::internal::{DeploymentMode, ModelVariant};
use laoyao_gateway::state::{
    compute_prefix_checkpoints, compute_prefix_checkpoints_with_mm, AssetLoaderFn, AssetSpec,
    CircuitAcquire, CircuitConfig, CircuitState, DeltaBatch, FullTopology, GatewayState,
    InferLoadPayload, IngestOutcome, InstanceRole, InstanceRuntime, InstanceSpec, InstanceStatus,
    LifecycleState, LogicalModelSpec, ModelAssetStore, MultimodalSpanRef, PeerGateway,
    PeerLifecycle, PoolLoadView, PoolRole, PoolThresholds, PrefixConfig, QuotaReject,
    RemoteMetrics, RequestTelemetry, RingConfig, SessionConfig, StateClock, StateConfig,
    SyncConfig, SyncHub, TopologyEvent,
};
use laoyao_text::{ByteMockTokenizer, KimiK3Template, ModelTextAssets, ParserKind, TokenizerKind};

fn variant(model: &str, ver: &str) -> ModelVariant {
    ModelVariant {
        model_id: model.into(),
        weight_version: ver.into(),
        kv_compat_id: format!("{model}-{ver}"),
    }
}

fn mock_assets() -> Arc<ModelAssets> {
    let text = Arc::new(ModelTextAssets {
        model_type: "kimi_k31".into(),
        tokenizer_kind: TokenizerKind::Tiktoken,
        tokenizer: Arc::new(ByteMockTokenizer::new()),
        template: Arc::new(KimiK3Template),
        parser_kind: ParserKind::KimiK3,
        eos_token_ids: vec![163586],
        max_context_tokens: 8192,
        thinking_enabled: true,
        vision: None,
    });
    Arc::new(ModelAssets::new(text))
}

fn mock_loader(ok_calls: Arc<AtomicUsize>) -> AssetLoaderFn {
    Arc::new(move |spec: &AssetSpec| {
        if spec.model_dir.to_string_lossy().contains("broken") {
            return Err("corrupt model directory".into());
        }
        ok_calls.fetch_add(1, Ordering::SeqCst);
        Ok(mock_assets())
    })
}

fn make_instance(
    id: &str,
    addr: &str,
    role: InstanceRole,
    v: ModelVariant,
    status: InstanceStatus,
) -> InstanceSpec {
    InstanceSpec {
        instance_id: id.into(),
        grpc_addr: addr.into(),
        metrics_addr: Some(format!("{addr}/metrics")),
        transfer_addr: None,
        node_id: None,
        role,
        variant: v,
        status,
        weight: 100,
        kv_page_size: 64,
    }
}

#[tokio::test]
async fn topology_monotonic_rev_singleflight_partial_fault_isolation_and_removed_addrs() {
    let load_calls = Arc::new(AtomicUsize::new(0));
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = GatewayState::with_components(
        "gw-1",
        101,
        StateConfig::default(),
        clock,
        ModelAssetStore::with_loader(mock_loader(load_calls.clone())),
    );

    let v1 = variant("kimi", "v1");
    let v2 = variant("kimi", "v2");
    let broken_v = variant("bad-model", "v1");

    // Two weight versions share one AssetSpec -> singleflight loads it only once.
    let shared_spec = AssetSpec::new("/models/kimi");
    let kimi_assets = vec![
        (v1.clone(), shared_spec.clone()),
        (v2.clone(), shared_spec.clone()),
    ];
    let bad_assets = vec![(broken_v.clone(), AssetSpec::new("/models/broken-dir"))];

    let full = FullTopology {
        routes: vec![
            LogicalModelSpec {
                logical_model: "kimi".into(),
                default_variant: v1.clone(),
                weighted_variants: vec![(v1.clone(), 80), (v2.clone(), 20)],
                allow_explicit_version: true,
                variant_assets: kimi_assets,
                created: 1,
            },
            LogicalModelSpec {
                logical_model: "bad-model".into(),
                default_variant: broken_v.clone(),
                weighted_variants: vec![(broken_v.clone(), 100)],
                allow_explicit_version: false,
                variant_assets: bad_assets,
                created: 1,
            },
        ],
        instances: vec![
            make_instance("p1", "10.0.0.1:5000", InstanceRole::Prefill, v1.clone(), InstanceStatus::Serving),
            make_instance("p2", "10.0.0.2:5000", InstanceRole::Prefill, v1.clone(), InstanceStatus::Draining),
            make_instance("d1", "10.0.0.3:5000", InstanceRole::Decode, v1.clone(), InstanceStatus::Serving),
            make_instance("s0", "10.0.0.4:5000", InstanceRole::Prefill, v1.clone(), InstanceStatus::Starting),
        ],
        peers: vec![
            PeerGateway {
                node_id: "gw-2".into(),
                sync_grpc_addr: "10.0.1.2:9100".into(),
                lifecycle: PeerLifecycle::Ready,
                started_at_ms: 500,
            },
            PeerGateway {
                node_id: "gw-3".into(),
                sync_grpc_addr: "10.0.1.3:9100".into(),
                lifecycle: PeerLifecycle::Ready,
                started_at_ms: 200,
            },
        ],
    };

    let rep = state.replace_topology(10, full).await;
    assert!(rep.applied);
    assert_eq!(rep.revision, 10);
    assert_eq!(load_calls.load(Ordering::SeqCst), 1, "shared asset must load once");
    assert_eq!(rep.failed_variants.len(), 1);
    assert_eq!(rep.failed_variants[0].0, broken_v);

    let snap = state.snapshot();
    assert!(snap.models.contains_key("kimi"), "healthy model still publishes");
    assert!(!snap.models.contains_key("bad-model"), "broken model isolated");
    let pool = snap.variants.get(&v1).unwrap();
    assert_eq!(pool.mode, DeploymentMode::Disaggregated);
    assert_eq!(pool.prefills.len(), 1, "only Serving p1 enters routing pool");
    assert_eq!(pool.prefills[0].instance_id, "p1");
    assert_eq!(pool.decodes.len(), 1);
    assert_eq!(snap.all_instances.len(), 3, "Serving + Draining kept for polling; Starting omitted");
    assert_eq!(snap.draining_instance_count(), 1);

    // Bootstrap peers ordered oldest-first (gw-3 started at 200 before gw-2 at 500).
    let peers = snap.bootstrap_peers("gw-1");
    assert_eq!(peers.len(), 2);
    assert_eq!(peers[0].node_id, "gw-3");
    assert_eq!(peers[1].node_id, "gw-2");

    // Stale revision <= 10 must be rejected.
    let stale_rep = state
        .apply_topology_events(10, vec![TopologyEvent::DeleteInstance("p1".into())])
        .await;
    assert!(!stale_rep.applied);
    assert_eq!(state.snapshot().variants[&v1].prefills.len(), 1);

    // Newer revision deletes p2 -> removed_grpc_addrs reports dead addr for ChannelPool eviction.
    let del_rep = state
        .apply_topology_events(11, vec![TopologyEvent::DeleteInstance("p2".into())])
        .await;
    assert!(del_rep.applied);
    assert_eq!(del_rep.removed_grpc_addrs, vec!["10.0.0.2:5000".to_string()]);

    // GC reclaims p2 runtime entry and keeps active ones.
    state.gc_stale();
    assert!(state.runtime.instances.get("p2").is_none());
    assert!(state.runtime.instances.get("p1").is_some());

    // Concurrent singleflight check: 4 concurrent loads of a brand-new AssetSpec invoke loader only once.
    let sf_calls = Arc::new(AtomicUsize::new(0));
    let sf_store = ModelAssetStore::with_loader(Arc::new({
        let c = sf_calls.clone();
        move |_spec: &AssetSpec| {
            std::thread::sleep(std::time::Duration::from_millis(30));
            c.fetch_add(1, Ordering::SeqCst);
            Ok(mock_assets())
        }
    }));
    let new_spec = AssetSpec::new("/models/singleflight-test");
    let (r1, r2, r3, r4) = tokio::join!(
        sf_store.get_or_load(&new_spec),
        sf_store.get_or_load(&new_spec),
        sf_store.get_or_load(&new_spec),
        sf_store.get_or_load(&new_spec),
    );
    assert!(Arc::ptr_eq(&r1.unwrap(), &r2.unwrap()));
    assert!(Arc::ptr_eq(&r3.unwrap(), &r4.unwrap()));
    assert_eq!(sf_calls.load(Ordering::SeqCst), 1, "concurrent singleflight loads exactly once");
}

#[test]
fn runtime_gap_deltas_avoid_double_counting_and_circuit_handles_cancelled_probe() {
    let clock = StateClock::manual(100, 1_700_000_000_000);
    let rt = Arc::new(laoyao_gateway::state::InstanceRuntime::new());

    // Before first poll, load view falls back to local inflight & marks metrics_stale.
    let g1 = rt.acquire_load_guard(512);
    let v0 = rt.load_view(clock.mono_now_ms(), 5_000);
    assert!(v0.metrics_stale);
    assert_eq!(v0.effective_reqs, 1);
    assert_eq!(v0.effective_tokens, 512);

    // Poll returns remote running=1 (already includes g1) -> gap delta resets to 0 -> NO double count!
    clock.advance_ms(50);
    rt.apply_remote_metrics(
        RemoteMetrics {
            running_reqs: 1,
            waiting_reqs: 0,
            active_tokens: 512,
            kv_cache_usage_bps: 4_000,
            ..Default::default()
        },
        clock.mono_now_ms(),
    );
    let v1 = rt.load_view(clock.mono_now_ms(), 5_000);
    assert!(!v1.metrics_stale);
    assert_eq!(v1.effective_reqs, 1);
    assert_eq!(v1.effective_tokens, 512);
    assert_eq!(v1.kv_cache_usage_bps, 4_000);

    // New request arrives between polls -> gap delta adds +1 on top of remote=1 -> effective=2.
    let g2 = rt.acquire_load_guard(256);
    let v2 = rt.load_view(clock.mono_now_ms(), 5_000);
    assert_eq!(v2.effective_reqs, 2);
    assert_eq!(v2.effective_tokens, 768);

    // Dropping both guards must never underflow gap deltas.
    drop(g1);
    drop(g2);
    let v3 = rt.load_view(clock.mono_now_ms(), 5_000);
    assert_eq!(v3.local_inflight_reqs, 0);
    assert_eq!(v3.local_inflight_tokens, 0);

    // Metrics become stale after threshold -> falls back cleanly to local_inflight (0).
    clock.advance_ms(6_000);
    let v4 = rt.load_view(clock.mono_now_ms(), 5_000);
    assert!(v4.metrics_stale);
    assert_eq!(v4.effective_reqs, 0);

    // Circuit breaker: opens after 2 failures, single HalfOpen probe, Cancelled releases probe!
    let cfg = CircuitConfig {
        failure_threshold: 2,
        open_duration_ms: 10_000,
    };
    rt.record_retryable_failure(clock.mono_now_ms(), &cfg);
    assert_eq!(rt.circuit_state(), CircuitState::Closed);
    rt.record_retryable_failure(clock.mono_now_ms(), &cfg);
    assert_eq!(rt.circuit_state(), CircuitState::Open);
    assert_eq!(rt.try_acquire_circuit(clock.mono_now_ms()), CircuitAcquire::Rejected);

    // Advance past open window -> first caller wins HalfOpenProbe, second is Rejected.
    clock.advance_ms(10_000);
    assert_eq!(rt.try_acquire_circuit(clock.mono_now_ms()), CircuitAcquire::HalfOpenProbe);
    assert_eq!(rt.circuit_state(), CircuitState::HalfOpen);
    assert_eq!(rt.try_acquire_circuit(clock.mono_now_ms()), CircuitAcquire::Rejected);

    // Client cancels probe -> probe token must be returned so instance does not deadlock in HalfOpen.
    rt.release_cancelled_probe();
    assert_eq!(rt.circuit_state(), CircuitState::HalfOpen);
    assert_eq!(rt.try_acquire_circuit(clock.mono_now_ms()), CircuitAcquire::HalfOpenProbe);

    // Probe succeeds -> closes circuit.
    rt.record_success();
    assert_eq!(rt.circuit_state(), CircuitState::Closed);
    assert_eq!(rt.try_acquire_circuit(clock.mono_now_ms()), CircuitAcquire::Allowed);
}

#[tokio::test]
async fn pool_load_view_classifies_preferred_fallback_and_quota_enforces_limits() {
    let clock = StateClock::manual(1_000, 1_700_000_000_000);
    let state = GatewayState::with_components(
        "gw-1",
        1,
        StateConfig::default(),
        clock.clone(),
        ModelAssetStore::with_loader(mock_loader(Arc::new(AtomicUsize::new(0)))),
    );
    let v1 = variant("kimi", "v1");
    let assets = vec![(v1.clone(), AssetSpec::new("/models/kimi"))];

    let mut instances = Vec::new();
    for i in 0..10 {
        instances.push(make_instance(
            &format!("p{i:02}"),
            &format!("10.0.0.{i}:5000"),
            InstanceRole::Prefill,
            v1.clone(),
            InstanceStatus::Serving,
        ));
    }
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
                instances,
                peers: vec![],
            },
        )
        .await;

    // p00..p05 healthy low load, p06..p07 overloaded KV (>92%), p08 unhealthy metrics, p09 open circuit.
    for i in 0..6 {
        let rt = state.runtime.instances.get(&format!("p{i:02}")).unwrap();
        rt.apply_remote_metrics(
            RemoteMetrics {
                running_reqs: i as u32,
                waiting_reqs: 0,
                active_tokens: 0,
                kv_cache_usage_bps: 3_000,
                ..Default::default()
            },
            clock.mono_now_ms(),
        );
    }
    for i in 6..8 {
        let rt = state.runtime.instances.get(&format!("p{i:02}")).unwrap();
        rt.apply_remote_metrics(
            RemoteMetrics {
                running_reqs: 10,
                waiting_reqs: 5,
                active_tokens: 0,
                kv_cache_usage_bps: 9_500,
                ..Default::default()
            },
            clock.mono_now_ms(),
        );
    }
    state
        .runtime
        .instances
        .get("p08")
        .unwrap()
        .mark_metrics_unhealthy();
    let cfg = CircuitConfig {
        failure_threshold: 1,
        open_duration_ms: 10_000,
    };
    state
        .runtime
        .instances
        .get("p09")
        .unwrap()
        .record_retryable_failure(clock.mono_now_ms(), &cfg);

    // p09 is Open during cooldown -> excluded from both preferred and fallback.
    state.refresh_pool_views();
    let view = state
        .runtime
        .pool_views
        .get(&v1, PoolRole::Prefill)
        .expect("prefill view built");
    assert_eq!(view.preferred_indices, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(view.fallback_indices, vec![6, 7]);
    assert_eq!(view.healthy_count, 8);
    assert_eq!(view.open_circuit_count, 1);
    assert!(view.p25_load_score <= view.median_load_score);

    // After Open cooldown expires, p09 must re-enter fallback_indices so control can probe recovery!
    clock.advance_ms(10_000);
    state.refresh_pool_views();
    let view_after = state
        .runtime
        .pool_views
        .get(&v1, PoolRole::Prefill)
        .expect("prefill view refreshed");
    assert_eq!(view_after.open_circuit_count, 0);
    assert!(view_after.fallback_indices.contains(&9));

    // QuotaStore enforces limits, rolls back on reject, and releases on drop.
    let p1 = state.runtime.quotas.try_acquire("kimi", &v1, 2, 1, 2).unwrap();
    let rej = state.runtime.quotas.try_acquire("kimi", &v1, 2, 1, 2);
    assert!(matches!(rej, Err(QuotaReject::ModelLimit { .. })));
    assert_eq!(state.runtime.quotas.global_inflight(), 1, "global rolled back on model reject");
    drop(p1);
    assert_eq!(state.runtime.quotas.global_inflight(), 0);
}

#[test]
fn peer_sync_session_migration_gap_catchup_clock_clamp_and_reboot_bootstrap() {
    let clock_a = StateClock::manual(10_000, 1_700_000_010_000);
    let clock_b = StateClock::manual(20_000, 1_700_000_010_000);
    let clock_c = StateClock::manual(0, 1_700_000_011_000);

    let cfg = StateConfig {
        sync: SyncConfig {
            max_clock_skew_ms: 3_000,
            ring: RingConfig {
                max_batches: 8,
                max_bytes: 1024 * 1024,
            },
            snapshot_chunk_records: 2,
        },
        session: SessionConfig {
            ttl_ms: 10_000,
            migration_cooldown_ms: 5_000,
            max_entries: 1000,
            outbound_queue_capacity: 64,
        },
        prefix: PrefixConfig {
            dense_block_size: 4,
            dense_max_blocks: 4,
            sparse_block_size: 8,
            sparse_max_blocks: 4,
            ..Default::default()
        },
        ..Default::default()
    };

    let gw_a = GatewayState::with_components(
        "gw-a",
        1001,
        cfg.clone(),
        clock_a.clone(),
        ModelAssetStore::with_loader(mock_loader(Arc::new(AtomicUsize::new(0)))),
    );
    let gw_b = GatewayState::with_components(
        "gw-b",
        2001,
        cfg.clone(),
        clock_b.clone(),
        ModelAssetStore::with_loader(mock_loader(Arc::new(AtomicUsize::new(0)))),
    );
    let gw_c = GatewayState::with_components(
        "gw-c",
        3001,
        cfg,
        clock_c.clone(),
        ModelAssetStore::with_loader(mock_loader(Arc::new(AtomicUsize::new(0)))),
    );

    let v1 = variant("kimi", "v1");
    let tokens: Vec<i32> = (0..16).collect();

    // 0. Empty ring pull_deltas_from(epoch, 0) must return empty vec (not RingGap).
    assert!(gw_a.sync.pull_deltas_from(gw_a.sync.boot_epoch(), 0).unwrap().is_empty());

    // 1. Batch seq=1: initial session placement + prefix record on GW-A.
    assert!(!gw_a.affinity.sessions.bind_local("kimi", "s1", v1.clone(), "p1".into(), clock_a.now()));
    gw_a.affinity.prefixes.record_local(&v1, &tokens, "p1", clock_a.now());
    let b1 = gw_a.sync.seal_next_batch(64).expect("batch 1");
    assert_eq!(b1.seq, 1);

    // GW-B ingests batch 1 -> sees s1 -> p1 and prefix depth 16, and does NOT echo back!
    assert_eq!(
        gw_b.sync.ingest_remote_batch(&b1, clock_b.now()),
        IngestOutcome::Applied {
            acked_seq: 1,
            peer_restarted: false
        }
    );
    assert!(gw_b.sync.seal_next_batch(64).is_none(), "remote merge must never echo");
    let got_b = gw_b.affinity.sessions.lookup("kimi", "s1", clock_b.now()).unwrap();
    assert_eq!(got_b.variant, v1);
    assert_eq!(got_b.instance_id, "p1");
    assert_eq!(gw_b.affinity.prefixes.match_prefix_depths(&v1, &tokens, clock_b.mono_now_ms()).get("p1"), Some(&16));

    // 2. Batch seq=2 (migrates s1 -> p2 WITHIN THE SAME MILLISECOND — must still advance LWW Stamp!)
    //    & seq=3 (adds s2 -> p3). Simulate network dropping seq=2!
    assert!(gw_a.affinity.sessions.bind_local("kimi", "s1", v1.clone(), "p2".into(), clock_a.now()));
    assert!(gw_a.affinity.sessions.lookup("kimi", "s1", clock_a.now()).unwrap().in_cooldown);
    let b2 = gw_a.sync.seal_next_batch(64).expect("batch 2");
    assert_eq!(b2.seq, 2);

    clock_a.advance_ms(100);
    gw_a.affinity.sessions.bind_local("kimi", "s2", v1.clone(), "p3".into(), clock_a.now());
    let b3 = gw_a.sync.seal_next_batch(64).expect("batch 3");
    assert_eq!(b3.seq, 3);

    // GW-B receives seq=3 before seq=2 -> GapDetected { expected_next_seq: 2 }.
    assert_eq!(
        gw_b.sync.ingest_remote_batch(&b3, clock_b.now()),
        IngestOutcome::GapDetected {
            acked_seq: 3,
            expected_next_seq: 2
        }
    );
    // GW-B pulls missing deltas from GW-A's DeltaRingBuffer starting at seq=2 and heals cleanly!
    let catchup = gw_a.sync.pull_deltas_from(gw_a.sync.boot_epoch(), 2).unwrap();
    assert_eq!(catchup.len(), 2);
    for batch in catchup {
        gw_b.sync.ingest_remote_batch(&batch, clock_b.now());
    }
    assert_eq!(
        gw_b.affinity.sessions.lookup("kimi", "s1", clock_b.now()).unwrap().instance_id,
        "p2"
    );
    assert_eq!(
        gw_b.affinity.sessions.lookup("kimi", "s2", clock_b.now()).unwrap().instance_id,
        "p3"
    );

    // 3. Clock skew protection: far-future remote stamp gets clamped.
    let mut skewed = (*b3).clone();
    skewed.seq = 4;
    skewed.records[0].stamp.wall_ts_ms = clock_b.wall_now_ms() + 120_000;
    gw_b.sync.ingest_remote_batch(&skewed, clock_b.now());
    assert!(gw_b.sync.stats().clock_skew_clamps >= 1);

    // 4. Reboot warm bootstrap: GW-C starts in Starting, pulls chunked snapshots from GW-A, then turns Ready.
    assert_eq!(gw_c.lifecycle(), LifecycleState::Starting);
    assert!(!gw_c.is_ready());
    let chunks = gw_a.sync.export_snapshots(None, clock_a.now());
    assert!(chunks.len() >= 2);
    for chunk in &chunks {
        gw_c.sync.import_snapshot_chunk(chunk, clock_c.now());
    }
    assert_eq!(
        gw_c.affinity.sessions.lookup("kimi", "s1", clock_c.now()).unwrap().instance_id,
        "p2"
    );
    assert_eq!(
        gw_c.affinity.prefixes.match_prefix_depths(&v1, &tokens, clock_c.mono_now_ms()).get("p1"),
        Some(&16)
    );
    gw_c.set_ready();
    assert!(gw_c.is_ready());
    gw_c.start_draining();
    assert_eq!(gw_c.lifecycle(), LifecycleState::Draining);
    assert!(!gw_c.is_ready());
}

#[test]
fn prefix_checkpoints_bounded_and_eviction_and_variant_unload_work() {
    let cfg = PrefixConfig::default();
    let v1 = variant("kimi", "v1");
    let huge_tokens: Vec<i32> = (0..100_000).collect();
    let cps = compute_prefix_checkpoints(&v1, &huge_tokens, &cfg);
    assert_eq!(cps.len(), 64, "dense(32) + sparse(32) capped at 64 checkpoints");
    assert_eq!(cps[0].token_end, 256);
    assert_eq!(cps[31].token_end, 8_192);
    assert_eq!(cps[32].token_end, 10_240);

    let clock = StateClock::manual(100, 1_700_000_000_000);
    let idx = laoyao_gateway::state::PrefixIndex::new("gw-1", cfg);
    idx.record_local(&v1, &huge_tokens[..1024], "p1", clock.now());
    idx.record_local(&v1, &huge_tokens[..512], "p2", clock.now());

    let depths = idx.match_prefix_depths(&v1, &huge_tokens[..2048], clock.mono_now_ms());
    assert_eq!(depths.get("p1"), Some(&1024));
    assert_eq!(depths.get("p2"), Some(&512));

    // Evicting p1's deepest blocks lowers its matched depth.
    let evict_hashes: Vec<u64> = cps[2..4].iter().map(|c| c.block_hash).collect();
    idx.apply_evict(&v1, &evict_hashes, "p1");
    let depths_after = idx.match_prefix_depths(&v1, &huge_tokens[..2048], clock.mono_now_ms());
    assert_eq!(depths_after.get("p1"), Some(&512));
}

#[tokio::test]
async fn real_kimi_k31_pro_deduplicates_assets_across_weight_versions() {
    let Some(dir) = [
        Path::new("/mnt/beegfs/models/Kimi-K3.1-Pro"),
        Path::new("/root/learn/models/Kimi-K3.1-Pro"),
    ]
    .into_iter()
    .find(|p| p.is_dir()) else {
        return;
    };
    let state = GatewayState::new("gw-real", StateConfig::default());
    let v1 = variant("kimi-k3.1-pro", "v1");
    let v2 = variant("kimi-k3.1-pro", "v2");
    let spec = AssetSpec::new(dir);
    let map = vec![(v1.clone(), spec.clone()), (v2.clone(), spec)];

    let rep = state
        .replace_topology(
            1,
            FullTopology {
                routes: vec![LogicalModelSpec {
                    logical_model: "kimi-k3.1-pro".into(),
                    default_variant: v1.clone(),
                    weighted_variants: vec![(v1.clone(), 50), (v2.clone(), 50)],
                    allow_explicit_version: true,
                    variant_assets: map,
                    created: 1,
                }],
                instances: vec![make_instance(
                    "p1",
                    "127.0.0.1:50051",
                    InstanceRole::Hybrid,
                    v1.clone(),
                    InstanceStatus::Serving,
                )],
                peers: vec![],
            },
        )
        .await;
    assert!(rep.applied);
    assert!(rep.failed_variants.is_empty());

    let snap = state.snapshot();
    assert_eq!(state.topology.assets().len(), 1);
    assert!(Arc::ptr_eq(
        &snap.variants[&v1].assets,
        &snap.variants[&v2].assets
    ));
}

#[test]
fn infer_load_json_and_hybrid_role_match_laoyao_infer_contract() {
    let raw = r#"{
        "version": 42,
        "timestamp_us": 1700000000000000,
        "healthy": true,
        "waiting_requests": 3,
        "active_requests": 8,
        "in_flight_steps": 2,
        "dram_free_pages": 7500,
        "dram_total_pages": 10000,
        "dram_used_ratio": 0.25,
        "domains": [
            {"domain_id": 0, "active_requests": 4, "active_tokens": 4096, "hbm_free_pages": 3000, "hbm_total_pages": 4000, "hbm_used_ratio": 0.25, "ema_step_latency_us": 12000.5},
            {"domain_id": 1, "active_requests": 4, "active_tokens": 6144, "hbm_free_pages": 400, "hbm_total_pages": 4000, "hbm_used_ratio": 0.90, "ema_step_latency_us": 24500.2}
        ]
    }"#;
    let payload: InferLoadPayload = serde_json::from_str(raw).unwrap();
    let rt = laoyao_gateway::state::InstanceRuntime::new();
    rt.apply_infer_load(&payload, 1000);
    let view = rt.load_view(1100, 5000);
    assert!(view.metrics_healthy);
    assert!(!view.metrics_stale);
    assert_eq!(view.effective_reqs, 11);
    assert_eq!(view.effective_tokens, 10_240);
    assert_eq!(view.kv_cache_usage_bps, 9000);
    assert_eq!(view.dram_usage_bps, 2500);
    assert_eq!(view.ema_step_latency_us, 24_500);

    // Unhealthy /load immediately flags metrics_healthy = false.
    let unhealthy: InferLoadPayload = serde_json::from_str(
        r#"{"healthy": false, "waiting_requests": 0, "active_requests": 0, "dram_used_ratio": 0.0, "domains": []}"#,
    )
    .unwrap();
    rt.apply_infer_load(&unhealthy, 1200);
    assert!(!rt.load_view(1200, 5000).metrics_healthy);

    // Corrupted/incomplete /load JSON must fail fast instead of defaulting to healthy & idle.
    assert!(serde_json::from_str::<InferLoadPayload>("{}").is_err());

    // Role strictly matches laoyaoInfer ("hybrid", no silent legacy alias).
    assert_eq!(serde_json::from_str::<InstanceRole>("\"hybrid\"").unwrap(), InstanceRole::Hybrid);
    assert!(serde_json::from_str::<InstanceRole>("\"unified\"").is_err());

    // LogicalModelSpec round-trips cleanly through JSON for etcd /routes/ interoperability.
    let v1 = variant("kimi", "v1");
    let route = LogicalModelSpec {
        logical_model: "kimi".into(),
        default_variant: v1.clone(),
        weighted_variants: vec![(v1.clone(), 100)],
        allow_explicit_version: true,
        variant_assets: vec![(v1.clone(), AssetSpec::new("/models/kimi"))],
        created: 1700000000,
    };
    let encoded = serde_json::to_vec(&route).expect("LogicalModelSpec must serialize to JSON");
    let decoded: LogicalModelSpec = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded.logical_model, "kimi");
    assert_eq!(decoded.variant_assets.len(), 1);
}

#[test]
fn prefix_checkpoints_mix_multimodal_hashes_to_prevent_same_resolution_collisions() {
    let v = variant("kimi-k3.1-pro", "v1");
    let cfg = PrefixConfig {
        dense_block_size: 64,
        dense_max_blocks: 8,
        ..Default::default()
    };
    let mut tokens = vec![100i32; 256];
    for t in &mut tokens[32..96] {
        *t = 163_605;
    }

    let img_a = vec![MultimodalSpanRef {
        offset: 32,
        length: 64,
        mm_hash: [0xAA; 32],
    }];
    let img_b = vec![MultimodalSpanRef {
        offset: 32,
        length: 64,
        mm_hash: [0xBB; 32],
    }];

    let cp_text = compute_prefix_checkpoints(&v, &tokens, &cfg);
    let cp_a = compute_prefix_checkpoints_with_mm(&v, &tokens, &img_a, &cfg);
    let cp_a_dup = compute_prefix_checkpoints_with_mm(&v, &tokens, &img_a, &cfg);
    let cp_b = compute_prefix_checkpoints_with_mm(&v, &tokens, &img_b, &cfg);

    assert_eq!(cp_a, cp_a_dup);
    assert_ne!(cp_a[0].block_hash, cp_text[0].block_hash);
    assert_ne!(cp_a[0].block_hash, cp_b[0].block_hash);
    assert_ne!(cp_a[1].block_hash, cp_b[1].block_hash);
}

#[test]
fn audit_regression_half_open_raii_guard_sync_cursor_weight_norm_and_telemetry_cap() {
    // #36: Generation-tagged RAII `LoadGuard` releases HalfOpen probe on unhandled drop
    // WITHOUT interfering with a subsequent probe's generation.
    let clock = StateClock::manual(1_000, 1_000);
    let rt = Arc::new(InstanceRuntime::new());
    let cfg = CircuitConfig {
        failure_threshold: 1,
        open_duration_ms: 5_000,
    };
    rt.record_retryable_failure(clock.mono_now_ms(), &cfg);
    assert_eq!(rt.circuit_state(), CircuitState::Open);
    clock.advance_ms(5_000);

    // Probe 1 claimed -> concurrent Probe 2 rejected -> Probe 1 drops without report_outcome -> slot freed!
    let g1 = rt
        .try_acquire_guarded(10, clock.mono_now_ms())
        .expect("probe 1 must succeed after cooldown");
    assert_eq!(rt.circuit_state(), CircuitState::HalfOpen);
    assert!(rt.try_acquire_guarded(10, clock.mono_now_ms()).is_none());
    drop(g1);

    // Probe 2 now claims slot; even if Probe 2 explicitly releases early and Probe 3 claims,
    // dropping Probe 2 later MUST NOT release Probe 3's active probe slot!
    let g2 = rt
        .try_acquire_guarded(10, clock.mono_now_ms())
        .expect("probe 2 must succeed after g1 drop");
    rt.release_cancelled_probe();
    let g3 = rt
        .try_acquire_guarded(10, clock.mono_now_ms())
        .expect("probe 3 claims slot after explicit release");
    drop(g2); // stale generation: must NOT disturb g3!
    assert!(
        rt.try_acquire_guarded(10, clock.mono_now_ms()).is_none(),
        "dropping stale probe guard must not release active probe 3"
    );
    drop(g3);
    assert!(
        rt.try_acquire_guarded(10, clock.mono_now_ms()).is_some(),
        "dropping active probe 3 must release slot"
    );

    // P2 #1: SyncHub advances past concurrently-seen out-of-order seqs on PullSnapshot heal
    // and never rolls back to an older `boot_epoch`.
    let hub = SyncHub::new("gw-b".into(), 10, SyncConfig::default());
    let snap_clock = clock.now();
    let mk_batch = |epoch: u64, seq: u64| DeltaBatch {
        origin_node_id: "gw-a".into(),
        boot_epoch: epoch,
        seq,
        records: Vec::new(),
    };
    assert!(matches!(
        hub.ingest_remote_batch(&mk_batch(100, 1), snap_clock),
        IngestOutcome::Applied { acked_seq: 1, .. }
    ));
    // Gap at seq 5 (expected 2), followed by concurrent live seqs 6..=8 while PullSnapshot runs.
    assert!(matches!(
        hub.ingest_remote_batch(&mk_batch(100, 5), snap_clock),
        IngestOutcome::GapDetected { acked_seq: 5, expected_next_seq: 2 }
    ));
    let _ = hub.ingest_remote_batch(&mk_batch(100, 8), snap_clock);
    // PullSnapshot completes passing old trigger `healed_seq = 5`: cursor must jump to `max(5, 8) = 8`!
    hub.advance_peer_cursor("gw-a", 100, 5);
    assert!(
        matches!(
            hub.ingest_remote_batch(&mk_batch(100, 9), snap_clock),
            IngestOutcome::Applied { acked_seq: 9, .. }
        ),
        "seq 9 must apply directly without re-triggering GapDetected loop"
    );
    // Peer restarts at epoch 200; stale catchup for epoch 100 must NOT roll back epoch 200!
    assert!(matches!(
        hub.ingest_remote_batch(&mk_batch(200, 1), snap_clock),
        IngestOutcome::Applied { peer_restarted: true, .. }
    ));
    hub.advance_peer_cursor("gw-a", 100, 99);
    assert!(matches!(
        hub.ingest_remote_batch(&mk_batch(200, 2), snap_clock),
        IngestOutcome::Applied { acked_seq: 2, peer_restarted: false }
    ));

    // P2 #6: PoolLoadView::build normalizes load scores by instance weight.
    let rt_light = InstanceRuntime::new();
    let rt_heavy = InstanceRuntime::new();
    rt_light.apply_remote_metrics(RemoteMetrics { running_reqs: 4, ..Default::default() }, clock.mono_now_ms());
    rt_heavy.apply_remote_metrics(RemoteMetrics { running_reqs: 4, ..Default::default() }, clock.mono_now_ms());
    let pv = PoolLoadView::build(
        1,
        [(&rt_light, 200u32), (&rt_heavy, 200u32)],
        clock.mono_now_ms(),
        &PoolThresholds::default(),
    );
    // 4 reqs * 100 = 400; weight 200 -> 400 * 100 / 200 = 200.
    assert_eq!(pv.p25_load_score, 200);

    // P2 #5: RequestTelemetry bounds total `(model, version)` series count.
    let telemetry = RequestTelemetry::new();
    for i in 0..400 {
        telemetry.record_outcome(&format!("evil-model-{i}"), "v1", 404, "not_found");
    }
    let mut prom = String::new();
    telemetry.render_prometheus(&mut prom);
    assert!(prom.contains("model=\"_other\",version=\"_other\""));
    assert!(
        !prom.contains("evil-model-350"),
        "series beyond cap must collapse into _other bucket"
    );
}
