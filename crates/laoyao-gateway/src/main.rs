use std::sync::Arc;

use laoyao_gateway::config::{GatewayConfig, TopologyModeConfig};
use laoyao_gateway::control::GatewayControlPlane;
use laoyao_gateway::execution::ingress::{build_router, ApiKeyAuth, IngressState};
use laoyao_gateway::execution::pipeline::{PipelineOrchestrator, TextRunner};
use laoyao_gateway::execution::transport::GrpcInferClient;
use laoyao_gateway::state::{GatewayState, PeerGateway, PeerLifecycle};
use laoyao_gateway::workers::discovery::{
    EtcdTopologySource, StaticTopologySource, TopologySource,
};
use laoyao_gateway::workers::maintenance::{build_admin_router, build_metrics_router};
use laoyao_gateway::workers::peer_sync::spawn_peer_sync_server;
use laoyao_gateway::workers::{BackgroundWorkers, WorkersConfig};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

fn parse_config_path() -> Result<String, String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-c" | "--config" => {
                return args
                    .next()
                    .ok_or_else(|| "missing path after --config".to_string());
            }
            "-h" | "--help" => {
                println!("Usage: laoyao-gateway --config <path/to/gateway.toml>");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    std::env::var("LAOYAO_GATEWAY_CONFIG").map_err(|_| {
        "config file required: pass --config <path> or set LAOYAO_GATEWAY_CONFIG".to_string()
    })
}

fn spawn_shutdown_watcher() -> tokio::sync::oneshot::Receiver<()> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    #[cfg(unix)]
    let term_sig = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    tokio::spawn(async move {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async move {
            if let Some(mut sig) = term_sig {
                sig.recv().await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();

        tokio::select! {
            _ = ctrl_c => tracing::info!("received SIGINT"),
            _ = terminate => tracing::info!("received SIGTERM"),
        }
        let _ = tx.send(());
    });
    rx
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    if let Err(err) = run().await {
        tracing::error!(error = %err, "laoyao-gateway fatal error");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let shutdown_rx = spawn_shutdown_watcher();
    let cfg_path = parse_config_path()?;
    let cfg = GatewayConfig::load_file(&cfg_path).map_err(|e| e.to_string())?;
    let control_cfg = cfg.to_control_config().map_err(|e| e.to_string())?;
    let workers_cfg = WorkersConfig::from(&cfg.workers);

    let state = Arc::new(GatewayState::new(cfg.node_id.clone(), cfg.to_state_config()));
    let control = Arc::new(GatewayControlPlane::new(state.clone(), control_cfg));
    let client = Arc::new(GrpcInferClient::new(cfg.to_transport_config()));
    let channel_pool = client.pool().clone();
    let text_runner = Arc::new(
        TextRunner::new(cfg.to_text_runner_config())
            .map_err(|e| format!("init text runner failed: {e}"))?,
    );
    let orchestrator = Arc::new(
        PipelineOrchestrator::new(control, client, text_runner, cfg.to_pipeline_config())
            .with_telemetry(state.telemetry.clone()),
    );

    let cancel = CancellationToken::new();

    // 1. Bind & spawn optional internal PeerSyncService gRPC server before opening `/ready`.
    let mut peer_sync_task = None;
    let peer_sync_enabled = cfg.peer_sync_listen_addr.is_some();
    if let Some(peer_addr) = &cfg.peer_sync_listen_addr {
        let (bound, handle) = spawn_peer_sync_server(
            peer_addr,
            state.clone(),
            workers_cfg.peer_sync,
            cancel.clone(),
        )
        .await?;
        tracing::info!(addr = %bound, "PeerSyncService gRPC listening");
        peer_sync_task = Some(handle);
    }

    // 2. Bind & spawn public HTTP server (and optional internal-only admin server).
    let mut public_app = build_router(Arc::new(IngressState {
        orchestrator,
        auth: Arc::new(ApiKeyAuth::from_keys(cfg.api_keys.clone())),
        config: cfg.to_ingress_config(),
    }));
    let mut admin_task = None;
    if let Some(admin_addr) = &cfg.admin_listen_addr {
        let admin_listener = TcpListener::bind(admin_addr)
            .await
            .map_err(|e| format!("bind admin_listen_addr '{admin_addr}' failed: {e}"))?;
        let bound_admin = admin_listener.local_addr().map_err(|e| e.to_string())?;
        tracing::info!(addr = %bound_admin, "admin ops HTTP listening (/health, /ready, /metrics)");
        let admin_app = build_admin_router(state.clone());
        let admin_cancel = cancel.clone();
        admin_task = Some(tokio::spawn(async move {
            let _ = axum::serve(admin_listener, admin_app)
                .with_graceful_shutdown(async move { admin_cancel.cancelled().await })
                .await;
        }));
    } else {
        public_app = public_app.merge(build_metrics_router(state.clone()));
    }

    let public_listener = TcpListener::bind(&cfg.listen_addr)
        .await
        .map_err(|e| format!("bind listen_addr '{}' failed: {e}", cfg.listen_addr))?;
    let bound_public = public_listener.local_addr().map_err(|e| e.to_string())?;
    tracing::info!(addr = %bound_public, node_id = %cfg.node_id, "HTTP ingress listening (Starting)");
    let http_cancel = cancel.clone();
    let http_task = tokio::spawn(async move {
        let _ = axum::serve(public_listener, public_app)
            .with_graceful_shutdown(async move { http_cancel.cancelled().await })
            .await;
    });

    // 3. Build topology source and execute 4-step startup warmup before transitioning to Ready.
    let started_at_ms = state.clock().wall_now_ms();
    let advertise_peer = cfg.effective_peer_advertise_addr().unwrap_or_default();
    let discovery: Arc<dyn TopologySource> = match &cfg.topology {
        TopologyModeConfig::Static(st) => {
            let self_peer = (!advertise_peer.is_empty()).then(|| PeerGateway {
                node_id: cfg.node_id.clone(),
                sync_grpc_addr: advertise_peer.clone(),
                lifecycle: PeerLifecycle::Ready,
                started_at_ms,
            });
            Arc::new(StaticTopologySource::from_config(st, self_peer)?)
        }
        TopologyModeConfig::Etcd(etcd_cfg) => Arc::new(EtcdTopologySource::new(
            etcd_cfg.clone(),
            cfg.node_id.clone(),
            advertise_peer,
            started_at_ms,
        )),
    };

    let workers = BackgroundWorkers::start(
        state.clone(),
        discovery,
        channel_pool,
        peer_sync_enabled,
        workers_cfg,
        cancel.clone(),
    )
    .await?;

    tracing::info!(
        node_id = %cfg.node_id,
        revision = state.snapshot().revision,
        "laoyao-gateway warmup complete; status=Ready"
    );

    // 4. Wait for SIGINT/SIGTERM and execute graceful drain + orderly shutdown.
    let _ = shutdown_rx.await;
    tracing::info!("initiating graceful drain and shutdown");
    workers.drain_and_shutdown().await;

    // Bound final server join so stalled SSE / peer streams cannot block process exit indefinitely.
    let join_grace = std::time::Duration::from_secs(5);
    async fn join_bounded(name: &str, handle: tokio::task::JoinHandle<()>, grace: std::time::Duration) {
        let abort_handle = handle.abort_handle();
        if tokio::time::timeout(grace, handle).await.is_err() {
            tracing::warn!(server = name, "forcing server task abort after shutdown grace");
            abort_handle.abort();
        }
    }
    join_bounded("http", http_task, join_grace).await;
    if let Some(h) = admin_task {
        join_bounded("admin", h, join_grace).await;
    }
    if let Some(h) = peer_sync_task {
        join_bounded("peer_sync", h, join_grace).await;
    }
    tracing::info!("laoyao-gateway exited cleanly");
    Ok(())
}
