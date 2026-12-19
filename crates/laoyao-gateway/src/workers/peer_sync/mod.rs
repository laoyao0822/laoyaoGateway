pub mod client;
pub mod codec;
pub mod server;

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use laoyao_proto::sync::v1::peer_sync_service_server::PeerSyncServiceServer;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_stream::wrappers::TcpListenerStream;
use tokio_util::sync::CancellationToken;

use crate::state::GatewayState;
use crate::workers::peer_sync::client::PeerPushHandle;
use crate::workers::peer_sync::server::PeerSyncServerImpl;

pub use client::{bootstrap_from_peers, catchup_from_peer, pull_snapshot_from_peer, BootstrapReport};

#[derive(Debug, Clone, Copy)]
pub struct PeerSyncConfig {
    pub flush_interval: Duration,
    pub max_batch_records: usize,
    pub bootstrap_timeout: Duration,
    pub snapshot_chunk_size: usize,
    pub connect_timeout: Duration,
}

impl Default for PeerSyncConfig {
    fn default() -> Self {
        Self {
            flush_interval: Duration::from_millis(15),
            max_batch_records: 512,
            bootstrap_timeout: Duration::from_millis(500),
            snapshot_chunk_size: 256,
            connect_timeout: Duration::from_secs(2),
        }
    }
}

/// Bind and spawn the internal `PeerSyncService` gRPC server (returns actual bound address).
pub async fn spawn_peer_sync_server(
    listen_addr: &str,
    state: Arc<GatewayState>,
    cfg: PeerSyncConfig,
    cancel: CancellationToken,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    let listener = TcpListener::bind(listen_addr)
        .await
        .map_err(|e| format!("bind peer_sync_listen_addr '{listen_addr}' failed: {e}"))?;
    let bound_addr = listener
        .local_addr()
        .map_err(|e| format!("peer_sync local_addr failed: {e}"))?;
    let svc = PeerSyncServerImpl::new(
        state,
        cfg.snapshot_chunk_size,
        cfg.connect_timeout,
        cancel.clone(),
    );

    let handle = tokio::spawn(async move {
        let res = tonic::transport::Server::builder()
            .http2_keepalive_interval(Some(Duration::from_secs(10)))
            .http2_keepalive_timeout(Some(Duration::from_secs(5)))
            .add_service(PeerSyncServiceServer::new(svc))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                cancel.cancelled().await;
            })
            .await;
        if let Err(err) = res {
            tracing::error!(%err, "PeerSyncService server exited with error");
        }
    });
    Ok((bound_addr, handle))
}

/// Periodically seals outbound `SyncHub` delta batches and fans them out to all active peer gateways.
pub async fn run_peer_fanout(
    state: Arc<GatewayState>,
    cfg: PeerSyncConfig,
    cancel: CancellationToken,
) {
    let mut peers: HashMap<String, PeerPushHandle> = HashMap::new();
    let mut ticker = tokio::time::interval(cfg.flush_interval.max(Duration::from_millis(1)));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            _ = ticker.tick() => {
                reconcile_peers(&state, &mut peers, cfg.connect_timeout, &cancel);
                if let Some(batch) = state.sync.seal_next_batch(cfg.max_batch_records) {
                    for handle in peers.values() {
                        handle.try_push(batch.clone());
                    }
                }
            }
        }
    }

    for handle in peers.values() {
        handle.stop();
    }
}

fn reconcile_peers(
    state: &GatewayState,
    handles: &mut HashMap<String, PeerPushHandle>,
    connect_timeout: Duration,
    cancel: &CancellationToken,
) {
    let snap = state.snapshot();
    let mut wanted = HashSet::with_capacity(snap.peers.len());

    for peer in &snap.peers {
        if peer.node_id == state.node_id || peer.sync_grpc_addr.is_empty() {
            continue;
        }
        wanted.insert(peer.node_id.clone());
        let needs_spawn = handles
            .get(&peer.node_id)
            .map_or(true, |h| h.addr != peer.sync_grpc_addr);
        if needs_spawn {
            if let Some(old) = handles.remove(&peer.node_id) {
                old.stop();
            }
            handles.insert(
                peer.node_id.clone(),
                PeerPushHandle::spawn(
                    peer.node_id.clone(),
                    peer.sync_grpc_addr.clone(),
                    connect_timeout,
                    cancel,
                ),
            );
        }
    }

    handles.retain(|id, handle| {
        if wanted.contains(id) {
            true
        } else {
            handle.stop();
            false
        }
    });
}
