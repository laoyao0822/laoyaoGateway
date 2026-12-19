use std::sync::Arc;
use std::time::Duration;

use laoyao_proto::sync::v1 as wire;
use laoyao_proto::sync::v1::peer_sync_service_client::PeerSyncServiceClient;
use tokio::sync::{mpsc, Notify};
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::transport::{Channel, Endpoint};
use tonic::Code;

use crate::state::{DeltaBatch, GatewayState};
use crate::workers::peer_sync::codec::{batch_from_wire, batch_to_wire, chunk_from_wire};

fn normalize_uri(addr: &str) -> String {
    if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.to_string()
    } else {
        format!("http://{addr}")
    }
}

async fn connect_peer(
    addr: &str,
    connect_timeout: Duration,
) -> Result<PeerSyncServiceClient<Channel>, String> {
    let uri = normalize_uri(addr);
    let ep = Endpoint::from_shared(uri.clone())
        .map_err(|e| format!("invalid peer sync uri '{uri}': {e}"))?
        .connect_timeout(connect_timeout)
        .http2_keep_alive_interval(Duration::from_secs(10))
        .keep_alive_timeout(Duration::from_secs(5))
        .tcp_nodelay(true);
    let ch = ep
        .connect()
        .await
        .map_err(|e| format!("connect peer '{uri}' failed: {e}"))?;
    Ok(PeerSyncServiceClient::new(ch))
}

#[derive(Debug, Default, Clone, Copy)]
pub struct BootstrapReport {
    pub attempted_peers: usize,
    pub recovered_chunks: usize,
    pub recovered_records: usize,
    pub succeeded: bool,
}

/// Reboot warm recovery: pull affinity snapshot chunks from the oldest `Ready` peer gateway
/// within `total_timeout`. Returns immediately (0ms) on cold cluster boot when no Ready peer exists.
pub async fn bootstrap_from_peers(
    state: &Arc<GatewayState>,
    total_timeout: Duration,
    chunk_size: usize,
) -> BootstrapReport {
    let snap = state.snapshot();
    let candidates: Vec<(String, String)> = snap
        .bootstrap_peers(&state.node_id)
        .into_iter()
        .filter(|p| !p.sync_grpc_addr.is_empty())
        .map(|p| (p.node_id.clone(), p.sync_grpc_addr.clone()))
        .collect();

    if candidates.is_empty() {
        return BootstrapReport::default();
    }

    let deadline = tokio::time::Instant::now() + total_timeout;
    let total_peers = candidates.len();
    let mut report = BootstrapReport::default();

    for (idx, (peer_id, addr)) in candidates.into_iter().enumerate() {
        let Some(remaining) = deadline.checked_duration_since(tokio::time::Instant::now()) else {
            tracing::warn!(
                timeout_ms = total_timeout.as_millis(),
                "peer warm bootstrap timed out; proceeding with partial/empty affinity"
            );
            break;
        };
        if remaining.is_zero() {
            break;
        }
        // Give each peer a fair slice so one hung peer cannot starve subsequent healthy peers.
        let peers_left = (total_peers - idx) as u32;
        let per_peer = (remaining / peers_left)
            .max(Duration::from_millis(150))
            .min(remaining);

        report.attempted_peers += 1;
        match pull_snapshot_from_peer(state, &addr, &[], chunk_size, per_peer).await {
            Ok((chunks, records)) => {
                report.recovered_chunks = chunks;
                report.recovered_records = records;
                report.succeeded = true;
                tracing::info!(
                    peer = %peer_id,
                    addr = %addr,
                    chunks,
                    records,
                    "warm-bootstrapped affinity snapshot from peer gateway"
                );
                return report;
            }
            Err(err) => {
                tracing::warn!(
                    peer = %peer_id,
                    addr = %addr,
                    %err,
                    "peer snapshot bootstrap failed; trying next Ready peer"
                );
            }
        }
    }
    report
}

pub async fn pull_snapshot_from_peer(
    state: &Arc<GatewayState>,
    addr: &str,
    domains: &[String],
    chunk_size: usize,
    timeout: Duration,
) -> Result<(usize, usize), String> {
    let fut = async {
        let mut client = connect_peer(addr, timeout).await?;
        let resp = client
            .pull_snapshot(wire::PullSnapshotRequest {
                domains: domains.to_vec(),
                chunk_size: chunk_size.min(u32::MAX as usize) as u32,
            })
            .await
            .map_err(|e| format!("PullSnapshot RPC failed: {e}"))?;

        let mut stream = resp.into_inner();
        let mut chunks = 0;
        let mut records = 0;
        while let Some(raw) = stream
            .message()
            .await
            .map_err(|e| format!("PullSnapshot stream error: {e}"))?
        {
            let chunk = chunk_from_wire(raw);
            records += chunk.records.len();
            chunks += 1;
            state.sync.import_snapshot_chunk(&chunk, state.now());
        }
        Ok((chunks, records))
    };
    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| format!("PullSnapshot timed out after {}ms on {addr}", timeout.as_millis()))?
}

/// Gap recovery: try `PullDeltas` from sender's ring buffer; on `OutOfRange` fall back to `PullSnapshot`
/// and advance the peer's cursor to `healed_seq` so the gap stops re-triggering.
#[allow(clippy::too_many_arguments)]
pub async fn catchup_from_peer(
    state: &Arc<GatewayState>,
    origin_node_id: &str,
    addr: &str,
    boot_epoch: u64,
    from_seq: u64,
    healed_seq: u64,
    chunk_size: usize,
    timeout: Duration,
) -> Result<usize, String> {
    let fut = async {
        let mut client = connect_peer(addr, timeout).await?;
        match client
            .pull_deltas(wire::PullDeltasRequest {
                boot_epoch,
                from_seq,
            })
            .await
        {
            Ok(resp) => {
                let mut stream = resp.into_inner();
                let mut applied = 0;
                while let Some(raw) = stream
                    .message()
                    .await
                    .map_err(|e| format!("PullDeltas stream error: {e}"))?
                {
                    let batch = batch_from_wire(raw);
                    state.sync.ingest_remote_batch(&batch, state.now());
                    applied += 1;
                }
                if healed_seq > 0 {
                    state
                        .sync
                        .advance_peer_cursor(origin_node_id, boot_epoch, healed_seq);
                }
                Ok(applied)
            }
            Err(status) if status.code() == Code::OutOfRange => {
                let (_, records) =
                    pull_snapshot_from_peer(state, addr, &[], chunk_size, timeout).await?;
                if healed_seq > 0 {
                    state
                        .sync
                        .advance_peer_cursor(origin_node_id, boot_epoch, healed_seq);
                }
                Ok(records)
            }
            Err(status) => Err(format!("PullDeltas RPC failed: {status}")),
        }
    };
    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| format!("peer catchup timed out after {}ms on {addr}", timeout.as_millis()))?
}

/// Non-blocking handle to one peer gateway's isolated push task.
pub struct PeerPushHandle {
    pub addr: String,
    tx: mpsc::Sender<Arc<DeltaBatch>>,
    reset: Arc<Notify>,
    cancel: CancellationToken,
}

impl PeerPushHandle {
    pub fn spawn(
        peer_id: String,
        addr: String,
        connect_timeout: Duration,
        parent_cancel: &CancellationToken,
    ) -> Self {
        let (tx, rx) = mpsc::channel(64);
        let reset = Arc::new(Notify::new());
        let cancel = parent_cancel.child_token();

        let task_addr = addr.clone();
        let task_reset = reset.clone();
        let task_cancel = cancel.clone();
        tokio::spawn(async move {
            run_peer_pusher(peer_id, task_addr, rx, task_reset, connect_timeout, task_cancel).await;
        });

        Self {
            addr,
            tx,
            reset,
            cancel,
        }
    }

    /// Non-blocking fanout: if this peer is slow and its queue is full, reset only this peer's stream.
    pub fn try_push(&self, batch: Arc<DeltaBatch>) {
        if self.tx.try_send(batch).is_err() {
            self.reset.notify_one();
        }
    }

    pub fn stop(&self) {
        self.cancel.cancel();
    }
}

async fn run_peer_pusher(
    peer_id: String,
    addr: String,
    mut rx: mpsc::Receiver<Arc<DeltaBatch>>,
    reset: Arc<Notify>,
    connect_timeout: Duration,
    cancel: CancellationToken,
) {
    let mut backoff_ms: u64 = 200;
    while !cancel.is_cancelled() {
        let mut client = match connect_peer(&addr, connect_timeout).await {
            Ok(c) => {
                backoff_ms = 200;
                c
            }
            Err(err) => {
                tracing::debug!(peer = %peer_id, %addr, %err, "peer sync connect retry");
                // Drain stale buffered batches while disconnected; peer catches up via PullDeltas.
                while rx.try_recv().is_ok() {}
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
                }
                backoff_ms = (backoff_ms * 2).min(2_000);
                continue;
            }
        };

        let (out_tx, out_rx) = mpsc::channel::<wire::DeltaBatch>(32);
        let resp = match client.stream_deltas(ReceiverStream::new(out_rx)).await {
            Ok(r) => r,
            Err(err) => {
                tracing::debug!(peer = %peer_id, %addr, %err, "StreamDeltas open failed");
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
                }
                backoff_ms = (backoff_ms * 2).min(2_000);
                continue;
            }
        };
        let mut ack_stream = resp.into_inner();
        let stream_started = tokio::time::Instant::now();

        loop {
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = reset.notified() => {
                    tracing::warn!(peer = %peer_id, %addr, "slow peer buffer saturated; resetting stream");
                    while rx.try_recv().is_ok() {}
                    break;
                }
                ack = ack_stream.message() => match ack {
                    Ok(Some(_)) => {}
                    Ok(None) | Err(_) => break,
                },
                maybe_batch = rx.recv() => match maybe_batch {
                    Some(batch) => {
                        match out_tx.try_send(batch_to_wire(&batch)) {
                            Ok(()) => {}
                            Err(mpsc::error::TrySendError::Full(_)) => {
                                tracing::warn!(peer = %peer_id, %addr, "peer outbound channel saturated; resetting stream");
                                while rx.try_recv().is_ok() {}
                                break;
                            }
                            Err(mpsc::error::TrySendError::Closed(_)) => break,
                        }
                    }
                    None => return,
                }
            }
        }

        if stream_started.elapsed() >= Duration::from_secs(5) {
            backoff_ms = 200;
        }
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
        }
        backoff_ms = (backoff_ms * 2).min(2_000);
    }
}
