use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use laoyao_proto::sync::v1 as wire;
use laoyao_proto::sync::v1::peer_sync_service_server::PeerSyncService;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::Stream;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status, Streaming};

use crate::state::{GatewayState, IngestOutcome};
use crate::workers::peer_sync::client::catchup_from_peer;
use crate::workers::peer_sync::codec::{batch_from_wire, batch_to_wire, chunk_to_wire};

pub struct PeerSyncServerImpl {
    state: Arc<GatewayState>,
    catchup_chunk_size: usize,
    catchup_timeout: Duration,
    cancel: CancellationToken,
    /// Deduplicates concurrent gap catch-up tasks per origin peer.
    catchup_inflight: Arc<Mutex<HashSet<String>>>,
}

impl PeerSyncServerImpl {
    pub fn new(
        state: Arc<GatewayState>,
        catchup_chunk_size: usize,
        catchup_timeout: Duration,
        cancel: CancellationToken,
    ) -> Self {
        Self {
            state,
            catchup_chunk_size: catchup_chunk_size.max(1),
            catchup_timeout,
            cancel,
            catchup_inflight: Arc::new(Mutex::new(HashSet::new())),
        }
    }
}

struct CatchupGuard {
    inflight: Arc<Mutex<HashSet<String>>>,
    peer_id: String,
}

impl Drop for CatchupGuard {
    fn drop(&mut self) {
        self.inflight.lock().unwrap().remove(&self.peer_id);
    }
}

#[async_trait]
impl PeerSyncService for PeerSyncServerImpl {
    type StreamDeltasStream =
        Pin<Box<dyn Stream<Item = Result<wire::DeltaAck, Status>> + Send + 'static>>;
    type PullDeltasStream =
        Pin<Box<dyn Stream<Item = Result<wire::DeltaBatch, Status>> + Send + 'static>>;
    type PullSnapshotStream =
        Pin<Box<dyn Stream<Item = Result<wire::SnapshotChunk, Status>> + Send + 'static>>;

    async fn stream_deltas(
        &self,
        request: Request<Streaming<wire::DeltaBatch>>,
    ) -> Result<Response<Self::StreamDeltasStream>, Status> {
        let mut inbound = request.into_inner();
        let (tx, rx) = mpsc::channel(32);
        let state = self.state.clone();
        let chunk_size = self.catchup_chunk_size;
        let timeout = self.catchup_timeout;
        let inflight = self.catchup_inflight.clone();
        let cancel = self.cancel.clone();

        tokio::spawn(async move {
            loop {
                let raw = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    msg = inbound.message() => match msg {
                        Ok(Some(raw)) => raw,
                        Ok(None) | Err(_) => break,
                    },
                };
                let batch = batch_from_wire(raw);
                let outcome = state.sync.ingest_remote_batch(&batch, state.now());
                let expected_next_seq = match outcome {
                    IngestOutcome::GapDetected {
                        acked_seq,
                        expected_next_seq,
                    } => {
                        let origin = batch.origin_node_id.clone();
                        let peer_addr = state
                            .snapshot()
                            .peers
                            .iter()
                            .find(|p| p.node_id == origin && !p.sync_grpc_addr.is_empty())
                            .map(|p| p.sync_grpc_addr.clone());

                        // Spawn at most one catch-up task per peer to prevent catch-up storms.
                        if let Some(peer_addr) = peer_addr {
                            if inflight.lock().unwrap().insert(origin.clone()) {
                                let guard = CatchupGuard {
                                    inflight: inflight.clone(),
                                    peer_id: origin.clone(),
                                };
                                let st = state.clone();
                                let epoch = batch.boot_epoch;
                                tokio::spawn(async move {
                                    let _guard = guard;
                                    match catchup_from_peer(
                                        &st,
                                        &origin,
                                        &peer_addr,
                                        epoch,
                                        expected_next_seq,
                                        acked_seq,
                                        chunk_size,
                                        timeout,
                                    )
                                    .await
                                    {
                                        Ok(_) => {}
                                        Err(err) => {
                                            tracing::warn!(%peer_addr, epoch, expected_next_seq, %err, "peer gap catchup failed");
                                        }
                                    }
                                });
                            }
                        }
                        expected_next_seq
                    }
                    _ => 0,
                };

                let ack = wire::DeltaAck {
                    origin_node_id: batch.origin_node_id,
                    boot_epoch: batch.boot_epoch,
                    acked_seq: batch.seq,
                    expected_next_seq,
                };
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    res = tx.send(Ok(ack)) => {
                        if res.is_err() {
                            break;
                        }
                    }
                }
            }
        });

        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn pull_deltas(
        &self,
        request: Request<wire::PullDeltasRequest>,
    ) -> Result<Response<Self::PullDeltasStream>, Status> {
        let req = request.into_inner();
        let batches = self
            .state
            .sync
            .pull_deltas_from(req.boot_epoch, req.from_seq)
            .map_err(|_| Status::out_of_range("delta ring gap; pull snapshot instead"))?;

        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            for batch in batches {
                if tx.send(Ok(batch_to_wire(&batch))).await.is_err() {
                    break;
                }
            }
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn pull_snapshot(
        &self,
        request: Request<wire::PullSnapshotRequest>,
    ) -> Result<Response<Self::PullSnapshotStream>, Status> {
        let req = request.into_inner();
        let filter = (!req.domains.is_empty()).then_some(req.domains.as_slice());
        let chunks = self.state.sync.export_snapshots_with_chunk_size(
            filter,
            self.state.now(),
            req.chunk_size as usize,
        );

        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            for chunk in chunks {
                if tx.send(Ok(chunk_to_wire(&chunk))).await.is_err() {
                    break;
                }
            }
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}
