use std::sync::Arc;

use async_trait::async_trait;
use laoyao_proto::infer::v1 as wire;
use laoyao_proto::infer::v1::request_service_client::RequestServiceClient;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::execution::transport::pool::{ChannelPool, TransportConfig};
use crate::execution::transport::stream::{
    cache_ttl_to_wire, InferError, InferStage, InferStream, InferSubmit,
};
use crate::protocol::internal::{RemoteKvMode, ResponseFormat, ToolChoice};

#[async_trait]
pub trait InferClient: Send + Sync {
    async fn open_stream(&self, addr: &str, submit: InferSubmit)
        -> Result<InferStream, InferError>;
}

pub struct GrpcInferClient {
    pool: Arc<ChannelPool>,
}

impl GrpcInferClient {
    pub fn new(config: TransportConfig) -> Self {
        Self {
            pool: Arc::new(ChannelPool::new(config)),
        }
    }

    pub fn pool(&self) -> &Arc<ChannelPool> {
        &self.pool
    }
}

#[async_trait]
impl InferClient for GrpcInferClient {
    async fn open_stream(
        &self,
        addr: &str,
        submit: InferSubmit,
    ) -> Result<InferStream, InferError> {
        let channel = self.pool.get_channel(addr).await?;
        // Match `laoyaoInfer`'s `SetMaxReceiveMessageSize(-1)` so long prompts and multimodal
        // payloads (>4 MiB) never hit tonic's default 4 MiB message size cap.
        let mut client = RequestServiceClient::new(channel)
            .max_encoding_message_size(usize::MAX)
            .max_decoding_message_size(usize::MAX);

        // Capacity >= 4 ensures synchronous `try_send(CancelRequest)` in `CancelGuard::drop`
        // never blocks or fails due to full buffer.
        let (cmd_tx, cmd_rx) = mpsc::channel::<wire::RequestCommand>(4);

        let remote_kv = submit.remote_kv.map(|rk| wire::RemoteKvHint {
            source_address: rk.source_address,
            export_id: rk.export_id,
            mode: match rk.mode {
                RemoteKvMode::PrefixPull => wire::remote_kv_hint::Mode::PrefixPull as i32,
                RemoteKvMode::RequestHandoff => wire::remote_kv_hint::Mode::RequestHandoff as i32,
            },
        });
        let sampling = submit.sampling.map(|s| wire::SamplingParams {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            seed: s.seed,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            repetition_penalty: s.repetition_penalty,
            min_tokens: s.min_tokens,
            logprobs: s.logprobs,
            top_logprobs: s.top_logprobs,
            response_format: s.response_format.map(|rf| match rf {
                ResponseFormat::Text => wire::ResponseFormat {
                    r#type: wire::response_format::Type::Text as i32,
                    schema_name: String::new(),
                    json_schema: String::new(),
                },
                ResponseFormat::JsonObject => wire::ResponseFormat {
                    r#type: wire::response_format::Type::JsonObject as i32,
                    schema_name: String::new(),
                    json_schema: String::new(),
                },
                ResponseFormat::JsonSchema { name, schema } => wire::ResponseFormat {
                    r#type: wire::response_format::Type::JsonSchema as i32,
                    schema_name: name,
                    json_schema: serde_json::to_string(&schema).unwrap_or_default(),
                },
            }),
            tool_choice: s.tool_choice.map(|tc| match tc {
                ToolChoice::Auto => wire::ToolChoice {
                    mode: wire::tool_choice::Mode::Auto as i32,
                    function_name: String::new(),
                },
                ToolChoice::None => wire::ToolChoice {
                    mode: wire::tool_choice::Mode::None as i32,
                    function_name: String::new(),
                },
                ToolChoice::Required => wire::ToolChoice {
                    mode: wire::tool_choice::Mode::Required as i32,
                    function_name: String::new(),
                },
                ToolChoice::Function { name } => wire::ToolChoice {
                    mode: wire::tool_choice::Mode::Function as i32,
                    function_name: name,
                },
            }),
            grammar: s.grammar,
            structural_tag: s.structural_tag,
        });
        let strip_payload = submit.stage == InferStage::Decode;
        let multimodal_items = submit
            .multimodal_items
            .into_iter()
            .map(|mm| wire::MultimodalItem {
                mm_hash: mm.mm_hash.to_vec(),
                offset: mm.offset,
                length: mm.length,
                payload: if strip_payload {
                    Vec::new()
                } else {
                    mm.payload.as_ref().clone()
                },
            })
            .collect();

        let request_id = submit.request_id.clone();
        let first_cmd = wire::RequestCommand {
            command: Some(wire::request_command::Command::Submit(
                wire::SubmitRequest {
                    request_id: submit.request_id,
                    prompt_token_ids: submit.prompt_token_ids.as_ref().clone(),
                    max_new_tokens: submit.max_new_tokens,
                    eos_token_ids: submit.eos_token_ids,
                    entry_stage: submit.stage.to_wire(),
                    remote_kv,
                    sampling,
                    multimodal_items,
                    cache_ttl_tier: cache_ttl_to_wire(submit.cache_ttl_tier),
                },
            )),
        };
        cmd_tx
            .send(first_cmd)
            .await
            .map_err(|_| InferError::Retryable("failed to enqueue SubmitRequest".into()))?;

        let response = client
            .run(ReceiverStream::new(cmd_rx))
            .await
            .map_err(InferError::from_tonic)?;

        Ok(InferStream::from_grpc(
            request_id,
            cmd_tx,
            response.into_inner(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use futures_util::{Stream, StreamExt};
    use laoyao_proto::infer::v1 as wire;
    use laoyao_proto::infer::v1::request_service_server::{RequestService, RequestServiceServer};
    use tokio::net::TcpListener;
    use tokio::sync::{mpsc, Notify};
    use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
    use tonic::{Request, Response, Status, Streaming};

    use super::*;
    use crate::protocol::internal::CacheTtlTier;
    use crate::execution::transport::stream::{
        InferCompletion, InferFinishReason, InferMultimodalItem,
    };

    struct MockInferServer {
        active_ids: Arc<Mutex<HashSet<String>>>,
        cancelled_ids: Arc<Mutex<Vec<String>>>,
        seen_mm: Arc<Mutex<Vec<(i32, Vec<wire::MultimodalItem>)>>>,
        cancel_notify: Arc<Notify>,
        mode: MockServerMode,
    }

    #[derive(Clone, Copy)]
    enum MockServerMode {
        NormalEos,
        HandoffThenClose,
        WaitForCancel,
    }

    #[async_trait]
    impl RequestService for MockInferServer {
        type RunStream =
            Pin<Box<dyn Stream<Item = Result<wire::RequestEvent, Status>> + Send + 'static>>;

        async fn run(
            &self,
            request: Request<Streaming<wire::RequestCommand>>,
        ) -> Result<Response<Self::RunStream>, Status> {
            let mut inbound = request.into_inner();
            let first = inbound
                .next()
                .await
                .ok_or_else(|| Status::invalid_argument("missing submit"))??;
            let submit = match first.command {
                Some(wire::request_command::Command::Submit(s)) => s,
                _ => return Err(Status::invalid_argument("expected submit first")),
            };

            {
                let mut ids = self.active_ids.lock().unwrap();
                if !ids.insert(submit.request_id.clone()) {
                    return Err(Status::already_exists("duplicate request_id"));
                }
            }
            if !submit.multimodal_items.is_empty() {
                self.seen_mm
                    .lock()
                    .unwrap()
                    .push((submit.entry_stage, submit.multimodal_items.clone()));
            }

            let req_id = submit.request_id.clone();
            let (tx, rx) = mpsc::channel(8);
            let active_ids = self.active_ids.clone();
            let cancelled_ids = self.cancelled_ids.clone();
            let cancel_notify = self.cancel_notify.clone();
            let mode = self.mode;

            tokio::spawn(async move {
                match mode {
                    MockServerMode::NormalEos => {
                        let _ = tx
                            .send(Ok(wire::RequestEvent {
                                request_id: req_id.clone(),
                                new_token_ids: vec![10, 11],
                                completion: None,
                                cache_usage: None,
                                token_logprobs: Vec::new(),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(wire::RequestEvent {
                                request_id: req_id.clone(),
                                new_token_ids: vec![12],
                                completion: Some(wire::request_event::Completion::FinishReason(
                                    wire::FinishReason::FinishEos as i32,
                                )),
                                cache_usage: None,
                                token_logprobs: Vec::new(),
                            }))
                            .await;
                    }
                    MockServerMode::HandoffThenClose => {
                        let _ = tx
                            .send(Ok(wire::RequestEvent {
                                request_id: req_id.clone(),
                                new_token_ids: vec![99],
                                completion: Some(wire::request_event::Completion::HandoffComplete(
                                    wire::HandoffComplete {
                                        source_address: "10.0.0.1:50051".into(),
                                        export_id: "exp-42".into(),
                                    },
                                )),
                                cache_usage: None,
                                token_logprobs: Vec::new(),
                            }))
                            .await;
                    }
                    MockServerMode::WaitForCancel => {
                        let _ = tx
                            .send(Ok(wire::RequestEvent {
                                request_id: req_id.clone(),
                                new_token_ids: vec![1],
                                completion: None,
                                cache_usage: None,
                                token_logprobs: Vec::new(),
                            }))
                            .await;
                        while let Some(Ok(cmd)) = inbound.next().await {
                            if let Some(wire::request_command::Command::Cancel(c)) = cmd.command {
                                cancelled_ids.lock().unwrap().push(c.request_id);
                                cancel_notify.notify_waiters();
                                break;
                            }
                        }
                    }
                }
                active_ids.lock().unwrap().remove(&req_id);
            });

            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    async fn spawn_mock_server(
        mode: MockServerMode,
    ) -> (
        String,
        Arc<Mutex<Vec<String>>>,
        Arc<Mutex<Vec<(i32, Vec<wire::MultimodalItem>)>>>,
        Arc<Notify>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let seen_mm = Arc::new(Mutex::new(Vec::new()));
        let notify = Arc::new(Notify::new());
        let svc = MockInferServer {
            active_ids: Arc::new(Mutex::new(HashSet::new())),
            cancelled_ids: cancelled.clone(),
            seen_mm: seen_mm.clone(),
            cancel_notify: notify.clone(),
            mode,
        };
        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(
                    RequestServiceServer::new(svc)
                        .max_decoding_message_size(usize::MAX)
                        .max_encoding_message_size(usize::MAX),
                )
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await;
        });
        (addr, cancelled, seen_mm, notify)
    }

    #[tokio::test]
    async fn grpc_client_streams_eos_and_handoff_cleanly() {
        let (addr1, _, _, _) = spawn_mock_server(MockServerMode::NormalEos).await;
        let client = GrpcInferClient::new(TransportConfig::default());
        let mut stream = client
            .open_stream(
                &addr1,
                InferSubmit {
                    request_id: "gw-test-1".into(),
                    prompt_token_ids: Arc::new(vec![1, 2, 3]),
                    max_new_tokens: 16,
                    eos_token_ids: vec![163586],
                    stage: InferStage::Prefill,
                    remote_kv: None,
                    sampling: None,
                    multimodal_items: Vec::new(),
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                },
            )
            .await
            .unwrap();

        let e1 = stream.next_event().await.unwrap().unwrap();
        assert_eq!(e1.new_token_ids, vec![10, 11]);
        assert_eq!(e1.completion, None);
        let e2 = stream.next_event().await.unwrap().unwrap();
        assert_eq!(e2.new_token_ids, vec![12]);
        assert_eq!(
            e2.completion,
            Some(InferCompletion::Finish(InferFinishReason::Eos))
        );
        assert!(stream.next_event().await.is_none());

        let (addr2, _, _, _) = spawn_mock_server(MockServerMode::HandoffThenClose).await;
        let mut p_stream = client
            .open_stream(
                &addr2,
                InferSubmit {
                    request_id: "gw-test-2".into(),
                    prompt_token_ids: Arc::new(vec![4, 5]),
                    max_new_tokens: 16,
                    eos_token_ids: vec![163586],
                    stage: InferStage::Prefill,
                    remote_kv: None,
                    sampling: None,
                    multimodal_items: Vec::new(),
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                },
            )
            .await
            .unwrap();
        let ev = p_stream.next_event().await.unwrap().unwrap();
        assert_eq!(ev.new_token_ids, vec![99]);
        assert_eq!(
            ev.completion,
            Some(InferCompletion::HandoffComplete(Some(
                crate::protocol::internal::RemoteKvHint::request_handoff(
                    "10.0.0.1:50051",
                    "exp-42"
                )
            )))
        );
    }

    #[tokio::test]
    async fn dropping_stream_before_terminal_sends_cancel_request() {
        let (addr, cancelled, _, notify) = spawn_mock_server(MockServerMode::WaitForCancel).await;
        let client = GrpcInferClient::new(TransportConfig::default());

        {
            let mut stream = client
                .open_stream(
                    &addr,
                    InferSubmit {
                        request_id: "gw-cancel-drop".into(),
                        prompt_token_ids: Arc::new(vec![7, 8]),
                        max_new_tokens: 32,
                        eos_token_ids: vec![],
                        stage: InferStage::Decode,
                        remote_kv: None,
                        sampling: None,
                        multimodal_items: Vec::new(),
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                    },
                )
                .await
                .unwrap();

            let ev = stream.next_event().await.unwrap().unwrap();
            assert_eq!(ev.new_token_ids, vec![1]);
            // Drop `stream` here without seeing a terminal event!
        }

        tokio::time::timeout(Duration::from_secs(3), notify.notified())
            .await
            .expect("server must receive CancelRequest on drop");
        assert_eq!(
            cancelled.lock().unwrap().as_slice(),
            &["gw-cancel-drop".to_string()]
        );
    }

    #[tokio::test]
    async fn duplicate_request_id_maps_to_non_retryable_and_dead_addr_to_retryable() {
        let (addr, _, _, _) = spawn_mock_server(MockServerMode::WaitForCancel).await;
        let client = GrpcInferClient::new(TransportConfig::default());

        let _first = client
            .open_stream(
                &addr,
                InferSubmit {
                    request_id: "gw-dup".into(),
                    prompt_token_ids: Arc::new(vec![1]),
                    max_new_tokens: 8,
                    eos_token_ids: vec![],
                    stage: InferStage::Prefill,
                    remote_kv: None,
                    sampling: None,
                    multimodal_items: Vec::new(),
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                },
            )
            .await
            .unwrap();

        let dup_err = client
            .open_stream(
                &addr,
                InferSubmit {
                    request_id: "gw-dup".into(),
                    prompt_token_ids: Arc::new(vec![1]),
                    max_new_tokens: 8,
                    eos_token_ids: vec![],
                    stage: InferStage::Prefill,
                    remote_kv: None,
                    sampling: None,
                    multimodal_items: Vec::new(),
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                },
            )
            .await
            .err()
            .expect("duplicate id must fail");
        assert!(!dup_err.is_retryable());

        let dead_err = client
            .open_stream(
                "127.0.0.1:1",
                InferSubmit {
                    request_id: "gw-dead".into(),
                    prompt_token_ids: Arc::new(vec![1]),
                    max_new_tokens: 8,
                    eos_token_ids: vec![],
                    stage: InferStage::Prefill,
                    remote_kv: None,
                    sampling: None,
                    multimodal_items: Vec::new(),
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                },
            )
            .await
            .err()
            .expect("unreachable addr must fail");
        assert!(dead_err.is_retryable());
    }

    #[tokio::test]
    async fn multimodal_items_forward_large_payload_on_prefill_and_strip_on_decode() {
        let (addr, _, seen_mm, _) = spawn_mock_server(MockServerMode::NormalEos).await;
        let client = GrpcInferClient::new(TransportConfig::default());
        let big_payload = Arc::new(vec![0xABu8; 5 * 1024 * 1024]); // 5 MiB > tonic 4 MiB default
        let mm = InferMultimodalItem {
            mm_hash: [0x42u8; 32],
            offset: 10,
            length: 64,
            payload: big_payload.clone(),
        };

        let mut p_stream = client
            .open_stream(
                &addr,
                InferSubmit {
                    request_id: "gw-mm-prefill".into(),
                    prompt_token_ids: Arc::new(vec![163605; 80]),
                    max_new_tokens: 8,
                    eos_token_ids: vec![],
                    stage: InferStage::Prefill,
                    remote_kv: None,
                    sampling: None,
                    multimodal_items: vec![mm.clone()],
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                },
            )
            .await
            .unwrap();
        while p_stream.next_event().await.is_some() {}

        let mut d_stream = client
            .open_stream(
                &addr,
                InferSubmit {
                    request_id: "gw-mm-decode".into(),
                    prompt_token_ids: Arc::new(vec![163605; 80]),
                    max_new_tokens: 8,
                    eos_token_ids: vec![],
                    stage: InferStage::Decode,
                    remote_kv: None,
                    sampling: None,
                    multimodal_items: vec![mm],
                    cache_ttl_tier: CacheTtlTier::Ttl5m,
                },
            )
            .await
            .unwrap();
        while d_stream.next_event().await.is_some() {}

        let recorded = seen_mm.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, wire::Stage::Prefill as i32);
        assert_eq!(recorded[0].1[0].mm_hash, vec![0x42u8; 32]);
        assert_eq!(recorded[0].1[0].offset, 10);
        assert_eq!(recorded[0].1[0].length, 64);
        assert_eq!(recorded[0].1[0].payload.len(), 5 * 1024 * 1024);

        assert_eq!(recorded[1].0, wire::Stage::Decode as i32);
        assert_eq!(recorded[1].1[0].mm_hash, vec![0x42u8; 32]);
        assert_eq!(recorded[1].1[0].offset, 10);
        assert_eq!(recorded[1].1[0].length, 64);
        assert!(recorded[1].1[0].payload.is_empty(), "Decode handoff must strip multimodal payload");
    }
}
