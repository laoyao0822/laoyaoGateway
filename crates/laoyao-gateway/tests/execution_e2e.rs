use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use futures_util::{Stream, StreamExt};
use http_body_util::BodyExt;
use laoyao_gateway::control::{
    AdmissionPermit, ControlPlane, InstanceOutcome, LoadGuard, ModelAssets, ModelInfo,
    ResolvedAdmission, RetryDecision, SelectedInstance,
};
use laoyao_gateway::execution::ingress::{build_router, ApiKeyAuth, IngressConfig, IngressState};
use laoyao_gateway::execution::pipeline::{
    PipelineConfig, PipelineOrchestrator, TextRunner, TextRunnerConfig,
};
use laoyao_gateway::execution::transport::{GrpcInferClient, TransportConfig};
use laoyao_gateway::protocol::internal::{DeploymentMode, GatewayError, ModelVariant, TokenId};
use laoyao_gateway::state::{GatewayState, MultimodalSpanRef, StateConfig};
use laoyao_gateway::workers::maintenance::render_prometheus;
use laoyao_proto::infer::v1 as wire;
use laoyao_proto::infer::v1::request_service_server::{RequestService, RequestServiceServer};
use laoyao_text::{
    ByteMockTokenizer, KimiK3Template, ModelLoadOverrides, ModelTextAssets, ParserKind,
    TokenizerKind, VisionConfig,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, Notify};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{Status, Streaming};
use tower::ServiceExt;

#[derive(Clone)]
enum MockBackendBehavior {
    PrefillHandoff {
        first_tokens: Vec<i32>,
        cache_usage: Option<wire::CacheUsage>,
    },
    DecodeFinish {
        chunks: Vec<Vec<i32>>,
    },
    HoldUntilCancelled {
        first_tokens: Vec<i32>,
    },
    FailUnavailable,
}

struct RealGrpcMockInfer {
    behavior: MockBackendBehavior,
    cancelled: Arc<Mutex<Vec<String>>>,
    cancel_notify: Arc<Notify>,
    received_submits: Arc<Mutex<Vec<wire::SubmitRequest>>>,
}

#[async_trait]
impl RequestService for RealGrpcMockInfer {
    type RunStream =
        Pin<Box<dyn Stream<Item = Result<wire::RequestEvent, Status>> + Send + 'static>>;

    async fn run(
        &self,
        request: tonic::Request<Streaming<wire::RequestCommand>>,
    ) -> Result<tonic::Response<Self::RunStream>, Status> {
        let mut inbound = request.into_inner();
        let first = inbound
            .next()
            .await
            .ok_or_else(|| Status::invalid_argument("missing submit"))??;
        let submit = match first.command {
            Some(wire::request_command::Command::Submit(s)) => s,
            _ => return Err(Status::invalid_argument("first frame must be submit")),
        };
        if matches!(self.behavior, MockBackendBehavior::FailUnavailable) {
            return Err(Status::unavailable("mock backend overloaded"));
        }
        self.received_submits.lock().unwrap().push(submit.clone());

        let req_id = submit.request_id.clone();
        let want_logprobs = submit
            .sampling
            .as_ref()
            .and_then(|s| s.logprobs)
            .unwrap_or(false);
        let top_n = submit
            .sampling
            .as_ref()
            .and_then(|s| s.top_logprobs)
            .unwrap_or(0) as usize;
        let make_logprobs = move |toks: &[i32]| -> Vec<wire::TokenLogprob> {
            if !want_logprobs {
                return Vec::new();
            }
            toks.iter()
                .map(|&tid| wire::TokenLogprob {
                    token_id: tid,
                    logprob: -0.25,
                    top_logprobs: (0..top_n.min(2))
                        .map(|rank| wire::TopLogprob {
                            token_id: tid,
                            logprob: -0.25 - (rank as f32) * 0.5,
                        })
                        .collect(),
                })
                .collect()
        };
        let (tx, rx) = mpsc::channel(16);
        let behavior = self.behavior.clone();
        let cancelled = self.cancelled.clone();
        let cancel_notify = self.cancel_notify.clone();

        tokio::spawn(async move {
            match behavior {
                MockBackendBehavior::PrefillHandoff {
                    first_tokens,
                    cache_usage,
                } => {
                    let token_logprobs = make_logprobs(&first_tokens);
                    let _ = tx
                        .send(Ok(wire::RequestEvent {
                            request_id: req_id,
                            new_token_ids: first_tokens,
                            completion: Some(wire::request_event::Completion::HandoffComplete(
                                wire::HandoffComplete {
                                    source_address: "10.0.0.10:50051".into(),
                                    export_id: "exp-e2e-1".into(),
                                },
                            )),
                            cache_usage,
                            token_logprobs,
                        }))
                        .await;
                }
                MockBackendBehavior::DecodeFinish { chunks } => {
                    let last = chunks.len().saturating_sub(1);
                    for (idx, toks) in chunks.into_iter().enumerate() {
                        let token_logprobs = make_logprobs(&toks);
                        let completion = if idx == last {
                            Some(wire::request_event::Completion::FinishReason(
                                wire::FinishReason::FinishEos as i32,
                            ))
                        } else {
                            None
                        };
                        let _ = tx
                            .send(Ok(wire::RequestEvent {
                                request_id: req_id.clone(),
                                new_token_ids: toks,
                                completion,
                                cache_usage: None,
                                token_logprobs,
                            }))
                            .await;
                    }
                }
                MockBackendBehavior::HoldUntilCancelled { first_tokens } => {
                    let token_logprobs = make_logprobs(&first_tokens);
                    let _ = tx
                        .send(Ok(wire::RequestEvent {
                            request_id: req_id.clone(),
                            new_token_ids: first_tokens,
                            completion: None,
                            cache_usage: None,
                            token_logprobs,
                        }))
                        .await;
                    loop {
                        match inbound.next().await {
                            Some(Ok(cmd)) => {
                                if let Some(wire::request_command::Command::Cancel(c)) = cmd.command
                                {
                                    cancelled.lock().unwrap().push(c.request_id);
                                    cancel_notify.notify_waiters();
                                    break;
                                }
                            }
                            None | Some(Err(_)) => {
                                // Stream closed by client disconnect
                                cancelled.lock().unwrap().push(req_id);
                                cancel_notify.notify_waiters();
                                break;
                            }
                        }
                    }
                }
                MockBackendBehavior::FailUnavailable => {}
            }
        });

        Ok(tonic::Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

async fn spawn_grpc_mock(
    behavior: MockBackendBehavior,
) -> (
    String,
    Arc<Mutex<Vec<String>>>,
    Arc<Notify>,
    Arc<Mutex<Vec<wire::SubmitRequest>>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let cancelled = Arc::new(Mutex::new(Vec::new()));
    let notify = Arc::new(Notify::new());
    let submits = Arc::new(Mutex::new(Vec::new()));
    let svc = RealGrpcMockInfer {
        behavior,
        cancelled: cancelled.clone(),
        cancel_notify: notify.clone(),
        received_submits: submits.clone(),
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
    (addr, cancelled, notify, submits)
}

struct E2eControl {
    mode: DeploymentMode,
    prefill_addr: String,
    decode_addr: String,
    assets: Arc<ModelAssets>,
    ready: Arc<AtomicBool>,
    active_permits: Arc<AtomicUsize>,
    active_loads: Arc<AtomicUsize>,
}

#[async_trait]
impl ControlPlane for E2eControl {
    async fn admit_and_resolve_variant(
        &self,
        logical_model: &str,
        explicit_version: Option<&str>,
        _session_id: Option<&str>,
    ) -> Result<ResolvedAdmission, GatewayError> {
        if logical_model != "kimi-k3.1-pro" {
            return Err(GatewayError::ModelNotFound(logical_model.into()));
        }
        self.active_permits.fetch_add(1, Ordering::SeqCst);
        let permits = self.active_permits.clone();
        Ok(ResolvedAdmission {
            variant: ModelVariant {
                model_id: logical_model.into(),
                weight_version: explicit_version.unwrap_or("v1").into(),
                kv_compat_id: "k31-v1".into(),
            },
            mode: self.mode,
            assets: self.assets.clone(),
            permit: AdmissionPermit::new(move || {
                permits.fetch_sub(1, Ordering::SeqCst);
            }),
        })
    }

    async fn resolve_assets_for_tokenize(
        &self,
        logical_model: &str,
        explicit_version: Option<&str>,
    ) -> Result<(ModelVariant, Arc<ModelAssets>), GatewayError> {
        if logical_model != "kimi-k3.1-pro" {
            return Err(GatewayError::ModelNotFound(logical_model.into()));
        }
        Ok((
            ModelVariant {
                model_id: logical_model.into(),
                weight_version: explicit_version.unwrap_or("v1").into(),
                kv_compat_id: "k31-v1".into(),
            },
            self.assets.clone(),
        ))
    }

    async fn select_prefill(
        &self,
        _logical_model: &str,
        _variant: &ModelVariant,
        _session_id: Option<&str>,
        _prefix_tokens: &[TokenId],
        _mm_spans: &[MultimodalSpanRef],
        _excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError> {
        self.active_loads.fetch_add(1, Ordering::SeqCst);
        let loads = self.active_loads.clone();
        Ok(SelectedInstance {
            instance_id: "prefill-0".into(),
            grpc_addr: self.prefill_addr.clone(),
            remote_kv_hint: None,
            load_guard: LoadGuard::new(move || {
                loads.fetch_sub(1, Ordering::SeqCst);
            }),
        })
    }

    async fn select_decode(
        &self,
        _variant: &ModelVariant,
        _ctx_len: usize,
        _excluded: &[String],
    ) -> Result<SelectedInstance, GatewayError> {
        self.active_loads.fetch_add(1, Ordering::SeqCst);
        let loads = self.active_loads.clone();
        Ok(SelectedInstance {
            instance_id: "decode-0".into(),
            grpc_addr: self.decode_addr.clone(),
            remote_kv_hint: None,
            load_guard: LoadGuard::new(move || {
                loads.fetch_sub(1, Ordering::SeqCst);
            }),
        })
    }

    fn report_outcome(&self, _instance_id: &str, _outcome: InstanceOutcome) -> RetryDecision {
        RetryDecision::Stop
    }

    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::SeqCst)
    }

    fn list_available_models(&self) -> Vec<ModelInfo> {
        vec![ModelInfo {
            id: "kimi-k3.1-pro".into(),
            created: 1700000000,
        }]
    }
}

fn load_test_assets() -> Arc<ModelAssets> {
    if let Some(real_dir) = [
        Path::new("/mnt/beegfs/models/Kimi-K3.1-Pro"),
        Path::new("/root/learn/models/Kimi-K3.1-Pro"),
    ]
    .into_iter()
    .find(|p| p.is_dir())
    {
        let text = Arc::new(
            ModelTextAssets::from_dir(real_dir, &ModelLoadOverrides::default())
                .expect("load real Kimi-K3.1-Pro"),
        );
        return Arc::new(ModelAssets::new(text));
    }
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

#[tokio::test]
async fn e2e_auth_probes_tokenize_and_pd_chat_stream_and_non_stream() {
    let assets = load_test_assets();
    let p_tokens = assets
        .text
        .tokenizer
        .encode("思考一下<|close|>think<|sep|>", true)
        .unwrap();
    let d_chunk1 = assets
        .text
        .tokenizer
        .encode("<|open|>response<|sep|>你好", true)
        .unwrap();
    let d_chunk2 = assets
        .text
        .tokenizer
        .encode(
            "！<|close|>response<|sep|><|open|>tools<|sep|>\
             <|open|>call tool=\"get_weather\" index=\"1\"<|sep|>\
             <|open|>argument key=\"city\" type=\"string\"<|sep|>Beijing<|close|>argument<|sep|>\
             <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
            true,
        )
        .unwrap();

    let (p_addr, _, _, _) = spawn_grpc_mock(MockBackendBehavior::PrefillHandoff {
        first_tokens: p_tokens,
        cache_usage: None,
    })
    .await;
    let (d_addr, _, _, d_submits) = spawn_grpc_mock(MockBackendBehavior::DecodeFinish {
        chunks: vec![d_chunk1, d_chunk2],
    })
    .await;

    let ready = Arc::new(AtomicBool::new(false));
    let control = Arc::new(E2eControl {
        mode: DeploymentMode::Disaggregated,
        prefill_addr: p_addr,
        decode_addr: d_addr,
        assets,
        ready: ready.clone(),
        active_permits: Arc::new(AtomicUsize::new(0)),
        active_loads: Arc::new(AtomicUsize::new(0)),
    });

    let client = Arc::new(GrpcInferClient::new(TransportConfig::default()));
    let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
    let orch = Arc::new(PipelineOrchestrator::new(
        control.clone(),
        client,
        runner,
        PipelineConfig::default(),
    ));

    let app = build_router(Arc::new(IngressState {
        orchestrator: orch,
        auth: Arc::new(ApiKeyAuth::from_keys(vec!["sk-laoyao-secret".into()])),
        config: IngressConfig::default(),
    }));

    // 1. Ops endpoints are unauthenticated; /ready reflects control readiness.
    let resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(Request::get("/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    ready.store(true, Ordering::SeqCst);
    let resp = app
        .clone()
        .oneshot(Request::get("/ready").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. Missing/invalid API key rejected with 401.
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // 3. Valid API key gets /v1/models and /v1/tokenize.
    let resp = app
        .clone()
        .oneshot(
            Request::get("/v1/models")
                .header("Authorization", "Bearer sk-laoyao-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["data"][0]["id"], "kimi-k3.1-pro");

    let tok_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/tokenize")
                .header("Authorization", "Bearer sk-laoyao-secret")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "messages": [{"role": "user", "content": "你好"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(tok_resp.status(), StatusCode::OK);
    let tok_json: Value =
        serde_json::from_slice(&tok_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(tok_json["count"].as_u64().unwrap() > 0);

    // 3b. Invalid sampling parameter fails fast with 400.
    let bad_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Authorization", "Bearer sk-laoyao-secret")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "messages": [{"role": "user", "content": "hi"}],
                        "temperature": -0.5
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

    // 4. Non-streaming P->D chat completion parses Kimi K3 reasoning + content + tool_calls,
    //    and forwards HandoffComplete -> Decode SubmitRequest.remote_kv + SamplingParams!
    let chat_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Authorization", "Bearer sk-laoyao-secret")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "messages": [{"role": "user", "content": "北京天气"}],
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "top_k": 40,
                        "seed": 42,
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::OK);
    {
        let subs = d_submits.lock().unwrap();
        let d_sub = subs.last().expect("decode received submit");
        let rk = d_sub.remote_kv.as_ref().expect("remote_kv forwarded to decode");
        assert_eq!(rk.source_address, "10.0.0.10:50051");
        assert_eq!(rk.export_id, "exp-e2e-1");
        assert_eq!(rk.mode, wire::remote_kv_hint::Mode::RequestHandoff as i32);
        let sp = d_sub.sampling.as_ref().expect("sampling forwarded");
        assert!((sp.temperature.unwrap() - 0.7).abs() < 1e-5);
        assert!((sp.top_p.unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(sp.top_k, Some(40));
        assert_eq!(sp.seed, Some(42));
    }
    let chat_json: Value =
        serde_json::from_slice(&chat_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        chat_json["choices"][0]["message"]["reasoning_content"],
        "思考一下"
    );
    assert_eq!(chat_json["choices"][0]["message"]["content"], "你好！");
    assert_eq!(
        chat_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    let parsed_args: Value = serde_json::from_str(
        chat_json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(parsed_args, json!({"city": "Beijing"}));
    assert_eq!(chat_json["choices"][0]["finish_reason"], "tool_calls");

    // 5. Streaming SSE P->D chat completion emits SSE chunks + usage + [DONE].
    let sse_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Authorization", "Bearer sk-laoyao-secret")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "messages": [{"role": "user", "content": "北京天气"}],
                        "stream": true,
                        "stream_options": {"include_usage": true}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        sse_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_text.contains("\"reasoning_content\":\"思考一下\""));
    assert!(sse_text.contains("\"content\":\"你好\""));
    assert!(sse_text.contains("\"name\":\"get_weather\""));
    assert!(sse_text.contains("\"usage\":{"));
    assert!(sse_text.contains("data: [DONE]"));

    assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
    assert_eq!(control.active_loads.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn e2e_text_completions_bypass_chat_xtml_parser() {
    let assets = load_test_assets();
    let plain_tokens = assets
        .text
        .tokenizer
        .encode("42 is the answer", false)
        .unwrap();

    let (infer_addr, _, _, _) = spawn_grpc_mock(MockBackendBehavior::DecodeFinish {
        chunks: vec![plain_tokens],
    })
    .await;

    let control = Arc::new(E2eControl {
        mode: DeploymentMode::Hybrid,
        prefill_addr: infer_addr.clone(),
        decode_addr: infer_addr,
        assets,
        ready: Arc::new(AtomicBool::new(true)),
        active_permits: Arc::new(AtomicUsize::new(0)),
        active_loads: Arc::new(AtomicUsize::new(0)),
    });

    let client = Arc::new(GrpcInferClient::new(TransportConfig::default()));
    let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
    let orch = Arc::new(PipelineOrchestrator::new(
        control.clone(),
        client,
        runner,
        PipelineConfig::default(),
    ));

    let app = build_router(Arc::new(IngressState {
        orchestrator: orch.clone(),
        auth: Arc::new(ApiKeyAuth::disabled()),
        config: IngressConfig::default(),
    }));

    // Non-streaming /v1/completions on Kimi-K3.1-Pro must emit plain text directly.
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "prompt": "What is 6*7?",
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["choices"][0]["text"], "42 is the answer");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");

    // Streaming /v1/completions SSE also emits plain text cleanly.
    let sse_resp = app
        .oneshot(
            Request::post("/v1/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "prompt": "What is 6*7?",
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        sse_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_text.contains("\"text\":\"42 is the answer\""));
    assert!(sse_text.contains("data: [DONE]"));

    assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
    assert_eq!(control.active_loads.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn e2e_real_tcp_client_disconnect_propagates_cancel_to_grpc_backend() {
    let assets = load_test_assets();
    let first_tokens = assets
        .text
        .tokenizer
        .encode("<|close|>think<|sep|><|open|>response<|sep|>streaming...", true)
        .unwrap();

    let (infer_addr, cancelled, cancel_notify, _) = spawn_grpc_mock(
        MockBackendBehavior::HoldUntilCancelled { first_tokens },
    )
    .await;

    let control = Arc::new(E2eControl {
        mode: DeploymentMode::Hybrid,
        prefill_addr: infer_addr.clone(),
        decode_addr: infer_addr,
        assets,
        ready: Arc::new(AtomicBool::new(true)),
        active_permits: Arc::new(AtomicUsize::new(0)),
        active_loads: Arc::new(AtomicUsize::new(0)),
    });

    let client = Arc::new(GrpcInferClient::new(TransportConfig::default()));
    let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
    let orch = Arc::new(PipelineOrchestrator::new(
        control.clone(),
        client,
        runner,
        PipelineConfig::default(),
    ));

    let app = build_router(Arc::new(IngressState {
        orchestrator: orch.clone(),
        auth: Arc::new(ApiKeyAuth::disabled()),
        config: IngressConfig::default(),
    }));

    let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = http_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(http_listener, app).await;
    });

    // Connect with a raw TCP socket, read the first SSE chunk, then abruptly drop the TCP socket.
    {
        let mut sock = TcpStream::connect(http_addr).await.unwrap();
        let payload = json!({
            "model": "kimi-k3.1-pro",
            "messages": [{"role": "user", "content": "count forever"}],
            "stream": true
        })
        .to_string();
        let raw_http = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n{}",
            payload.len(),
            payload
        );
        sock.write_all(raw_http.as_bytes()).await.unwrap();

        let mut buf = vec![0u8; 4096];
        let mut received = String::new();
        while !received.contains("streaming...") {
            let n = sock.read(&mut buf).await.unwrap();
            assert!(n > 0, "expected SSE chunk before closing");
            received.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        // Drop `sock` immediately — simulates client closing browser tab mid-stream!
    }

    tokio::time::timeout(Duration::from_secs(3), cancel_notify.notified())
        .await
        .expect("backend gRPC server must receive CancelRequest after TCP disconnect");
    assert_eq!(cancelled.lock().unwrap().len(), 1);

    // Give spawned task a brief tick to finish dropping guards.
    for _ in 0..20 {
        if control.active_permits.load(Ordering::SeqCst) == 0
            && control.active_loads.load(Ordering::SeqCst) == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
    assert_eq!(control.active_loads.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn e2e_tai_gateway_upstream_compat_sessions_content_parts_reasoning_thinking_and_sse() {
    // Use ByteMockTokenizer so we can inspect exact rendered prompt bytes directly.
    let text = Arc::new(ModelTextAssets {
        model_type: "kimi_k31".into(),
        tokenizer_kind: TokenizerKind::Tiktoken,
        tokenizer: Arc::new(ByteMockTokenizer::new()),
        template: Arc::new(KimiK3Template),
        parser_kind: ParserKind::KimiK3,
        eos_token_ids: vec![163586],
        max_context_tokens: 4 * 1024 * 1024,
        thinking_enabled: true,
        vision: None,
    });
    let assets = Arc::new(ModelAssets::new(text));
    let reply_tokens = assets
        .text
        .tokenizer
        .encode(
            "plain answer<|close|>response<|sep|><|close|>message<|sep|>",
            false,
        )
        .unwrap();

    let (infer_addr, _, _, submits) = spawn_grpc_mock(MockBackendBehavior::DecodeFinish {
        chunks: vec![reply_tokens],
    })
    .await;

    struct SessionCaptureControl {
        inner: E2eControl,
        seen_sessions: Arc<Mutex<Vec<Option<String>>>>,
    }

    #[async_trait]
    impl ControlPlane for SessionCaptureControl {
        async fn admit_and_resolve_variant(
            &self,
            logical_model: &str,
            explicit_version: Option<&str>,
            session_id: Option<&str>,
        ) -> Result<ResolvedAdmission, GatewayError> {
            self.inner
                .admit_and_resolve_variant(logical_model, explicit_version, session_id)
                .await
        }
        async fn resolve_assets_for_tokenize(
            &self,
            logical_model: &str,
            explicit_version: Option<&str>,
        ) -> Result<(ModelVariant, Arc<ModelAssets>), GatewayError> {
            self.inner
                .resolve_assets_for_tokenize(logical_model, explicit_version)
                .await
        }
        async fn select_prefill(
            &self,
            logical_model: &str,
            variant: &ModelVariant,
            session_id: Option<&str>,
            prefix_tokens: &[TokenId],
            mm_spans: &[MultimodalSpanRef],
            excluded: &[String],
        ) -> Result<SelectedInstance, GatewayError> {
            self.seen_sessions
                .lock()
                .unwrap()
                .push(session_id.map(String::from));
            self.inner
                .select_prefill(
                    logical_model,
                    variant,
                    session_id,
                    prefix_tokens,
                    mm_spans,
                    excluded,
                )
                .await
        }
        async fn select_decode(
            &self,
            variant: &ModelVariant,
            ctx_len: usize,
            excluded: &[String],
        ) -> Result<SelectedInstance, GatewayError> {
            self.inner.select_decode(variant, ctx_len, excluded).await
        }
        fn report_outcome(&self, instance_id: &str, outcome: InstanceOutcome) -> RetryDecision {
            self.inner.report_outcome(instance_id, outcome)
        }
        fn is_ready(&self) -> bool {
            self.inner.is_ready()
        }
        fn list_available_models(&self) -> Vec<ModelInfo> {
            self.inner.list_available_models()
        }
    }

    let seen_sessions = Arc::new(Mutex::new(Vec::new()));
    let control = Arc::new(SessionCaptureControl {
        inner: E2eControl {
            mode: DeploymentMode::Hybrid,
            prefill_addr: infer_addr.clone(),
            decode_addr: infer_addr,
            assets,
            ready: Arc::new(AtomicBool::new(true)),
            active_permits: Arc::new(AtomicUsize::new(0)),
            active_loads: Arc::new(AtomicUsize::new(0)),
        },
        seen_sessions: seen_sessions.clone(),
    });

    let client = Arc::new(GrpcInferClient::new(TransportConfig::default()));
    let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
    let orch = Arc::new(PipelineOrchestrator::new(
        control,
        client,
        runner,
        PipelineConfig::default(),
    ));

    let mut ingress_cfg = IngressConfig::default();
    ingress_cfg.session_fallback_to_user = false;
    let app = build_router(Arc::new(IngressState {
        orchestrator: orch,
        auth: Arc::new(ApiKeyAuth::disabled()),
        config: ingress_cfg,
    }));

    // 1. Multi-header session fallback + content array + developer role + reasoning_content +
    //    out-of-order tool_call_id + reasoning_effort="none" + standard dual-chunk SSE usage!
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .header("X-Claude-Code-Session-Id", "cc-sess-42")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "reasoning_effort": "none",
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "messages": [
                            {"role": "developer", "content": [{"type": "text", "text": "sys-a"}, {"type": "text", "text": "sys-b"}]},
                            {"role": "assistant", "reasoning_content": "prior-thought", "content": "calling", "tool_calls": [
                                {"id": "tc-1", "type": "function", "function": {"name": "search", "arguments": "{}"}},
                                {"id": "tc-2", "type": "function", "function": {"name": "calc", "arguments": "{}"}}
                            ]},
                            {"role": "tool", "tool_call_id": "tc-2", "content": [{"type": "text", "text": "42"}]},
                            {"role": "tool", "tool_call_id": "tc-1", "content": "ok"}
                        ]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let data_lines: Vec<&str> = sse_text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(*data_lines.last().unwrap(), "[DONE]");
    let usage_chunk: Value = serde_json::from_str(data_lines[data_lines.len() - 2]).unwrap();
    assert_eq!(usage_chunk["choices"].as_array().unwrap().len(), 0);
    assert!(usage_chunk["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    let finish_chunk: Value = serde_json::from_str(data_lines[data_lines.len() - 3]).unwrap();
    assert_eq!(finish_chunk["choices"][0]["finish_reason"], "stop");
    assert!(finish_chunk.get("usage").is_none());
    assert!(sse_text.contains("\"content\":\"plain answer\""));
    assert!(!sse_text.contains("\"reasoning_content\""));

    let rendered_bytes: Vec<u8> = submits
        .lock()
        .unwrap()
        .last()
        .unwrap()
        .prompt_token_ids
        .iter()
        .map(|&t| t as u8)
        .collect();
    let rendered_prompt = String::from_utf8_lossy(&rendered_bytes);
    assert!(rendered_prompt.contains("role=\"system\""));
    assert!(rendered_prompt.contains("sys-a\nsys-b"));
    assert!(rendered_prompt.contains("prior-thought"));
    assert!(rendered_prompt.contains("role=\"tool\" tool=\"calc\" index=\"2\""));
    assert!(rendered_prompt.contains("role=\"tool\" tool=\"search\" index=\"1\""));
    assert!(rendered_prompt.ends_with("<|open|>response<|sep|>"));

    // 2. Priority check: Codex `session_id` header beats `x-claude-code-session-id`;
    //    `prompt_cache_key` works when no headers present; `user` ignored when fallback disabled.
    let _ = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .header("session_id", "codex-99")
                .header("x-claude-code-session-id", "cc-low-prio")
                .body(Body::from(
                    json!({"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": "hi"}], "stream": false}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let _ = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({"model": "kimi-k3.1-pro", "prompt_cache_key": "pck-7", "messages": [{"role": "user", "content": "hi"}], "stream": false}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let _ = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({"model": "kimi-k3.1-pro", "user": "shared-uid", "messages": [{"role": "user", "content": "hi"}], "stream": false}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(
        seen_sessions.lock().unwrap().as_slice(),
        &[
            Some("cc-sess-42".into()),
            Some("codex-99".into()),
            Some("pck-7".into()),
            None,
        ]
    );

    // 3. Unsupported image_url content part fails fast with 400 (no silent drop).
    let img_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(img_resp.status(), StatusCode::BAD_REQUEST);

    // 4. Request body > Axum's default 2 MiB (2.5 MiB) is accepted under 32 MiB DefaultBodyLimit!
    let big_text = "a".repeat(2_500_000);
    let big_resp = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "messages": [{"role": "user", "content": big_text}],
                        "stream": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        big_resp.status(),
        StatusCode::OK,
        "2.5 MiB long-context request must pass 128 MiB DefaultBodyLimit"
    );
}

fn make_test_png(w: u32, h: u32, r: u8, g: u8, b: u8, a: u8) -> Vec<u8> {
    let img = image::RgbaImage::from_pixel(w, h, image::Rgba([r, g, b, a]));
    let mut cur = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut cur, image::ImageFormat::Png)
        .unwrap();
    cur.into_inner()
}

async fn spawn_mock_image_http(png: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let body = png.clone();
            tokio::spawn(async move {
                let mut req = [0u8; 512];
                let _ = sock.read(&mut req).await;
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.write_all(&body).await;
            });
        }
    });
    format!("http://{addr}/sample.png")
}

#[tokio::test]
async fn e2e_production_launch_p0_and_p1_contracts() {
    let text = Arc::new(ModelTextAssets {
        model_type: "kimi_k31".into(),
        tokenizer_kind: TokenizerKind::Tiktoken,
        tokenizer: Arc::new(ByteMockTokenizer::new()),
        template: Arc::new(KimiK3Template),
        parser_kind: ParserKind::KimiK3,
        eos_token_ids: vec![163586],
        max_context_tokens: 4096,
        thinking_enabled: true,
        vision: Some(VisionConfig::default()),
    });
    let assets = Arc::new(ModelAssets::new(text));

    let p_tokens = assets
        .text
        .tokenizer
        .encode("思考<|close|>think<|sep|>", false)
        .unwrap();
    let d_chunk1 = assets
        .text
        .tokenizer
        .encode("<|open|>response<|sep|>{\"ok\":", false)
        .unwrap();
    let d_chunk2 = assets
        .text
        .tokenizer
        .encode("true}<|close|>response<|sep|><|close|>message<|sep|>", false)
        .unwrap();

    let (p_addr, _, _, p_submits) = spawn_grpc_mock(MockBackendBehavior::PrefillHandoff {
        first_tokens: p_tokens,
        cache_usage: Some(wire::CacheUsage {
            cached_tokens: 256,
            cache_write_tokens: 128,
            cache_ttl_tier: wire::CacheTtlTier::CacheTtl1h as i32,
        }),
    })
    .await;
    let (d_addr, _, _, d_submits) = spawn_grpc_mock(MockBackendBehavior::DecodeFinish {
        chunks: vec![d_chunk1, d_chunk2],
    })
    .await;

    let gw_state = Arc::new(GatewayState::new("gw-e2e", StateConfig::default()));
    let control = Arc::new(E2eControl {
        mode: DeploymentMode::Disaggregated,
        prefill_addr: p_addr,
        decode_addr: d_addr,
        assets: assets.clone(),
        ready: Arc::new(AtomicBool::new(true)),
        active_permits: Arc::new(AtomicUsize::new(0)),
        active_loads: Arc::new(AtomicUsize::new(0)),
    });
    let client = Arc::new(GrpcInferClient::new(TransportConfig::default()));
    let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
    let orch = Arc::new(
        PipelineOrchestrator::new(control, client.clone(), runner.clone(), PipelineConfig::default())
            .with_telemetry(gw_state.telemetry.clone()),
    );
    let app = build_router(Arc::new(IngressState {
        orchestrator: orch.clone(),
        auth: Arc::new(ApiKeyAuth::disabled()),
        config: IngressConfig::default(),
    }));

    // 1. P0-1 invalid cache TTL fails fast with HTTP 400.
    let bad_ttl = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "prompt_cache_options": {"ttl": "30m"},
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_ttl.status(), StatusCode::BAD_REQUEST);

    // 2. P0-2 strict max_model_len & explicit max_tokens rejection (400).
    let over_ctx = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "max_tokens": 5000,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(over_ctx.status(), StatusCode::BAD_REQUEST);

    // 2b. Conflicting response_format(json_schema) + tool_choice(function) fails fast with 400.
    let conflict_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
                        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "answer",
                                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                            }
                        },
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(conflict_resp.status(), StatusCode::BAD_REQUEST);

    // 3. P0-1 + P0-2 + P1-1 combined Disaggregated P->D streaming SSE request:
    //    - 1h TTL + inline base64 PNG + remote HTTP URL PNG
    //    - extended SamplingParams + response_format(json_schema) wrapped in Kimi K3 StructuralTag
    let inline_png = make_test_png(40, 30, 10, 200, 30, 128);
    let remote_png = make_test_png(56, 28, 220, 40, 80, 255);
    let remote_url = spawn_mock_image_http(remote_png).await;
    let inline_data_uri = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&inline_png));

    let sse_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "prompt_cache_options": {"ttl": "1h"},
                        "max_tokens": 64,
                        "presence_penalty": 0.5,
                        "frequency_penalty": -0.25,
                        "repetition_penalty": 1.1,
                        "min_tokens": 2,
                        "logprobs": true,
                        "top_logprobs": 5,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "answer",
                                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                            }
                        },
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "check:"},
                                {"type": "image_url", "image_url": {"url": inline_data_uri}},
                                {"type": "image_url", "image_url": {"url": remote_url}}
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    // CRITICAL P0-1 check: SSE 200 headers ALREADY carry Msh-Usage-Cache-Write-Tokens-1h!
    assert_eq!(
        sse_resp
            .headers()
            .get("Msh-Usage-Cache-Write-Tokens-1h")
            .and_then(|v| v.to_str().ok()),
        Some("128")
    );
    let sse_body = String::from_utf8(
        sse_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let sse_frames: Vec<&str> = sse_body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    let usage_chunk: Value = serde_json::from_str(sse_frames[sse_frames.len() - 2]).unwrap();
    assert_eq!(usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 256);
    assert_eq!(usage_chunk["usage"]["prompt_tokens_details"]["cache_write_tokens"], 128);
    // Verify streaming SSE carries choices[0].logprobs.content across P->D handoff.
    let mut sse_logprob_count = 0usize;
    let mut saw_top_logprobs = false;
    for frame in &sse_frames {
        if *frame == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(frame).unwrap();
        if let Some(arr) = v
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c0| c0.get("logprobs"))
            .and_then(|lp| lp.get("content"))
            .and_then(Value::as_array)
        {
            sse_logprob_count += arr.len();
            if arr
                .iter()
                .any(|e| e["top_logprobs"].as_array().is_some_and(|t| t.len() == 2))
            {
                saw_top_logprobs = true;
            }
        }
    }
    let expected_emitted = usage_chunk["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(
        sse_logprob_count, expected_emitted,
        "streaming SSE logprobs must align 1:1 across Prefill + Decode tokens"
    );
    assert!(saw_top_logprobs);

    // Inspect Prefill & Decode gRPC SubmitRequests for P0-1, P0-2, P1-1 wire parity!
    {
        let ps = p_submits.lock().unwrap();
        let ds = d_submits.lock().unwrap();
        assert_eq!(ps.len(), 1);
        assert_eq!(ds.len(), 1);
        assert_eq!(ps[0].cache_ttl_tier, wire::CacheTtlTier::CacheTtl1h as i32);
        assert_eq!(ps[0].multimodal_items.len(), 2);
        assert_eq!(ds[0].multimodal_items.len(), 2);
        for i in 0..2 {
            assert_eq!(ps[0].multimodal_items[i].mm_hash.len(), 32);
            assert!(!ps[0].multimodal_items[i].payload.is_empty());
            assert_eq!(ps[0].multimodal_items[i].mm_hash, ds[0].multimodal_items[i].mm_hash);
            assert_eq!(ps[0].multimodal_items[i].offset, ds[0].multimodal_items[i].offset);
            assert_eq!(ps[0].multimodal_items[i].length, ds[0].multimodal_items[i].length);
            assert!(
                ds[0].multimodal_items[i].payload.is_empty(),
                "Decode handoff must strip vision payload"
            );
            let off = ps[0].multimodal_items[i].offset as usize;
            let len = ps[0].multimodal_items[i].length as usize;
            assert!(ps[0].prompt_token_ids[off..off + len]
                .iter()
                .all(|&t| t == 163_605));
        }
        let sp = ps[0].sampling.as_ref().expect("sampling params forwarded");
        let dsp = ds[0].sampling.as_ref().expect("decode sampling params forwarded");
        assert_eq!(sp.presence_penalty, Some(0.5));
        assert_eq!(sp.frequency_penalty, Some(-0.25));
        assert_eq!(sp.repetition_penalty, Some(1.1));
        // P->D min_tokens contract: both Prefill and Decode receive the unmodified full-request total.
        assert_eq!(sp.min_tokens, Some(2));
        assert_eq!(dsp.min_tokens, Some(2));
        assert_eq!(sp.logprobs, Some(true));
        assert_eq!(sp.top_logprobs, Some(5));
        let rf = sp.response_format.as_ref().expect("response_format forwarded");
        assert_eq!(rf.r#type, wire::response_format::Type::JsonSchema as i32);
        assert_eq!(rf.schema_name, "answer");
        // XGrammar StructuralTag wraps Kimi K3 think/response XTML around json_schema.
        let stag_raw = sp
            .structural_tag
            .as_deref()
            .expect("response_format must compile Kimi K3 structural_tag");
        assert_eq!(dsp.structural_tag.as_deref(), Some(stag_raw));
        let stag: Value = serde_json::from_str(stag_raw).unwrap();
        assert_eq!(stag["type"], "structural_tag");
        assert_eq!(
            stag["format"]["elements"][0],
            json!({"type": "any_text", "excludes": ["<|close|>think<|sep|>"]})
        );
        assert_eq!(
            stag["format"]["elements"][1]["value"],
            "<|close|>think<|sep|><|open|>response<|sep|>"
        );
        assert_eq!(stag["format"]["elements"][2]["type"], "json_schema");
    }

    // 4. Non-streaming P->D request sets HTTP header, usage.prompt_tokens_details,
    //    choices[0].logprobs, and compiles tool_choice=function into XGrammar StructuralTag.
    let non_stream = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "stream": false,
                        "logprobs": true,
                        "top_logprobs": 2,
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string"},
                                        "opts": {
                                            "type": "object",
                                            "properties": {"top_k": {"type": "integer"}}
                                        }
                                    },
                                    "required": ["query"]
                                }
                            }
                        }],
                        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                        "messages": [{"role": "user", "content": "ping"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(non_stream.status(), StatusCode::OK);
    assert_eq!(
        non_stream
            .headers()
            .get("Msh-Usage-Cache-Write-Tokens-1h")
            .and_then(|v| v.to_str().ok()),
        Some("128")
    );
    let ns_json: Value =
        serde_json::from_slice(&non_stream.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(ns_json["usage"]["prompt_tokens_details"]["cached_tokens"], 256);
    assert_eq!(ns_json["usage"]["prompt_tokens_details"]["cache_write_tokens"], 128);
    let ns_lps = ns_json["choices"][0]["logprobs"]["content"]
        .as_array()
        .expect("non-streaming choices[0].logprobs.content must be populated");
    assert_eq!(
        ns_lps.len(),
        ns_json["usage"]["completion_tokens"].as_u64().unwrap() as usize
    );
    assert!(!ns_lps[0]["bytes"].as_array().unwrap().is_empty());
    assert_eq!(ns_lps[0]["top_logprobs"].as_array().unwrap().len(), 2);
    {
        let ps = p_submits.lock().unwrap();
        let sp = ps[1].sampling.as_ref().unwrap();
        let tc = sp.tool_choice.as_ref().expect("tool_choice forwarded");
        assert_eq!(tc.mode, wire::tool_choice::Mode::Function as i32);
        assert_eq!(tc.function_name, "lookup");
        let stag_raw = sp
            .structural_tag
            .as_deref()
            .expect("tool_choice=function must compile structural_tag");
        assert!(stag_raw.contains("tool=\\\"lookup\\\""));
        assert!(stag_raw.contains("\"excludes\":[\"<|close|>\"]"));
        assert!(stag_raw.contains("\"top_k\""));
    }

    // 5. Streaming pre-first-token backend failure returns real HTTP 502 (NOT 200 SSE)!
    let (fail_addr, _, _, _) = spawn_grpc_mock(MockBackendBehavior::FailUnavailable).await;
    let fail_ctrl = Arc::new(E2eControl {
        mode: DeploymentMode::Hybrid,
        prefill_addr: fail_addr.clone(),
        decode_addr: fail_addr,
        assets,
        ready: Arc::new(AtomicBool::new(true)),
        active_permits: Arc::new(AtomicUsize::new(0)),
        active_loads: Arc::new(AtomicUsize::new(0)),
    });
    let fail_orch = Arc::new(
        PipelineOrchestrator::new(fail_ctrl, client, runner, PipelineConfig::default())
            .with_telemetry(gw_state.telemetry.clone()),
    );
    let fail_app = build_router(Arc::new(IngressState {
        orchestrator: fail_orch,
        auth: Arc::new(ApiKeyAuth::disabled()),
        config: IngressConfig::default(),
    }));
    let fail_resp = fail_app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(fail_resp.status(), StatusCode::BAD_GATEWAY);

    // 6. P1-2 Prometheus `/metrics` exposition exposes TTFT, TPOT, P/D handoff, cache hit ratio,
    //    cache write tokens by TTL tier, retries, and error code distribution per (model, version).
    let prom = render_prometheus(&gw_state);
    assert!(prom.contains("laoyao_gateway_ttft_seconds_bucket{model=\"kimi-k3.1-pro\",version=\"v1\""));
    assert!(prom.contains("laoyao_gateway_tpot_seconds_bucket{model=\"kimi-k3.1-pro\",version=\"v1\""));
    assert!(prom.contains("laoyao_gateway_pd_handoff_duration_seconds_bucket{model=\"kimi-k3.1-pro\",version=\"v1\""));
    assert!(prom.contains("laoyao_gateway_cache_hit_ratio{model=\"kimi-k3.1-pro\",version=\"v1\"}"));
    assert!(prom.contains("laoyao_gateway_cache_write_tokens_total{model=\"kimi-k3.1-pro\",version=\"v1\",ttl_tier=\"1h\"} 256"));
    assert!(prom.contains("laoyao_gateway_pre_first_token_retries_total{model=\"kimi-k3.1-pro\",version=\"v1\"}"));
    assert!(prom.contains("laoyao_gateway_requests_total{model=\"kimi-k3.1-pro\",version=\"v1\",status_code=\"200\",error_type=\"none\"} 2"));
    assert!(prom.contains("status_code=\"400\",error_type=\"invalid_request_error\""));
    assert!(prom.contains("status_code=\"502\",error_type=\"upstream_error\""));

    // 7. Audit regression checks (#44, #51, P2 #7/#8/#9):
    //    - Uppercase `BEARER ` auth accepted;
    //    - Negative `stop_token_ids`, empty `/v1/completions` prompt, `tool_choice=required` with empty tools,
    //      and invalid `reasoning_effort: "disabled"` all fail fast with HTTP 400;
    //    - `/v1/completions` `logprobs: 0` succeeds (HTTP 200, not falsely rejected 400).
    let auth_app = build_router(Arc::new(IngressState {
        orchestrator: orch.clone(),
        auth: Arc::new(ApiKeyAuth::from_keys(vec!["k-upper".into()])),
        config: IngressConfig::default(),
    }));
    let upper_resp = auth_app
        .clone()
        .oneshot(
            Request::get("/v1/models")
                .header("Authorization", "BEARER k-upper")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(upper_resp.status(), StatusCode::OK, "case-insensitive BEARER auth must pass");

    for (path, body_val, desc) in [
        (
            "/v1/chat/completions",
            json!({
                "model": "kimi-k3.1-pro",
                "stop_token_ids": [-1],
                "messages": [{"role": "user", "content": "hi"}]
            }),
            "negative stop_token_ids",
        ),
        (
            "/v1/completions",
            json!({
                "model": "kimi-k3.1-pro",
                "prompt": ""
            }),
            "empty completions prompt",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "kimi-k3.1-pro",
                "tool_choice": "required",
                "messages": [{"role": "user", "content": "hi"}]
            }),
            "tool_choice=required without tools",
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "kimi-k3.1-pro",
                "reasoning_effort": "disabled",
                "messages": [{"role": "user", "content": "hi"}]
            }),
            "invalid reasoning_effort='disabled'",
        ),
    ] {
        let r = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header("Content-Type", "application/json")
                    .body(Body::from(body_val.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST, "{desc} must fail fast with 400");
    }

    // `/v1/completions` with `logprobs: 0` must be accepted (HTTP 200), not rejected 400.
    let lp0_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "kimi-k3.1-pro",
                        "prompt": "hello",
                        "logprobs": 0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(lp0_resp.status(), StatusCode::OK, "completions logprobs: 0 must return 200");
}
