use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use laoyao_text::{
    create_stream_parser, IncrementalDetokenizer, ParsedDelta, ParserKind, StopSequenceMatcher,
    StreamParser,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::control::{
    AdmissionPermit, ControlPlane, InstanceOutcome, RetryDecision, SelectedInstance,
};
use crate::execution::pipeline::context::RequestContext;
use crate::execution::pipeline::text_runner::TextRunner;
use crate::execution::transport::{
    InferClient, InferCompletion, InferError, InferFinishReason, InferSampling, InferStage,
    InferSubmit,
};
use crate::protocol::internal::{
    DeploymentMode, FinishReason, GatewayError, InferenceRequest, RemoteKvHint, RequestInput,
    StreamEvent, TokenId, TokenizeRequest, TokenizeResult, ToolCallDelta, Usage,
};

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub node_id: String,
    pub max_retries: usize,
    pub first_token_timeout: Duration,
    pub client_write_timeout: Duration,
    pub request_timeout: Duration,
    pub event_channel_capacity: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            node_id: "node0".to_string(),
            max_retries: 2,
            first_token_timeout: Duration::from_secs(30),
            client_write_timeout: Duration::from_secs(30),
            request_timeout: Duration::from_secs(300),
            event_channel_capacity: 64,
        }
    }
}

pub struct StartedInference {
    pub request_id: String,
    pub model: String,
    pub created: u64,
    pub events: mpsc::Receiver<StreamEvent>,
}

pub struct PipelineOrchestrator {
    control: Arc<dyn ControlPlane>,
    client: Arc<dyn InferClient>,
    text_runner: Arc<TextRunner>,
    config: PipelineConfig,
}

impl PipelineOrchestrator {
    pub fn new(
        control: Arc<dyn ControlPlane>,
        client: Arc<dyn InferClient>,
        text_runner: Arc<TextRunner>,
        config: PipelineConfig,
    ) -> Self {
        Self {
            control,
            client,
            text_runner,
            config,
        }
    }

    pub fn control(&self) -> &Arc<dyn ControlPlane> {
        &self.control
    }

    /// Short path for `/v1/tokenize`: resolves model assets and encodes on the CPU pool
    /// without consuming inference concurrency permits.
    pub async fn tokenize(&self, req: TokenizeRequest) -> Result<TokenizeResult, GatewayError> {
        let (_variant, assets) = self
            .control
            .resolve_assets_for_tokenize(&req.logical_model, req.explicit_version.as_deref())
            .await?;
        let token_ids = self.text_runner.encode_input(assets, req.input).await?;
        let count = token_ids.len();
        Ok(TokenizeResult {
            model: req.logical_model,
            token_ids: token_ids.as_ref().clone(),
            count,
        })
    }

    /// Two-step synchronous entry before committing HTTP 200 streaming headers:
    /// 1) Admit and lock `ModelVariant` via `control/`;
    /// 2) Render template and tokenize on the isolated CPU pool;
    /// 3) Spawn the decoupled background execution task feeding a bounded `mpsc` channel.
    pub async fn start_inference(
        &self,
        req: InferenceRequest,
        cancel_token: CancellationToken,
    ) -> Result<StartedInference, GatewayError> {
        let admitted = self
            .control
            .admit_and_resolve_variant(
                &req.logical_model,
                req.explicit_version.as_deref(),
                req.session_id.as_deref(),
            )
            .await?;

        let prompt_token_ids = self
            .text_runner
            .encode_input(admitted.assets.clone(), req.input.clone())
            .await?;

        let ctx = RequestContext::new(
            self.config.node_id.clone(),
            req.logical_model.clone(),
            admitted.variant,
            admitted.assets,
            prompt_token_ids,
            cancel_token,
        );

        let request_id = ctx.request_id.clone();
        let model = req.logical_model.clone();
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let (tx, rx) = mpsc::channel(self.config.event_channel_capacity.max(8));

        let control = self.control.clone();
        let client = self.client.clone();
        let config = self.config.clone();
        let mode = admitted.mode;
        let permit = admitted.permit;

        tokio::spawn(async move {
            run_request_task(control, client, config, mode, permit, ctx, req, tx).await;
        });

        Ok(StartedInference {
            request_id,
            model,
            created,
            events: rx,
        })
    }
}

struct OutputPipeline {
    detokenizer: IncrementalDetokenizer,
    stop_matcher: StopSequenceMatcher,
    parser: Box<dyn StreamParser>,
    client_write_timeout: Duration,
}

impl OutputPipeline {
    fn new(
        ctx: &RequestContext,
        stop_strings: Vec<String>,
        structured_chat_parser: bool,
        thinking_override: Option<bool>,
        client_write_timeout: Duration,
    ) -> Self {
        let parser = if structured_chat_parser {
            ctx.assets.text.new_parser(thinking_override)
        } else {
            create_stream_parser(ParserKind::Plain, false)
        };
        Self {
            detokenizer: ctx.assets.text.new_detokenizer(true),
            stop_matcher: StopSequenceMatcher::new(stop_strings),
            parser,
            client_write_timeout,
        }
    }

    async fn push_text(
        &mut self,
        text: &str,
        ctx: &mut RequestContext,
        tx: &mpsc::Sender<StreamEvent>,
    ) -> Result<bool, StepAbort> {
        if text.is_empty() {
            return Ok(false);
        }
        let step = self.stop_matcher.push(text);
        if !step.emitted.is_empty() {
            let deltas = self.parser.push(&step.emitted);
            emit_deltas(deltas, ctx, tx, self.client_write_timeout).await?;
        }
        Ok(step.hit_stop)
    }

    async fn push_tokens(
        &mut self,
        tokens: &[TokenId],
        ctx: &mut RequestContext,
        tx: &mpsc::Sender<StreamEvent>,
    ) -> Result<bool, StepAbort> {
        if tokens.is_empty() {
            return Ok(false);
        }
        ctx.emitted_token_ids.extend_from_slice(tokens);
        let piece = self
            .detokenizer
            .push_tokens(tokens)
            .map_err(|e| StepAbort::Fatal(GatewayError::Internal(e.to_string())))?;
        self.push_text(&piece, ctx, tx).await
    }

    async fn flush_all(
        &mut self,
        ctx: &mut RequestContext,
        tx: &mpsc::Sender<StreamEvent>,
    ) -> Result<(), StepAbort> {
        let tail_utf8 = self
            .detokenizer
            .flush()
            .map_err(|e| StepAbort::Fatal(GatewayError::Internal(e.to_string())))?;
        self.push_text(&tail_utf8, ctx, tx).await?;
        let tail_stop = self.stop_matcher.flush();
        if !tail_stop.is_empty() {
            let deltas = self.parser.push(&tail_stop);
            emit_deltas(deltas, ctx, tx, self.client_write_timeout).await?;
        }
        let tail_parsed = self.parser.finish();
        emit_deltas(tail_parsed, ctx, tx, self.client_write_timeout).await
    }
}

async fn emit_deltas(
    deltas: Vec<ParsedDelta>,
    ctx: &mut RequestContext,
    tx: &mpsc::Sender<StreamEvent>,
    client_write_timeout: Duration,
) -> Result<(), StepAbort> {
    for delta in deltas {
        ctx.first_token_sent = true;
        let evt = match delta {
            ParsedDelta::Reasoning(r) => StreamEvent::ReasoningDelta(r),
            ParsedDelta::Content(c) => StreamEvent::ContentDelta(c),
            ParsedDelta::ToolCall(tc) => {
                ctx.saw_tool_call = true;
                let id = tc.name.as_ref().map(|_| {
                    let s = ctx.request_id.len().saturating_sub(8);
                    format!("call_{}_{}", &ctx.request_id[s..], tc.tool_index)
                });
                StreamEvent::ToolCallDelta(ToolCallDelta {
                    index: tc.tool_index,
                    id,
                    name: tc.name,
                    arguments_delta: tc.arguments_delta,
                })
            }
        };
        if !matches!(
            tokio::time::timeout(client_write_timeout, tx.send(evt)).await,
            Ok(Ok(()))
        ) {
            return Err(StepAbort::ClientDisconnected);
        }
    }
    Ok(())
}

enum StepAbort {
    ClientDisconnected,
    Retryable {
        instance_id: String,
        err: GatewayError,
    },
    Fatal(GatewayError),
}

enum StageOutcome {
    Finished(FinishReason),
    HandoffComplete(Option<RemoteKvHint>),
}

struct AttemptEnv<'a> {
    control: &'a Arc<dyn ControlPlane>,
    client: &'a Arc<dyn InferClient>,
    config: &'a PipelineConfig,
    deadline: tokio::time::Instant,
    req: &'a InferenceRequest,
    tx: &'a mpsc::Sender<StreamEvent>,
}

fn build_eos_list(ctx: &RequestContext, req: &InferenceRequest) -> Vec<TokenId> {
    let mut eos = ctx.assets.default_eos_token_ids().to_vec();
    for &id in &req.sampling.stop_token_ids {
        if !eos.contains(&id) {
            eos.push(id);
        }
    }
    eos
}

fn map_infer_error(instance_id: &str, err: InferError) -> StepAbort {
    let gw_err = GatewayError::UpstreamError(err.to_string());
    if err.is_retryable() {
        StepAbort::Retryable {
            instance_id: instance_id.to_string(),
            err: gw_err,
        }
    } else {
        StepAbort::Fatal(gw_err)
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_request_task(
    control: Arc<dyn ControlPlane>,
    client: Arc<dyn InferClient>,
    config: PipelineConfig,
    mode: DeploymentMode,
    _permit: AdmissionPermit,
    mut ctx: RequestContext,
    req: InferenceRequest,
    tx: mpsc::Sender<StreamEvent>,
) {
    let env = AttemptEnv {
        control: &control,
        client: &client,
        config: &config,
        deadline: tokio::time::Instant::now() + config.request_timeout,
        req: &req,
        tx: &tx,
    };
    let mut excluded: Vec<String> = Vec::new();
    let mut attempt: usize = 0;

    loop {
        if ctx.cancel_token.is_cancelled() || tx.is_closed() {
            return;
        }
        if attempt > 0 {
            ctx.rotate_request_id();
        }

        let (structured_chat, thinking_override) = match &req.input {
            RequestInput::Chat { thinking, .. } => (true, *thinking),
            RequestInput::Prompt(_) => (false, None),
        };
        let mut output = OutputPipeline::new(
            &ctx,
            req.sampling.stop.clone(),
            structured_chat,
            thinking_override,
            config.client_write_timeout,
        );

        match run_attempt(&env, mode, &excluded, &mut ctx, &mut output).await {
            Ok(finish_reason) => {
                let usage = Usage::new(ctx.prompt_len(), ctx.emitted_token_ids.len());
                let _ = tx.send(StreamEvent::Usage(usage)).await;
                let _ = tx.send(StreamEvent::Finish(finish_reason)).await;
                return;
            }
            Err(StepAbort::ClientDisconnected) => {
                ctx.cancel_token.cancel();
                return;
            }
            Err(StepAbort::Retryable { instance_id, err }) => {
                let decision = control.report_outcome(&instance_id, InstanceOutcome::RetryableError);
                if !ctx.first_token_sent
                    && !ctx.cancel_token.is_cancelled()
                    && decision == RetryDecision::Retry
                    && attempt < config.max_retries
                {
                    excluded.push(instance_id);
                    attempt += 1;
                    continue;
                }
                let _ = tx.send(StreamEvent::Error(err)).await;
                return;
            }
            Err(StepAbort::Fatal(err)) => {
                let _ = tx.send(StreamEvent::Error(err)).await;
                return;
            }
        }
    }
}

async fn run_attempt(
    env: &AttemptEnv<'_>,
    mode: DeploymentMode,
    excluded: &[String],
    ctx: &mut RequestContext,
    output: &mut OutputPipeline,
) -> Result<FinishReason, StepAbort> {
    let mut prefill = env
        .control
        .select_prefill(
            &env.req.logical_model,
            &ctx.variant,
            env.req.session_id.as_deref(),
            ctx.prompt_token_ids.as_slice(),
            excluded,
        )
        .await
        .map_err(StepAbort::Fatal)?;

    // `prefill` (and its LoadGuard) is moved into `run_stage` and dropped before Decode starts.
    let prefill_id = prefill.instance_id.clone();
    let prefill_hint = prefill.remote_kv_hint.take();
    let handoff_hint = match run_stage(
        env,
        prefill,
        InferStage::Prefill,
        prefill_hint,
        mode == DeploymentMode::Disaggregated,
        ctx,
        output,
    )
    .await?
    {
        StageOutcome::Finished(reason) => {
            env.control.record_completed_turn(
                &ctx.variant,
                &prefill_id,
                ctx.prompt_token_ids.as_slice(),
                &ctx.emitted_token_ids,
            );
            return Ok(reason);
        }
        StageOutcome::HandoffComplete(hint) => hint,
    };

    let decode = env
        .control
        .select_decode(&ctx.variant, ctx.prompt_len(), excluded)
        .await
        .map_err(StepAbort::Fatal)?;
    let decode_id = decode.instance_id.clone();

    match run_stage(
        env,
        decode,
        InferStage::Decode,
        handoff_hint,
        false,
        ctx,
        output,
    )
    .await?
    {
        StageOutcome::Finished(reason) => {
            env.control.record_completed_turn(
                &ctx.variant,
                &decode_id,
                ctx.prompt_token_ids.as_slice(),
                &ctx.emitted_token_ids,
            );
            Ok(reason)
        }
        StageOutcome::HandoffComplete(_) => unreachable!("allow_handoff is false"),
    }
}

async fn run_stage(
    env: &AttemptEnv<'_>,
    selected: SelectedInstance,
    stage: InferStage,
    remote_kv: Option<RemoteKvHint>,
    allow_handoff: bool,
    ctx: &mut RequestContext,
    output: &mut OutputPipeline,
) -> Result<StageOutcome, StepAbort> {
    let id = &selected.instance_id;
    let submit = InferSubmit {
        request_id: ctx.request_id.clone(),
        prompt_token_ids: ctx.prompt_token_ids.clone(),
        max_new_tokens: env.req.sampling.max_new_tokens,
        eos_token_ids: build_eos_list(ctx, env.req),
        stage,
        remote_kv,
        sampling: InferSampling::from_params(&env.req.sampling),
        multimodal_items: Vec::new(),
    };
    let mut stream = env
        .client
        .open_stream(&selected.grpc_addr, submit)
        .await
        .map_err(|e| map_infer_error(id, e))?;

    loop {
        let next_deadline = if !ctx.first_token_sent {
            env.deadline
                .min(tokio::time::Instant::now() + env.config.first_token_timeout)
        } else {
            env.deadline
        };

        let event = tokio::select! {
            biased;
            _ = ctx.cancel_token.cancelled() => {
                stream.cancel();
                env.control.report_outcome(id, InstanceOutcome::Cancelled);
                return Err(StepAbort::ClientDisconnected);
            }
            _ = env.tx.closed() => {
                stream.cancel();
                env.control.report_outcome(id, InstanceOutcome::Cancelled);
                return Err(StepAbort::ClientDisconnected);
            }
            _ = tokio::time::sleep_until(next_deadline) => {
                stream.cancel();
                return Err(StepAbort::Retryable {
                    instance_id: id.clone(),
                    err: GatewayError::Timeout("upstream inference timed out".into()),
                });
            }
            ev = stream.next_event() => ev,
        };

        match event {
            None => {
                return Err(StepAbort::Retryable {
                    instance_id: id.clone(),
                    err: GatewayError::UpstreamError(
                        "upstream stream closed without terminal event".into(),
                    ),
                });
            }
            Some(Err(err)) => return Err(map_infer_error(id, err)),
            Some(Ok(ev)) => {
                if output.push_tokens(&ev.new_token_ids, ctx, env.tx).await? {
                    stream.cancel();
                    let tail = output.parser.finish();
                    emit_deltas(tail, ctx, env.tx, env.config.client_write_timeout).await?;
                    env.control.report_outcome(id, InstanceOutcome::Success);
                    return Ok(StageOutcome::Finished(FinishReason::StopSequence));
                }
                if let Some(comp) = ev.completion {
                    return match comp {
                        InferCompletion::HandoffComplete(meta) if allow_handoff => {
                            env.control.report_outcome(id, InstanceOutcome::Success);
                            Ok(StageOutcome::HandoffComplete(meta))
                        }
                        InferCompletion::HandoffComplete(_) => {
                            env.control.report_outcome(id, InstanceOutcome::NonRetryableError);
                            Err(StepAbort::Fatal(GatewayError::UpstreamError(format!(
                                "unexpected handoff_complete in {stage:?} stage"
                            ))))
                        }
                        InferCompletion::Finish(InferFinishReason::Error) => {
                            env.control.report_outcome(id, InstanceOutcome::NonRetryableError);
                            Err(StepAbort::Fatal(GatewayError::UpstreamError(
                                "backend reported FINISH_ERROR".into(),
                            )))
                        }
                        InferCompletion::Finish(reason) => {
                            output.flush_all(ctx, env.tx).await?;
                            env.control.report_outcome(id, InstanceOutcome::Success);
                            let mapped = match reason {
                                InferFinishReason::Eos if ctx.saw_tool_call => FinishReason::ToolCalls,
                                InferFinishReason::Eos => FinishReason::Eos,
                                InferFinishReason::Length => FinishReason::Length,
                                InferFinishReason::Cancelled => FinishReason::Cancelled,
                                InferFinishReason::Error => FinishReason::Error,
                            };
                            Ok(StageOutcome::Finished(mapped))
                        }
                    };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use laoyao_text::{
        ByteMockTokenizer, KimiK3Template, ModelTextAssets, ParserKind, TokenizerKind,
    };
    use tokio::sync::mpsc;

    use super::*;
    use crate::control::{
        AdmissionPermit, ControlPlane, LoadGuard, ModelAssets, ModelInfo, ResolvedAdmission,
        SelectedInstance,
    };
    use crate::execution::pipeline::text_runner::TextRunnerConfig;
    use crate::execution::transport::{InferEvent, InferStream};
    use crate::protocol::internal::{
        ChatMessage, ModelVariant, RequestInput, SamplingParams,
    };

    struct FakeControl {
        mode: DeploymentMode,
        assets: Arc<ModelAssets>,
        prefills: Vec<(String, String)>,
        decodes: Vec<(String, String)>,
        active_permits: Arc<AtomicUsize>,
        active_loads: Arc<Mutex<HashMap<String, usize>>>,
        outcomes: Arc<Mutex<Vec<(String, InstanceOutcome)>>>,
        decode_observed_p_load: Arc<Mutex<Option<usize>>>,
    }

    impl FakeControl {
        fn new(mode: DeploymentMode) -> Self {
            let text = Arc::new(ModelTextAssets {
                model_type: "kimi_k31".into(),
                tokenizer_kind: TokenizerKind::Tiktoken,
                tokenizer: Arc::new(ByteMockTokenizer::new()),
                template: Arc::new(KimiK3Template),
                parser_kind: ParserKind::KimiK3,
                eos_token_ids: vec![163586],
                max_context_tokens: 4096,
                thinking_enabled: true,
            });
            Self {
                mode,
                assets: Arc::new(ModelAssets::new(text)),
                prefills: vec![
                    ("p1".into(), "mock://p1".into()),
                    ("p2".into(), "mock://p2".into()),
                ],
                decodes: vec![("d1".into(), "mock://d1".into())],
                active_permits: Arc::new(AtomicUsize::new(0)),
                active_loads: Arc::new(Mutex::new(HashMap::new())),
                outcomes: Arc::new(Mutex::new(Vec::new())),
                decode_observed_p_load: Arc::new(Mutex::new(None)),
            }
        }

        fn make_load_guard(&self, id: &str) -> LoadGuard {
            let loads = self.active_loads.clone();
            let id_owned = id.to_string();
            *loads.lock().unwrap().entry(id_owned.clone()).or_insert(0) += 1;
            LoadGuard::new(move || {
                if let Some(v) = loads.lock().unwrap().get_mut(&id_owned) {
                    *v -= 1;
                }
            })
        }

        fn total_active_loads(&self) -> usize {
            self.active_loads.lock().unwrap().values().sum()
        }
    }

    #[async_trait]
    impl ControlPlane for FakeControl {
        async fn admit_and_resolve_variant(
            &self,
            logical_model: &str,
            explicit_version: Option<&str>,
            _session_id: Option<&str>,
        ) -> Result<ResolvedAdmission, GatewayError> {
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
            excluded: &[String],
        ) -> Result<SelectedInstance, GatewayError> {
            let (id, addr) = self
                .prefills
                .iter()
                .find(|(id, _)| !excluded.contains(id))
                .ok_or_else(|| GatewayError::ServiceUnavailable("no healthy prefill".into()))?;
            Ok(SelectedInstance {
                instance_id: id.clone(),
                grpc_addr: addr.clone(),
                remote_kv_hint: None,
                load_guard: self.make_load_guard(id),
            })
        }

        async fn select_decode(
            &self,
            _variant: &ModelVariant,
            _ctx_len: usize,
            excluded: &[String],
        ) -> Result<SelectedInstance, GatewayError> {
            // Snapshot P load at the exact instant Decode selection runs!
            let p_load = self
                .active_loads
                .lock()
                .unwrap()
                .get("p1")
                .copied()
                .unwrap_or(0);
            *self.decode_observed_p_load.lock().unwrap() = Some(p_load);

            let (id, addr) = self
                .decodes
                .iter()
                .find(|(id, _)| !excluded.contains(id))
                .ok_or_else(|| GatewayError::ServiceUnavailable("no healthy decode".into()))?;
            Ok(SelectedInstance {
                instance_id: id.clone(),
                grpc_addr: addr.clone(),
                remote_kv_hint: None,
                load_guard: self.make_load_guard(id),
            })
        }

        fn report_outcome(&self, instance_id: &str, outcome: InstanceOutcome) -> RetryDecision {
            self.outcomes
                .lock()
                .unwrap()
                .push((instance_id.into(), outcome));
            match outcome {
                InstanceOutcome::RetryableError => RetryDecision::Retry,
                _ => RetryDecision::Stop,
            }
        }

        fn is_ready(&self) -> bool {
            true
        }

        fn list_available_models(&self) -> Vec<ModelInfo> {
            vec![ModelInfo {
                id: "kimi-k3.1-pro".into(),
                created: 0,
            }]
        }
    }

    type StreamHandler = Box<
        dyn Fn(String, InferSubmit) -> Result<InferStream, InferError> + Send + Sync,
    >;

    struct MockInferClient {
        handler: StreamHandler,
    }

    #[async_trait]
    impl InferClient for MockInferClient {
        async fn open_stream(
            &self,
            addr: &str,
            submit: InferSubmit,
        ) -> Result<InferStream, InferError> {
            (self.handler)(addr.to_string(), submit)
        }
    }

    fn text_to_tokens(s: &str) -> Vec<TokenId> {
        s.as_bytes().iter().map(|&b| b as i32).collect()
    }

    fn sample_chat_req(stop: Vec<String>) -> InferenceRequest {
        InferenceRequest {
            logical_model: "kimi-k3.1-pro".into(),
            explicit_version: None,
            session_id: Some("sess-1".into()),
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
            },
            sampling: SamplingParams {
                max_new_tokens: 64,
                stop,
                ..Default::default()
            },
            stream: true,
            include_usage: true,
        }
    }

    #[tokio::test]
    async fn disaggregated_pd_handoff_preserves_request_id_and_releases_p_load_before_d() {
        let control = Arc::new(FakeControl::new(DeploymentMode::Disaggregated));
        let seen_submits = Arc::new(Mutex::new(Vec::<(
            String,
            String,
            InferStage,
            Option<RemoteKvHint>,
        )>::new()));
        let seen_clone = seen_submits.clone();

        let client = Arc::new(MockInferClient {
            handler: Box::new(move |addr, submit| {
                seen_clone.lock().unwrap().push((
                    addr.clone(),
                    submit.request_id.clone(),
                    submit.stage,
                    submit.remote_kv.clone(),
                ));
                let (tx, rx) = mpsc::channel(8);
                let rid = submit.request_id.clone();
                if submit.stage == InferStage::Prefill {
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(InferEvent {
                                request_id: rid,
                                new_token_ids: text_to_tokens("思考<|close|>think<|sep|>"),
                                completion: Some(InferCompletion::HandoffComplete(Some(
                                    RemoteKvHint::request_handoff("10.0.0.1:50051", "exp-1"),
                                ))),
                            }))
                            .await;
                    });
                } else {
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(InferEvent {
                                request_id: rid.clone(),
                                new_token_ids: text_to_tokens("<|open|>response<|sep|>你好"),
                                completion: None,
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(InferEvent {
                                request_id: rid,
                                new_token_ids: text_to_tokens(
                                    "世界<|close|>response<|sep|><|close|>message<|sep|>",
                                ),
                                completion: Some(InferCompletion::Finish(InferFinishReason::Eos)),
                            }))
                            .await;
                    });
                }
                Ok(InferStream::from_mock(submit.request_id, rx, |_| {}))
            }),
        });

        let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
        let orch = PipelineOrchestrator::new(
            control.clone(),
            client,
            runner,
            PipelineConfig::default(),
        );

        let mut started = orch
            .start_inference(sample_chat_req(vec![]), CancellationToken::new())
            .await
            .unwrap();

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut finish = None;
        while let Some(ev) = started.events.recv().await {
            match ev {
                StreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                StreamEvent::ContentDelta(c) => content.push_str(&c),
                StreamEvent::Finish(f) => finish = Some(f),
                _ => {}
            }
        }

        assert_eq!(reasoning, "思考");
        assert_eq!(content, "你好世界");
        assert_eq!(finish, Some(FinishReason::Eos));

        // Verify same request_id & HandoffComplete -> RemoteKVHint was forwarded from P -> D.
        let calls = seen_submits.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].2, InferStage::Prefill);
        assert_eq!(calls[1].2, InferStage::Decode);
        assert_eq!(calls[0].1, calls[1].1);
        assert_eq!(
            calls[1].3,
            Some(RemoteKvHint::request_handoff("10.0.0.1:50051", "exp-1"))
        );

        // Verify P LoadGuard was dropped BEFORE Decode selection ran!
        assert_eq!(*control.decode_observed_p_load.lock().unwrap(), Some(0));

        // Verify zero leaked permits or loads!
        assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
        assert_eq!(control.total_active_loads(), 0);
    }

    #[tokio::test]
    async fn pre_first_token_failure_rotates_request_id_and_retries_on_backup_instance() {
        let control = Arc::new(FakeControl::new(DeploymentMode::Hybrid));
        let attempts = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let attempts_c = attempts.clone();

        let client = Arc::new(MockInferClient {
            handler: Box::new(move |addr, submit| {
                attempts_c
                    .lock()
                    .unwrap()
                    .push((addr.clone(), submit.request_id.clone()));
                if addr == "mock://p1" {
                    return Err(InferError::Retryable("p1 down".into()));
                }
                let (tx, rx) = mpsc::channel(4);
                let rid = submit.request_id.clone();
                tokio::spawn(async move {
                    let _ = tx
                        .send(Ok(InferEvent {
                            request_id: rid,
                            new_token_ids: text_to_tokens(
                                "<|close|>think<|sep|><|open|>response<|sep|>ok<|close|>response<|sep|>",
                            ),
                            completion: Some(InferCompletion::Finish(InferFinishReason::Eos)),
                        }))
                        .await;
                });
                Ok(InferStream::from_mock(submit.request_id, rx, |_| {}))
            }),
        });

        let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
        let orch = PipelineOrchestrator::new(
            control.clone(),
            client,
            runner,
            PipelineConfig::default(),
        );

        let mut started = orch
            .start_inference(sample_chat_req(vec![]), CancellationToken::new())
            .await
            .unwrap();

        let mut content = String::new();
        while let Some(ev) = started.events.recv().await {
            if let StreamEvent::ContentDelta(c) = ev {
                content.push_str(&c);
            }
        }
        assert_eq!(content, "ok");

        let log = attempts.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].0, "mock://p1");
        assert_eq!(log[1].0, "mock://p2");
        assert_ne!(log[0].1, log[1].1, "retry must rotate request_id");
        assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
        assert_eq!(control.total_active_loads(), 0);
    }

    #[tokio::test]
    async fn stop_sequence_and_client_disconnect_cancel_backend_with_zero_leaks() {
        let control = Arc::new(FakeControl::new(DeploymentMode::Hybrid));
        let cancelled = Arc::new(Mutex::new(Vec::<String>::new()));
        let cancelled_c = cancelled.clone();

        let client = Arc::new(MockInferClient {
            handler: Box::new(move |_addr, submit| {
                let (tx, rx) = mpsc::channel(4);
                let rid = submit.request_id.clone();
                let canc = cancelled_c.clone();
                tokio::spawn(async move {
                    let _ = tx
                        .send(Ok(InferEvent {
                            request_id: rid.clone(),
                            new_token_ids: text_to_tokens(
                                "<|close|>think<|sep|><|open|>response<|sep|>hello STOP world",
                            ),
                            completion: None,
                        }))
                        .await;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
                Ok(InferStream::from_mock(submit.request_id, rx, move |id| {
                    canc.lock().unwrap().push(id.to_string());
                }))
            }),
        });

        let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
        let orch = PipelineOrchestrator::new(
            control.clone(),
            client,
            runner,
            PipelineConfig::default(),
        );

        let mut started = orch
            .start_inference(sample_chat_req(vec![" STOP".into()]), CancellationToken::new())
            .await
            .unwrap();

        let mut content = String::new();
        let mut finish = None;
        while let Some(ev) = started.events.recv().await {
            match ev {
                StreamEvent::ContentDelta(c) => content.push_str(&c),
                StreamEvent::Finish(f) => finish = Some(f),
                _ => {}
            }
        }
        assert_eq!(content, "hello");
        assert_eq!(finish, Some(FinishReason::StopSequence));
        assert_eq!(cancelled.lock().unwrap().len(), 1);
        assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
        assert_eq!(control.total_active_loads(), 0);

        // Also test /v1/tokenize short path doesn't touch inference permits.
        let tok_res = orch
            .tokenize(TokenizeRequest {
                logical_model: "kimi-k3.1-pro".into(),
                explicit_version: None,
                input: RequestInput::Prompt("abc".into()),
            })
            .await
            .unwrap();
        assert_eq!(tok_res.count, 3);
        assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn slow_client_write_timeout_cancels_backend_and_releases_guards() {
        let control = Arc::new(FakeControl::new(DeploymentMode::Hybrid));
        let cancelled = Arc::new(Mutex::new(Vec::<String>::new()));
        let cancelled_c = cancelled.clone();

        let client = Arc::new(MockInferClient {
            handler: Box::new(move |_addr, submit| {
                let (tx, rx) = mpsc::channel(64);
                let rid = submit.request_id.clone();
                let canc = cancelled_c.clone();
                tokio::spawn(async move {
                    // Flood more events than the bounded channel capacity (8).
                    let _ = tx
                        .send(Ok(InferEvent {
                            request_id: rid.clone(),
                            new_token_ids: text_to_tokens(
                                "<|close|>think<|sep|><|open|>response<|sep|>",
                            ),
                            completion: None,
                        }))
                        .await;
                    for _ in 0..32 {
                        if tx
                            .send(Ok(InferEvent {
                                request_id: rid.clone(),
                                new_token_ids: text_to_tokens("chunk "),
                                completion: None,
                            }))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
                Ok(InferStream::from_mock(submit.request_id, rx, move |id| {
                    canc.lock().unwrap().push(id.to_string());
                }))
            }),
        });

        let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
        let orch = PipelineOrchestrator::new(
            control.clone(),
            client,
            runner,
            PipelineConfig {
                client_write_timeout: Duration::from_millis(60),
                event_channel_capacity: 8,
                ..Default::default()
            },
        );

        // Deliberately keep `_started` alive without ever reading from `events`!
        let _started = orch
            .start_inference(sample_chat_req(vec![]), CancellationToken::new())
            .await
            .unwrap();

        for _ in 0..40 {
            if !cancelled.lock().unwrap().is_empty()
                && control.active_permits.load(Ordering::SeqCst) == 0
                && control.total_active_loads() == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        assert_eq!(cancelled.lock().unwrap().len(), 1);
        assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
        assert_eq!(control.total_active_loads(), 0);
    }
}
