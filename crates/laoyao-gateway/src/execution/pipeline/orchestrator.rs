use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use laoyao_text::{
    create_stream_parser, IncrementalDetokenizer, ParsedDelta, ParserKind, StopSequenceMatcher,
    StreamParser,
};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::control::{
    AdmissionPermit, ControlPlane, InstanceOutcome, RetryDecision, SelectedInstance,
};
use crate::execution::pipeline::context::RequestContext;
use crate::execution::pipeline::text_runner::TextRunner;
use crate::execution::transport::{
    InferClient, InferCompletion, InferError, InferFinishReason, InferSampling, InferStage,
    InferSubmit, InferTokenLogprob,
};
use crate::protocol::internal::{
    DeploymentMode, FinishReason, GatewayError, InferenceRequest, RemoteKvHint, RequestInput,
    ResponseHeaderMeta, StreamEvent, TokenId, TokenLogprobEntry, TokenizeRequest, TokenizeResult,
    ToolCallDelta, TopLogprobEntry, Usage,
};
use crate::state::RequestTelemetry;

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
    pub header_meta: ResponseHeaderMeta,
    pub events: mpsc::Receiver<StreamEvent>,
}

pub struct PipelineOrchestrator {
    control: Arc<dyn ControlPlane>,
    client: Arc<dyn InferClient>,
    text_runner: Arc<TextRunner>,
    telemetry: Arc<RequestTelemetry>,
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
            telemetry: Arc::new(RequestTelemetry::new()),
            config,
        }
    }

    pub fn with_telemetry(mut self, telemetry: Arc<RequestTelemetry>) -> Self {
        self.telemetry = telemetry;
        self
    }

    pub fn control(&self) -> &Arc<dyn ControlPlane> {
        &self.control
    }

    pub fn telemetry(&self) -> &Arc<RequestTelemetry> {
        &self.telemetry
    }

    /// Short path for `/v1/tokenize`: resolves model assets and encodes on the CPU pool
    /// without consuming inference concurrency permits.
    pub async fn tokenize(&self, req: TokenizeRequest) -> Result<TokenizeResult, GatewayError> {
        let (_variant, assets) = self
            .control
            .resolve_assets_for_tokenize(&req.logical_model, req.explicit_version.as_deref())
            .await?;
        let cancel = CancellationToken::new();
        let encoded = self
            .text_runner
            .encode_input(assets, req.input, &cancel)
            .await?;
        let count = encoded.token_ids.len();
        Ok(TokenizeResult {
            model: req.logical_model,
            token_ids: encoded.token_ids.as_ref().clone(),
            count,
        })
    }

    /// Synchronous entry before committing HTTP 200 streaming headers:
    /// 1) Admit and lock `ModelVariant` via `control/`;
    /// 2) Fetch images (if any), preprocess vision inputs, render template and tokenize on CPU pool;
    /// 3) Enforce `max_model_len` + `max_new_tokens` budget before touching inference backends;
    /// 4) Spawn the background execution task and wait until Prefill/first-event header metadata
    ///    (cache write tokens & TTL tier, after any pre-first-token retries) is ready or fails fast.
    pub async fn start_inference(
        &self,
        mut req: InferenceRequest,
        cancel_token: CancellationToken,
    ) -> Result<StartedInference, GatewayError> {
        let admitted = match self
            .control
            .admit_and_resolve_variant(
                &req.logical_model,
                req.explicit_version.as_deref(),
                req.session_id.as_deref(),
            )
            .await
        {
            Ok(a) => a,
            Err(err) => {
                // Bucket unadmitted/unknown models under a fixed label so untrusted model/version
                // strings cannot create unbounded Prometheus telemetry series.
                self.telemetry.record_outcome(
                    "_unadmitted",
                    "_unknown",
                    err.status_code().as_u16(),
                    err.error_type(),
                );
                return Err(err);
            }
        };

        let model_name = req.logical_model.clone();
        let version_name = admitted.variant.weight_version.clone();

        let encoded = match self
            .text_runner
            .encode_input(admitted.assets.clone(), req.input.clone(), &cancel_token)
            .await
            .and_then(|enc| {
                validate_stop_token_ids(
                    &req.sampling.stop_token_ids,
                    admitted.assets.text.tokenizer.vocab_size(),
                )?;
                validate_context_budget(
                    enc.token_ids.len(),
                    admitted.assets.max_context_tokens(),
                    &mut req.sampling,
                )?;
                Ok(enc)
            }) {
            Ok(e) => e,
            Err(err) => {
                self.telemetry.record_outcome(
                    &model_name,
                    &version_name,
                    err.status_code().as_u16(),
                    err.error_type(),
                );
                return Err(err);
            }
        };

        let ctx = RequestContext::new(
            self.config.node_id.clone(),
            model_name.clone(),
            admitted.variant,
            admitted.assets,
            encoded.token_ids,
            encoded.multimodal_items,
            encoded.structural_tag,
            cancel_token.clone(),
        );

        let request_id = ctx.request_id.clone();
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let (tx, rx) = mpsc::channel(self.config.event_channel_capacity.max(8));
        let (ready_tx, ready_rx) = oneshot::channel();

        let control = self.control.clone();
        let client = self.client.clone();
        let telemetry = self.telemetry.clone();
        let config = self.config.clone();
        let mode = admitted.mode;
        let permit = admitted.permit;

        tokio::spawn(async move {
            run_request_task(
                control, client, telemetry, config, mode, permit, ctx, req, tx, ready_tx,
            )
            .await;
        });

        let header_meta = tokio::select! {
            biased;
            _ = cancel_token.cancelled() => return Err(GatewayError::Cancelled),
            res = ready_rx => match res {
                Ok(Ok(meta)) => meta,
                Ok(Err(err)) => return Err(err),
                Err(_) => return Err(GatewayError::Cancelled),
            },
        };

        Ok(StartedInference {
            request_id,
            model: model_name,
            created,
            header_meta,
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

    fn filter_parsed(&mut self, deltas: Vec<ParsedDelta>) -> (Vec<ParsedDelta>, bool) {
        let mut filtered = Vec::with_capacity(deltas.len());
        let mut hit_stop = false;
        for delta in deltas {
            match delta {
                ParsedDelta::Content(c) => {
                    let step = self.stop_matcher.push(&c);
                    if !step.emitted.is_empty() {
                        filtered.push(ParsedDelta::Content(step.emitted));
                    }
                    if step.hit_stop {
                        hit_stop = true;
                        break;
                    }
                }
                other => filtered.push(other),
            }
        }
        (filtered, hit_stop)
    }

    async fn push_text(
        &mut self,
        text: &str,
        ctx: &mut RequestContext,
        env: &AttemptEnv<'_>,
        ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
    ) -> Result<bool, StepAbort> {
        if text.is_empty() {
            return Ok(false);
        }
        let deltas = self.parser.push(text);
        let (filtered, hit_stop) = self.filter_parsed(deltas);
        emit_deltas(filtered, ctx, env, ready_tx, self.client_write_timeout).await?;
        Ok(hit_stop)
    }

    async fn push_tokens(
        &mut self,
        tokens: &[TokenId],
        raw_logprobs: &[InferTokenLogprob],
        ctx: &mut RequestContext,
        env: &AttemptEnv<'_>,
        ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
    ) -> Result<bool, StepAbort> {
        if tokens.is_empty() {
            return Ok(false);
        }
        if ctx.first_token_at.is_none() {
            let now = Instant::now();
            ctx.first_token_at = Some(now);
            env.telemetry.record_ttft(
                &ctx.logical_model,
                &ctx.variant.weight_version,
                now.duration_since(ctx.started_at),
            );
        }

        // When stop sequences are configured, advance token-by-token so a stop match never
        // leaks post-stop `token_logprobs` or over-counts emitted tokens.
        if self.stop_matcher.has_stops() {
            for (idx, &tok) in tokens.iter().enumerate() {
                let piece = self
                    .detokenizer
                    .push_tokens(&[tok])
                    .map_err(|e| StepAbort::Fatal(GatewayError::Internal(e.to_string())))?;
                let deltas = if piece.is_empty() {
                    Vec::new()
                } else {
                    self.parser.push(&piece)
                };
                let (filtered, hit_stop) = self.filter_parsed(deltas);
                if !hit_stop {
                    ctx.emitted_token_ids.push(tok);
                    if let Some(lp) = raw_logprobs.get(idx) {
                        append_token_logprobs(ctx, std::slice::from_ref(lp))?;
                    }
                }
                emit_deltas(filtered, ctx, env, ready_tx, self.client_write_timeout).await?;
                if hit_stop {
                    return Ok(true);
                }
            }
            return Ok(false);
        }

        ctx.emitted_token_ids.extend_from_slice(tokens);
        if !raw_logprobs.is_empty() {
            append_token_logprobs(ctx, raw_logprobs)?;
        }
        let piece = self
            .detokenizer
            .push_tokens(tokens)
            .map_err(|e| StepAbort::Fatal(GatewayError::Internal(e.to_string())))?;
        self.push_text(&piece, ctx, env, ready_tx).await
    }

    async fn flush_all(
        &mut self,
        ctx: &mut RequestContext,
        env: &AttemptEnv<'_>,
        ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
    ) -> Result<bool, StepAbort> {
        let tail_utf8 = self
            .detokenizer
            .flush()
            .map_err(|e| StepAbort::Fatal(GatewayError::Internal(e.to_string())))?;
        if self.push_text(&tail_utf8, ctx, env, ready_tx).await? {
            flush_pending_logprobs(ctx, env, ready_tx, self.client_write_timeout).await?;
            return Ok(true);
        }
        let tail_parsed = self.parser.finish();
        let (filtered, hit_stop) = self.filter_parsed(tail_parsed);
        emit_deltas(filtered, ctx, env, ready_tx, self.client_write_timeout).await?;
        if hit_stop {
            flush_pending_logprobs(ctx, env, ready_tx, self.client_write_timeout).await?;
            return Ok(true);
        }
        let tail_stop = self.stop_matcher.flush();
        if !tail_stop.is_empty() {
            emit_deltas(
                vec![ParsedDelta::Content(tail_stop)],
                ctx,
                env,
                ready_tx,
                self.client_write_timeout,
            )
            .await?;
        }
        flush_pending_logprobs(ctx, env, ready_tx, self.client_write_timeout).await?;
        Ok(false)
    }
}

fn commit_headers(
    ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
    ctx: &RequestContext,
    env: &AttemptEnv<'_>,
) {
    if let Some(tx) = ready_tx.take() {
        let _ = tx.send(Ok(ctx.response_header_meta(env.req.cache_ttl_tier)));
    }
}

fn decode_single_token_text(
    ctx: &RequestContext,
    token_id: TokenId,
) -> Result<(String, Vec<u8>), StepAbort> {
    let bytes = ctx
        .assets
        .text
        .tokenizer
        .decode_bytes(&[token_id], false)
        .map_err(|e| StepAbort::Fatal(GatewayError::Internal(e.to_string())))?;
    let token = String::from_utf8_lossy(&bytes).into_owned();
    Ok((token, bytes))
}

const LOGPROB_FINITE_FLOOR: f32 = -9999.0;

fn sanitize_logprob(lp: f32) -> f32 {
    if lp.is_finite() {
        lp
    } else if lp.is_sign_positive() {
        0.0
    } else {
        LOGPROB_FINITE_FLOOR
    }
}

fn append_token_logprobs(
    ctx: &mut RequestContext,
    raw: &[InferTokenLogprob],
) -> Result<(), StepAbort> {
    ctx.pending_logprobs.reserve(raw.len());
    for item in raw {
        let (token, bytes) = decode_single_token_text(ctx, item.token_id)?;
        let mut top_logprobs = Vec::with_capacity(item.top_logprobs.len());
        for top in &item.top_logprobs {
            if !top.logprob.is_finite() {
                continue;
            }
            let (t_str, t_bytes) = decode_single_token_text(ctx, top.token_id)?;
            top_logprobs.push(TopLogprobEntry {
                token: t_str,
                logprob: top.logprob,
                bytes: t_bytes,
            });
        }
        ctx.pending_logprobs.push(TokenLogprobEntry {
            token,
            logprob: sanitize_logprob(item.logprob),
            bytes,
            top_logprobs,
        });
    }
    Ok(())
}

async fn flush_pending_logprobs(
    ctx: &mut RequestContext,
    env: &AttemptEnv<'_>,
    ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
    client_write_timeout: Duration,
) -> Result<(), StepAbort> {
    if ctx.pending_logprobs.is_empty() {
        return Ok(());
    }
    commit_headers(ready_tx, ctx, env);
    let batch = std::mem::take(&mut ctx.pending_logprobs);
    if !matches!(
        tokio::time::timeout(client_write_timeout, env.tx.send(StreamEvent::LogprobsDelta(batch)))
            .await,
        Ok(Ok(()))
    ) {
        return Err(StepAbort::ClientDisconnected);
    }
    Ok(())
}

async fn emit_deltas(
    deltas: Vec<ParsedDelta>,
    ctx: &mut RequestContext,
    env: &AttemptEnv<'_>,
    ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
    client_write_timeout: Duration,
) -> Result<(), StepAbort> {
    if !deltas.is_empty() && !ctx.pending_logprobs.is_empty() {
        if !ctx.first_token_sent {
            ctx.first_token_sent = true;
            commit_headers(ready_tx, ctx, env);
        }
        flush_pending_logprobs(ctx, env, ready_tx, client_write_timeout).await?;
    }
    for delta in deltas {
        if !ctx.first_token_sent {
            ctx.first_token_sent = true;
            commit_headers(ready_tx, ctx, env);
        }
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
            tokio::time::timeout(client_write_timeout, env.tx.send(evt)).await,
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
    telemetry: &'a Arc<RequestTelemetry>,
    config: &'a PipelineConfig,
    deadline: tokio::time::Instant,
    req: &'a InferenceRequest,
    tx: &'a mpsc::Sender<StreamEvent>,
}

fn validate_stop_token_ids(
    stop_token_ids: &[TokenId],
    vocab_size: Option<usize>,
) -> Result<(), GatewayError> {
    for &id in stop_token_ids {
        if id < 0 {
            return Err(GatewayError::InvalidRequest(format!(
                "stop_token_ids contains negative token id {id}"
            )));
        }
        if let Some(vs) = vocab_size {
            if (id as usize) >= vs {
                return Err(GatewayError::InvalidRequest(format!(
                    "stop_token_id {id} is out of vocabulary range [0, {vs})"
                )));
            }
        }
    }
    Ok(())
}

fn validate_context_budget(
    prompt_len: usize,
    max_ctx: usize,
    sampling: &mut crate::protocol::internal::SamplingParams,
) -> Result<(), GatewayError> {
    if prompt_len == 0 {
        return Err(GatewayError::InvalidRequest(
            "encoded prompt must contain at least 1 token".into(),
        ));
    }
    if max_ctx == 0 {
        return Ok(());
    }
    if prompt_len >= max_ctx {
        return Err(GatewayError::InvalidRequest(format!(
            "prompt length {prompt_len} exceeds or equals model max_model_len {max_ctx}"
        )));
    }
    let remaining = (max_ctx - prompt_len) as u64;
    if sampling.explicit_max_tokens {
        if sampling.max_new_tokens > remaining {
            return Err(GatewayError::InvalidRequest(format!(
                "requested max_tokens ({}) + prompt_tokens ({prompt_len}) exceeds model max_model_len ({max_ctx}); maximum allowed completion tokens is {remaining}",
                sampling.max_new_tokens
            )));
        }
    } else {
        sampling.max_new_tokens = sampling.max_new_tokens.min(remaining);
        if let Some(min_t) = sampling.min_tokens {
            if min_t > sampling.max_new_tokens {
                return Err(GatewayError::InvalidRequest(format!(
                    "min_tokens ({min_t}) exceeds remaining context budget ({})",
                    sampling.max_new_tokens
                )));
            }
        }
    }
    Ok(())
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

async fn send_bounded_event(
    tx: &mpsc::Sender<StreamEvent>,
    ev: StreamEvent,
    timeout: Duration,
    cancel: &CancellationToken,
) {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => {}
        _ = tokio::time::timeout(timeout, tx.send(ev)) => {}
    }
}

async fn deliver_error(
    ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
    tx: &mpsc::Sender<StreamEvent>,
    err: GatewayError,
    timeout: Duration,
    cancel: &CancellationToken,
) {
    if let Some(rtx) = ready_tx.take() {
        let _ = rtx.send(Err(err));
    } else {
        send_bounded_event(tx, StreamEvent::Error(err), timeout, cancel).await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_request_task(
    control: Arc<dyn ControlPlane>,
    client: Arc<dyn InferClient>,
    telemetry: Arc<RequestTelemetry>,
    config: PipelineConfig,
    mode: DeploymentMode,
    _permit: AdmissionPermit,
    mut ctx: RequestContext,
    req: InferenceRequest,
    tx: mpsc::Sender<StreamEvent>,
    ready_tx: oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>,
) {
    let env = AttemptEnv {
        control: &control,
        client: &client,
        telemetry: &telemetry,
        config: &config,
        deadline: tokio::time::Instant::now() + config.request_timeout,
        req: &req,
        tx: &tx,
    };
    let mut ready_tx = Some(ready_tx);
    let mut excluded: Vec<String> = Vec::new();
    let mut attempt: usize = 0;

    loop {
        if ctx.cancel_token.is_cancelled() || tx.is_closed() {
            telemetry.record_outcome(
                &ctx.logical_model,
                &ctx.variant.weight_version,
                499,
                "cancelled_error",
            );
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

        match run_attempt(&env, mode, &excluded, &mut ctx, &mut output, &mut ready_tx).await {
            Ok(finish_reason) => {
                commit_headers(&mut ready_tx, &ctx, &env);
                let cu = ctx.effective_cache_usage(req.cache_ttl_tier);
                let header_meta = ctx.response_header_meta(req.cache_ttl_tier);
                let usage = Usage::with_cache(
                    ctx.prompt_len(),
                    ctx.emitted_token_ids.len(),
                    cu.cached_tokens,
                    cu.cache_write_tokens,
                );
                if let Some(first_at) = ctx.first_token_at {
                    let emitted = ctx.emitted_token_ids.len();
                    if emitted > 1 {
                        let decode_dur = Instant::now().duration_since(first_at);
                        let tpot = decode_dur.div_f64((emitted - 1) as f64);
                        telemetry.record_tpot(
                            &ctx.logical_model,
                            &ctx.variant.weight_version,
                            tpot,
                        );
                    }
                }
                telemetry.record_tokens(
                    &ctx.logical_model,
                    &ctx.variant.weight_version,
                    ctx.prompt_len() as u64,
                    ctx.emitted_token_ids.len() as u64,
                    cu,
                );
                telemetry.record_outcome(
                    &ctx.logical_model,
                    &ctx.variant.weight_version,
                    200,
                    "none",
                );
                send_bounded_event(
                    &tx,
                    StreamEvent::Usage { usage, header_meta },
                    config.client_write_timeout,
                    &ctx.cancel_token,
                )
                .await;
                send_bounded_event(
                    &tx,
                    StreamEvent::Finish(finish_reason),
                    config.client_write_timeout,
                    &ctx.cancel_token,
                )
                .await;
                return;
            }
            Err(StepAbort::ClientDisconnected) => {
                telemetry.record_outcome(
                    &ctx.logical_model,
                    &ctx.variant.weight_version,
                    499,
                    "cancelled_error",
                );
                ctx.cancel_token.cancel();
                return;
            }
            Err(StepAbort::Retryable { instance_id, err }) => {
                let can_retry = !ctx.first_token_sent
                    && !ctx.cancel_token.is_cancelled()
                    && attempt < config.max_retries;
                let outcome = if can_retry {
                    InstanceOutcome::RetryableError
                } else {
                    InstanceOutcome::UpstreamFailureNoRetry
                };
                let decision = control.report_outcome(&instance_id, outcome);
                if can_retry && decision == RetryDecision::Retry {
                    telemetry.record_pre_first_token_retry(
                        &ctx.logical_model,
                        &ctx.variant.weight_version,
                    );
                    excluded.push(instance_id);
                    attempt += 1;
                    continue;
                }
                telemetry.record_outcome(
                    &ctx.logical_model,
                    &ctx.variant.weight_version,
                    err.status_code().as_u16(),
                    err.error_type(),
                );
                deliver_error(
                    &mut ready_tx,
                    &tx,
                    err,
                    config.client_write_timeout,
                    &ctx.cancel_token,
                )
                .await;
                return;
            }
            Err(StepAbort::Fatal(err)) => {
                telemetry.record_outcome(
                    &ctx.logical_model,
                    &ctx.variant.weight_version,
                    err.status_code().as_u16(),
                    err.error_type(),
                );
                deliver_error(
                    &mut ready_tx,
                    &tx,
                    err,
                    config.client_write_timeout,
                    &ctx.cancel_token,
                )
                .await;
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
    ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
) -> Result<FinishReason, StepAbort> {
    let mut prefill = env
        .control
        .select_prefill(
            &env.req.logical_model,
            &ctx.variant,
            env.req.session_id.as_deref(),
            ctx.prompt_token_ids.as_slice(),
            &ctx.mm_spans,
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
        None,
        ctx,
        output,
        ready_tx,
    )
    .await?
    {
        StageOutcome::Finished(reason) => {
            env.control.record_completed_turn(
                &ctx.variant,
                &prefill_id,
                ctx.prompt_token_ids.as_slice(),
                &ctx.emitted_token_ids,
                &ctx.mm_spans,
            );
            return Ok(reason);
        }
        StageOutcome::HandoffComplete(hint) => {
            env.control.record_completed_turn(
                &ctx.variant,
                &prefill_id,
                ctx.prompt_token_ids.as_slice(),
                &[],
                &ctx.mm_spans,
            );
            hint
        }
    };

    let handoff_started_at = Instant::now();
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
        Some(handoff_started_at),
        ctx,
        output,
        ready_tx,
    )
    .await?
    {
        StageOutcome::Finished(reason) => {
            env.control.record_completed_turn(
                &ctx.variant,
                &decode_id,
                ctx.prompt_token_ids.as_slice(),
                &ctx.emitted_token_ids,
                &ctx.mm_spans,
            );
            Ok(reason)
        }
        StageOutcome::HandoffComplete(_) => unreachable!("allow_handoff is false"),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_stage(
    env: &AttemptEnv<'_>,
    selected: SelectedInstance,
    stage: InferStage,
    remote_kv: Option<RemoteKvHint>,
    allow_handoff: bool,
    mut handoff_started_at: Option<Instant>,
    ctx: &mut RequestContext,
    output: &mut OutputPipeline,
    ready_tx: &mut Option<oneshot::Sender<Result<ResponseHeaderMeta, GatewayError>>>,
) -> Result<StageOutcome, StepAbort> {
    let id = &selected.instance_id;
    let submit = InferSubmit {
        request_id: ctx.request_id.clone(),
        prompt_token_ids: ctx.prompt_token_ids.clone(),
        max_new_tokens: env.req.sampling.max_new_tokens,
        eos_token_ids: build_eos_list(ctx, env.req),
        stage,
        remote_kv,
        sampling: InferSampling::from_params(&env.req.sampling, ctx.structural_tag.clone()),
        multimodal_items: ctx.multimodal_items.clone(),
        cache_ttl_tier: env.req.cache_ttl_tier,
    };
    let first_token_deadline = env
        .deadline
        .min(tokio::time::Instant::now() + env.config.first_token_timeout);
    let open_deadline = if !ctx.first_token_sent {
        first_token_deadline
    } else {
        env.deadline
    };

    let mut stream = tokio::select! {
        biased;
        _ = ctx.cancel_token.cancelled() => {
            env.control.report_outcome(id, InstanceOutcome::Cancelled);
            return Err(StepAbort::ClientDisconnected);
        }
        _ = env.tx.closed() => {
            env.control.report_outcome(id, InstanceOutcome::Cancelled);
            return Err(StepAbort::ClientDisconnected);
        }
        _ = tokio::time::sleep_until(open_deadline) => {
            return Err(StepAbort::Retryable {
                instance_id: id.clone(),
                err: GatewayError::Timeout("upstream inference timed out before stream open".into()),
            });
        }
        res = env.client.open_stream(&selected.grpc_addr, submit) => {
            res.map_err(|e| map_infer_error(id, e))?
        }
    };

    loop {
        let next_deadline = if !ctx.first_token_sent {
            first_token_deadline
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
                if let Some(started_at) = handoff_started_at.take() {
                    env.telemetry.record_pd_handoff(
                        &ctx.logical_model,
                        &ctx.variant.weight_version,
                        Instant::now().duration_since(started_at),
                    );
                }
                // Capture Prefill/Hybrid cache usage BEFORE emitting deltas so SSE 200 headers
                // carry exact `Msh-Usage-Cache-Write-Tokens-{5m,1h}` and survive P->D handoff.
                if let Some(cu) = ev.cache_usage {
                    ctx.record_cache_usage(cu, env.req.cache_ttl_tier);
                }
                if !ev.token_logprobs.is_empty()
                    && ev.token_logprobs.len() != ev.new_token_ids.len()
                {
                    env.control
                        .report_outcome(id, InstanceOutcome::NonRetryableError);
                    return Err(StepAbort::Fatal(GatewayError::UpstreamError(format!(
                        "token_logprobs length ({}) != new_token_ids length ({})",
                        ev.token_logprobs.len(),
                        ev.new_token_ids.len()
                    ))));
                }
                if output
                    .push_tokens(&ev.new_token_ids, &ev.token_logprobs, ctx, env, ready_tx)
                    .await?
                {
                    stream.cancel();
                    flush_pending_logprobs(ctx, env, ready_tx, env.config.client_write_timeout)
                        .await?;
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
                            let hit_stop = output.flush_all(ctx, env, ready_tx).await?;
                            env.control.report_outcome(id, InstanceOutcome::Success);
                            let mapped = if hit_stop {
                                FinishReason::StopSequence
                            } else {
                                match reason {
                                    InferFinishReason::Eos if ctx.saw_tool_call => {
                                        FinishReason::ToolCalls
                                    }
                                    InferFinishReason::Eos => FinishReason::Eos,
                                    InferFinishReason::Length => FinishReason::Length,
                                    InferFinishReason::Cancelled => FinishReason::Cancelled,
                                    InferFinishReason::Error => FinishReason::Error,
                                }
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
        CacheTtlTier, CacheUsage, ChatMessage, ModelVariant, RequestInput, SamplingParams,
    };
    use crate::state::MultimodalSpanRef;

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
                vision: None,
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
            _mm_spans: &[MultimodalSpanRef],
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
                max_new_tokens: 64,
                stop,
                ..Default::default()
            },
            stream: true,
            include_usage: true,
        }
    }

    #[tokio::test]
    async fn disaggregated_pd_handoff_preserves_request_id_cache_usage_and_releases_p_load_before_d()
    {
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
                                cache_usage: Some(CacheUsage {
                                    cached_tokens: 128,
                                    cache_write_tokens: 64,
                                    cache_ttl_tier: CacheTtlTier::Ttl1h,
                                }),
                                token_logprobs: Vec::new(),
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
                                cache_usage: None,
                                token_logprobs: Vec::new(),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(InferEvent {
                                request_id: rid,
                                new_token_ids: text_to_tokens(
                                    "世界<|close|>response<|sep|><|close|>message<|sep|>",
                                ),
                                completion: Some(InferCompletion::Finish(InferFinishReason::Eos)),
                                cache_usage: None,
                                token_logprobs: Vec::new(),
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

        let mut req = sample_chat_req(vec![]);
        req.cache_ttl_tier = CacheTtlTier::Ttl1h;
        let mut started = orch
            .start_inference(req, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(started.header_meta.cache_ttl_tier, CacheTtlTier::Ttl1h);
        assert_eq!(started.header_meta.cache_write_tokens, 64);

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut finish = None;
        let mut usage = None;
        while let Some(ev) = started.events.recv().await {
            match ev {
                StreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                StreamEvent::ContentDelta(c) => content.push_str(&c),
                StreamEvent::Usage { usage: u, .. } => usage = Some(u),
                StreamEvent::Finish(f) => finish = Some(f),
                _ => {}
            }
        }

        assert_eq!(reasoning, "思考");
        assert_eq!(content, "你好世界");
        assert_eq!(finish, Some(FinishReason::Eos));
        let u = usage.expect("usage event must carry prefill cache usage");
        assert_eq!(u.prompt_tokens_details.cached_tokens, 128);
        assert_eq!(u.prompt_tokens_details.cache_write_tokens, 64);

        let calls = seen_submits.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].2, InferStage::Prefill);
        assert_eq!(calls[1].2, InferStage::Decode);
        assert_eq!(calls[0].1, calls[1].1);
        assert_eq!(
            calls[1].3,
            Some(RemoteKvHint::request_handoff("10.0.0.1:50051", "exp-1"))
        );

        assert_eq!(*control.decode_observed_p_load.lock().unwrap(), Some(0));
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
                            cache_usage: None,
                            token_logprobs: Vec::new(),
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
                            cache_usage: None,
                            token_logprobs: Vec::new(),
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
                    let _ = tx
                        .send(Ok(InferEvent {
                            request_id: rid.clone(),
                            new_token_ids: text_to_tokens(
                                "<|close|>think<|sep|><|open|>response<|sep|>",
                            ),
                            completion: None,
                            cache_usage: None,
                            token_logprobs: Vec::new(),
                        }))
                        .await;
                    for _ in 0..32 {
                        if tx
                            .send(Ok(InferEvent {
                                request_id: rid.clone(),
                                new_token_ids: text_to_tokens("chunk "),
                                completion: None,
                                cache_usage: None,
                                token_logprobs: Vec::new(),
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

    #[tokio::test]
    async fn audit_regression_open_stream_timeout_logprob_sanitize_and_post_parser_stop() {
        // #35: Hung `open_stream` obeys `first_token_timeout` and releases permits/loads cleanly.
        struct HangingOpenClient;
        #[async_trait]
        impl InferClient for HangingOpenClient {
            async fn open_stream(
                &self,
                _addr: &str,
                _submit: InferSubmit,
            ) -> Result<InferStream, InferError> {
                tokio::time::sleep(Duration::from_secs(60)).await;
                unreachable!()
            }
        }

        let control = Arc::new(FakeControl::new(DeploymentMode::Hybrid));
        let runner = Arc::new(TextRunner::new(TextRunnerConfig::default()).unwrap());
        let orch = PipelineOrchestrator::new(
            control.clone(),
            Arc::new(HangingOpenClient),
            runner.clone(),
            PipelineConfig {
                first_token_timeout: Duration::from_millis(60),
                max_retries: 0,
                ..Default::default()
            },
        );
        let err = orch
            .start_inference(sample_chat_req(vec![]), CancellationToken::new())
            .await
            .err()
            .expect("hung open_stream must fail with timeout");
        assert!(matches!(err, GatewayError::Timeout(_)));
        for _ in 0..20 {
            if control.active_permits.load(Ordering::SeqCst) == 0
                && control.total_active_loads() == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(control.active_permits.load(Ordering::SeqCst), 0);
        assert_eq!(control.total_active_loads(), 0);

        // #41 & #52: Stop sequence runs AFTER StreamParser (`"think"` does NOT match `<|close|>think<|sep|>`),
        // post-stop `token_logprobs` are NOT leaked, and `-inf`/`NaN` logprobs never serialize as JSON `null`.
        let control2 = Arc::new(FakeControl::new(DeploymentMode::Hybrid));
        let client2 = Arc::new(MockInferClient {
            handler: Box::new(|_addr, submit| {
                let (tx, rx) = mpsc::channel(16);
                let rid = submit.request_id.clone();
                tokio::spawn(async move {
                    // Think block + response containing `"ok STOP after"`.
                    let t_open = text_to_tokens("reason<|close|>think<|sep|><|open|>response<|sep|>");
                    let _ = tx
                        .send(Ok(InferEvent {
                            request_id: rid.clone(),
                            new_token_ids: t_open,
                            completion: None,
                            cache_usage: None,
                            token_logprobs: Vec::new(),
                        }))
                        .await;
                    // Multi-token batch with `-inf` logprob + `STOP` + trailing `"X"` token.
                    let toks = vec![b'o' as i32, b'k' as i32, b'!' as i32, b'X' as i32];
                    let lps = vec![
                        InferTokenLogprob {
                            token_id: b'o' as i32,
                            logprob: f32::NEG_INFINITY,
                            top_logprobs: vec![
                                crate::execution::transport::InferTopLogprob {
                                    token_id: b'o' as i32,
                                    logprob: -0.5,
                                },
                                crate::execution::transport::InferTopLogprob {
                                    token_id: b'x' as i32,
                                    logprob: f32::NEG_INFINITY,
                                },
                            ],
                        },
                        InferTokenLogprob {
                            token_id: b'k' as i32,
                            logprob: -0.2,
                            top_logprobs: Vec::new(),
                        },
                        InferTokenLogprob {
                            token_id: b'!' as i32,
                            logprob: -0.1,
                            top_logprobs: Vec::new(),
                        },
                        InferTokenLogprob {
                            token_id: b'X' as i32,
                            logprob: -0.3,
                            top_logprobs: Vec::new(),
                        },
                    ];
                    let _ = tx
                        .send(Ok(InferEvent {
                            request_id: rid.clone(),
                            new_token_ids: toks,
                            completion: Some(InferCompletion::Finish(InferFinishReason::Eos)),
                            cache_usage: None,
                            token_logprobs: lps,
                        }))
                        .await;
                });
                Ok(InferStream::from_mock(submit.request_id, rx, |_| {}))
            }),
        });
        let orch2 = PipelineOrchestrator::new(
            control2.clone(),
            client2,
            runner,
            PipelineConfig::default(),
        );
        // Stop on `"think"` (must NOT trigger on `<|close|>think<|sep|>`) and `"!"` (must stop before `'X'`).
        let mut req = sample_chat_req(vec!["think".into(), "!".into()]);
        req.sampling.logprobs = Some(true);
        let mut started = orch2
            .start_inference(req, CancellationToken::new())
            .await
            .unwrap();
        let mut content = String::new();
        let mut lps = Vec::new();
        let mut finish = None;
        while let Some(ev) = started.events.recv().await {
            match ev {
                StreamEvent::ContentDelta(c) => content.push_str(&c),
                StreamEvent::LogprobsDelta(mut v) => lps.append(&mut v),
                StreamEvent::Finish(f) => finish = Some(f),
                _ => {}
            }
        }
        assert_eq!(content, "ok", "stop 'think' must not hit XTML close tag; '!' must stop before 'X'");
        assert_eq!(finish, Some(FinishReason::StopSequence));
        assert_eq!(lps.len(), 2, "stop-triggering '!' and post-stop 'X' logprobs must not leak");
        assert!(lps[0].logprob.is_finite(), "-inf chosen logprob must be clamped finite");
        assert_eq!(lps[0].top_logprobs.len(), 1, "-inf top_logprob must be filtered out");
        let serialized = serde_json::to_string(&lps).unwrap();
        assert!(!serialized.contains("null"), "serialized logprobs must never contain JSON null");
    }
}
