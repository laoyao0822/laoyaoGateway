use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::execution::ingress::auth::{api_key_middleware, ApiKeyAuth};
use crate::execution::ingress::sse::{
    collect_chat_response, collect_completion_response, error_into_response, sse_response,
};
use crate::execution::pipeline::PipelineOrchestrator;
use crate::protocol::internal::{
    ChatMessage, GatewayError, InferenceRequest, RequestInput, SamplingParams, TokenizeRequest,
};
use crate::protocol::openai::{
    ChatCompletionRequest, CommonRequestParams, CompletionRequest, ModelObject, ModelsListResponse,
    OpenAiChatMessage, TokenizeHttpRequest, TokenizeHttpResponse,
};

pub const DEFAULT_MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;

pub fn default_session_headers() -> Vec<String> {
    vec![
        "x-session-id".into(),
        "session_id".into(),
        "x-conversation-id".into(),
        "conversation_id".into(),
        "x-claude-code-session-id".into(),
    ]
}

#[derive(Debug, Clone)]
pub struct IngressConfig {
    pub default_max_new_tokens: u64,
    pub max_request_body_bytes: usize,
    pub session_headers: Vec<String>,
    pub session_fallback_to_user: bool,
}

impl Default for IngressConfig {
    fn default() -> Self {
        Self {
            default_max_new_tokens: 1024,
            max_request_body_bytes: DEFAULT_MAX_REQUEST_BODY_BYTES,
            session_headers: default_session_headers(),
            session_fallback_to_user: true,
        }
    }
}

pub struct IngressState {
    pub orchestrator: Arc<PipelineOrchestrator>,
    pub auth: Arc<ApiKeyAuth>,
    pub config: IngressConfig,
}

pub fn build_router(state: Arc<IngressState>) -> Router {
    let business = Router::new()
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/models", get(handle_models))
        .route("/v1/tokenize", post(handle_tokenize))
        .layer(DefaultBodyLimit::max(state.config.max_request_body_bytes))
        .layer(middleware::from_fn_with_state(
            state.auth.clone(),
            api_key_middleware,
        ));

    let ops = Router::new()
        .route("/health", get(handle_health))
        .route("/ready", get(handle_ready));

    Router::new()
        .merge(business)
        .merge(ops)
        .with_state(state)
}

fn header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn non_empty(v: Option<String>) -> Option<String> {
    v.and_then(|s| {
        let t = s.trim();
        (!t.is_empty()).then(|| t.to_string())
    })
}

fn extract_session_id(
    config: &IngressConfig,
    headers: &HeaderMap,
    common: &mut CommonRequestParams,
) -> Option<String> {
    for name in &config.session_headers {
        if let Some(val) = header_str(headers, name) {
            return Some(val);
        }
    }
    non_empty(common.session_id.take())
        .or_else(|| non_empty(common.prompt_cache_key.take()))
        .or_else(|| {
            config
                .session_fallback_to_user
                .then(|| non_empty(common.user.take()))
                .flatten()
        })
}

fn convert_messages(raw: Vec<OpenAiChatMessage>) -> Result<Vec<ChatMessage>, GatewayError> {
    raw.into_iter().map(OpenAiChatMessage::into_internal).collect()
}

async fn dispatch_inference(
    state: Arc<IngressState>,
    headers: HeaderMap,
    model: String,
    input: RequestInput,
    mut common: CommonRequestParams,
    max_completion_tokens: Option<u64>,
) -> Response {
    let is_chat = matches!(input, RequestInput::Chat { .. });
    let stream = common.stream.unwrap_or(false);
    let include_usage = common.stream_options.as_ref().map_or(false, |o| o.include_usage);
    let session_id = extract_session_id(&state.config, &headers, &mut common);

    let sampling = SamplingParams {
        max_new_tokens: max_completion_tokens
            .or(common.max_tokens)
            .unwrap_or(state.config.default_max_new_tokens),
        stop: common.stop.map(|s| s.into_vec()).unwrap_or_default(),
        stop_token_ids: common.stop_token_ids.unwrap_or_default(),
        temperature: common.temperature,
        top_p: common.top_p,
        top_k: common.top_k,
        seed: common.seed,
    };
    if let Err(err) = sampling.validate() {
        return error_into_response(err);
    }

    let req = InferenceRequest {
        logical_model: model,
        explicit_version: header_str(&headers, "x-model-version"),
        session_id,
        input,
        sampling,
        stream,
        include_usage,
    };

    let cancel_token = CancellationToken::new();
    let started = match state
        .orchestrator
        .start_inference(req, cancel_token.clone())
        .await
    {
        Ok(s) => s,
        Err(err) => return error_into_response(err),
    };

    if stream {
        return sse_response(started, is_chat, include_usage, cancel_token);
    }

    if is_chat {
        match collect_chat_response(started, cancel_token).await {
            Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
            Err(err) => error_into_response(err),
        }
    } else {
        match collect_completion_response(started, cancel_token).await {
            Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
            Err(err) => error_into_response(err),
        }
    }
}

async fn handle_chat_completions(
    State(state): State<Arc<IngressState>>,
    headers: HeaderMap,
    Json(body): Json<ChatCompletionRequest>,
) -> Response {
    if body.model.trim().is_empty() || body.messages.is_empty() {
        return error_into_response(GatewayError::InvalidRequest(
            "model and messages must be non-empty".into(),
        ));
    }
    let thinking = match body.resolve_thinking_override() {
        Ok(t) => t,
        Err(err) => return error_into_response(err),
    };
    let messages = match convert_messages(body.messages) {
        Ok(m) => m,
        Err(err) => return error_into_response(err),
    };
    let input = RequestInput::Chat {
        messages,
        tools: body.tools.unwrap_or_default(),
        add_generation_prompt: true,
        thinking,
    };
    dispatch_inference(
        state,
        headers,
        body.model,
        input,
        body.common,
        body.max_completion_tokens,
    )
    .await
}

async fn handle_completions(
    State(state): State<Arc<IngressState>>,
    headers: HeaderMap,
    Json(body): Json<CompletionRequest>,
) -> Response {
    if body.model.trim().is_empty() {
        return error_into_response(GatewayError::InvalidRequest(
            "model must be non-empty".into(),
        ));
    }
    dispatch_inference(
        state,
        headers,
        body.model,
        RequestInput::Prompt(body.prompt),
        body.common,
        None,
    )
    .await
}

async fn handle_models(State(state): State<Arc<IngressState>>) -> Response {
    let data = state
        .orchestrator
        .control()
        .list_available_models()
        .into_iter()
        .map(|m| ModelObject {
            id: m.id,
            object: "model".into(),
            created: m.created,
            owned_by: "laoyao".into(),
        })
        .collect();
    (
        StatusCode::OK,
        Json(ModelsListResponse {
            object: "list".into(),
            data,
        }),
    )
        .into_response()
}

async fn handle_tokenize(
    State(state): State<Arc<IngressState>>,
    headers: HeaderMap,
    Json(body): Json<TokenizeHttpRequest>,
) -> Response {
    if body.model.trim().is_empty() {
        return error_into_response(GatewayError::InvalidRequest(
            "model must be non-empty".into(),
        ));
    }

    let input = match (body.messages, body.prompt) {
        (Some(raw_messages), _) if !raw_messages.is_empty() => {
            let messages = match convert_messages(raw_messages) {
                Ok(m) => m,
                Err(err) => return error_into_response(err),
            };
            RequestInput::Chat {
                messages,
                tools: body.tools.unwrap_or_default(),
                add_generation_prompt: body.add_generation_prompt.unwrap_or(true),
                thinking: None,
            }
        }
        (_, Some(prompt)) => RequestInput::Prompt(prompt),
        _ => {
            return error_into_response(GatewayError::InvalidRequest(
                "either `prompt` or non-empty `messages` is required".into(),
            ));
        }
    };

    let req = TokenizeRequest {
        logical_model: body.model,
        explicit_version: header_str(&headers, "x-model-version"),
        input,
    };

    match state.orchestrator.tokenize(req).await {
        Ok(res) => (
            StatusCode::OK,
            Json(TokenizeHttpResponse {
                model: res.model,
                tokens: res.token_ids,
                count: res.count,
            }),
        )
            .into_response(),
        Err(err) => error_into_response(err),
    }
}

async fn handle_health() -> Response {
    (StatusCode::OK, Json(json!({ "status": "ok" }))).into_response()
}

async fn handle_ready(State(state): State<Arc<IngressState>>) -> Response {
    if state.orchestrator.control().is_ready() {
        (StatusCode::OK, Json(json!({ "status": "ready" }))).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "not_ready" })),
        )
            .into_response()
    }
}
