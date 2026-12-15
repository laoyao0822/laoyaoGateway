use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use uuid::Uuid;

pub type TokenId = i32;

/// Global unique request ID: `gw-{node_id}-{uuidv7}`.
pub fn generate_request_id(node_id: &str) -> String {
    format!("gw-{node_id}-{}", Uuid::now_v7())
}

/// Minimum isolation domain across multi-model and multi-weight-version clusters.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelVariant {
    pub model_id: String,
    pub weight_version: String,
    pub kv_compat_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeploymentMode {
    Hybrid,
    Disaggregated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteKvMode {
    PrefixPull,
    RequestHandoff,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteKvHint {
    pub source_address: String,
    pub export_id: String,
    pub mode: RemoteKvMode,
}

impl RemoteKvHint {
    pub fn prefix_pull(source_address: impl Into<String>) -> Self {
        Self {
            source_address: source_address.into(),
            export_id: String::new(),
            mode: RemoteKvMode::PrefixPull,
        }
    }

    pub fn request_handoff(
        source_address: impl Into<String>,
        export_id: impl Into<String>,
    ) -> Self {
        Self {
            source_address: source_address.into(),
            export_id: export_id.into(),
            mode: RemoteKvMode::RequestHandoff,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
}

#[derive(Debug, Clone)]
pub enum RequestInput {
    Chat {
        messages: Vec<ChatMessage>,
        tools: Vec<Value>,
        add_generation_prompt: bool,
        thinking: Option<bool>,
    },
    Prompt(String),
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_new_tokens: u64,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<TokenId>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: Option<i64>,
}

impl SamplingParams {
    /// Validate sampling parameters against `laoyaoInfer`'s `request_service.proto` constraints.
    pub fn validate(&self) -> Result<(), GatewayError> {
        if let Some(t) = self.temperature {
            if !t.is_finite() || t < 0.0 {
                return Err(GatewayError::InvalidRequest(
                    "temperature must be a finite number >= 0".into(),
                ));
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(GatewayError::InvalidRequest(
                    "top_p must be a finite number in (0, 1]".into(),
                ));
            }
        }
        if let Some(k) = self.top_k {
            if k < 0 {
                return Err(GatewayError::InvalidRequest("top_k must be >= 0".into()));
            }
        }
        Ok(())
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 1024,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub logical_model: String,
    pub explicit_version: Option<String>,
    pub session_id: Option<String>,
    pub input: RequestInput,
    pub sampling: SamplingParams,
    pub stream: bool,
    pub include_usage: bool,
}

#[derive(Debug, Clone)]
pub struct TokenizeRequest {
    pub logical_model: String,
    pub explicit_version: Option<String>,
    pub input: RequestInput,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizeResult {
    pub model: String,
    pub token_ids: Vec<TokenId>,
    pub count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    StopSequence,
    Length,
    ToolCalls,
    Cancelled,
    Error,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Eos | Self::StopSequence => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::Cancelled | Self::Error => "stop",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments_delta: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl Usage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCallDelta(ToolCallDelta),
    Usage(Usage),
    Finish(FinishReason),
    Error(GatewayError),
}

#[derive(Debug, Clone, Error)]
pub enum GatewayError {
    #[error("unauthorized: {0}")]
    Unauthorized(String),
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("rate limited: {0}")]
    RateLimited(String),
    #[error("service unavailable: {0}")]
    ServiceUnavailable(String),
    #[error("timeout: {0}")]
    Timeout(String),
    #[error("upstream error: {0}")]
    UpstreamError(String),
    #[error("request cancelled")]
    Cancelled,
    #[error("internal error: {0}")]
    Internal(String),
}

impl GatewayError {
    pub fn status_code(&self) -> http::StatusCode {
        use http::StatusCode;
        match self {
            Self::Unauthorized(_) => StatusCode::UNAUTHORIZED,
            Self::InvalidRequest(_) => StatusCode::BAD_REQUEST,
            Self::ModelNotFound(_) => StatusCode::NOT_FOUND,
            Self::RateLimited(_) => StatusCode::TOO_MANY_REQUESTS,
            Self::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
            Self::UpstreamError(_) => StatusCode::BAD_GATEWAY,
            Self::Cancelled => StatusCode::REQUEST_TIMEOUT,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn error_type(&self) -> &'static str {
        match self {
            Self::Unauthorized(_) => "authentication_error",
            Self::InvalidRequest(_) => "invalid_request_error",
            Self::ModelNotFound(_) => "not_found_error",
            Self::RateLimited(_) => "rate_limit_error",
            Self::ServiceUnavailable(_) => "service_unavailable_error",
            Self::Timeout(_) => "timeout_error",
            Self::UpstreamError(_) => "upstream_error",
            Self::Cancelled => "cancelled_error",
            Self::Internal(_) => "internal_error",
        }
    }
}
