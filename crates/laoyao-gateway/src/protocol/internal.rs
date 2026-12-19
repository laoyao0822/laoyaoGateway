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

/// Dual-tier Context Caching TTL (`5m` default or `1h` extended), aligned with `tai-gateway`
/// and `laoyaoInfer`'s `CacheTtlTier` wire enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CacheTtlTier {
    #[default]
    Unspecified,
    Ttl5m,
    Ttl1h,
}

impl CacheTtlTier {
    pub fn parse_ttl(raw: &str) -> Result<Self, GatewayError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "5m" => Ok(Self::Ttl5m),
            "1h" => Ok(Self::Ttl1h),
            other => Err(GatewayError::InvalidRequest(format!(
                "invalid cache ttl '{other}' (expected '5m' or '1h')"
            ))),
        }
    }

    pub fn resolve_effective(self, requested: Self) -> Self {
        match self {
            Self::Unspecified => match requested {
                Self::Ttl1h => Self::Ttl1h,
                _ => Self::Ttl5m,
            },
            concrete => concrete,
        }
    }

    pub fn cache_write_header_name(self) -> &'static str {
        match self {
            Self::Ttl1h => "msh-usage-cache-write-tokens-1h",
            Self::Ttl5m | Self::Unspecified => "msh-usage-cache-write-tokens-5m",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheUsage {
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_ttl_tier: CacheTtlTier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResponseHeaderMeta {
    pub cache_ttl_tier: CacheTtlTier,
    pub cache_write_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageSource {
    /// Raw base64 payload from inline `data:<mime>;base64,...` URI (decoded on the Rayon CPU pool).
    InlineBase64(String),
    /// Remote HTTP(S) image URL to be fetched with concurrency & size caps.
    Url(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    Image(ImageSource),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<MessageContent>,
    pub reasoning_content: Option<String>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Option<Vec<Value>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { name: String, schema: Value },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Function { name: String },
}

#[derive(Debug, Clone)]
pub enum RequestInput {
    Chat {
        messages: Vec<ChatMessage>,
        tools: Vec<Value>,
        add_generation_prompt: bool,
        thinking: Option<bool>,
        tool_choice: Option<ToolChoice>,
        response_format: Option<ResponseFormat>,
    },
    Prompt(String),
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_new_tokens: u64,
    pub explicit_max_tokens: bool,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<TokenId>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: Option<i64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub min_tokens: Option<u64>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    pub response_format: Option<ResponseFormat>,
    pub tool_choice: Option<ToolChoice>,
}

impl SamplingParams {
    /// Fail-fast validation against OpenAI and `laoyaoInfer`'s `request_service.proto` constraints.
    pub fn validate(&self, tools: &[Value]) -> Result<(), GatewayError> {
        if self.max_new_tokens == 0 {
            return Err(GatewayError::InvalidRequest(
                "max_tokens must be >= 1".into(),
            ));
        }
        if let Some(&bad_id) = self.stop_token_ids.iter().find(|&&id| id < 0) {
            return Err(GatewayError::InvalidRequest(format!(
                "stop_token_ids contains negative token id {bad_id}"
            )));
        }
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
        if let Some(pp) = self.presence_penalty {
            if !pp.is_finite() || !(-2.0..=2.0).contains(&pp) {
                return Err(GatewayError::InvalidRequest(
                    "presence_penalty must be a finite number in [-2.0, 2.0]".into(),
                ));
            }
        }
        if let Some(fp) = self.frequency_penalty {
            if !fp.is_finite() || !(-2.0..=2.0).contains(&fp) {
                return Err(GatewayError::InvalidRequest(
                    "frequency_penalty must be a finite number in [-2.0, 2.0]".into(),
                ));
            }
        }
        if let Some(rp) = self.repetition_penalty {
            if !rp.is_finite() || rp <= 0.0 {
                return Err(GatewayError::InvalidRequest(
                    "repetition_penalty must be a finite number > 0".into(),
                ));
            }
        }
        if let Some(min_t) = self.min_tokens {
            if min_t > self.max_new_tokens {
                return Err(GatewayError::InvalidRequest(format!(
                    "min_tokens ({min_t}) must be <= max_tokens ({})",
                    self.max_new_tokens
                )));
            }
        }
        if let Some(top_lp) = self.top_logprobs {
            if top_lp > 20 {
                return Err(GatewayError::InvalidRequest(
                    "top_logprobs must be in [0, 20]".into(),
                ));
            }
            if self.logprobs == Some(false) {
                return Err(GatewayError::InvalidRequest(
                    "top_logprobs requires logprobs=true".into(),
                ));
            }
        }
        match self.tool_choice.as_ref() {
            Some(ToolChoice::Required) => {
                if tools.is_empty() {
                    return Err(GatewayError::InvalidRequest(
                        "tool_choice='required' requires a non-empty tools list".into(),
                    ));
                }
            }
            Some(ToolChoice::Function { name }) => {
                if name.trim().is_empty() {
                    return Err(GatewayError::InvalidRequest(
                        "tool_choice.function.name must be non-empty".into(),
                    ));
                }
                if tools.is_empty() {
                    return Err(GatewayError::InvalidRequest(format!(
                        "tool_choice function '{name}' requires a non-empty tools list"
                    )));
                }
                let exists = tools.iter().any(|t| {
                    t.get("function")
                        .unwrap_or(t)
                        .get("name")
                        .and_then(Value::as_str)
                        == Some(name.as_str())
                });
                if !exists {
                    return Err(GatewayError::InvalidRequest(format!(
                        "tool_choice function '{name}' is not declared in tools"
                    )));
                }
            }
            _ => {}
        }
        let structured_json_rf = matches!(
            self.response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        );
        let mandatory_tool_choice = matches!(
            self.tool_choice,
            Some(ToolChoice::Required | ToolChoice::Function { .. })
        );
        if structured_json_rf && mandatory_tool_choice {
            return Err(GatewayError::InvalidRequest(
                "response_format (json_object/json_schema) cannot be combined with tool_choice=required or tool_choice=function"
                    .into(),
            ));
        }
        Ok(())
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 1024,
            explicit_max_tokens: false,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
            presence_penalty: None,
            frequency_penalty: None,
            repetition_penalty: None,
            min_tokens: None,
            logprobs: None,
            top_logprobs: None,
            response_format: None,
            tool_choice: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub logical_model: String,
    pub explicit_version: Option<String>,
    pub session_id: Option<String>,
    pub cache_ttl_tier: CacheTtlTier,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

impl Usage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self::with_cache(prompt_tokens, completion_tokens, 0, 0)
    }

    pub fn with_cache(
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: u64,
        cache_write_tokens: u64,
    ) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens,
                cache_write_tokens,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopLogprobEntry {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprobEntry {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprobEntry>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCallDelta(ToolCallDelta),
    LogprobsDelta(Vec<TokenLogprobEntry>),
    Usage {
        usage: Usage,
        header_meta: ResponseHeaderMeta,
    },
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
