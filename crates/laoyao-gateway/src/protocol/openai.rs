use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::internal::{
    CacheTtlTier, ChatMessage, ContentPart, GatewayError, ImageSource, MessageContent,
    ResponseFormat, TokenId, TokenLogprobEntry, ToolChoice, Usage,
};

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopInput {
    Single(String),
    Multiple(Vec<String>),
}

impl StopInput {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct CacheTtlOption {
    #[serde(default)]
    pub ttl: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ImageUrlValue {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        #[allow(dead_code)]
        detail: Option<String>,
    },
}

impl ImageUrlValue {
    fn into_url(self) -> String {
        match self {
            Self::Url(u) => u,
            Self::Object { url, .. } => url,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrlValue>,
    #[serde(default)]
    pub image: Option<ImageUrlValue>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OpenAiMessageContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<OpenAiMessageContent>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
}

fn parse_image_source(raw: &str) -> Result<ImageSource, GatewayError> {
    let url = raw.trim();
    if url.is_empty() {
        return Err(GatewayError::InvalidRequest(
            "image_url must be non-empty".into(),
        ));
    }
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or_else(|| {
            GatewayError::InvalidRequest("malformed image data URI: missing ',' separator".into())
        })?;
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err(GatewayError::InvalidRequest(
                "image data URI must use base64 encoding".into(),
            ));
        }
        let data = data.trim();
        if data.is_empty() {
            return Err(GatewayError::InvalidRequest(
                "image data URI base64 payload is empty".into(),
            ));
        }
        // Defer CPU-heavy base64 decoding to the Rayon text/vision pool instead of blocking Tokio.
        return Ok(ImageSource::InlineBase64(data.to_string()));
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Ok(ImageSource::Url(url.to_string()));
    }
    Err(GatewayError::InvalidRequest(
        "image_url must be a base64 data URI or http(s) URL".into(),
    ))
}

impl OpenAiChatMessage {
    pub fn into_internal(self) -> Result<ChatMessage, GatewayError> {
        let content = match self.content {
            None => None,
            Some(OpenAiMessageContent::Text(s)) => Some(MessageContent::Text(s)),
            Some(OpenAiMessageContent::Parts(parts)) => {
                let mut parsed = Vec::with_capacity(parts.len());
                let mut has_image = false;
                for part in parts {
                    match part.kind.as_str() {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = part.text {
                                parsed.push(ContentPart::Text(t));
                            }
                        }
                        "image_url" | "input_image" | "image" => {
                            let val = part.image_url.or(part.image).ok_or_else(|| {
                                GatewayError::InvalidRequest(format!(
                                    "content part '{}' requires image_url or image field",
                                    part.kind
                                ))
                            })?;
                            let src = parse_image_source(&val.into_url())?;
                            has_image = true;
                            parsed.push(ContentPart::Image(src));
                        }
                        other => {
                            return Err(GatewayError::InvalidRequest(format!(
                                "unsupported message content part type '{other}'"
                            )));
                        }
                    }
                }
                if parsed.is_empty() {
                    None
                } else if !has_image {
                    let joined = parsed
                        .into_iter()
                        .filter_map(|p| match p {
                            ContentPart::Text(t) => Some(t),
                            ContentPart::Image(_) => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    Some(MessageContent::Text(joined))
                } else {
                    Some(MessageContent::Parts(parsed))
                }
            }
        };
        Ok(ChatMessage {
            role: self.role,
            content,
            reasoning_content: self.reasoning_content,
            name: self.name,
            tool_call_id: self.tool_call_id,
            tool_calls: self.tool_calls,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ThinkingParam {
    #[serde(rename = "type")]
    pub kind: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum LogprobsInput {
    Bool(bool),
    Count(u32),
}

impl LogprobsInput {
    pub fn into_flags(self, explicit_top: Option<u32>) -> (Option<bool>, Option<u32>) {
        match self {
            Self::Bool(b) => (Some(b), explicit_top),
            // In OpenAI `/v1/completions`, `logprobs: 0` enables chosen-token logprobs with 0 alternatives.
            Self::Count(n) => (Some(true), explicit_top.or(Some(n))),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiJsonSchemaSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub schema: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub json_schema: Option<OpenAiJsonSchemaSpec>,
}

impl OpenAiResponseFormat {
    pub fn into_internal(self) -> Result<ResponseFormat, GatewayError> {
        match self.kind.trim().to_ascii_lowercase().as_str() {
            "text" => Ok(ResponseFormat::Text),
            "json_object" => Ok(ResponseFormat::JsonObject),
            "json_schema" => {
                let spec = self.json_schema.ok_or_else(|| {
                    GatewayError::InvalidRequest(
                        "response_format type 'json_schema' requires 'json_schema' object".into(),
                    )
                })?;
                let schema = spec.schema.ok_or_else(|| {
                    GatewayError::InvalidRequest(
                        "response_format.json_schema requires 'schema' field".into(),
                    )
                })?;
                if !schema.is_object() {
                    return Err(GatewayError::InvalidRequest(
                        "response_format.json_schema.schema must be a JSON object".into(),
                    ));
                }
                Ok(ResponseFormat::JsonSchema {
                    name: spec.name.unwrap_or_default(),
                    schema,
                })
            }
            other => Err(GatewayError::InvalidRequest(format!(
                "invalid response_format.type '{other}' (expected 'text', 'json_object', or 'json_schema')"
            ))),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiToolChoiceFunction {
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OpenAiToolChoice {
    Mode(String),
    Named {
        #[serde(rename = "type")]
        kind: String,
        function: OpenAiToolChoiceFunction,
    },
}

impl OpenAiToolChoice {
    pub fn into_internal(self) -> Result<ToolChoice, GatewayError> {
        match self {
            Self::Mode(m) => match m.trim().to_ascii_lowercase().as_str() {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "required" => Ok(ToolChoice::Required),
                other => Err(GatewayError::InvalidRequest(format!(
                    "invalid tool_choice '{other}' (expected 'auto', 'none', 'required', or function object)"
                ))),
            },
            Self::Named { kind, function } => {
                if kind.trim().to_ascii_lowercase() != "function" {
                    return Err(GatewayError::InvalidRequest(format!(
                        "invalid tool_choice.type '{kind}' (expected 'function')"
                    )));
                }
                Ok(ToolChoice::Function {
                    name: function.name,
                })
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct CommonRequestParams {
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub min_tokens: Option<u64>,
    #[serde(default)]
    pub logprobs: Option<LogprobsInput>,
    #[serde(default)]
    pub top_logprobs: Option<u32>,
    #[serde(default)]
    pub response_format: Option<OpenAiResponseFormat>,
    #[serde(default)]
    pub stop: Option<StopInput>,
    #[serde(default)]
    pub stop_token_ids: Option<Vec<TokenId>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(default)]
    pub prompt_cache_options: Option<CacheTtlOption>,
    #[serde(default)]
    pub cache_control: Option<CacheTtlOption>,
}

impl CommonRequestParams {
    /// Normalize `prompt_cache_options.ttl` / `cache_control.ttl` to `5m` (default) or `1h`.
    /// Validates any supplied TTL string so invalid values fail fast with HTTP 400.
    pub fn resolve_cache_ttl_tier(&self) -> Result<CacheTtlTier, GatewayError> {
        let pco = self
            .prompt_cache_options
            .as_ref()
            .and_then(|o| o.ttl.as_deref())
            .map(CacheTtlTier::parse_ttl)
            .transpose()?;
        let cc = self
            .cache_control
            .as_ref()
            .and_then(|o| o.ttl.as_deref())
            .map(CacheTtlTier::parse_ttl)
            .transpose()?;
        Ok(pco.or(cc).unwrap_or(CacheTtlTier::Ttl5m))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<OpenAiChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<OpenAiToolChoice>,
    #[serde(default)]
    pub max_completion_tokens: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub thinking: Option<ThinkingParam>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(flatten)]
    pub common: CommonRequestParams,
}

impl ChatCompletionRequest {
    /// Resolve per-request thinking override:
    /// `thinking.type` > `chat_template_kwargs.enable_thinking` > `reasoning_effort` > model default.
    pub fn resolve_thinking_override(&self) -> Result<Option<bool>, GatewayError> {
        if let Some(ref t) = self.thinking {
            return match t.kind.trim().to_ascii_lowercase().as_str() {
                "enabled" => Ok(Some(true)),
                "disabled" => Ok(Some(false)),
                other => Err(GatewayError::InvalidRequest(format!(
                    "invalid thinking.type '{other}' (expected 'enabled' or 'disabled')"
                ))),
            };
        }
        if let Some(b) = self
            .chat_template_kwargs
            .as_ref()
            .and_then(|k| k.enable_thinking)
        {
            return Ok(Some(b));
        }
        if let Some(ref effort) = self.reasoning_effort {
            let e = effort.trim().to_ascii_lowercase();
            return match e.as_str() {
                "" => Ok(None),
                "none" => Ok(Some(false)),
                "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => Ok(Some(true)),
                other => Err(GatewayError::InvalidRequest(format!(
                    "invalid reasoning_effort '{other}' (expected 'none', 'minimal', 'low', 'medium', 'high', or 'max')"
                ))),
            };
        }
        Ok(None)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    #[serde(flatten)]
    pub common: CommonRequestParams,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeHttpRequest {
    pub model: String,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<OpenAiChatMessage>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub add_generation_prompt: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeHttpResponse {
    pub model: String,
    pub tokens: Vec<TokenId>,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolCallDelta {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub function: OpenAiFunctionCallDelta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponseMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoiceLogprobs {
    pub content: Vec<TokenLogprobEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatChoiceLogprobs>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChatChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatChunkDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatChoiceLogprobs>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionLogprobs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<f32>,
    pub top_logprobs: Vec<BTreeMap<String, f32>>,
    pub text_offset: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<CompletionLogprobs>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorResponse {
    pub error: OpenAiErrorBody,
}

impl From<&GatewayError> for OpenAiErrorResponse {
    fn from(err: &GatewayError) -> Self {
        Self {
            error: OpenAiErrorBody {
                message: err.to_string(),
                error_type: err.error_type(),
            },
        }
    }
}
