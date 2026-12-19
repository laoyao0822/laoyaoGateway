use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::tokenizer::EncodeSegment;
use crate::TextError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateContentPart {
    Text(String),
    Image {
        width: u32,
        height: u32,
        image_index: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateContent {
    Text(String),
    Parts(Vec<TemplateContentPart>),
}

impl TemplateContent {
    pub fn as_text_lossy(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|p| match p {
                    TemplateContentPart::Text(t) => Some(t.as_str()),
                    TemplateContentPart::Image { .. } => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

impl From<String> for TemplateContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&str> for TemplateContent {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}

impl Serialize for TemplateContent {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text(s) => serializer.serialize_str(s),
            Self::Parts(_) => serializer.serialize_str(&self.as_text_lossy()),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TemplateMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<TemplateContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateToolChoice {
    Auto,
    None,
    Required,
    Function(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TemplateResponseFormat {
    Text,
    JsonObject,
    JsonSchema(Value),
}

#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    pub tools: Vec<Value>,
    pub add_generation_prompt: bool,
    pub thinking: bool,
    pub tool_choice: Option<TemplateToolChoice>,
    pub response_format: Option<TemplateResponseFormat>,
}

pub trait ChatTemplateEngine: Send + Sync {
    fn render_segments(
        &self,
        messages: &[TemplateMessage],
        opts: &RenderOptions,
    ) -> Result<Vec<EncodeSegment>, TextError>;
}

/// Official Kimi K3 / K3.1 Pro XTML chat template renderer (aligned with `encoding_k3.py`).
/// Emits `EncodeSegment` so structural control tokens and media spans are encoded cleanly
/// while user/tool text is encoded strictly as ordinary text (immune to special-token injection).
#[derive(Debug, Default)]
pub struct KimiK3Template;

impl KimiK3Template {
    const OPEN: &'static str = "<|open|>";
    const CLOSE: &'static str = "<|close|>";
    const SEP: &'static str = "<|sep|>";
    const END_OF_MSG: &'static str = "<|end_of_msg|>";
    const MEDIA_BEGIN: &'static str = "<|media_begin|>";
    const MEDIA_CONTENT: &'static str = "<|media_content|>";
    const MEDIA_END: &'static str = "<|media_end|>";

    fn push_open(out: &mut Vec<EncodeSegment>, tag: &str, attrs: &[(&str, &str)]) {
        out.push(EncodeSegment::control(Self::OPEN));
        out.push(EncodeSegment::text(tag));
        for (k, v) in attrs {
            let escaped = v.replace('&', "&amp;").replace('"', "&quot;");
            out.push(EncodeSegment::text(format!(" {k}=\"{escaped}\"")));
        }
        out.push(EncodeSegment::control(Self::SEP));
    }

    fn push_close(out: &mut Vec<EncodeSegment>, tag: &str) {
        out.push(EncodeSegment::control(Self::CLOSE));
        out.push(EncodeSegment::text(tag));
        out.push(EncodeSegment::control(Self::SEP));
    }

    fn push_text(out: &mut Vec<EncodeSegment>, text: Option<&str>) {
        if let Some(t) = text.filter(|s| !s.is_empty()) {
            out.push(EncodeSegment::text(t));
        }
    }

    fn push_content(out: &mut Vec<EncodeSegment>, content: Option<&TemplateContent>) {
        let Some(content) = content else { return };
        match content {
            TemplateContent::Text(t) => Self::push_text(out, Some(t.as_str())),
            TemplateContent::Parts(parts) => {
                for part in parts {
                    match part {
                        TemplateContentPart::Text(t) => Self::push_text(out, Some(t.as_str())),
                        TemplateContentPart::Image {
                            width,
                            height,
                            image_index,
                        } => {
                            out.push(EncodeSegment::control(Self::MEDIA_BEGIN));
                            out.push(EncodeSegment::text(format!("image {width}x{height}")));
                            out.push(EncodeSegment::control(Self::MEDIA_CONTENT));
                            out.push(EncodeSegment::media_span(*image_index));
                            out.push(EncodeSegment::control(Self::MEDIA_END));
                        }
                    }
                }
            }
        }
    }

    fn push_text_block(
        out: &mut Vec<EncodeSegment>,
        tag: &str,
        attrs: &[(&str, &str)],
        text: Option<&str>,
    ) {
        Self::push_open(out, tag, attrs);
        Self::push_text(out, text);
        Self::push_close(out, tag);
    }

    fn push_content_block(
        out: &mut Vec<EncodeSegment>,
        tag: &str,
        attrs: &[(&str, &str)],
        content: Option<&TemplateContent>,
    ) {
        Self::push_open(out, tag, attrs);
        Self::push_content(out, content);
        Self::push_close(out, tag);
    }

    fn push_internal_system_msg(out: &mut Vec<EncodeSegment>, msg_type: &str, body: &str) {
        Self::push_text_block(
            out,
            "message",
            &[("role", "system"), ("type", msg_type)],
            Some(body.trim()),
        );
        out.push(EncodeSegment::control(Self::END_OF_MSG));
    }

    fn xtml_type_and_value(v: &Value) -> (&'static str, String) {
        match v {
            Value::Bool(b) => ("boolean", b.to_string()),
            Value::Null => ("null", "null".to_string()),
            Value::Number(n) => ("number", n.to_string()),
            Value::String(s) => ("string", s.clone()),
            Value::Object(_) => ("object", v.to_string()),
            Value::Array(_) => ("array", v.to_string()),
        }
    }
}

impl ChatTemplateEngine for KimiK3Template {
    fn render_segments(
        &self,
        messages: &[TemplateMessage],
        opts: &RenderOptions,
    ) -> Result<Vec<EncodeSegment>, TextError> {
        let mut out = Vec::new();
        if !opts.tools.is_empty() {
            let json = serde_json::to_string(&opts.tools)
                .map_err(|e| TextError::Template(format!("failed to serialize tools: {e}")))?;
            let body = format!(
                "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n{json}\n```"
            );
            Self::push_internal_system_msg(&mut out, "tool-declare", &body);
        }

        let mut last_tool_calls: Option<&[Value]> = None;
        let mut tool_index: usize = 0;

        for msg in messages {
            match msg.role.as_str() {
                "system" | "developer" | "user" => {
                    let wire_role = if msg.role == "developer" {
                        "system"
                    } else {
                        msg.role.as_str()
                    };
                    let mut attrs = vec![("role", wire_role)];
                    if let Some(name) = msg.name.as_deref() {
                        attrs.push(("name", name));
                    }
                    Self::push_content_block(&mut out, "message", &attrs, msg.content.as_ref());
                    out.push(EncodeSegment::control(Self::END_OF_MSG));
                }
                "assistant" => {
                    last_tool_calls = msg.tool_calls.as_deref();
                    tool_index = 0;
                    let mut attrs = vec![("role", "assistant")];
                    if let Some(name) = msg.name.as_deref() {
                        attrs.push(("name", name));
                    }
                    Self::push_open(&mut out, "message", &attrs);
                    let has_reasoning = msg
                        .reasoning_content
                        .as_deref()
                        .is_some_and(|s| !s.is_empty());
                    if opts.thinking || has_reasoning {
                        Self::push_text_block(
                            &mut out,
                            "think",
                            &[],
                            msg.reasoning_content.as_deref(),
                        );
                    }
                    Self::push_content_block(&mut out, "response", &[], msg.content.as_ref());

                    if let Some(calls) = msg.tool_calls.as_deref().filter(|c| !c.is_empty()) {
                        Self::push_open(&mut out, "tools", &[]);
                        for (idx, tc) in calls.iter().enumerate() {
                            let func = tc.get("function").unwrap_or(tc);
                            let name = func.get("name").and_then(Value::as_str).unwrap_or_default();
                            let idx_s = (idx + 1).to_string();
                            Self::push_open(&mut out, "call", &[("tool", name), ("index", &idx_s)]);
                            if let Some(args_val) = func.get("arguments") {
                                let parsed = match args_val {
                                    Value::String(s) => serde_json::from_str::<Value>(s).ok(),
                                    other => Some(other.clone()),
                                };
                                if let Some(Value::Object(map)) = parsed {
                                    for (k, v) in map {
                                        let (ty, txt) = Self::xtml_type_and_value(&v);
                                        Self::push_text_block(
                                            &mut out,
                                            "argument",
                                            &[("key", &k), ("type", ty)],
                                            Some(&txt),
                                        );
                                    }
                                }
                            }
                            Self::push_close(&mut out, "call");
                        }
                        Self::push_close(&mut out, "tools");
                    }

                    Self::push_close(&mut out, "message");
                    out.push(EncodeSegment::control(Self::END_OF_MSG));
                }
                "tool" => {
                    tool_index += 1;
                    // Prefer matching by `tool_call_id` so out-of-order parallel tool results
                    // (e.g. Claude `tool_result` converted by `tai-gateway`) bind to the exact
                    // function name and 1-based call index emitted by the assistant turn.
                    let matched_call = msg.tool_call_id.as_deref().and_then(|cid| {
                        last_tool_calls.and_then(|list| {
                            list.iter().enumerate().find_map(|(i, tc)| {
                                (tc.get("id").and_then(Value::as_str) == Some(cid)).then(|| {
                                    let name = tc
                                        .get("function")
                                        .unwrap_or(tc)
                                        .get("name")
                                        .and_then(Value::as_str);
                                    (name, i + 1)
                                })
                            })
                        })
                    });
                    let resolved_idx = matched_call.map(|(_, idx)| idx).unwrap_or(tool_index);
                    let tool_name = msg
                        .name
                        .as_deref()
                        .or_else(|| matched_call.and_then(|(name, _)| name))
                        .or_else(|| {
                            last_tool_calls
                                .and_then(|list| list.get(tool_index - 1))
                                .and_then(|tc| tc.get("function").unwrap_or(tc).get("name"))
                                .and_then(Value::as_str)
                        })
                        .ok_or_else(|| {
                            TextError::Template(
                                "Kimi K3 tool message requires `name` or matching preceding assistant tool_call"
                                    .into(),
                            )
                        })?;
                    let idx_s = resolved_idx.to_string();
                    Self::push_content_block(
                        &mut out,
                        "message",
                        &[("role", "tool"), ("tool", tool_name), ("index", &idx_s)],
                        msg.content.as_ref(),
                    );
                    out.push(EncodeSegment::control(Self::END_OF_MSG));
                }
                other => return Err(TextError::Template(format!("unsupported role: {other}"))),
            }
        }

        // Exact Kimi K3 internal system instructions for `tool_choice` and `response_format`
        // (matching `encoding_k3.py`), placed after messages so prefix KV cache stays intact.
        match opts.tool_choice.as_ref() {
            Some(TemplateToolChoice::Required) => {
                Self::push_internal_system_msg(
                    &mut out,
                    "tool-choice",
                    "The system is invoked with `tool_choice=required`.\n\
                     You MUST call tools in the next message.",
                );
            }
            Some(TemplateToolChoice::None) => {
                Self::push_internal_system_msg(
                    &mut out,
                    "tool-choice",
                    "The system is invoked with `tool_choice=none`.\n\
                     You MUST NOT call any tools in the next message.",
                );
            }
            Some(TemplateToolChoice::Function(name)) => {
                let body = format!(
                    "The system is invoked with `tool_choice={{\"type\":\"function\",\"function\":{{\"name\":\"{name}\"}}}}`.\n\
                     You MUST call the tool `{name}` in the next message."
                );
                Self::push_internal_system_msg(&mut out, "tool-choice", &body);
            }
            Some(TemplateToolChoice::Auto) | None => {}
        }

        match opts.response_format.as_ref() {
            Some(TemplateResponseFormat::JsonObject) => {
                Self::push_internal_system_msg(
                    &mut out,
                    "response-format",
                    "The system is invoked with `response_format=json_object`.\n\
                     Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.",
                );
            }
            Some(TemplateResponseFormat::JsonSchema(schema)) => {
                let schema_json = serde_json::to_string(schema).map_err(|e| {
                    TextError::Template(format!("failed to serialize response_format schema: {e}"))
                })?;
                let body = format!(
                    "The system is invoked with `response_format=json_schema`.\n\
                     Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.\n\
                     The JSON data must match the following schema:\n\
                     ```json\n{schema_json}\n```"
                );
                Self::push_internal_system_msg(&mut out, "response-format", &body);
            }
            Some(TemplateResponseFormat::Text) | None => {}
        }

        if opts.add_generation_prompt {
            Self::push_open(&mut out, "message", &[("role", "assistant")]);
            Self::push_open(
                &mut out,
                if opts.thinking { "think" } else { "response" },
                &[],
            );
        }

        Ok(out)
    }
}

fn reject_unsupported_images(
    messages: &[TemplateMessage],
    template_name: &str,
) -> Result<(), TextError> {
    for msg in messages {
        if let Some(TemplateContent::Parts(parts)) = &msg.content {
            if parts
                .iter()
                .any(|p| matches!(p, TemplateContentPart::Image { .. }))
            {
                return Err(TextError::Template(format!(
                    "{template_name} does not support multimodal image inputs"
                )));
            }
        }
    }
    Ok(())
}

/// HuggingFace Jinja2 chat template renderer backed by `minijinja`.
pub struct MiniJinjaTemplate {
    env: minijinja::Environment<'static>,
    bos_token: String,
    eos_token: String,
}

impl MiniJinjaTemplate {
    pub fn new(
        template_source: String,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Result<Self, TextError> {
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        });
        env.add_template_owned("chat", template_source)
            .map_err(|e| TextError::Template(format!("invalid jinja template: {e}")))?;
        Ok(Self {
            env,
            bos_token: bos_token.unwrap_or_default(),
            eos_token: eos_token.unwrap_or_default(),
        })
    }
}

impl ChatTemplateEngine for MiniJinjaTemplate {
    fn render_segments(
        &self,
        messages: &[TemplateMessage],
        opts: &RenderOptions,
    ) -> Result<Vec<EncodeSegment>, TextError> {
        reject_unsupported_images(messages, "MiniJinjaTemplate")?;
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|e| TextError::Template(e.to_string()))?;
        let rendered = tmpl
            .render(minijinja::context! {
                messages => messages,
                tools => opts.tools,
                add_generation_prompt => opts.add_generation_prompt,
                enable_thinking => opts.thinking,
                bos_token => self.bos_token,
                eos_token => self.eos_token,
            })
            .map_err(|e| TextError::Template(format!("jinja render failed: {e}")))?;
        Ok(vec![EncodeSegment::control(rendered)])
    }
}

/// Minimal fallback chat formatter when a model supplies neither XTML nor Jinja template.
#[derive(Debug, Default)]
pub struct PlainChatTemplate;

impl ChatTemplateEngine for PlainChatTemplate {
    fn render_segments(
        &self,
        messages: &[TemplateMessage],
        opts: &RenderOptions,
    ) -> Result<Vec<EncodeSegment>, TextError> {
        reject_unsupported_images(messages, "PlainChatTemplate")?;
        let mut s = String::new();
        for msg in messages {
            s.push_str(&msg.role);
            s.push_str(": ");
            if let Some(ref c) = msg.content {
                s.push_str(&c.as_text_lossy());
            }
            s.push('\n');
        }
        if opts.add_generation_prompt {
            s.push_str("assistant: ");
        }
        Ok(vec![EncodeSegment::text(s)])
    }
}
