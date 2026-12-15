use serde::Serialize;
use serde_json::Value;

use crate::tokenizer::EncodeSegment;
use crate::TextError;

#[derive(Debug, Clone, Serialize)]
pub struct TemplateMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
}

#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    pub tools: Vec<Value>,
    pub add_generation_prompt: bool,
    pub thinking: bool,
}

pub trait ChatTemplateEngine: Send + Sync {
    fn render_segments(
        &self,
        messages: &[TemplateMessage],
        opts: &RenderOptions,
    ) -> Result<Vec<EncodeSegment>, TextError>;
}

/// Official Kimi K3 / K3.1 Pro XTML chat template renderer (aligned with `encoding_k3.py`).
/// Emits `EncodeSegment` so structural control tokens are encoded as special IDs while
/// user/tool text is encoded strictly as ordinary text (immune to special-token injection).
#[derive(Debug, Default)]
pub struct KimiK3Template;

impl KimiK3Template {
    const OPEN: &'static str = "<|open|>";
    const CLOSE: &'static str = "<|close|>";
    const SEP: &'static str = "<|sep|>";
    const END_OF_MSG: &'static str = "<|end_of_msg|>";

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

    fn push_block(out: &mut Vec<EncodeSegment>, tag: &str, attrs: &[(&str, &str)], text: Option<&str>) {
        Self::push_open(out, tag, attrs);
        Self::push_text(out, text);
        Self::push_close(out, tag);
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
            Self::push_block(
                &mut out,
                "message",
                &[("role", "system"), ("type", "tool-declare")],
                Some(&body),
            );
            out.push(EncodeSegment::control(Self::END_OF_MSG));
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
                    Self::push_block(&mut out, "message", &attrs, msg.content.as_deref());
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
                        Self::push_block(&mut out, "think", &[], msg.reasoning_content.as_deref());
                    }
                    Self::push_block(&mut out, "response", &[], msg.content.as_deref());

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
                                        Self::push_block(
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
                    Self::push_block(
                        &mut out,
                        "message",
                        &[("role", "tool"), ("tool", tool_name), ("index", &idx_s)],
                        msg.content.as_deref(),
                    );
                    out.push(EncodeSegment::control(Self::END_OF_MSG));
                }
                other => return Err(TextError::Template(format!("unsupported role: {other}"))),
            }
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
        let mut s = String::new();
        for msg in messages {
            s.push_str(&msg.role);
            s.push_str(": ");
            if let Some(ref c) = msg.content {
                s.push_str(c);
            }
            s.push('\n');
        }
        if opts.add_generation_prompt {
            s.push_str("assistant: ");
        }
        Ok(vec![EncodeSegment::text(s)])
    }
}
