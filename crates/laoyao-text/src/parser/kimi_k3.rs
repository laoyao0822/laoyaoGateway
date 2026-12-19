use std::collections::HashMap;

use super::{partial_suffix_len, ParsedDelta, ParsedToolCallDelta, StreamParser};

pub const THINK_OPEN: &str = "<|open|>think<|sep|>";
pub const THINK_CLOSE: &str = "<|close|>think<|sep|>";
pub const RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
pub const RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
pub const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
pub const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
pub const MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";
pub const CALL_CLOSE: &str = "<|close|>call<|sep|>";
pub const ARGUMENT_CLOSE: &str = "<|close|>argument<|sep|>";

const REASON_MARKERS: [&str; 5] = [
    THINK_CLOSE,
    TOOLS_OPEN,
    RESPONSE_OPEN,
    RESPONSE_CLOSE,
    MESSAGE_CLOSE,
];

const PARTIAL_MARKER_SUFFIXES: &[&str] = &[
    "<|open|>",
    "<|close|>",
    "<|close|>think",
    "<|open|>response",
    "<|close|>response",
    "<|open|>tools",
    "<|close|>tools",
    "<|close|>message",
];

fn strip_partial_marker_suffix(text: &str) -> &str {
    PARTIAL_MARKER_SUFFIXES
        .iter()
        .find_map(|s| text.strip_suffix(s))
        .unwrap_or(text)
}

fn strip_channel_markers(s: &str) -> String {
    [RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE]
        .iter()
        .fold(s.to_string(), |acc, m| acc.replace(m, ""))
}

fn parse_header_tag<'a>(remaining: &'a str, prefix: &str) -> Option<(&'a str, usize)> {
    let after = remaining.strip_prefix(prefix)?;
    if !after.starts_with(char::is_whitespace) {
        return None;
    }
    let sep_pos = remaining.find("<|sep|>")?;
    Some((remaining[prefix.len()..sep_pos].trim(), sep_pos + "<|sep|>".len()))
}

fn parse_attrs(mut s: &str) -> HashMap<&str, String> {
    let mut map = HashMap::new();
    while let Some(eq) = s.find("=\"") {
        let key = s[..eq]
            .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
            .next()
            .unwrap_or("");
        let rest = &s[eq + 2..];
        let Some(end_quote) = rest.find('"') else { break };
        if !key.is_empty() {
            map.insert(key, rest[..end_quote].replace("&quot;", "\"").replace("&amp;", "&"));
        }
        s = &rest[end_quote + 1..];
    }
    map
}

fn json_escape_inner_string(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

fn push_tool(out: &mut Vec<ParsedDelta>, tool_index: usize, name: Option<String>, args: impl Into<String>) {
    out.push(ParsedDelta::ToolCall(ParsedToolCallDelta {
        tool_index,
        name,
        arguments_delta: args.into(),
    }));
}

fn encode_non_string_arg(raw: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(parsed) => serde_json::to_string(&parsed).unwrap_or_else(|_| raw.to_string()),
        Err(_) => serde_json::to_string(raw).unwrap_or_else(|_| "\"\"".into()),
    }
}

enum ReasonPhase {
    DetectStart,
    InReasoning { at_start: bool, emitted_any: bool },
    Done { strip_delayed_think_close: bool },
}

/// Streaming parser for Kimi K3 / K3.1 Pro XTML multi-channel outputs.
pub struct KimiK3StreamParser {
    phase: ReasonPhase,
    reason_buf: String,
    tool_parser: KimiK3ToolStreamState,
}

impl KimiK3StreamParser {
    pub fn new(force_reasoning: bool) -> Self {
        Self {
            phase: if force_reasoning {
                ReasonPhase::InReasoning {
                    at_start: true,
                    emitted_any: false,
                }
            } else {
                ReasonPhase::DetectStart
            },
            reason_buf: String::new(),
            tool_parser: KimiK3ToolStreamState::default(),
        }
    }

    fn drain_content(&mut self, strip_delayed: bool, out: &mut Vec<ParsedDelta>) {
        if self.reason_buf.is_empty() {
            return;
        }
        let holdback = if strip_delayed {
            partial_suffix_len(&self.reason_buf, &[THINK_CLOSE])
        } else {
            0
        };
        let split = self.reason_buf.len() - holdback;
        if split == 0 {
            return;
        }
        let mut emit: String = self.reason_buf.drain(..split).collect();
        if strip_delayed {
            emit = emit.replace(THINK_CLOSE, "");
        }
        if !emit.is_empty() {
            self.tool_parser.push(&emit, out);
        }
    }
}

impl StreamParser for KimiK3StreamParser {
    fn push(&mut self, chunk: &str) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.reason_buf.push_str(chunk);

        if matches!(self.phase, ReasonPhase::DetectStart) {
            let trimmed_lead = self.reason_buf.len() - self.reason_buf.trim_start().len();
            let rest = &self.reason_buf[trimmed_lead..];
            if rest.starts_with(THINK_OPEN) {
                self.reason_buf.drain(..trimmed_lead + THINK_OPEN.len());
                self.phase = ReasonPhase::InReasoning {
                    at_start: false,
                    emitted_any: false,
                };
            } else if rest.is_empty() || THINK_OPEN.starts_with(rest) {
                return out;
            } else {
                self.phase = ReasonPhase::Done {
                    strip_delayed_think_close: false,
                };
            }
        }

        if let ReasonPhase::InReasoning {
            at_start,
            emitted_any,
        } = &mut self.phase
        {
            // Only strip an optional leading `<|open|>think<|sep|>` before any reasoning
            // has been emitted; never discard text if the tag appears later mid-thought.
            if *at_start {
                let trimmed_lead = self.reason_buf.len() - self.reason_buf.trim_start().len();
                let rest = &self.reason_buf[trimmed_lead..];
                if rest.starts_with(THINK_OPEN) {
                    self.reason_buf.drain(..trimmed_lead + THINK_OPEN.len());
                    *at_start = false;
                } else if rest.is_empty() || THINK_OPEN.starts_with(rest) {
                    return out;
                } else {
                    *at_start = false;
                }
            }
            let close_idx = self.reason_buf.find(THINK_CLOSE);
            let tools_idx = self.reason_buf.find(TOOLS_OPEN);
            let channel_idx = [self.reason_buf.find(RESPONSE_OPEN), tools_idx]
                .into_iter()
                .flatten()
                .min();

            // Skipped think: bare answer closed with `<|close|>response<|sep|>` before any think close / channel open.
            // Never replay already-streamed reasoning deltas as content (SSE cannot retract emitted chunks).
            if let Some(rc_idx) = self.reason_buf.find(RESPONSE_CLOSE) {
                if close_idx.map_or(true, |b| rc_idx < b)
                    && channel_idx.map_or(true, |b| rc_idx < b)
                {
                    let already_streamed = *emitted_any;
                    if already_streamed {
                        let tail = self.reason_buf[..rc_idx].to_string();
                        self.reason_buf.drain(..rc_idx + RESPONSE_CLOSE.len());
                        if !tail.is_empty() {
                            out.push(ParsedDelta::Reasoning(tail));
                        }
                    }
                    self.phase = ReasonPhase::Done {
                        strip_delayed_think_close: true,
                    };
                    self.drain_content(true, &mut out);
                    return out;
                }
            }

            if let Some(c_idx) = close_idx {
                if !tools_idx.map_or(false, |t_idx| t_idx < c_idx) {
                    let reasoning_part = self.reason_buf[..c_idx].to_string();
                    self.reason_buf.drain(..c_idx + THINK_CLOSE.len());
                    self.phase = ReasonPhase::Done {
                        strip_delayed_think_close: false,
                    };
                    if !reasoning_part.is_empty() {
                        out.push(ParsedDelta::Reasoning(reasoning_part));
                    }
                    self.drain_content(false, &mut out);
                    return out;
                }
            }

            if let Some(ch_idx) = channel_idx {
                let reasoning_part =
                    strip_partial_marker_suffix(&self.reason_buf[..ch_idx]).to_string();
                self.reason_buf.drain(..ch_idx);
                self.phase = ReasonPhase::Done {
                    strip_delayed_think_close: true,
                };
                if !reasoning_part.is_empty() {
                    out.push(ParsedDelta::Reasoning(reasoning_part));
                }
                self.drain_content(true, &mut out);
                return out;
            }

            let safe_len =
                self.reason_buf.len() - partial_suffix_len(&self.reason_buf, &REASON_MARKERS);
            let emit_str = strip_partial_marker_suffix(&self.reason_buf[..safe_len]).to_string();
            self.reason_buf.drain(..emit_str.len());
            if !emit_str.is_empty() {
                *emitted_any = true;
                out.push(ParsedDelta::Reasoning(emit_str));
            }
            return out;
        }

        if let ReasonPhase::Done { strip_delayed_think_close } = self.phase {
            self.drain_content(strip_delayed_think_close, &mut out);
        }
        out
    }

    fn finish(&mut self) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if matches!(self.phase, ReasonPhase::InReasoning { .. }) {
            let tail = strip_partial_marker_suffix(&self.reason_buf).to_string();
            self.reason_buf.clear();
            if !tail.is_empty() {
                out.push(ParsedDelta::Reasoning(tail));
            }
            return out;
        }
        let strip_delayed = matches!(
            self.phase,
            ReasonPhase::Done { strip_delayed_think_close: true }
        );
        if !self.reason_buf.is_empty() {
            let mut tail = std::mem::take(&mut self.reason_buf);
            if strip_delayed {
                tail = tail.replace(THINK_CLOSE, "");
            }
            if !tail.is_empty() {
                self.tool_parser.push(&tail, &mut out);
            }
        }
        self.tool_parser.finish(&mut out);
        out
    }
}

#[derive(Default)]
struct KimiK3ToolStreamState {
    buffer: String,
    in_tools: bool,
    current_tool_idx: Option<usize>,
    in_call: bool,
    argument_type: Option<String>,
    argument_value: String,
    argument_count: usize,
}

impl KimiK3ToolStreamState {
    fn push(&mut self, text: &str, out: &mut Vec<ParsedDelta>) {
        self.buffer.push_str(text);
        self.drain_buffer(out);
    }

    fn drain_buffer(&mut self, out: &mut Vec<ParsedDelta>) {
        loop {
            if !self.in_tools {
                if let Some(open_idx) = self.buffer.find(TOOLS_OPEN) {
                    let pending = strip_channel_markers(&self.buffer[..open_idx]);
                    self.buffer.drain(..open_idx + TOOLS_OPEN.len());
                    if !pending.is_empty() {
                        out.push(ParsedDelta::Content(pending));
                    }
                    self.in_tools = true;
                    continue;
                }
                let holdback = partial_suffix_len(
                    &self.buffer,
                    &[TOOLS_OPEN, RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE],
                );
                let limit = self.buffer.len() - holdback;
                if limit > 0 {
                    let pending = strip_channel_markers(&self.buffer[..limit]);
                    self.buffer.drain(..limit);
                    if !pending.is_empty() {
                        out.push(ParsedDelta::Content(pending));
                    }
                }
                break;
            }
            if !self.stream_calls(out) {
                break;
            }
        }
    }

    fn finish(&mut self, out: &mut Vec<ParsedDelta>) {
        self.drain_buffer(out);
        if self.in_tools {
            self.flush_truncated_call(out);
            return;
        }
        if !self.buffer.is_empty() {
            let pending = strip_channel_markers(&std::mem::take(&mut self.buffer));
            let cleaned = strip_partial_marker_suffix(&pending).to_string();
            if !cleaned.is_empty() {
                out.push(ParsedDelta::Content(cleaned));
            }
        }
    }

    fn flush_truncated_call(&mut self, out: &mut Vec<ParsedDelta>) {
        if let Some(arg_type) = self.argument_type.take() {
            let tool_idx = self.current_tool_idx.unwrap_or(0);
            let rem = strip_partial_marker_suffix(&self.buffer).to_string();
            self.buffer.clear();
            if arg_type == "string" {
                if !rem.is_empty() {
                    push_tool(out, tool_idx, None, json_escape_inner_string(&rem));
                }
                push_tool(out, tool_idx, None, "\"");
            } else {
                self.argument_value.push_str(&rem);
                let raw = std::mem::take(&mut self.argument_value);
                if !raw.is_empty() {
                    push_tool(out, tool_idx, None, encode_non_string_arg(&raw));
                }
            }
        }
        if self.in_call {
            push_tool(out, self.current_tool_idx.unwrap_or(0), None, "}");
            self.in_call = false;
        }
        self.buffer.clear();
    }

    /// Parse buffered tool XTML; returns `true` if `TOOLS_CLOSE` exited tool mode so caller
    /// should continue draining subsequent content or tool blocks.
    fn stream_calls(&mut self, out: &mut Vec<ParsedDelta>) -> bool {
        let mut pos = 0;
        let mut exited_tools = false;
        while pos < self.buffer.len() {
            let remaining = &self.buffer[pos..];

            if let Some(arg_type) = self.argument_type.clone() {
                let end = remaining.find(ARGUMENT_CLOSE);
                let count =
                    end.unwrap_or_else(|| remaining.len() - partial_suffix_len(remaining, &[ARGUMENT_CLOSE]));
                let value = &remaining[..count];
                pos += count;

                let tool_idx = self.current_tool_idx.unwrap_or(0);
                if arg_type == "string" {
                    if !value.is_empty() {
                        push_tool(out, tool_idx, None, json_escape_inner_string(value));
                    }
                } else {
                    self.argument_value.push_str(value);
                }
                if end.is_none() {
                    break;
                }

                if arg_type == "string" {
                    push_tool(out, tool_idx, None, "\"");
                } else {
                    let raw = std::mem::take(&mut self.argument_value);
                    push_tool(out, tool_idx, None, encode_non_string_arg(&raw));
                }

                pos += ARGUMENT_CLOSE.len();
                self.argument_type = None;
                self.argument_value.clear();
                continue;
            }

            pos += remaining.len() - remaining.trim_start().len();
            let remaining = &self.buffer[pos..];

            if remaining.starts_with(TOOLS_CLOSE) {
                if self.in_call {
                    push_tool(out, self.current_tool_idx.unwrap_or(0), None, "}");
                    self.in_call = false;
                }
                pos += TOOLS_CLOSE.len();
                self.in_tools = false;
                exited_tools = true;
                break;
            }
            if self.in_call && remaining.starts_with(CALL_CLOSE) {
                push_tool(out, self.current_tool_idx.unwrap_or(0), None, "}");
                self.in_call = false;
                pos += CALL_CLOSE.len();
                continue;
            }

            let prefix = if self.in_call { "<|open|>argument" } else { "<|open|>call" };
            let Some((attrs_str, header_len)) = parse_header_tag(remaining, prefix) else {
                break;
            };
            let attrs = parse_attrs(attrs_str);

            if !self.in_call {
                let name = attrs.get("tool").cloned().unwrap_or_default();
                if name.is_empty() {
                    let Some(end) = remaining[header_len..].find(CALL_CLOSE) else { break };
                    pos += header_len + end + CALL_CLOSE.len();
                    continue;
                }
                let next_idx = self.current_tool_idx.map_or(0, |i| i + 1);
                self.current_tool_idx = Some(next_idx);
                self.argument_count = 0;
                self.in_call = true;
                push_tool(out, next_idx, Some(name), "{");
            } else {
                let key = attrs.get("key").map(String::as_str).unwrap_or_default();
                let arg_type = attrs.get("type").cloned().unwrap_or_else(|| "string".to_string());
                let sep = if self.argument_count > 0 { ", " } else { "" };
                let key_json = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".into());
                let quote = if arg_type == "string" { "\"" } else { "" };
                self.argument_type = Some(arg_type);
                self.argument_count += 1;
                push_tool(out, self.current_tool_idx.unwrap_or(0), None, format!("{sep}{key_json}: {quote}"));
            }
            pos += header_len;
        }
        if pos > 0 {
            self.buffer.drain(..pos);
        }
        exited_tools
    }
}
