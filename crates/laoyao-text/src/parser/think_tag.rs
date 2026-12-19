use super::{partial_suffix_len, ParsedDelta, ParsedToolCallDelta, StreamParser};

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";
const TOOL_END: &str = "</tool_call>";

enum Phase {
    DetectThink,
    InThink { at_start: bool },
    Content,
    InTool,
}

/// Generic streaming parser for `<think>...</think>` + `<tool_call>{...}</tool_call>`
/// models (DeepSeek R1/V3/V4, Qwen3, etc.).
pub struct ThinkTagStreamParser {
    phase: Phase,
    buf: String,
    tool_buf: String,
    next_tool_idx: usize,
}

impl ThinkTagStreamParser {
    pub fn new(force_reasoning: bool) -> Self {
        Self {
            phase: if force_reasoning {
                Phase::InThink { at_start: true }
            } else {
                Phase::DetectThink
            },
            buf: String::new(),
            tool_buf: String::new(),
            next_tool_idx: 0,
        }
    }

    fn emit_tool_json(&mut self, raw: &str, out: &mut Vec<ParsedDelta>) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.trim()) {
            if let Some(name) = val.get("name").and_then(|v| v.as_str()).map(String::from) {
                let args = match val.get("arguments") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                let idx = self.next_tool_idx;
                self.next_tool_idx += 1;
                out.push(ParsedDelta::ToolCall(ParsedToolCallDelta {
                    tool_index: idx,
                    name: Some(name),
                    arguments_delta: args,
                }));
                return;
            }
        }
        if !raw.is_empty() {
            out.push(ParsedDelta::Content(format!("{TOOL_START}{raw}{TOOL_END}")));
        }
    }
}

impl StreamParser for ThinkTagStreamParser {
    fn push(&mut self, chunk: &str) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.buf.push_str(chunk);

        loop {
            match self.phase {
                Phase::InTool => {
                    if let Some(end_idx) = self.buf.find(TOOL_END) {
                        self.tool_buf.push_str(&self.buf[..end_idx]);
                        self.buf.drain(..end_idx + TOOL_END.len());
                        self.phase = Phase::Content;
                        let raw = std::mem::take(&mut self.tool_buf);
                        self.emit_tool_json(&raw, &mut out);
                        continue;
                    }
                    let take = self.buf.len() - partial_suffix_len(&self.buf, &[TOOL_END]);
                    if take > 0 {
                        self.tool_buf.push_str(&self.buf[..take]);
                        self.buf.drain(..take);
                    }
                    break;
                }
                Phase::DetectThink => {
                    if let Some(start_idx) = self.buf.find(THINK_START) {
                        if start_idx > 0 {
                            out.push(ParsedDelta::Content(self.buf[..start_idx].to_string()));
                        }
                        self.buf.drain(..start_idx + THINK_START.len());
                        self.phase = Phase::InThink { at_start: false };
                        continue;
                    }
                    if THINK_START.starts_with(&self.buf) {
                        break;
                    }
                    self.phase = Phase::Content;
                }
                Phase::InThink { ref mut at_start } => {
                    if *at_start {
                        let lead = self.buf.len() - self.buf.trim_start().len();
                        let rest = &self.buf[lead..];
                        if rest.starts_with(THINK_START) {
                            self.buf.drain(..lead + THINK_START.len());
                            *at_start = false;
                            continue;
                        }
                        if rest.is_empty() || THINK_START.starts_with(rest) {
                            break;
                        }
                        *at_start = false;
                    }
                    if let Some(end_idx) = self.buf.find(THINK_END) {
                        if end_idx > 0 {
                            out.push(ParsedDelta::Reasoning(self.buf[..end_idx].to_string()));
                        }
                        self.buf.drain(..end_idx + THINK_END.len());
                        self.phase = Phase::Content;
                        continue;
                    }
                    let take = self.buf.len() - partial_suffix_len(&self.buf, &[THINK_END]);
                    if take > 0 {
                        out.push(ParsedDelta::Reasoning(self.buf[..take].to_string()));
                        self.buf.drain(..take);
                    }
                    break;
                }
                Phase::Content => {
                    if let Some(tool_idx) = self.buf.find(TOOL_START) {
                        if tool_idx > 0 {
                            out.push(ParsedDelta::Content(self.buf[..tool_idx].to_string()));
                        }
                        self.buf.drain(..tool_idx + TOOL_START.len());
                        self.phase = Phase::InTool;
                        continue;
                    }
                    let take = self.buf.len() - partial_suffix_len(&self.buf, &[TOOL_START]);
                    if take > 0 {
                        out.push(ParsedDelta::Content(self.buf[..take].to_string()));
                        self.buf.drain(..take);
                    }
                    break;
                }
            }
        }

        out
    }

    fn finish(&mut self) -> Vec<ParsedDelta> {
        let mut out = Vec::new();
        if matches!(self.phase, Phase::InTool) {
            self.tool_buf.push_str(&self.buf);
            self.buf.clear();
            let raw = std::mem::take(&mut self.tool_buf);
            if !raw.is_empty() {
                out.push(ParsedDelta::Content(format!("{TOOL_START}{raw}")));
            }
            return out;
        }
        if !self.buf.is_empty() {
            let tail = std::mem::take(&mut self.buf);
            if matches!(self.phase, Phase::InThink { at_start: true }) && tail.trim() == THINK_START
            {
                return out;
            }
            out.push(if matches!(self.phase, Phase::InThink { .. }) {
                ParsedDelta::Reasoning(tail)
            } else {
                ParsedDelta::Content(tail)
            });
        }
        out
    }
}
