pub mod kimi_k3;
pub mod think_tag;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParserKind {
    KimiK3,
    ThinkTag,
    Plain,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCallDelta {
    pub tool_index: usize,
    pub name: Option<String>,
    pub arguments_delta: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCallDelta),
}

pub trait StreamParser: Send {
    fn push(&mut self, chunk: &str) -> Vec<ParsedDelta>;
    fn finish(&mut self) -> Vec<ParsedDelta>;
}

pub fn create_stream_parser(kind: ParserKind, force_reasoning: bool) -> Box<dyn StreamParser> {
    match kind {
        ParserKind::KimiK3 => Box::new(kimi_k3::KimiK3StreamParser::new(force_reasoning)),
        ParserKind::ThinkTag => Box::new(think_tag::ThinkTagStreamParser::new(force_reasoning)),
        ParserKind::Plain => Box::new(PlainStreamParser),
    }
}

/// Longest trailing suffix of `text` that is a strict prefix of any marker in `markers`.
pub(crate) fn partial_suffix_len(text: &str, markers: &[&str]) -> usize {
    let mut best = 0;
    for marker in markers {
        let max_len = (marker.len().saturating_sub(1)).min(text.len());
        for len in (best + 1..=max_len).rev() {
            if text.is_char_boundary(text.len() - len)
                && marker.is_char_boundary(len)
                && text.ends_with(&marker[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

#[derive(Debug, Default)]
pub struct PlainStreamParser;

impl StreamParser for PlainStreamParser {
    fn push(&mut self, chunk: &str) -> Vec<ParsedDelta> {
        if chunk.is_empty() {
            Vec::new()
        } else {
            vec![ParsedDelta::Content(chunk.to_string())]
        }
    }

    fn finish(&mut self) -> Vec<ParsedDelta> {
        Vec::new()
    }
}
