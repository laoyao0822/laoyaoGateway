use std::collections::BTreeMap;
use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::http::header::{HeaderName, HeaderValue};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::Stream;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::execution::pipeline::StartedInference;
use crate::protocol::internal::{
    FinishReason, GatewayError, ResponseHeaderMeta, StreamEvent, TokenLogprobEntry, Usage,
};
use crate::protocol::openai::{
    ChatChoiceLogprobs, ChatChunkChoice, ChatChunkDelta, ChatCompletionChunk,
    ChatCompletionChoice, ChatCompletionResponse, ChatResponseMessage, CompletionChoice,
    CompletionLogprobs, CompletionResponse, OpenAiErrorResponse, OpenAiFunctionCall,
    OpenAiFunctionCallDelta, OpenAiToolCall, OpenAiToolCallDelta,
};

pub fn apply_cache_headers(resp: &mut Response, meta: ResponseHeaderMeta) {
    let header_name = HeaderName::from_static(meta.cache_ttl_tier.cache_write_header_name());
    if let Ok(val) = HeaderValue::from_str(&meta.cache_write_tokens.to_string()) {
        resp.headers_mut().insert(header_name, val);
    }
}

#[derive(Default)]
struct CompletionOffsetTracker {
    char_offset: usize,
    pending_utf8: Vec<u8>,
}

impl CompletionOffsetTracker {
    fn advance(&mut self, raw_bytes: &[u8]) {
        self.pending_utf8.extend_from_slice(raw_bytes);
        loop {
            match std::str::from_utf8(&self.pending_utf8) {
                Ok(valid) => {
                    self.char_offset += valid.chars().count();
                    self.pending_utf8.clear();
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        let valid = std::str::from_utf8(&self.pending_utf8[..valid_len]).unwrap();
                        self.char_offset += valid.chars().count();
                    }
                    if let Some(bad_len) = err.error_len() {
                        self.char_offset += 1;
                        self.pending_utf8.drain(..valid_len + bad_len);
                    } else {
                        self.pending_utf8.drain(..valid_len);
                        break;
                    }
                }
            }
        }
    }
}

fn build_completion_logprobs(
    entries: Vec<TokenLogprobEntry>,
    tracker: &mut CompletionOffsetTracker,
) -> Option<CompletionLogprobs> {
    if entries.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(entries.len());
    let mut token_logprobs = Vec::with_capacity(entries.len());
    let mut top_logprobs = Vec::with_capacity(entries.len());
    let mut text_offset = Vec::with_capacity(entries.len());
    for entry in entries {
        text_offset.push(tracker.char_offset);
        tracker.advance(&entry.bytes);
        tokens.push(entry.token);
        token_logprobs.push(entry.logprob);
        let top_map: BTreeMap<String, f32> = entry
            .top_logprobs
            .into_iter()
            .map(|t| (t.token, t.logprob))
            .collect();
        top_logprobs.push(top_map);
    }
    Some(CompletionLogprobs {
        tokens,
        token_logprobs,
        top_logprobs,
        text_offset,
    })
}

/// Triggers `CancellationToken` immediately if the HTTP stream or response future
/// is dropped early due to client TCP disconnect.
pub struct DisconnectCancelGuard(Option<CancellationToken>);

impl DisconnectCancelGuard {
    pub fn new(token: CancellationToken) -> Self {
        Self(Some(token))
    }

    pub fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for DisconnectCancelGuard {
    fn drop(&mut self) {
        if let Some(token) = self.0.take() {
            token.cancel();
        }
    }
}

enum SseFormat {
    Chat { sent_role: bool },
    Completion { tracker: CompletionOffsetTracker },
}

enum PendingTail {
    None,
    Usage(Usage),
    Done,
}

struct OpenAiSseStream {
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
    rx: mpsc::Receiver<StreamEvent>,
    format: SseFormat,
    pending_logprobs: Vec<TokenLogprobEntry>,
    pending_usage: Option<Usage>,
    pending_tail: PendingTail,
    finished: bool,
    guard: DisconnectCancelGuard,
}

impl OpenAiSseStream {
    fn chat_chunk(
        &self,
        choices: Vec<ChatChunkChoice>,
        usage: Option<Usage>,
    ) -> String {
        let chunk = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk".into(),
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
        };
        serde_json::to_string(&chunk).unwrap_or_default()
    }

    fn completion_chunk(
        &self,
        choices: Vec<CompletionChoice>,
        usage: Option<Usage>,
    ) -> String {
        let chunk = CompletionResponse {
            id: self.id.clone(),
            object: "text_completion".into(),
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
        };
        serde_json::to_string(&chunk).unwrap_or_default()
    }

    fn take_chat_logprobs(&mut self) -> Option<ChatChoiceLogprobs> {
        (!self.pending_logprobs.is_empty()).then(|| ChatChoiceLogprobs {
            content: std::mem::take(&mut self.pending_logprobs),
        })
    }

    fn emit_done(&mut self) -> Poll<Option<Result<Event, Infallible>>> {
        self.finished = true;
        self.guard.disarm();
        Poll::Ready(Some(Ok(Event::default().data("[DONE]"))))
    }
}

impl Stream for OpenAiSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.finished {
            return Poll::Ready(None);
        }
        match std::mem::replace(&mut this.pending_tail, PendingTail::None) {
            PendingTail::Usage(u) => {
                this.pending_tail = PendingTail::Done;
                let data = match this.format {
                    SseFormat::Chat { .. } => this.chat_chunk(Vec::new(), Some(u)),
                    SseFormat::Completion { .. } => this.completion_chunk(Vec::new(), Some(u)),
                };
                return Poll::Ready(Some(Ok(Event::default().data(data))));
            }
            PendingTail::Done => return this.emit_done(),
            PendingTail::None => {}
        }

        loop {
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return this.emit_done(),
                Poll::Ready(Some(StreamEvent::LogprobsDelta(mut entries))) => {
                    this.pending_logprobs.append(&mut entries);
                }
                Poll::Ready(Some(StreamEvent::Usage { usage, .. })) => {
                    this.pending_usage = Some(usage);
                }
                Poll::Ready(Some(StreamEvent::Error(err))) => {
                    this.pending_tail = PendingTail::Done;
                    let body =
                        serde_json::to_string(&OpenAiErrorResponse::from(&err)).unwrap_or_default();
                    return Poll::Ready(Some(Ok(Event::default().data(body))));
                }
                Poll::Ready(Some(StreamEvent::Finish(reason))) => {
                    let fr = Some(reason.as_openai_str().to_string());
                    let data = match &mut this.format {
                        SseFormat::Chat { .. } => {
                            let logprobs = this.take_chat_logprobs();
                            this.chat_chunk(
                                vec![ChatChunkChoice {
                                    index: 0,
                                    delta: ChatChunkDelta::default(),
                                    logprobs,
                                    finish_reason: fr,
                                }],
                                None,
                            )
                        }
                        SseFormat::Completion { tracker } => {
                            let entries = std::mem::take(&mut this.pending_logprobs);
                            let logprobs = build_completion_logprobs(entries, tracker);
                            this.completion_chunk(
                                vec![CompletionChoice {
                                    index: 0,
                                    text: String::new(),
                                    logprobs,
                                    finish_reason: fr,
                                }],
                                None,
                            )
                        }
                    };
                    this.pending_tail = match this
                        .include_usage
                        .then(|| this.pending_usage.take())
                        .flatten()
                    {
                        Some(u) => PendingTail::Usage(u),
                        None => PendingTail::Done,
                    };
                    return Poll::Ready(Some(Ok(Event::default().data(data))));
                }
                Poll::Ready(Some(ev)) => match &mut this.format {
                    SseFormat::Chat { sent_role } => {
                        let role = (!*sent_role).then(|| {
                            *sent_role = true;
                            "assistant".to_string()
                        });
                        let delta = match ev {
                            StreamEvent::ReasoningDelta(r) => ChatChunkDelta {
                                role,
                                reasoning_content: Some(r),
                                ..Default::default()
                            },
                            StreamEvent::ContentDelta(c) => ChatChunkDelta {
                                role,
                                content: Some(c),
                                ..Default::default()
                            },
                            StreamEvent::ToolCallDelta(tc) => ChatChunkDelta {
                                role,
                                tool_calls: Some(vec![OpenAiToolCallDelta {
                                    index: tc.index,
                                    kind: tc.id.as_ref().map(|_| "function".to_string()),
                                    id: tc.id,
                                    function: OpenAiFunctionCallDelta {
                                        name: tc.name,
                                        arguments: Some(tc.arguments_delta),
                                    },
                                }]),
                                ..Default::default()
                            },
                            _ => continue,
                        };
                        let logprobs = this.take_chat_logprobs();
                        let data = this.chat_chunk(
                            vec![ChatChunkChoice {
                                index: 0,
                                delta,
                                logprobs,
                                finish_reason: None,
                            }],
                            None,
                        );
                        return Poll::Ready(Some(Ok(Event::default().data(data))));
                    }
                    SseFormat::Completion { tracker } => match ev {
                        StreamEvent::ContentDelta(text) | StreamEvent::ReasoningDelta(text) => {
                            let entries = std::mem::take(&mut this.pending_logprobs);
                            let logprobs = build_completion_logprobs(entries, tracker);
                            let data = this.completion_chunk(
                                vec![CompletionChoice {
                                    index: 0,
                                    text,
                                    logprobs,
                                    finish_reason: None,
                                }],
                                None,
                            );
                            return Poll::Ready(Some(Ok(Event::default().data(data))));
                        }
                        _ => continue,
                    },
                },
            }
        }
    }
}

pub fn sse_response(
    started: StartedInference,
    is_chat: bool,
    include_usage: bool,
    guard: DisconnectCancelGuard,
) -> Response {
    let header_meta = started.header_meta;
    let stream = OpenAiSseStream {
        id: started.request_id,
        model: started.model,
        created: started.created,
        include_usage,
        rx: started.events,
        format: if is_chat {
            SseFormat::Chat { sent_role: false }
        } else {
            SseFormat::Completion {
                tracker: CompletionOffsetTracker::default(),
            }
        },
        pending_logprobs: Vec::new(),
        pending_usage: None,
        pending_tail: PendingTail::None,
        finished: false,
        guard,
    };
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response();
    apply_cache_headers(&mut resp, header_meta);
    resp
}

pub async fn collect_chat_response(
    mut started: StartedInference,
    mut guard: DisconnectCancelGuard,
) -> Result<(ChatCompletionResponse, ResponseHeaderMeta), GatewayError> {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut tool_map: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut logprobs_content = Vec::new();
    let (mut usage, mut finish_reason) = (Usage::new(0, 0), FinishReason::Eos);
    let mut saw_finish = false;
    let mut header_meta = started.header_meta;

    while let Some(ev) = started.events.recv().await {
        match ev {
            StreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
            StreamEvent::ContentDelta(c) => content.push_str(&c),
            StreamEvent::ToolCallDelta(tc) => {
                let entry = tool_map
                    .entry(tc.index)
                    .or_insert_with(|| (format!("call_{}", tc.index), String::new(), String::new()));
                if let Some(id) = tc.id {
                    entry.0 = id;
                }
                if let Some(name) = tc.name {
                    entry.1 = name;
                }
                entry.2.push_str(&tc.arguments_delta);
            }
            StreamEvent::LogprobsDelta(mut entries) => logprobs_content.append(&mut entries),
            StreamEvent::Usage {
                usage: u,
                header_meta: hm,
            } => {
                usage = u;
                header_meta = hm;
            }
            StreamEvent::Finish(r) => {
                finish_reason = r;
                saw_finish = true;
            }
            StreamEvent::Error(err) => {
                guard.disarm();
                return Err(err);
            }
        }
    }

    guard.disarm();
    if !saw_finish {
        return Err(GatewayError::UpstreamError(
            "upstream stream terminated without Finish event".into(),
        ));
    }
    let tool_calls = (!tool_map.is_empty()).then(|| {
        tool_map
            .into_values()
            .map(|(id, name, arguments)| OpenAiToolCall {
                id,
                kind: "function".into(),
                function: OpenAiFunctionCall { name, arguments },
            })
            .collect()
    });
    let logprobs = (!logprobs_content.is_empty()).then_some(ChatChoiceLogprobs {
        content: logprobs_content,
    });

    Ok((
        ChatCompletionResponse {
            id: started.request_id,
            object: "chat.completion".into(),
            created: started.created,
            model: started.model,
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant".into(),
                    content: (!(content.is_empty() && tool_calls.is_some())).then_some(content),
                    reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                    tool_calls,
                },
                logprobs,
                finish_reason: Some(finish_reason.as_openai_str().to_string()),
            }],
            usage,
        },
        header_meta,
    ))
}

pub async fn collect_completion_response(
    mut started: StartedInference,
    mut guard: DisconnectCancelGuard,
) -> Result<(CompletionResponse, ResponseHeaderMeta), GatewayError> {
    let mut text = String::new();
    let mut logprobs_entries = Vec::new();
    let (mut usage, mut finish_reason) = (Usage::new(0, 0), FinishReason::Eos);
    let mut saw_finish = false;
    let mut header_meta = started.header_meta;

    while let Some(ev) = started.events.recv().await {
        match ev {
            StreamEvent::ContentDelta(c) | StreamEvent::ReasoningDelta(c) => text.push_str(&c),
            StreamEvent::ToolCallDelta(_) => {}
            StreamEvent::LogprobsDelta(mut entries) => logprobs_entries.append(&mut entries),
            StreamEvent::Usage {
                usage: u,
                header_meta: hm,
            } => {
                usage = u;
                header_meta = hm;
            }
            StreamEvent::Finish(r) => {
                finish_reason = r;
                saw_finish = true;
            }
            StreamEvent::Error(err) => {
                guard.disarm();
                return Err(err);
            }
        }
    }

    guard.disarm();
    if !saw_finish {
        return Err(GatewayError::UpstreamError(
            "upstream stream terminated without Finish event".into(),
        ));
    }
    let mut tracker = CompletionOffsetTracker::default();
    let logprobs = build_completion_logprobs(logprobs_entries, &mut tracker);
    Ok((
        CompletionResponse {
            id: started.request_id,
            object: "text_completion".into(),
            created: started.created,
            model: started.model,
            choices: vec![CompletionChoice {
                index: 0,
                text,
                logprobs,
                finish_reason: Some(finish_reason.as_openai_str().to_string()),
            }],
            usage: Some(usage),
        },
        header_meta,
    ))
}

pub fn error_into_response(err: GatewayError) -> Response {
    (err.status_code(), Json(OpenAiErrorResponse::from(&err))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn collectors_reject_truncated_stream_without_finish_event() {
        for is_chat in [true, false] {
            let (tx, rx) = mpsc::channel(4);
            tx.send(StreamEvent::ContentDelta("partial".into()))
                .await
                .unwrap();
            drop(tx); // close stream without Finish or Error

            let started = StartedInference {
                request_id: "req-1".into(),
                model: "m".into(),
                created: 1,
                header_meta: ResponseHeaderMeta::default(),
                events: rx,
            };
            let guard = DisconnectCancelGuard::new(CancellationToken::new());
            let err = if is_chat {
                collect_chat_response(started, guard).await.unwrap_err()
            } else {
                collect_completion_response(started, guard).await.unwrap_err()
            };
            assert!(matches!(err, GatewayError::UpstreamError(_)));
        }
    }

    #[test]
    fn completion_text_offset_tracks_split_utf8_characters_without_drift() {
        let entries = vec![
            TokenLogprobEntry { token: "\u{FFFD}".into(), logprob: -0.1, bytes: vec![0xE4], top_logprobs: vec![] },
            TokenLogprobEntry { token: "\u{FFFD}".into(), logprob: -0.2, bytes: vec![0xB8], top_logprobs: vec![] },
            TokenLogprobEntry { token: "\u{FFFD}".into(), logprob: -0.3, bytes: vec![0xAD], top_logprobs: vec![] },
            TokenLogprobEntry { token: "a".into(), logprob: -0.4, bytes: vec![b'a'], top_logprobs: vec![] },
        ];
        let mut tracker = CompletionOffsetTracker::default();
        let lp = build_completion_logprobs(entries, &mut tracker).unwrap();
        assert_eq!(lp.text_offset, vec![0, 0, 0, 1]);
        assert_eq!(tracker.char_offset, 2);
    }
}
