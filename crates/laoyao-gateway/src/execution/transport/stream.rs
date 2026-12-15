use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use laoyao_proto::infer::v1 as wire;
use thiserror::Error;
use tokio::sync::mpsc;

use crate::protocol::internal::{RemoteKvHint, SamplingParams, TokenId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferStage {
    Prefill,
    Decode,
}

impl InferStage {
    pub fn to_wire(self) -> i32 {
        match self {
            Self::Prefill => wire::Stage::Prefill as i32,
            Self::Decode => wire::Stage::Decode as i32,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct InferSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: Option<i64>,
}

impl InferSampling {
    pub fn from_params(p: &SamplingParams) -> Option<Self> {
        (p.temperature.is_some() || p.top_p.is_some() || p.top_k.is_some() || p.seed.is_some())
            .then_some(Self {
                temperature: p.temperature,
                top_p: p.top_p,
                top_k: p.top_k,
                seed: p.seed,
            })
    }
}

/// Model-agnostic multimodal span & opaque payload matching `laoyaoInfer` `MultimodalItem`.
/// On `InferStage::Decode`, `payload` is stripped automatically on the wire so Decode instances
/// compute identical `mm-hash` block chains with zero vision weight/bandwidth overhead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferMultimodalItem {
    pub mm_hash: [u8; 32],
    pub offset: u64,
    pub length: u64,
    pub payload: Arc<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct InferSubmit {
    pub request_id: String,
    pub prompt_token_ids: Arc<Vec<TokenId>>,
    pub max_new_tokens: u64,
    pub eos_token_ids: Vec<TokenId>,
    pub stage: InferStage,
    pub remote_kv: Option<RemoteKvHint>,
    pub sampling: Option<InferSampling>,
    pub multimodal_items: Vec<InferMultimodalItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferFinishReason {
    Eos,
    Length,
    Cancelled,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferCompletion {
    Finish(InferFinishReason),
    HandoffComplete(Option<RemoteKvHint>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferEvent {
    pub request_id: String,
    pub new_token_ids: Vec<TokenId>,
    pub completion: Option<InferCompletion>,
}

#[derive(Debug, Clone, Error)]
pub enum InferError {
    #[error("retryable upstream error: {0}")]
    Retryable(String),
    #[error("non-retryable upstream error: {0}")]
    NonRetryable(String),
}

impl InferError {
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Retryable(_))
    }

    pub fn from_tonic(status: tonic::Status) -> Self {
        use tonic::Code;
        let msg = format!("{:?}: {}", status.code(), status.message());
        match status.code() {
            Code::Unavailable | Code::DeadlineExceeded | Code::ResourceExhausted => {
                Self::Retryable(msg)
            }
            _ => Self::NonRetryable(msg),
        }
    }
}

enum EventSource {
    Grpc(tonic::Streaming<wire::RequestEvent>),
    Channel(mpsc::Receiver<Result<InferEvent, InferError>>),
}

/// Bidirectional stream handle wrapping one `RequestService/Run` call (or a Mock channel).
/// Automatically sends `CancelRequest` on drop if no terminal event was seen.
pub struct InferStream {
    request_id: String,
    cancel_fn: Option<Box<dyn FnOnce(&str) + Send>>,
    terminal_seen: bool,
    source: Option<EventSource>,
}

impl InferStream {
    pub(crate) fn from_grpc(
        request_id: String,
        cmd_tx: mpsc::Sender<wire::RequestCommand>,
        resp_stream: tonic::Streaming<wire::RequestEvent>,
    ) -> Self {
        let cancel = move |req_id: &str| {
            let cmd = wire::RequestCommand {
                command: Some(wire::request_command::Command::Cancel(wire::CancelRequest {
                    request_id: req_id.to_string(),
                })),
            };
            let _ = cmd_tx.try_send(cmd);
        };
        Self {
            request_id,
            cancel_fn: Some(Box::new(cancel)),
            terminal_seen: false,
            source: Some(EventSource::Grpc(resp_stream)),
        }
    }

    /// Construct a stream backed by an in-memory channel for unit/integration tests.
    pub fn from_mock(
        request_id: String,
        rx: mpsc::Receiver<Result<InferEvent, InferError>>,
        on_cancel: impl FnOnce(&str) + Send + 'static,
    ) -> Self {
        Self {
            request_id,
            cancel_fn: Some(Box::new(on_cancel)),
            terminal_seen: false,
            source: Some(EventSource::Channel(rx)),
        }
    }

    pub async fn next_event(&mut self) -> Option<Result<InferEvent, InferError>> {
        let result = match self.source.as_mut()? {
            EventSource::Grpc(stream) => match stream.next().await {
                None => return None,
                Some(Err(status)) => Err(InferError::from_tonic(status)),
                Some(Ok(ev)) => Ok(decode_wire_event(ev)),
            },
            EventSource::Channel(rx) => rx.recv().await?,
        };

        if let Ok(ref ev) = result {
            if ev.completion.is_some() {
                self.terminal_seen = true;
                self.cancel_fn = None;
            }
        }
        Some(result)
    }

    pub fn cancel(&mut self) {
        if !self.terminal_seen {
            if let Some(cancel) = self.cancel_fn.take() {
                cancel(&self.request_id);
            }
        }
    }
}

impl Drop for InferStream {
    fn drop(&mut self) {
        self.cancel();
        // If no terminal event was seen, keep the response stream alive briefly so HTTP/2
        // flushes the outbound CancelRequest DATA frame instead of aborting with RST_STREAM.
        if !self.terminal_seen {
            if let Some(EventSource::Grpc(mut stream)) = self.source.take() {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(async move {
                        let _ = tokio::time::timeout(Duration::from_millis(250), async {
                            while stream.next().await.is_some() {}
                        })
                        .await;
                    });
                }
            }
        }
    }
}

fn decode_wire_event(ev: wire::RequestEvent) -> InferEvent {
    let completion = match ev.completion {
        Some(wire::request_event::Completion::HandoffComplete(hc)) => {
            let hint = (!hc.source_address.is_empty() && !hc.export_id.is_empty())
                .then(|| RemoteKvHint::request_handoff(hc.source_address, hc.export_id));
            Some(InferCompletion::HandoffComplete(hint))
        }
        Some(wire::request_event::Completion::FinishReason(raw)) => {
            let reason = match wire::FinishReason::try_from(raw) {
                Ok(wire::FinishReason::FinishEos) => InferFinishReason::Eos,
                Ok(wire::FinishReason::FinishLength) => InferFinishReason::Length,
                Ok(wire::FinishReason::FinishCancelled) => InferFinishReason::Cancelled,
                _ => InferFinishReason::Error,
            };
            Some(InferCompletion::Finish(reason))
        }
        None => None,
    };
    InferEvent {
        request_id: ev.request_id,
        new_token_ids: ev.new_token_ids,
        completion,
    }
}
