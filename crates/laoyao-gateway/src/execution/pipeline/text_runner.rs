use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use laoyao_text::{
    preprocess_kimi_k3_image, ModelTextAssets, PreparedImage, RenderOptions, TemplateContent,
    TemplateContentPart, TemplateMessage, TemplateResponseFormat, TemplateToolChoice,
};
use rayon::prelude::*;
use tokio::sync::{oneshot, Semaphore};
use tokio_util::sync::CancellationToken;

use crate::control::ModelAssets;
use crate::execution::pipeline::media::{MediaFetchConfig, MediaFetcher, RawImageInput};
use crate::execution::transport::InferMultimodalItem;
use crate::protocol::internal::{
    ChatMessage, ContentPart, GatewayError, ImageSource, MessageContent, RequestInput,
    ResponseFormat, TokenId, ToolChoice,
};

#[derive(Debug, Clone)]
pub struct TextRunnerConfig {
    pub num_threads: usize,
    pub max_queue_depth: usize,
    pub max_images_per_request: usize,
    pub image_fetch_max_concurrency: usize,
    pub image_fetch_timeout: Duration,
    pub max_image_bytes: usize,
    pub max_total_image_bytes: usize,
}

impl Default for TextRunnerConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let media = MediaFetchConfig::default();
        Self {
            num_threads: (cores / 2).max(2),
            max_queue_depth: 256,
            max_images_per_request: media.max_images_per_request,
            image_fetch_max_concurrency: media.max_concurrency,
            image_fetch_timeout: media.fetch_timeout,
            max_image_bytes: media.max_image_bytes,
            max_total_image_bytes: media.max_total_image_bytes,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodedPrompt {
    pub token_ids: Arc<Vec<TokenId>>,
    pub multimodal_items: Vec<InferMultimodalItem>,
    pub structural_tag: Option<String>,
}

/// Bridges async Tokio I/O tasks to a dedicated bounded CPU thread pool for
/// multimodal image preprocessing, chat template rendering, and tokenization so
/// long prompts and large image batches never stall async I/O.
pub struct TextRunner {
    pool: Arc<rayon::ThreadPool>,
    queue_limit: Arc<Semaphore>,
    media_fetcher: MediaFetcher,
}

fn decode_raw_image(
    raw: &RawImageInput,
    max_image_bytes: usize,
) -> Result<Cow<'_, [u8]>, GatewayError> {
    match raw {
        RawImageInput::Bytes(b) => Ok(Cow::Borrowed(b.as_slice())),
        RawImageInput::Base64(data) => {
            let bytes = if data.bytes().any(|b| b.is_ascii_whitespace()) {
                let cleaned: Vec<u8> = data
                    .bytes()
                    .filter(|b| !b.is_ascii_whitespace())
                    .collect();
                BASE64_STANDARD.decode(&cleaned)
            } else {
                BASE64_STANDARD.decode(data.as_bytes())
            }
            .map_err(|e| {
                GatewayError::InvalidRequest(format!("invalid base64 in image data URI: {e}"))
            })?;
            if bytes.is_empty() {
                return Err(GatewayError::InvalidRequest(
                    "decoded image data URI is empty".into(),
                ));
            }
            if bytes.len() > max_image_bytes {
                return Err(GatewayError::InvalidRequest(format!(
                    "image payload ({} bytes) exceeds max_image_bytes ({max_image_bytes})",
                    bytes.len()
                )));
            }
            Ok(Cow::Owned(bytes))
        }
    }
}

fn collect_image_sources(messages: &[ChatMessage]) -> Vec<ImageSource> {
    let mut sources = Vec::new();
    for msg in messages {
        if let Some(MessageContent::Parts(parts)) = &msg.content {
            for part in parts {
                if let ContentPart::Image(src) = part {
                    sources.push(src.clone());
                }
            }
        }
    }
    sources
}

fn build_template_messages(
    messages: Vec<ChatMessage>,
    prepared_images: &[PreparedImage],
) -> Vec<TemplateMessage> {
    let mut img_cursor = 0usize;
    messages
        .into_iter()
        .map(|m| {
            let content = m.content.map(|c| match c {
                MessageContent::Text(s) => TemplateContent::Text(s),
                MessageContent::Parts(parts) => {
                    let mapped = parts
                        .into_iter()
                        .map(|p| match p {
                            ContentPart::Text(t) => TemplateContentPart::Text(t),
                            ContentPart::Image(_) => {
                                let idx = img_cursor;
                                img_cursor += 1;
                                let prep = &prepared_images[idx];
                                TemplateContentPart::Image {
                                    width: prep.orig_width,
                                    height: prep.orig_height,
                                    image_index: idx,
                                }
                            }
                        })
                        .collect();
                    TemplateContent::Parts(mapped)
                }
            });
            TemplateMessage {
                role: m.role,
                content,
                reasoning_content: m.reasoning_content,
                name: m.name,
                tool_call_id: m.tool_call_id,
                tool_calls: m.tool_calls,
            }
        })
        .collect()
}

fn map_tool_choice(tc: Option<ToolChoice>) -> Option<TemplateToolChoice> {
    tc.map(|c| match c {
        ToolChoice::Auto => TemplateToolChoice::Auto,
        ToolChoice::None => TemplateToolChoice::None,
        ToolChoice::Required => TemplateToolChoice::Required,
        ToolChoice::Function { name } => TemplateToolChoice::Function(name),
    })
}

fn map_response_format(rf: Option<ResponseFormat>) -> Option<TemplateResponseFormat> {
    rf.map(|r| match r {
        ResponseFormat::Text => TemplateResponseFormat::Text,
        ResponseFormat::JsonObject => TemplateResponseFormat::JsonObject,
        ResponseFormat::JsonSchema { schema, .. } => TemplateResponseFormat::JsonSchema(schema),
    })
}

impl TextRunner {
    pub fn new(config: TextRunnerConfig) -> Result<Self, GatewayError> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.num_threads.max(1))
            .thread_name(|idx| format!("laoyao-text-cpu-{idx}"))
            .build()
            .map_err(|e| GatewayError::Internal(format!("failed to create CPU pool: {e}")))?;
        let media_fetcher = MediaFetcher::new(MediaFetchConfig {
            max_images_per_request: config.max_images_per_request,
            max_concurrency: config.image_fetch_max_concurrency,
            fetch_timeout: config.image_fetch_timeout,
            max_image_bytes: config.max_image_bytes,
            max_total_image_bytes: config.max_total_image_bytes,
        })?;
        Ok(Self {
            pool: Arc::new(pool),
            queue_limit: Arc::new(Semaphore::new(config.max_queue_depth.max(1))),
            media_fetcher,
        })
    }

    pub async fn encode_input(
        &self,
        assets: Arc<ModelAssets>,
        input: RequestInput,
        cancel: &CancellationToken,
    ) -> Result<EncodedPrompt, GatewayError> {
        // Fetch/validate any image sources asynchronously before entering the CPU pool.
        let raw_images = match &input {
            RequestInput::Chat { messages, .. } => {
                let sources = collect_image_sources(messages);
                if !sources.is_empty() {
                    if assets.text.vision.is_none() {
                        return Err(GatewayError::InvalidRequest(format!(
                            "model '{}' does not support multimodal image inputs",
                            assets.text.model_type
                        )));
                    }
                    self.media_fetcher.fetch_all(sources, cancel).await?
                } else {
                    Vec::new()
                }
            }
            RequestInput::Prompt(_) => Vec::new(),
        };

        let queue_permit = self
            .queue_limit
            .clone()
            .try_acquire_owned()
            .map_err(|_| GatewayError::RateLimited("text encoding queue is full".into()))?;

        let text_assets: Arc<ModelTextAssets> = assets.text.clone();
        let pool = self.pool.clone();
        let max_image_bytes = self.media_fetcher.max_image_bytes();
        let cancel_job = cancel.clone();
        let (tx, rx) = oneshot::channel();

        // Hold `queue_permit` inside the Rayon closure so early client disconnect cannot
        // release backpressure while heavy image/tokenizer CPU work is still running.
        self.pool.spawn(move || {
            let _queue_permit = queue_permit;
            if cancel_job.is_cancelled() {
                let _ = tx.send(Err(GatewayError::Cancelled));
                return;
            }
            let result = match input {
                RequestInput::Prompt(prompt) => text_assets
                    .tokenizer
                    .encode(&prompt, false)
                    .map(|ids| EncodedPrompt {
                        token_ids: Arc::new(ids),
                        multimodal_items: Vec::new(),
                        structural_tag: None,
                    })
                    .map_err(|e| GatewayError::InvalidRequest(e.to_string())),
                RequestInput::Chat {
                    messages,
                    tools,
                    add_generation_prompt,
                    thinking,
                    tool_choice,
                    response_format,
                } => (|| -> Result<EncodedPrompt, GatewayError> {
                    let prepared_images = if raw_images.is_empty() {
                        Vec::new()
                    } else {
                        let vision_cfg = text_assets.vision.as_ref().ok_or_else(|| {
                            GatewayError::InvalidRequest(format!(
                                "model '{}' does not support multimodal image inputs",
                                text_assets.model_type
                            ))
                        })?;
                        // Parallelize base64/image decoding + NaViT resize + patchify across the CPU pool.
                        pool.install(|| {
                            raw_images
                                .par_iter()
                                .map(|raw| {
                                    if cancel_job.is_cancelled() {
                                        return Err(GatewayError::Cancelled);
                                    }
                                    let bytes = decode_raw_image(raw, max_image_bytes)?;
                                    preprocess_kimi_k3_image(&bytes, vision_cfg)
                                        .map_err(|e| GatewayError::InvalidRequest(e.to_string()))
                                })
                                .collect::<Result<Vec<_>, _>>()
                        })?
                    };

                    let tmpl_msgs = build_template_messages(messages, &prepared_images);
                    let mapped_tc = map_tool_choice(tool_choice);
                    let mapped_rf = map_response_format(response_format);
                    let structural_tag = text_assets.compile_structural_tag(
                        &tools,
                        mapped_tc.as_ref(),
                        mapped_rf.as_ref(),
                        thinking,
                    );
                    let opts = RenderOptions {
                        tools,
                        add_generation_prompt,
                        thinking: thinking.unwrap_or(text_assets.thinking_enabled),
                        tool_choice: mapped_tc,
                        response_format: mapped_rf,
                    };
                    let (token_ids, mm_encoded) = text_assets
                        .encode_chat_with_options(&tmpl_msgs, opts, &prepared_images)
                        .map_err(|e| GatewayError::InvalidRequest(e.to_string()))?;

                    let multimodal_items = mm_encoded
                        .into_iter()
                        .map(|item| InferMultimodalItem {
                            mm_hash: item.mm_hash,
                            offset: item.offset as u64,
                            length: item.length as u64,
                            payload: item.payload,
                        })
                        .collect();

                    Ok(EncodedPrompt {
                        token_ids: Arc::new(token_ids),
                        multimodal_items,
                        structural_tag,
                    })
                })(),
            };
            let _ = tx.send(result);
        });

        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(GatewayError::Cancelled),
            res = rx => res.map_err(|_| GatewayError::Internal("text CPU worker dropped result".into()))?,
        }
    }
}
