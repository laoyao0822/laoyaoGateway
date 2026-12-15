use std::sync::Arc;

use laoyao_text::{ModelTextAssets, TemplateMessage};
use tokio::sync::{oneshot, Semaphore};

use crate::control::ModelAssets;
use crate::protocol::internal::{GatewayError, RequestInput, TokenId};

#[derive(Debug, Clone)]
pub struct TextRunnerConfig {
    pub num_threads: usize,
    pub max_queue_depth: usize,
}

impl Default for TextRunnerConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            num_threads: (cores / 2).max(2),
            max_queue_depth: 256,
        }
    }
}

/// Bridges async Tokio I/O tasks to a dedicated bounded CPU thread pool for
/// chat template rendering and tokenization so long prompts never stall I/O.
pub struct TextRunner {
    pool: Arc<rayon::ThreadPool>,
    queue_limit: Arc<Semaphore>,
}

impl TextRunner {
    pub fn new(config: TextRunnerConfig) -> Result<Self, GatewayError> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.num_threads.max(1))
            .thread_name(|idx| format!("laoyao-text-cpu-{idx}"))
            .build()
            .map_err(|e| GatewayError::Internal(format!("failed to create CPU pool: {e}")))?;
        Ok(Self {
            pool: Arc::new(pool),
            queue_limit: Arc::new(Semaphore::new(config.max_queue_depth.max(1))),
        })
    }

    pub async fn encode_input(
        &self,
        assets: Arc<ModelAssets>,
        input: RequestInput,
    ) -> Result<Arc<Vec<TokenId>>, GatewayError> {
        let _queue_permit = self
            .queue_limit
            .clone()
            .try_acquire_owned()
            .map_err(|_| GatewayError::RateLimited("text encoding queue is full".into()))?;

        let text_assets: Arc<ModelTextAssets> = assets.text.clone();
        let max_ctx = assets.max_context_tokens();
        let (tx, rx) = oneshot::channel();

        self.pool.spawn(move || {
            let result = match input {
                RequestInput::Prompt(prompt) => text_assets
                    .tokenizer
                    .encode(&prompt, false)
                    .map_err(|e| GatewayError::InvalidRequest(e.to_string())),
                RequestInput::Chat {
                    messages,
                    tools,
                    add_generation_prompt,
                    thinking,
                } => {
                    let tmpl_msgs: Vec<TemplateMessage> = messages
                        .into_iter()
                        .map(|m| TemplateMessage {
                            role: m.role,
                            content: m.content,
                            reasoning_content: m.reasoning_content,
                            name: m.name,
                            tool_call_id: m.tool_call_id,
                            tool_calls: m.tool_calls,
                        })
                        .collect();
                    text_assets
                        .encode_chat(&tmpl_msgs, tools, add_generation_prompt, thinking)
                        .map_err(|e| GatewayError::InvalidRequest(e.to_string()))
                }
            };
            let _ = tx.send(result);
        });

        let token_ids = rx
            .await
            .map_err(|_| GatewayError::Internal("text CPU worker dropped result".into()))??;

        if max_ctx > 0 && token_ids.len() > max_ctx {
            return Err(GatewayError::InvalidRequest(format!(
                "prompt length {} exceeds model max context {}",
                token_ids.len(),
                max_ctx
            )));
        }

        Ok(Arc::new(token_ids))
    }
}
