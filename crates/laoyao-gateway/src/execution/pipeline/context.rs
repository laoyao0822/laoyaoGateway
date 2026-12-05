use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use crate::control::ModelAssets;
use crate::protocol::internal::{generate_request_id, ModelVariant, TokenId};

/// Per-request mutable execution state held exclusively by one `Pipeline` task.
pub struct RequestContext {
    pub node_id: String,
    pub request_id: String,
    pub logical_model: String,
    pub variant: ModelVariant,
    pub assets: Arc<ModelAssets>,
    pub prompt_token_ids: Arc<Vec<TokenId>>,
    pub emitted_token_ids: Vec<TokenId>,
    pub first_token_sent: bool,
    pub saw_tool_call: bool,
    pub cancel_token: CancellationToken,
}

impl RequestContext {
    pub fn new(
        node_id: String,
        logical_model: String,
        variant: ModelVariant,
        assets: Arc<ModelAssets>,
        prompt_token_ids: Arc<Vec<TokenId>>,
        cancel_token: CancellationToken,
    ) -> Self {
        let request_id = generate_request_id(&node_id);
        Self {
            node_id,
            request_id,
            logical_model,
            variant,
            assets,
            prompt_token_ids,
            emitted_token_ids: Vec::new(),
            first_token_sent: false,
            saw_tool_call: false,
            cancel_token,
        }
    }

    /// Generate a fresh `request_id` before retrying on another backend instance so we
    /// never collide with `ALREADY_EXISTS` on a slow-draining previous instance.
    pub fn rotate_request_id(&mut self) {
        self.request_id = generate_request_id(&self.node_id);
        self.emitted_token_ids.clear();
        self.saw_tool_call = false;
    }

    pub fn prompt_len(&self) -> usize {
        self.prompt_token_ids.len()
    }
}
