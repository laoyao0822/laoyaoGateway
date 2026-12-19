use std::sync::Arc;
use std::time::Instant;

use tokio_util::sync::CancellationToken;

use crate::control::ModelAssets;
use crate::execution::transport::InferMultimodalItem;
use crate::protocol::internal::{
    generate_request_id, CacheTtlTier, CacheUsage, ModelVariant, ResponseHeaderMeta, TokenId,
    TokenLogprobEntry,
};
use crate::state::MultimodalSpanRef;

/// Per-request mutable execution state held exclusively by one `Pipeline` task.
pub struct RequestContext {
    pub node_id: String,
    pub request_id: String,
    pub logical_model: String,
    pub variant: ModelVariant,
    pub assets: Arc<ModelAssets>,
    pub prompt_token_ids: Arc<Vec<TokenId>>,
    pub multimodal_items: Vec<InferMultimodalItem>,
    pub mm_spans: Vec<MultimodalSpanRef>,
    pub structural_tag: Option<String>,
    pub emitted_token_ids: Vec<TokenId>,
    pub pending_logprobs: Vec<TokenLogprobEntry>,
    pub cache_usage: Option<CacheUsage>,
    pub first_token_sent: bool,
    pub started_at: Instant,
    pub first_token_at: Option<Instant>,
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
        multimodal_items: Vec<InferMultimodalItem>,
        structural_tag: Option<String>,
        cancel_token: CancellationToken,
    ) -> Self {
        let request_id = generate_request_id(&node_id);
        let mm_spans = multimodal_items
            .iter()
            .map(|m| MultimodalSpanRef {
                offset: m.offset as usize,
                length: m.length as usize,
                mm_hash: m.mm_hash,
            })
            .collect();
        Self {
            node_id,
            request_id,
            logical_model,
            variant,
            assets,
            prompt_token_ids,
            multimodal_items,
            mm_spans,
            structural_tag,
            emitted_token_ids: Vec::new(),
            pending_logprobs: Vec::new(),
            cache_usage: None,
            first_token_sent: false,
            started_at: Instant::now(),
            first_token_at: None,
            saw_tool_call: false,
            cancel_token,
        }
    }

    /// Generate a fresh `request_id` before retrying on another backend instance so we
    /// never collide with `ALREADY_EXISTS` on a slow-draining previous instance.
    pub fn rotate_request_id(&mut self) {
        self.request_id = generate_request_id(&self.node_id);
        self.emitted_token_ids.clear();
        self.pending_logprobs.clear();
        self.cache_usage = None;
        self.first_token_at = None;
        self.saw_tool_call = false;
    }

    pub fn record_cache_usage(&mut self, incoming: CacheUsage, requested_tier: CacheTtlTier) {
        let effective_tier = incoming.cache_ttl_tier.resolve_effective(requested_tier);
        self.cache_usage = Some(CacheUsage {
            cached_tokens: incoming.cached_tokens,
            cache_write_tokens: incoming.cache_write_tokens,
            cache_ttl_tier: effective_tier,
        });
    }

    pub fn effective_cache_usage(&self, requested_tier: CacheTtlTier) -> CacheUsage {
        self.cache_usage.unwrap_or(CacheUsage {
            cached_tokens: 0,
            cache_write_tokens: 0,
            cache_ttl_tier: CacheTtlTier::Unspecified.resolve_effective(requested_tier),
        })
    }

    pub fn response_header_meta(&self, requested_tier: CacheTtlTier) -> ResponseHeaderMeta {
        let cu = self.effective_cache_usage(requested_tier);
        ResponseHeaderMeta {
            cache_ttl_tier: cu.cache_ttl_tier,
            cache_write_tokens: cu.cache_write_tokens,
        }
    }

    pub fn prompt_len(&self) -> usize {
        self.prompt_token_ids.len()
    }
}
