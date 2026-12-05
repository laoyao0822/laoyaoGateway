use std::sync::Arc;

use crate::tokenizer::TokenizerBackend;
use crate::TextError;

/// Streaming incremental detokenizer that safely holds back incomplete multi-byte
/// UTF-8 sequences and preserves token-boundary spaces across chunks.
pub struct IncrementalDetokenizer {
    tokenizer: Arc<dyn TokenizerBackend>,
    skip_special_tokens: bool,
    mode: DetokenizerMode,
}

enum DetokenizerMode {
    /// Byte-exact mode (Tiktoken / ByteMock): O(1) per step with exact UTF-8 framing.
    ByteBuffer { pending: Vec<u8> },
    /// Sliding prefix-diff mode for HF tokenizers where adjacent tokens affect spacing.
    SlidingWindow {
        all_tokens: Vec<i32>,
        prefix_offset: usize,
        read_offset: usize,
    },
}

impl IncrementalDetokenizer {
    pub fn new_byte_exact(tokenizer: Arc<dyn TokenizerBackend>, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            skip_special_tokens,
            mode: DetokenizerMode::ByteBuffer { pending: Vec::new() },
        }
    }

    pub fn new_sliding_window(tokenizer: Arc<dyn TokenizerBackend>, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            skip_special_tokens,
            mode: DetokenizerMode::SlidingWindow {
                all_tokens: Vec::new(),
                prefix_offset: 0,
                read_offset: 0,
            },
        }
    }

    fn decode_window_diff(
        tokenizer: &dyn TokenizerBackend,
        skip_special: bool,
        all_tokens: &[i32],
        prefix_offset: usize,
        read_offset: usize,
        hold_replacement: bool,
    ) -> Result<Option<String>, TextError> {
        let prefix = tokenizer.decode(&all_tokens[prefix_offset..read_offset], skip_special)?;
        let full = tokenizer.decode(&all_tokens[prefix_offset..], skip_special)?;
        if hold_replacement && (full.len() <= prefix.len() || full.ends_with('\u{FFFD}')) {
            return Ok(None);
        }
        Ok(Some(full.strip_prefix(&prefix).unwrap_or(&full).to_string()))
    }

    pub fn push_tokens(&mut self, new_tokens: &[i32]) -> Result<String, TextError> {
        if new_tokens.is_empty() {
            return Ok(String::new());
        }
        match &mut self.mode {
            DetokenizerMode::ByteBuffer { pending } => {
                pending.extend_from_slice(&self.tokenizer.decode_bytes(new_tokens, self.skip_special_tokens)?);
                Ok(drain_valid_utf8(pending, false))
            }
            DetokenizerMode::SlidingWindow { all_tokens, prefix_offset, read_offset } => {
                all_tokens.extend_from_slice(new_tokens);
                if let Some(delta) = Self::decode_window_diff(
                    self.tokenizer.as_ref(),
                    self.skip_special_tokens,
                    all_tokens,
                    *prefix_offset,
                    *read_offset,
                    true,
                )? {
                    *prefix_offset = *read_offset;
                    *read_offset = all_tokens.len();
                    Ok(delta)
                } else {
                    Ok(String::new())
                }
            }
        }
    }

    /// Flush any remaining held-back bytes/tokens at end of generation.
    pub fn flush(&mut self) -> Result<String, TextError> {
        match &mut self.mode {
            DetokenizerMode::ByteBuffer { pending } => Ok(drain_valid_utf8(pending, true)),
            DetokenizerMode::SlidingWindow { all_tokens, prefix_offset, read_offset } => {
                if *read_offset >= all_tokens.len() {
                    return Ok(String::new());
                }
                let delta = Self::decode_window_diff(
                    self.tokenizer.as_ref(),
                    self.skip_special_tokens,
                    all_tokens,
                    *prefix_offset,
                    *read_offset,
                    false,
                )?
                .unwrap_or_default();
                *prefix_offset = all_tokens.len();
                *read_offset = all_tokens.len();
                Ok(delta)
            }
        }
    }
}

fn drain_valid_utf8(pending: &mut Vec<u8>, flush_incomplete: bool) -> String {
    let mut out = String::new();
    let mut cursor = 0;

    while cursor < pending.len() {
        match std::str::from_utf8(&pending[cursor..]) {
            Ok(valid) => {
                out.push_str(valid);
                cursor = pending.len();
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    out.push_str(
                        std::str::from_utf8(&pending[cursor..cursor + valid_len])
                            .expect("valid_up_to guarantees valid utf-8"),
                    );
                    cursor += valid_len;
                }
                match err.error_len() {
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        cursor += bad_len;
                    }
                    None => {
                        if flush_incomplete {
                            out.push('\u{FFFD}');
                            cursor = pending.len();
                        }
                        break;
                    }
                }
            }
        }
    }

    if cursor > 0 {
        pending.drain(..cursor);
    }
    out
}
