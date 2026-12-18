use std::collections::HashMap;
use std::fs;
use std::path::Path;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use rustc_hash::{FxHashMap, FxHashSet};
use tiktoken_rs::CoreBPE;

use crate::model_config::AddedTokenInfo;
use crate::TextError;

/// Exact Kimi K3.1 Pro regex pattern from `tokenization_kimi.py`.
pub const KIMI_TIKTOKEN_PAT_STR: &str = concat!(
    r"[\p{Han}]+|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|",
    r"\s+(?!\S)|",
    r"\s+",
);

/// Segment emitted by a chat template, explicitly separating structural control markers,
/// user/tool text (immune to special-token injection), and multimodal pad spans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeSegment {
    Text(String),
    Control(String),
    MediaSpan { image_index: usize },
}

impl EncodeSegment {
    pub fn control(text: impl Into<String>) -> Self {
        Self::Control(text.into())
    }

    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    pub fn media_span(image_index: usize) -> Self {
        Self::MediaSpan { image_index }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) | Self::Control(s) => Some(s.as_str()),
            Self::MediaSpan { .. } => None,
        }
    }
}

pub trait TokenizerBackend: Send + Sync {
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, TextError>;

    fn encode_segments(&self, segments: &[EncodeSegment]) -> Result<Vec<i32>, TextError> {
        let (ids, _) = self.encode_segments_with_media(segments, &[], 0)?;
        Ok(ids)
    }

    /// Encode segments while expanding `EncodeSegment::MediaSpan { image_index }` into
    /// `media_pad_counts[image_index]` copies of `media_placeholder_token_id`, returning
    /// `(token_ids, spans)` where each span is `(image_index, offset, length)`.
    fn encode_segments_with_media(
        &self,
        segments: &[EncodeSegment],
        media_pad_counts: &[usize],
        media_placeholder_token_id: i32,
    ) -> Result<(Vec<i32>, Vec<(usize, usize, usize)>), TextError> {
        let mut out = Vec::new();
        let mut spans = Vec::with_capacity(media_pad_counts.len());
        for seg in segments {
            match seg {
                EncodeSegment::Text(s) if !s.is_empty() => out.extend(self.encode(s, false)?),
                EncodeSegment::Control(s) if !s.is_empty() => out.extend(self.encode(s, true)?),
                EncodeSegment::MediaSpan { image_index } => {
                    let &count = media_pad_counts.get(*image_index).ok_or_else(|| {
                        TextError::Template(format!(
                            "media span references out-of-range image index {image_index}"
                        ))
                    })?;
                    let offset = out.len();
                    out.resize(offset + count, media_placeholder_token_id);
                    spans.push((*image_index, offset, count));
                }
                _ => {}
            }
        }
        if spans.len() != media_pad_counts.len() {
            return Err(TextError::Template(format!(
                "rendered template consumed {} images, expected {}",
                spans.len(),
                media_pad_counts.len()
            )));
        }
        Ok((out, spans))
    }

    fn decode(&self, token_ids: &[i32], skip_special_tokens: bool) -> Result<String, TextError>;

    fn decode_bytes(
        &self,
        token_ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<Vec<u8>, TextError> {
        Ok(self.decode(token_ids, skip_special_tokens)?.into_bytes())
    }
}

/// Tiktoken BPE tokenizer backend (supports Kimi K2 / K3 / K3.1 Pro `tiktoken.model`).
pub struct TiktokenBackend {
    bpe: CoreBPE,
    /// Token IDs marked `special: true` in `tokenizer_config.json` (skipped when `skip_special_tokens=true`).
    skip_special_ids: FxHashSet<u32>,
    /// Mapping from special token id -> bytes for fast exact decoding.
    special_id_bytes: HashMap<u32, Vec<u8>>,
}

impl TiktokenBackend {
    pub fn from_file(
        vocab_file: &Path,
        added_tokens: &HashMap<i32, AddedTokenInfo>,
        pat_str: &str,
        num_reserved_special_tokens: usize,
    ) -> Result<Self, TextError> {
        let raw = fs::read_to_string(vocab_file).map_err(|e| {
            TextError::Tokenizer(format!("failed to read {}: {e}", vocab_file.display()))
        })?;

        let mut encoder: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        for (line_no, line) in raw.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                TextError::Tokenizer(format!("malformed tiktoken line {}", line_no + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                TextError::Tokenizer(format!("missing rank at tiktoken line {}", line_no + 1))
            })?;
            let token_bytes = BASE64_STANDARD.decode(b64).map_err(|e| {
                TextError::Tokenizer(format!("invalid base64 at line {}: {e}", line_no + 1))
            })?;
            let rank: u32 = rank_str.parse().map_err(|e| {
                TextError::Tokenizer(format!("invalid rank at line {}: {e}", line_no + 1))
            })?;
            encoder.insert(token_bytes, rank);
        }

        let num_base_tokens = encoder.len() as u32;
        let mut special_tokens: FxHashMap<String, u32> = FxHashMap::default();
        let mut skip_special_ids = FxHashSet::default();
        let mut special_id_bytes = HashMap::new();

        let mut register = |id: u32, content: String, is_special: bool| {
            if special_id_bytes.contains_key(&id) {
                return;
            }
            special_id_bytes.insert(id, content.as_bytes().to_vec());
            if is_special {
                skip_special_ids.insert(id);
            }
            special_tokens.insert(content, id);
        };

        for i in num_base_tokens..(num_base_tokens + num_reserved_special_tokens as u32) {
            match added_tokens.get(&(i as i32)) {
                Some(info) => register(i, info.content.clone(), info.special),
                None => register(i, format!("<|reserved_token_{i}|>"), true),
            }
        }
        for info in added_tokens.values() {
            register(info.id as u32, info.content.clone(), info.special);
        }

        let bpe = CoreBPE::new(encoder, special_tokens, pat_str)
            .map_err(|e| TextError::Tokenizer(format!("failed to build CoreBPE: {e}")))?;

        Ok(Self {
            bpe,
            skip_special_ids,
            special_id_bytes,
        })
    }
}

impl TokenizerBackend for TiktokenBackend {
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, TextError> {
        let ranks = if allow_special {
            self.bpe.encode_with_special_tokens(text)
        } else {
            self.bpe.encode_ordinary(text)
        };
        Ok(ranks.into_iter().map(|r| r as i32).collect())
    }

    fn decode_bytes(
        &self,
        token_ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<Vec<u8>, TextError> {
        let mut bytes = Vec::new();
        let mut ordinary_run: Vec<u32> = Vec::new();
        let flush = |run: &mut Vec<u32>, out: &mut Vec<u8>| {
            if !run.is_empty() {
                out.extend(self.bpe._decode_native_and_split(std::mem::take(run)).into_iter().flatten());
            }
        };

        for &id in token_ids {
            if id < 0 {
                continue;
            }
            let uid = id as u32;
            if let Some(sp_bytes) = self.special_id_bytes.get(&uid) {
                flush(&mut ordinary_run, &mut bytes);
                if !(skip_special_tokens && self.skip_special_ids.contains(&uid)) {
                    bytes.extend_from_slice(sp_bytes);
                }
            } else {
                ordinary_run.push(uid);
            }
        }
        flush(&mut ordinary_run, &mut bytes);
        Ok(bytes)
    }

    fn decode(&self, token_ids: &[i32], skip_special_tokens: bool) -> Result<String, TextError> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(token_ids, skip_special_tokens)?).into_owned())
    }
}

/// HuggingFace `tokenizer.json` backend (Qwen, DeepSeek, Llama, Mistral, etc.).
pub struct HfTokenizerBackend {
    inner: tokenizers::Tokenizer,
}

impl HfTokenizerBackend {
    pub fn from_file(path: &Path) -> Result<Self, TextError> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| TextError::Tokenizer(format!("failed to load {}: {e}", path.display())))?;
        Ok(Self { inner })
    }
}

impl TokenizerBackend for HfTokenizerBackend {
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, TextError> {
        let enc = self
            .inner
            .encode(text, allow_special)
            .map_err(|e| TextError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    fn decode(&self, token_ids: &[i32], skip_special_tokens: bool) -> Result<String, TextError> {
        let ids: Vec<u32> = token_ids
            .iter()
            .filter(|&&id| id >= 0)
            .map(|&id| id as u32)
            .collect();
        self.inner
            .decode(&ids, skip_special_tokens)
            .map_err(|e| TextError::Tokenizer(e.to_string()))
    }
}

/// Deterministic byte-level mock tokenizer for unit tests across the workspace.
#[derive(Debug, Clone, Default)]
pub struct ByteMockTokenizer {
    specials: HashMap<i32, String>,
}

impl ByteMockTokenizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_special(mut self, id: i32, content: impl Into<String>) -> Self {
        self.specials.insert(id, content.into());
        self
    }
}

impl TokenizerBackend for ByteMockTokenizer {
    fn encode(&self, text: &str, _allow_special: bool) -> Result<Vec<i32>, TextError> {
        Ok(text.as_bytes().iter().map(|&b| b as i32).collect())
    }

    fn decode_bytes(
        &self,
        token_ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<Vec<u8>, TextError> {
        let mut out = Vec::with_capacity(token_ids.len());
        for &id in token_ids {
            if let Some(sp) = self.specials.get(&id) {
                if !skip_special_tokens {
                    out.extend_from_slice(sp.as_bytes());
                }
            } else if (0..=255).contains(&id) {
                out.push(id as u8);
            }
        }
        Ok(out)
    }

    fn decode(&self, token_ids: &[i32], skip_special_tokens: bool) -> Result<String, TextError> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(token_ids, skip_special_tokens)?).into_owned())
    }
}
