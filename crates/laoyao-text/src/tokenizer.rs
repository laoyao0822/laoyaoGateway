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

    /// Total vocabulary size (including added/special tokens) when known, used to validate
    /// user-supplied `stop_token_ids` before dispatching to the inference engine.
    fn vocab_size(&self) -> Option<usize> {
        None
    }
}

/// Tiktoken BPE tokenizer backend (supports Kimi K2 / K3 / K3.1 Pro `tiktoken.model`).
pub struct TiktokenBackend {
    bpe: CoreBPE,
    /// Token IDs marked `special: true` in `tokenizer_config.json` (skipped when `skip_special_tokens=true`).
    skip_special_ids: FxHashSet<u32>,
    /// Mapping from special token id -> bytes for fast exact decoding.
    special_id_bytes: HashMap<u32, Vec<u8>>,
    vocab_size: usize,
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

        let max_id = special_id_bytes
            .keys()
            .copied()
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(0)
            .max(num_base_tokens as usize + num_reserved_special_tokens);

        let bpe = CoreBPE::new(encoder, special_tokens, pat_str)
            .map_err(|e| TextError::Tokenizer(format!("failed to build CoreBPE: {e}")))?;

        Ok(Self {
            bpe,
            skip_special_ids,
            special_id_bytes,
            vocab_size: max_id,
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

    fn vocab_size(&self) -> Option<usize> {
        Some(self.vocab_size)
    }
}

const GPT2_CHAR_TO_BYTE: [Option<u8>; 324] = build_gpt2_char_to_byte();

const fn build_gpt2_char_to_byte() -> [Option<u8>; 324] {
    let mut table = [None; 324];
    let mut next_cp = 256usize;
    let mut b = 0usize;
    while b < 256 {
        let direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if direct {
            table[b] = Some(b as u8);
        } else {
            table[next_cp] = Some(b as u8);
            next_cp += 1;
        }
        b += 1;
    }
    table
}

fn decoder_flags(decoder: Option<&tokenizers::DecoderWrapper>) -> (bool, bool) {
    use tokenizers::DecoderWrapper;
    match decoder {
        None => (false, false),
        Some(DecoderWrapper::ByteLevel(_)) => (true, false),
        Some(DecoderWrapper::ByteFallback(_)) => (false, true),
        Some(DecoderWrapper::Sequence(seq)) => seq.get_decoders().iter().fold(
            (false, false),
            |(bl, bf), child| {
                let (c_bl, c_bf) = decoder_flags(Some(child));
                (bl || c_bl, bf || c_bf)
            },
        ),
        Some(_) => (false, false),
    }
}

/// HuggingFace `tokenizer.json` backend (Qwen, DeepSeek, Llama, Mistral, etc.).
pub struct HfTokenizerBackend {
    /// Recognizes special tokens in control segments (`encode_special_tokens = false`).
    with_specials: tokenizers::Tokenizer,
    /// Encodes literal special-token strings as ordinary BPE text (`encode_special_tokens = true`).
    ordinary: tokenizers::Tokenizer,
    added_ids: FxHashSet<u32>,
    special_ids: FxHashSet<u32>,
    uses_byte_level: bool,
    uses_byte_fallback: bool,
}

impl HfTokenizerBackend {
    pub fn from_file(path: &Path) -> Result<Self, TextError> {
        let with_specials = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| TextError::Tokenizer(format!("failed to load {}: {e}", path.display())))?;
        Ok(Self::from_tokenizer(with_specials))
    }

    pub fn from_tokenizer(mut with_specials: tokenizers::Tokenizer) -> Self {
        with_specials.set_encode_special_tokens(false);
        let mut ordinary = with_specials.clone();
        ordinary.set_encode_special_tokens(true);

        let mut added_ids = FxHashSet::default();
        let mut special_ids = FxHashSet::default();
        for (id, tok) in with_specials.get_added_tokens_decoder() {
            added_ids.insert(id);
            if tok.special {
                special_ids.insert(id);
            }
        }
        let (uses_byte_level, uses_byte_fallback) = decoder_flags(with_specials.get_decoder());

        Self {
            with_specials,
            ordinary,
            added_ids,
            special_ids,
            uses_byte_level,
            uses_byte_fallback,
        }
    }

    fn decode_single_raw_bytes(&self, uid: u32, skip_special_tokens: bool) -> Option<Vec<u8>> {
        if skip_special_tokens && self.special_ids.contains(&uid) {
            return Some(Vec::new());
        }
        let tok = self.with_specials.id_to_token(uid)?;
        if self.added_ids.contains(&uid) {
            return Some(tok.into_bytes());
        }
        if self.uses_byte_level {
            let mut out = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                let byte = GPT2_CHAR_TO_BYTE.get(ch as usize).copied().flatten()?;
                out.push(byte);
            }
            return Some(out);
        }
        if self.uses_byte_fallback
            && tok.len() == 6
            && tok.starts_with("<0x")
            && tok.ends_with('>')
        {
            if let Ok(byte) = u8::from_str_radix(&tok[3..5], 16) {
                return Some(vec![byte]);
            }
        }
        None
    }
}

impl TokenizerBackend for HfTokenizerBackend {
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, TextError> {
        let tok = if allow_special {
            &self.with_specials
        } else {
            &self.ordinary
        };
        // Always disable post-processor `add_special_tokens` (BOS/EOS are owned by templates);
        // `allow_special` strictly controls whether special tokens inside `text` are split.
        let enc = tok
            .encode(text, false)
            .map_err(|e| TextError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    fn decode(&self, token_ids: &[i32], skip_special_tokens: bool) -> Result<String, TextError> {
        let ids: Vec<u32> = token_ids
            .iter()
            .filter(|&&id| id >= 0)
            .map(|&id| id as u32)
            .collect();
        self.with_specials
            .decode(&ids, skip_special_tokens)
            .map_err(|e| TextError::Tokenizer(e.to_string()))
    }

    fn decode_bytes(
        &self,
        token_ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<Vec<u8>, TextError> {
        if token_ids.len() == 1 && token_ids[0] >= 0 {
            if let Some(bytes) =
                self.decode_single_raw_bytes(token_ids[0] as u32, skip_special_tokens)
            {
                return Ok(bytes);
            }
        }
        Ok(self.decode(token_ids, skip_special_tokens)?.into_bytes())
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.with_specials.get_vocab_size(true))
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
