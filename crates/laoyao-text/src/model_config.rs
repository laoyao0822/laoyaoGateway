use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::de::{DeserializeOwned, IgnoredAny};
use serde::Deserialize;

use crate::vision::VisionConfig;
use crate::{ParserKind, TextError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    HuggingFaceJson,
    Tiktoken,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateKind {
    KimiK3Xtml,
    Jinja,
    Plain,
}

#[derive(Debug, Clone)]
pub struct AddedTokenInfo {
    pub id: i32,
    pub content: String,
    pub special: bool,
}

/// Optional explicit overrides supplied by gateway/cluster config on top of model dir files.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Deserialize, serde::Serialize)]
pub struct ModelLoadOverrides {
    pub parser_kind: Option<ParserKind>,
    pub chat_template: Option<String>,
    pub eos_token_ids: Option<Vec<i32>>,
    pub max_context_tokens: Option<usize>,
    pub thinking_enabled: Option<bool>,
    pub tiktoken_pat_str: Option<String>,
    pub tiktoken_reserved_special_tokens: Option<usize>,
}

/// Config parsed automatically from a HuggingFace-style model directory.
#[derive(Debug, Clone)]
pub struct ParsedModelConfig {
    pub model_type: String,
    pub tokenizer_kind: TokenizerKind,
    pub tokenizer_file: PathBuf,
    pub template_kind: TemplateKind,
    pub jinja_template: Option<String>,
    pub parser_kind: ParserKind,
    pub eos_token_ids: Vec<i32>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub max_context_tokens: usize,
    pub added_tokens: HashMap<i32, AddedTokenInfo>,
    pub thinking_enabled: bool,
    pub tiktoken_pat_str: Option<String>,
    pub tiktoken_reserved_special_tokens: usize,
    pub vision: Option<VisionConfig>,
}

#[derive(Deserialize, Default)]
struct RawConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    eos_token_id: Option<IntOrVec>,
    max_position_embeddings: Option<usize>,
    max_length: Option<usize>,
    media_placeholder_token_id: Option<i32>,
    vision_config: Option<RawVisionConfig>,
    text_config: Option<Box<RawConfig>>,
}

#[derive(Deserialize, Default)]
struct RawVisionConfig {
    patch_size: Option<u32>,
    merge_kernel_size: Option<IntOrPair>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IntOrPair {
    One(u32),
    Pair(Vec<u32>),
}

impl IntOrPair {
    fn first(&self) -> Option<u32> {
        match self {
            Self::One(v) => Some(*v),
            Self::Pair(vs) => vs.first().copied(),
        }
    }
}

#[derive(Deserialize, Default)]
struct RawPreprocessorConfig {
    media_proc_cfg: Option<VisionConfig>,
}

#[derive(Deserialize, Default)]
struct RawTokenizerConfig {
    tokenizer_class: Option<String>,
    chat_template: Option<serde_json::Value>,
    bos_token: Option<TokenField>,
    eos_token: Option<TokenField>,
    added_tokens_decoder: Option<HashMap<String, RawAddedToken>>,
}

#[derive(Deserialize, Default)]
struct RawAddedToken {
    content: Option<String>,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IntOrVec {
    One(i32),
    Many(Vec<i32>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TokenField {
    Str(String),
    Obj { content: Option<String> },
    Other(IgnoredAny),
}

impl TokenField {
    fn into_string(self) -> Option<String> {
        match self {
            Self::Str(s) => Some(s),
            Self::Obj { content } => content,
            Self::Other(_) => None,
        }
    }
}

fn read_json_or_default<T: DeserializeOwned + Default>(path: &Path) -> Result<T, TextError> {
    if !path.exists() {
        return Ok(T::default());
    }
    let content = fs::read_to_string(path)
        .map_err(|e| TextError::Config(format!("failed to read {}: {e}", path.display())))?;
    serde_json::from_str(&content)
        .map_err(|e| TextError::Config(format!("invalid json in {}: {e}", path.display())))
}

impl ParsedModelConfig {
    pub fn from_dir(dir: impl AsRef<Path>, overrides: &ModelLoadOverrides) -> Result<Self, TextError> {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Err(TextError::Config(format!("model directory does not exist: {}", dir.display())));
        }

        let cfg: RawConfig = read_json_or_default(&dir.join("config.json"))?;
        let gen_cfg: RawConfig = read_json_or_default(&dir.join("generation_config.json"))?;
        let tok_cfg: RawTokenizerConfig = read_json_or_default(&dir.join("tokenizer_config.json"))?;
        let preproc_cfg: RawPreprocessorConfig =
            read_json_or_default(&dir.join("preprocessor_config.json"))?;
        let text_cfg = cfg.text_config.as_deref();

        let model_type = cfg
            .model_type
            .as_deref()
            .or_else(|| text_cfg.and_then(|t| t.model_type.as_deref()))
            .unwrap_or("unknown")
            .to_lowercase();

        let arch_matches = |needles: &[&str]| {
            [Some(&cfg), text_cfg]
                .into_iter()
                .flatten()
                .flat_map(|c| c.architectures.iter().flatten())
                .any(|a| {
                    let low = a.to_lowercase();
                    needles.iter().any(|n| low.contains(n))
                })
        };

        let eos_token_ids = overrides.eos_token_ids.clone().unwrap_or_else(|| {
            let mut ids = Vec::new();
            for src in [Some(&gen_cfg), Some(&cfg), text_cfg].into_iter().flatten() {
                let slice = match &src.eos_token_id {
                    Some(IntOrVec::One(v)) => std::slice::from_ref(v),
                    Some(IntOrVec::Many(vs)) => vs.as_slice(),
                    None => &[],
                };
                for &id in slice {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
            ids
        });

        let max_context_tokens = overrides
            .max_context_tokens
            .or_else(|| text_cfg.and_then(|t| t.max_position_embeddings))
            .or(cfg.max_position_embeddings)
            .or(gen_cfg.max_length)
            .unwrap_or(32768);

        let added_tokens = tok_cfg
            .added_tokens_decoder
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(k, raw)| {
                let id = k.parse::<i32>().ok()?;
                Some((id, AddedTokenInfo { id, content: raw.content?, special: raw.special }))
            })
            .collect();

        let tok_class = tok_cfg.tokenizer_class.as_deref().unwrap_or("");
        let (tiktoken_path, hf_json_path) = (dir.join("tiktoken.model"), dir.join("tokenizer.json"));
        let (tokenizer_kind, tokenizer_file) =
            if hf_json_path.exists() && !tok_class.to_lowercase().contains("tiktoken") {
                (TokenizerKind::HuggingFaceJson, hf_json_path)
            } else if tiktoken_path.exists() {
                (TokenizerKind::Tiktoken, tiktoken_path)
            } else if hf_json_path.exists() {
                (TokenizerKind::HuggingFaceJson, hf_json_path)
            } else {
                return Err(TextError::Config(format!(
                    "no tokenizer.json or tiktoken.model found in {}",
                    dir.display()
                )));
            };

        let jinja_path = dir.join("chat_template.jinja");
        let file_jinja = jinja_path
            .exists()
            .then(|| {
                fs::read_to_string(&jinja_path).map_err(|e| {
                    TextError::Config(format!("failed to read {}: {e}", jinja_path.display()))
                })
            })
            .transpose()?;
        let cfg_jinja = tok_cfg.chat_template.as_ref().and_then(|v| v.as_str().map(String::from));
        let jinja_template = overrides.chat_template.clone().or(file_jinja).or(cfg_jinja);

        let is_kimi_k3 = model_type.contains("kimi_k3")
            || model_type.contains("kimi_linear")
            || arch_matches(&["kimik3", "kimilinear"]);
        let is_think_tag = model_type.contains("deepseek")
            || model_type.contains("qwen")
            || arch_matches(&["deepseek", "qwen"]);

        let template_kind = if jinja_template.is_some() {
            TemplateKind::Jinja
        } else if is_kimi_k3 {
            TemplateKind::KimiK3Xtml
        } else {
            TemplateKind::Plain
        };
        let parser_kind = overrides.parser_kind.unwrap_or(if is_kimi_k3 {
            ParserKind::KimiK3
        } else if is_think_tag {
            ParserKind::ThinkTag
        } else {
            ParserKind::Plain
        });

        let vision = if preproc_cfg.media_proc_cfg.is_some()
            || cfg.vision_config.is_some()
            || cfg.media_placeholder_token_id.is_some()
        {
            let mut v = preproc_cfg.media_proc_cfg.unwrap_or_default();
            if let Some(ref vc) = cfg.vision_config {
                if let Some(ps) = vc.patch_size {
                    v.patch_size = ps;
                }
                if let Some(mk) = vc.merge_kernel_size.as_ref().and_then(IntOrPair::first) {
                    v.merge_kernel_size = mk;
                }
            }
            if let Some(pid) = cfg.media_placeholder_token_id {
                v.media_placeholder_token_id = pid;
            }
            Some(v)
        } else {
            None
        };

        Ok(Self {
            model_type,
            tokenizer_kind,
            tokenizer_file,
            template_kind,
            jinja_template,
            parser_kind,
            eos_token_ids,
            bos_token: tok_cfg.bos_token.and_then(TokenField::into_string),
            eos_token: tok_cfg.eos_token.and_then(TokenField::into_string),
            max_context_tokens,
            added_tokens,
            thinking_enabled: overrides.thinking_enabled.unwrap_or(is_kimi_k3),
            tiktoken_pat_str: overrides.tiktoken_pat_str.clone(),
            tiktoken_reserved_special_tokens: overrides.tiktoken_reserved_special_tokens.unwrap_or(256),
            vision,
        })
    }
}
