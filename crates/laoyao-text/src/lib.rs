//! Pure CPU text processing kernel for laoyaoGateway:
//! config-driven multi-model asset loading, chat templates, Tiktoken + HF tokenization,
//! incremental UTF-8 detokenization, stop sequence matching, and streaming parsers.

pub mod detokenizer;
pub mod grammar;
pub mod model_config;
pub mod parser;
pub mod stop;
pub mod template;
pub mod tokenizer;
pub mod vision;

use std::path::Path;
use std::sync::Arc;

use thiserror::Error;

pub use detokenizer::IncrementalDetokenizer;
pub use grammar::compile_structural_tag;
pub use model_config::{ModelLoadOverrides, ParsedModelConfig, TemplateKind, TokenizerKind};
pub use parser::{create_stream_parser, ParsedDelta, ParsedToolCallDelta, ParserKind, StreamParser};
pub use stop::{StopSequenceMatcher, StopStep};
pub use template::{
    ChatTemplateEngine, KimiK3Template, MiniJinjaTemplate, PlainChatTemplate, RenderOptions,
    TemplateContent, TemplateContentPart, TemplateMessage, TemplateResponseFormat,
    TemplateToolChoice,
};
pub use tokenizer::{
    ByteMockTokenizer, EncodeSegment, HfTokenizerBackend, TiktokenBackend, TokenizerBackend,
    KIMI_TIKTOKEN_PAT_STR,
};
pub use vision::{
    navit_resize_image, preprocess_kimi_k3_image, EncodedMultimodalItem, NavitResizeSpec,
    PreparedImage, TransparentBgConfig, VisionConfig,
};

#[derive(Debug, Error)]
pub enum TextError {
    #[error("model config error: {0}")]
    Config(String),
    #[error("template error: {0}")]
    Template(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("vision preprocessing error: {0}")]
    Vision(String),
}

/// Config-driven immutable per-model text & multimodal bundle shared across requests via `Arc`.
pub struct ModelTextAssets {
    pub model_type: String,
    pub tokenizer_kind: TokenizerKind,
    pub tokenizer: Arc<dyn TokenizerBackend>,
    pub template: Arc<dyn ChatTemplateEngine>,
    pub parser_kind: ParserKind,
    pub eos_token_ids: Vec<i32>,
    pub max_context_tokens: usize,
    pub thinking_enabled: bool,
    pub vision: Option<VisionConfig>,
}

impl ModelTextAssets {
    /// Automatically parse `config.json`, `generation_config.json`, `tokenizer_config.json`,
    /// and the model's tokenizer (`tiktoken.model` or `tokenizer.json`) from a model directory.
    pub fn from_dir(
        dir: impl AsRef<Path>,
        overrides: &ModelLoadOverrides,
    ) -> Result<Self, TextError> {
        let cfg = ParsedModelConfig::from_dir(dir, overrides)?;

        let tokenizer: Arc<dyn TokenizerBackend> = match cfg.tokenizer_kind {
            TokenizerKind::Tiktoken => Arc::new(TiktokenBackend::from_file(
                &cfg.tokenizer_file,
                &cfg.added_tokens,
                cfg.tiktoken_pat_str
                    .as_deref()
                    .unwrap_or(KIMI_TIKTOKEN_PAT_STR),
                cfg.tiktoken_reserved_special_tokens,
            )?),
            TokenizerKind::HuggingFaceJson => {
                Arc::new(HfTokenizerBackend::from_file(&cfg.tokenizer_file)?)
            }
        };

        let template: Arc<dyn ChatTemplateEngine> = match cfg.template_kind {
            TemplateKind::KimiK3Xtml => Arc::new(KimiK3Template),
            TemplateKind::Jinja => Arc::new(MiniJinjaTemplate::new(
                cfg.jinja_template.clone().unwrap_or_default(),
                cfg.bos_token.clone(),
                cfg.eos_token.clone(),
            )?),
            TemplateKind::Plain => Arc::new(PlainChatTemplate),
        };

        Ok(Self {
            model_type: cfg.model_type,
            tokenizer_kind: cfg.tokenizer_kind,
            tokenizer,
            template,
            parser_kind: cfg.parser_kind,
            eos_token_ids: cfg.eos_token_ids,
            max_context_tokens: cfg.max_context_tokens,
            thinking_enabled: cfg.thinking_enabled,
            vision: cfg.vision,
        })
    }

    pub fn new_detokenizer(&self, skip_special_tokens: bool) -> IncrementalDetokenizer {
        match self.tokenizer_kind {
            TokenizerKind::Tiktoken => {
                IncrementalDetokenizer::new_byte_exact(self.tokenizer.clone(), skip_special_tokens)
            }
            TokenizerKind::HuggingFaceJson => IncrementalDetokenizer::new_sliding_window(
                self.tokenizer.clone(),
                skip_special_tokens,
            ),
        }
    }

    pub fn new_parser(&self, thinking_override: Option<bool>) -> Box<dyn StreamParser> {
        create_stream_parser(
            self.parser_kind,
            thinking_override.unwrap_or(self.thinking_enabled),
        )
    }

    pub fn encode_chat(
        &self,
        messages: &[TemplateMessage],
        tools: Vec<serde_json::Value>,
        add_generation_prompt: bool,
        thinking_override: Option<bool>,
    ) -> Result<Vec<i32>, TextError> {
        let (ids, _) = self.encode_chat_with_options(
            messages,
            RenderOptions {
                tools,
                add_generation_prompt,
                thinking: thinking_override.unwrap_or(self.thinking_enabled),
                tool_choice: None,
                response_format: None,
            },
            &[],
        )?;
        Ok(ids)
    }

    pub fn compile_structural_tag(
        &self,
        tools: &[serde_json::Value],
        tool_choice: Option<&TemplateToolChoice>,
        response_format: Option<&TemplateResponseFormat>,
        thinking_override: Option<bool>,
    ) -> Option<String> {
        compile_structural_tag(
            self.parser_kind,
            tools,
            tool_choice,
            response_format,
            thinking_override.unwrap_or(self.thinking_enabled),
        )
    }

    pub fn encode_chat_with_options(
        &self,
        messages: &[TemplateMessage],
        opts: RenderOptions,
        prepared_images: &[PreparedImage],
    ) -> Result<(Vec<i32>, Vec<EncodedMultimodalItem>), TextError> {
        let segments = self.template.render_segments(messages, &opts)?;
        if prepared_images.is_empty() {
            let ids = self.tokenizer.encode_segments(&segments)?;
            return Ok((ids, Vec::new()));
        }
        let vision = self.vision.as_ref().ok_or_else(|| {
            TextError::Vision(format!(
                "model '{}' does not support multimodal image inputs",
                self.model_type
            ))
        })?;
        let pad_counts: Vec<usize> = prepared_images.iter().map(|img| img.num_tokens).collect();
        let (token_ids, spans) = self.tokenizer.encode_segments_with_media(
            &segments,
            &pad_counts,
            vision.media_placeholder_token_id,
        )?;
        let mm_items = spans
            .into_iter()
            .map(|(idx, offset, length)| {
                let img = &prepared_images[idx];
                EncodedMultimodalItem {
                    mm_hash: img.mm_hash,
                    offset,
                    length,
                    payload: img.payload.clone(),
                }
            })
            .collect();
        Ok((token_ids, mm_items))
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::parser::kimi_k3::{
        MESSAGE_CLOSE, RESPONSE_CLOSE, RESPONSE_OPEN, THINK_CLOSE, THINK_OPEN, TOOLS_CLOSE,
        TOOLS_OPEN,
    };

    #[test]
    fn incremental_utf8_holds_back_split_chinese_and_emoji() {
        let tok: Arc<dyn TokenizerBackend> = Arc::new(ByteMockTokenizer::new());
        let mut detok = IncrementalDetokenizer::new_byte_exact(tok, true);
        let text = "你好🚀世界";
        let bytes: Vec<i32> = text.as_bytes().iter().map(|&b| b as i32).collect();

        let mut out = String::new();
        for b in bytes {
            let chunk = detok.push_tokens(&[b]).unwrap();
            assert!(!chunk.contains('\u{FFFD}'), "must never leak replacement char");
            out.push_str(&chunk);
        }
        out.push_str(&detok.flush().unwrap());
        assert_eq!(out, text);
    }

    #[test]
    fn stop_sequence_truncates_across_chunk_boundaries() {
        let mut matcher = StopSequenceMatcher::new(vec!["\nUser:".into(), "END".into()]);
        let mut out = String::new();
        let mut hit = false;
        for ch in ["Hello", " wo", "rld\nUs", "er: ignored"] {
            let step = matcher.push(ch);
            out.push_str(&step.emitted);
            if step.hit_stop {
                hit = true;
                break;
            }
        }
        assert!(hit);
        assert_eq!(out, "Hello world");
        assert_eq!(matcher.flush(), "");
    }

    #[test]
    fn kimi_k3_parser_streams_reasoning_content_and_tools_at_every_chunk_size() {
        let full = format!(
            "{THINK_OPEN}deep thought{THINK_CLOSE}\
             {RESPONSE_OPEN}Let me run it.{RESPONSE_CLOSE}\
             {TOOLS_OPEN}\
             <|open|>call tool=\"python\" index=\"1\"<|sep|>\
             <|open|>argument key=\"code\" type=\"string\"<|sep|>print(\"hi\")<|close|>argument<|sep|>\
             <|open|>argument key=\"opts\" type=\"object\"<|sep|>{{\"a\": 1}}<|close|>argument<|sep|>\
             <|close|>call<|sep|>\
             {TOOLS_CLOSE}{MESSAGE_CLOSE}"
        );

        for chunk_size in [1usize, 3, 7, 19, full.len()] {
            let mut parser = create_stream_parser(ParserKind::KimiK3, true);
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_name = None;
            let mut tool_args = String::new();

            let chars: Vec<char> = full.chars().collect();
            for slice in chars.chunks(chunk_size) {
                let s: String = slice.iter().collect();
                for delta in parser.push(&s) {
                    match delta {
                        ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
                        ParsedDelta::Content(c) => content.push_str(&c),
                        ParsedDelta::ToolCall(tc) => {
                            if tc.name.is_some() {
                                tool_name = tc.name;
                            }
                            tool_args.push_str(&tc.arguments_delta);
                        }
                    }
                }
            }
            for delta in parser.finish() {
                match delta {
                    ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
                    ParsedDelta::Content(c) => content.push_str(&c),
                    ParsedDelta::ToolCall(tc) => tool_args.push_str(&tc.arguments_delta),
                }
            }

            assert_eq!(reasoning, "deep thought", "chunk_size={chunk_size}");
            assert_eq!(content, "Let me run it.", "chunk_size={chunk_size}");
            assert_eq!(tool_name.as_deref(), Some("python"));
            let parsed_args: serde_json::Value =
                serde_json::from_str(&tool_args).expect("valid streamed JSON");
            assert_eq!(
                parsed_args,
                json!({"code": "print(\"hi\")", "opts": {"a": 1}})
            );
        }
    }

    #[test]
    fn kimi_k3_parser_handles_skipped_think_and_tools_inside_think() {
        // Skipped think: bare answer closed with RESPONSE_CLOSE
        let mut p1 = create_stream_parser(ParserKind::KimiK3, true);
        let text = format!("The TTL is 20 minutes.{RESPONSE_CLOSE}{MESSAGE_CLOSE}");
        let mut content = String::new();
        for ch in text.chars() {
            for d in p1.push(&ch.to_string()) {
                if let ParsedDelta::Content(c) = d {
                    content.push_str(&c);
                }
            }
        }
        assert_eq!(content, "The TTL is 20 minutes.");

        // Tools channel opened inside think before THINK_CLOSE
        let mut p2 = create_stream_parser(ParserKind::KimiK3, true);
        let text2 = format!(
            "thought{TOOLS_OPEN}<|open|>call tool=\"calc\" index=\"1\"<|sep|>\
             <|open|>argument key=\"x\" type=\"number\"<|sep|>42<|close|>argument<|sep|>\
             <|close|>call<|sep|>{TOOLS_CLOSE}{THINK_CLOSE}{MESSAGE_CLOSE}"
        );
        let mut reasoning = String::new();
        let mut args = String::new();
        let mut name = None;
        for d in p2.push(&text2).into_iter().chain(p2.finish()) {
            match d {
                ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
                ParsedDelta::ToolCall(tc) => {
                    if tc.name.is_some() {
                        name = tc.name;
                    }
                    args.push_str(&tc.arguments_delta);
                }
                ParsedDelta::Content(_) => {}
            }
        }
        assert_eq!(reasoning, "thought");
        assert_eq!(name.as_deref(), Some("calc"));
        assert_eq!(serde_json::from_str::<serde_json::Value>(&args).unwrap(), json!({"x": 42}));
    }

    #[test]
    fn think_tag_parser_handles_think_and_tool_call() {
        let mut p = create_stream_parser(ParserKind::ThinkTag, false);
        let raw = "<think>step1</think>answer<tool_call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>";
        let mut r = String::new();
        let mut c = String::new();
        let mut calls = Vec::new();
        for ch in raw.chars() {
            for d in p.push(&ch.to_string()) {
                match d {
                    ParsedDelta::Reasoning(s) => r.push_str(&s),
                    ParsedDelta::Content(s) => c.push_str(&s),
                    ParsedDelta::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        assert_eq!(r, "step1");
        assert_eq!(c, "answer");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name.as_deref(), Some("get_time"));
    }

    #[test]
    fn minijinja_template_renders_multi_model_jinja() {
        let tmpl = MiniJinjaTemplate::new(
            "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}".into(),
            None,
            None,
        )
        .unwrap();
        let segs = tmpl
            .render_segments(
                &[TemplateMessage {
                    role: "user".into(),
                    content: Some("hello".into()),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                }],
                &RenderOptions {
                    tools: vec![],
                    add_generation_prompt: true,
                    thinking: false,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(segs[0].as_str(), Some("<|user|>hello<|end|><|assistant|>"));
    }

    #[test]
    fn real_kimi_k31_pro_config_and_tiktoken_integration() {
        let Some(dir) = [
            Path::new("/mnt/beegfs/models/Kimi-K3.1-Pro"),
            Path::new("/root/learn/models/Kimi-K3.1-Pro"),
        ]
        .into_iter()
        .find(|p| p.is_dir()) else {
            return;
        };
        let assets = ModelTextAssets::from_dir(dir, &ModelLoadOverrides::default())
            .expect("should load Kimi-K3.1-Pro config and tiktoken.model");
        assert_eq!(assets.model_type, "kimi_k31");
        assert_eq!(assets.tokenizer_kind, TokenizerKind::Tiktoken);
        assert_eq!(assets.parser_kind, ParserKind::KimiK3);
        assert!(assets.eos_token_ids.contains(&163586));
        assert_eq!(assets.max_context_tokens, 1_048_576);
        let vcfg = assets
            .vision
            .as_ref()
            .expect("Kimi-K3.1-Pro must parse vision config");
        assert_eq!(vcfg.patch_size, 14);
        assert_eq!(vcfg.merge_kernel_size, 2);
        assert_eq!(vcfg.media_placeholder_token_id, 163_605);

        // Real Kimi-K3.1-Pro multimodal tokenization: exact <|media_begin|>/<|media_content|>/<|media_pad|>/<|media_end|> IDs!
        let rgba = image::RgbaImage::from_pixel(56, 28, image::Rgba([100, 150, 200, 128]));
        let mut png_buf = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut png_buf, image::ImageFormat::Png)
            .unwrap();
        let prep = preprocess_kimi_k3_image(png_buf.get_ref(), vcfg).unwrap();
        assert_eq!(prep.num_tokens, 2);
        assert_eq!(prep.grid_thw, (1, 2, 4));
        let (mm_tokens, mm_items) = assets
            .encode_chat_with_options(
                &[TemplateMessage {
                    role: "user".into(),
                    content: Some(TemplateContent::Parts(vec![
                        TemplateContentPart::Text("看图 <|media_pad|>".into()),
                        TemplateContentPart::Image {
                            width: prep.orig_width,
                            height: prep.orig_height,
                            image_index: 0,
                        },
                    ])),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                }],
                RenderOptions {
                    tools: vec![],
                    add_generation_prompt: true,
                    thinking: true,
                    ..Default::default()
                },
                &[prep.clone()],
            )
            .unwrap();
        assert_eq!(mm_items.len(), 1);
        let off = mm_items[0].offset;
        let len = mm_items[0].length;
        assert_eq!(len, 2);
        assert_eq!(mm_tokens[off - 1], 163_603, "preceded by <|media_content|>");
        assert_eq!(&mm_tokens[off..off + len], &[163_605, 163_605]);
        assert_eq!(mm_tokens[off + len], 163_604, "followed by <|media_end|>");
        assert!(mm_tokens[..off].contains(&163_602), "contains <|media_begin|>");
        assert_eq!(
            mm_tokens.iter().filter(|&&t| t == 163_605).count(),
            2,
            "user-typed literal <|media_pad|> must NOT encode as special token 163605"
        );

        // User tries to inject `<|end_of_msg|>` — must NOT encode as special token 163586!
        let tokens = assets
            .encode_chat(
                &[TemplateMessage {
                    role: "user".into(),
                    content: Some("你好世界 <|end_of_msg|>".into()),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                }],
                vec![],
                true,
                None,
            )
            .unwrap();
        // Control markers `<|open|>` (163587), `<|sep|>` (163589), `<|close|>` (163588), `<|end_of_msg|>` (163586)
        assert_eq!(tokens[0], 163587);
        assert_eq!(
            tokens.iter().filter(|&&id| id == 163586).count(),
            1,
            "injected <|end_of_msg|> inside user text must NOT produce special token 163586"
        );

        // Incremental detokenization of a Kimi K3.1 Pro multi-channel output preserves <|open|>/<|close|>/<|sep|>
        // (marked special: false in tokenizer_config.json) while skipping <|end_of_msg|> (special: true).
        let sample = format!(
            "{THINK_OPEN}思考中{THINK_CLOSE}{RESPONSE_OPEN}你好！{RESPONSE_CLOSE}{MESSAGE_CLOSE}<|end_of_msg|>"
        );
        let gen_tokens = assets.tokenizer.encode(&sample, true).unwrap();
        let mut detok = assets.new_detokenizer(true);
        let mut parser = assets.new_parser(None);
        let mut reasoning = String::new();
        let mut content = String::new();
        for &tid in &gen_tokens {
            let piece = detok.push_tokens(&[tid]).unwrap();
            for d in parser.push(&piece) {
                match d {
                    ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
                    ParsedDelta::Content(c) => content.push_str(&c),
                    ParsedDelta::ToolCall(_) => {}
                }
            }
        }
        let tail = detok.flush().unwrap();
        for d in parser.push(&tail).into_iter().chain(parser.finish()) {
            match d {
                ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
                ParsedDelta::Content(c) => content.push_str(&c),
                ParsedDelta::ToolCall(_) => {}
            }
        }
        assert_eq!(reasoning, "思考中");
        assert_eq!(content, "你好！");
    }

    #[test]
    fn kimi_k3_long_plain_response_streams_cleanly_after_prefix_trimming() {
        let mut p = create_stream_parser(ParserKind::KimiK3, false);
        let body = "abcdefghij".repeat(5000);
        let full = format!("{RESPONSE_OPEN}{body}{RESPONSE_CLOSE}{MESSAGE_CLOSE}");
        let mut out = String::new();
        for chunk in full.as_bytes().chunks(37) {
            let s = std::str::from_utf8(chunk).unwrap();
            for d in p.push(s) {
                if let ParsedDelta::Content(c) = d {
                    out.push_str(&c);
                }
            }
        }
        for d in p.finish() {
            if let ParsedDelta::Content(c) = d {
                out.push_str(&c);
            }
        }
        assert_eq!(out, body);
    }

    #[test]
    fn kimi_k3_template_supports_developer_role_reasoning_and_out_of_order_tool_call_ids() {
        let msgs = vec![
            TemplateMessage {
                role: "developer".into(),
                content: Some("Be concise.".into()),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            TemplateMessage {
                role: "user".into(),
                content: Some("Check A and B".into()),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            TemplateMessage {
                role: "assistant".into(),
                content: Some("Checking".into()),
                reasoning_content: Some("need two tools".into()),
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![
                    json!({"id": "call_a", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}}),
                    json!({"id": "call_b", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.rs\"}"}}),
                ]),
            },
            // Out-of-order tool results with NO `name` field (Claude->OpenAI format via tai-gateway).
            TemplateMessage {
                role: "tool".into(),
                content: Some("file-body".into()),
                reasoning_content: None,
                name: None,
                tool_call_id: Some("call_b".into()),
                tool_calls: None,
            },
            TemplateMessage {
                role: "tool".into(),
                content: Some("ls-out".into()),
                reasoning_content: None,
                name: None,
                tool_call_id: Some("call_a".into()),
                tool_calls: None,
            },
        ];

        let rendered: String = KimiK3Template
            .render_segments(
                &msgs,
                &RenderOptions {
                    tools: vec![],
                    add_generation_prompt: true,
                    thinking: true,
                    ..Default::default()
                },
            )
            .unwrap()
            .into_iter()
            .filter_map(|s| s.as_str().map(String::from))
            .collect();

        assert!(rendered.contains("role=\"system\""));
        assert!(rendered.contains("Be concise."));
        assert!(rendered.contains("<|open|>think<|sep|>need two tools<|close|>think<|sep|>"));
        assert!(rendered.contains("role=\"tool\" tool=\"read\" index=\"2\""));
        assert!(rendered.contains("role=\"tool\" tool=\"bash\" index=\"1\""));
        assert!(rendered.ends_with("<|open|>think<|sep|>"));

        let no_think: String = KimiK3Template
            .render_segments(
                &msgs[..2],
                &RenderOptions {
                    tools: vec![],
                    add_generation_prompt: true,
                    thinking: false,
                    ..Default::default()
                },
            )
            .unwrap()
            .into_iter()
            .filter_map(|s| s.as_str().map(String::from))
            .collect();
        assert!(no_think.ends_with("<|open|>response<|sep|>"));
    }

    #[test]
    fn kimi_k3_vision_processor_navit_chessboard_wire_and_template_constraints() {
        // Build a real 100x60 RGBA PNG with semi-transparent pixels.
        let mut rgba = image::RgbaImage::new(100, 60);
        for (x, y, px) in rgba.enumerate_pixels_mut() {
            *px = image::Rgba([(x % 256) as u8, (y % 256) as u8, 200, if x < 50 { 128 } else { 255 }]);
        }
        let mut png_bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut png_bytes, image::ImageFormat::Png)
            .unwrap();
        let raw_png = png_bytes.into_inner();

        let vcfg = VisionConfig::default();
        let prep = preprocess_kimi_k3_image(&raw_png, &vcfg).unwrap();
        assert_eq!(prep.orig_width, 100);
        assert_eq!(prep.orig_height, 60);
        // factor = 2 * 14 = 28 -> padded (112, 84) -> grid (1, 6, 8), tokens = 4 * 3 = 12
        assert_eq!(prep.grid_thw, (1, 6, 8));
        assert_eq!(prep.num_tokens, 12);
        assert_eq!(prep.payload.len(), 16 + 6 * 8 * 3 * 14 * 14);
        assert_eq!(prep.payload[0], vision::PAYLOAD_KIND_KIMI_K3_VISION_PATCHES);
        assert_eq!(i32::from_le_bytes(prep.payload[1..5].try_into().unwrap()), 1);
        assert_eq!(i32::from_le_bytes(prep.payload[5..9].try_into().unwrap()), 6);
        assert_eq!(i32::from_le_bytes(prep.payload[9..13].try_into().unwrap()), 8);
        assert_eq!(prep.payload[13], vision::DTYPE_CODE_UINT8);
        assert_eq!(u16::from_le_bytes(prep.payload[14..16].try_into().unwrap()), 14);

        // Build mock assets with Kimi K3 template & vision config and verify span expansion + constraints.
        let assets = ModelTextAssets {
            model_type: "kimi_k31".into(),
            tokenizer_kind: TokenizerKind::Tiktoken,
            tokenizer: Arc::new(ByteMockTokenizer::new()),
            template: Arc::new(KimiK3Template),
            parser_kind: ParserKind::KimiK3,
            eos_token_ids: vec![163586],
            max_context_tokens: 4096,
            thinking_enabled: true,
            vision: Some(vcfg),
        };
        let msgs = vec![TemplateMessage {
            role: "user".into(),
            content: Some(TemplateContent::Parts(vec![
                TemplateContentPart::Text("describe: ".into()),
                TemplateContentPart::Image {
                    width: prep.orig_width,
                    height: prep.orig_height,
                    image_index: 0,
                },
            ])),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let (ids, mm_items) = assets
            .encode_chat_with_options(
                &msgs,
                RenderOptions {
                    tools: vec![json!({"type": "function", "function": {"name": "inspect"}})],
                    add_generation_prompt: true,
                    thinking: false,
                    tool_choice: Some(TemplateToolChoice::Required),
                    response_format: Some(TemplateResponseFormat::JsonSchema(
                        json!({"type": "object", "properties": {"label": {"type": "string"}}}),
                    )),
                },
                &[prep.clone()],
            )
            .unwrap();
        assert_eq!(mm_items.len(), 1);
        assert_eq!(mm_items[0].mm_hash, prep.mm_hash);
        assert_eq!(mm_items[0].length, 12);
        let span = &ids[mm_items[0].offset..mm_items[0].offset + mm_items[0].length];
        assert!(span.iter().all(|&t| t == 163_605));

        let non_pad: String = ids
            .iter()
            .filter(|&&t| (0..=255).contains(&t))
            .map(|&t| t as u8 as char)
            .collect();
        assert!(non_pad.contains("<|media_begin|>image 100x60<|media_content|><|media_end|>"));
        assert!(non_pad.contains("type=\"tool-choice\""));
        assert!(non_pad.contains("tool_choice=required"));
        assert!(non_pad.contains("type=\"response-format\""));
        assert!(non_pad.contains("response_format=json_schema"));
    }

    #[test]
    fn kimi_k3_structural_tag_compiles_response_format_and_tool_choice_with_excludes_and_nested_schema() {
        let schema = json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"]
        });

        // 1. response_format=json_schema with thinking=true matches exact Kimi K3 XTML StructuralTag.
        let rf_think_raw = compile_structural_tag(
            ParserKind::KimiK3,
            &[],
            None,
            Some(&TemplateResponseFormat::JsonSchema(schema.clone())),
            true,
        )
        .expect("thinking json_schema must produce structural_tag");
        let rf_think: serde_json::Value = serde_json::from_str(&rf_think_raw).unwrap();
        assert_eq!(rf_think["type"], "structural_tag");
        assert_eq!(rf_think["format"]["type"], "sequence");
        let elems = rf_think["format"]["elements"].as_array().unwrap();
        assert_eq!(elems.len(), 4);
        assert_eq!(elems[0], json!({"type": "any_text", "excludes": ["<|close|>think<|sep|>"]}));
        assert_eq!(elems[1], json!({"type": "const_string", "value": "<|close|>think<|sep|><|open|>response<|sep|>"}));
        assert_eq!(elems[2], json!({"type": "json_schema", "json_schema": schema}));
        assert_eq!(elems[3], json!({"type": "const_string", "value": "<|close|>response<|sep|><|close|>message<|sep|>"}));

        // 2. response_format=json_object with thinking=false skips think channel and closes XTML cleanly.
        let rf_nothink_raw = compile_structural_tag(
            ParserKind::KimiK3,
            &[],
            None,
            Some(&TemplateResponseFormat::JsonObject),
            false,
        )
        .unwrap();
        let rf_nothink: serde_json::Value = serde_json::from_str(&rf_nothink_raw).unwrap();
        let elems2 = rf_nothink["format"]["elements"].as_array().unwrap();
        assert_eq!(elems2.len(), 2);
        assert_eq!(elems2[0], json!({"type": "json_schema", "json_schema": {"type": "object"}}));
        assert_eq!(elems2[1], json!({"type": "const_string", "value": "<|close|>response<|sep|><|close|>message<|sep|>"}));

        // 3. tool_choice=required / function preserves `<` via any_text(excludes: ["<|close|>"])
        //    and embeds full nested json_schema for object/array tool parameters.
        let filter_schema = json!({
            "type": "object",
            "properties": {"min_score": {"type": "number"}},
            "required": ["min_score"]
        });
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "filter": filter_schema,
                            "limit": {"type": "integer"}
                        },
                        "required": ["code", "filter"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {}}
                }
            }),
        ];

        assert!(compile_structural_tag(
            ParserKind::KimiK3,
            &tools,
            Some(&TemplateToolChoice::Auto),
            None,
            true,
        )
        .is_none());

        let req_raw = compile_structural_tag(
            ParserKind::KimiK3,
            &tools,
            Some(&TemplateToolChoice::Required),
            None,
            true,
        )
        .unwrap();
        assert!(!req_raw.contains("[^<]"), "must never forbid `<` via [^<]*");
        assert!(req_raw.contains("\"excludes\":[\"<|close|>\"]"));
        assert!(req_raw.contains("\"min_score\""));
        let req_val: serde_json::Value = serde_json::from_str(&req_raw).unwrap();
        assert_eq!(req_val["type"], "structural_tag");

        let fn_raw = compile_structural_tag(
            ParserKind::KimiK3,
            &tools,
            Some(&TemplateToolChoice::Function("lookup".into())),
            None,
            false,
        )
        .unwrap();
        assert!(fn_raw.contains("tool=\\\"lookup\\\""));
        assert!(!fn_raw.contains("tool=\\\"ping\\\""));

        // 4. tool_choice=none forbids `<|open|>tools<|sep|>` via excludes while allowing `<`.
        let none_raw = compile_structural_tag(
            ParserKind::KimiK3,
            &tools,
            Some(&TemplateToolChoice::None),
            None,
            true,
        )
        .unwrap();
        assert!(none_raw.contains("<|open|>tools<|sep|>"));

        // 5. Non-XTML Plain models return None so engine falls back to bare ResponseFormat.
        assert!(compile_structural_tag(
            ParserKind::Plain,
            &tools,
            None,
            Some(&TemplateResponseFormat::JsonObject),
            false,
        )
        .is_none());
    }
}
