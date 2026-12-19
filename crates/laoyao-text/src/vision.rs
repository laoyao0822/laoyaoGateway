//! Kimi K3.1-Pro vision preprocessor matching `laoyaoInfer`'s `kimi_k3_processor.py` & `payload.py`:
//! NaViT dynamic resize, transparent background compositing, 14x14 patchify, self-describing
//! binary payload (`PayloadKind::KimiK3VisionPatches`), and 32-byte SHA-256 `mm_hash`.

use std::sync::Arc;

use image::imageops::FilterType;
use image::RgbImage;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::TextError;

pub const PAYLOAD_KIND_KIMI_K3_VISION_PATCHES: u8 = 1;
pub const DTYPE_CODE_FP32: u8 = 2;
pub const DTYPE_CODE_UINT8: u8 = 4;
pub const PATCH_HEADER_BYTES: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct TransparentBgConfig {
    pub pattern: String,
    pub chessboard_square_size: u32,
    pub chessboard_square_on_top_left: bool,
    pub chessboard_white_value: u8,
    pub chessboard_gray_value: u8,
}

impl Default for TransparentBgConfig {
    fn default() -> Self {
        Self {
            pattern: "chessboard".into(),
            chessboard_square_size: 8,
            chessboard_square_on_top_left: true,
            chessboard_white_value: 255,
            chessboard_gray_value: 180,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct VisionConfig {
    pub patch_size: u32,
    pub merge_kernel_size: u32,
    pub in_patch_limit: u32,
    pub patch_limit_on_one_side: u32,
    pub fixed_output_tokens: Option<u32>,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub transparent_bg_config: Option<TransparentBgConfig>,
    pub transparent_bg_fill_stage: String,
    pub media_placeholder_token_id: i32,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            patch_size: 14,
            merge_kernel_size: 2,
            in_patch_limit: 65_536,
            patch_limit_on_one_side: 512,
            fixed_output_tokens: None,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            transparent_bg_config: Some(TransparentBgConfig::default()),
            transparent_bg_fill_stage: "after_resize".into(),
            media_placeholder_token_id: 163_605,
        }
    }
}

impl VisionConfig {
    fn use_uint8_wire(&self) -> bool {
        self.image_mean.iter().all(|&m| (m - 0.5).abs() < 1e-5)
            && self.image_std.iter().all(|&s| (s - 0.5).abs() < 1e-5)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NavitResizeSpec {
    pub new_width: u32,
    pub new_height: u32,
    pub pad_width: u32,
    pub pad_height: u32,
    pub num_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    pub orig_width: u32,
    pub orig_height: u32,
    pub num_tokens: usize,
    pub grid_thw: (i32, i32, i32),
    pub mm_hash: [u8; 32],
    pub payload: Arc<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedMultimodalItem {
    pub mm_hash: [u8; 32],
    pub offset: usize,
    pub length: usize,
    pub payload: Arc<Vec<u8>>,
}

/// Exact port of `kimi_k3_processor.py::navit_resize_image`.
pub fn navit_resize_image(
    width: u32,
    height: u32,
    cfg: &VisionConfig,
) -> Result<NavitResizeSpec, TextError> {
    if width == 0 || height == 0 {
        return Err(TextError::Vision(format!(
            "image dimensions must be positive, got ({width}, {height})"
        )));
    }
    let p = cfg.patch_size.max(1);
    let m = cfg.merge_kernel_size.max(1);
    let w_patches = (width / p).max(1) as f64;
    let h_patches = (height / p).max(1) as f64;
    let s1 = (cfg.in_patch_limit as f64 / (w_patches * h_patches)).sqrt();
    let max_side = cfg.patch_limit_on_one_side * p;
    let s2 = max_side as f64 / width as f64;
    let s3 = max_side as f64 / height as f64;
    let scale = 1.0_f64.min(s1).min(s2).min(s3);

    let new_width = ((width as f64 * scale) as u32).clamp(1, max_side);
    let new_height = ((height as f64 * scale) as u32).clamp(1, max_side);

    let factor = m * p;
    let pad_height = (factor - new_height % factor) % factor;
    let pad_width = (factor - new_width % factor) % factor;

    let num_tokens = if let Some(fixed) = cfg.fixed_output_tokens {
        fixed as usize
    } else {
        let token_h = (new_height + pad_height) / factor;
        let token_w = (new_width + pad_width) / factor;
        if token_h * m > cfg.patch_limit_on_one_side || token_w * m > cfg.patch_limit_on_one_side {
            return Err(TextError::Vision(format!(
                "resized token grid ({token_w}x{token_h}) exceeds patch_limit_on_one_side {}",
                cfg.patch_limit_on_one_side
            )));
        }
        (token_h * token_w) as usize
    };

    Ok(NavitResizeSpec {
        new_width,
        new_height,
        pad_width,
        pad_height,
        num_tokens,
    })
}

fn fill_transparent_bg(
    img: &image::DynamicImage,
    cfg: Option<&TransparentBgConfig>,
) -> Result<RgbImage, TextError> {
    let Some(cfg) = cfg else {
        return Ok(img.to_rgb8());
    };
    if !img.color().has_alpha() {
        return Ok(img.to_rgb8());
    }

    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut rgb = RgbImage::new(w, h);
    let sq = cfg.chessboard_square_size.max(1);
    let parity_target = if cfg.chessboard_square_on_top_left { 1 } else { 0 };

    enum BgMode {
        Constant(u8),
        Chessboard,
    }
    let mode = match cfg.pattern.as_str() {
        "white" => BgMode::Constant(255),
        "black" => BgMode::Constant(0),
        "gray" => BgMode::Constant(128),
        "chessboard" => BgMode::Chessboard,
        other => {
            return Err(TextError::Vision(format!(
                "unsupported transparent background pattern '{other}'"
            )));
        }
    };

    for y in 0..h {
        let ty = y / sq;
        for x in 0..w {
            let p = rgba.get_pixel(x, y);
            let bg = match mode {
                BgMode::Constant(v) => v,
                BgMode::Chessboard => {
                    if (ty + (x / sq)) % 2 == parity_target {
                        cfg.chessboard_gray_value
                    } else {
                        cfg.chessboard_white_value
                    }
                }
            } as f32;
            let alpha = p[3] as f32 / 255.0;
            let inv = 1.0 - alpha;
            rgb.put_pixel(
                x,
                y,
                image::Rgb([
                    (alpha * p[0] as f32 + inv * bg) as u8,
                    (alpha * p[1] as f32 + inv * bg) as u8,
                    (alpha * p[2] as f32 + inv * bg) as u8,
                ]),
            );
        }
    }
    Ok(rgb)
}

/// Bounded image decode limits to block PNG/WebP decompression bombs before pixel allocation.
const MAX_DECODED_IMAGE_WIDTH: u32 = 8_192;
const MAX_DECODED_IMAGE_HEIGHT: u32 = 8_192;
const MAX_DECODED_IMAGE_ALLOC_BYTES: u64 = 128 * 1024 * 1024;

/// Decode raw image bytes (PNG/JPEG/WebP/GIF/BMP) and build a `KimiK3VisionPatches` wire payload.
pub fn preprocess_kimi_k3_image(
    raw_bytes: &[u8],
    cfg: &VisionConfig,
) -> Result<PreparedImage, TextError> {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DECODED_IMAGE_WIDTH);
    limits.max_image_height = Some(MAX_DECODED_IMAGE_HEIGHT);
    limits.max_alloc = Some(MAX_DECODED_IMAGE_ALLOC_BYTES);
    let mut reader = image::ImageReader::new(std::io::Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| TextError::Vision(format!("failed to detect image format: {e}")))?;
    reader.limits(limits);
    let mut img = reader
        .decode()
        .map_err(|e| TextError::Vision(format!("failed to decode image: {e}")))?;
    let fill_before = cfg.transparent_bg_fill_stage == "before_resize";
    if fill_before {
        img = image::DynamicImage::ImageRgb8(fill_transparent_bg(
            &img,
            cfg.transparent_bg_config.as_ref(),
        )?);
    }

    let orig_width = img.width();
    let orig_height = img.height();
    let rc = navit_resize_image(orig_width, orig_height, cfg)?;

    let resized = if rc.new_width == orig_width && rc.new_height == orig_height {
        img
    } else {
        img.resize_exact(rc.new_width, rc.new_height, FilterType::CatmullRom)
    };
    let rgb = if fill_before {
        resized.to_rgb8()
    } else {
        fill_transparent_bg(&resized, cfg.transparent_bg_config.as_ref())?
    };

    let p = cfg.patch_size;
    let padded_w = rc.new_width + rc.pad_width;
    let padded_h = rc.new_height + rc.pad_height;
    let nh = padded_h / p;
    let nw = padded_w / p;
    let use_u8 = cfg.use_uint8_wire();
    let dtype_code = if use_u8 { DTYPE_CODE_UINT8 } else { DTYPE_CODE_FP32 };
    let elem_bytes = if use_u8 { 1usize } else { 4usize };
    let pixel_bytes = (nh as usize) * (nw as usize) * 3 * (p as usize) * (p as usize) * elem_bytes;

    let mut payload = Vec::with_capacity(PATCH_HEADER_BYTES + pixel_bytes);
    // 16-byte LE header `<BiiiBH`: kind, t, h, w, dtype_code, patch_size.
    payload.push(PAYLOAD_KIND_KIMI_K3_VISION_PATCHES);
    payload.extend_from_slice(&1i32.to_le_bytes());
    payload.extend_from_slice(&(nh as i32).to_le_bytes());
    payload.extend_from_slice(&(nw as i32).to_le_bytes());
    payload.push(dtype_code);
    payload.extend_from_slice(&(p as u16).to_le_bytes());

    let std_inv = [
        1.0 / cfg.image_std[0],
        1.0 / cfg.image_std[1],
        1.0 / cfg.image_std[2],
    ];
    // Contiguous `[nh * nw, 3, P, P]` patch layout with implicit right/bottom zero-padding.
    for ph in 0..nh {
        let y_base = ph * p;
        for pw in 0..nw {
            let x_base = pw * p;
            for c in 0..3usize {
                for dy in 0..p {
                    let y = y_base + dy;
                    let y_in = y < rc.new_height;
                    for dx in 0..p {
                        let x = x_base + dx;
                        let val = if y_in && x < rc.new_width {
                            rgb.get_pixel(x, y)[c]
                        } else {
                            0
                        };
                        if use_u8 {
                            payload.push(val);
                        } else {
                            let norm = (val as f32 / 255.0 - cfg.image_mean[c]) * std_inv[c];
                            payload.extend_from_slice(&norm.to_le_bytes());
                        }
                    }
                }
            }
        }
    }

    let mm_hash: [u8; 32] = Sha256::digest(&payload).into();
    Ok(PreparedImage {
        orig_width,
        orig_height,
        num_tokens: rc.num_tokens,
        grid_thw: (1, nh as i32, nw as i32),
        mm_hash,
        payload: Arc::new(payload),
    })
}
