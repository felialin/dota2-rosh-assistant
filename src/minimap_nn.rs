//! Pure-Rust `tract-onnx` Option A minimap hero detector & zero-shot Siamese Re-ID engine.
//!
//! Architecture:
//! 1. `minimap_detector.onnx` (`[1, 6, 256, 256] -> [1, 4, 64, 64]`):
//!    Class-agnostic CenterNet-FPN keypoint detector predicting hero icon centers,
//!    sub-pixel offsets, and per-icon diameters across heavy teamfight overlap,
//!    fog of war, creeps, towers, wards, camera boxes, and missing/shifted backdrops.
//! 2. `icon_encoder.onnx` (`[1, 3, 32, 32] -> [1, 64]`):
//!    Shared MobileFaceNet-GDC Siamese metric encoder mapping both canonical VPK icons
//!    and scale-normalized live minimap crops into a single L2-normalized 64-d hypersphere.
//!    New heroes, Arcanas, and Personas work zero-shot without retraining.
//! 3. Joint exact 1-to-1 optimal assignment (Hungarian / Kuhn-Munkres) over
//!    `{alive enemies} ∪ {known allies}` yields enemy positions AND allied core positions
//!    in a single pass with zero external C++/ONNXRuntime DLLs.

use image::imageops::{resize, FilterType};
use image::RgbaImage;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tract_onnx::prelude::*;

const DET_IMG_SIZE: usize = 256;
const DET_HM_SIZE: usize = 64;
const DET_STRIDE: f32 = 4.0;
const CROP_SIZE: usize = 32;
const CROP_SCALE_FACTOR: f32 = 1.25;
const EMB_DIM: usize = 64;
const CANONICAL_BG_RGB: [f32; 3] = [28.0, 34.0, 36.0];
const NEUTRAL_RESIDUAL_VAL: f32 = 128.0 / 255.0;

static EMBEDDED_DETECTOR_ONNX: &[u8] = include_bytes!("../assets/models/minimap_detector.onnx");
static EMBEDDED_ENCODER_ONNX: &[u8] = include_bytes!("../assets/models/icon_encoder.onnx");

type TypedPlan = Arc<tract_onnx::prelude::TypedRunnableModel>;
type TypedState = tract_onnx::prelude::TypedSimpleState;

/// Singleton pure-Rust ONNX inference engine (lazy-loaded on first live match).
/// Keeps pre-spawned `SimpleState` buffers behind lightweight mutexes so per-frame
/// inference reuses internal tensor scratch memory with zero repeated plan-state allocations.
pub struct NeuralMinimapEngine {
    detector_state: Mutex<TypedState>,
    encoder_state: Mutex<TypedState>,
}

#[derive(Debug, Clone, Copy)]
pub struct DetectedPeak {
    /// Center X in original minimap pixel coordinates.
    pub cx: f32,
    /// Center Y in original minimap pixel coordinates.
    pub cy: f32,
    /// Estimated hero icon diameter in original minimap pixel coordinates.
    pub icon_px: f32,
    /// Class-agnostic detector heatmap confidence `[0, 1]`.
    pub det_score: f32,
}

#[derive(Debug, Clone)]
pub struct NeuralMatchHit {
    pub hero_id: u32,
    pub cx: f32,
    pub cy: f32,
    pub icon_px: f32,
    pub det_score: f32,
    pub cos_sim: f32,
    pub second_best_cos: f32,
    /// Best Siamese cosine score among known allied heroes at this same peak (`-1.0` if none).
    pub best_ally_cos: f32,
}

#[derive(Debug, Clone, Default)]
pub struct NeuralFrameMatches {
    pub peaks: Vec<DetectedPeak>,
    pub enemies: Vec<NeuralMatchHit>,
    pub allies: Vec<NeuralMatchHit>,
    /// Unmatched peaks that had moderate enemy cosine (`>= cos_thresh`) but fell below
    /// `joint_thresh` (e.g. a hero shifted 5-6px by a long directional arrow); eligible for
    /// 0.06ms local snap + single crop re-verify without polluting Hungarian matching.
    pub snap_candidates: Vec<NeuralMatchHit>,
}

/// Pre-encoded L2-normalized hero icon embeddings for a live match roster.
/// Supports multiple VPK variants (base + Arcana + Persona) per hero ID.
#[derive(Clone, Default)]
pub struct NeuralHeroGallery {
    entries: Vec<(u32, [f32; EMB_DIM])>,
    hero_ids: Vec<u32>,
}

impl NeuralHeroGallery {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn from_rgba_icons(engine: &NeuralMinimapEngine, icons: &[(u32, RgbaImage)]) -> Self {
        let mut entries = Vec::with_capacity(icons.len());
        let mut hero_ids = Vec::new();
        for (hero_id, img) in icons {
            if *hero_id == 0 {
                continue;
            }
            if let Ok(emb) = engine.encode_vpk_template(img) {
                entries.push((*hero_id, emb));
                if !hero_ids.contains(hero_id) {
                    hero_ids.push(*hero_id);
                }
            }
        }
        Self { entries, hero_ids }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hero_ids(&self) -> &[u32] {
        &self.hero_ids
    }

    #[inline]
    pub fn max_sim_for_hero(&self, hero_id: u32, query_emb: &[f32; EMB_DIM]) -> f32 {
        let mut best = -1.0f32;
        for (hid, emb) in &self.entries {
            if *hid == hero_id {
                let s = dot64(emb, query_emb);
                if s > best {
                    best = s;
                }
            }
        }
        best
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn dot64(a: &[f32; EMB_DIM], b: &[f32; EMB_DIM]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..EMB_DIM {
        sum += a[i] * b[i];
    }
    sum
}

fn load_plan_from_bytes(bytes: &[u8], input_shape: &[usize]) -> Result<TypedPlan, String> {
    let mut cursor = Cursor::new(bytes);
    let model = tract_onnx::onnx()
        .model_for_read(&mut cursor)
        .map_err(|e| format!("tract-onnx parse failed: {e}"))?
        .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), input_shape))
        .map_err(|e| format!("tract-onnx input fact failed: {e}"))?
        .into_optimized()
        .map_err(|e| format!("tract-onnx optimize failed: {e}"))?
        .into_runnable()
        .map_err(|e| format!("tract-onnx runnable failed: {e}"))?;
    Ok(model)
}

fn load_bytes_or_embedded(disk_override: Option<&Path>, embedded: &[u8]) -> Vec<u8> {
    if let Some(p) = disk_override {
        if let Ok(b) = std::fs::read(p) {
            if !b.is_empty() {
                return b;
            }
        }
    }
    embedded.to_vec()
}

impl NeuralMinimapEngine {
    /// Returns the process-wide cached pure-Rust neural engine (loaded lazily on first call).
    pub fn global() -> Result<Arc<Self>, String> {
        static ENGINE: OnceLock<Result<Arc<NeuralMinimapEngine>, String>> = OnceLock::new();
        ENGINE
            .get_or_init(|| {
                let det_override = Path::new("assets/models/minimap_detector.onnx");
                let enc_override = Path::new("assets/models/icon_encoder.onnx");
                let det_bytes = load_bytes_or_embedded(
                    det_override.exists().then_some(det_override),
                    EMBEDDED_DETECTOR_ONNX,
                );
                let enc_bytes = load_bytes_or_embedded(
                    enc_override.exists().then_some(enc_override),
                    EMBEDDED_ENCODER_ONNX,
                );
                let detector =
                    load_plan_from_bytes(&det_bytes, &[1, 6, DET_IMG_SIZE, DET_IMG_SIZE])?;
                let encoder = load_plan_from_bytes(&enc_bytes, &[1, 3, CROP_SIZE, CROP_SIZE])?;
                let detector_state = detector
                    .spawn()
                    .map_err(|e| format!("detector spawn failed: {e}"))?;
                let encoder_state = encoder
                    .spawn()
                    .map_err(|e| format!("encoder spawn failed: {e}"))?;
                Ok(Arc::new(Self {
                    detector_state: Mutex::new(detector_state),
                    encoder_state: Mutex::new(encoder_state),
                }))
            })
            .clone()
    }

    /// Encodes a canonical VPK RGBA hero icon into a 64-dim L2-normalized embedding.
    /// Exact preprocessing parity with `tools/minimap_ml/synth.py::composite_vpk_template_rgb`.
    pub fn encode_vpk_template(&self, rgba: &RgbaImage) -> Result<[f32; EMB_DIM], String> {
        let inner = ((CROP_SIZE as f32) / CROP_SCALE_FACTOR).round().max(8.0) as u32;
        let pad = (CROP_SIZE as u32 - inner) / 2;
        let resized = resize(rgba, inner, inner, FilterType::Triangle);

        let plane = CROP_SIZE * CROP_SIZE;
        let mut buf = vec![0.0f32; 3 * plane];
        for i in 0..plane {
            buf[i] = CANONICAL_BG_RGB[0] / 255.0;
            buf[plane + i] = CANONICAL_BG_RGB[1] / 255.0;
            buf[2 * plane + i] = CANONICAL_BG_RGB[2] / 255.0;
        }
        for y in 0..inner {
            for x in 0..inner {
                let p = resized.get_pixel(x, y);
                let a = p[3] as f32 / 255.0;
                let inv = 1.0 - a;
                let dst_idx = (y + pad) as usize * CROP_SIZE + (x + pad) as usize;
                buf[dst_idx] = (p[0] as f32 * a + CANONICAL_BG_RGB[0] * inv) / 255.0;
                buf[plane + dst_idx] = (p[1] as f32 * a + CANONICAL_BG_RGB[1] * inv) / 255.0;
                buf[2 * plane + dst_idx] = (p[2] as f32 * a + CANONICAL_BG_RGB[2] * inv) / 255.0;
            }
        }
        self.run_encoder_chw(&buf)
    }

    /// Extracts a scale-normalized 32x32 bilinear crop around `(cx, cy)` and encodes it.
    /// Exact parity with `tools/minimap_ml/synth.py::extract_minimap_crop_rgb`.
    pub fn encode_minimap_crop(
        &self,
        minimap: &RgbaImage,
        cx: f32,
        cy: f32,
        icon_px: f32,
    ) -> Result<[f32; EMB_DIM], String> {
        let w = minimap.width();
        let h = minimap.height();
        if w < 2 || h < 2 {
            return Err("minimap too small for crop".to_string());
        }
        let crop_span = (icon_px * CROP_SCALE_FACTOR).max(10.0);
        let half = crop_span * 0.5;
        let step = crop_span / CROP_SIZE as f32;
        let max_x = (w - 1) as f32 - 0.001;
        let max_y = (h - 1) as f32 - 0.001;
        let raw = minimap.as_raw();
        let stride_row = w as usize * 4;

        let plane = CROP_SIZE * CROP_SIZE;
        let mut buf = vec![0.0f32; 3 * plane];

        for gy in 0..CROP_SIZE {
            let sy = (cy - half + (gy as f32 + 0.5) * step).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(h as usize - 1);
            let fy = sy - y0 as f32;
            let row0 = y0 * stride_row;
            let row1 = y1 * stride_row;

            for gx in 0..CROP_SIZE {
                let sx = (cx - half + (gx as f32 + 0.5) * step).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(w as usize - 1);
                let fx = sx - x0 as f32;

                let i00 = row0 + x0 * 4;
                let i10 = row0 + x1 * 4;
                let i01 = row1 + x0 * 4;
                let i11 = row1 + x1 * 4;

                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;

                let r = raw[i00] as f32 * w00
                    + raw[i10] as f32 * w10
                    + raw[i01] as f32 * w01
                    + raw[i11] as f32 * w11;
                let g = raw[i00 + 1] as f32 * w00
                    + raw[i10 + 1] as f32 * w10
                    + raw[i01 + 1] as f32 * w01
                    + raw[i11 + 1] as f32 * w11;
                let b = raw[i00 + 2] as f32 * w00
                    + raw[i10 + 2] as f32 * w10
                    + raw[i01 + 2] as f32 * w01
                    + raw[i11 + 2] as f32 * w11;

                let dst = gy * CROP_SIZE + gx;
                buf[dst] = r * (1.0 / 255.0);
                buf[plane + dst] = g * (1.0 / 255.0);
                buf[2 * plane + dst] = b * (1.0 / 255.0);
            }
        }
        self.run_encoder_chw(&buf)
    }

    fn run_encoder_chw(&self, chw: &[f32]) -> Result<[f32; EMB_DIM], String> {
        let tensor = Tensor::from_shape(&[1, 3, CROP_SIZE, CROP_SIZE], chw)
            .map_err(|e| format!("encoder tensor shape failed: {e}"))?;
        let mut state = self
            .encoder_state
            .lock()
            .map_err(|_| "encoder mutex poisoned".to_string())?;
        let outputs = state
            .run(tvec!(tensor.into()))
            .map_err(|e| format!("encoder inference failed: {e}"))?;
        let view = outputs[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("encoder output view failed: {e}"))?;
        let slice = view
            .as_slice()
            .ok_or_else(|| "encoder output non-contiguous".to_string())?;
        if slice.len() < EMB_DIM {
            return Err(format!("encoder output len {} < {}", slice.len(), EMB_DIM));
        }
        let mut emb = [0.0f32; EMB_DIM];
        let mut norm2 = 0.0f32;
        for i in 0..EMB_DIM {
            emb[i] = slice[i];
            norm2 += slice[i] * slice[i];
        }
        let inv = 1.0 / (norm2 + 1e-8).sqrt();
        for v in &mut emb {
            *v *= inv;
        }
        Ok(emb)
    }

    /// Runs the class-agnostic 256x256 CenterNet detector and decodes local-max hero peaks.
    pub fn detect_peaks(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        score_thresh: f32,
        max_peaks: usize,
    ) -> Result<Vec<DetectedPeak>, String> {
        let orig_w = minimap.width() as f32;
        let orig_h = minimap.height() as f32;
        if orig_w < 32.0 || orig_h < 32.0 {
            return Ok(Vec::new());
        }

        let mm_256 =
            if minimap.width() == DET_IMG_SIZE as u32 && minimap.height() == DET_IMG_SIZE as u32 {
                std::borrow::Cow::Borrowed(minimap)
            } else {
                std::borrow::Cow::Owned(resize(
                    minimap,
                    DET_IMG_SIZE as u32,
                    DET_IMG_SIZE as u32,
                    FilterType::Triangle,
                ))
            };

        let bg_256 = backdrop.map(|bg| {
            if bg.width() == DET_IMG_SIZE as u32 && bg.height() == DET_IMG_SIZE as u32 {
                std::borrow::Cow::Borrowed(bg)
            } else {
                std::borrow::Cow::Owned(resize(
                    bg,
                    DET_IMG_SIZE as u32,
                    DET_IMG_SIZE as u32,
                    FilterType::Triangle,
                ))
            }
        });

        let plane = DET_IMG_SIZE * DET_IMG_SIZE;
        let mut buf = vec![0.0f32; 6 * plane];
        let mm_raw = mm_256.as_raw();
        for i in 0..plane {
            let p = i * 4;
            buf[i] = mm_raw[p] as f32 * (1.0 / 255.0);
            buf[plane + i] = mm_raw[p + 1] as f32 * (1.0 / 255.0);
            buf[2 * plane + i] = mm_raw[p + 2] as f32 * (1.0 / 255.0);
        }
        if let Some(bg) = bg_256 {
            let bg_raw = bg.as_raw();
            for i in 0..plane {
                let p = i * 4;
                // Exact signed foreground residual `0.5 + 0.5 * (frame - backdrop)` matching synth.py
                buf[3 * plane + i] = (0.5
                    + 0.5 * (mm_raw[p] as f32 - bg_raw[p] as f32) * (1.0 / 255.0))
                    .clamp(0.0, 1.0);
                buf[4 * plane + i] = (0.5
                    + 0.5 * (mm_raw[p + 1] as f32 - bg_raw[p + 1] as f32) * (1.0 / 255.0))
                    .clamp(0.0, 1.0);
                buf[5 * plane + i] = (0.5
                    + 0.5 * (mm_raw[p + 2] as f32 - bg_raw[p + 2] as f32) * (1.0 / 255.0))
                    .clamp(0.0, 1.0);
            }
        } else {
            buf[3 * plane..6 * plane].fill(NEUTRAL_RESIDUAL_VAL);
        }

        let tensor = Tensor::from_shape(&[1, 6, DET_IMG_SIZE, DET_IMG_SIZE], &buf)
            .map_err(|e| format!("detector tensor shape failed: {e}"))?;
        let mut state = self
            .detector_state
            .lock()
            .map_err(|_| "detector mutex poisoned".to_string())?;
        let outputs = state
            .run(tvec!(tensor.into()))
            .map_err(|e| format!("detector inference failed: {e}"))?;
        let view = outputs[0]
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("detector output view failed: {e}"))?;
        let out = view
            .as_slice()
            .ok_or_else(|| "detector output non-contiguous".to_string())?;

        let hm_plane = DET_HM_SIZE * DET_HM_SIZE;
        if out.len() < 4 * hm_plane {
            return Err(format!(
                "detector output len {} < {}",
                out.len(),
                4 * hm_plane
            ));
        }

        let mut hm = vec![0.0f32; hm_plane];
        for i in 0..hm_plane {
            hm[i] = sigmoid(out[i]);
        }

        let sx = orig_w / DET_IMG_SIZE as f32;
        let sy = orig_h / DET_IMG_SIZE as f32;

        // 3x3 local maximum suppression matching Python `decode_detector_output`
        let mut raw_peaks: Vec<DetectedPeak> = Vec::with_capacity(24);
        for y in 0..DET_HM_SIZE {
            for x in 0..DET_HM_SIZE {
                let idx = y * DET_HM_SIZE + x;
                let v = hm[idx];
                if v < score_thresh {
                    continue;
                }
                let mut is_max = true;
                for dy in -1i32..=1 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= DET_HM_SIZE as i32 {
                        continue;
                    }
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= DET_HM_SIZE as i32 {
                            continue;
                        }
                        if hm[ny as usize * DET_HM_SIZE + nx as usize] > v {
                            is_max = false;
                            break;
                        }
                    }
                    if !is_max {
                        break;
                    }
                }
                if !is_max {
                    continue;
                }
                let off_x = sigmoid(out[hm_plane + idx]) * 3.0 - 1.0;
                let off_y = sigmoid(out[2 * hm_plane + idx]) * 3.0 - 1.0;
                let scale_256 = (sigmoid(out[3 * hm_plane + idx]) * 40.0).clamp(13.0, 38.0);
                let cx = ((x as f32 + off_x) * DET_STRIDE * sx).clamp(4.0, orig_w - 4.0);
                let cy = ((y as f32 + off_y) * DET_STRIDE * sy).clamp(4.0, orig_h - 4.0);
                let icon_px = scale_256 * (0.5 * (sx + sy));
                raw_peaks.push(DetectedPeak {
                    cx,
                    cy,
                    icon_px,
                    det_score: v,
                });
            }
        }

        raw_peaks.sort_by(|a, b| b.det_score.total_cmp(&a.det_score));
        let min_dist_px = 5.8 * (0.5 * (sx + sy));
        let min_dist2 = min_dist_px * min_dist_px;
        let mut kept: Vec<DetectedPeak> = Vec::with_capacity(max_peaks);
        for cand in raw_peaks {
            if kept.iter().all(|k| {
                let dx = cand.cx - k.cx;
                let dy = cand.cy - k.cy;
                dx * dx + dy * dy >= min_dist2
            }) {
                kept.push(cand);
                if kept.len() >= max_peaks {
                    break;
                }
            }
        }
        Ok(kept)
    }

    /// Full Option A pass:
    /// 1. Detect all hero icon centers on the minimap (`minimap_detector.onnx`)
    /// 2. Encode each detected crop via shared Siamese encoder (`icon_encoder.onnx`)
    /// 3. Solve exact 1-to-1 optimal assignment over `{alive enemies} ∪ {allies}`
    #[allow(clippy::too_many_arguments)]
    pub fn detect_and_match(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        alive_enemy_ids: &[u32],
        enemy_gallery: &NeuralHeroGallery,
        ally_ids: &[u32],
        ally_gallery: &NeuralHeroGallery,
        icon_px_override: Option<f32>,
        calibrated_icon_px: Option<f32>,
        det_thresh: f32,
        cos_thresh: f32,
        joint_thresh: f32,
    ) -> Result<NeuralFrameMatches, String> {
        let peaks = self.detect_peaks(minimap, backdrop, det_thresh, 14)?;
        if peaks.is_empty() {
            return Ok(NeuralFrameMatches::default());
        }

        // Build unified roster: enemies first, then distinct known allies
        let mut roster: Vec<(u32, bool)> =
            Vec::with_capacity(alive_enemy_ids.len() + ally_ids.len());
        for &eid in alive_enemy_ids {
            if eid > 0 && !roster.iter().any(|&(h, _)| h == eid) {
                roster.push((eid, true));
            }
        }
        for &aid in ally_ids {
            if aid > 0 && !roster.iter().any(|&(h, _)| h == aid) {
                roster.push((aid, false));
            }
        }
        if roster.is_empty() {
            return Ok(NeuralFrameMatches {
                peaks,
                ..Default::default()
            });
        }

        // Encode every detected peak crop once (clamp oversized 2-hero clump scale predictions
        // tightly around calibrated/default hero icon diameter so overlapping faces stay sharp)
        let default_px = (minimap.width() as f32 * 0.0833).clamp(16.0, 32.0);
        let ref_px = calibrated_icon_px.unwrap_or(default_px);
        let mut peak_embs: Vec<[f32; EMB_DIM]> = Vec::with_capacity(peaks.len());
        for p in &peaks {
            let sz = if let Some(ov) = icon_px_override {
                ov
            } else {
                p.icon_px.clamp(ref_px * 0.76, ref_px * 1.06)
            };
            let emb = self.encode_minimap_crop(minimap, p.cx, p.cy, sz)?;
            peak_embs.push(emb);
        }

        // Similarity matrix [peaks.len()][roster.len()] + joint (det + cos) Hungarian weights.
        // Only edges passing BOTH `cos_thresh` AND `joint_thresh` enter the bipartite graph so
        // weak clutter peaks can NEVER bribe a real hero off its true peak!
        let n_peaks = peaks.len();
        let n_roster = roster.len();
        let mut sim = vec![vec![-1.0f32; n_roster]; n_peaks];
        let mut match_w = vec![vec![-1.0f32; n_roster]; n_peaks];
        for (pi, q_emb) in peak_embs.iter().enumerate() {
            let det_s = peaks[pi].det_score;
            for (ri, &(hid, is_enemy)) in roster.iter().enumerate() {
                let s = if is_enemy {
                    enemy_gallery.max_sim_for_hero(hid, q_emb)
                } else {
                    ally_gallery.max_sim_for_hero(hid, q_emb)
                };
                sim[pi][ri] = s;
                let joint = 0.35 * det_s + 0.65 * s;
                if s >= cos_thresh && joint >= joint_thresh {
                    match_w[pi][ri] = 0.25 * det_s + 0.75 * s;
                }
            }
        }

        // Exact maximum-weight bipartite matching (Hungarian / Kuhn-Munkres)
        let pairs = max_weight_bipartite_matching(&match_w, 0.30);

        let mut used_peaks = vec![false; n_peaks];
        let mut used_roster = vec![false; n_roster];
        let mut enemies = Vec::new();
        let mut allies = Vec::new();
        for (pi, ri) in pairs {
            let cos_sim = sim[pi][ri];
            if cos_sim < cos_thresh {
                continue;
            }
            used_peaks[pi] = true;
            used_roster[ri] = true;
            let second_best = sim[pi]
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != ri)
                .map(|(_, &v)| v)
                .fold(-1.0f32, f32::max);
            let best_ally_cos = sim[pi]
                .iter()
                .enumerate()
                .filter(|&(j, _)| !roster[j].1)
                .map(|(_, &v)| v)
                .fold(-1.0f32, f32::max);
            let (hid, is_enemy) = roster[ri];
            let p = peaks[pi];
            let hit = NeuralMatchHit {
                hero_id: hid,
                cx: p.cx,
                cy: p.cy,
                icon_px: p.icon_px,
                det_score: p.det_score,
                cos_sim,
                second_best_cos: second_best,
                best_ally_cos,
            };
            if is_enemy {
                enemies.push(hit);
            } else {
                allies.push(hit);
            }
        }

        // Collect best unclaimed enemy snap candidate for each unmatched alive enemy.
        // A 3-6px shifted peak can drop pre-snap cosine into [0.34, 0.44] even when the
        // true snapped center scores >0.90; caller verifies post-snap `best_snap >= 0.56`
        // AND `new_cos >= 0.70` so clutter peaks are rejected with zero FPs.
        let snap_floor = (cos_thresh - 0.10).max(0.32);
        let mut snap_candidates = Vec::new();
        for (ri, &(hid, is_enemy)) in roster.iter().enumerate() {
            if !is_enemy || used_roster[ri] {
                continue;
            }
            let mut best_pi = None;
            let mut best_cos = snap_floor;
            for pi in 0..n_peaks {
                if !used_peaks[pi] && sim[pi][ri] >= best_cos {
                    best_cos = sim[pi][ri];
                    best_pi = Some(pi);
                }
            }
            if let Some(pi) = best_pi {
                let p = peaks[pi];
                let second_best = sim[pi]
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != ri)
                    .map(|(_, &v)| v)
                    .fold(-1.0f32, f32::max);
                let best_ally_cos = sim[pi]
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| !roster[j].1)
                    .map(|(_, &v)| v)
                    .fold(-1.0f32, f32::max);
                snap_candidates.push(NeuralMatchHit {
                    hero_id: hid,
                    cx: p.cx,
                    cy: p.cy,
                    icon_px: p.icon_px,
                    det_score: p.det_score,
                    cos_sim: best_cos,
                    second_best_cos: second_best,
                    best_ally_cos,
                });
            }
        }

        Ok(NeuralFrameMatches {
            peaks,
            enemies,
            allies,
            snap_candidates,
        })
    }
}

/// Exact Kuhn-Munkres (Hungarian) maximum-weight partial bipartite matching.
/// Entries below `min_weight` are treated as zero-value dummy matches so low-similarity
/// pairs never block better assignments or force bogus matches.
fn max_weight_bipartite_matching(weights: &[Vec<f32>], min_weight: f32) -> Vec<(usize, usize)> {
    let rows = weights.len();
    let cols = weights.first().map(|r| r.len()).unwrap_or(0);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let n = rows.max(cols);
    // Convert to non-negative cost matrix (minimize cost = max_w - w_clamped)
    let mut max_w = 0.0f64;
    for row in weights.iter().take(rows) {
        for &w in row.iter().take(cols) {
            let v = if w >= min_weight {
                (w - min_weight + 0.05) as f64
            } else {
                0.0
            };
            if v > max_w {
                max_w = v;
            }
        }
    }
    if max_w <= 0.0 {
        return Vec::new();
    }

    let mut cost = vec![vec![max_w; n + 1]; n + 1];
    for r in 0..rows {
        for c in 0..cols {
            let v = if weights[r][c] >= min_weight {
                (weights[r][c] - min_weight + 0.05) as f64
            } else {
                0.0
            };
            cost[r + 1][c + 1] = max_w - v;
        }
    }

    // Classic O(n^3) Jonker-Volgenant / Hungarian potential algorithm (1-indexed)
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut result = Vec::new();
    for j in 1..=cols {
        let i = p[j];
        if i >= 1 && i <= rows && weights[i - 1][j - 1] >= min_weight {
            result.push((i - 1, j - 1));
        }
    }
    result
}

/// Helper to load VPK minimap icons for a set of hero IDs into a `NeuralHeroGallery`.
pub fn load_neural_gallery_for_heroes(
    engine: &NeuralMinimapEngine,
    hero_ids: &[u32],
) -> NeuralHeroGallery {
    let paths_map = crate::vpk::load_minimap_icon_paths_for_heroes(hero_ids);
    let mut loaded: Vec<(u32, RgbaImage)> = Vec::new();
    let mut seen_order: HashMap<u32, ()> = HashMap::new();
    for &hid in hero_ids {
        if hid == 0 || seen_order.contains_key(&hid) {
            continue;
        }
        seen_order.insert(hid, ());
        if let Some(paths) = paths_map.get(&hid) {
            for p in paths {
                if let Ok(img) = image::open(p) {
                    loaded.push((hid, img.to_rgba8()));
                }
            }
        }
    }
    NeuralHeroGallery::from_rgba_icons(engine, &loaded)
}
