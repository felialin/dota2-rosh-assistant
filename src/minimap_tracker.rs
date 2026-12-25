//! Live-match minimap computer-vision tracker and top-bar alive/dead state detector.
//!
//! Pure external read-only vision pipeline operating strictly on small local screen captures:
//! - Matches ONLY the 5 active enemy heroes (including VPK Arcana/Persona variants) using
//!   alpha-masked quantized ZNCC feature vectors (zero full-roster 125+ hero overhead).
//! - Extracts in the same minimap pass: 12 outer tower alive states, 3-lane creep fronts,
//!   a 32x32 ally vision mask (for negative-information fog decay), and the white camera
//!   viewport centroid (for double-click top-bar last-seen fallback calibration).
//! - Detects enemy alive/dead status from in-game top-bar portrait saturation/luminance.

use crate::config::{MinimapDetectorBackend, MinimapVisualMode, Side};
use crate::map_data::{MapGeometry742a, MapOverviewBounds, TacticalZoneId};
use crate::minimap_nn::{NeuralHeroGallery, NeuralMinimapEngine};
use crate::vpk;
use image::imageops::{crop_imm, resize, FilterType};
use image::RgbaImage;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const ICON_TW: u32 = 18;
const ICON_TH: u32 = 18;
const ICON_PIXELS: usize = (ICON_TW * ICON_TH) as usize;

// ============================================================================
// Alpha-Masked Joint-RGB Single-Pass Minimap Icon Feature Matcher
// ============================================================================

/// Pre-unpacked `18x18` f32 patch (computed once per candidate point and shared across all templates).
struct PatchF32 {
    luma: [f32; ICON_PIXELS],
    luma_sq: [f32; ICON_PIXELS],
    r: [f32; ICON_PIXELS],
    g: [f32; ICON_PIXELS],
    b: [f32; ICON_PIXELS],
    rgb_sum: [f32; ICON_PIXELS],
    rgb_sq: [f32; ICON_PIXELS],
}

impl PatchF32 {
    fn zeroed() -> Self {
        Self {
            luma: [0.0; ICON_PIXELS],
            luma_sq: [0.0; ICON_PIXELS],
            r: [0.0; ICON_PIXELS],
            g: [0.0; ICON_PIXELS],
            b: [0.0; ICON_PIXELS],
            rgb_sum: [0.0; ICON_PIXELS],
            rgb_sq: [0.0; ICON_PIXELS],
        }
    }
}

#[derive(Clone)]
struct IconFeature {
    hero_id: u32,
    /// Active template pixel indices and spatial weights `(pixel_idx_in_18x18, weight)` (for robust rescore).
    active_pixels: Vec<(u16, f32)>,
    /// Raw template RGB per active pixel (used by outlier-aware occlusion rescoring).
    tpl_rgb: Vec<[u8; 3]>,
    w_sum: f32,
    inv_w_sum: f32,
    /// Flat contiguous `18x18` arrays (`0.0` outside active mask) so `score_patch_f32`
    /// auto-vectorizes with zero bounds checks or indirect gathers.
    w_arr: [f32; ICON_PIXELS],
    gray_w_arr: [f32; ICON_PIXELS],
    r_w_arr: [f32; ICON_PIXELS],
    g_w_arr: [f32; ICON_PIXELS],
    b_w_arr: [f32; ICON_PIXELS],
}

impl IconFeature {
    fn from_template_image(hero_id: u32, img: &RgbaImage) -> Option<Self> {
        let small = if img.width() == ICON_TW && img.height() == ICON_TH {
            img.clone()
        } else {
            resize(img, ICON_TW, ICON_TH, FilterType::Triangle)
        };
        let raw = small.as_raw();
        let cx = (ICON_TW as f32 - 1.0) * 0.5;
        let cy = (ICON_TH as f32 - 1.0) * 0.5;
        let max_r = (ICON_TW.min(ICON_TH) as f32) * 0.45;

        let mut active_pixels = Vec::new();
        // Prefer opaque interior pixels (`a >= 128`) so semi-transparent border pixels blended
        // against varying map terrain or player-colored arrows do not dilute template correlation.
        for alpha_floor in [128u8, 96u8] {
            active_pixels.clear();
            for y in 0..ICON_TH {
                for x in 0..ICON_TW {
                    let idx = (y * ICON_TW + x) as usize;
                    let a = raw[idx * 4 + 3];
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let r = (dx * dx + dy * dy).sqrt();
                    if a >= alpha_floor && r <= max_r {
                        let w = if r <= max_r * 0.65 { 1.25f32 } else { 1.0f32 };
                        active_pixels.push((idx as u16, w));
                    }
                }
            }
            if active_pixels.len() >= 48 {
                break;
            }
        }
        if active_pixels.len() < 32 {
            active_pixels.clear();
            for y in 0..ICON_TH {
                for x in 0..ICON_TW {
                    let idx = (y * ICON_TW + x) as usize;
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    if (dx * dx + dy * dy).sqrt() <= max_r {
                        active_pixels.push((idx as u16, 1.0));
                    }
                }
            }
        }
        if active_pixels.len() < 16 {
            return None;
        }

        let w_sum: f32 = active_pixels.iter().map(|&(_, w)| w).sum();
        if w_sum <= 1e-6 {
            return None;
        }
        let inv_w_sum = 1.0 / w_sum;

        let mut g_sum = 0.0f32;
        let mut rgb_sum = 0.0f32;
        let mut tpl_rgb = Vec::with_capacity(active_pixels.len());
        for &(idx, w) in &active_pixels {
            let p = (idx as usize) * 4;
            let rb = raw[p];
            let gb = raw[p + 1];
            let bb = raw[p + 2];
            tpl_rgb.push([rb, gb, bb]);
            let r = rb as f32;
            let gr = gb as f32;
            let b = bb as f32;
            let luma = 0.299 * r + 0.587 * gr + 0.114 * b;
            g_sum += luma * w;
            rgb_sum += (r + gr + b) * w;
        }
        let gm = g_sum * inv_w_sum;
        // Joint RGB mean across all 3 channels preserves true chromaticity/hue!
        let rgb_m = rgb_sum * (inv_w_sum / 3.0);

        let mut gray_u = Vec::with_capacity(active_pixels.len());
        let mut rgb_u = Vec::with_capacity(active_pixels.len() * 3);
        let mut g_norm2 = 0.0f32;
        let mut rgb_norm2 = 0.0f32;
        for &(idx, w) in &active_pixels {
            let p = (idx as usize) * 4;
            let r = raw[p] as f32;
            let gr = raw[p + 1] as f32;
            let b = raw[p + 2] as f32;
            let luma = 0.299 * r + 0.587 * gr + 0.114 * b;
            let sw = w.sqrt();

            let gv = (luma - gm) * sw;
            gray_u.push(gv);
            g_norm2 += gv * gv;

            let rv = (r - rgb_m) * sw;
            let grv = (gr - rgb_m) * sw;
            let bv = (b - rgb_m) * sw;
            rgb_u.push(rv);
            rgb_u.push(grv);
            rgb_u.push(bv);
            rgb_norm2 += rv * rv + grv * grv + bv * bv;
        }
        if g_norm2 < 25.0 || rgb_norm2 < 75.0 {
            return None;
        }
        let g_inv = 1.0 / g_norm2.sqrt();
        let rgb_inv = 1.0 / rgb_norm2.sqrt();

        let mut w_arr = [0.0f32; ICON_PIXELS];
        let mut gray_w_arr = [0.0f32; ICON_PIXELS];
        let mut r_w_arr = [0.0f32; ICON_PIXELS];
        let mut g_w_arr = [0.0f32; ICON_PIXELS];
        let mut b_w_arr = [0.0f32; ICON_PIXELS];
        for (i, &(idx, w)) in active_pixels.iter().enumerate() {
            let k = idx as usize;
            let sw = w.sqrt();
            w_arr[k] = w;
            gray_w_arr[k] = gray_u[i] * g_inv * sw;
            r_w_arr[k] = rgb_u[i * 3] * rgb_inv * sw;
            g_w_arr[k] = rgb_u[i * 3 + 1] * rgb_inv * sw;
            b_w_arr[k] = rgb_u[i * 3 + 2] * rgb_inv * sw;
        }

        Some(Self {
            hero_id,
            active_pixels,
            tpl_rgb,
            w_sum,
            inv_w_sum,
            w_arr,
            gray_w_arr,
            r_w_arr,
            g_w_arr,
            b_w_arr,
        })
    }

    /// Single-pass SIMD-friendly contiguous joint-RGB + luminance masked ZNCC.
    #[inline]
    fn score_patch_f32(&self, patch: &PatchF32) -> f32 {
        let mut g_sum = 0.0f32;
        let mut g_sq = 0.0f32;
        let mut g_dot = 0.0f32;

        let mut rgb_sum = 0.0f32;
        let mut rgb_sq = 0.0f32;
        let mut rgb_dot = 0.0f32;

        for k in 0..ICON_PIXELS {
            let w = self.w_arr[k];
            let luma = patch.luma[k];
            g_sum += w * luma;
            g_sq += w * patch.luma_sq[k];
            g_dot += luma * self.gray_w_arr[k];

            rgb_sum += w * patch.rgb_sum[k];
            rgb_sq += w * patch.rgb_sq[k];
            rgb_dot += patch.r[k] * self.r_w_arr[k]
                + patch.g[k] * self.g_w_arr[k]
                + patch.b[k] * self.b_w_arr[k];
        }

        let gm = g_sum * self.inv_w_sum;
        let g_norm2 = g_sq - gm * gm * self.w_sum;
        let rgb_m = rgb_sum * (self.inv_w_sum / 3.0);
        let rgb_norm2 = rgb_sq - 3.0 * rgb_m * rgb_m * self.w_sum;
        if g_norm2 < 25.0 || rgb_norm2 < 75.0 {
            return -1.0;
        }
        0.65 * (rgb_dot / rgb_norm2.sqrt()) + 0.35 * (g_dot / g_norm2.sqrt())
    }

    /// Outlier-aware ZNCC used only on refined peaks that may be partially crossed by the white
    /// camera viewport border, a lane creep dot, or a ping highlight. Excludes clear UI occluder
    /// pixels that disagree with the template, requiring >=64% unoccluded template coverage.
    fn score_patch_f32_robust(&self, patch: &PatchF32) -> f32 {
        let mut kept = 0usize;
        let mut excluded = 0usize;
        let mut w_sum = 0.0f32;
        let mut pg_sum = 0.0f32;
        let mut tg_sum = 0.0f32;
        let mut prgb_sum = 0.0f32;
        let mut trgb_sum = 0.0f32;

        let is_occluder = |pr: f32, pg: f32, pb: f32, tpl: [u8; 3]| -> bool {
            let pmin = pr.min(pg).min(pb);
            let pmax = pr.max(pg).max(pb);
            let tr = tpl[0] as f32;
            let tg = tpl[1] as f32;
            let tb = tpl[2] as f32;
            let t_luma = 0.299 * tr + 0.587 * tg + 0.114 * tb;
            // Bright white camera box / ping flare over non-white face pixels
            if pmin >= 216.0 && (pmax - pmin) <= 26.0 && t_luma < 185.0 {
                return true;
            }
            // Vivid neon red creep / building / enemy Watcher / ping over non-red face pixels
            if pr >= 200.0
                && (pr - pg) >= 95.0
                && (pr - pb) >= 95.0
                && !(tr >= 180.0 && (tr - tg) >= 75.0 && (tr - tb) >= 75.0)
            {
                return true;
            }
            // Vivid neon green ally creep / ward / ally Watcher over non-green face pixels
            if pg >= 200.0
                && (pg - pr) >= 95.0
                && (pg - pb) >= 95.0
                && !(tg >= 180.0 && (tg - tr) >= 75.0 && (tg - tb) >= 75.0)
            {
                return true;
            }
            // Bright cyan/blue Watcher eye or ping glow over non-blue face pixels
            if pb >= 205.0
                && pg >= 150.0
                && (pb - pr) >= 85.0
                && !(tb >= 165.0 && (tb - tr) >= 55.0)
            {
                return true;
            }
            false
        };

        for (i, &(idx, w)) in self.active_pixels.iter().enumerate() {
            let k = idx as usize;
            let pr = patch.r[k];
            let pg = patch.g[k];
            let pb = patch.b[k];
            let tpl = self.tpl_rgb[i];
            if is_occluder(pr, pg, pb, tpl) {
                excluded += 1;
                continue;
            }
            let tr = tpl[0] as f32;
            let tg = tpl[1] as f32;
            let tb = tpl[2] as f32;
            let tluma = 0.299 * tr + 0.587 * tg + 0.114 * tb;
            kept += 1;
            w_sum += w;
            pg_sum += w * patch.luma[k];
            tg_sum += w * tluma;
            prgb_sum += w * (pr + pg + pb);
            trgb_sum += w * (tr + tg + tb);
        }

        if excluded == 0 || kept < 44 || kept * 100 < self.active_pixels.len() * 60 || w_sum <= 1e-6
        {
            return f32::NEG_INFINITY;
        }

        let inv_w = 1.0 / w_sum;
        let pg_m = pg_sum * inv_w;
        let tg_m = tg_sum * inv_w;
        let prgb_m = prgb_sum * (inv_w / 3.0);
        let trgb_m = trgb_sum * (inv_w / 3.0);

        let mut pg_n2 = 0.0f32;
        let mut tg_n2 = 0.0f32;
        let mut g_dot = 0.0f32;
        let mut prgb_n2 = 0.0f32;
        let mut trgb_n2 = 0.0f32;
        let mut rgb_dot = 0.0f32;

        for (i, &(idx, w)) in self.active_pixels.iter().enumerate() {
            let k = idx as usize;
            let pr = patch.r[k];
            let pg = patch.g[k];
            let pb = patch.b[k];
            let tpl = self.tpl_rgb[i];
            if is_occluder(pr, pg, pb, tpl) {
                continue;
            }
            let tr = tpl[0] as f32;
            let tg = tpl[1] as f32;
            let tb = tpl[2] as f32;
            let tluma = 0.299 * tr + 0.587 * tg + 0.114 * tb;

            let dpg = patch.luma[k] - pg_m;
            let dtg = tluma - tg_m;
            pg_n2 += w * dpg * dpg;
            tg_n2 += w * dtg * dtg;
            g_dot += w * dpg * dtg;

            let dpr = pr - prgb_m;
            let dpgc = pg - prgb_m;
            let dpb = pb - prgb_m;
            let dtr = tr - trgb_m;
            let dtgc = tg - trgb_m;
            let dtb = tb - trgb_m;
            prgb_n2 += w * (dpr * dpr + dpgc * dpgc + dpb * dpb);
            trgb_n2 += w * (dtr * dtr + dtgc * dtgc + dtb * dtb);
            rgb_dot += w * (dpr * dtr + dpgc * dtgc + dpb * dtb);
        }

        if pg_n2 < 25.0 || tg_n2 < 25.0 || prgb_n2 < 75.0 || trgb_n2 < 75.0 {
            return f32::NEG_INFINITY;
        }
        let score =
            0.65 * (rgb_dot / (prgb_n2 * trgb_n2).sqrt()) + 0.35 * (g_dot / (pg_n2 * tg_n2).sqrt());
        score * 0.97
    }
}

/// Zero-allocation nearest-neighbor sampler unpacking directly to `PatchF32`.
#[inline]
fn sample_patch_f32_nearest(
    minimap: &RgbaImage,
    cx: f32,
    cy: f32,
    side_px: f32,
    out: &mut PatchF32,
) {
    let w = minimap.width() as usize;
    let h = minimap.height() as usize;
    let max_x = (w.saturating_sub(1)) as i32;
    let max_y = (h.saturating_sub(1)) as i32;
    let side = side_px.max(8.0);
    let x0 = (cx - side * 0.5).clamp(0.0, (w as f32 - side).max(0.0));
    let y0 = (cy - side * 0.5).clamp(0.0, (h as f32 - side).max(0.0));
    let step = side / (ICON_TW as f32);
    let raw = minimap.as_raw();

    let mut xs = [0usize; ICON_TW as usize];
    for (tx, slot) in xs.iter_mut().enumerate() {
        *slot = ((x0 + (tx as f32 + 0.5) * step).floor() as i32).clamp(0, max_x) as usize;
    }
    let mut dst = 0usize;
    for ty in 0..ICON_TH as usize {
        let sy = ((y0 + (ty as f32 + 0.5) * step).floor() as i32).clamp(0, max_y) as usize;
        let row = sy * w;
        for &sx in &xs {
            let p = (row + sx) * 4;
            let r = raw[p] as f32;
            let g = raw[p + 1] as f32;
            let b = raw[p + 2] as f32;
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            out.r[dst] = r;
            out.g[dst] = g;
            out.b[dst] = b;
            out.luma[dst] = luma;
            out.luma_sq[dst] = luma * luma;
            out.rgb_sum[dst] = r + g + b;
            out.rgb_sq[dst] = r * r + g * g + b * b;
            dst += 1;
        }
    }
}

/// Zero-allocation bilinear sampler unpacking directly to `PatchF32`.
#[inline]
fn sample_patch_f32_bilinear(
    minimap: &RgbaImage,
    cx: f32,
    cy: f32,
    side_px: f32,
    out: &mut PatchF32,
) {
    let w = minimap.width() as usize;
    let h = minimap.height() as usize;
    let max_x = (w.saturating_sub(1)) as i32;
    let max_y = (h.saturating_sub(1)) as i32;
    let side = side_px.max(8.0);
    let x0 = (cx - side * 0.5).clamp(0.0, (w as f32 - side).max(0.0));
    let y0 = (cy - side * 0.5).clamp(0.0, (h as f32 - side).max(0.0));
    let step = side / (ICON_TW as f32);
    let raw = minimap.as_raw();

    let mut x_tabs = [(0usize, 0usize, 0.0f32); ICON_TW as usize];
    for (tx, slot) in x_tabs.iter_mut().enumerate() {
        let fx = x0 + (tx as f32 + 0.5) * step - 0.5;
        let ix0 = (fx.floor() as i32).clamp(0, max_x);
        let ix1 = (ix0 + 1).clamp(0, max_x);
        let frac = (fx - ix0 as f32).clamp(0.0, 1.0);
        *slot = (ix0 as usize, ix1 as usize, frac);
    }

    let mut dst = 0usize;
    for ty in 0..ICON_TH as usize {
        let fy = y0 + (ty as f32 + 0.5) * step - 0.5;
        let iy0 = (fy.floor() as i32).clamp(0, max_y);
        let iy1 = (iy0 + 1).clamp(0, max_y);
        let wy = (fy - iy0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - wy;
        let row0 = (iy0 as usize) * w;
        let row1 = (iy1 as usize) * w;
        for &(ix0, ix1, wx) in &x_tabs {
            let wx0 = 1.0 - wx;
            let p00 = (row0 + ix0) * 4;
            let p10 = (row0 + ix1) * 4;
            let p01 = (row1 + ix0) * 4;
            let p11 = (row1 + ix1) * 4;
            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;
            let r = raw[p00] as f32 * w00
                + raw[p10] as f32 * w10
                + raw[p01] as f32 * w01
                + raw[p11] as f32 * w11;
            let g = raw[p00 + 1] as f32 * w00
                + raw[p10 + 1] as f32 * w10
                + raw[p01 + 1] as f32 * w01
                + raw[p11 + 1] as f32 * w11;
            let b = raw[p00 + 2] as f32 * w00
                + raw[p10 + 2] as f32 * w10
                + raw[p01 + 2] as f32 * w01
                + raw[p11 + 2] as f32 * w11;
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            out.r[dst] = r;
            out.g[dst] = g;
            out.b[dst] = b;
            out.luma[dst] = luma;
            out.luma_sq[dst] = luma * luma;
            out.rgb_sum[dst] = r + g + b;
            out.rgb_sq[dst] = r * r + g * g + b * b;
            dst += 1;
        }
    }
}

/// Lightweight matcher containing ONLY the 5 active enemy heroes for the current match.
pub struct MinimapIconMatcher {
    templates: Vec<IconFeature>,
    raw_icons: Vec<(u32, RgbaImage)>,
    enemy_ids: Vec<u32>,
}

impl MinimapIconMatcher {
    pub fn load_for_enemies(enemy_hero_ids: &[u32]) -> Self {
        let paths_map = vpk::load_minimap_icon_paths_for_heroes(enemy_hero_ids);
        let mut templates = Vec::new();
        let mut raw_icons = Vec::new();
        for (&hero_id, paths) in &paths_map {
            for p in paths {
                if let Ok(img) = image::open(p) {
                    let rgba = img.to_rgba8();
                    if let Some(feat) = IconFeature::from_template_image(hero_id, &rgba) {
                        templates.push(feat);
                    }
                    raw_icons.push((hero_id, rgba));
                }
            }
        }
        Self {
            templates,
            raw_icons,
            enemy_ids: enemy_hero_ids
                .iter()
                .copied()
                .filter(|&id| id > 0)
                .collect(),
        }
    }

    pub fn from_in_memory_icons(icons: &[(u32, RgbaImage)]) -> Self {
        let mut templates = Vec::new();
        let mut raw_icons = Vec::new();
        let mut enemy_ids = Vec::new();
        for (hero_id, img) in icons {
            if let Some(feat) = IconFeature::from_template_image(*hero_id, img) {
                templates.push(feat);
            }
            if *hero_id > 0 {
                raw_icons.push((*hero_id, img.clone()));
                if !enemy_ids.contains(hero_id) {
                    enemy_ids.push(*hero_id);
                }
            }
        }
        Self {
            templates,
            raw_icons,
            enemy_ids,
        }
    }

    pub fn raw_icons(&self) -> &[(u32, RgbaImage)] {
        &self.raw_icons
    }

    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    pub fn enemy_ids(&self) -> &[u32] {
        &self.enemy_ids
    }

    /// Zero-allocation scoring of a pre-unpacked `PatchF32` against a slice of alive enemy IDs.
    #[inline]
    fn score_patch_for_enemies(
        &self,
        patch: &PatchF32,
        alive_enemies: &[u32],
        out_scores: &mut [f32],
    ) {
        out_scores.fill(f32::NEG_INFINITY);
        for tpl in &self.templates {
            if let Some(pos) = alive_enemies.iter().position(|&id| id == tpl.hero_id) {
                let s = tpl.score_patch_f32(patch);
                if s > out_scores[pos] {
                    out_scores[pos] = s;
                }
            }
        }
    }

    /// Zero-allocation scoring of a pre-unpacked `PatchF32` for one specific enemy hero.
    #[inline]
    fn score_patch_for_hero(&self, patch: &PatchF32, hero_id: u32) -> f32 {
        let mut best = f32::NEG_INFINITY;
        for tpl in &self.templates {
            if tpl.hero_id == hero_id {
                let s = tpl.score_patch_f32(patch);
                if s > best {
                    best = s;
                }
            }
        }
        best
    }

    /// Evaluates standard + outlier-aware occlusion ZNCC for one hero at a refined candidate.
    #[inline]
    fn score_patch_for_hero_robust(&self, patch: &PatchF32, hero_id: u32) -> f32 {
        let mut best = f32::NEG_INFINITY;
        for tpl in &self.templates {
            if tpl.hero_id == hero_id {
                let s = tpl.score_patch_f32(patch);
                if s > best {
                    best = s;
                }
                if (0.38..0.74).contains(&s) {
                    let rs = tpl.score_patch_f32_robust(patch);
                    if rs > best {
                        best = rs;
                    }
                }
            }
        }
        best
    }

    /// Returns the highest ZNCC score across all templates loaded in this matcher.
    #[inline]
    fn best_score_patch(&self, patch: &PatchF32) -> f32 {
        let mut best = f32::NEG_INFINITY;
        for tpl in &self.templates {
            let s = tpl.score_patch_f32(patch);
            if s > best {
                best = s;
            }
        }
        best
    }
}

pub use rosh_core::vision::*;

// ============================================================================
// Main MinimapTracker Stateful Engine
// ============================================================================

/// Maximum age (seconds) for a 2-frame spatial confirmation candidate before expiring.
const PENDING_CONFIRM_TTL_SECS: f32 = 3.5;

#[derive(Debug, Clone, Copy)]
struct PendingEnemyConfirm {
    world: [f32; 2],
    seen_at: Instant,
}

impl PendingEnemyConfirm {
    #[inline]
    fn matches(&self, world: [f32; 2], now: Instant, max_dist_world: f32) -> bool {
        now.duration_since(self.seen_at).as_secs_f32() <= PENDING_CONFIRM_TTL_SECS
            && ((self.world[0] - world[0]).powi(2) + (self.world[1] - world[1]).powi(2)).sqrt()
                <= max_dist_world
    }
}

struct CachedBackdrop {
    width: u32,
    height: u32,
    live_hud_block_projection: bool,
    image: RgbaImage,
}

struct ConfirmedCandidate {
    hero_id: u32,
    score: f32,
    uv: [f32; 2],
    icon_px: f32,
    fg_ratio: f32,
    enemy_ring: usize,
    player_color_ring: usize,
}

pub struct MinimapTracker {
    ally_side: Side,
    visual_mode: MinimapVisualMode,
    detector_backend: MinimapDetectorBackend,
    icon_px_override: Option<f32>,
    /// Online EMA-calibrated hero icon diameter learned from strong live detections when
    /// `icon_px_override` is `None` (adapts automatically to custom `dota_minimap_hero_size`).
    calibrated_icon_px: Option<f32>,
    matcher: MinimapIconMatcher,
    /// Optional pure-Rust `tract-onnx` Option A engine + zero-shot Siamese galleries.
    neural_engine: Option<Arc<NeuralMinimapEngine>>,
    neural_enemy_gallery: NeuralHeroGallery,
    neural_ally_gallery: NeuralHeroGallery,
    /// Optional matcher for all known allied heroes so enemy candidates standing next to
    /// green ally creeps/wards are never dropped while true allied hero icons are rejected cleanly.
    ally_matcher: MinimapIconMatcher,
    /// Optional lightweight matcher for the 2–3 allied Pos 1/2/3 core heroes (excludes Pos 4/5).
    ally_core_matcher: MinimapIconMatcher,
    /// Optional 7.42a static minimap background resized on demand for foreground subtraction.
    static_backdrop: Option<RgbaImage>,
    /// Cached backdrop cropped/resized/aligned so we do not resample the overview texture per frame.
    cached_scaled_bg: Option<CachedBackdrop>,
    /// Auto-calibrated `(dx, dy)` pixel shift aligning `static_backdrop` to the live capture's
    /// `#minimap_block` bezel/offset (stays `(0, 0)` on exact bezel-free frames).
    calibrated_bg_shift: Option<(i32, i32)>,
    /// Most recent captured minimap frame for 10 Hz frame-to-frame transient flash detection
    /// (catches split-second Watcher captures / wave clears without raising static-terrain FPs).
    prev_minimap: Option<RgbaImage>,
    /// Monotonic tower alive state (once destroyed for 5 consecutive frames, stays false).
    tower_alive: HashMap<String, bool>,
    tower_dead_votes: HashMap<String, u8>,
    /// Per-enemy tracked motion and alive state.
    pub enemies: HashMap<u32, TrackedEnemyMotion>,
    /// 1-frame medium-confidence occluded candidate buffer (confirmed on 2nd consistent frame).
    pending_confirm: HashMap<u32, PendingEnemyConfirm>,
    /// Previous lane creep progress for velocity estimation.
    prev_lane_progress: [Option<(f32, i32)>; 3],
    /// Previous white camera box centroid (used to detect double-click topbar jump).
    prev_camera_box_uv: Option<[f32; 2]>,
    last_frame_clock: Option<i32>,
    /// Wall-clock sample time for motion vectors. GSI's game clock is whole-second precision,
    /// which makes sub-second minimap movement look 2–3x slower when used as a velocity delta.
    last_frame_wall: Option<Instant>,
    /// Processed minimap frame counter (used to cadence fallback alternate-scale probes).
    frame_counter: u64,
    /// True for live Dota 2 `#minimap_block` captures (applies Valve's 260-in-244 overflow projection).
    live_hud_block_projection: bool,
    /// Auto-calibrated team color polarity on the minimap (`true` = Radiant green / Dire red,
    /// which holds for Radiant live play, Team-Colors mode, and Watch Live / Spectator mode).
    radiant_is_green: bool,
    /// Evidence counts distinguishing `dota_minimap_simple_colors = true` (team red/green arrows)
    /// from `false` (10-slot player colors) so green wards / brown camps / HUD bezels never spoof
    /// player-color halos during simple-color sessions.
    team_halo_votes: u16,
    player_halo_votes: u16,
    /// Known hero world positions (local `self_hero` from official Valve GSI; in spectator mode,
    /// public spectator heroes) excluded from same-team lane creep pixel scans so hero icons/arrows
    /// on lanes never fake a lane creep front.
    known_hero_exclusions: Vec<(Side, [f32; 2])>,
}

impl MinimapTracker {
    pub fn new(
        ally_side: Side,
        enemy_hero_ids: &[u32],
        visual_mode: MinimapVisualMode,
        icon_px_override: Option<f32>,
        geom: &MapGeometry742a,
        backdrop_path: Option<&Path>,
    ) -> Self {
        let matcher = MinimapIconMatcher::load_for_enemies(enemy_hero_ids);
        let static_backdrop = backdrop_path.and_then(|p| image::open(p).ok().map(|i| i.to_rgba8()));
        let mut tracker = Self::with_matcher(
            ally_side,
            matcher,
            visual_mode,
            icon_px_override,
            geom,
            static_backdrop,
        );
        tracker.live_hud_block_projection = true;
        tracker
    }

    pub fn with_matcher(
        ally_side: Side,
        matcher: MinimapIconMatcher,
        visual_mode: MinimapVisualMode,
        icon_px_override: Option<f32>,
        geom: &MapGeometry742a,
        static_backdrop: Option<RgbaImage>,
    ) -> Self {
        let mut tower_alive = HashMap::new();
        for t in geom.outer_towers() {
            tower_alive.insert(t.entity_name.clone(), true);
        }
        let mut enemies = HashMap::new();
        for &hid in matcher.enemy_ids() {
            enemies.insert(hid, TrackedEnemyMotion::new(hid));
        }
        let neural_engine = NeuralMinimapEngine::global().ok();
        let neural_enemy_gallery = neural_engine
            .as_ref()
            .map(|eng| NeuralHeroGallery::from_rgba_icons(eng, matcher.raw_icons()))
            .unwrap_or_default();
        Self {
            ally_side,
            visual_mode,
            detector_backend: MinimapDetectorBackend::NeuralOnnx,
            icon_px_override,
            calibrated_icon_px: None,
            matcher,
            neural_engine,
            neural_enemy_gallery,
            neural_ally_gallery: NeuralHeroGallery::empty(),
            ally_matcher: MinimapIconMatcher::from_in_memory_icons(&[]),
            ally_core_matcher: MinimapIconMatcher::from_in_memory_icons(&[]),
            static_backdrop,
            cached_scaled_bg: None,
            calibrated_bg_shift: None,
            prev_minimap: None,
            tower_alive,
            tower_dead_votes: HashMap::new(),
            enemies,
            pending_confirm: HashMap::new(),
            prev_lane_progress: [None, None, None],
            prev_camera_box_uv: None,
            last_frame_clock: None,
            last_frame_wall: None,
            frame_counter: 0,
            live_hud_block_projection: false,
            radiant_is_green: ally_side == Side::Radiant,
            team_halo_votes: 0,
            player_halo_votes: 0,
            known_hero_exclusions: Vec::new(),
        }
    }

    /// Selects whether hero icon detection uses pure-Rust `tract-onnx` Option A (`NeuralOnnx`)
    /// or the legacy ZNCC template matcher (`LegacyZncc`).
    pub fn set_detector_backend(&mut self, backend: MinimapDetectorBackend) {
        self.detector_backend = backend;
    }

    #[inline]
    fn use_neural_backend(&self) -> bool {
        self.detector_backend == MinimapDetectorBackend::NeuralOnnx
            && self.neural_engine.is_some()
            && !self.neural_enemy_gallery.is_empty()
    }

    /// Loads minimap templates for all known allied heroes so candidate scoring can tell an
    /// allied hero apart from an enemy hero standing next to green ally creeps/wards/towers.
    pub fn set_ally_hero_ids(&mut self, ally_ids: &[u32]) {
        let filtered: Vec<u32> = ally_ids
            .iter()
            .copied()
            .filter(|id| *id > 0 && !self.matcher.enemy_ids().contains(id))
            .collect();
        self.ally_matcher = if filtered.is_empty() {
            MinimapIconMatcher::from_in_memory_icons(&[])
        } else {
            MinimapIconMatcher::load_for_enemies(&filtered)
        };
        self.neural_ally_gallery = self
            .neural_engine
            .as_ref()
            .map(|eng| NeuralHeroGallery::from_rgba_icons(eng, self.ally_matcher.raw_icons()))
            .unwrap_or_default();
    }

    /// Loads minimap templates for the 2–3 allied Pos 1/2/3 core heroes (excluding self & Pos 4/5)
    /// so the farming planner can detect when an allied core is already clearing a lane wave/camp.
    pub fn set_ally_core_ids(&mut self, ally_core_ids: &[u32]) {
        self.ally_core_matcher = if ally_core_ids.is_empty() {
            MinimapIconMatcher::from_in_memory_icons(&[])
        } else {
            MinimapIconMatcher::load_for_enemies(ally_core_ids)
        };
        if self.neural_ally_gallery.is_empty() && !self.ally_core_matcher.raw_icons().is_empty() {
            if let Some(eng) = self.neural_engine.as_ref() {
                self.neural_ally_gallery =
                    NeuralHeroGallery::from_rgba_icons(eng, self.ally_core_matcher.raw_icons());
            }
        }
    }

    /// Copies existing enemy tracking anchors across mid-match session rebuilds for shared heroes
    /// so missing timers and last-seen minimap positions are not wiped when the roster completes.
    pub fn carry_over_tracks(&mut self, prev: &MinimapTracker) {
        if self.calibrated_icon_px.is_none() {
            self.calibrated_icon_px = prev.calibrated_icon_px;
        }
        self.radiant_is_green = prev.radiant_is_green;
        for (hid, dst) in &mut self.enemies {
            if let Some(src) = prev.enemies.get(hid) {
                *dst = src.clone();
            }
        }
    }

    #[cfg(test)]
    pub fn set_ally_matcher_for_test(&mut self, matcher: MinimapIconMatcher) {
        self.neural_ally_gallery = self
            .neural_engine
            .as_ref()
            .map(|eng| NeuralHeroGallery::from_rgba_icons(eng, matcher.raw_icons()))
            .unwrap_or_default();
        self.ally_matcher = matcher;
    }

    #[inline]
    fn enemy_is_red(&self) -> bool {
        match self.ally_side.opposite() {
            Side::Radiant => !self.radiant_is_green,
            Side::Dire => self.radiant_is_green,
        }
    }

    #[inline]
    fn uses_simple_team_colors(&self) -> bool {
        self.team_halo_votes >= 2 && self.player_halo_votes == 0
    }

    #[inline]
    fn record_halo_color_mode(&mut self, score: f32, enemy_ring: usize, player_color_ring: usize) {
        if score >= 0.78 && enemy_ring >= 18 {
            self.team_halo_votes = self.team_halo_votes.saturating_add(1);
        } else if score >= 0.72 && enemy_ring < 6 && player_color_ring >= 14 {
            self.player_halo_votes = self.player_halo_votes.saturating_add(1);
        }
    }

    /// Updates known hero positions whose minimap icons should be masked out of same-team
    /// lane creep front detection (local GSI `self_hero` in live play; public heroes in spectator).
    pub fn set_known_hero_exclusions(&mut self, heroes: Vec<(Side, [f32; 2])>) {
        self.known_hero_exclusions = heroes;
    }

    #[cfg(test)]
    pub fn set_live_hud_projection(&mut self, enabled: bool) {
        self.live_hud_block_projection = enabled;
    }

    #[cfg(test)]
    pub fn debug_calibrated_icon_px(&self) -> Option<f32> {
        self.calibrated_icon_px
    }

    #[cfg(test)]
    pub fn debug_radiant_is_green(&self) -> bool {
        self.radiant_is_green
    }

    #[cfg(test)]
    pub fn debug_calibrated_bg_shift(&self) -> Option<(i32, i32)> {
        self.calibrated_bg_shift
    }

    /// Test-only exhaustive peak diagnostic for a single enemy hero across the full minimap
    /// (bypassing `active_cell` and thresholds) so live watch audits can pinpoint *exact* reasons
    /// for missed detections or cross-map false matches.
    #[cfg(test)]
    pub fn debug_top_peaks_for_hero(
        &self,
        minimap: &RgbaImage,
        geom: &MapGeometry742a,
        hid: u32,
        max_peaks: usize,
    ) -> Vec<String> {
        let w = minimap.width() as usize;
        let h = minimap.height() as usize;
        if w < 32 || h < 32 {
            return Vec::new();
        }
        let backdrop = self.cached_scaled_bg.as_ref().map(|c| &c.image);
        let enemy_side = self.ally_side.opposite();
        let enemy_is_red = self.enemy_is_red();
        let icon_px = self
            .icon_px_override
            .or(self.calibrated_icon_px)
            .unwrap_or_else(|| (w as f32 * 0.0833).clamp(16.0, 32.0));
        let alive_enemies: Vec<u32> = self
            .matcher
            .enemy_ids()
            .iter()
            .copied()
            .filter(|id| self.enemies.get(id).map(|e| e.alive).unwrap_or(true))
            .collect();
        const STEP: usize = 3;
        let gw = w.div_ceil(STEP);
        let gh = h.div_ceil(STEP);
        let active_cell = self.build_active_scan_mask(
            minimap,
            backdrop,
            &alive_enemies,
            enemy_side,
            enemy_is_red,
            STEP,
            7,
            2,
        );

        let mut patch = PatchF32::zeroed();
        let mut raw_peaks: Vec<(f32, f32, f32, bool)> = Vec::new();
        let margin_px = (icon_px * 0.30).max(7.0);
        for gy in 0..gh {
            let cy = (gy * STEP) as f32 + 1.5;
            if cy < margin_px || cy > h as f32 - margin_px {
                continue;
            }
            for gx in 0..gw {
                let cx = (gx * STEP) as f32 + 1.5;
                if cx < margin_px || cx > w as f32 - margin_px {
                    continue;
                }
                sample_patch_f32_nearest(minimap, cx, cy, icon_px, &mut patch);
                let sc = self.matcher.score_patch_for_hero(&patch, hid);
                if sc >= 0.38 {
                    raw_peaks.push((sc, cx, cy, active_cell[gy * gw + gx]));
                }
            }
        }
        raw_peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut chosen: Vec<(f32, f32, bool)> = Vec::new();
        for &(_, px, py, act) in &raw_peaks {
            if chosen
                .iter()
                .all(|&(ox, oy, _)| (ox - px).powi(2) + (oy - py).powi(2) >= 144.0)
            {
                chosen.push((px, py, act));
                if chosen.len() >= max_peaks {
                    break;
                }
            }
        }

        let mut out = Vec::new();
        let mut all_scores = vec![f32::NEG_INFINITY; alive_enemies.len()];
        let ei_in_all = alive_enemies.iter().position(|&id| id == hid).unwrap_or(0);
        for (px, py, in_act) in chosen {
            let mut best_sc = f32::NEG_INFINITY;
            let mut best_xy = [px, py];
            for dy in -3..=3 {
                let fy = (py + dy as f32).clamp(6.0, h as f32 - 6.0);
                for dx in -3..=3 {
                    let fx = (px + dx as f32).clamp(6.0, w as f32 - 6.0);
                    sample_patch_f32_bilinear(minimap, fx, fy, icon_px, &mut patch);
                    let sc = self.matcher.score_patch_for_hero(&patch, hid);
                    if sc > best_sc {
                        best_sc = sc;
                        best_xy = [fx, fy];
                    }
                }
            }
            sample_patch_f32_bilinear(minimap, best_xy[0], best_xy[1], icon_px, &mut patch);
            self.matcher
                .score_patch_for_enemies(&patch, &alive_enemies, &mut all_scores);
            let std_sc = all_scores.get(ei_in_all).copied().unwrap_or(best_sc);
            let rob_sc = self.matcher.score_patch_for_hero_robust(&patch, hid);
            let second_sc = all_scores
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != ei_in_all)
                .map(|(_, &s)| s)
                .fold(-1.0f32, f32::max);
            let ally_sc = if self.ally_matcher.template_count() > 0 {
                self.ally_matcher.best_score_patch(&patch)
            } else {
                -1.0
            };
            let (a_ring, e_ring, p_ring) = sample_halo_counts(
                minimap,
                backdrop,
                best_xy[0],
                best_xy[1],
                icon_px,
                enemy_side,
                enemy_is_red,
            );
            let fg =
                patch_foreground_change_ratio(minimap, backdrop, best_xy[0], best_xy[1], icon_px)
                    .unwrap_or(-1.0);
            let solid =
                inner_solid_team_ratio(minimap, best_xy[0], best_xy[1], icon_px, enemy_is_red);
            let [u_ov, v_ov] = self.img_to_ov_uv(best_xy[0] / w as f32, best_xy[1] / h as f32);
            let world = geom.overview.uv_to_world(u_ov, v_ov);
            let zone = geom.locate_zone(world[0], world[1]);
            out.push(format!(
                "px=({:.0},{:.0}) uv=({:.2},{:.2}) z={} std={:.2} rob={:.2} 2nd={:.2} ally={:.2} ring(a/e/p)={}/{}/{} fg={:.2} sol={:.2} act={}",
                best_xy[0], best_xy[1], u_ov, v_ov, zone.zh_name(),
                std_sc, rob_sc, second_sc, ally_sc, a_ring, e_ring, p_ring, fg, solid, in_act
            ));
        }
        out
    }

    #[inline]
    fn ov_to_img_uv(&self, u_ov: f32, v_ov: f32) -> [f32; 2] {
        if self.live_hud_block_projection {
            MapOverviewBounds::overview_uv_to_block_uv(u_ov, v_ov)
        } else {
            [u_ov, v_ov]
        }
    }

    #[inline]
    fn img_to_ov_uv(&self, u_img: f32, v_img: f32) -> [f32; 2] {
        if self.live_hud_block_projection {
            MapOverviewBounds::block_uv_to_overview_uv(u_img, v_img)
        } else {
            [u_img, v_img]
        }
    }

    /// Sets an enemy's alive/dead state from an authoritative public source (e.g., Valve GSI
    /// spectator top-bar telemetry). When `alive == true` and the hero is already alive, all
    /// fog-tracking anchors (`last_seen_uv`, `last_facing_world`, `missing_secs`) are preserved
    /// untouched so ghosted last-seen icons never flicker or disappear.
    pub fn set_enemy_alive_authoritative(
        &mut self,
        hero_id: u32,
        alive: bool,
        geom: &MapGeometry742a,
        clock_time: i32,
    ) {
        let Some(st) = self.enemies.get_mut(&hero_id) else {
            return;
        };
        if !alive {
            st.dead_votes = 3;
            st.alive_votes = 0;
            if st.alive {
                st.alive = false;
                st.visible_now = false;
                st.visible_streak_frames = 0;
                st.occlusion_grace_frames = 0;
                st.missing_secs = 0.0;
                st.velocity_world_per_sec = [0.0, 0.0];
                st.last_facing_world = None;
                st.last_facing_confidence = 0.0;
                st.last_seen_wall = None;
            }
        } else {
            st.alive_votes = 3;
            st.dead_votes = 0;
            if !st.alive {
                let enemy_base_zone = match self.ally_side.opposite() {
                    Side::Radiant => TacticalZoneId::RadiantBase,
                    Side::Dire => TacticalZoneId::DireBase,
                };
                let enemy_base_world = geom.zones[enemy_base_zone.index()].center_world;
                let enemy_base_uv = geom.zones[enemy_base_zone.index()].center_uv;
                st.alive = true;
                st.visible_now = false;
                st.visible_streak_frames = 0;
                st.occlusion_grace_frames = 0;
                st.last_seen_zone = Some(enemy_base_zone);
                st.last_seen_world = Some(enemy_base_world);
                st.last_seen_uv = Some(enemy_base_uv);
                st.last_seen_clock = Some(clock_time);
                st.observation_confidence = 1.0;
                st.missing_secs = 0.0;
                st.velocity_world_per_sec = [0.0, 0.0];
                st.last_facing_world = None;
                st.last_facing_confidence = 0.0;
                st.last_seen_wall = None;
            }
        }
    }

    /// Updates enemy alive/dead status from the 5 in-game top-bar enemy portrait crops.
    /// When an enemy transitions `Dead -> Alive` (respawn), immediately anchors their last-seen
    /// position back to the enemy base/fountain.
    pub fn update_enemy_topbar_alive(
        &mut self,
        enemy_slot_crops: &[(u32, &RgbaImage)],
        geom: &MapGeometry742a,
        clock_time: i32,
    ) {
        let enemy_base_zone = match self.ally_side.opposite() {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let enemy_base_world = geom.zones[enemy_base_zone.index()].center_world;
        let enemy_base_uv = geom.zones[enemy_base_zone.index()].center_uv;

        for &(hero_id, crop) in enemy_slot_crops {
            let Some(st) = self.enemies.get_mut(&hero_id) else {
                continue;
            };
            // A hero currently spotted live on the minimap is guaranteed alive; never let a
            // top-bar visual flicker or notification banner falsely mark them dead.
            let is_gray_dead = !st.visible_now && is_portrait_desaturated_dead(crop);
            if is_gray_dead {
                st.dead_votes = st.dead_votes.saturating_add(1);
                st.alive_votes = 0;
                // Require 3 consecutive monochrome frames (~1.5s) before flipping alive -> dead
                // so brief kill-banner / pause / dark-portrait glitches never erase fog ghosts.
                if st.dead_votes >= 3 && st.alive {
                    st.alive = false;
                    st.visible_now = false;
                    st.visible_streak_frames = 0;
                    st.occlusion_grace_frames = 0;
                    st.missing_secs = 0.0;
                    st.velocity_world_per_sec = [0.0, 0.0];
                    st.last_facing_world = None;
                    st.last_facing_confidence = 0.0;
                    st.last_seen_wall = None;
                }
            } else {
                st.alive_votes = st.alive_votes.saturating_add(1);
                st.dead_votes = 0;
                if st.alive_votes >= 2 && !st.alive {
                    // Respawned in fountain: reset anchor cleanly to enemy base!
                    st.alive = true;
                    st.visible_now = false;
                    st.visible_streak_frames = 0;
                    st.occlusion_grace_frames = 0;
                    st.last_seen_zone = Some(enemy_base_zone);
                    st.last_seen_world = Some(enemy_base_world);
                    st.last_seen_uv = Some(enemy_base_uv);
                    st.last_seen_clock = Some(clock_time);
                    st.observation_confidence = 1.0;
                    st.missing_secs = 0.0;
                    st.velocity_world_per_sec = [0.0, 0.0];
                    st.last_facing_world = None;
                    st.last_facing_confidence = 0.0;
                    st.last_seen_wall = None;
                }
            }
        }
    }

    fn ensure_scaled_backdrop(&mut self, minimap: &RgbaImage) -> Option<RgbaImage> {
        let w = minimap.width();
        let h = minimap.height();
        let dim_or_proj_changed = match (&self.static_backdrop, &self.cached_scaled_bg) {
            (Some(_), Some(cached)) => {
                cached.width != w
                    || cached.height != h
                    || cached.live_hud_block_projection != self.live_hud_block_projection
            }
            (Some(_), None) => true,
            (None, _) => false,
        };
        if dim_or_proj_changed {
            self.calibrated_bg_shift = None;
        }
        let need_calibrate = self.static_backdrop.is_some()
            && self.live_hud_block_projection
            && self.calibrated_bg_shift.is_none()
            && w >= 128
            && h >= 128;

        if dim_or_proj_changed || need_calibrate {
            if let Some(bg) = self.static_backdrop.as_ref() {
                let base = if self.live_hud_block_projection {
                    // Crop the exact #minimap_block visible slice out of the raw overview texture
                    // (`22/516 .. 510/516`, `24/516 .. 512/516`).
                    let bw = bg.width() as f32;
                    let bh = bg.height() as f32;
                    let x0 = ((-MapOverviewBounds::MINIMAP_BLOCK_OFFSET_U
                        / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE)
                        * bw)
                        .round()
                        .clamp(0.0, bw - 2.0) as u32;
                    let y0 = ((-MapOverviewBounds::MINIMAP_BLOCK_OFFSET_V
                        / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE)
                        * bh)
                        .round()
                        .clamp(0.0, bh - 2.0) as u32;
                    let cw = ((1.0 / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE) * bw)
                        .round()
                        .clamp(2.0, bw - x0 as f32) as u32;
                    let ch = ((1.0 / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE) * bh)
                        .round()
                        .clamp(2.0, bh - y0 as f32) as u32;
                    let cropped = crop_imm(bg, x0, y0, cw, ch).to_image();
                    resize(&cropped, w, h, FilterType::Triangle)
                } else if bg.width() == w && bg.height() == h {
                    bg.clone()
                } else {
                    resize(bg, w, h, FilterType::Triangle)
                };

                let shift = if need_calibrate {
                    if let Some(cal) = calibrate_backdrop_xy_shift(minimap, &base) {
                        self.calibrated_bg_shift = Some(cal);
                        cal
                    } else {
                        (0, 0)
                    }
                } else {
                    self.calibrated_bg_shift.unwrap_or((0, 0))
                };

                let prepared = if shift == (0, 0) {
                    base
                } else {
                    shift_image_clamped(&base, shift.0, shift.1)
                };
                self.cached_scaled_bg = Some(CachedBackdrop {
                    width: w,
                    height: h,
                    live_hud_block_projection: self.live_hud_block_projection,
                    image: prepared,
                });
            }
        }
        self.cached_scaled_bg.as_ref().map(|c| c.image.clone())
    }

    /// Returns true if any alive enemy is currently missing, pending 2-frame confirmation,
    /// or recently spotted (so 10 Hz flash probing can catch split-second Watcher/wave flashes
    /// and transition brief flashes to ghosts rapidly).
    pub fn needs_flash_probe(&self) -> bool {
        self.matcher.template_count() > 0
            && self.enemies.values().any(|st| st.alive)
            && matches!(
                self.visual_mode,
                MinimapVisualMode::HeroIcons | MinimapVisualMode::ColoredArrows
            )
    }

    fn apply_enemy_detection(
        st: &mut TrackedEnemyMotion,
        det: &EnemyDetection,
        clock_time: i32,
        now: Instant,
    ) {
        if let (Some(prev_w), Some(prev_clk)) = (st.last_seen_world, st.last_seen_clock) {
            let elapsed = st
                .last_seen_wall
                .map(|prev| now.duration_since(prev).as_secs_f32())
                .unwrap_or_else(|| (clock_time - prev_clk).max(1) as f32)
                .clamp(0.05, 4.0);
            if elapsed <= 4.0 {
                let vx = (det.world[0] - prev_w[0]) / elapsed;
                let vy = (det.world[1] - prev_w[1]) / elapsed;
                // Ignore TP spikes when smoothing walking velocity vector
                let speed = (vx * vx + vy * vy).sqrt();
                if speed <= 900.0 {
                    st.velocity_world_per_sec = [
                        0.5 * st.velocity_world_per_sec[0] + 0.5 * vx,
                        0.5 * st.velocity_world_per_sec[1] + 0.5 * vy,
                    ];
                } else {
                    st.velocity_world_per_sec = [0.0, 0.0];
                }
            }
        }
        // Update minimap arrow facing direction (snaps quickly on sharp turns right before
        // entering fog; frozen cleanly when the hero disappears into occlusion grace/fog).
        if let Some([fx, fy]) = det.facing_world {
            if det.facing_confidence >= 0.35 {
                if let Some([px, py]) = st.last_facing_world {
                    let dot = px * fx + py * fy;
                    let w_new = if dot < 0.65 { 0.78 } else { 0.60 };
                    let bx = px * (1.0 - w_new) + fx * w_new;
                    let by = py * (1.0 - w_new) + fy * w_new;
                    let norm = (bx * bx + by * by).sqrt();
                    if norm > 1e-4 {
                        st.last_facing_world = Some([bx / norm, by / norm]);
                    } else {
                        st.last_facing_world = Some([fx, fy]);
                    }
                    st.last_facing_confidence = (st.last_facing_confidence * 0.35
                        + det.facing_confidence * 0.65)
                        .clamp(0.0, 1.0);
                } else {
                    st.last_facing_world = Some([fx, fy]);
                    st.last_facing_confidence = det.facing_confidence.clamp(0.0, 1.0);
                }
            }
        } else if st.last_facing_confidence > 0.0 {
            // Arrow temporarily occluded while hero stays visible: decay confidence gently
            // (do NOT erase immediately so a 1-frame creep overlap doesn't lose heading).
            st.last_facing_confidence *= 0.90;
            if st.last_facing_confidence < 0.18 {
                st.last_facing_world = None;
                st.last_facing_confidence = 0.0;
            }
        }
        if st.visible_now {
            st.visible_streak_frames = st.visible_streak_frames.saturating_add(1);
        } else {
            st.visible_streak_frames = 1;
        }
        st.visible_now = true;
        st.occlusion_grace_frames = 0;
        st.last_seen_uv = Some(det.uv);
        st.last_seen_world = Some(det.world);
        st.last_seen_zone = Some(det.zone_id);
        st.last_seen_clock = Some(clock_time);
        st.last_seen_wall = Some(now);
        st.observation_confidence = det.confidence.clamp(0.0, 1.0);
        st.missing_secs = 0.0;
    }

    /// Checks whether a hero's `last_seen_uv` spot has returned cleanly to empty fog/terrain
    /// (no remaining hero foreground or enemy color halo), allowing fast ghost appearance.
    fn is_last_seen_spot_empty(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        st: &TrackedEnemyMotion,
        icon_px: f32,
    ) -> bool {
        let Some(uv_ov) = st.last_seen_uv else {
            return true;
        };
        let [u_img, v_img] = self.ov_to_img_uv(uv_ov[0], uv_ov[1]);
        let cx = u_img * minimap.width() as f32;
        let cy = v_img * minimap.height() as f32;
        let fg_empty = patch_foreground_change_ratio(minimap, backdrop, cx, cy, icon_px)
            .map(|r| r < 0.22)
            .unwrap_or(false);
        let (_, enemy_ring, player_ring) = sample_halo_counts(
            minimap,
            backdrop,
            cx,
            cy,
            icon_px,
            self.ally_side.opposite(),
            self.enemy_is_red(),
        );
        fg_empty && enemy_ring < 4 && player_ring < 4
    }

    /// Advances occlusion grace for a missed enemy track. Returns `true` if `visible_now`
    /// transitioned `true -> false` (so the ghost avatar can appear immediately).
    fn advance_enemy_miss(
        st: &mut TrackedEnemyMotion,
        clock_time: i32,
        now: Instant,
        spot_empty: bool,
    ) -> bool {
        st.occlusion_grace_frames = st.occlusion_grace_frames.saturating_add(1);
        if !st.visible_now {
            st.missing_secs = st
                .last_seen_clock
                .map(|c| (clock_time - c).max(0) as f32)
                .unwrap_or(0.0);
            return false;
        }
        let since_seen = st
            .last_seen_wall
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(99.0);
        let fast_vanish = spot_empty || st.visible_streak_frames <= 3;
        let should_flip_missing = if fast_vanish {
            // Brief flashes (Watcher capture / wave nuke) or clean fog disappearance flip to a
            // map ghost within ~0.20–0.30s instead of sitting hidden for ~1.7s!
            (st.occlusion_grace_frames >= 2 && since_seen >= 0.18) || st.occlusion_grace_frames >= 3
        } else {
            // Sustained visible hero whose spot still shows combat/occluder pixels keeps ~1.2s grace.
            (st.occlusion_grace_frames >= 4 && since_seen >= 1.15) || st.occlusion_grace_frames > 6
        };
        if should_flip_missing {
            st.visible_now = false;
            st.visible_streak_frames = 0;
            st.missing_secs = st
                .last_seen_clock
                .map(|c| (clock_time - c).max(0) as f32)
                .unwrap_or(0.0);
            true
        } else {
            false
        }
    }

    /// Lightweight 10 Hz intermediate-frame flash detector (~0.2ms when static, ~2–5ms on flash).
    ///
    /// Runs between full 3 Hz frames to catch split-second enemy appearances (e.g., tapping a
    /// Watcher or nuking a creep wave right before vision drops to fog):
    /// 1. Scans ONLY cells that changed since `prev_minimap` (ignoring white camera-box borders)
    ///    plus active `pending_confirm` windows for currently missing/pending enemies.
    /// 2. Tracks currently visible enemies locally (`±9px`) so their final exit pixel/heading is
    ///    recorded at 10 Hz and brief flashes flip cleanly to ghosts within ~0.25s of vanishing.
    ///
    /// Returns `true` when any enemy's visibility or ghost position changed (triggering immediate
    /// overlay redraw).
    pub fn probe_brief_enemy_flashes(
        &mut self,
        minimap: &RgbaImage,
        geom: &MapGeometry742a,
        clock_time: i32,
    ) -> bool {
        let w = minimap.width() as usize;
        let h = minimap.height() as usize;
        if w < 32 || h < 32 || !self.needs_flash_probe() {
            self.prev_minimap = Some(minimap.clone());
            return false;
        }
        let now = Instant::now();
        let scaled_bg = self.ensure_scaled_backdrop(minimap);
        let mut changed = false;

        match self.visual_mode {
            MinimapVisualMode::HeroIcons => {
                let default_icon_px = (minimap.width() as f32 * 0.0833).clamp(16.0, 32.0);
                let icon_px = self
                    .icon_px_override
                    .or(self.calibrated_icon_px)
                    .unwrap_or(default_icon_px);
                let enemy_side = self.ally_side.opposite();
                let enemy_is_red = self.enemy_is_red();

                let all_alive_enemies: Vec<u32> = self
                    .matcher
                    .enemy_ids()
                    .iter()
                    .copied()
                    .filter(|id| self.enemies.get(id).map(|e| e.alive).unwrap_or(true))
                    .collect();
                if all_alive_enemies.is_empty() {
                    self.prev_minimap = Some(minimap.clone());
                    return false;
                }

                if self.use_neural_backend() {
                    const STEP: usize = 3;
                    let (_flash_mask, has_any_active) =
                        self.build_flash_diff_mask(minimap, STEP, 5, geom);
                    let any_visible = all_alive_enemies
                        .iter()
                        .any(|id| self.enemies.get(id).map(|e| e.visible_now).unwrap_or(false));
                    if has_any_active || any_visible {
                        let (dets, _) = self.match_heroes_neural(minimap, scaled_bg.as_ref(), geom);
                        let mut seen: HashMap<u32, &EnemyDetection> = HashMap::new();
                        for d in &dets {
                            if let Some(hid) = d.hero_id {
                                seen.insert(hid, d);
                            }
                        }
                        for hid in all_alive_enemies {
                            if let Some(det) = seen.get(&hid) {
                                let was_vis = self
                                    .enemies
                                    .get(&hid)
                                    .map(|s| s.visible_now)
                                    .unwrap_or(false);
                                if let Some(st) = self.enemies.get_mut(&hid) {
                                    Self::apply_enemy_detection(st, det, clock_time, now);
                                    if !was_vis {
                                        changed = true;
                                    }
                                }
                            } else if self
                                .enemies
                                .get(&hid)
                                .map(|s| s.visible_now)
                                .unwrap_or(false)
                            {
                                let spot_empty = self
                                    .enemies
                                    .get(&hid)
                                    .map(|st| {
                                        self.is_last_seen_spot_empty(
                                            minimap,
                                            scaled_bg.as_ref(),
                                            st,
                                            icon_px,
                                        )
                                    })
                                    .unwrap_or(true);
                                if let Some(st) = self.enemies.get_mut(&hid) {
                                    if Self::advance_enemy_miss(st, clock_time, now, spot_empty) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    } else {
                        // Prune stale 2-frame confirmation candidates when the minimap is static
                        self.pending_confirm.retain(|_, p| {
                            now.duration_since(p.seen_at).as_secs_f32() <= PENDING_CONFIRM_TTL_SECS
                        });
                    }
                    self.prev_minimap = Some(minimap.clone());
                    return changed;
                }

                let probe_targets: Vec<u32> = all_alive_enemies
                    .iter()
                    .copied()
                    .filter(|id| {
                        self.pending_confirm.contains_key(id)
                            || self
                                .enemies
                                .get(id)
                                .map(|e| !e.visible_now)
                                .unwrap_or(false)
                    })
                    .collect();

                let mut newly_detected_ids: Vec<u32> = Vec::new();

                if !probe_targets.is_empty() {
                    const STEP: usize = 3;
                    let gw = w.div_ceil(STEP);
                    let gh = h.div_ceil(STEP);
                    let (flash_mask, has_any_active) =
                        self.build_flash_diff_mask(minimap, STEP, 5, geom);
                    if has_any_active {
                        let mut confirmed: Vec<ConfirmedCandidate> = Vec::new();
                        let mut next_pending: HashMap<u32, PendingEnemyConfirm> = HashMap::new();
                        self.scan_and_verify_subset(
                            minimap,
                            scaled_bg.as_ref(),
                            &flash_mask,
                            gw,
                            gh,
                            STEP,
                            icon_px,
                            &probe_targets,
                            &all_alive_enemies,
                            enemy_side,
                            enemy_is_red,
                            geom,
                            now,
                            6,
                            false,
                            &mut confirmed,
                            &mut next_pending,
                        );
                        if self.icon_px_override.is_none() && self.calibrated_icon_px.is_none() {
                            let unmatched: Vec<u32> = probe_targets
                                .iter()
                                .copied()
                                .filter(|hid| !confirmed.iter().any(|c| c.hero_id == *hid))
                                .collect();
                            if !unmatched.is_empty() {
                                let alt_px = (icon_px * 0.78).clamp(15.0, 32.0);
                                if (alt_px - icon_px).abs() >= 2.0 {
                                    self.scan_and_verify_subset(
                                        minimap,
                                        scaled_bg.as_ref(),
                                        &flash_mask,
                                        gw,
                                        gh,
                                        STEP,
                                        alt_px,
                                        &unmatched,
                                        &all_alive_enemies,
                                        enemy_side,
                                        enemy_is_red,
                                        geom,
                                        now,
                                        4,
                                        true,
                                        &mut confirmed,
                                        &mut next_pending,
                                    );
                                }
                            }
                        }

                        confirmed.sort_by(|a, b| b.score.total_cmp(&a.score));
                        let mut dets: Vec<EnemyDetection> = Vec::new();
                        let mut det_px_meta: Vec<([f32; 2], f32)> = Vec::new();
                        let min_side = (w as f32 * 0.055).max(15.0);
                        let max_side = (w as f32 * 0.130).min(36.0);

                        for cand in confirmed {
                            let (hid, score, uv, winning_side) =
                                (cand.hero_id, cand.score, cand.uv, cand.icon_px);
                            if newly_detected_ids.contains(&hid) {
                                continue;
                            }
                            let min_sep = if score >= 0.72 { 0.013 } else { 0.020 };
                            if dets.iter().any(|d| {
                                let dist =
                                    ((d.uv[0] - uv[0]).powi(2) + (d.uv[1] - uv[1]).powi(2)).sqrt();
                                dist < min_sep
                                    || (score < 0.74
                                        && cand.fg_ratio < 0.72
                                        && d.confidence >= 0.78
                                        && dist < 0.068)
                            }) {
                                continue;
                            }
                            // Avoid stealing the exact pixel (or riding the protruding arrow) of a
                            // different already-visible enemy
                            let collides_other_visible =
                                self.enemies.iter().any(|(&other_id, ost)| {
                                    other_id != hid
                                        && ost.alive
                                        && ost.visible_now
                                        && ost.last_seen_uv.is_some_and(|ouv| {
                                            let dist = ((ouv[0] - uv[0]).powi(2)
                                                + (ouv[1] - uv[1]).powi(2))
                                            .sqrt();
                                            dist < 0.016
                                                || (score < 0.74
                                                    && cand.fg_ratio < 0.72
                                                    && ost.observation_confidence >= 0.78
                                                    && dist < 0.068)
                                        })
                                });
                            if collides_other_visible {
                                continue;
                            }
                            newly_detected_ids.push(hid);
                            next_pending.remove(&hid);
                            self.record_halo_color_mode(
                                score,
                                cand.enemy_ring,
                                cand.player_color_ring,
                            );
                            if self.icon_px_override.is_none() && score >= 0.78 {
                                let clamped = winning_side.clamp(min_side, max_side);
                                self.calibrated_icon_px = Some(match self.calibrated_icon_px {
                                    Some(cur) => cur * 0.80 + clamped * 0.20,
                                    None => clamped,
                                });
                            }
                            let world = geom.overview.uv_to_world(uv[0], uv[1]);
                            let zone_id = geom.locate_zone(world[0], world[1]);
                            let [u_img, v_img] = self.ov_to_img_uv(uv[0], uv[1]);
                            det_px_meta.push(([u_img * w as f32, v_img * h as f32], winning_side));
                            dets.push(EnemyDetection {
                                hero_id: Some(hid),
                                uv,
                                world,
                                zone_id,
                                confidence: score,
                                source: DetectionSource::MinimapIcon,
                                facing_world: None,
                                facing_confidence: 0.0,
                            });
                        }

                        if !dets.is_empty() {
                            let tower_centers_px: Vec<[f32; 2]> = geom
                                .towers
                                .iter()
                                .filter(|t| {
                                    t.side == enemy_side
                                        && self
                                            .tower_alive
                                            .get(&t.entity_name)
                                            .copied()
                                            .unwrap_or(true)
                                })
                                .map(|t| {
                                    let [tu, tv] = self.ov_to_img_uv(t.uv[0], t.uv[1]);
                                    [tu * w as f32, tv * h as f32]
                                })
                                .collect();
                            for i in 0..dets.len() {
                                let ([cx, cy], side_px) = det_px_meta[i];
                                let other_centers: Vec<[f32; 2]> = det_px_meta
                                    .iter()
                                    .enumerate()
                                    .filter(|&(j, _)| j != i)
                                    .map(|(_, &(c, _))| c)
                                    .collect();
                                if let Some((heading, conf)) = extract_icon_arrow_heading(
                                    minimap,
                                    scaled_bg.as_ref(),
                                    cx,
                                    cy,
                                    side_px,
                                    enemy_side,
                                    enemy_is_red,
                                    &other_centers,
                                    &tower_centers_px,
                                ) {
                                    dets[i].facing_world = Some(heading);
                                    dets[i].facing_confidence = conf;
                                }
                            }
                            for det in &dets {
                                if let Some(hid) = det.hero_id {
                                    if let Some(st) = self.enemies.get_mut(&hid) {
                                        Self::apply_enemy_detection(st, det, clock_time, now);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        self.pending_confirm = next_pending;
                    } else {
                        self.pending_confirm.clear();
                    }
                }

                // Local 10 Hz continuity / fast-vanish check for already-visible enemies
                let visible_check_ids: Vec<u32> = all_alive_enemies
                    .iter()
                    .copied()
                    .filter(|id| {
                        !newly_detected_ids.contains(id)
                            && self.enemies.get(id).map(|e| e.visible_now).unwrap_or(false)
                    })
                    .collect();
                for hid in visible_check_ids {
                    let local_det = self.verify_visible_enemy_locally(
                        minimap,
                        scaled_bg.as_ref(),
                        hid,
                        icon_px,
                        &all_alive_enemies,
                        enemy_side,
                        enemy_is_red,
                        geom,
                    );
                    if let Some(det) = local_det {
                        if let Some(st) = self.enemies.get_mut(&hid) {
                            Self::apply_enemy_detection(st, &det, clock_time, now);
                        }
                    } else {
                        let spot_empty = self
                            .enemies
                            .get(&hid)
                            .map(|st| {
                                self.is_last_seen_spot_empty(
                                    minimap,
                                    scaled_bg.as_ref(),
                                    st,
                                    icon_px,
                                )
                            })
                            .unwrap_or(true);
                        if let Some(st) = self.enemies.get_mut(&hid) {
                            if Self::advance_enemy_miss(st, clock_time, now, spot_empty) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            MinimapVisualMode::ColoredArrows => {
                let enemy_side = self.ally_side.opposite();
                let mut ordered_ids: Vec<u32> = self.matcher.enemy_ids().to_vec();
                ordered_ids.truncate(5);
                let dets = detect_colored_arrow_enemies(
                    minimap,
                    enemy_side,
                    &ordered_ids,
                    geom,
                    self.live_hud_block_projection,
                );
                let mut seen: HashMap<u32, &EnemyDetection> = HashMap::new();
                for d in &dets {
                    if let Some(hid) = d.hero_id {
                        seen.insert(hid, d);
                    }
                }
                for (hid, st) in &mut self.enemies {
                    if !st.alive {
                        continue;
                    }
                    if let Some(det) = seen.get(hid) {
                        let was_vis = st.visible_now;
                        Self::apply_enemy_detection(st, det, clock_time, now);
                        if !was_vis {
                            changed = true;
                        }
                    } else if st.visible_now && Self::advance_enemy_miss(st, clock_time, now, true)
                    {
                        changed = true;
                    }
                }
            }
            MinimapVisualMode::SimpleRedGreenArrows => {}
        }

        self.prev_minimap = Some(minimap.clone());
        changed
    }

    /// Tiny single-hero local tracker (`±9px`) used on 10 Hz intermediate frames so visible
    /// heroes keep exact last-frame position & arrow heading right up to fog entry, and brief
    /// flashes detect disappearance within ~200ms.
    #[allow(clippy::too_many_arguments)]
    fn verify_visible_enemy_locally(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        hid: u32,
        icon_px: f32,
        all_alive_enemies: &[u32],
        enemy_side: Side,
        enemy_is_red: bool,
        geom: &MapGeometry742a,
    ) -> Option<EnemyDetection> {
        let uv_ov = self.enemies.get(&hid)?.last_seen_uv?;
        let w = minimap.width() as f32;
        let h = minimap.height() as f32;
        let [u_img, v_img] = self.ov_to_img_uv(uv_ov[0], uv_ov[1]);
        let cx0 = (u_img * w).clamp(7.0, w - 7.0);
        let cy0 = (v_img * h).clamp(7.0, h - 7.0);

        let mut patch = PatchF32::zeroed();
        let mut best_sc = f32::NEG_INFINITY;
        let mut best_xy = [cx0, cy0];

        for &dy in &[-9.0f32, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0] {
            let fy = cy0 + dy;
            if fy < 6.0 || fy > h - 6.0 {
                continue;
            }
            for &dx in &[-9.0f32, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0] {
                let fx = cx0 + dx;
                if fx < 6.0 || fx > w - 6.0 {
                    continue;
                }
                sample_patch_f32_nearest(minimap, fx, fy, icon_px, &mut patch);
                let sc = self.matcher.score_patch_for_hero(&patch, hid);
                if sc > best_sc {
                    best_sc = sc;
                    best_xy = [fx, fy];
                }
            }
        }
        if best_sc < 0.36 {
            return None;
        }
        let mid_xy = best_xy;
        best_sc = f32::NEG_INFINITY;
        for dy in -2..=2 {
            let fy = mid_xy[1] + dy as f32;
            if fy < 6.0 || fy > h - 6.0 {
                continue;
            }
            for dx in -2..=2 {
                let fx = mid_xy[0] + dx as f32;
                if fx < 6.0 || fx > w - 6.0 {
                    continue;
                }
                sample_patch_f32_bilinear(minimap, fx, fy, icon_px, &mut patch);
                let sc = self.matcher.score_patch_for_hero(&patch, hid);
                if sc > best_sc {
                    best_sc = sc;
                    best_xy = [fx, fy];
                }
            }
        }
        sample_patch_f32_bilinear(minimap, best_xy[0], best_xy[1], icon_px, &mut patch);
        let raw_score = self
            .matcher
            .score_patch_for_hero_robust(&patch, hid)
            .max(best_sc);
        if raw_score < 0.58 {
            return None;
        }
        let (ally_ring, enemy_ring, player_color_ring) = sample_halo_counts(
            minimap,
            backdrop,
            best_xy[0],
            best_xy[1],
            icon_px,
            enemy_side,
            enemy_is_red,
        );
        let effective_player_ring = if self.uses_simple_team_colors() {
            0
        } else {
            player_color_ring
        };
        if ally_ring >= 16 && enemy_ring < 4 && effective_player_ring < 6 && raw_score < 0.76 {
            return None;
        }
        let fg_ratio =
            patch_foreground_change_ratio(minimap, backdrop, best_xy[0], best_xy[1], icon_px);
        let has_enemy_halo =
            (enemy_ring >= 6 || effective_player_ring >= 8) && fg_ratio.unwrap_or(1.0) >= 0.28;
        if !has_enemy_halo && (raw_score < 0.72 || fg_ratio.unwrap_or(1.0) < 0.38) {
            return None;
        }
        if self.ally_matcher.template_count() > 0 {
            let ally_best = self.ally_matcher.best_score_patch(&patch);
            if ally_best >= raw_score - 0.04 && ally_best >= 0.56 {
                return None;
            }
        }
        let mut all_scores = vec![f32::NEG_INFINITY; all_alive_enemies.len()];
        self.matcher
            .score_patch_for_enemies(&patch, all_alive_enemies, &mut all_scores);
        let ei = all_alive_enemies
            .iter()
            .position(|&id| id == hid)
            .unwrap_or(0);
        let second_sc = all_scores
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != ei)
            .map(|(_, &s)| s)
            .fold(-1.0f32, f32::max);
        if raw_score - second_sc < 0.02 && raw_score < 0.72 {
            return None;
        }

        let u_out = (best_xy[0] / w).clamp(0.0, 1.0);
        let v_out = (best_xy[1] / h).clamp(0.0, 1.0);
        let uv = self.img_to_ov_uv(u_out, v_out);
        let world = geom.overview.uv_to_world(uv[0], uv[1]);
        let zone_id = geom.locate_zone(world[0], world[1]);
        let (facing_world, facing_confidence) = extract_icon_arrow_heading(
            minimap,
            backdrop,
            best_xy[0],
            best_xy[1],
            icon_px,
            enemy_side,
            enemy_is_red,
            &[],
            &[],
        )
        .map(|(hvec, hc)| (Some(hvec), hc))
        .unwrap_or((None, 0.0));

        Some(EnemyDetection {
            hero_id: Some(hid),
            uv,
            world,
            zone_id,
            confidence: raw_score,
            source: DetectionSource::MinimapIcon,
            facing_world,
            facing_confidence,
        })
    }

    /// Builds a sparse active mask containing ONLY cells that changed since `prev_minimap`
    /// (excluding pure-white camera viewport border movement) plus active `pending_confirm` spots.
    fn build_flash_diff_mask(
        &self,
        minimap: &RgbaImage,
        step: usize,
        dilate: usize,
        geom: &MapGeometry742a,
    ) -> (Vec<bool>, bool) {
        let w = minimap.width() as usize;
        let h = minimap.height() as usize;
        let gw = w.div_ceil(step);
        let gh = h.div_ceil(step);
        let mut diff_cell = vec![false; gw * gh];
        let mut any_diff = false;

        if let Some(prev) = self.prev_minimap.as_ref() {
            if prev.width() == minimap.width() && prev.height() == minimap.height() {
                let raw = minimap.as_raw();
                let praw = prev.as_raw();
                let mut cell_sum = vec![0u32; gw * gh];
                let mut cell_cnt = vec![0u16; gw * gh];
                let mut cell_strong = vec![0u8; gw * gh];

                for y in 0..h {
                    let gy = y / step;
                    let row = y * w;
                    let grow = gy * gw;
                    for x in 0..w {
                        let p = (row + x) * 4;
                        let (r, g, b) = (raw[p] as i32, raw[p + 1] as i32, raw[p + 2] as i32);
                        let (pr, pg, pb) = (praw[p] as i32, praw[p + 1] as i32, praw[p + 2] as i32);
                        // Ignore pure-white camera viewport outline sweeping across terrain
                        let cur_white =
                            r.min(g).min(b) >= 215 && (r.max(g).max(b) - r.min(g).min(b)) <= 24;
                        let prev_white = pr.min(pg).min(pb) >= 215
                            && (pr.max(pg).max(pb) - pr.min(pg).min(pb)) <= 24;
                        if cur_white || prev_white {
                            continue;
                        }
                        let l1 = ((r - pr).abs() + (g - pg).abs() + (b - pb).abs()) as u32;
                        let cidx = grow + (x / step);
                        cell_cnt[cidx] = cell_cnt[cidx].saturating_add(1);
                        cell_sum[cidx] += l1;
                        if l1 >= 48 {
                            cell_strong[cidx] = cell_strong[cidx].saturating_add(1);
                        }
                    }
                }
                for i in 0..(gw * gh) {
                    if cell_cnt[i] > 0
                        && (cell_strong[i] >= 2 || cell_sum[i] >= (cell_cnt[i] as u32) * 24)
                    {
                        diff_cell[i] = true;
                        any_diff = true;
                    }
                }
            }
        }

        let mut active = if any_diff {
            dilate_grid_2d(&diff_cell, gw, gh, dilate)
        } else {
            diff_cell
        };

        // Always activate ±18px around active `pending_confirm` candidates so 2-frame confirmations
        // complete in 100ms even if the hero stands stationary at a Watcher or wave.
        if !self.pending_confirm.is_empty() {
            let r_cells = 18usize.div_ceil(step);
            for prev in self.pending_confirm.values() {
                let uv_ov = geom.overview.world_to_uv(prev.world[0], prev.world[1]);
                let [u_img, v_img] = self.ov_to_img_uv(uv_ov[0], uv_ov[1]);
                let gx0 = ((u_img * w as f32) as usize / step).min(gw.saturating_sub(1));
                let gy0 = ((v_img * h as f32) as usize / step).min(gh.saturating_sub(1));
                for gy in gy0.saturating_sub(r_cells)..=(gy0 + r_cells).min(gh.saturating_sub(1)) {
                    let row = gy * gw;
                    for gx in
                        gx0.saturating_sub(r_cells)..=(gx0 + r_cells).min(gw.saturating_sub(1))
                    {
                        active[row + gx] = true;
                        any_diff = true;
                    }
                }
            }
        }

        (active, any_diff)
    }

    /// Processes a single minimap capture frame and updates all enemy tracks, towers,
    /// lane creep fronts, 32x32 ally vision grid, and white camera box centroid.
    pub fn process_minimap_frame(
        &mut self,
        minimap: &RgbaImage,
        geom: &MapGeometry742a,
        clock_time: i32,
    ) -> MinimapFrameResult {
        let now = Instant::now();
        self.last_frame_wall = Some(now);
        self.last_frame_clock = Some(clock_time);
        self.frame_counter = self.frame_counter.wrapping_add(1);

        // Calibrate team-color polarity BEFORE hero detection so spectator / Team-Colors Dire
        // sessions immediately know whether enemies render green or red on this minimap.
        self.calibrate_team_color_polarity(minimap, geom);

        let scaled_bg = self.ensure_scaled_backdrop(minimap);

        // 1. Detect enemies according to configured minimap mode
        let mut detections = Vec::new();
        let mut anonymous_clusters = Vec::new();
        let mut neural_ally_cores: Option<Vec<(u32, [f32; 2])>> = None;

        match self.visual_mode {
            MinimapVisualMode::HeroIcons => {
                if self.use_neural_backend() {
                    let (dets, ally_cores) =
                        self.match_heroes_neural(minimap, scaled_bg.as_ref(), geom);
                    detections = dets;
                    neural_ally_cores = Some(ally_cores);
                } else {
                    let default_icon_px = (minimap.width() as f32 * 0.0833).clamp(16.0, 32.0);
                    let icon_px = self
                        .icon_px_override
                        .or(self.calibrated_icon_px)
                        .unwrap_or(default_icon_px);
                    detections = self.match_and_assign_enemies_unified(
                        minimap,
                        scaled_bg.as_ref(),
                        icon_px,
                        geom,
                        now,
                    );
                }
            }
            MinimapVisualMode::ColoredArrows => {
                let enemy_side = self.ally_side.opposite();
                let mut ordered_ids: Vec<u32> = self.matcher.enemy_ids().to_vec();
                ordered_ids.truncate(5);
                detections = detect_colored_arrow_enemies(
                    minimap,
                    enemy_side,
                    &ordered_ids,
                    geom,
                    self.live_hud_block_projection,
                );
            }
            MinimapVisualMode::SimpleRedGreenArrows => {
                let clusters = detect_red_enemy_clusters(minimap, scaled_bg.as_ref());
                for raw_uv in clusters {
                    let uv = self.img_to_ov_uv(raw_uv[0], raw_uv[1]);
                    let world = geom.overview.uv_to_world(uv[0], uv[1]);
                    let zone_id = geom.locate_zone(world[0], world[1]);
                    anonymous_clusters.push(uv);
                    detections.push(EnemyDetection {
                        hero_id: None,
                        uv,
                        world,
                        zone_id,
                        confidence: 0.65,
                        source: DetectionSource::AnonymousRedCluster,
                        facing_world: None,
                        facing_confidence: 0.0,
                    });
                }
            }
        }

        // 2. Update per-enemy tracks with occlusion-aware grace and velocity estimation
        let mut seen_this_frame: HashMap<u32, &EnemyDetection> = HashMap::new();
        for det in &detections {
            if let Some(hid) = det.hero_id {
                seen_this_frame.insert(hid, det);
            }
        }
        let icon_px_for_miss = self
            .icon_px_override
            .or(self.calibrated_icon_px)
            .unwrap_or_else(|| (minimap.width() as f32 * 0.0833).clamp(16.0, 32.0));
        let missed_spot_empty: HashMap<u32, bool> = self
            .enemies
            .iter()
            .filter(|(hid, st)| st.alive && st.visible_now && !seen_this_frame.contains_key(hid))
            .map(|(&hid, st)| {
                (
                    hid,
                    self.is_last_seen_spot_empty(minimap, scaled_bg.as_ref(), st, icon_px_for_miss),
                )
            })
            .collect();
        for (hid, st) in &mut self.enemies {
            if !st.alive {
                st.visible_now = false;
                st.visible_streak_frames = 0;
                st.occlusion_grace_frames = 0;
                st.missing_secs = 0.0;
                continue;
            }
            if let Some(det) = seen_this_frame.get(hid) {
                Self::apply_enemy_detection(st, det, clock_time, now);
            } else {
                let spot_empty = missed_spot_empty.get(hid).copied().unwrap_or(true);
                Self::advance_enemy_miss(st, clock_time, now, spot_empty);
            }
        }

        // 3. Outer towers, vision grid, lane creep fronts, camp icons, white camera box,
        //    and lightweight allied Pos 1/2/3 core positions (same frame, 0 extra capture)
        let ally_core_positions = if let Some(cores) = neural_ally_cores {
            cores
        } else if self.visual_mode == MinimapVisualMode::HeroIcons
            && self.live_hud_block_projection
            && self.ally_core_matcher.template_count() > 0
        {
            let icon_px = self
                .icon_px_override
                .or(self.calibrated_icon_px)
                .unwrap_or_else(|| (minimap.width() as f32 * 0.0833).clamp(16.0, 32.0));
            self.match_ally_cores_green_proximity(minimap, icon_px, geom)
        } else {
            Vec::new()
        };
        self.update_outer_towers(minimap, geom);
        let vision_grid =
            detect_vision_grid(minimap, scaled_bg.as_ref(), self.live_hud_block_projection);
        let creep_fronts = self.detect_creep_fronts(
            minimap,
            scaled_bg.as_ref(),
            geom,
            clock_time,
            &detections,
            &anonymous_clusters,
            &ally_core_positions,
        );
        let camp_icon_probes = self.detect_camp_icon_probes(minimap, scaled_bg.as_ref(), geom);
        let camera_box_uv =
            detect_white_camera_box_uv(minimap).map(|raw| self.img_to_ov_uv(raw[0], raw[1]));
        self.prev_camera_box_uv = camera_box_uv;
        let zone_crowded_enemy_floor =
            self.estimate_zone_crowded_enemy_floor(minimap, scaled_bg.as_ref(), &detections, geom);
        self.prev_minimap = Some(minimap.clone());

        MinimapFrameResult {
            detections,
            anonymous_enemy_clusters: anonymous_clusters,
            ally_core_positions,
            outer_tower_alive: self.tower_alive.clone(),
            creep_fronts,
            vision_grid,
            camera_box_uv,
            camp_icon_probes,
            zone_crowded_enemy_floor,
        }
    }

    /// Estimates a per-zone lower bound on active enemy hero count around confirmed detections.
    /// When 4–5 enemies stack tightly in a teamfight (e.g., all pushing Bot Lane), their icons
    /// overlap so only 1–2 faces may pass full template correlation; counting distinct enemy
    /// player-slot colors and oversized enemy halo pixel area right around those confirmed icons
    /// recovers the crowded headcount and prevents bogus "3+ missing smoke" alerts.
    fn estimate_zone_crowded_enemy_floor(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        detections: &[EnemyDetection],
        geom: &MapGeometry742a,
    ) -> [u8; TacticalZoneId::COUNT] {
        let mut floor = [0u8; TacticalZoneId::COUNT];
        let mut zone_dets: [Vec<[f32; 2]>; TacticalZoneId::COUNT] =
            std::array::from_fn(|_| Vec::new());
        let w = minimap.width() as i32;
        let h = minimap.height() as i32;
        for det in detections {
            let zi = det.zone_id.index();
            let [u_img, v_img] = self.ov_to_img_uv(det.uv[0], det.uv[1]);
            zone_dets[zi].push([u_img * w as f32, v_img * h as f32]);
        }
        for zi in 0..TacticalZoneId::COUNT {
            floor[zi] = (zone_dets[zi].len().min(5)) as u8;
        }
        if w < 32 || h < 32 {
            return floor;
        }

        let enemy_side = self.ally_side.opposite();
        let enemy_is_red = self.enemy_is_red();
        let palette = match enemy_side {
            Side::Radiant => &RAD_PLAYER_COLORS,
            Side::Dire => &DIRE_PLAYER_COLORS,
        };
        let tower_px: Vec<[f32; 2]> = geom
            .towers
            .iter()
            .filter(|t| {
                t.side == enemy_side
                    && self
                        .tower_alive
                        .get(&t.entity_name)
                        .copied()
                        .unwrap_or(true)
            })
            .map(|t| {
                let [tu, tv] = self.ov_to_img_uv(t.uv[0], t.uv[1]);
                [tu * w as f32, tv * h as f32]
            })
            .collect();

        let cluster_r = ((w as f32) * 0.092).clamp(18.0, 28.0);
        let cluster_r2 = cluster_r * cluster_r;
        let bound = cluster_r.ceil() as i32;
        let tower_excl2 = 6.0f32 * 6.0f32;

        for (zi, pts) in zone_dets.iter().enumerate() {
            if pts.is_empty() {
                continue;
            }
            let min_x = pts
                .iter()
                .map(|p| p[0].floor() as i32 - bound)
                .min()
                .unwrap_or(0)
                .max(0);
            let max_x = pts
                .iter()
                .map(|p| p[0].ceil() as i32 + bound)
                .max()
                .unwrap_or(0)
                .min(w - 1);
            let min_y = pts
                .iter()
                .map(|p| p[1].floor() as i32 - bound)
                .min()
                .unwrap_or(0)
                .max(0);
            let max_y = pts
                .iter()
                .map(|p| p[1].ceil() as i32 + bound)
                .max()
                .unwrap_or(0)
                .min(h - 1);

            let mut slot_counts = [0usize; 5];
            let mut team_px = 0usize;
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let fx = x as f32;
                    let fy = y as f32;
                    if !pts
                        .iter()
                        .any(|&[cx, cy]| (fx - cx).powi(2) + (fy - cy).powi(2) <= cluster_r2)
                    {
                        continue;
                    }
                    if tower_px
                        .iter()
                        .any(|&[tx, ty]| (fx - tx).powi(2) + (fy - ty).powi(2) <= tower_excl2)
                    {
                        continue;
                    }
                    let p = minimap.get_pixel(x as u32, y as u32);
                    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
                    let bg_diff = if let Some(bg) = backdrop {
                        let bp = bg.get_pixel(x as u32, y as u32);
                        (r - bp[0] as i32).abs()
                            + (g - bp[1] as i32).abs()
                            + (b - bp[2] as i32).abs()
                    } else {
                        999
                    };
                    if bg_diff < 34 {
                        continue;
                    }
                    let is_team = if enemy_is_red {
                        r >= 165 && r - g >= 72 && r - b >= 72
                    } else {
                        g >= 155 && g - r >= 58 && g - b >= 45
                    };
                    if is_team {
                        team_px += 1;
                    }
                    let max_c = r.max(g).max(b);
                    let min_c = r.min(g).min(b);
                    if max_c - min_c >= 62 && max_c >= 120 {
                        let mut best_slot = None;
                        let mut best_d = 63i32;
                        for (si, &[pr, pg, pb]) in palette.iter().enumerate() {
                            let d = (r - pr).abs() + (g - pg).abs() + (b - pb).abs();
                            if d < best_d {
                                best_d = d;
                                best_slot = Some(si);
                            }
                        }
                        if let Some(si) = best_slot {
                            slot_counts[si] += 1;
                        }
                    }
                }
            }

            let distinct_slots = slot_counts.iter().filter(|&&c| c >= 10).count().min(5) as u8;
            let area_est = if team_px >= 340 {
                4
            } else if team_px >= 240 {
                3
            } else if team_px >= 150 {
                2
            } else {
                1
            };
            floor[zi] = floor[zi].max(distinct_slots).max(area_est).min(5);
        }
        floor
    }

    /// Fallback anchor update when the player double-clicks an enemy top-bar portrait while the
    /// enemy is long-missing in fog: if the minimap white camera viewport snapped sharply to a
    /// new position, calibrate that enemy's `last_seen_*` coordinates. Never overwrites a fresh
    /// (<15s) or currently visible track.
    pub fn apply_double_click_camera_anchor(
        &mut self,
        hero_id: u32,
        camera_box_uv: [f32; 2],
        self_uv: Option<[f32; 2]>,
        geom: &MapGeometry742a,
        clock_time: i32,
    ) -> bool {
        // Ignore if camera snapped onto the local player themselves
        if let Some(su) = self_uv {
            let d =
                ((camera_box_uv[0] - su[0]).powi(2) + (camera_box_uv[1] - su[1]).powi(2)).sqrt();
            if d < 0.06 {
                return false;
            }
        }
        let Some(st) = self.enemies.get_mut(&hero_id) else {
            return false;
        };
        if !st.alive || st.visible_now {
            return false;
        }
        // Never overwrite a fresh sighting (<15s) with camera panning; only calibrate truly
        // unseen or long-missing enemies so visible/recent heroes never ping-pong with camera!
        if st.last_seen_clock.is_some() && st.missing_secs < 15.0 {
            return false;
        }
        let world = geom
            .overview
            .uv_to_world(camera_box_uv[0], camera_box_uv[1]);
        let zone_id = geom.locate_zone(world[0], world[1]);
        st.last_seen_uv = Some(camera_box_uv);
        st.last_seen_world = Some(world);
        st.last_seen_zone = Some(zone_id);
        if st.last_seen_clock.is_none() {
            st.last_seen_clock = Some(clock_time);
        }
        st.observation_confidence = 0.72;
        true
    }

    /// Pure-Rust `tract-onnx` Option A hero detector + zero-shot Siamese Re-ID pass.
    /// Runs once per minimap frame to recover BOTH alive enemy hero detections AND allied
    /// Pos 1/2/3 core positions simultaneously across teamfight overlap and arbitrary icon sizes.
    fn match_heroes_neural(
        &mut self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        geom: &MapGeometry742a,
    ) -> (Vec<EnemyDetection>, Vec<(u32, [f32; 2])>) {
        let Some(engine) = self.neural_engine.as_ref().cloned() else {
            return (Vec::new(), Vec::new());
        };
        let now = Instant::now();
        let w = minimap.width() as f32;
        let h = minimap.height() as f32;
        if w < 32.0 || h < 32.0 {
            return (Vec::new(), Vec::new());
        }

        let alive_enemies: Vec<u32> = self
            .matcher
            .enemy_ids()
            .iter()
            .copied()
            .filter(|id| self.enemies.get(id).map(|e| e.alive).unwrap_or(true))
            .collect();
        if alive_enemies.is_empty() {
            self.pending_confirm.clear();
            return (Vec::new(), Vec::new());
        }

        let ally_ids: Vec<u32> = self.neural_ally_gallery.hero_ids().to_vec();
        let matches = match engine.detect_and_match(
            minimap,
            backdrop,
            &alive_enemies,
            &self.neural_enemy_gallery,
            &ally_ids,
            &self.neural_ally_gallery,
            self.icon_px_override,
            self.calibrated_icon_px,
            0.045,
            0.47,
            0.48,
        ) {
            Ok(m) => m,
            Err(_) => return (Vec::new(), Vec::new()),
        };

        let enemy_side = self.ally_side.opposite();
        let enemy_is_red = self.enemy_is_red();
        let enemy_tower_px: Vec<[f32; 2]> = geom
            .towers
            .iter()
            .filter(|t| {
                t.side == enemy_side
                    && self
                        .tower_alive
                        .get(&t.entity_name)
                        .copied()
                        .unwrap_or(true)
            })
            .map(|t| {
                let [tu, tv] = self.ov_to_img_uv(t.uv[0], t.uv[1]);
                [tu * w, tv * h]
            })
            .collect();

        // Only mask out OTHER CONFIRMED heroes during arrow-tip extraction (never raw noise peaks!)
        let confirmed_hero_centers: Vec<[f32; 2]> = matches
            .enemies
            .iter()
            .chain(matches.allies.iter())
            .map(|h| [h.cx, h.cy])
            .collect();
        let default_icon_px = (w * 0.0833).clamp(16.0, 32.0);
        let ref_icon_px = self
            .icon_px_override
            .or(self.calibrated_icon_px)
            .unwrap_or(default_icon_px);
        let min_side = (w * 0.055).max(14.0);
        let max_side = (w * 0.115).min(32.0);

        let mut snap_patch = PatchF32::zeroed();
        let mut candidate_hits: Vec<crate::minimap_nn::NeuralMatchHit> = matches.enemies.clone();
        // Recover shifted unclaimed enemy peaks (e.g. long directional arrow pulling initial centroid
        // 5-6px off center, or semi-transparent invisible hero shifted by nearby ward/creep):
        // snap ±6px first, re-encode once, and accept on clear cosine (>=0.60) & joint (>=0.48).
        for cand in &matches.snap_candidates {
            let base_snap_px = self
                .icon_px_override
                .unwrap_or_else(|| cand.icon_px.clamp(ref_icon_px * 0.72, ref_icon_px * 1.06));
            let mut coarse_cx = cand.cx;
            let mut coarse_cy = cand.cy;
            let mut best_snap = f32::NEG_INFINITY;
            for dy in [-6, -4, -2, 0, 2, 4, 6] {
                let fy = (cand.cy + dy as f32).clamp(6.0, h - 6.0);
                for dx in [-6, -4, -2, 0, 2, 4, 6] {
                    let fx = (cand.cx + dx as f32).clamp(6.0, w - 6.0);
                    sample_patch_f32_bilinear(minimap, fx, fy, base_snap_px, &mut snap_patch);
                    let sc = self.matcher.score_patch_for_hero(&snap_patch, cand.hero_id);
                    if sc > best_snap {
                        best_snap = sc;
                        coarse_cx = fx;
                        coarse_cy = fy;
                    }
                }
            }
            let mut refined_cx = coarse_cx;
            let mut refined_cy = coarse_cy;
            let mut best_snap_px = base_snap_px;
            let alt_small_px = (ref_icon_px * 0.75).max(16.0);
            let snap_scales: &[f32] = if self.icon_px_override.is_none()
                && (base_snap_px - alt_small_px).abs() >= 1.2
            {
                &[base_snap_px, alt_small_px]
            } else {
                &[base_snap_px]
            };
            for &spx in snap_scales {
                for dy in -2i32..=2 {
                    let fy = (coarse_cy + dy as f32).clamp(6.0, h - 6.0);
                    for dx in -2i32..=2 {
                        let fx = (coarse_cx + dx as f32).clamp(6.0, w - 6.0);
                        sample_patch_f32_bilinear(minimap, fx, fy, spx, &mut snap_patch);
                        let sc = self
                            .matcher
                            .score_patch_for_hero_robust(&snap_patch, cand.hero_id);
                        if sc > best_snap {
                            best_snap = sc;
                            refined_cx = fx;
                            refined_cy = fy;
                            best_snap_px = spx;
                        }
                    }
                }
            }
            if best_snap < 0.56 {
                continue;
            }
            if let Ok(emb) =
                engine.encode_minimap_crop(minimap, refined_cx, refined_cy, best_snap_px)
            {
                let new_cos = self
                    .neural_enemy_gallery
                    .max_sim_for_hero(cand.hero_id, &emb);
                let new_joint = 0.35 * cand.det_score + 0.65 * new_cos;
                // Accept either strong neural re-ID (`cos >= 0.60, joint >= 0.48`) or
                // strong outlier-robust face ZNCC recovery (`best_snap >= 0.78 && new_cos >= 0.52`,
                // e.g. white camera viewport line cutting directly through a smaller enemy face
                // while the hard-negative-suppressed detector lowers `det_score`).
                let strong_occluded_snap = best_snap >= 0.78 && new_cos >= 0.52;
                if (new_cos >= 0.60 && new_joint >= 0.48) || strong_occluded_snap {
                    let mut recovered = cand.clone();
                    recovered.cx = refined_cx;
                    recovered.cy = refined_cy;
                    recovered.icon_px = best_snap_px;
                    recovered.cos_sim = new_cos;
                    if strong_occluded_snap && new_joint < 0.48 {
                        recovered.det_score = recovered.det_score.max(0.35);
                    }
                    candidate_hits.push(recovered);
                }
            }
        }

        let mut enemy_dets = Vec::with_capacity(candidate_hits.len());
        let mut next_pending: HashMap<u32, PendingEnemyConfirm> = HashMap::new();
        for hit in &candidate_hits {
            let joint_conf = 0.35 * hit.det_score + 0.65 * hit.cos_sim;
            if joint_conf < 0.48 {
                continue;
            }

            // Fast 0.06ms two-stage (±6px coarse step-2 -> ±2px fine) sub-pixel snap around neural
            // center so protruding arrow centroids and teamfight overlaps align to <0.5px exact face center.
            let snap_px = self
                .icon_px_override
                .unwrap_or_else(|| hit.icon_px.clamp(ref_icon_px * 0.78, ref_icon_px * 1.06));
            let mut coarse_cx = hit.cx;
            let mut coarse_cy = hit.cy;
            let mut best_snap = f32::NEG_INFINITY;
            for dy in [-6, -4, -2, 0, 2, 4, 6] {
                let fy = (hit.cy + dy as f32).clamp(6.0, h - 6.0);
                for dx in [-6, -4, -2, 0, 2, 4, 6] {
                    let fx = (hit.cx + dx as f32).clamp(6.0, w - 6.0);
                    sample_patch_f32_bilinear(minimap, fx, fy, snap_px, &mut snap_patch);
                    let sc = self.matcher.score_patch_for_hero(&snap_patch, hit.hero_id);
                    if sc > best_snap {
                        best_snap = sc;
                        coarse_cx = fx;
                        coarse_cy = fy;
                    }
                }
            }
            let mut refined_cx = coarse_cx;
            let mut refined_cy = coarse_cy;
            for dy in -2i32..=2 {
                let fy = (coarse_cy + dy as f32).clamp(6.0, h - 6.0);
                for dx in -2i32..=2 {
                    let fx = (coarse_cx + dx as f32).clamp(6.0, w - 6.0);
                    sample_patch_f32_bilinear(minimap, fx, fy, snap_px, &mut snap_patch);
                    let sc = self
                        .matcher
                        .score_patch_for_hero_robust(&snap_patch, hit.hero_id);
                    if sc > best_snap {
                        best_snap = sc;
                        refined_cx = fx;
                        refined_cy = fy;
                    }
                }
            }
            let (cx, cy) = if best_snap >= 0.48 {
                (refined_cx, refined_cy)
            } else {
                (hit.cx, hit.cy)
            };

            // Unconditional bright-ally-halo veto: if a candidate sits inside a solid bright
            // ally team-color ring/arrow with zero enemy team/player pixels (e.g. allied Enigma
            // occluded by a cyan courier diamond mimicking purple-blue Vengeful Spirit), reject it
            // unless enemy identity cleanly dominates every known ally (margin >= 0.22 and cos >= 0.72).
            // (Small green creep dots next to a real enemy only produce a_ring <= 8, never >= 14.)
            {
                let (a_ring, e_ring, p_ring) = sample_halo_counts(
                    minimap,
                    backdrop,
                    cx,
                    cy,
                    snap_px,
                    enemy_side,
                    enemy_is_red,
                );
                let strong_pure_ally_halo = a_ring >= 14 && e_ring <= 3 && p_ring < 10;
                let ally_margin_weak =
                    !ally_ids.is_empty() && (hit.cos_sim - hit.best_ally_cos) < 0.22;
                if strong_pure_ally_halo
                    && (ally_margin_weak
                        || hit.cos_sim < 0.72
                        || (ally_ids.is_empty() && hit.cos_sim < 0.80))
                {
                    continue;
                }
            }

            let [u_ov, v_ov] = self.img_to_ov_uv(cx / w, cy / h);
            let world = geom.overview.uv_to_world(u_ov, v_ov);

            // ByteTrack-style 2-frame confirmation guard (with 1.2s TTL):
            // 1. Active visible tracks: low/mid-confidence hits may continue the local track,
            //    while sudden cross-map jumps (`uv_jump > 0.16`) require 2-frame confirmation.
            // 2. Reappearing from fog (`!visible_now`, including initial fog): high-confidence
            //    detections (`joint_conf >= 0.60 || cos_sim >= 0.72 || best_snap >= 0.65`) open a
            //    track immediately; weaker marginal detections (`joint_conf < 0.60 && cos_sim < 0.72
            //    && best_snap < 0.65`) MUST pass 2-frame spatial+temporal confirmation so
            //    single-frame spell VFX / ward / courier blips never collapse fog belief.
            let confirmed_2nd = self
                .pending_confirm
                .get(&hit.hero_id)
                .is_some_and(|p| p.matches(world, now, 1350.0));
            let st_opt = self.enemies.get(&hit.hero_id);
            let is_currently_visible = st_opt.is_some_and(|st| st.visible_now);
            if is_currently_visible {
                if let Some(prev_uv) = st_opt.and_then(|st| st.last_seen_uv) {
                    let uv_jump =
                        ((u_ov - prev_uv[0]).powi(2) + (v_ov - prev_uv[1]).powi(2)).sqrt();
                    if uv_jump > 0.16 && !confirmed_2nd {
                        next_pending.insert(
                            hit.hero_id,
                            PendingEnemyConfirm {
                                world,
                                seen_at: now,
                            },
                        );
                        continue;
                    }
                }
            } else {
                let high_conf_reappear =
                    joint_conf >= 0.60 || hit.cos_sim >= 0.72 || best_snap >= 0.65;
                if !high_conf_reappear && !confirmed_2nd {
                    next_pending.insert(
                        hit.hero_id,
                        PendingEnemyConfirm {
                            world,
                            seen_at: now,
                        },
                    );
                    continue;
                }
            }

            if self.icon_px_override.is_none() && hit.cos_sim >= 0.74 {
                let is_isolated = confirmed_hero_centers.iter().all(|&[ox, oy]| {
                    let d2 = (ox - cx).powi(2) + (oy - cy).powi(2);
                    d2 <= 25.0 || d2 >= (ref_icon_px * 1.5).powi(2)
                });
                if is_isolated {
                    let clamped = hit.icon_px.clamp(min_side, max_side);
                    self.calibrated_icon_px = Some(match self.calibrated_icon_px {
                        Some(prev) => prev * 0.85 + clamped * 0.15,
                        None => clamped,
                    });
                }
            }

            let zone_id = geom.locate_zone(world[0], world[1]);

            let other_centers: Vec<[f32; 2]> = confirmed_hero_centers
                .iter()
                .copied()
                .filter(|&[ox, oy]| (ox - cx).powi(2) + (oy - cy).powi(2) > 25.0)
                .collect();
            let (facing_world, facing_confidence) = extract_icon_arrow_heading(
                minimap,
                backdrop,
                cx,
                cy,
                snap_px,
                enemy_side,
                enemy_is_red,
                &other_centers,
                &enemy_tower_px,
            )
            .map(|(dir, conf)| (Some(dir), conf))
            .unwrap_or((None, 0.0));

            let conf = (0.45 * hit.det_score + 0.55 * hit.cos_sim).clamp(0.45, 0.99);
            enemy_dets.push(EnemyDetection {
                hero_id: Some(hit.hero_id),
                uv: [u_ov, v_ov],
                world,
                zone_id,
                confidence: conf,
                source: DetectionSource::MinimapIcon,
                facing_world,
                facing_confidence,
            });
        }

        let core_ids = self.ally_core_matcher.enemy_ids();
        let mut ally_core_positions = Vec::new();
        if !core_ids.is_empty() {
            for hit in &matches.allies {
                if core_ids.contains(&hit.hero_id) && hit.cos_sim >= 0.45 {
                    let [u_ov, v_ov] = self.img_to_ov_uv(hit.cx / w, hit.cy / h);
                    let world = geom.overview.uv_to_world(u_ov, v_ov);
                    ally_core_positions.push((hit.hero_id, world));
                }
            }
        }

        self.pending_confirm = next_pending;
        (enemy_dets, ally_core_positions)
    }

    /// Unified polarity-aware, foreground-aware, multi-scale minimap hero detector.
    ///
    /// Replaces the brittle neon-red-only gate so enemy reappearances are detected immediately
    /// across ALL Dota 2 minimap settings:
    /// - `dota_minimap_simple_colors = false` (default 10-slot player colors, e.g. Pink/Olive/Cyan/DarkGreen/Brown),
    /// - `dota_minimap_simple_colors = true` (team-colored red/green arrows),
    /// - Watch Live / Spectator team-color polarity (`ally_side == Dire && radiant_is_green`),
    /// - `dota_minimap_primary_option = 3` (icons without arrows) and occluded arrows,
    /// - Custom `dota_minimap_hero_size` / dynamic `dota_minimap_hero_scalar` icon scales,
    /// - Icons partially crossed by the white camera viewport rectangle or lane creep dots.
    fn match_and_assign_enemies_unified(
        &mut self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        base_icon_px: f32,
        geom: &MapGeometry742a,
        now: Instant,
    ) -> Vec<EnemyDetection> {
        let w = minimap.width() as usize;
        let h = minimap.height() as usize;
        if w < 32 || h < 32 || self.matcher.template_count() == 0 {
            self.pending_confirm.clear();
            return Vec::new();
        }
        let alive_enemies: Vec<u32> = self
            .matcher
            .enemy_ids()
            .iter()
            .copied()
            .filter(|id| self.enemies.get(id).map(|e| e.alive).unwrap_or(true))
            .collect();
        if alive_enemies.is_empty() {
            self.pending_confirm.clear();
            return Vec::new();
        }

        let enemy_side = self.ally_side.opposite();
        let enemy_is_red = self.enemy_is_red();

        // 1. Build step=3px active scan mask combining:
        //    (a) ±21px around enemy team-colored AND 5-slot player-colored pixels,
        //    (b) brightness-normalized foreground change vs aligned 7.42a static backdrop,
        //    (c) ±24px local tracking windows around each alive enemy's last-seen UV.
        const STEP: usize = 3;
        const MARKER_DILATE: usize = 7;
        const FG_DILATE: usize = 2;
        let gw = w.div_ceil(STEP);
        let gh = h.div_ceil(STEP);
        let active_cell = self.build_active_scan_mask(
            minimap,
            backdrop,
            &alive_enemies,
            enemy_side,
            enemy_is_red,
            STEP,
            MARKER_DILATE,
            FG_DILATE,
        );

        let mut confirmed_candidates: Vec<ConfirmedCandidate> = Vec::new();
        let mut next_pending: HashMap<u32, PendingEnemyConfirm> = HashMap::new();

        // 2. Primary pass at `base_icon_px` across all alive enemies
        self.scan_and_verify_subset(
            minimap,
            backdrop,
            &active_cell,
            gw,
            gh,
            STEP,
            base_icon_px,
            &alive_enemies,
            &alive_enemies,
            enemy_side,
            enemy_is_red,
            geom,
            now,
            10,
            false,
            &mut confirmed_candidates,
            &mut next_pending,
        );

        // 3. Fallback alternate-scale coarse pass ONLY for alive enemies still unmatched at
        //    primary scale (runs immediately before scale calibration, then every 3rd frame
        //    to keep steady-state CPU minimal while still catching dynamically shrunk icons).
        if self.icon_px_override.is_none()
            && (self.calibrated_icon_px.is_none() || self.frame_counter.is_multiple_of(3))
        {
            let unmatched: Vec<u32> = alive_enemies
                .iter()
                .copied()
                .filter(|hid| !confirmed_candidates.iter().any(|c| c.hero_id == *hid))
                .collect();
            if !unmatched.is_empty() {
                let default_px = (w as f32 * 0.0833).clamp(16.0, 32.0);
                let alt_coarse_px = if base_icon_px >= default_px * 0.92 {
                    (base_icon_px * 0.78).clamp(15.0, 32.0)
                } else {
                    (base_icon_px * 1.24).clamp(16.0, 36.0)
                };
                if (alt_coarse_px - base_icon_px).abs() >= 2.0 {
                    self.scan_and_verify_subset(
                        minimap,
                        backdrop,
                        &active_cell,
                        gw,
                        gh,
                        STEP,
                        alt_coarse_px,
                        &unmatched,
                        &alive_enemies,
                        enemy_side,
                        enemy_is_red,
                        geom,
                        now,
                        5,
                        true,
                        &mut confirmed_candidates,
                        &mut next_pending,
                    );
                }
            }
        }

        // 4. Global highest-score assignment with tight 0.020 UV (~5.8px) dedup so stacked enemies
        //    fighting side-by-side are BOTH retained while preventing two heroes claiming one icon
        //    or a weak borderline match riding a strong hero's protruding directional arrow.
        confirmed_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut out: Vec<EnemyDetection> = Vec::new();
        let mut out_px_meta: Vec<([f32; 2], f32)> = Vec::new();
        let mut used_heroes: Vec<u32> = Vec::with_capacity(5);
        let min_side = (w as f32 * 0.055).max(15.0);
        let max_side = (w as f32 * 0.130).min(36.0);

        for cand in confirmed_candidates {
            let (hid, score, uv, winning_side) = (cand.hero_id, cand.score, cand.uv, cand.icon_px);
            if used_heroes.contains(&hid) {
                continue;
            }
            // Allow tightly stacked teamfight heroes (e.g. 4–5 enemies brawling on Bot Lane)
            // down to 0.013 UV (~3.7px) when the distinct hero template score is strong (>=0.72),
            // but reject weak half-empty matches (<0.74, fg<0.72) sitting within 0.068 UV (~19.5px)
            // of a confirmed strong hero (prevents riding another hero's protruding red arrow!).
            let min_sep = if score >= 0.72 { 0.013 } else { 0.020 };
            if out.iter().any(|d| {
                let dist = ((d.uv[0] - uv[0]).powi(2) + (d.uv[1] - uv[1]).powi(2)).sqrt();
                dist < min_sep
                    || (score < 0.74
                        && cand.fg_ratio < 0.72
                        && d.confidence >= 0.78
                        && dist < 0.068)
            }) {
                continue;
            }
            used_heroes.push(hid);
            next_pending.remove(&hid);
            self.record_halo_color_mode(score, cand.enemy_ring, cand.player_color_ring);
            if self.icon_px_override.is_none() && score >= 0.78 {
                let clamped = winning_side.clamp(min_side, max_side);
                self.calibrated_icon_px = Some(match self.calibrated_icon_px {
                    Some(cur) => cur * 0.80 + clamped * 0.20,
                    None => clamped,
                });
            }
            let world = geom.overview.uv_to_world(uv[0], uv[1]);
            let zone_id = geom.locate_zone(world[0], world[1]);
            let [u_img, v_img] = self.ov_to_img_uv(uv[0], uv[1]);
            out_px_meta.push(([u_img * w as f32, v_img * h as f32], winning_side));
            out.push(EnemyDetection {
                hero_id: Some(hid),
                uv,
                world,
                zone_id,
                confidence: score,
                source: DetectionSource::MinimapIcon,
                facing_world: None,
                facing_confidence: 0.0,
            });
        }

        // 5. Extract directional minimap arrow heading around each confirmed enemy icon (<= 5).
        if !out.is_empty() {
            let tower_centers_px: Vec<[f32; 2]> = geom
                .towers
                .iter()
                .filter(|t| {
                    t.side == enemy_side
                        && self
                            .tower_alive
                            .get(&t.entity_name)
                            .copied()
                            .unwrap_or(true)
                })
                .map(|t| {
                    let [tu, tv] = self.ov_to_img_uv(t.uv[0], t.uv[1]);
                    [tu * w as f32, tv * h as f32]
                })
                .collect();
            for i in 0..out.len() {
                let ([cx, cy], side_px) = out_px_meta[i];
                let other_centers: Vec<[f32; 2]> = out_px_meta
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, &(c, _))| c)
                    .collect();
                if let Some((heading, conf)) = extract_icon_arrow_heading(
                    minimap,
                    backdrop,
                    cx,
                    cy,
                    side_px,
                    enemy_side,
                    enemy_is_red,
                    &other_centers,
                    &tower_centers_px,
                ) {
                    out[i].facing_world = Some(heading);
                    out[i].facing_confidence = conf;
                }
            }
        }
        self.pending_confirm = next_pending;
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn build_active_scan_mask(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        alive_enemies: &[u32],
        enemy_side: Side,
        enemy_is_red: bool,
        step: usize,
        marker_dilate: usize,
        fg_dilate: usize,
    ) -> Vec<bool> {
        let w = minimap.width() as usize;
        let h = minimap.height() as usize;
        let gw = w.div_ceil(step);
        let gh = h.div_ceil(step);
        let raw = minimap.as_raw();
        let bg_raw = backdrop.map(|b| b.as_raw());

        let mut marker_cell = vec![false; gw * gh];
        let mut mm_rgb_sum = vec![[0u32; 3]; gw * gh];
        let mut bg_rgb_sum = vec![[0u32; 3]; gw * gh];
        let mut cell_cnt = vec![0u16; gw * gh];
        let mut cell_max_sat = vec![0u8; gw * gh];
        let mut cell_min_luma = vec![255u8; gw * gh];
        let mut cell_max_luma = vec![0u8; gw * gh];

        for y in 0..h {
            let gy = y / step;
            let row = y * w;
            let grow = gy * gw;
            for x in 0..w {
                let p = (row + x) * 4;
                let (r, g, b) = (raw[p] as i32, raw[p + 1] as i32, raw[p + 2] as i32);
                let cidx = grow + (x / step);
                cell_cnt[cidx] = cell_cnt[cidx].saturating_add(1);
                mm_rgb_sum[cidx][0] += r as u32;
                mm_rgb_sum[cidx][1] += g as u32;
                mm_rgb_sum[cidx][2] += b as u32;

                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let sat = (max_c - min_c) as u8;
                if sat > cell_max_sat[cidx] {
                    cell_max_sat[cidx] = sat;
                }
                let luma = ((299 * r + 587 * g + 114 * b) / 1000).clamp(0, 255) as u8;
                if luma < cell_min_luma[cidx] {
                    cell_min_luma[cidx] = luma;
                }
                if luma > cell_max_luma[cidx] {
                    cell_max_luma[cidx] = luma;
                }

                let mut bg_diff_ok = true;
                if let Some(braw) = bg_raw {
                    let (br, bgc, bb) = (braw[p] as i32, braw[p + 1] as i32, braw[p + 2] as i32);
                    bg_rgb_sum[cidx][0] += br as u32;
                    bg_rgb_sum[cidx][1] += bgc as u32;
                    bg_rgb_sum[cidx][2] += bb as u32;
                    bg_diff_ok = bg_ray_residual(
                        r as f32, g as f32, b as f32, br as f32, bgc as f32, bb as f32,
                    ) >= 30.0;
                }

                let is_enemy_team = if enemy_is_red {
                    r >= 160 && r - g >= 70 && r - b >= 70
                } else {
                    g >= 150 && g - r >= 55 && g - b >= 45
                };
                if is_enemy_team || (bg_diff_ok && is_enemy_player_color_pixel(r, g, b, enemy_side))
                {
                    marker_cell[cidx] = true;
                }
            }
        }

        let mut active = dilate_grid_2d(&marker_cell, gw, gh, marker_dilate);

        if bg_raw.is_some() {
            // Brightness-normalized foreground change detection vs static backdrop:
            // under Dota 2 fog of war terrain dims uniformly (~0.35..0.52x) with low normalized
            // residual, whereas ANY hero icon (even with zero arrow) produces a strong residual.
            let mut cell_mm = vec![[0.0f32; 3]; gw * gh];
            let mut cell_bg = vec![[0.0f32; 3]; gw * gh];
            let mut cell_mm_luma = vec![0.0f32; gw * gh];
            let mut cell_bg_luma = vec![0.0f32; gw * gh];
            for i in 0..(gw * gh) {
                let c = (cell_cnt[i] as f32).max(1.0);
                let mr = mm_rgb_sum[i][0] as f32 / c;
                let mg = mm_rgb_sum[i][1] as f32 / c;
                let mb = mm_rgb_sum[i][2] as f32 / c;
                let br = bg_rgb_sum[i][0] as f32 / c;
                let bgc = bg_rgb_sum[i][1] as f32 / c;
                let bb = bg_rgb_sum[i][2] as f32 / c;
                cell_mm[i] = [mr, mg, mb];
                cell_bg[i] = [br, bgc, bb];
                cell_mm_luma[i] = 0.299 * mr + 0.587 * mg + 0.114 * mb;
                cell_bg_luma[i] = 0.299 * br + 0.587 * bgc + 0.114 * bb;
            }

            let mut fg_cell = vec![false; gw * gh];
            for gy in 0..gh {
                for gx in 0..gw {
                    let idx = gy * gw + gx;
                    let mm = cell_mm[idx];
                    let bg = cell_bg[idx];
                    // Fog-invariant per-cell ray residual: empty fog-of-war boundaries lie along
                    // the backdrop RGB ray (`alpha * bg`) and stay near 0, whereas hero icons
                    // deviate strongly in chromaticity or dark/bright outline intensity.
                    let res = bg_ray_residual(mm[0], mm[1], mm[2], bg[0], bg[1], bg[2]);
                    let mm_sat = mm[0].max(mm[1]).max(mm[2]) - mm[0].min(mm[1]).min(mm[2]);
                    let bg_sat = bg[0].max(bg[1]).max(bg[2]) - bg[0].min(bg[1]).min(bg[2]);
                    let lift = cell_mm_luma[idx] - cell_bg_luma[idx];
                    if res >= 28.0 || (mm_sat >= 56.0 && (mm_sat - bg_sat) >= 26.0) || lift >= 36.0
                    {
                        fg_cell[idx] = true;
                    }
                }
            }
            let fg_dil = dilate_grid_2d(&fg_cell, gw, gh, fg_dilate);
            for (dst, &src) in active.iter_mut().zip(fg_dil.iter()) {
                *dst |= src;
            }
        } else {
            // No static backdrop available: activate every non-flat cell so icons are never missed.
            for i in 0..(gw * gh) {
                if cell_max_sat[i] >= 24 || cell_max_luma[i].saturating_sub(cell_min_luma[i]) >= 16
                {
                    active[i] = true;
                }
            }
        }

        // Also include cells that changed vs `prev_minimap` (excluding white camera box border)
        // so dark-toned heroes flashing over lit terrain are always scanned even if their
        // local 3x3 brightness ratio looks similar to static terrain.
        if let Some(prev) = self.prev_minimap.as_ref() {
            if prev.width() == minimap.width() && prev.height() == minimap.height() {
                let praw = prev.as_raw();
                let mut diff_cell = vec![false; gw * gh];
                let mut any_diff = false;
                for y in 0..h {
                    let gy = y / step;
                    let row = y * w;
                    let grow = gy * gw;
                    for x in 0..w {
                        let p = (row + x) * 4;
                        let (r, g, b) = (raw[p] as i32, raw[p + 1] as i32, raw[p + 2] as i32);
                        let (pr, pg, pb) = (praw[p] as i32, praw[p + 1] as i32, praw[p + 2] as i32);
                        let cur_white =
                            r.min(g).min(b) >= 215 && (r.max(g).max(b) - r.min(g).min(b)) <= 24;
                        let prev_white = pr.min(pg).min(pb) >= 215
                            && (pr.max(pg).max(pb) - pr.min(pg).min(pb)) <= 24;
                        if cur_white || prev_white {
                            continue;
                        }
                        if (r - pr).abs() + (g - pg).abs() + (b - pb).abs() >= 54 {
                            diff_cell[grow + (x / step)] = true;
                            any_diff = true;
                        }
                    }
                }
                if any_diff {
                    let diff_dil = dilate_grid_2d(&diff_cell, gw, gh, fg_dilate.max(2));
                    for (dst, &src) in active.iter_mut().zip(diff_dil.iter()) {
                        *dst |= src;
                    }
                }
            }
        }

        // Always activate a ±24px window around each alive enemy's last-seen position so
        // continuous tracking never drops out when a hero walks across dark or static terrain.
        let seed_r = (24usize).div_ceil(step);
        for &hid in alive_enemies {
            if let Some(uv_ov) = self.enemies.get(&hid).and_then(|e| e.last_seen_uv) {
                let [u_img, v_img] = self.ov_to_img_uv(uv_ov[0], uv_ov[1]);
                let gx0 = ((u_img * w as f32) as usize / step).min(gw.saturating_sub(1));
                let gy0 = ((v_img * h as f32) as usize / step).min(gh.saturating_sub(1));
                for gy in gy0.saturating_sub(seed_r)..=(gy0 + seed_r).min(gh.saturating_sub(1)) {
                    let row = gy * gw;
                    for gx in gx0.saturating_sub(seed_r)..=(gx0 + seed_r).min(gw.saturating_sub(1))
                    {
                        active[row + gx] = true;
                    }
                }
            }
        }

        active
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_and_verify_subset(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        active_cell: &[bool],
        gw: usize,
        gh: usize,
        step: usize,
        search_icon_px: f32,
        target_enemies: &[u32],
        all_alive_enemies: &[u32],
        enemy_side: Side,
        enemy_is_red: bool,
        geom: &MapGeometry742a,
        now: Instant,
        max_peaks_per_hero: usize,
        is_alt_scale_fallback: bool,
        confirmed_out: &mut Vec<ConfirmedCandidate>,
        next_pending: &mut HashMap<u32, PendingEnemyConfirm>,
    ) {
        let w = minimap.width() as usize;
        let h = minimap.height() as usize;
        let n_targets = target_enemies.len();
        if n_targets == 0 {
            return;
        }

        let mut coarse_peaks: Vec<Vec<(f32, f32, f32)>> = vec![Vec::with_capacity(96); n_targets];
        let mut patch = PatchF32::zeroed();
        let mut target_scores = vec![f32::NEG_INFINITY; n_targets];
        let mut all_scores = vec![f32::NEG_INFINITY; all_alive_enemies.len()];
        let margin_px = (search_icon_px * 0.30).max(7.0);
        let max_cx = w as f32 - margin_px;
        let max_cy = h as f32 - margin_px;
        let half_step = step as f32 * 0.5;

        for gy in 0..gh {
            let cy = (gy * step) as f32 + half_step;
            if cy < margin_px || cy > max_cy {
                continue;
            }
            let grow = gy * gw;
            for gx in 0..gw {
                if !active_cell[grow + gx] {
                    continue;
                }
                let cx = (gx * step) as f32 + half_step;
                if cx < margin_px || cx > max_cx {
                    continue;
                }
                sample_patch_f32_nearest(minimap, cx, cy, search_icon_px, &mut patch);
                self.matcher
                    .score_patch_for_enemies(&patch, target_enemies, &mut target_scores);
                for (ti, &sc) in target_scores.iter().enumerate() {
                    if sc >= 0.30 {
                        coarse_peaks[ti].push((sc, cx, cy));
                    }
                }
            }
        }

        let alt_scales = [
            (search_icon_px * 0.78).clamp(15.0, 36.0),
            (search_icon_px * 0.88).clamp(15.0, 36.0),
            (search_icon_px * 1.12).clamp(15.0, 36.0),
            (search_icon_px * 1.24).clamp(15.0, 36.0),
        ];

        for (ti, &hid) in target_enemies.iter().enumerate() {
            let list = &mut coarse_peaks[ti];
            list.sort_by(|a, b| b.0.total_cmp(&a.0));

            let mut top_peaks: Vec<(f32, f32)> = Vec::with_capacity(max_peaks_per_hero + 1);
            for &(_, px, py) in list.iter() {
                if top_peaks
                    .iter()
                    .all(|&(ox, oy)| (ox - px).powi(2) + (oy - py).powi(2) >= 81.0)
                {
                    top_peaks.push((px, py));
                    if top_peaks.len() >= max_peaks_per_hero {
                        break;
                    }
                }
            }
            // Also seed the hero's last-seen pixel position if not already covered nearby
            if let Some(uv_ov) = self.enemies.get(&hid).and_then(|e| e.last_seen_uv) {
                let [u_img, v_img] = self.ov_to_img_uv(uv_ov[0], uv_ov[1]);
                let lx = (u_img * w as f32).clamp(margin_px, max_cx);
                let ly = (v_img * h as f32).clamp(margin_px, max_cy);
                if top_peaks
                    .iter()
                    .all(|&(ox, oy)| (ox - lx).powi(2) + (oy - ly).powi(2) >= 36.0)
                {
                    top_peaks.push((lx, ly));
                }
            }
            if top_peaks.is_empty() {
                continue;
            }

            let ei_in_all = all_alive_enemies
                .iter()
                .position(|&id| id == hid)
                .unwrap_or(0);
            let mut best_local_confirmed: Option<ConfirmedCandidate> = None;
            let mut best_confirmed: Option<ConfirmedCandidate> = None;
            let mut best_pending: Option<(f32, [f32; 2], [f32; 2])> = None;

            for (pcx, pcy) in top_peaks {
                // Two-stage bilinear refinement (`[-4,-2,0,2,4]` then `[-1,0,1]`) covers a full
                // ±5px window around the 4px coarse peak so asymmetric icons never stall off-center.
                let mut best_sc = f32::NEG_INFINITY;
                let mut best_xy = [pcx, pcy];
                let mut best_side = search_icon_px;
                for &dy in &[-4.0f32, -2.0, 0.0, 2.0, 4.0] {
                    let fy = pcy + dy;
                    if fy < 6.0 || fy > h as f32 - 6.0 {
                        continue;
                    }
                    for &dx in &[-4.0f32, -2.0, 0.0, 2.0, 4.0] {
                        let fx = pcx + dx;
                        if fx < 6.0 || fx > w as f32 - 6.0 {
                            continue;
                        }
                        sample_patch_f32_bilinear(minimap, fx, fy, search_icon_px, &mut patch);
                        let sc = self.matcher.score_patch_for_hero(&patch, hid);
                        if sc > best_sc {
                            best_sc = sc;
                            best_xy = [fx, fy];
                        }
                    }
                }
                let mid_xy = best_xy;
                for dy in -1..=1 {
                    let fy = mid_xy[1] + dy as f32;
                    if fy < 6.0 || fy > h as f32 - 6.0 {
                        continue;
                    }
                    for dx in -1..=1 {
                        let fx = mid_xy[0] + dx as f32;
                        if fx < 6.0 || fx > w as f32 - 6.0 {
                            continue;
                        }
                        sample_patch_f32_bilinear(minimap, fx, fy, search_icon_px, &mut patch);
                        let sc = self.matcher.score_patch_for_hero(&patch, hid);
                        if sc > best_sc {
                            best_sc = sc;
                            best_xy = [fx, fy];
                        }
                    }
                }

                // Outlier-aware occlusion rescore (camera box border / lane creep dot on face):
                // probe center first, only expanding [-1..+1] if an occluder actually boosts score.
                if (0.40..0.74).contains(&best_sc) {
                    sample_patch_f32_bilinear(
                        minimap,
                        best_xy[0],
                        best_xy[1],
                        search_icon_px,
                        &mut patch,
                    );
                    let center_rob = self.matcher.score_patch_for_hero_robust(&patch, hid);
                    if center_rob > best_sc + 0.01 {
                        let mut rob_best = center_rob;
                        let mut rob_xy = best_xy;
                        for dy in -1..=1 {
                            let fy = best_xy[1] + dy as f32;
                            if fy < 6.0 || fy > h as f32 - 6.0 {
                                continue;
                            }
                            for dx in -1..=1 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let fx = best_xy[0] + dx as f32;
                                if fx < 6.0 || fx > w as f32 - 6.0 {
                                    continue;
                                }
                                sample_patch_f32_bilinear(
                                    minimap,
                                    fx,
                                    fy,
                                    search_icon_px,
                                    &mut patch,
                                );
                                let sc = self.matcher.score_patch_for_hero_robust(&patch, hid);
                                if sc > rob_best {
                                    rob_best = sc;
                                    rob_xy = [fx, fy];
                                }
                            }
                        }
                        best_sc = rob_best;
                        best_xy = rob_xy;
                    }
                }

                // Multi-scale ladder for custom `dota_minimap_hero_size` / dynamic hero scalar
                if (0.42..0.80).contains(&best_sc) {
                    let mut improved_scale = None;
                    for &sc_px in &alt_scales {
                        if (sc_px - best_side).abs() < 1.0 {
                            continue;
                        }
                        sample_patch_f32_bilinear(
                            minimap, best_xy[0], best_xy[1], sc_px, &mut patch,
                        );
                        let sc = self.matcher.score_patch_for_hero(&patch, hid);
                        if sc > best_sc + 0.025 {
                            best_sc = sc;
                            best_side = sc_px;
                            improved_scale = Some(sc_px);
                        }
                    }
                    if let Some(win_side) = improved_scale {
                        if best_sc >= 0.44 {
                            let mut re_xy = best_xy;
                            for dy in -2..=2 {
                                let fy = best_xy[1] + dy as f32;
                                if fy < 6.0 || fy > h as f32 - 6.0 {
                                    continue;
                                }
                                for dx in -2..=2 {
                                    let fx = best_xy[0] + dx as f32;
                                    if fx < 6.0 || fx > w as f32 - 6.0 {
                                        continue;
                                    }
                                    sample_patch_f32_bilinear(
                                        minimap, fx, fy, win_side, &mut patch,
                                    );
                                    let sc = self.matcher.score_patch_for_hero(&patch, hid);
                                    if sc > best_sc {
                                        best_sc = sc;
                                        re_xy = [fx, fy];
                                    }
                                }
                            }
                            best_xy = re_xy;
                            if (0.42..0.74).contains(&best_sc) {
                                sample_patch_f32_bilinear(
                                    minimap, best_xy[0], best_xy[1], win_side, &mut patch,
                                );
                                let rob = self.matcher.score_patch_for_hero_robust(&patch, hid);
                                if rob > best_sc {
                                    best_sc = rob;
                                }
                            }
                        }
                    }
                }

                if best_sc < 0.55 {
                    continue;
                }

                // Evaluate all alive enemies + ally cross-check at exact refined `(best_xy, best_side)`
                sample_patch_f32_bilinear(minimap, best_xy[0], best_xy[1], best_side, &mut patch);
                self.matcher
                    .score_patch_for_enemies(&patch, all_alive_enemies, &mut all_scores);
                let std_score = all_scores[ei_in_all];
                let raw_score = self
                    .matcher
                    .score_patch_for_hero_robust(&patch, hid)
                    .max(std_score);
                let used_robust = raw_score > std_score + 0.005;
                let second_sc = all_alive_enemies
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != ei_in_all)
                    .map(|(j, &other_id)| {
                        if used_robust {
                            self.matcher
                                .score_patch_for_hero_robust(&patch, other_id)
                                .max(all_scores[j])
                        } else {
                            all_scores[j]
                        }
                    })
                    .fold(-1.0f32, f32::max);
                let margin = raw_score - second_sc;

                // Hard solid-team-square rejection (towers/base structures)
                if inner_solid_team_ratio(minimap, best_xy[0], best_xy[1], best_side, enemy_is_red)
                    > 0.50
                {
                    continue;
                }

                // Ally hero template cross-check: reject true allied hero icons cleanly without
                // penalizing enemies standing beside green ally creeps, wards, or towers!
                let ally_best = if self.ally_matcher.template_count() > 0 {
                    self.ally_matcher.best_score_patch(&patch)
                } else {
                    f32::NEG_INFINITY
                };
                if ally_best >= raw_score - 0.04 && ally_best >= 0.56 {
                    continue;
                }

                let (ally_ring, enemy_ring, player_color_ring) = sample_halo_counts(
                    minimap,
                    backdrop,
                    best_xy[0],
                    best_xy[1],
                    best_side,
                    enemy_side,
                    enemy_is_red,
                );
                let fg_ratio = patch_foreground_change_ratio(
                    minimap, backdrop, best_xy[0], best_xy[1], best_side,
                );
                let frame_change = patch_frame_change_ratio(
                    minimap,
                    self.prev_minimap.as_ref(),
                    best_xy[0],
                    best_xy[1],
                    best_side,
                );
                let is_fresh_flash = frame_change.is_some_and(|r| r >= 0.28);

                let effective_player_ring = if self.uses_simple_team_colors() {
                    0
                } else {
                    player_color_ring
                };

                // Polarity-aware ally halo guard: even if only partial ally templates are loaded
                // (e.g. live spectator before full draft handoff), reject strong ally-halo spots
                // that lack enemy red or non-green player-color evidence.
                if ally_ring >= 16
                    && enemy_ring < 4
                    && effective_player_ring < 6
                    && raw_score < 0.76
                {
                    continue;
                }
                if self.ally_matcher.template_count() == 0
                    && ally_ring >= 14
                    && ally_ring > enemy_ring.saturating_mul(2)
                    && effective_player_ring < 8
                    && raw_score < 0.76
                {
                    continue;
                }

                let u_img = (best_xy[0] / w as f32).clamp(0.0, 1.0);
                let v_img = (best_xy[1] / h as f32).clamp(0.0, 1.0);
                let [u_ov, v_ov] = self.img_to_ov_uv(u_img, v_img);
                let world = geom.overview.uv_to_world(u_ov, v_ov);

                let near_enemy_tower = geom.outer_towers().into_iter().any(|t| {
                    t.side == enemy_side
                        && self
                            .tower_alive
                            .get(&t.entity_name)
                            .copied()
                            .unwrap_or(true)
                        && ((t.uv[0] - u_ov).powi(2) + (t.uv[1] - v_ov).powi(2)).sqrt() < 0.032
                });
                // Active 7.42a red Tormentor crystal icon sits directly on the VPK tormentor
                // spawner and can shrink-fit small hero icons (e.g. Techies at 18.7px).
                let near_tormentor = geom.objectives.iter().any(|o| {
                    o.kind == "tormentor"
                        && ((o.uv[0] - u_ov).powi(2) + (o.uv[1] - v_ov).powi(2)).sqrt() < 0.042
                });
                let near_static_red_obj = near_enemy_tower || near_tormentor;
                let border_clipped = best_xy[0] < 14.0
                    || best_xy[0] > w as f32 - 14.0
                    || best_xy[1] < 14.0
                    || best_xy[1] > h as f32 - 14.0;

                // Require actual hero-face foreground (`fg_ratio >= 0.34`) alongside enemy halo so
                // a small red lane creep dot passing empty terrain (`fg_ratio = 0.00..0.15`) NEVER
                // triggers `has_enemy_halo`; on HUD-bezel-clipped edges require a clear strong halo
                // (retains real border-clipped heroes with blazing red arrows while rejecting
                // brown HUD bezel / neutral-camp edge FPs).
                let fg_val = fg_ratio.unwrap_or(1.0);
                let has_enemy_halo = if border_clipped {
                    (enemy_ring >= 16 || effective_player_ring >= 18) && fg_val >= 0.42
                } else {
                    (enemy_ring >= 8 || effective_player_ring >= 10) && fg_val >= 0.34
                };
                let has_fg = fg_ratio.map(|r| r >= 0.44).unwrap_or(false)
                    || (is_fresh_flash && fg_ratio.map(|r| r >= 0.25).unwrap_or(true));

                let mut min_thresh: f32 = if near_tormentor {
                    // Active Tormentor icon is bright red & ~16px wide; require strong face match.
                    0.78
                } else if has_enemy_halo {
                    if near_enemy_tower {
                        0.68
                    } else {
                        0.64
                    }
                } else if has_fg {
                    // Without an enemy halo, static map icons (Fountain shop, Secret Shop, neutral
                    // camps) can correlate at 0.57..0.69 against grey/blue portraits. Require a
                    // strong template score (>= 0.75) unless an enemy halo confirms a live hero.
                    if near_enemy_tower {
                        0.78
                    } else {
                        0.75
                    }
                } else {
                    0.82
                };

                // Once true icon scale is calibrated on this monitor, penalize the every-3rd-frame
                // shrunk `alt_px` pass so tiny 15–18px static map icons (Tormentor / Twin Gate /
                // Lotus Pool / Ward) cannot blink on/off at 0.64..0.68.
                let post_cal_alt_scale = is_alt_scale_fallback && self.calibrated_icon_px.is_some();
                if post_cal_alt_scale {
                    min_thresh = (min_thresh + 0.08).min(0.84);
                }

                // Anti-ping-pong continuity & sudden cross-map jump guard:
                // When a hero was JUST seen visible (< 3.5s ago), prefer local continuity near
                // `prev_w` (<= 1800u) and require 2-frame `pending_confirm` for any sudden
                // cross-map jump (> 2800u) so a 1-frame far-corner false blip can NEVER make a
                // visible hero ping-pong back and forth across the map every second!
                // Missing heroes (`!st.visible_now`) keep immediate cross-map reappearance.
                let mut is_local_continuity = false;
                let mut is_sudden_cross_map_jump = false;
                if let Some(st) = self.enemies.get(&hid) {
                    if st.visible_now {
                        let secs_since_seen = st
                            .last_seen_wall
                            .map(|t| now.duration_since(t).as_secs_f32())
                            .unwrap_or(99.0);
                        if secs_since_seen < 3.5 {
                            if let Some(prev_w) = st.last_seen_world {
                                let dist = ((world[0] - prev_w[0]).powi(2)
                                    + (world[1] - prev_w[1]).powi(2))
                                .sqrt();
                                if dist <= 1800.0 {
                                    is_local_continuity = true;
                                    if dist <= 1200.0
                                        && has_enemy_halo
                                        && !near_tormentor
                                        && !post_cal_alt_scale
                                        && ally_best < raw_score - 0.04
                                    {
                                        min_thresh = (min_thresh - 0.05).max(0.58);
                                    }
                                } else if dist > 2800.0 {
                                    is_sudden_cross_map_jump = true;
                                    min_thresh = (min_thresh + 0.05).min(0.84);
                                }
                            }
                        }
                    }
                }

                // Slightly relax threshold for a genuine newly-appearing transient flash (e.g.,
                // tapping a Watcher or one-shotting a creep wave) that has strong discrimination
                // margin and clearly does not match an allied hero.
                if is_fresh_flash
                    && !is_sudden_cross_map_jump
                    && !near_static_red_obj
                    && !post_cal_alt_scale
                    && margin >= 0.06
                    && ally_best < raw_score - 0.10
                    && (has_enemy_halo || has_fg)
                {
                    min_thresh = (min_thresh - 0.03).max(0.60);
                }

                // ByteTrack-style fog reappearance protection:
                // Protect fog beliefs (both active ghosts and initial fog) from single-frame
                // borderline FPs: require 2-frame confirmation when `!visible_now` and the match is
                // borderline (`< 0.78`) either without an enemy halo or far from last-seen spot,
                // unless it is a genuine fresh transient flash out of fog (`is_fresh_flash`) with
                // solid margin.
                let needs_reappear_confirm = self.enemies.get(&hid).is_some_and(|st| {
                    if st.visible_now {
                        return false;
                    }
                    let far_from_last = st
                        .last_seen_world
                        .map(|pw| {
                            ((world[0] - pw[0]).powi(2) + (world[1] - pw[1]).powi(2)).sqrt()
                                > 1800.0
                        })
                        .unwrap_or(false);
                    let borderline_trigger = if st.last_seen_clock.is_some() {
                        far_from_last || !has_enemy_halo
                    } else {
                        !has_enemy_halo
                    };
                    borderline_trigger
                        && raw_score < 0.78
                        && !(is_fresh_flash && margin >= 0.05 && ally_best < raw_score - 0.08)
                });
                let needs_two_frame = is_sudden_cross_map_jump || needs_reappear_confirm;

                let make_cand = || ConfirmedCandidate {
                    hero_id: hid,
                    score: raw_score,
                    uv: [u_ov, v_ov],
                    icon_px: best_side,
                    fg_ratio: fg_val,
                    enemy_ring,
                    player_color_ring,
                };

                let margin_ok = margin >= 0.035 || raw_score >= 0.74;
                if raw_score >= min_thresh && margin_ok && !needs_two_frame {
                    if is_local_continuity
                        && best_local_confirmed
                            .as_ref()
                            .map(|b| raw_score > b.score)
                            .unwrap_or(true)
                    {
                        best_local_confirmed = Some(make_cand());
                    }
                    if best_confirmed
                        .as_ref()
                        .map(|b| raw_score > b.score)
                        .unwrap_or(true)
                    {
                        best_confirmed = Some(make_cand());
                    }
                } else if (needs_two_frame && raw_score >= min_thresh && margin_ok)
                    || (!is_sudden_cross_map_jump
                        && !post_cal_alt_scale
                        && has_enemy_halo
                        && raw_score >= (min_thresh - 0.05).max(0.60)
                        && margin >= 0.05
                        && !near_static_red_obj
                        && ally_best < raw_score - 0.08)
                {
                    // 2-frame temporal confirmation (<= 1.2s TTL) for sudden cross-map jumps & occluded heroes
                    let matches_prev = self
                        .pending_confirm
                        .get(&hid)
                        .is_some_and(|prev| prev.matches(world, now, 1500.0));
                    if matches_prev {
                        if best_confirmed
                            .as_ref()
                            .map(|b| raw_score > b.score)
                            .unwrap_or(true)
                        {
                            best_confirmed = Some(make_cand());
                        }
                    } else if best_pending
                        .map(|(bs, _, _)| raw_score > bs)
                        .unwrap_or(true)
                    {
                        best_pending = Some((raw_score, [u_ov, v_ov], world));
                    }
                }
            }

            // Local continuity always wins when the hero is still clearly matched near `prev_w`
            if let Some(cand) = best_local_confirmed.or(best_confirmed) {
                confirmed_out.push(cand);
            } else if let Some((_, _, world)) = best_pending {
                next_pending.insert(
                    hid,
                    PendingEnemyConfirm {
                        world,
                        seen_at: now,
                    },
                );
            }
        }
    }

    /// Lightweight team-color-proximity detector for the 2–3 allied Pos 1/2/3 core heroes on the
    /// same minimap frame (<0.3ms). Explicitly ignores Pos 4/5 supports so TP-to-safe-wave knows
    /// whether an allied core is already clearing a lane wave or camp.
    fn match_ally_cores_green_proximity(
        &self,
        minimap: &RgbaImage,
        icon_px: f32,
        geom: &MapGeometry742a,
    ) -> Vec<(u32, [f32; 2])> {
        let w = minimap.width() as usize;
        let h = minimap.height() as usize;
        let core_ids = self.ally_core_matcher.enemy_ids();
        if w < 32 || h < 32 || core_ids.is_empty() {
            return Vec::new();
        }
        let ally_is_green = self.enemy_is_red();
        const STEP: usize = 4;
        const DILATE: usize = 5;
        let gw = w.div_ceil(STEP);
        let gh = h.div_ceil(STEP);
        let mut cell_ally = vec![false; gw * gh];
        let raw = minimap.as_raw();
        for y in 0..h {
            let gy = y / STEP;
            let row = y * w;
            let grow = gy * gw;
            for x in 0..w {
                let p = (row + x) * 4;
                let (r, g, b) = (raw[p] as i32, raw[p + 1] as i32, raw[p + 2] as i32);
                let is_ally = if ally_is_green {
                    g >= 145 && g - r >= 45 && g - b >= 35
                } else {
                    r >= 160 && r - g >= 70 && r - b >= 70
                };
                if is_ally {
                    cell_ally[grow + (x / STEP)] = true;
                }
            }
        }
        let near_ally = dilate_grid_2d(&cell_ally, gw, gh, DILATE);

        let n = core_ids.len();
        let mut coarse_peaks: Vec<Vec<(f32, f32, f32)>> = vec![Vec::with_capacity(32); n];
        let mut patch = PatchF32::zeroed();
        let mut scores = vec![f32::NEG_INFINITY; n];
        let margin_px = (icon_px * 0.35).max(8.0);
        let max_cx = w as f32 - margin_px;
        let max_cy = h as f32 - margin_px;

        for gy in 0..gh {
            let cy = (gy * STEP) as f32 + 2.0;
            if cy < margin_px || cy > max_cy {
                continue;
            }
            let grow = gy * gw;
            for gx in 0..gw {
                if !near_ally[grow + gx] {
                    continue;
                }
                let cx = (gx * STEP) as f32 + 2.0;
                if cx < margin_px || cx > max_cx {
                    continue;
                }
                sample_patch_f32_nearest(minimap, cx, cy, icon_px, &mut patch);
                self.ally_core_matcher
                    .score_patch_for_enemies(&patch, core_ids, &mut scores);
                for (ci, &sc) in scores.iter().enumerate() {
                    if sc >= 0.42 {
                        coarse_peaks[ci].push((sc, cx, cy));
                    }
                }
            }
        }

        let mut candidates: Vec<(u32, f32, [f32; 2])> = Vec::new();
        for (ci, &hid) in core_ids.iter().enumerate() {
            let list = &mut coarse_peaks[ci];
            if list.is_empty() {
                continue;
            }
            list.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut top_peaks: Vec<(f32, f32)> = Vec::with_capacity(3);
            for &(_, px, py) in list.iter() {
                if top_peaks
                    .iter()
                    .all(|&(ox, oy)| (ox - px).powi(2) + (oy - py).powi(2) >= 144.0)
                {
                    top_peaks.push((px, py));
                    if top_peaks.len() >= 3 {
                        break;
                    }
                }
            }
            let mut best: Option<(f32, [f32; 2])> = None;
            for (pcx, pcy) in top_peaks {
                let mut best_sc = f32::NEG_INFINITY;
                let mut best_xy = [pcx, pcy];
                for dy in -2..=2 {
                    let fy = pcy + dy as f32;
                    if fy < 6.0 || fy > h as f32 - 6.0 {
                        continue;
                    }
                    for dx in -2..=2 {
                        let fx = pcx + dx as f32;
                        if fx < 6.0 || fx > w as f32 - 6.0 {
                            continue;
                        }
                        sample_patch_f32_bilinear(minimap, fx, fy, icon_px, &mut patch);
                        let sc = self.ally_core_matcher.score_patch_for_hero(&patch, hid);
                        if sc > best_sc {
                            best_sc = sc;
                            best_xy = [fx, fy];
                        }
                    }
                }
                if best_sc < 0.68 {
                    continue;
                }
                let (ring_green, ring_red) =
                    sample_team_ring_counts(minimap, best_xy[0], best_xy[1], icon_px);
                let (ring_ally, ring_enemy) = if ally_is_green {
                    (ring_green, ring_red)
                } else {
                    (ring_red, ring_green)
                };
                if ring_ally < 8 || ring_enemy > ring_ally.saturating_mul(2) {
                    continue;
                }
                let u_img = (best_xy[0] / w as f32).clamp(0.0, 1.0);
                let v_img = (best_xy[1] / h as f32).clamp(0.0, 1.0);
                let [u_ov, v_ov] = self.img_to_ov_uv(u_img, v_img);
                if best.map(|(bs, _)| best_sc > bs).unwrap_or(true) {
                    best = Some((best_sc, [u_ov, v_ov]));
                }
            }
            if let Some((sc, uv)) = best {
                candidates.push((hid, sc, uv));
            }
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out: Vec<(u32, [f32; 2])> = Vec::new();
        let mut used_uvs: Vec<[f32; 2]> = Vec::new();
        for (hid, _sc, uv) in candidates {
            if used_uvs
                .iter()
                .any(|u| ((u[0] - uv[0]).powi(2) + (u[1] - uv[1]).powi(2)).sqrt() < 0.022)
            {
                continue;
            }
            used_uvs.push(uv);
            out.push((hid, geom.overview.uv_to_world(uv[0], uv[1])));
        }
        out
    }

    /// Auto-detects whether Radiant buildings/creeps are rendered GREEN or RED on this minimap.
    /// In Watch Live / Spectator mode (and Team-Colors mode), Radiant is always GREEN and Dire
    /// is always RED even when `ally_side == Side::Dire`; in Ally-Green Dire live mode, Dire is GREEN.
    fn calibrate_team_color_polarity(&mut self, minimap: &RgbaImage, geom: &MapGeometry742a) {
        let w = minimap.width();
        let h = minimap.height();
        if w < 16 || h < 16 {
            return;
        }
        let mut rad_green_votes = 0i32;
        let mut rad_red_votes = 0i32;
        for t in &geom.towers {
            if t.tier <= 2
                && !self
                    .tower_alive
                    .get(&t.entity_name)
                    .copied()
                    .unwrap_or(true)
            {
                continue;
            }
            let [tu, tv] = self.ov_to_img_uv(t.uv[0], t.uv[1]);
            let px = (tu * (w.saturating_sub(1)) as f32).round() as i32;
            let py = (tv * (h.saturating_sub(1)) as f32).round() as i32;
            let mut g_hits = 0i32;
            let mut r_hits = 0i32;
            for dy in -3..=3 {
                for dx in -3..=3 {
                    let x = (px + dx).clamp(0, w.saturating_sub(1) as i32) as u32;
                    let y = (py + dy).clamp(0, h.saturating_sub(1) as i32) as u32;
                    let p = minimap.get_pixel(x, y);
                    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
                    if g >= 120 && g - r >= 30 && g - b >= 25 {
                        g_hits += 1;
                    } else if r >= 135 && r - g >= 45 && r - b >= 45 {
                        r_hits += 1;
                    }
                }
            }
            match t.side {
                Side::Radiant => {
                    rad_green_votes += g_hits;
                    rad_red_votes += r_hits;
                }
                Side::Dire => {
                    rad_green_votes += r_hits;
                    rad_red_votes += g_hits;
                }
            }
        }
        if (rad_green_votes - rad_red_votes).abs() >= 10 {
            self.radiant_is_green = rad_green_votes > rad_red_votes;
        }
    }

    fn update_outer_towers(&mut self, minimap: &RgbaImage, geom: &MapGeometry742a) {
        let w = minimap.width();
        let h = minimap.height();
        for t in geom.outer_towers() {
            if !self
                .tower_alive
                .get(&t.entity_name)
                .copied()
                .unwrap_or(true)
            {
                continue;
            }
            let [tu, tv] = self.ov_to_img_uv(t.uv[0], t.uv[1]);
            let px = (tu * (w.saturating_sub(1)) as f32).round() as i32;
            let py = (tv * (h.saturating_sub(1)) as f32).round() as i32;
            let mut color_hits = 0usize;
            let expect_green = match t.side {
                Side::Radiant => self.radiant_is_green,
                Side::Dire => !self.radiant_is_green,
            };
            for dy in -3..=3 {
                for dx in -3..=3 {
                    let x = (px + dx).clamp(0, w.saturating_sub(1) as i32) as u32;
                    let y = (py + dy).clamp(0, h.saturating_sub(1) as i32) as u32;
                    let p = minimap.get_pixel(x, y);
                    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
                    let matches_team = if expect_green {
                        g >= 120 && g - r >= 30 && g - b >= 25
                    } else {
                        r >= 135 && r - g >= 45 && r - b >= 45
                    };
                    if matches_team {
                        color_hits += 1;
                    }
                }
            }
            if color_hits < 3 {
                let votes = self
                    .tower_dead_votes
                    .entry(t.entity_name.clone())
                    .or_insert(0);
                *votes = votes.saturating_add(1);
                if *votes >= 5 {
                    self.tower_alive.insert(t.entity_name.clone(), false);
                }
            } else {
                self.tower_dead_votes.insert(t.entity_name.clone(), 0);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn detect_creep_fronts(
        &mut self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        geom: &MapGeometry742a,
        clock_time: i32,
        enemy_detections: &[EnemyDetection],
        anonymous_enemies: &[[f32; 2]],
        ally_core_positions: &[(u32, [f32; 2])],
    ) -> [CreepFrontState; 3] {
        let mut results: Vec<CreepFrontState> = Vec::with_capacity(3);
        let w = minimap.width();
        let h = minimap.height();
        if w < 16 || h < 16 {
            return [
                CreepFrontState {
                    lane: 0,
                    ..Default::default()
                },
                CreepFrontState {
                    lane: 1,
                    ..Default::default()
                },
                CreepFrontState {
                    lane: 2,
                    ..Default::default()
                },
            ];
        }
        let wf = (w - 1) as f32;
        let hf = (h - 1) as f32;

        // Team-color-aware tower exclusion disks (mask ONLY the tower's own team color so
        // enemy creeps attacking a surviving tower are still detected right at the tower!).
        let tower_excl_r = (w as f32 * 0.022).clamp(4.5, 7.5);
        let tower_excl_r2 = tower_excl_r * tower_excl_r;
        let mut rad_excl: Vec<(f32, f32, f32)> = Vec::with_capacity(20);
        let mut dire_excl: Vec<(f32, f32, f32)> = Vec::with_capacity(20);
        for t in &geom.towers {
            if t.tier <= 2
                && !self
                    .tower_alive
                    .get(&t.entity_name)
                    .copied()
                    .unwrap_or(true)
            {
                continue;
            }
            let [tu, tv] = self.ov_to_img_uv(t.uv[0], t.uv[1]);
            let entry = (tu * wf, tv * hf, tower_excl_r2);
            match t.side {
                Side::Radiant => rad_excl.push(entry),
                Side::Dire => dire_excl.push(entry),
            }
        }

        // Tight hero icon exclusion disks (mask same-team color inside detected hero portraits)
        let hero_excl_r = (w as f32 * 0.024).clamp(5.0, 8.0);
        let hero_excl_r2 = hero_excl_r * hero_excl_r;
        let enemy_side = self.ally_side.opposite();
        for det in enemy_detections {
            let [hu, hv] = self.ov_to_img_uv(det.uv[0], det.uv[1]);
            let entry = (hu * wf, hv * hf, hero_excl_r2);
            match enemy_side {
                Side::Radiant => rad_excl.push(entry),
                Side::Dire => dire_excl.push(entry),
            }
        }
        for &uv in anonymous_enemies {
            let [hu, hv] = self.ov_to_img_uv(uv[0], uv[1]);
            let entry = (hu * wf, hv * hf, hero_excl_r2);
            match enemy_side {
                Side::Radiant => rad_excl.push(entry),
                Side::Dire => dire_excl.push(entry),
            }
        }
        for &(_, world) in ally_core_positions {
            let raw_uv = geom.overview.world_to_uv(world[0], world[1]);
            let [hu, hv] = self.ov_to_img_uv(raw_uv[0], raw_uv[1]);
            let entry = (hu * wf, hv * hf, hero_excl_r2);
            match self.ally_side {
                Side::Radiant => rad_excl.push(entry),
                Side::Dire => dire_excl.push(entry),
            }
        }
        for &(side, world) in &self.known_hero_exclusions {
            let raw_uv = geom.overview.world_to_uv(world[0], world[1]);
            let [hu, hv] = self.ov_to_img_uv(raw_uv[0], raw_uv[1]);
            let entry = (hu * wf, hv * hf, hero_excl_r2);
            match side {
                Side::Radiant => rad_excl.push(entry),
                Side::Dire => dire_excl.push(entry),
            }
        }

        let in_excl = |x: f32, y: f32, list: &[(f32, f32, f32)]| -> bool {
            list.iter().any(|&(cx, cy, r2)| {
                let dx = x - cx;
                let dy = y - cy;
                dx * dx + dy * dy <= r2
            })
        };

        const SAMPLE_COUNT: usize = 100;
        let corridor_r = ((w as f32) * 0.014).round().clamp(3.0, 5.0) as i32;

        for lane in 0..3usize {
            let spline = &geom.lane_splines[lane];
            if spline.len() < 2 {
                results.push(CreepFrontState {
                    lane: lane as u8,
                    ..Default::default()
                });
                continue;
            }
            let samples = resample_polyline(spline, SAMPLE_COUNT);
            let mut rad_hits = [0u16; SAMPLE_COUNT];
            let mut dire_hits = [0u16; SAMPLE_COUNT];

            // Scan from just outside Radiant T3 (`idx=3`) to just outside Dire T3 (`idx=91`)
            for (idx, pt) in samples.iter().enumerate() {
                if !(3..=91).contains(&idx) {
                    continue;
                }
                let raw_uv = geom.overview.world_to_uv(pt[0], pt[1]);
                let uv = self.ov_to_img_uv(raw_uv[0], raw_uv[1]);
                let cx = (uv[0] * wf).round() as i32;
                let cy = (uv[1] * hf).round() as i32;
                let mut g_px = 0u16;
                let mut r_px = 0u16;
                for dy in -corridor_r..=corridor_r {
                    let y = cy + dy;
                    if y < 0 || y >= h as i32 {
                        continue;
                    }
                    for dx in -corridor_r..=corridor_r {
                        let x = cx + dx;
                        if x < 0 || x >= w as i32 {
                            continue;
                        }
                        let p = minimap.get_pixel(x as u32, y as u32);
                        let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
                        let is_green = g >= 145 && g - r >= 48 && g - b >= 38 && {
                            if let Some(bg) = backdrop {
                                let bp = bg.get_pixel(x as u32, y as u32);
                                (g - bp[1] as i32) >= 26 || g >= 205
                            } else {
                                true
                            }
                        };
                        let is_red = !is_green && r >= 155 && r - g >= 58 && r - b >= 50 && {
                            if let Some(bg) = backdrop {
                                let bp = bg.get_pixel(x as u32, y as u32);
                                (r - bp[0] as i32) >= 26 || r >= 210
                            } else {
                                true
                            }
                        };
                        if !is_green && !is_red {
                            continue;
                        }
                        let is_rad_pixel = if self.radiant_is_green {
                            is_green
                        } else {
                            is_red
                        };
                        if is_rad_pixel {
                            if !in_excl(x as f32, y as f32, &rad_excl) {
                                g_px = g_px.saturating_add(1);
                            }
                        } else if !in_excl(x as f32, y as f32, &dire_excl) {
                            r_px = r_px.saturating_add(1);
                        }
                    }
                }
                if g_px >= 2 {
                    rad_hits[idx] = g_px;
                }
                if r_px >= 2 {
                    dire_hits[idx] = r_px;
                }
            }

            // Group contiguous hits into wave clusters `(centroid_p, total_mass)`
            let extract_clusters = |hits: &[u16; SAMPLE_COUNT]| -> Vec<(f32, u32)> {
                let mut clusters = Vec::new();
                let mut i = 3usize;
                let denom = (SAMPLE_COUNT - 1) as f32;
                while i <= 91 {
                    if hits[i] == 0 {
                        i += 1;
                        continue;
                    }
                    let mut w_sum = 0.0f32;
                    let mut p_sum = 0.0f32;
                    let mut mass = 0u32;
                    let mut gap = 0usize;
                    while i <= 91 && gap <= 1 {
                        if hits[i] > 0 {
                            let wt = hits[i] as f32;
                            w_sum += wt;
                            p_sum += wt * (i as f32 / denom);
                            mass += hits[i] as u32;
                            gap = 0;
                        } else {
                            gap += 1;
                        }
                        i += 1;
                    }
                    if mass >= 3 {
                        clusters.push((p_sum / w_sum.max(1.0), mass));
                    }
                }
                clusters
            };

            let rad_clusters = extract_clusters(&rad_hits);
            let dire_clusters = extract_clusters(&dire_hits);

            // Leading wave of each team (prefer solid clusters with mass >= 5 if any exist)
            let rad_front_progress = rad_clusters
                .iter()
                .filter(|&&(_, m)| m >= 5)
                .map(|&(p, _)| p)
                .max_by(|a, b| a.total_cmp(b))
                .or_else(|| {
                    rad_clusters
                        .iter()
                        .map(|&(p, _)| p)
                        .max_by(|a, b| a.total_cmp(b))
                });
            let dire_front_progress = dire_clusters
                .iter()
                .filter(|&&(_, m)| m >= 5)
                .map(|&(p, _)| p)
                .min_by(|a, b| a.total_cmp(b))
                .or_else(|| {
                    dire_clusters
                        .iter()
                        .map(|&(p, _)| p)
                        .min_by(|a, b| a.total_cmp(b))
                });

            // Detect active clash: closest (rad, dire) pair actually in combat range
            // (~1300u on shorter mid lane, ~1550u on longer side lanes so approaching waves
            // 2500u apart are never prematurely flagged as clashing!).
            let clash_gap_max = if lane == 1 { 0.095 } else { 0.070 };
            let mut best_clash: Option<(f32, f32, u32)> = None; // (gap, mid_p, mass)
            for &(rp, rm) in &rad_clusters {
                for &(dp, dm) in &dire_clusters {
                    if dp + 0.045 >= rp {
                        let gap = (dp - rp).abs();
                        if gap <= clash_gap_max {
                            let mid_p = (rp + dp) * 0.5;
                            let combined = rm + dm;
                            let better = match best_clash {
                                None => true,
                                Some((bg, _, bm)) => {
                                    gap + 0.015 < bg || ((gap - bg).abs() <= 0.015 && combined > bm)
                                }
                            };
                            if better {
                                best_clash = Some((gap, mid_p, combined));
                            }
                        }
                    }
                }
            }

            let (front_p, is_clashing) = if let Some((_, clash_p, _)) = best_clash {
                (Some(clash_p), true)
            } else {
                // No active clash: prioritize the visible enemy wave for `ally_side` instead of
                // falsely averaging two distant waves (or a base wave and a pushing wave).
                let enemy_p = match self.ally_side {
                    Side::Radiant => dire_front_progress,
                    Side::Dire => rad_front_progress,
                };
                let ally_p = match self.ally_side {
                    Side::Radiant => rad_front_progress,
                    Side::Dire => dire_front_progress,
                };
                (enemy_p.or(ally_p), false)
            };

            if let Some(progress) = front_p {
                let fi =
                    ((progress * (SAMPLE_COUNT - 1) as f32).round() as usize).min(SAMPLE_COUNT - 1);
                let world = samples[fi];
                let zone_id = geom.locate_zone(world[0], world[1]);
                let vel = if let Some((prev_p, prev_t)) = self.prev_lane_progress[lane] {
                    let dt = (clock_time - prev_t).max(1) as f32;
                    ((progress - prev_p) / dt).clamp(-0.025, 0.025)
                } else {
                    0.0
                };
                self.prev_lane_progress[lane] = Some((progress, clock_time));
                results.push(CreepFrontState {
                    lane: lane as u8,
                    progress_rad_to_dire: Some(progress),
                    rad_front_progress,
                    dire_front_progress,
                    is_clashing,
                    world_pos: Some(world),
                    zone_id: Some(zone_id),
                    velocity_progress_per_sec: vel,
                });
            } else {
                results.push(CreepFrontState {
                    lane: lane as u8,
                    rad_front_progress,
                    dire_front_progress,
                    ..Default::default()
                });
            }
        }

        [results[0].clone(), results[1].clone(), results[2].clone()]
    }

    /// Probes each 7.42a neutral camp UV (projected into HUD image coordinates) for the warm
    /// yellow/amber camp triangle icon. Runs on the already-captured minimap frame (<0.1ms).
    fn detect_camp_icon_probes(
        &self,
        minimap: &RgbaImage,
        backdrop: Option<&RgbaImage>,
        geom: &MapGeometry742a,
    ) -> Vec<CampIconProbe> {
        let w = minimap.width();
        let h = minimap.height();
        if w < 16 || h < 16 || geom.camps.is_empty() {
            return vec![CampIconProbe::Occluded; geom.camps.len()];
        }
        let radius = ((w as f32) * 0.017).round().clamp(3.0, 6.0) as i32;
        let mut out = Vec::with_capacity(geom.camps.len());

        for camp in &geom.camps {
            let [cu, cv] = self.ov_to_img_uv(camp.uv[0], camp.uv[1]);
            let cx = (cu * (w.saturating_sub(1)) as f32).round() as i32;
            let cy = (cv * (h.saturating_sub(1)) as f32).round() as i32;
            let mut amber_hits = 0usize;
            let mut strong_amber_hits = 0usize;
            let mut occluder_hits = 0usize;

            for dy in -radius..=radius {
                let y = cy + dy;
                if y < 0 || y >= h as i32 {
                    continue;
                }
                for dx in -radius..=radius {
                    let x = cx + dx;
                    if x < 0 || x >= w as i32 {
                        continue;
                    }
                    let p = minimap.get_pixel(x as u32, y as u32);
                    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);

                    // Warm amber/gold/yellow neutral camp triangle (covers small/medium/large/ancient
                    // including smaller 2x2 icons at 288x288 downscale)
                    let is_amber = r >= 130
                        && g >= 80
                        && b <= 105
                        && (r - b) >= 50
                        && (g - b) >= 22
                        && (r - g) >= -20
                        && (r - g) <= 105;
                    if is_amber {
                        let is_strong = r >= 185 && g >= 120 && b <= 80 && (r - b) >= 85;
                        let lift_ok = if let Some(bg) = backdrop {
                            let bp = bg.get_pixel(x as u32, y as u32);
                            let (br, bgc, bb) = (bp[0] as i32, bp[1] as i32, bp[2] as i32);
                            let delta_warm = (r - br) + (g - bgc) - (b - bb) / 2;
                            delta_warm >= 16 || is_strong
                        } else {
                            true
                        };
                        if lift_ok {
                            amber_hits += 1;
                            if is_strong {
                                strong_amber_hits += 1;
                            }
                        }
                        continue;
                    }

                    // Bright ally green, enemy red, or white camera box over the camp UV
                    let is_green = g >= 145 && g - r >= 40 && g - b >= 30;
                    let is_red = r >= 155 && r - g >= 55 && r - b >= 45;
                    let is_white_box =
                        r.min(g).min(b) >= 215 && (r.max(g).max(b) - r.min(g).min(b)) <= 24;
                    if is_green || is_red || is_white_box {
                        occluder_hits += 1;
                    }
                }
            }

            if amber_hits >= 2 || strong_amber_hits >= 1 {
                out.push(CampIconProbe::Present);
            } else if occluder_hits >= 3 {
                out.push(CampIconProbe::Occluded);
            } else {
                out.push(CampIconProbe::Absent);
            }
        }
        out
    }
}

// ============================================================================
// Pure Image Signal Processing Helpers
// ============================================================================

/// Detects whether an in-game top-bar hero portrait is grayed out (hero is dead).
///
/// Requires true monochrome desaturation (both low mean saturation AND low 90th-percentile
/// saturation) so dark-toned alive portraits (e.g., Lich, Razor, Bane, PA, Shadow Fiend)
/// are never falsely flagged as dead and their fog ghost avatars stay persistent.
pub fn is_portrait_desaturated_dead(crop: &RgbaImage) -> bool {
    let w = crop.width();
    let h = crop.height();
    if w < 6 || h < 6 {
        return false;
    }
    let x0 = w / 6;
    let x1 = (w * 5) / 6;
    let y0 = h / 5;
    let y1 = (h * 4) / 5;
    let mut sat_sum = 0.0f32;
    let mut lum_sum = 0.0f32;
    let mut sats: Vec<f32> = Vec::with_capacity(((x1 - x0) * (y1 - y0)) as usize);

    for y in y0..y1 {
        for x in x0..x1 {
            let p = crop.get_pixel(x, y);
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = if max_c > 1.0 {
                (max_c - min_c) / max_c
            } else {
                0.0
            };
            sat_sum += sat;
            lum_sum += 0.299 * r + 0.587 * g + 0.114 * b;
            sats.push(sat);
        }
    }
    let cnt = sats.len();
    if cnt == 0 {
        return false;
    }
    sats.sort_by(|a, b| a.total_cmp(b));
    let p90_sat = sats[((cnt * 9) / 10).min(cnt - 1)];
    let mean_sat = sat_sum / cnt as f32;
    let mean_lum = lum_sum / cnt as f32;
    // Dead portraits in Dota 2 topbar are fully monochrome (mean_sat < 0.11, p90_sat < 0.22)
    // and dimmed (mean_lum < 120).
    mean_sat < 0.11 && p90_sat < 0.22 && mean_lum < 120.0
}

/// Official Dota 2 10-slot player RGB palette (Radiant 0..5, Dire 5..10).
const RAD_PLAYER_COLORS: [[i32; 3]; 5] = [
    [51, 117, 255],  // Blue
    [102, 255, 191], // Teal
    [191, 0, 191],   // Purple
    [243, 240, 11],  // Yellow
    [255, 107, 0],   // Orange
];
const DIRE_PLAYER_COLORS: [[i32; 3]; 5] = [
    [254, 134, 194], // Pink
    [161, 180, 71],  // Olive
    [101, 217, 247], // Light Blue
    [0, 131, 33],    // Dark Green
    [164, 105, 0],   // Brown
];

/// Fast separable 2D box dilation on a boolean grid (`O(gw * gh)`).
fn dilate_grid_2d(src: &[bool], gw: usize, gh: usize, radius: usize) -> Vec<bool> {
    if radius == 0 || gw == 0 || gh == 0 {
        return src.to_vec();
    }
    let mut dil_x = vec![false; gw * gh];
    for gy in 0..gh {
        let row = gy * gw;
        let mut active = 0usize;
        for gx in 0..gw.min(radius + 1) {
            if src[row + gx] {
                active += 1;
            }
        }
        for gx in 0..gw {
            dil_x[row + gx] = active > 0;
            if gx >= radius && src[row + gx - radius] {
                active -= 1;
            }
            if gx + radius + 1 < gw && src[row + gx + radius + 1] {
                active += 1;
            }
        }
    }
    let mut out = vec![false; gw * gh];
    for gx in 0..gw {
        let mut active = 0usize;
        for gy in 0..gh.min(radius + 1) {
            if dil_x[gy * gw + gx] {
                active += 1;
            }
        }
        for gy in 0..gh {
            out[gy * gw + gx] = active > 0;
            if gy >= radius && dil_x[(gy - radius) * gw + gx] {
                active -= 1;
            }
            if gy + radius + 1 < gh && dil_x[(gy + radius + 1) * gw + gx] {
                active += 1;
            }
        }
    }
    out
}

/// Fog-of-War invariant per-pixel RGB ray residual against the static minimap backdrop.
///
/// Under Dota 2 Fog of War (including sharp lit/fog boundary edges on `dota_minimap_simple_background`),
/// every empty terrain pixel scales multiplicatively along the backdrop RGB ray `alpha * bg` with
/// `alpha ∈ [0.30, 1.15]` — yielding near-zero residual (`~2..12`) even across high-contrast fog
/// edges where a patch-wide scalar brightness multiplier fails completely. Hero portraits, dark
/// outlines (`alpha < 0.25`), and bright highlights (`alpha > 1.35`) produce strong residuals (`40..250`).
#[inline]
fn bg_ray_residual(r: f32, g: f32, b: f32, br: f32, bgc: f32, bb: f32) -> f32 {
    let denom = (br * br + bgc * bgc + bb * bb).max(120.0);
    let alpha = ((r * br + g * bgc + b * bb) / denom).clamp(0.25, 1.35);
    (r - alpha * br).abs() + (g - alpha * bgc).abs() + (b - alpha * bb).abs()
}

/// Searches a small `(dx, dy) ∈ [-6..=6]` translation to align `base_bg` to a live Dota 2 minimap
/// capture (handling HUD border / resolution offset differences). Returns `None` on non-gameplay
/// dark/bright frames so calibration waits for a real minimap frame, and `(0, 0)` when the default
/// projection is already aligned.
fn calibrate_backdrop_xy_shift(minimap: &RgbaImage, base_bg: &RgbaImage) -> Option<(i32, i32)> {
    let w = minimap.width() as i32;
    let h = minimap.height() as i32;
    if w < 128
        || h < 128
        || base_bg.width() != minimap.width()
        || base_bg.height() != minimap.height()
    {
        return None;
    }
    let mraw = minimap.as_raw();
    let braw = base_bg.as_raw();
    let stride_w = w as usize;

    // Reject dark alt-tab / loading screens or pure-white frames before locking calibration.
    let mut luma_sum = 0.0f32;
    let mut luma_cnt = 0usize;
    for y in (32..(h - 32)).step_by(8) {
        let row = y as usize * stride_w;
        for x in (32..(w - 32)).step_by(8) {
            let p = (row + x as usize) * 4;
            luma_sum +=
                0.299 * mraw[p] as f32 + 0.587 * mraw[p + 1] as f32 + 0.114 * mraw[p + 2] as f32;
            luma_cnt += 1;
        }
    }
    let mean_luma = luma_sum / (luma_cnt.max(1) as f32);
    if !(22.0..=170.0).contains(&mean_luma) {
        return None;
    }

    let eval_shift = |dx: i32, dy: i32| -> f32 {
        let mut mm_sum = 0.0f32;
        let mut bg_sum = 0.0f32;
        let mut cnt = 0usize;
        for y in (36..(h - 36)).step_by(3) {
            let by = (y - dy).clamp(0, h - 1) as usize;
            let mrow = y as usize * stride_w;
            let brow = by * stride_w;
            for x in (36..(w - 36)).step_by(3) {
                let mp = (mrow + x as usize) * 4;
                let (r, g, b) = (mraw[mp] as i32, mraw[mp + 1] as i32, mraw[mp + 2] as i32);
                if r.max(g).max(b) - r.min(g).min(b) >= 45 {
                    continue;
                }
                let bx = (x - dx).clamp(0, w - 1) as usize;
                let bp = (brow + bx) * 4;
                mm_sum += (r + g + b) as f32;
                bg_sum += (braw[bp] as i32 + braw[bp + 1] as i32 + braw[bp + 2] as i32) as f32;
                cnt += 1;
            }
        }
        if cnt < 64 {
            return f32::INFINITY;
        }
        let k = (mm_sum / bg_sum.max(cnt as f32 * 40.0)).clamp(0.28, 1.35);
        let mut l1 = 0.0f32;
        for y in (36..(h - 36)).step_by(3) {
            let by = (y - dy).clamp(0, h - 1) as usize;
            let mrow = y as usize * stride_w;
            let brow = by * stride_w;
            for x in (36..(w - 36)).step_by(3) {
                let mp = (mrow + x as usize) * 4;
                let (r, g, b) = (mraw[mp] as i32, mraw[mp + 1] as i32, mraw[mp + 2] as i32);
                if r.max(g).max(b) - r.min(g).min(b) >= 45 {
                    continue;
                }
                let bx = (x - dx).clamp(0, w - 1) as usize;
                let bp = (brow + bx) * 4;
                l1 += (r as f32 - k * braw[bp] as f32).abs()
                    + (g as f32 - k * braw[bp + 1] as f32).abs()
                    + (b as f32 - k * braw[bp + 2] as f32).abs();
            }
        }
        l1 / cnt as f32
    };

    let zero_loss = eval_shift(0, 0);
    if !zero_loss.is_finite() {
        return None;
    }
    let mut best_loss = zero_loss;
    let mut best_xy = (0i32, 0i32);

    for dy in (-6..=6).step_by(2) {
        for dx in (-6..=6).step_by(2) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let loss = eval_shift(dx, dy);
            if loss < best_loss {
                best_loss = loss;
                best_xy = (dx, dy);
            }
        }
    }
    let (cx, cy) = best_xy;
    for dy in (cy - 1).max(-7)..=(cy + 1).min(7) {
        for dx in (cx - 1).max(-7)..=(cx + 1).min(7) {
            let loss = eval_shift(dx, dy);
            if loss < best_loss {
                best_loss = loss;
                best_xy = (dx, dy);
            }
        }
    }

    if best_loss < zero_loss * 0.90 {
        Some(best_xy)
    } else {
        Some((0, 0))
    }
}

fn shift_image_clamped(img: &RgbaImage, dx: i32, dy: i32) -> RgbaImage {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let mut out = RgbaImage::new(img.width(), img.height());
    for y in 0..h {
        let sy = (y - dy).clamp(0, h - 1) as u32;
        for x in 0..w {
            let sx = (x - dx).clamp(0, w - 1) as u32;
            out.put_pixel(x as u32, y as u32, *img.get_pixel(sx, sy));
        }
    }
    out
}

/// Checks whether `(r, g, b)` matches an enemy 10-slot player color, returning
/// `(matched, is_greenish_slot)`. Greenish slots (Dire Olive/Dark Green, Radiant Teal) can be
/// spoofed by the anti-aliased dark-green skirt of bright green allied arrows in simple-color mode.
#[inline]
fn is_enemy_player_color_pixel_split(r: i32, g: i32, b: i32, enemy_side: Side) -> (bool, bool) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    if max_c - min_c < 50 || max_c < 95 {
        return (false, false);
    }
    let palette = match enemy_side {
        Side::Radiant => &RAD_PLAYER_COLORS,
        Side::Dire => &DIRE_PLAYER_COLORS,
    };
    for (idx, &[pr, pg, pb]) in palette.iter().enumerate() {
        // Guard Dire Light Blue [101, 217, 247] against muted cyan/white illuminated fog
        if enemy_side == Side::Dire && idx == 2 && (b < 195 || b - r < 75) {
            continue;
        }
        if (r - pr).abs() + (g - pg).abs() + (b - pb).abs() <= 52 {
            let is_greenish = match enemy_side {
                Side::Dire => idx == 1 || idx == 3, // Olive, Dark Green
                Side::Radiant => idx == 1,          // Teal
            };
            return (true, is_greenish);
        }
    }
    (false, false)
}

#[inline]
fn is_enemy_player_color_pixel(r: i32, g: i32, b: i32, enemy_side: Side) -> bool {
    is_enemy_player_color_pixel_split(r, g, b, enemy_side).0
}

/// Counts vivid green and vivid red pixels in the outer halo annulus around `(cx, cy)`.
fn sample_team_ring_counts(minimap: &RgbaImage, cx: f32, cy: f32, icon_px: f32) -> (usize, usize) {
    let w = minimap.width() as i32;
    let h = minimap.height() as i32;
    let g_min2 = (icon_px * 0.56).max(7.0).powi(2);
    let g_max2 = (icon_px * 0.98).max(12.0).powi(2);
    let r_min2 = (icon_px * 0.44).max(5.5).powi(2);
    let r_max2 = (icon_px * 1.06).max(13.0).powi(2);
    let bound = (icon_px * 1.06).max(13.0).ceil() as i32;
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;

    let mut green = 0usize;
    let mut red = 0usize;
    for dy in -bound..=bound {
        let y = icy + dy;
        if y < 0 || y >= h {
            continue;
        }
        for dx in -bound..=bound {
            let x = icx + dx;
            if x < 0 || x >= w {
                continue;
            }
            let d2 = (dx * dx + dy * dy) as f32;
            let p = minimap.get_pixel(x as u32, y as u32);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            if d2 >= g_min2 && d2 <= g_max2 && g >= 185 && g - r >= 85 && g - b >= 85 {
                green += 1;
            } else if d2 >= r_min2 && d2 <= r_max2 && r >= 160 && r - g >= 70 && r - b >= 70 {
                red += 1;
            }
        }
    }
    (green, red)
}

/// Counts `(ally_team_ring, enemy_team_ring, enemy_player_color_ring)` pixels in the outer halo
/// annulus around `(cx, cy)`, respecting live team-color polarity AND `dota_minimap_simple_colors = false`.
fn sample_halo_counts(
    minimap: &RgbaImage,
    backdrop: Option<&RgbaImage>,
    cx: f32,
    cy: f32,
    icon_px: f32,
    enemy_side: Side,
    enemy_is_red: bool,
) -> (usize, usize, usize) {
    let w = minimap.width() as i32;
    let h = minimap.height() as i32;
    let ally_min2 = (icon_px * 0.56).max(7.0).powi(2);
    let ally_max2 = (icon_px * 0.98).max(12.0).powi(2);
    let enemy_min2 = (icon_px * 0.44).max(5.5).powi(2);
    let enemy_max2 = (icon_px * 1.06).max(13.0).powi(2);
    let bound = (icon_px * 1.06).max(13.0).ceil() as i32;
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;

    let mut ally_ring = 0usize;
    let mut soft_green_near = 0usize;
    let mut ping_yellow_near = 0usize;
    let mut enemy_ring = 0usize;
    let mut player_ring_distinct = 0usize;
    let mut player_ring_greenish = 0usize;
    let mut player_ring_brown = 0usize;

    for dy in -bound..=bound {
        let y = icy + dy;
        if y < 0 || y >= h {
            continue;
        }
        for dx in -bound..=bound {
            let x = icx + dx;
            if x < 0 || x >= w {
                continue;
            }
            let d2 = (dx * dx + dy * dy) as f32;
            if d2 < enemy_min2 || d2 > enemy_max2 {
                continue;
            }
            let p = minimap.get_pixel(x as u32, y as u32);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let is_green = g >= 185 && g - r >= 85 && g - b >= 85;
            let is_red = r >= 160 && r - g >= 70 && r - b >= 70;
            if enemy_is_red {
                if is_red {
                    enemy_ring += 1;
                } else if is_green && d2 >= ally_min2 && d2 <= ally_max2 {
                    ally_ring += 1;
                }
                if g >= 145 && g - r >= 55 && g - b >= 45 {
                    soft_green_near += 1;
                }
            } else if is_green {
                enemy_ring += 1;
            } else if is_red && d2 >= ally_min2 && d2 <= ally_max2 {
                ally_ring += 1;
            }
            // Bright golden-yellow `!` minimap alert ping ring (`[240, 195, 50]`): its AA skirt
            // blends straight into Dire Brown `[164, 105, 0]` (`yel=400+, Brown=27`).
            if r >= 190 && g >= 150 && b <= 100 && r - b >= 100 {
                ping_yellow_near += 1;
            }

            let (is_pcol, is_greenish) = is_enemy_player_color_pixel_split(r, g, b, enemy_side);
            if is_pcol {
                // Never let vivid ally-green pixels count as greenish enemy player color.
                if enemy_is_red && is_greenish && g >= 140 && g - r >= 45 && g - b >= 35 {
                    continue;
                }
                let changed = if let Some(bg) = backdrop {
                    let bp = bg.get_pixel(x as u32, y as u32);
                    bg_ray_residual(
                        r as f32,
                        g as f32,
                        b as f32,
                        bp[0] as f32,
                        bp[1] as f32,
                        bp[2] as f32,
                    ) >= 30.0
                } else {
                    true
                };
                if changed {
                    if is_greenish {
                        player_ring_greenish += 1;
                    } else if enemy_side == Side::Dire
                        && (r - 164).abs() + (g - 105).abs() + b.abs() <= 52
                    {
                        player_ring_brown += 1;
                    } else {
                        player_ring_distinct += 1;
                    }
                }
            }
        }
    }
    // Suppress greenish player-color slots near bright green ally arrows/creeps/wards, AND
    // suppress Dire Brown near giant golden-yellow `!` minimap pings (`ping_yellow_near >= 24`).
    let mut player_ring = player_ring_distinct;
    if !(enemy_is_red && (ally_ring >= 8 || soft_green_near >= 10)) {
        player_ring += player_ring_greenish;
    }
    if !(enemy_side == Side::Dire && ping_yellow_near >= 24) {
        player_ring += player_ring_brown;
    }
    // Giant expanding `!` ping fills >160 bright-yellow pixels across the outer ring even for
    // Radiant enemy_side; do not let a giant ping spoof a Radiant Yellow hero arrow.
    if enemy_side == Side::Radiant && ping_yellow_near >= 160 && enemy_ring < 8 {
        player_ring = 0;
    }
    (ally_ring, enemy_ring, player_ring)
}

/// Computes fraction `[0..1]` of pixels inside the icon face circle (`r <= 0.44 * icon_px`) that
/// strongly deviate from the Fog-of-War invariant static backdrop RGB ray.
/// Fogged, lit, OR half-fogged boundary terrain stays near `0.00..0.12`, while a rendered hero
/// icon exceeds `0.55..0.95`.
fn patch_foreground_change_ratio(
    minimap: &RgbaImage,
    backdrop: Option<&RgbaImage>,
    cx: f32,
    cy: f32,
    icon_px: f32,
) -> Option<f32> {
    let bg = backdrop?;
    let w = minimap.width() as i32;
    let h = minimap.height() as i32;
    if bg.width() != minimap.width() || bg.height() != minimap.height() {
        return None;
    }
    let rad = (icon_px * 0.44).max(5.0);
    let rad2 = rad * rad;
    let bound = rad.ceil() as i32;
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;

    let mut total = 0usize;
    let mut changed = 0usize;
    for dy in -bound..=bound {
        let y = icy + dy;
        if y < 0 || y >= h {
            continue;
        }
        for dx in -bound..=bound {
            let x = icx + dx;
            if x < 0 || x >= w || (dx * dx + dy * dy) as f32 > rad2 {
                continue;
            }
            let p = minimap.get_pixel(x as u32, y as u32);
            let bp = bg.get_pixel(x as u32, y as u32);
            let res = bg_ray_residual(
                p[0] as f32,
                p[1] as f32,
                p[2] as f32,
                bp[0] as f32,
                bp[1] as f32,
                bp[2] as f32,
            );
            if res >= 28.0 {
                changed += 1;
            }
            total += 1;
        }
    }
    if total < 16 {
        return None;
    }
    Some(changed as f32 / total as f32)
}

/// Computes fraction `[0..1]` of non-white pixels inside the icon face circle (`r <= 0.44 * icon_px`)
/// that changed meaningfully since `prev_minimap`. Static terrain/towers and white camera-box
/// sweeps score near `0.0`, while a hero icon popping out of fog at a Watcher or wave scores `0.45..0.95`.
fn patch_frame_change_ratio(
    minimap: &RgbaImage,
    prev_minimap: Option<&RgbaImage>,
    cx: f32,
    cy: f32,
    icon_px: f32,
) -> Option<f32> {
    let prev = prev_minimap?;
    let w = minimap.width() as i32;
    let h = minimap.height() as i32;
    if prev.width() != minimap.width() || prev.height() != minimap.height() {
        return None;
    }
    let rad = (icon_px * 0.44).max(5.0);
    let rad2 = rad * rad;
    let bound = rad.ceil() as i32;
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;

    let mut total = 0usize;
    let mut changed = 0usize;
    for dy in -bound..=bound {
        let y = icy + dy;
        if y < 0 || y >= h {
            continue;
        }
        for dx in -bound..=bound {
            let x = icx + dx;
            if x < 0 || x >= w || (dx * dx + dy * dy) as f32 > rad2 {
                continue;
            }
            let p = minimap.get_pixel(x as u32, y as u32);
            let q = prev.get_pixel(x as u32, y as u32);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let (pr, pg, pb) = (q[0] as i32, q[1] as i32, q[2] as i32);
            let cur_white = r.min(g).min(b) >= 215 && (r.max(g).max(b) - r.min(g).min(b)) <= 24;
            let prev_white =
                pr.min(pg).min(pb) >= 215 && (pr.max(pg).max(pb) - pr.min(pg).min(pb)) <= 24;
            if cur_white || prev_white {
                continue;
            }
            total += 1;
            if (r - pr).abs() + (g - pg).abs() + (b - pb).abs() >= 40 {
                changed += 1;
            }
        }
    }
    if total < 12 {
        return None;
    }
    Some(changed as f32 / total as f32)
}

/// Computes fraction of solid enemy-team-colored pixels inside the icon face circle
/// (`r <= 0.40 * icon_px`). Solid tower/building squares exceed `0.50`; real hero faces stay low.
fn inner_solid_team_ratio(
    minimap: &RgbaImage,
    cx: f32,
    cy: f32,
    icon_px: f32,
    enemy_is_red: bool,
) -> f32 {
    let w = minimap.width() as i32;
    let h = minimap.height() as i32;
    let rad = (icon_px * 0.40).max(4.0);
    let rad2 = rad * rad;
    let bound = rad.ceil() as i32;
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;
    let mut total = 0usize;
    let mut solid = 0usize;
    for dy in -bound..=bound {
        let y = icy + dy;
        if y < 0 || y >= h {
            continue;
        }
        for dx in -bound..=bound {
            let x = icx + dx;
            if x < 0 || x >= w {
                continue;
            }
            if (dx * dx + dy * dy) as f32 > rad2 {
                continue;
            }
            total += 1;
            let p = minimap.get_pixel(x as u32, y as u32);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let is_solid = if enemy_is_red {
                r >= 165 && r - g >= 75 && r - b >= 75
            } else {
                g >= 165 && g - r >= 75 && g - b >= 75
            };
            if is_solid {
                solid += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        solid as f32 / total as f32
    }
}

/// Extracts the protruding directional arrowhead heading around a detected hero minimap icon
/// (`HeroIcons` mode) as `(world_unit_heading, confidence)`.
///
/// Dota 2 draws a symmetric circular colored outline near `r ≈ 0.46..0.55 * icon_px` plus a
/// single protruding triangular pointer extending to `r ≈ 0.62..1.18 * icon_px`. Radially
/// weighting pixels in `[0.54, 1.24] * icon_px` cancels the symmetric border and isolates the
/// directional tip, while MRL + angular-cone checks reject icons-without-arrows and symmetric noise.
#[allow(clippy::too_many_arguments)]
fn extract_icon_arrow_heading(
    minimap: &RgbaImage,
    backdrop: Option<&RgbaImage>,
    cx: f32,
    cy: f32,
    icon_px: f32,
    enemy_side: Side,
    enemy_is_red: bool,
    other_hero_centers: &[[f32; 2]],
    enemy_tower_centers: &[[f32; 2]],
) -> Option<([f32; 2], f32)> {
    let w = minimap.width() as i32;
    let h = minimap.height() as i32;
    let r_inner = (icon_px * 0.54).max(6.0);
    let r_outer = (icon_px * 1.24).max(15.0);
    let r_tip = (icon_px * 0.62).max(7.2);
    let r_in2 = r_inner * r_inner;
    let r_out2 = r_outer * r_outer;
    let bound = r_outer.ceil() as i32;
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;
    let tower_excl2 = 5.0f32 * 5.0f32;

    #[derive(Default)]
    struct Acc {
        rx: f32,
        ry: f32,
        w_sum: f32,
        tip_cnt: usize,
        bins: [f32; 16],
    }

    let mut team_acc = Acc::default();
    let mut player_acc = Acc::default();

    for dy in -bound..=bound {
        let y = icy + dy;
        if y < 0 || y >= h {
            continue;
        }
        for dx in -bound..=bound {
            let x = icx + dx;
            if x < 0 || x >= w {
                continue;
            }
            let fx = x as f32 - cx;
            let fy = y as f32 - cy;
            let d2 = fx * fx + fy * fy;
            if d2 < r_in2 || d2 > r_out2 {
                continue;
            }
            // Skip pixels closer to another detected hero icon or inside a live enemy tower square
            if other_hero_centers
                .iter()
                .any(|&[ox, oy]| (x as f32 - ox).powi(2) + (y as f32 - oy).powi(2) < d2)
            {
                continue;
            }
            if enemy_tower_centers
                .iter()
                .any(|&[tx, ty]| (x as f32 - tx).powi(2) + (y as f32 - ty).powi(2) <= tower_excl2)
            {
                continue;
            }

            let p = minimap.get_pixel(x as u32, y as u32);
            let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let bg_diff = if let Some(bg) = backdrop {
                let bp = bg.get_pixel(x as u32, y as u32);
                (r - bp[0] as i32).abs() + (g - bp[1] as i32).abs() + (b - bp[2] as i32).abs()
            } else {
                999
            };
            let is_team = bg_diff >= 28
                && if enemy_is_red {
                    r >= 160 && r - g >= 68 && r - b >= 68
                } else {
                    g >= 150 && g - r >= 52 && g - b >= 42
                };
            let is_player = bg_diff >= 34 && is_enemy_player_color_pixel(r, g, b, enemy_side);
            if !is_team && !is_player {
                continue;
            }

            let dist = d2.sqrt();
            let t = ((dist - r_inner) / (r_outer - r_inner).max(1.0)).clamp(0.0, 1.0);
            let wt = 0.20 + 1.80 * t * t;
            let ux = fx / dist;
            let uy = fy / dist;
            let ang = fy.atan2(fx);
            let bin = (((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * 16.0).floor()
                as isize)
                .rem_euclid(16) as usize;
            let is_tip = dist >= r_tip;

            if is_team {
                team_acc.rx += wt * ux;
                team_acc.ry += wt * uy;
                team_acc.w_sum += wt;
                team_acc.bins[bin] += wt;
                if is_tip {
                    team_acc.tip_cnt += 1;
                }
            }
            if is_player {
                player_acc.rx += wt * ux;
                player_acc.ry += wt * uy;
                player_acc.w_sum += wt;
                player_acc.bins[bin] += wt;
                if is_tip {
                    player_acc.tip_cnt += 1;
                }
            }
        }
    }

    let min_tip_px = if icon_px < 18.0 { 3 } else { 4 };
    let eval_acc = |acc: &Acc| -> Option<([f32; 2], f32, f32)> {
        if acc.tip_cnt < min_tip_px || acc.w_sum <= 1e-4 {
            return None;
        }
        let mag = (acc.rx * acc.rx + acc.ry * acc.ry).sqrt();
        let mrl = mag / acc.w_sum;
        if mrl < 0.40 || mag <= 1e-4 {
            return None;
        }
        let res_ang = acc.ry.atan2(acc.rx);
        let res_bin = (((res_ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * 16.0)
            .floor() as isize)
            .rem_euclid(16);
        let mut cone_w = 0.0f32;
        for d in -2..=2 {
            cone_w += acc.bins[(res_bin + d).rem_euclid(16) as usize];
        }
        let cone_frac = cone_w / acc.w_sum;
        if cone_frac < 0.55 {
            return None;
        }
        // Image `+x` is East, `+y` is South -> Dota 2 world `+x` is East, `+y` is North!
        let hx_world = acc.rx / mag;
        let hy_world = -acc.ry / mag;
        let conf = (((mrl - 0.28) / 0.55).clamp(0.35, 1.0)
            * (acc.tip_cnt as f32 / 10.0).clamp(0.65, 1.0))
        .clamp(0.35, 1.0);
        let rank_score = conf * (acc.tip_cnt.min(18) as f32);
        Some(([hx_world, hy_world], conf, rank_score))
    };

    match (eval_acc(&team_acc), eval_acc(&player_acc)) {
        (Some((th, tc, ts)), Some((ph, pc, ps))) => {
            if ps > ts {
                Some((ph, pc))
            } else {
                Some((th, tc))
            }
        }
        (Some((th, tc, _)), None) => Some((th, tc)),
        (None, Some((ph, pc, _))) => Some((ph, pc)),
        (None, None) => None,
    }
}

/// Extracts the facing direction of a standalone teardrop/chevron minimap arrow pixel cluster
/// (`ColoredArrows` mode) using principal axis + tip-vs-base skewness & narrowness asymmetry.
fn extract_cluster_arrow_heading(pts: &[(f32, f32)]) -> Option<([f32; 2], f32)> {
    if pts.len() < 8 {
        return None;
    }
    let n = pts.len() as f32;
    let mx = pts.iter().map(|p| p.0).sum::<f32>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f32>() / n;
    let mut cxx = 0.0f32;
    let mut cxy = 0.0f32;
    let mut cyy = 0.0f32;
    for &(x, y) in pts {
        let dx = x - mx;
        let dy = y - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    cxx /= n;
    cxy /= n;
    cyy /= n;

    let trace = cxx + cyy;
    let disc = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt();
    let lam1 = 0.5 * (trace + disc);
    let lam2 = (0.5 * (trace - disc)).max(0.0);
    if lam1 < 1.2 || lam1 < 1.15 * lam2.max(0.35) {
        return None;
    }

    let (mut ux, mut uy) = if cxy.abs() > 1e-5 {
        let vx = lam1 - cyy;
        let vy = cxy;
        let norm = (vx * vx + vy * vy).sqrt().max(1e-5);
        (vx / norm, vy / norm)
    } else if cxx >= cyy {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };

    let mut max_p = f32::NEG_INFINITY;
    let mut min_p = f32::INFINITY;
    let mut m3 = 0.0f32;
    let mut projs: Vec<(f32, f32)> = Vec::with_capacity(pts.len());
    for &(x, y) in pts {
        let dx = x - mx;
        let dy = y - my;
        let p = dx * ux + dy * uy;
        let q = -dx * uy + dy * ux;
        if p > max_p {
            max_p = p;
        }
        if p < min_p {
            min_p = p;
        }
        m3 += p * p * p;
        projs.push((p, q.abs()));
    }
    let sigma3 = lam1.sqrt().powi(3).max(1e-3);
    let skew = (m3 / n) / sigma3;

    let mut pos_q_sum = 0.0f32;
    let mut pos_q_cnt = 0usize;
    let mut neg_q_sum = 0.0f32;
    let mut neg_q_cnt = 0usize;
    for &(p, aq) in &projs {
        if p >= 0.35 * max_p {
            pos_q_sum += aq;
            pos_q_cnt += 1;
        } else if p <= 0.35 * min_p {
            neg_q_sum += aq;
            neg_q_cnt += 1;
        }
    }
    let pos_w = if pos_q_cnt > 0 {
        pos_q_sum / pos_q_cnt as f32
    } else {
        0.0
    };
    let neg_w = if neg_q_cnt > 0 {
        neg_q_sum / neg_q_cnt as f32
    } else {
        0.0
    };
    let narrow_term = (neg_w - pos_w) / (neg_w + pos_w + 0.5);
    let extent_term = (max_p + min_p) / (max_p - min_p + 0.5);
    let tip_score = 0.55 * skew + 0.35 * narrow_term + 0.30 * extent_term;
    if tip_score.abs() < 0.08 {
        return None;
    }
    if tip_score < 0.0 {
        ux = -ux;
        uy = -uy;
    }
    let conf = (tip_score.abs() * 1.4).clamp(0.40, 0.92);
    Some(([ux, -uy], conf))
}

/// Fallback detector for `ColoredArrows` mode using official Dota 2 10-slot player colors.
fn detect_colored_arrow_enemies(
    minimap: &RgbaImage,
    enemy_side: Side,
    enemy_ids: &[u32],
    geom: &MapGeometry742a,
    live_hud_block_projection: bool,
) -> Vec<EnemyDetection> {
    // Official Dota 2 player slot RGB palette: Radiant (0..5), Dire (5..10)
    const RAD_COLORS: [[f32; 3]; 5] = [
        [51.0, 117.0, 255.0],  // Blue
        [102.0, 255.0, 191.0], // Teal
        [191.0, 0.0, 191.0],   // Purple
        [243.0, 240.0, 11.0],  // Yellow
        [255.0, 107.0, 0.0],   // Orange
    ];
    const DIRE_COLORS: [[f32; 3]; 5] = [
        [254.0, 134.0, 194.0], // Pink
        [161.0, 180.0, 71.0],  // Olive
        [101.0, 217.0, 247.0], // Light Blue
        [0.0, 131.0, 33.0],    // Dark Green
        [164.0, 105.0, 0.0],   // Brown
    ];
    let palette = match enemy_side {
        Side::Radiant => &RAD_COLORS,
        Side::Dire => &DIRE_COLORS,
    };

    let w = minimap.width();
    let h = minimap.height();
    let mut out = Vec::new();
    for (slot_idx, &hid) in enemy_ids.iter().enumerate().take(5) {
        let target = palette[slot_idx];
        let mut pts: Vec<(f32, f32)> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let p = minimap.get_pixel(x, y);
                let d = (p[0] as f32 - target[0]).abs()
                    + (p[1] as f32 - target[1]).abs()
                    + (p[2] as f32 - target[2]).abs();
                if d < 52.0 {
                    pts.push((x as f32, y as f32));
                }
            }
        }
        let cnt = pts.len();
        if (6..=160).contains(&cnt) {
            let sx: f32 = pts.iter().map(|p| p.0).sum();
            let sy: f32 = pts.iter().map(|p| p.1).sum();
            let cx = sx / cnt as f32;
            let cy = sy / cnt as f32;
            // Filter stray far pixels before estimating arrow tip direction
            let cluster_pts: Vec<(f32, f32)> = pts
                .into_iter()
                .filter(|&(x, y)| (x - cx).powi(2) + (y - cy).powi(2) <= 14.0 * 14.0)
                .collect();
            let (facing_world, facing_confidence) =
                match extract_cluster_arrow_heading(&cluster_pts) {
                    Some((hvec, hc)) => (Some(hvec), hc),
                    None => (None, 0.0),
                };
            let raw_u = (cx / w.max(1) as f32).clamp(0.0, 1.0);
            let raw_v = (cy / h.max(1) as f32).clamp(0.0, 1.0);
            let uv = if live_hud_block_projection {
                MapOverviewBounds::block_uv_to_overview_uv(raw_u, raw_v)
            } else {
                [raw_u, raw_v]
            };
            let world = geom.overview.uv_to_world(uv[0], uv[1]);
            let zone_id = geom.locate_zone(world[0], world[1]);
            out.push(EnemyDetection {
                hero_id: Some(hid),
                uv,
                world,
                zone_id,
                confidence: 0.72,
                source: DetectionSource::ColoredArrow,
                facing_world,
                facing_confidence,
            });
        }
    }
    out
}

/// Degraded detector for `SimpleRedGreenArrows` mode: finds prominent red enemy marker clusters.
fn detect_red_enemy_clusters(minimap: &RgbaImage, _backdrop: Option<&RgbaImage>) -> Vec<[f32; 2]> {
    let w = minimap.width();
    let h = minimap.height();
    let mut visited = vec![false; (w * h) as usize];
    let mut clusters = Vec::new();

    let is_red = |x: u32, y: u32| -> bool {
        let p = minimap.get_pixel(x, y);
        p[0] >= 185 && (p[0] as i32 - p[1] as i32) >= 90 && (p[0] as i32 - p[2] as i32) >= 90
    };

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if visited[idx] || !is_red(x, y) {
                continue;
            }
            let mut stack = vec![(x, y)];
            visited[idx] = true;
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut cnt = 0usize;
            while let Some((cx, cy)) = stack.pop() {
                sx += cx as f32;
                sy += cy as f32;
                cnt += 1;
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < w && ny < h {
                        let nidx = (ny * w + nx) as usize;
                        if !visited[nidx] && is_red(nx, ny) {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
            // Hero arrow cluster size (larger than a single lane creep dot)
            if (10..=180).contains(&cnt) {
                clusters.push([
                    (sx / cnt as f32 / w.max(1) as f32).clamp(0.0, 1.0),
                    (sy / cnt as f32 / h.max(1) as f32).clamp(0.0, 1.0),
                ]);
            }
        }
    }
    clusters
}

/// Estimates a 32x32 ally vision grid from minimap luminance lift relative to aligned fog darkness.
/// On live Dota 2 (`live_hud_block_projection == true`) with aligned minimal backdrop, empirically:
/// lit ally vision has `mm_luma / bg_luma >= 0.70` (`0.77..1.57`), while fogged terrain is `0.31..0.52`.
fn detect_vision_grid(
    minimap: &RgbaImage,
    backdrop: Option<&RgbaImage>,
    live_hud_block_projection: bool,
) -> VisionGrid32 {
    let mut grid = VisionGrid32 {
        visible: [false; VISION_GRID_DIM * VISION_GRID_DIM],
        live_hud_block_projection,
    };
    let w = minimap.width();
    let h = minimap.height();
    if w < VISION_GRID_DIM as u32 || h < VISION_GRID_DIM as u32 {
        return grid;
    }

    if live_hud_block_projection {
        if let Some(bg) = backdrop {
            for gy in 0..VISION_GRID_DIM {
                let y0 = (gy as u32 * h) / VISION_GRID_DIM as u32;
                let y1 = (((gy + 1) as u32 * h) / VISION_GRID_DIM as u32).max(y0 + 1);
                for gx in 0..VISION_GRID_DIM {
                    let x0 = (gx as u32 * w) / VISION_GRID_DIM as u32;
                    let x1 = (((gx + 1) as u32 * w) / VISION_GRID_DIM as u32).max(x0 + 1);
                    let mut mm_sum = 0.0f32;
                    let mut bg_sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let p = minimap.get_pixel(x, y);
                            let bp = bg.get_pixel(x, y);
                            mm_sum +=
                                0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                            bg_sum +=
                                0.299 * bp[0] as f32 + 0.587 * bp[1] as f32 + 0.114 * bp[2] as f32;
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let mm_mean = mm_sum / cnt;
                        let bg_mean = bg_sum / cnt;
                        let ratio = mm_mean / bg_mean.max(28.0);
                        grid.visible[gy * VISION_GRID_DIM + gx] =
                            (ratio >= 0.68 && mm_mean >= 46.0) || mm_mean >= 82.0;
                    }
                }
            }
            return grid;
        }
    }

    let mut cell_lums = [0.0f32; VISION_GRID_DIM * VISION_GRID_DIM];
    let mut all_lums = Vec::with_capacity(VISION_GRID_DIM * VISION_GRID_DIM);

    for gy in 0..VISION_GRID_DIM {
        let y0 = (gy as u32 * h) / VISION_GRID_DIM as u32;
        let y1 = (((gy + 1) as u32 * h) / VISION_GRID_DIM as u32).max(y0 + 1);
        for gx in 0..VISION_GRID_DIM {
            let x0 = (gx as u32 * w) / VISION_GRID_DIM as u32;
            let x1 = (((gx + 1) as u32 * w) / VISION_GRID_DIM as u32).max(x0 + 1);
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = minimap.get_pixel(x, y);
                    let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                    let adj = if let Some(bg) = backdrop {
                        let bp = bg.get_pixel(x, y);
                        let blum =
                            0.299 * bp[0] as f32 + 0.587 * bp[1] as f32 + 0.114 * bp[2] as f32;
                        lum - blum * 0.48
                    } else {
                        lum
                    };
                    sum += adj;
                    cnt += 1.0;
                }
            }
            let mean = if cnt > 0.0 { sum / cnt } else { 0.0 };
            cell_lums[gy * VISION_GRID_DIM + gx] = mean;
            all_lums.push(mean);
        }
    }

    all_lums.sort_by(|a, b| a.total_cmp(b));
    let fog_median = all_lums[all_lums.len() / 2];
    let lit_thresh = fog_median + 24.0;

    for (i, &val) in cell_lums.iter().enumerate() {
        grid.visible[i] = val >= lit_thresh;
    }
    grid
}

/// Detects the bright near-white Dota 2 camera viewport outline on the minimap and returns its UV center.
pub fn detect_white_camera_box_uv(minimap: &RgbaImage) -> Option<[f32; 2]> {
    let w = minimap.width();
    let h = minimap.height();
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut cnt = 0usize;
    for y in 0..h {
        for x in 0..w {
            let p = minimap.get_pixel(x, y);
            let min_c = p[0].min(p[1]).min(p[2]);
            let max_c = p[0].max(p[1]).max(p[2]);
            if min_c >= 220 && (max_c - min_c) <= 22 {
                sx += x as f32;
                sy += y as f32;
                cnt += 1;
            }
        }
    }
    if cnt >= 24 {
        Some([
            (sx / cnt as f32 / w.max(1) as f32).clamp(0.0, 1.0),
            (sy / cnt as f32 / h.max(1) as f32).clamp(0.0, 1.0),
        ])
    } else {
        None
    }
}

fn resample_polyline(pts: &[[f32; 2]], count: usize) -> Vec<[f32; 2]> {
    if pts.len() < 2 || count < 2 {
        return pts.to_vec();
    }
    let mut cum = vec![0.0f32; pts.len()];
    for i in 1..pts.len() {
        let dx = pts[i][0] - pts[i - 1][0];
        let dy = pts[i][1] - pts[i - 1][1];
        cum[i] = cum[i - 1] + (dx * dx + dy * dy).sqrt();
    }
    let total = *cum.last().unwrap_or(&0.0);
    if total <= 1e-3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let target = total * (k as f32 / (count - 1) as f32);
        let seg = cum.partition_point(|&d| d < target).saturating_sub(1);
        let seg = seg.min(pts.len() - 2);
        let seg_len = (cum[seg + 1] - cum[seg]).max(1e-3);
        let t = ((target - cum[seg]) / seg_len).clamp(0.0, 1.0);
        out.push([
            pts[seg][0] + (pts[seg + 1][0] - pts[seg][0]) * t,
            pts[seg][1] + (pts[seg + 1][1] - pts[seg][1]) * t,
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TARGET_DOTA_PATCH;
    use crate::map_data::{MapOverviewBounds, TacticalZone, TowerAnchor};
    use image::Rgba;

    fn make_synthetic_geom() -> MapGeometry742a {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -9472.0,
            pos_y: 9472.0,
            scale: 18.5,
            overview_res: 1024.0,
        };
        let zones: Vec<TacticalZone> = TacticalZoneId::ALL
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let u = 0.1 + (i % 6) as f32 * 0.16;
                let v = 0.15 + (i / 6) as f32 * 0.34;
                let cw = overview.uv_to_world(u, v);
                TacticalZone {
                    id,
                    zh_name: id.zh_name().to_string(),
                    owner_side: id.owner_side(),
                    center_world: cw,
                    center_uv: [u, v],
                    radius_world: 1800.0,
                    tower_names: Vec::new(),
                    camp_indices: Vec::new(),
                    is_dead_lane_for: None,
                    edges: Vec::new(),
                }
            })
            .collect();
        let rad_mid_t1_w = overview.uv_to_world(0.40, 0.60);
        let dire_mid_t1_w = overview.uv_to_world(0.60, 0.40);
        let towers = vec![
            TowerAnchor {
                entity_name: "dota_goodguys_tower1_mid".to_string(),
                side: Side::Radiant,
                lane: 1,
                tier: 1,
                world_x: rad_mid_t1_w[0],
                world_y: rad_mid_t1_w[1],
                uv: [0.40, 0.60],
                zone_id: TacticalZoneId::MidRiver,
            },
            TowerAnchor {
                entity_name: "dota_badguys_tower1_mid".to_string(),
                side: Side::Dire,
                lane: 1,
                tier: 1,
                world_x: dire_mid_t1_w[0],
                world_y: dire_mid_t1_w[1],
                uv: [0.60, 0.40],
                zone_id: TacticalZoneId::MidRiver,
            },
        ];
        MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: crate::map_data::MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers,
            camps: Vec::new(),
            objectives: Vec::new(),
            lane_splines: [Vec::new(), vec![rad_mid_t1_w, dire_mid_t1_w], Vec::new()],
            zones,
            hero_move_speeds: HashMap::new(),
            grid_nav: None,
        }
    }

    fn make_distinct_icon(seed: u8) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(24, 24, Rgba([0, 0, 0, 0]));
        for y in 0..24u32 {
            for x in 0..24u32 {
                let dx = x as f32 - 11.5;
                let dy = y as f32 - 11.5;
                if (dx * dx + dy * dy).sqrt() <= 10.2 {
                    let (r, g, b) = match seed {
                        1 => (
                            if x < 12 { 235 } else { 40 },
                            if y < 12 { 70 } else { 200 },
                            55,
                        ),
                        2 => (
                            45,
                            if (x + y) % 5 < 2 { 240 } else { 55 },
                            if x > 10 { 235 } else { 70 },
                        ),
                        _ => (
                            if y < 11 { 245 } else { 60 },
                            if x < 11 { 220 } else { 50 },
                            if y >= 11 { 230 } else { 40 },
                        ),
                    };
                    img.put_pixel(x, y, Rgba([r, g, b, 255]));
                }
            }
        }
        img
    }

    #[test]
    fn locates_and_tracks_multiple_enemy_icons_on_synthetic_minimap() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(256, 256, Rgba([26, 30, 34, 255]));
        let mut frame = bg.clone();

        let icon_a = make_distinct_icon(1);
        let icon_b = make_distinct_icon(2);
        let icon_c = make_distinct_icon(3);

        // Stamp 3 enemy icons onto known minimap positions + red rings
        let placements = [
            (2u32, &icon_a, 72u32, 88u32),
            (17u32, &icon_b, 174u32, 142u32),
            (26u32, &icon_c, 120u32, 196u32),
        ];
        for &(_, icon, cx, cy) in &placements {
            for y in 0..icon.height() {
                for x in 0..icon.width() {
                    let p = icon.get_pixel(x, y);
                    if p[3] >= 128 {
                        frame.put_pixel(cx - 12 + x, cy - 12 + y, *p);
                    }
                }
            }
        }

        // Draw Radiant mid T1 green square alive, leave Dire mid T1 dark (destroyed)
        let rtx = (0.40 * 255.0) as u32;
        let rty = (0.60 * 255.0) as u32;
        for dy in 0..4 {
            for dx in 0..4 {
                frame.put_pixel(rtx - 2 + dx, rty - 2 + dy, Rgba([40, 220, 60, 255]));
            }
        }

        let matcher = MinimapIconMatcher::from_in_memory_icons(&[
            (2, icon_a.clone()),
            (17, icon_b.clone()),
            (26, icon_c.clone()),
        ]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            Some(24.0),
            &geom,
            Some(bg),
        );

        let mut res = tracker.process_minimap_frame(&frame, &geom, 600);
        // Run 5 frames to verify monotonic tower destruction vote
        for step in 1..=5 {
            res = tracker.process_minimap_frame(&frame, &geom, 600 + step);
        }

        assert_eq!(
            res.detections.len(),
            3,
            "should identify all 3 enemy heroes"
        );
        for &(hid, _, cx, cy) in &placements {
            let d = res
                .detections
                .iter()
                .find(|x| x.hero_id == Some(hid))
                .expect("hero should be detected");
            let px = d.uv[0] * 256.0;
            let py = d.uv[1] * 256.0;
            assert!(
                (px - cx as f32).abs() <= 4.0 && (py - cy as f32).abs() <= 4.0,
                "hero {hid} position error too large: got ({px},{py}) expected ({cx},{cy})"
            );
        }
        assert_eq!(
            res.outer_tower_alive.get("dota_goodguys_tower1_mid"),
            Some(&true)
        );
        assert_eq!(
            res.outer_tower_alive.get("dota_badguys_tower1_mid"),
            Some(&false)
        );
    }

    #[test]
    fn detects_dead_grayscale_vs_alive_colored_topbar_portraits() {
        let dead = RgbaImage::from_pixel(40, 24, Rgba([62, 63, 64, 255]));
        let alive = RgbaImage::from_pixel(40, 24, Rgba([210, 85, 50, 255]));
        assert!(is_portrait_desaturated_dead(&dead));
        assert!(!is_portrait_desaturated_dead(&alive));
    }

    #[test]
    fn detects_white_camera_box_center_on_minimap() {
        let mut frame = RgbaImage::from_pixel(256, 256, Rgba([30, 34, 38, 255]));
        // Draw a white viewport box centered at (160, 100)
        for x in 140..=180 {
            frame.put_pixel(x, 88, Rgba([245, 245, 245, 255]));
            frame.put_pixel(x, 112, Rgba([245, 245, 245, 255]));
        }
        for y in 88..=112 {
            frame.put_pixel(140, y, Rgba([245, 245, 245, 255]));
            frame.put_pixel(180, y, Rgba([245, 245, 245, 255]));
        }
        let uv = detect_white_camera_box_uv(&frame).expect("should detect white camera box");
        assert!((uv[0] * 256.0 - 160.0).abs() < 2.0);
        assert!((uv[1] * 256.0 - 100.0).abs() < 2.0);
    }

    #[test]
    fn creep_front_ignores_alive_towers_and_auto_calibrates_spectator_dire_colors() {
        let mut geom = make_synthetic_geom();
        // Mid spline from (-4800, -4300) to (5200, 4800), with Radiant T1 at ~0.35 and Dire T1 at ~0.65
        let mid_spline = vec![[-4800.0, -4300.0], [0.0, 0.0], [5200.0, 4800.0]];
        geom.lane_splines[1] = mid_spline.clone();
        let rad_t1_w = [-1400.0, -1200.0];
        let dire_t1_w = [1700.0, 1600.0];
        geom.towers = vec![
            TowerAnchor {
                entity_name: "dota_goodguys_tower1_mid".to_string(),
                side: Side::Radiant,
                lane: 1,
                tier: 1,
                world_x: rad_t1_w[0],
                world_y: rad_t1_w[1],
                uv: geom.overview.world_to_uv(rad_t1_w[0], rad_t1_w[1]),
                zone_id: TacticalZoneId::MidRiver,
            },
            TowerAnchor {
                entity_name: "dota_badguys_tower1_mid".to_string(),
                side: Side::Dire,
                lane: 1,
                tier: 1,
                world_x: dire_t1_w[0],
                world_y: dire_t1_w[1],
                uv: geom.overview.world_to_uv(dire_t1_w[0], dire_t1_w[1]),
                zone_id: TacticalZoneId::MidRiver,
            },
        ];

        let bg = RgbaImage::from_pixel(256, 256, Rgba([28, 32, 34, 255]));
        let mut frame = bg.clone();
        let draw_box = |img: &mut RgbaImage, uv: [f32; 2], r: i32, col: Rgba<u8>| {
            let cx = (uv[0] * 255.0).round() as i32;
            let cy = (uv[1] * 255.0).round() as i32;
            for dy in -r..=r {
                for dx in -r..=r {
                    let x = (cx + dx).clamp(0, 255) as u32;
                    let y = (cy + dy).clamp(0, 255) as u32;
                    img.put_pixel(x, y, col);
                }
            }
        };

        // Draw BOTH surviving towers (Radiant=GREEN, Dire=RED — standard & spectator colors)
        draw_box(&mut frame, geom.towers[0].uv, 3, Rgba([40, 235, 60, 255]));
        draw_box(&mut frame, geom.towers[1].uv, 3, Rgba([240, 45, 45, 255]));

        // Draw actual creeps clashing near Radiant T2 (`p ≈ 0.20`), far behind Radiant T1!
        let samples = resample_polyline(&mid_spline, 100);
        let rad_creep_uv = geom.overview.world_to_uv(samples[19][0], samples[19][1]);
        let dire_creep_uv = geom.overview.world_to_uv(samples[22][0], samples[22][1]);
        draw_box(&mut frame, rad_creep_uv, 2, Rgba([60, 245, 70, 255]));
        draw_box(&mut frame, dire_creep_uv, 2, Rgba([250, 50, 50, 255]));

        // Even when tracker is initialized with `ally_side = Side::Dire` (spectator or Team Colors),
        // auto-calibration must detect Radiant=Green / Dire=Red and find the true clash near ~0.205,
        // NOT the midpoint between Radiant T1 (0.35) and Dire T1 (0.65) = 0.50!
        let mut tracker = MinimapTracker::with_matcher(
            Side::Dire,
            MinimapIconMatcher::from_in_memory_icons(&[]),
            MinimapVisualMode::HeroIcons,
            Some(20.0),
            &geom,
            Some(bg),
        );
        let res = tracker.process_minimap_frame(&frame, &geom, 600);
        let mid = &res.creep_fronts[1];
        assert!(
            mid.is_clashing,
            "expected active clash near Radiant T2: {mid:?}"
        );
        let p = mid.progress_rad_to_dire.expect("mid front detected");
        assert!(
            (p - 0.205).abs() < 0.05,
            "expected clash near 0.205 (ignoring alive T1 towers at 0.35/0.65), got {p:.3} ({mid:?})"
        );
    }

    #[test]
    #[ignore = "uses real extracted local Dota 2 7.42a minimap backdrop and hero icons"]
    fn tracks_real_742a_enemy_icons_over_real_minimal_backdrop() {
        let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a map");
        let bg_path = crate::config::AppConfig::cache_dir()
            .join(format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png"));
        let raw_bg = image::open(&bg_path)
            .expect("extract tactical VPK assets first")
            .to_rgba8();
        let bg = resize(&raw_bg, 256, 256, FilterType::Triangle);
        let mut frame = bg.clone();

        // 5 real enemy hero IDs: AM(1), Axe(2), Storm(17), Lion(26), PA(44)
        let enemies = [1u32, 2, 17, 26, 44];
        let paths = vpk::load_minimap_icon_paths_for_heroes(&enemies);
        assert_eq!(paths.len(), 5, "all 5 enemy minimap icons must exist");

        let spots = [
            (1u32, 54u32, 206u32),
            (2u32, 118u32, 128u32),
            (17u32, 182u32, 72u32),
            (26u32, 78u32, 82u32),
            (44u32, 198u32, 188u32),
        ];
        for &(hid, cx, cy) in &spots {
            let icon = resize(
                &image::open(&paths[&hid][0]).expect("open icon").to_rgba8(),
                20,
                20,
                FilterType::Triangle,
            );
            for y in 0..20u32 {
                for x in 0..20u32 {
                    let p = icon.get_pixel(x, y);
                    if p[3] >= 96 {
                        frame.put_pixel(cx - 10 + x, cy - 10 + y, *p);
                    }
                }
            }
        }

        let mut tracker = MinimapTracker::new(
            Side::Radiant,
            &enemies,
            MinimapVisualMode::HeroIcons,
            Some(20.0),
            &geom,
            Some(&bg_path),
        );
        // Synthetic raw-overview frame (no #minimap_block bezel crop and no red arrow halos).
        tracker.set_live_hud_projection(false);
        let res = tracker.process_minimap_frame(&frame, &geom, 900);
        println!(
            "Real 7.42a Minimap CV: detected {}/5 enemies",
            res.detections.len()
        );
        for d in &res.detections {
            println!(
                "  hero={:?} uv=({:.3},{:.3}) zone={} conf={:.3}",
                d.hero_id,
                d.uv[0],
                d.uv[1],
                d.zone_id.zh_name(),
                d.confidence
            );
        }
        assert_eq!(
            res.detections.len(),
            5,
            "must identify all 5 real 7.42a enemy icons"
        );
        for &(hid, cx, cy) in &spots {
            let d = res
                .detections
                .iter()
                .find(|x| x.hero_id == Some(hid))
                .expect("hero detected");
            let err_x = (d.uv[0] * 256.0 - cx as f32).abs();
            let err_y = (d.uv[1] * 256.0 - cy as f32).abs();
            assert!(
                err_x <= 4.0 && err_y <= 4.0,
                "hero {hid} error ({err_x:.1}, {err_y:.1}) px"
            );
        }
    }

    fn stamp_icon(frame: &mut RgbaImage, icon: &RgbaImage, cx: i32, cy: i32, side: u32) {
        let resized = resize(icon, side, side, FilterType::Triangle);
        let half = (side / 2) as i32;
        for y in 0..side {
            for x in 0..side {
                let p = resized.get_pixel(x, y);
                if p[3] >= 128 {
                    let fx = cx - half + x as i32;
                    let fy = cy - half + y as i32;
                    if fx >= 0 && fy >= 0 && fx < frame.width() as i32 && fy < frame.height() as i32
                    {
                        frame.put_pixel(fx as u32, fy as u32, *p);
                    }
                }
            }
        }
    }

    fn draw_arrow_halo(frame: &mut RgbaImage, cx: i32, cy: i32, r_px: i32, col: Rgba<u8>) {
        for dy in -r_px..=r_px {
            for dx in -r_px..=r_px {
                let d2 = dx * dx + dy * dy;
                if d2 >= (r_px - 3).max(1).pow(2) && d2 <= r_px * r_px && dx >= 0 {
                    let fx = cx + dx;
                    let fy = cy + dy;
                    if fx >= 0 && fy >= 0 && fx < frame.width() as i32 && fy < frame.height() as i32
                    {
                        frame.put_pixel(fx as u32, fy as u32, col);
                    }
                }
            }
        }
    }

    #[test]
    fn reappears_across_map_with_player_colors_and_resets_missing_timer() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 32, 36, 255]));
        let icon_a = make_distinct_icon(1);
        let icon_b = make_distinct_icon(2);
        let matcher = MinimapIconMatcher::from_in_memory_icons(&[
            (109, icon_a.clone()),
            (75, icon_b.clone()),
        ]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            Some(bg.clone()),
        );
        tracker.set_live_hud_projection(true);

        // Frame 1 (t=600): Enemy #109 appears top-left with CYAN player color (ZERO neon red!)
        let mut f1 = bg.clone();
        draw_arrow_halo(&mut f1, 68, 72, 14, Rgba([101, 217, 247, 255]));
        stamp_icon(&mut f1, &icon_a, 68, 72, 22);
        let r1 = tracker.process_minimap_frame(&f1, &geom, 600);
        assert!(
            r1.detections.iter().any(|d| d.hero_id == Some(109)),
            "must detect cyan-arrow enemy without neon red"
        );
        assert!(tracker.enemies[&109].visible_now);
        assert_eq!(tracker.enemies[&109].missing_secs, 0.0);
        let first_uv = tracker.enemies[&109].last_seen_uv.expect("last_seen_uv");

        // Frames 2..8: Enemy disappears into fog -> missing timer climbs to 18s
        for step in 1..=7 {
            tracker.process_minimap_frame(&bg, &geom, 600 + step * 3);
        }
        assert!(!tracker.enemies[&109].visible_now);
        assert!(tracker.enemies[&109].missing_secs >= 15.0);
        assert_eq!(tracker.enemies[&109].last_seen_uv, Some(first_uv));

        // Frame 9 (t=624): Enemy reappears all the way across the map (bottom-right, >8000u away!)
        // with PINK player color (no neon red) AND standing next to green ally creeps!
        let mut f9 = bg.clone();
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                f9.put_pixel(
                    (234 + dx) as u32,
                    (212 + dy) as u32,
                    Rgba([40, 240, 60, 255]),
                );
            }
        }
        draw_arrow_halo(&mut f9, 220, 216, 14, Rgba([254, 134, 194, 255]));
        stamp_icon(&mut f9, &icon_a, 220, 216, 22);
        let r9 = tracker.process_minimap_frame(&f9, &geom, 624);
        assert!(
            r9.detections.iter().any(|d| d.hero_id == Some(109)),
            "must immediately detect reappearance across the map without teleport penalty"
        );
        assert!(tracker.enemies[&109].visible_now);
        assert_eq!(tracker.enemies[&109].missing_secs, 0.0);
        let new_uv = tracker.enemies[&109].last_seen_uv.expect("updated uv");
        assert!(new_uv[0] > 0.65 && new_uv[1] > 0.65);
    }

    #[test]
    fn detects_smaller_scale_enemy_with_white_camera_box_occlusion() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([24, 28, 34, 255]));
        let icon_a = make_distinct_icon(1);
        let icon_b = make_distinct_icon(3);
        let matcher =
            MinimapIconMatcher::from_in_memory_icons(&[(74, icon_a.clone()), (86, icon_b.clone())]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            Some(bg.clone()),
        );
        tracker.set_live_hud_projection(true);

        // Stamp enemy #74 at smaller 18px scale (default 24px) AND draw a 2px white camera border
        // line slicing directly through the icon face!
        let mut frame = bg.clone();
        draw_arrow_halo(&mut frame, 144, 140, 12, Rgba([245, 45, 45, 255]));
        stamp_icon(&mut frame, &icon_a, 144, 140, 18);
        for x in 110..=180u32 {
            frame.put_pixel(x, 140, Rgba([250, 250, 250, 255]));
            frame.put_pixel(x, 141, Rgba([248, 248, 248, 255]));
        }

        let res = tracker.process_minimap_frame(&frame, &geom, 700);
        assert!(
            res.detections.iter().any(|d| d.hero_id == Some(74)),
            "must recover smaller-scale enemy icon crossed by white camera box border"
        );
    }

    #[test]
    fn rejects_ally_hero_icon_while_accepting_enemy_near_green_creeps() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 30, 34, 255]));
        let enemy_icon = make_distinct_icon(1);
        let ally_icon = make_distinct_icon(2);
        let matcher = MinimapIconMatcher::from_in_memory_icons(&[(14, enemy_icon.clone())]);
        let ally_matcher = MinimapIconMatcher::from_in_memory_icons(&[(48, ally_icon.clone())]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            Some(22.0),
            &geom,
            Some(bg.clone()),
        );
        tracker.set_live_hud_projection(true);
        tracker.set_ally_matcher_for_test(ally_matcher);

        let mut frame = bg.clone();
        // Ally hero at (80, 180) with green halo
        draw_arrow_halo(&mut frame, 80, 180, 14, Rgba([40, 235, 65, 255]));
        stamp_icon(&mut frame, &ally_icon, 80, 180, 22);
        // Enemy hero at (180, 120) fighting right next to green ally creeps (no red arrow!)
        for dy in -3i32..=3 {
            for dx in -3i32..=3 {
                frame.put_pixel(
                    (194 + dx) as u32,
                    (120 + dy) as u32,
                    Rgba([40, 240, 60, 255]),
                );
                frame.put_pixel(
                    (180 + dx) as u32,
                    (134 + dy) as u32,
                    Rgba([40, 240, 60, 255]),
                );
            }
        }
        stamp_icon(&mut frame, &enemy_icon, 180, 120, 22);

        let res = tracker.process_minimap_frame(&frame, &geom, 800);
        assert_eq!(res.detections.len(), 1, "expected only the enemy hero");
        assert_eq!(res.detections[0].hero_id, Some(14));
        let px = MapOverviewBounds::overview_uv_to_block_uv(
            res.detections[0].uv[0],
            res.detections[0].uv[1],
        )[0] * 288.0;
        assert!((px - 180.0).abs() <= 4.0, "detected at wrong x={px}");
    }

    #[test]
    fn detects_green_radiant_enemy_in_spectator_dire_mode() {
        let mut geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 30, 34, 255]));
        let mut frame = bg.clone();
        // Draw Radiant T1 green & Dire T1 red (Watch Live / Spectator polarity)
        for t in &geom.towers {
            let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(t.uv[0], t.uv[1]);
            let tx = (bu * 287.0).round() as i32;
            let ty = (bv * 287.0).round() as i32;
            let col = if t.side == Side::Radiant {
                Rgba([35, 235, 55, 255])
            } else {
                Rgba([240, 40, 40, 255])
            };
            for dy in -3..=3 {
                for dx in -3..=3 {
                    frame.put_pixel((tx + dx) as u32, (ty + dy) as u32, col);
                }
            }
        }
        let rad_enemy_icon = make_distinct_icon(3);
        draw_arrow_halo(&mut frame, 96, 192, 14, Rgba([35, 235, 55, 255]));
        stamp_icon(&mut frame, &rad_enemy_icon, 96, 192, 22);

        let matcher = MinimapIconMatcher::from_in_memory_icons(&[(48, rad_enemy_icon)]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Dire,
            matcher,
            MinimapVisualMode::HeroIcons,
            Some(22.0),
            &geom,
            Some(bg),
        );
        tracker.set_live_hud_projection(true);
        let res = tracker.process_minimap_frame(&frame, &geom, 500);
        assert!(
            res.detections.iter().any(|d| d.hero_id == Some(48)),
            "must detect green-halo Radiant enemy when ally_side=Dire in Watch Live polarity"
        );
        let _ = &mut geom;
    }

    #[test]
    #[ignore = "uses real extracted local Dota 2 7.42a assets to verify 0 FP + 5/5 player-color recall"]
    fn real_742a_player_color_reappearance_and_zero_false_positives() {
        let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a map");
        let bg_path = crate::config::AppConfig::cache_dir()
            .join(format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png"));
        let raw_bg = image::open(&bg_path)
            .expect("load minimal backdrop")
            .to_rgba8();

        // Crop exact #minimap_block slice at 288x288 to mirror live Dota 2 capture 1:1
        let bw = raw_bg.width() as f32;
        let bh = raw_bg.height() as f32;
        let x0 = ((-MapOverviewBounds::MINIMAP_BLOCK_OFFSET_U
            / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE)
            * bw)
            .round() as u32;
        let y0 = ((-MapOverviewBounds::MINIMAP_BLOCK_OFFSET_V
            / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE)
            * bh)
            .round() as u32;
        let cw = ((1.0 / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE) * bw).round() as u32;
        let ch = ((1.0 / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE) * bh).round() as u32;
        let lit_bg = resize(
            &crop_imm(&raw_bg, x0, y0, cw, ch).to_image(),
            288,
            288,
            FilterType::Triangle,
        );

        // Simulate realistic fog-of-war minimap (~0.44x dimmed terrain + white camera box + towers)
        let mut fog_base = lit_bg.clone();
        for p in fog_base.pixels_mut() {
            p[0] = (p[0] as f32 * 0.44) as u8;
            p[1] = (p[1] as f32 * 0.44) as u8;
            p[2] = (p[2] as f32 * 0.44) as u8;
        }
        for t in &geom.towers {
            let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(t.uv[0], t.uv[1]);
            let tx = (bu * 287.0).round() as i32;
            let ty = (bv * 287.0).round() as i32;
            let col = if t.side == Side::Radiant {
                Rgba([35, 225, 55, 255])
            } else {
                Rgba([235, 40, 40, 255])
            };
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let fx = (tx + dx).clamp(0, 287) as u32;
                    let fy = (ty + dy).clamp(0, 287) as u32;
                    fog_base.put_pixel(fx, fy, col);
                }
            }
        }
        // White camera viewport outline
        for x in 120..=170u32 {
            fog_base.put_pixel(x, 125, Rgba([248, 248, 248, 255]));
            fog_base.put_pixel(x, 155, Rgba([248, 248, 248, 255]));
        }
        for y in 125..=155u32 {
            fog_base.put_pixel(120, y, Rgba([248, 248, 248, 255]));
            fog_base.put_pixel(170, y, Rgba([248, 248, 248, 255]));
        }

        // Exact enemy & ally rosters from user's live match:
        // Enemies: TB(109), Invoker(74), Pudge(14), Rubick(86), Silencer(75)
        // Allies:  Luna(48), Brood(61), Magnus(97), DarkWillow(119), Muerta(138)
        let enemies = [109u32, 74, 14, 86, 75];
        let allies = [48u32, 61, 97, 119, 138];
        let enemy_paths = vpk::load_minimap_icon_paths_for_heroes(&enemies);
        let ally_paths = vpk::load_minimap_icon_paths_for_heroes(&allies);

        // Stamp all 5 allied heroes onto fog_base with green arrows
        let ally_spots = [
            (48u32, 74i32, 224i32),
            (61, 140, 150),
            (97, 110, 185),
            (119, 60, 140),
            (138, 190, 232),
        ];
        for &(aid, ax, ay) in &ally_spots {
            let icon = image::open(&ally_paths[&aid][0])
                .expect("open ally icon")
                .to_rgba8();
            draw_arrow_halo(&mut fog_base, ax, ay, 13, Rgba([35, 235, 60, 255]));
            stamp_icon(&mut fog_base, &icon, ax, ay, 20);
        }

        let mut tracker = MinimapTracker::new(
            Side::Radiant,
            &enemies,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            Some(&bg_path),
        );
        tracker.set_ally_hero_ids(&allies);

        // Phase A: 0 enemies visible -> MUST have 0 false positives!
        let t0 = Instant::now();
        let empty_res = tracker.process_minimap_frame(&fog_base, &geom, 500);
        let empty_ms = t0.elapsed().as_secs_f32() * 1000.0;
        println!(
            "Real 7.42a Empty Fog Test ({empty_ms:.2}ms): detections={}",
            empty_res.detections.len()
        );
        for d in &empty_res.detections {
            println!("  UNEXPECTED FP: {:?}", d);
        }
        assert_eq!(
            empty_res.detections.len(),
            0,
            "fogged minimap with 5 allies + towers + camera box must produce 0 false positives"
        );

        // Phase B: All 5 enemies visible at 20px with dota_minimap_simple_colors=false (player colors!)
        let mut live_frame = fog_base.clone();
        let enemy_spots = [
            (109u32, 222i32, 68i32, Rgba([254, 134, 194, 255])), // Pink
            (74u32, 154i32, 126i32, Rgba([161, 180, 71, 255])),  // Olive
            (14u32, 88i32, 68i32, Rgba([101, 217, 247, 255])),   // Light Blue
            (86u32, 224i32, 158i32, Rgba([0, 131, 33, 255])),    // Dark Green
            (75u32, 196i32, 108i32, Rgba([164, 105, 0, 255])),   // Brown
        ];
        for &(eid, ex, ey, pcol) in &enemy_spots {
            let icon = image::open(&enemy_paths[&eid][0])
                .expect("open enemy icon")
                .to_rgba8();
            draw_arrow_halo(&mut live_frame, ex, ey, 13, pcol);
            stamp_icon(&mut live_frame, &icon, ex, ey, 20);
        }
        let t1 = Instant::now();
        let live_res = tracker.process_minimap_frame(&live_frame, &geom, 510);
        let live_ms = t1.elapsed().as_secs_f32() * 1000.0;
        println!(
            "Real 7.42a 5-Enemy Player-Color Test ({live_ms:.2}ms): detected {}/5",
            live_res.detections.len()
        );
        for d in &live_res.detections {
            println!(
                "  DETECTED #{:?} conf={:.3} uv=({:.3},{:.3})",
                d.hero_id, d.confidence, d.uv[0], d.uv[1]
            );
        }
        assert_eq!(
            live_res.detections.len(),
            5,
            "must detect all 5 enemies with player-colored arrows and 20px icon scale"
        );

        // Phase C: Warm steady-state frame (calibrated scale + cached backdrop) + full vanish/reappear
        let t2 = Instant::now();
        let warm_res = tracker.process_minimap_frame(&live_frame, &geom, 511);
        let warm_ms = t2.elapsed().as_secs_f32() * 1000.0;
        println!(
            "Real 7.42a Warm Steady-State ({warm_ms:.2}ms, cal_px={:?}): detected {}/5",
            tracker.calibrated_icon_px,
            warm_res.detections.len()
        );
        for d in &warm_res.detections {
            println!("  WARM #{:?} conf={:.3}", d.hero_id, d.confidence);
        }
        assert_eq!(warm_res.detections.len(), 5);

        // Phase D: Vanish all 5 enemies into fog -> static 10 Hz probe must be <1ms & 0 FP;
        // then 1-frame Watcher/wave flash of Silencer (#75) across the map MUST be caught!
        for step in 1..=5 {
            tracker.process_minimap_frame(&fog_base, &geom, 515 + step * 3);
        }
        assert!(!tracker.enemies[&75].visible_now);
        let old_silencer_uv = tracker.enemies[&75].last_seen_uv.expect("old silencer uv");

        // Static 10 Hz probe (nothing changed) -> early-exit <1ms, changed=false
        let t_idle = Instant::now();
        let idle_changed = tracker.probe_brief_enemy_flashes(&fog_base, &geom, 531);
        let idle_ms = t_idle.elapsed().as_secs_f32() * 1000.0;
        println!("Real 7.42a 10Hz Static Flash Probe ({idle_ms:.2}ms): changed={idle_changed}");
        assert!(!idle_changed);

        // Single-frame flash of Silencer (#75) on bottom-left Watcher (86, 214) with cyan Watcher +
        // green ally creeps nearby!
        let mut flash_frame = fog_base.clone();
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                flash_frame.put_pixel(
                    (96 + dx) as u32,
                    (214 + dy) as u32,
                    Rgba([40, 235, 65, 255]),
                );
                flash_frame.put_pixel(
                    (86 + dx) as u32,
                    (206 + dy) as u32,
                    Rgba([80, 215, 255, 255]),
                );
            }
        }
        let sil_icon = image::open(&enemy_paths[&75][0])
            .expect("open silencer")
            .to_rgba8();
        draw_arrow_halo(&mut flash_frame, 86, 214, 13, Rgba([164, 105, 0, 255]));
        stamp_icon(&mut flash_frame, &sil_icon, 86, 214, 20);

        let t_flash = Instant::now();
        let flash_changed = tracker.probe_brief_enemy_flashes(&flash_frame, &geom, 532);
        let flash_ms = t_flash.elapsed().as_secs_f32() * 1000.0;
        let new_sil_uv = tracker.enemies[&75].last_seen_uv.expect("new silencer uv");
        println!(
            "Real 7.42a 10Hz 1-Frame Watcher Flash ({flash_ms:.2}ms): changed={flash_changed} vis={} uv=({:.3},{:.3}) old=({:.3},{:.3})",
            tracker.enemies[&75].visible_now,
            new_sil_uv[0],
            new_sil_uv[1],
            old_silencer_uv[0],
            old_silencer_uv[1]
        );
        assert!(
            flash_changed,
            "must catch 1-frame Watcher/wave flash immediately"
        );
        assert!(tracker.enemies[&75].visible_now);
        assert!(new_sil_uv[0] < 0.45 && new_sil_uv[1] > 0.65);
    }

    #[test]
    fn extracts_icon_arrow_heading_across_compass_directions_and_freezes_in_fog() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([22, 26, 32, 255]));
        let icon_a = make_distinct_icon(1);
        let matcher = MinimapIconMatcher::from_in_memory_icons(&[(31, icon_a.clone())]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            Some(22.0),
            &geom,
            Some(bg.clone()),
        );
        tracker.set_live_hud_projection(true);

        // Draw an icon at (144, 144) with a symmetric thin ring (r=11..12) plus a triangular
        // protruding arrowhead pointing in arbitrary world direction `(wx, wy)` (note image dy = -wy!).
        let draw_headed_icon =
            |img: &mut RgbaImage, cx: i32, cy: i32, wx: f32, wy: f32, col: Rgba<u8>| {
                draw_arrow_halo(img, cx, cy, 12, col);
                let dir_x = wx;
                let dir_y = -wy; // world +y (North) -> image -y (up)
                let perp_x = -dir_y;
                let perp_y = dir_x;
                for step in 13..=24 {
                    let frac = (step - 13) as f32 / 11.0;
                    let half_w = ((1.0 - frac) * 4.5).max(0.6);
                    let bw = half_w.ceil() as i32;
                    for off in -bw..=bw {
                        let px =
                            (cx as f32 + dir_x * step as f32 + perp_x * off as f32).round() as i32;
                        let py =
                            (cy as f32 + dir_y * step as f32 + perp_y * off as f32).round() as i32;
                        if px >= 0 && py >= 0 && px < img.width() as i32 && py < img.height() as i32
                        {
                            img.put_pixel(px as u32, py as u32, col);
                        }
                    }
                }
                stamp_icon(img, &icon_a, cx, cy, 22);
            };

        // Test North-West, South-West, East, and South world headings (checking exact Y-axis flip!)
        let d45 = std::f32::consts::FRAC_1_SQRT_2;
        let dirs: [(f32, f32); 4] = [(-d45, d45), (-d45, -d45), (1.0, 0.0), (0.0, -1.0)];
        for (idx, &(wx, wy)) in dirs.iter().enumerate() {
            let mut frame = bg.clone();
            let col = if idx % 2 == 0 {
                Rgba([245, 42, 42, 255]) // simple team red
            } else {
                Rgba([101, 217, 247, 255]) // Dire player cyan
            };
            draw_headed_icon(&mut frame, 144, 144, wx, wy, col);
            let res = tracker.process_minimap_frame(&frame, &geom, 500 + idx as i32 * 5);
            let det = res
                .detections
                .iter()
                .find(|d| d.hero_id == Some(31))
                .expect("should detect headed enemy icon");
            let [hx, hy] = det
                .facing_world
                .expect("should extract minimap arrow heading");
            let cos_sim = hx * wx + hy * wy;
            assert!(
                cos_sim > 0.90,
                "heading mismatch for world ({wx:.2},{wy:.2}): got ({hx:.2},{hy:.2}), cos={cos_sim:.3}"
            );
            assert!(det.facing_confidence >= 0.45);
        }

        // Now enemy vanishes into fog: last heading (South = (0, -1)) MUST remain frozen!
        let frozen_before = tracker.enemies[&31]
            .last_facing_world
            .expect("heading before fog");
        for step in 1..=8 {
            tracker.process_minimap_frame(&bg, &geom, 520 + step * 2);
        }
        assert!(!tracker.enemies[&31].visible_now);
        assert_eq!(tracker.enemies[&31].last_facing_world, Some(frozen_before));
        assert!(tracker.enemies[&31].last_seen_uv.is_some());
    }

    #[test]
    fn dark_alive_portrait_is_not_falsely_marked_dead_and_erasing_ghost() {
        // Dark-toned alive portrait (like Lich/Razor) with dark background + subtle colored accents
        let mut dark_alive = RgbaImage::from_pixel(40, 24, Rgba([28, 34, 46, 255]));
        for y in 6..18 {
            for x in 12..28 {
                dark_alive.put_pixel(x, y, Rgba([40, 95, 130, 255]));
            }
        }
        assert!(
            !is_portrait_desaturated_dead(&dark_alive),
            "dark colored alive portrait must not be misclassified as dead grayscale"
        );
        let dead_gray = RgbaImage::from_pixel(40, 24, Rgba([58, 60, 62, 255]));
        assert!(is_portrait_desaturated_dead(&dead_gray));
    }

    #[test]
    fn visible_hero_continuity_blocks_single_frame_cross_map_ping_pong() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([24, 28, 34, 255]));
        let icon_sven = make_distinct_icon(2);
        let matcher = MinimapIconMatcher::from_in_memory_icons(&[(18, icon_sven.clone())]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            Some(22.0),
            &geom,
            Some(bg.clone()),
        );
        tracker.set_live_hud_projection(true);

        // Frame 1: Sven clearly visible at bottom-right (220, 220)
        let mut f1 = bg.clone();
        draw_arrow_halo(&mut f1, 220, 220, 14, Rgba([245, 42, 42, 255]));
        stamp_icon(&mut f1, &icon_sven, 220, 220, 22);
        let r1 = tracker.process_minimap_frame(&f1, &geom, 800);
        assert_eq!(r1.detections.len(), 1);
        let bot_right_uv = tracker.enemies[&18].last_seen_uv.expect("sven uv");
        assert!(bot_right_uv[0] > 0.65 && bot_right_uv[1] > 0.65);

        // Frame 2: Sudden 1-frame cross-map blip at top-left (60, 60) while bottom-right vanished
        // -> MUST NOT immediately teleport Sven to top-left on 1 single frame!
        let mut f2 = bg.clone();
        draw_arrow_halo(&mut f2, 60, 60, 14, Rgba([245, 42, 42, 255]));
        stamp_icon(&mut f2, &icon_sven, 60, 60, 22);
        let r2 = tracker.process_minimap_frame(&f2, &geom, 801);
        assert!(
            r2.detections.is_empty(),
            "single-frame sudden cross-map jump must wait for 2-frame confirmation"
        );
        assert_eq!(tracker.enemies[&18].last_seen_uv, Some(bot_right_uv));

        // Frame 3: Genuine TP stays at top-left on consecutive 2nd frame -> confirms cleanly!
        let r3 = tracker.process_minimap_frame(&f2, &geom, 801);
        assert_eq!(r3.detections.len(), 1);
        let new_uv = tracker.enemies[&18].last_seen_uv.expect("confirmed tp uv");
        assert!(new_uv[0] < 0.35 && new_uv[1] < 0.35);
    }

    #[test]
    fn single_frame_brief_flash_at_watcher_or_wave_updates_ghost_immediately() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([24, 28, 34, 255]));
        let icon_a = make_distinct_icon(1);
        let icon_b = make_distinct_icon(2);
        let ally_icon = make_distinct_icon(3);
        let matcher = MinimapIconMatcher::from_in_memory_icons(&[
            (109, icon_a.clone()),
            (75, icon_b.clone()),
        ]);
        let ally_matcher = MinimapIconMatcher::from_in_memory_icons(&[(48, ally_icon)]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            Some(22.0),
            &geom,
            Some(bg.clone()),
        );
        tracker.set_live_hud_projection(true);
        tracker.set_ally_matcher_for_test(ally_matcher);

        // Frame 1 (t=600): Enemy #109 seen in top-left (68, 72)
        let mut f1 = bg.clone();
        draw_arrow_halo(&mut f1, 68, 72, 14, Rgba([254, 134, 194, 255]));
        stamp_icon(&mut f1, &icon_a, 68, 72, 22);
        let r1 = tracker.process_minimap_frame(&f1, &geom, 600);
        assert_eq!(r1.detections.len(), 1);
        let old_uv = tracker.enemies[&109].last_seen_uv.expect("old top-left uv");
        assert!(old_uv[0] < 0.35 && old_uv[1] < 0.35);

        // Enemy disappears into fog for 20s -> ghost anchored at top-left
        for step in 1..=4 {
            tracker.process_minimap_frame(&bg, &geom, 600 + step * 5);
        }
        assert!(!tracker.enemies[&109].visible_now);
        assert_eq!(tracker.enemies[&109].last_seen_uv, Some(old_uv));

        // SINGLE 100ms FLASH at bottom-right Watcher / creep wave (218, 212) with a cyan
        // Watcher eye + green ally creep cluster touching the icon edge!
        let mut flash = bg.clone();
        for dy in -3i32..=3 {
            for dx in -3i32..=3 {
                flash.put_pixel(
                    (230 + dx) as u32,
                    (212 + dy) as u32,
                    Rgba([35, 240, 60, 255]),
                );
            }
        }
        draw_arrow_halo(&mut flash, 218, 212, 14, Rgba([0, 131, 33, 255])); // Dark Green Dire arrow
        stamp_icon(&mut flash, &icon_a, 218, 212, 22);
        // Cyan Watcher eye touching upper-left face corner
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                flash.put_pixel(
                    (211 + dx) as u32,
                    (206 + dy) as u32,
                    Rgba([75, 215, 255, 255]),
                );
            }
        }

        let changed = tracker.probe_brief_enemy_flashes(&flash, &geom, 621);
        assert!(
            changed,
            "10Hz flash probe must catch single-frame Watcher/wave flash"
        );
        assert!(tracker.enemies[&109].visible_now);
        let flashed_uv = tracker.enemies[&109]
            .last_seen_uv
            .expect("updated watcher uv");
        assert!(
            flashed_uv[0] > 0.65 && flashed_uv[1] > 0.65,
            "ghost anchor must move immediately to Watcher/wave spot, got {flashed_uv:?}"
        );

        // Immediately vanishes on next frames (even leaving a red captured Watcher dot behind!)
        let mut post_watcher = bg.clone();
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                post_watcher.put_pixel(
                    (218 + dx) as u32,
                    (212 + dy) as u32,
                    Rgba([235, 40, 40, 255]),
                );
            }
        }
        let mut flipped_to_ghost = false;
        for step in 1..=3 {
            if tracker.probe_brief_enemy_flashes(&post_watcher, &geom, 621 + step) {
                flipped_to_ghost = true;
            }
        }
        assert!(
            flipped_to_ghost && !tracker.enemies[&109].visible_now,
            "brief flash must flip quickly back to a map ghost (<=3 frames) even over a captured Watcher icon"
        );
        assert_eq!(tracker.enemies[&109].last_seen_uv, Some(flashed_uv));
    }

    #[test]
    fn white_camera_box_sweep_does_not_trigger_false_flash_probe() {
        let geom = make_synthetic_geom();
        let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 30, 36, 255]));
        let icon_a = make_distinct_icon(1);
        let matcher = MinimapIconMatcher::from_in_memory_icons(&[(109, icon_a.clone())]);
        let mut tracker = MinimapTracker::with_matcher(
            Side::Radiant,
            matcher,
            MinimapVisualMode::HeroIcons,
            Some(22.0),
            &geom,
            Some(bg.clone()),
        );
        tracker.set_live_hud_projection(true);

        // Establish initial ghost at (70, 70)
        let mut f1 = bg.clone();
        draw_arrow_halo(&mut f1, 70, 70, 14, Rgba([245, 42, 42, 255]));
        stamp_icon(&mut f1, &icon_a, 70, 70, 22);
        tracker.process_minimap_frame(&f1, &geom, 500);
        for step in 1..=4 {
            tracker.process_minimap_frame(&bg, &geom, 500 + step * 3);
        }
        assert!(!tracker.enemies[&109].visible_now);
        let ghost_uv = tracker.enemies[&109].last_seen_uv.expect("ghost uv");

        // Sweep white camera box across empty fog
        let mut cam_frame = bg.clone();
        for x in 150..=210u32 {
            cam_frame.put_pixel(x, 140, Rgba([245, 245, 245, 255]));
            cam_frame.put_pixel(x, 180, Rgba([245, 245, 245, 255]));
        }
        for y in 140..=180u32 {
            cam_frame.put_pixel(150, y, Rgba([245, 245, 245, 255]));
            cam_frame.put_pixel(210, y, Rgba([245, 245, 245, 255]));
        }
        let changed = tracker.probe_brief_enemy_flashes(&cam_frame, &geom, 515);
        assert!(
            !changed,
            "white camera box movement must not trigger false flash"
        );
        assert!(!tracker.enemies[&109].visible_now);
        assert_eq!(tracker.enemies[&109].last_seen_uv, Some(ghost_uv));
    }

    #[test]
    fn fog_boundary_edge_reports_zero_foreground_while_real_icon_stays_high() {
        // Minimal backdrop cyan-grey terrain [84, 114, 122]
        let bg = RgbaImage::from_pixel(288, 288, Rgba([84, 114, 122, 255]));
        // Construct a high-contrast Fog-of-War edge right through (100, 120):
        // left half lit (1.08x), right half fogged (0.38x)
        let mut mm = bg.clone();
        for y in 0..288u32 {
            for x in 0..288u32 {
                let scale = if x < 100 { 1.08f32 } else { 0.38f32 };
                mm.put_pixel(
                    x,
                    y,
                    Rgba([
                        (84.0 * scale) as u8,
                        (114.0 * scale) as u8,
                        (122.0 * scale) as u8,
                        255,
                    ]),
                );
            }
        }
        let edge_fg = patch_foreground_change_ratio(&mm, Some(&bg), 100.0, 120.0, 24.0)
            .expect("edge fg ratio");
        assert!(
            edge_fg < 0.05,
            "empty fog-of-war boundary edge must have near-zero fg_ratio, got {edge_fg:.3}"
        );

        // Stamping a real hero icon across that same fog edge must still exceed 0.70!
        let icon = make_distinct_icon(2);
        stamp_icon(&mut mm, &icon, 100, 120, 24);
        let hero_fg = patch_foreground_change_ratio(&mm, Some(&bg), 100.0, 120.0, 24.0)
            .expect("hero fg ratio");
        assert!(
            hero_fg >= 0.70,
            "real hero icon over fog edge must retain high fg_ratio, got {hero_fg:.3}"
        );
    }

    #[test]
    fn green_ally_arrow_aa_skirt_does_not_spoof_dire_player_color_ring() {
        let bg = RgbaImage::from_pixel(288, 288, Rgba([40, 52, 58, 255]));
        let mut mm = bg.clone();
        // Bright green ally halo at r=14..16 plus anti-aliased dark-green skirt at r=17..19
        // matching Dire Dark Green [0, 131, 33] closely
        draw_arrow_halo(&mut mm, 120, 140, 15, Rgba([35, 235, 60, 255]));
        for dy in -19i32..=19 {
            for dx in -19i32..=19 {
                let d2 = dx * dx + dy * dy;
                if (270..=361).contains(&d2) {
                    mm.put_pixel(
                        (120 + dx) as u32,
                        (140 + dy) as u32,
                        Rgba([16, 132, 38, 255]),
                    );
                }
            }
        }
        let (a_ring, e_ring, p_ring) =
            sample_halo_counts(&mm, Some(&bg), 120.0, 140.0, 24.0, Side::Dire, true);
        assert!(
            a_ring >= 16,
            "expected strong green ally ring, got {a_ring}"
        );
        assert_eq!(e_ring, 0);
        assert_eq!(
            p_ring, 0,
            "green ally AA skirt must not spoof Dire player_color_ring, got {p_ring}"
        );

        // By contrast, a genuine Dire Dark Green player-color enemy (no bright green ally halo)
        // must still register full player_color_ring!
        let mut mm_enemy = bg.clone();
        draw_arrow_halo(&mut mm_enemy, 180, 120, 14, Rgba([0, 131, 33, 255]));
        let (ea_ring, ee_ring, ep_ring) =
            sample_halo_counts(&mm_enemy, Some(&bg), 180.0, 120.0, 24.0, Side::Dire, true);
        assert_eq!(ea_ring, 0);
        assert_eq!(ee_ring, 0);
        assert!(
            ep_ring >= 15,
            "genuine Dire Dark Green enemy arrow must still count in player_color_ring, got {ep_ring}"
        );
    }

    #[test]
    fn backdrop_shift_calibration_recovers_offset_and_skips_dark_frames() {
        // Textured non-uniform terrain pattern with neutral low-saturation colors
        let mut base = RgbaImage::new(288, 288);
        for y in 0..288u32 {
            for x in 0..288u32 {
                let stripe = (((x / 18) + (y / 22)) % 2) as u8;
                let diag = if (x as i32 - y as i32).abs() < 16 {
                    1u8
                } else {
                    0u8
                };
                let r = 55 + stripe * 32 + diag * 18;
                let g = 70 + stripe * 28 + diag * 14;
                let b = 82 + stripe * 22 + diag * 20;
                base.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
        // Exact unshifted fogged frame -> (0, 0)
        let mut exact_fog = base.clone();
        for p in exact_fog.pixels_mut() {
            p[0] = (p[0] as f32 * 0.48) as u8;
            p[1] = (p[1] as f32 * 0.48) as u8;
            p[2] = (p[2] as f32 * 0.48) as u8;
        }
        assert_eq!(calibrate_backdrop_xy_shift(&exact_fog, &base), Some((0, 0)));

        // Shifted by (+4, +5) under partial fog -> recovers (4, 5)
        let shifted = shift_image_clamped(&exact_fog, 4, 5);
        assert_eq!(calibrate_backdrop_xy_shift(&shifted, &base), Some((4, 5)));

        // Dark alt-tab desktop frame -> returns None (defers calibration)
        let dark = RgbaImage::from_pixel(288, 288, Rgba([6, 6, 8, 255]));
        assert_eq!(calibrate_backdrop_xy_shift(&dark, &base), None);
    }

    #[test]
    fn neural_onnx_detects_real_vpk_heroes_and_benchmarks_vs_legacy_zncc() {
        let geom = make_synthetic_geom();
        // Use 5 real local VPK enemy icons + 5 ally icons (gracefully skip if VPK not extracted)
        let enemy_ids = [1u32, 2, 7, 11, 14];
        let ally_ids = [5u32, 8, 17, 25, 44];
        let enemy_matcher_nn = MinimapIconMatcher::load_for_enemies(&enemy_ids);
        if enemy_matcher_nn.raw_icons().len() < 5 {
            return;
        }
        let enemy_matcher_zncc = MinimapIconMatcher::load_for_enemies(&enemy_ids);

        let bg_path = crate::config::AppConfig::cache_dir()
            .join(format!("map_overview_{TARGET_DOTA_PATCH}.png"));
        let bg = image::open(&bg_path)
            .map(|im| resize(&im.to_rgba8(), 256, 256, FilterType::Triangle))
            .unwrap_or_else(|_| RgbaImage::from_pixel(256, 256, Rgba([28, 34, 38, 255])));

        // Build a challenging 5-enemy scene: 2 isolated + 3 tightly clumped in a teamfight
        // alongside 3 allied heroes with green halos
        let mut frame = bg.clone();
        for p in frame.pixels_mut() {
            p[0] = (p[0] as f32 * 0.58) as u8;
            p[1] = (p[1] as f32 * 0.58) as u8;
            p[2] = (p[2] as f32 * 0.58) as u8;
        }
        let placements: [(u32, i32, i32); 5] = [
            (1, 56, 72),    // isolated top-left
            (2, 198, 184),  // isolated bot-right
            (7, 122, 124),  // teamfight clump A
            (11, 136, 132), // teamfight clump B (~16px overlap)
            (14, 116, 140), // teamfight clump C (~17px overlap)
        ];
        for &(hid, cx, cy) in &placements {
            if let Some((_, icon)) = enemy_matcher_nn
                .raw_icons()
                .iter()
                .find(|(id, _)| *id == hid)
            {
                draw_arrow_halo(&mut frame, cx, cy, 12, Rgba([235, 48, 42, 255]));
                stamp_icon(&mut frame, icon, cx, cy, 22);
            }
        }
        let ally_matcher_tmp = MinimapIconMatcher::load_for_enemies(&ally_ids);
        let ally_spots = [(5u32, 94, 152), (8, 152, 110), (17, 174, 68)];
        for &(hid, cx, cy) in &ally_spots {
            if let Some((_, icon)) = ally_matcher_tmp
                .raw_icons()
                .iter()
                .find(|(id, _)| *id == hid)
            {
                draw_arrow_halo(&mut frame, cx, cy, 12, Rgba([40, 230, 62, 255]));
                stamp_icon(&mut frame, icon, cx, cy, 22);
            }
        }

        let mut tr_nn = MinimapTracker::with_matcher(
            Side::Radiant,
            enemy_matcher_nn,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            Some(bg.clone()),
        );
        tr_nn.set_detector_backend(MinimapDetectorBackend::NeuralOnnx);
        tr_nn.set_ally_hero_ids(&ally_ids);
        tr_nn.set_ally_core_ids(&[8, 17]);

        let mut tr_zncc = MinimapTracker::with_matcher(
            Side::Radiant,
            enemy_matcher_zncc,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            Some(bg.clone()),
        );
        tr_zncc.set_detector_backend(MinimapDetectorBackend::LegacyZncc);
        tr_zncc.set_ally_hero_ids(&ally_ids);
        tr_zncc.set_ally_core_ids(&[8, 17]);

        // Warmup 1 frame then time 5 frames (and inspect neural peak breakdown)
        let eng = NeuralMinimapEngine::global().expect("neural engine");
        let td0 = Instant::now();
        let peaks_dbg = eng
            .detect_peaks(&frame, Some(&bg), 0.16, 24)
            .expect("peaks");
        let det_only_ms = td0.elapsed().as_secs_f64() * 1000.0;
        let te0 = Instant::now();
        for p in &peaks_dbg {
            let _ = eng.encode_minimap_crop(&frame, p.cx, p.cy, p.icon_px);
        }
        let enc_all_ms = te0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[Neural Timing Split] detector={det_only_ms:.2}ms | encoder({} crops)={enc_all_ms:.2}ms",
            peaks_dbg.len()
        );
        for p in &peaks_dbg {
            println!(
                "  peak cx={:.1} cy={:.1} sz={:.1} hm={:.2}",
                p.cx, p.cy, p.icon_px, p.det_score
            );
        }

        let res_nn = tr_nn.process_minimap_frame(&frame, &geom, 900);
        for d in &res_nn.detections {
            println!(
                "  NN det hero={:?} px=({:.1},{:.1}) conf={:.2}",
                d.hero_id,
                d.uv[0] * 256.0,
                d.uv[1] * 256.0,
                d.confidence
            );
        }
        let t0 = Instant::now();
        for k in 1..=5 {
            let _ = tr_nn.process_minimap_frame(&frame, &geom, 900 + k);
        }
        let nn_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let res_zncc = tr_zncc.process_minimap_frame(&frame, &geom, 900);
        let t1 = Instant::now();
        for k in 1..=5 {
            let _ = tr_zncc.process_minimap_frame(&frame, &geom, 900 + k);
        }
        let zncc_ms = t1.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let score_dets = |dets: &[EnemyDetection]| -> (usize, usize, f32) {
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut err_sum = 0.0f32;
            for d in dets {
                let Some(hid) = d.hero_id else { continue };
                let px = d.uv[0] * 256.0;
                let py = d.uv[1] * 256.0;
                if let Some(&(_, gx, gy)) = placements.iter().find(|&&(h, _, _)| h == hid) {
                    let dist = ((px - gx as f32).powi(2) + (py - gy as f32).powi(2)).sqrt();
                    if dist <= 7.0 {
                        tp += 1;
                        err_sum += dist;
                    } else {
                        fp += 1;
                    }
                } else {
                    fp += 1;
                }
            }
            (tp, fp, if tp > 0 { err_sum / tp as f32 } else { 0.0 })
        };

        let (nn_tp, nn_fp, nn_err) = score_dets(&res_nn.detections);
        let (zn_tp, zn_fp, zn_err) = score_dets(&res_zncc.detections);
        println!(
            "[A/B Benchmark] NeuralOnnx (tract-onnx): TP={nn_tp}/5 FP={nn_fp} err={nn_err:.2}px ally_cores={} latency={nn_ms:.2}ms/frame",
            res_nn.ally_core_positions.len()
        );
        println!(
            "[A/B Benchmark] LegacyZncc:              TP={zn_tp}/5 FP={zn_fp} err={zn_err:.2}px ally_cores={} latency={zncc_ms:.2}ms/frame",
            res_zncc.ally_core_positions.len()
        );

        assert!(
            nn_tp >= 4 && nn_fp == 0,
            "NeuralOnnx should recover >=4/5 enemies (incl. teamfight clump) with 0 FP, got TP={nn_tp} FP={nn_fp}"
        );
    }
}
