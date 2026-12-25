use crate::config::AppConfig;
use crate::storage;
use image::imageops::{crop_imm, resize, FilterType};
use image::{Rgba, RgbaImage};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;

const TW: u32 = 48;
const TH: u32 = 27;
const NPIX: usize = (TW * TH) as usize;
const CACHE_MAGIC: &[u8; 8] = b"RMAT0002";

/// Spatial validity weight mask applied identically to BOTH live card and template.
/// Zeros out Dota 2 draft top-bar overlays:
/// - top ~9% player color bar
/// - bottom ~30% rank medal text ("超凡入圣 I" etc.) + orange "i" icon
/// - bottom-right Dota+ hero level shield badge
/// - outer ~5% left/right slanted border bevel
fn hud_clutter_mask() -> &'static [f32] {
    static MASK: OnceLock<Vec<f32>> = OnceLock::new();
    MASK.get_or_init(|| {
        let mut m = vec![0.0f32; NPIX];
        for y in 0..TH {
            let fy = y as f32 / (TH - 1) as f32;
            for x in 0..TW {
                let fx = x as f32 / (TW - 1) as f32;
                let keep = (0.09..=0.70).contains(&fy)
                    && (0.06..=0.94).contains(&fx)
                    // Exclude bottom-right Dota+ hero level badge
                    && !(fx >= 0.72 && fy >= 0.44);
                // Slightly emphasize center face/torso region
                let w = if !keep {
                    0.0
                } else if (0.22..=0.76).contains(&fx) && (0.14..=0.64).contains(&fy) {
                    1.25
                } else {
                    1.0
                };
                m[(y * TW + x) as usize] = w;
            }
        }
        m
    })
}

/// Compact list of `(pixel_index, weight)` for non-zero mask pixels (~53% smaller & 2x faster).
fn active_mask_pixels() -> &'static [(usize, f32)] {
    static ACTIVE: OnceLock<Vec<(usize, f32)>> = OnceLock::new();
    ACTIVE.get_or_init(|| {
        hud_clutter_mask()
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (w > 0.0).then_some((i, w)))
            .collect()
    })
}

#[derive(Clone)]
struct FeatureVec {
    gray_scale: f32,
    rgb_scale: f32,
    gray: Vec<i16>, // quantized weighted zero-mean unit-norm
    rgb: Vec<i16>,  // quantized weighted zero-mean unit-norm
}

fn quantize_unit_vec(src: &[f32]) -> (f32, Vec<i16>) {
    let max_abs = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if max_abs <= 1e-12 {
        return (0.0, vec![0i16; src.len()]);
    }
    let scale = max_abs / 32767.0;
    let inv = 32767.0 / max_abs;
    let out = src
        .iter()
        .map(|&v| (v * inv).round().clamp(-32767.0, 32767.0) as i16)
        .collect();
    (scale, out)
}

impl FeatureVec {
    fn from_image(img: &RgbaImage, use_mask: bool) -> Option<Self> {
        let small = if img.width() == TW && img.height() == TH {
            std::borrow::Cow::Borrowed(img)
        } else {
            std::borrow::Cow::Owned(resize(img, TW, TH, FilterType::Triangle))
        };

        let raw = small.as_raw();
        let active = active_mask_pixels();
        let count = if use_mask { active.len() } else { NPIX };

        let mut gray = Vec::with_capacity(count);
        let mut rgb = Vec::with_capacity(count * 3);
        let mut w_sum = 0.0f32;
        let mut g_sum = 0.0f32;
        let mut rgb_sum = 0.0f32;

        if use_mask {
            for &(idx, w) in active {
                let off = idx * 4;
                let r = raw[off] as f32;
                let g = raw[off + 1] as f32;
                let b = raw[off + 2] as f32;
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                gray.push(l);
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
                w_sum += w;
                g_sum += l * w;
                rgb_sum += (r + g + b) * w;
            }
        } else {
            for px in raw.as_chunks::<4>().0 {
                let r = px[0] as f32;
                let g = px[1] as f32;
                let b = px[2] as f32;
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                gray.push(l);
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
                w_sum += 1.0;
                g_sum += l;
                rgb_sum += r + g + b;
            }
        }

        if w_sum < 1.0 {
            return None;
        }
        let g_mean = g_sum / w_sum;
        let mut g_norm2 = 0.0f32;
        if use_mask {
            for (v, &(_, w)) in gray.iter_mut().zip(active.iter()) {
                let val = (*v - g_mean) * w;
                *v = val;
                g_norm2 += val * val;
            }
        } else {
            for v in &mut gray {
                let val = *v - g_mean;
                *v = val;
                g_norm2 += val * val;
            }
        }
        let g_norm = g_norm2.sqrt();
        if g_norm < 1e-3 {
            return None;
        }
        for v in &mut gray {
            *v /= g_norm;
        }

        let rgb_mean = rgb_sum / (w_sum * 3.0);
        let mut rgb_norm2 = 0.0f32;
        if use_mask {
            for (i, &(_, w)) in active.iter().enumerate() {
                let base = i * 3;
                for c in 0..3 {
                    let val = (rgb[base + c] - rgb_mean) * w;
                    rgb[base + c] = val;
                    rgb_norm2 += val * val;
                }
            }
        } else {
            for v in &mut rgb {
                let val = *v - rgb_mean;
                *v = val;
                rgb_norm2 += val * val;
            }
        }
        let rgb_norm = rgb_norm2.sqrt();
        if rgb_norm < 1e-3 {
            return None;
        }
        for v in &mut rgb {
            *v /= rgb_norm;
        }

        let (gray_scale, gray_q) = quantize_unit_vec(&gray);
        let (rgb_scale, rgb_q) = quantize_unit_vec(&rgb);
        Some(Self {
            gray_scale,
            rgb_scale,
            gray: gray_q,
            rgb: rgb_q,
        })
    }

    #[inline]
    fn score(&self, other: &FeatureVec) -> f32 {
        let mut dg: i64 = 0;
        for (&a, &b) in self.gray.iter().zip(&other.gray) {
            dg += (a as i64) * (b as i64);
        }
        let mut dr: i64 = 0;
        for (&a, &b) in self.rgb.iter().zip(&other.rgb) {
            dr += (a as i64) * (b as i64);
        }
        let fg = (dg as f32) * (self.gray_scale * other.gray_scale);
        let fr = (dr as f32) * (self.rgb_scale * other.rgb_scale);
        0.58 * fr + 0.42 * fg
    }
}

struct HeroTemplate {
    hero_id: u32,
    is_custom: bool,
    masked: FeatureVec,
    /// Only populated for custom user templates (`is_custom == true`), halving memory for ~630 stock templates.
    full: Option<FeatureVec>,
}

#[derive(Debug, Clone)]
pub struct MatchCandidate {
    pub hero_id: u32,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub enum MatchOutcome {
    Empty,
    /// Desaturated / semi-transparent ally pre-selection (hover) before locking in.
    Hovered {
        best_score: f32,
        best_id: Option<u32>,
    },
    Unknown {
        best_score: f32,
        best_id: Option<u32>,
    },
    Matched {
        hero_id: u32,
        score: f32,
        margin: f32,
        top: Vec<MatchCandidate>,
    },
}

#[derive(Default)]
pub struct PortraitMatcher {
    templates: Vec<HeroTemplate>,
}

impl PortraitMatcher {
    pub fn load_all() -> Self {
        let mut matcher = Self::default();
        matcher.reload();
        matcher
    }

    pub fn reload(&mut self) {
        self.templates.clear();
        let vpk_dir = AppConfig::vpk_templates_dir();
        let tpl_dir = AppConfig::templates_dir();
        let custom_dir = AppConfig::custom_templates_dir();
        let fp = compute_dirs_fingerprint(&[&vpk_dir, &tpl_dir, &custom_dir]);
        let cache_path = AppConfig::cache_dir().join("matcher_v2.bin");

        if let Some(loaded) = load_binary_cache(&cache_path, fp) {
            self.templates = loaded;
            return;
        }

        self.load_dir(&vpk_dir, false);
        self.load_dir(&tpl_dir, false);
        self.load_dir(&custom_dir, true);
        self.templates.shrink_to_fit();
        if !self.templates.is_empty() {
            save_binary_cache(&cache_path, fp, &self.templates);
        }
    }

    #[allow(dead_code)]
    pub fn template_vec_count(&self) -> usize {
        self.templates.len()
    }

    fn load_dir(&mut self, dir: &Path, is_custom: bool) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("png") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            // Supports both `32.png` and custom `32_1730000000.png`
            let id_str = stem.split('_').next().unwrap_or(stem);
            let Ok(hero_id) = id_str.parse::<u32>() else {
                continue;
            };
            let Ok(img) = image::open(&path) else {
                continue;
            };
            let rgba = img.to_rgba8();
            if is_custom {
                if let (Some(masked), Some(full)) = (
                    FeatureVec::from_image(&rgba, true),
                    FeatureVec::from_image(&rgba, false),
                ) {
                    self.templates.push(HeroTemplate {
                        hero_id,
                        is_custom: true,
                        masked,
                        full: Some(full),
                    });
                }
            } else {
                // Default/VPK portraits: only masked vectors are scored, normal + zoomed inset.
                if let Some(masked) = FeatureVec::from_image(&rgba, true) {
                    self.templates.push(HeroTemplate {
                        hero_id,
                        is_custom: false,
                        masked,
                        full: None,
                    });
                }
                let inset = crop_fraction(&rgba, 0.05, 0.04, 0, 0);
                if let Some(masked) = FeatureVec::from_image(&inset, true) {
                    self.templates.push(HeroTemplate {
                        hero_id,
                        is_custom: false,
                        masked,
                        full: None,
                    });
                }
            }
        }
    }

    /// Computes (mean_luma, std_luma, mean_sat) over the clutter-free portrait zone
    /// (excludes top player color strip, bottom rank medal text & Dota+ badge).
    pub fn portrait_zone_stats(crop: &RgbaImage) -> (f32, f32, f32) {
        let small = resize(crop, 24, 14, FilterType::Triangle);
        let mut n = 0.0f32;
        let mut sum_l = 0.0f32;
        let mut sum_l2 = 0.0f32;
        let mut sum_sat = 0.0f32;
        for (x, y, p) in small.enumerate_pixels() {
            let fx = x as f32 / 23.0;
            let fy = y as f32 / 13.0;
            if !((0.09..=0.68).contains(&fy) && (0.08..=0.90).contains(&fx)) {
                continue;
            }
            if fx >= 0.72 && fy >= 0.45 {
                continue;
            }
            let r = p[0] as f32 / 255.0;
            let g = p[1] as f32 / 255.0;
            let b = p[2] as f32 / 255.0;
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let sat = if mx > 0.01 { (mx - mn) / mx } else { 0.0 };
            n += 1.0;
            sum_l += l;
            sum_l2 += l * l;
            sum_sat += sat;
        }
        if n < 1.0 {
            return (0.0, 0.0, 0.0);
        }
        let mean_l = sum_l / n;
        let std_l = (sum_l2 / n - mean_l * mean_l).max(0.0).sqrt();
        (mean_l, std_l, sum_sat / n)
    }

    /// Checks side strips of the upper portrait zone to detect empty Dota 2 rank-flag cards
    /// (uniform dark charcoal background on left & right even when a bright flag "55" sits in the center).
    fn is_empty_rank_flag_card(crop: &RgbaImage) -> bool {
        let small = resize(crop, 24, 14, FilterType::Triangle);
        let mut n = 0.0f32;
        let mut sum_l = 0.0f32;
        let mut sum_l2 = 0.0f32;
        let mut sum_sat = 0.0f32;
        for (x, y, p) in small.enumerate_pixels() {
            let fx = x as f32 / 23.0;
            let fy = y as f32 / 13.0;
            let in_side = (0.12..=0.28).contains(&fx) || (0.72..=0.88).contains(&fx);
            if !in_side || !(0.12..=0.58).contains(&fy) {
                continue;
            }
            let r = p[0] as f32 / 255.0;
            let g = p[1] as f32 / 255.0;
            let b = p[2] as f32 / 255.0;
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let sat = if mx > 0.01 { (mx - mn) / mx } else { 0.0 };
            n += 1.0;
            sum_l += l;
            sum_l2 += l * l;
            sum_sat += sat;
        }
        if n < 1.0 {
            return true;
        }
        let mean_l = sum_l / n;
        let std_l = (sum_l2 / n - mean_l * mean_l).max(0.0).sqrt();
        let mean_sat = sum_sat / n;
        mean_l < 0.28 && std_l < 0.08 && mean_sat < 0.35
    }

    /// Checks whether a captured slot is likely blank/dark/uniform (unpicked slot with/without flag).
    #[allow(dead_code)]
    pub fn is_empty_or_flat(crop: &RgbaImage) -> bool {
        let (mean_l, std_l, mean_sat) = Self::portrait_zone_stats(crop);
        (std_l < 0.085 && mean_sat < 0.20)
            || mean_l < 0.055
            || std_l < 0.045
            || Self::is_empty_rank_flag_card(crop)
    }

    /// Undoes the subtle ~8.4° parallelogram slant on Dota 2's draft top-bar cards.
    /// `slant_dir`: +1.0 for Radiant (tilts `\`), -1.0 for Dire (tilts `/`).
    fn rectify_slant(img: &RgbaImage, slant_dir: f32) -> RgbaImage {
        if slant_dir.abs() < 1e-3 || img.height() < 8 || img.width() < 8 {
            return img.clone();
        }
        let w = img.width() as i32;
        let h = img.height() as i32;
        let shear = 0.147 * slant_dir;
        let mut out = RgbaImage::from_pixel(img.width(), img.height(), Rgba([0, 0, 0, 255]));
        for y in 0..h {
            // Shift relative to vertical center so the middle stays anchored.
            let dx = ((y as f32 - h as f32 * 0.5) * shear).round() as i32;
            for x in 0..w {
                let sx = (x + dx).clamp(0, w - 1);
                out.put_pixel(x as u32, y as u32, *img.get_pixel(sx as u32, y as u32));
            }
        }
        out
    }

    pub fn match_slot(
        &self,
        raw_crop: &RgbaImage,
        inner_crop_ratio: f32,
        threshold: f32,
        margin_req: f32,
    ) -> MatchOutcome {
        self.match_slot_sided(raw_crop, 0.0, inner_crop_ratio, threshold, margin_req)
    }

    pub fn match_slot_sided(
        &self,
        raw_crop: &RgbaImage,
        slant_dir: f32,
        inner_crop_ratio: f32,
        threshold: f32,
        margin_req: f32,
    ) -> MatchOutcome {
        self.match_slot_internal(
            raw_crop,
            slant_dir,
            inner_crop_ratio,
            threshold,
            margin_req,
            false,
        )
    }

    /// Specialized matcher for Dota 2 in-game top-bar portraits (`dota_hud_top_bar`):
    /// - Inner portrait artwork is straight (`slant_dir = 0.0`, Valve counter-skews `.TopBarHeroImage`).
    /// - Evaluates both raw and top-color-bar-trimmed crops in Stage 1 so legacy `y=0.0` configs
    ///   and exact `y=0.0046` crops both score cleanly.
    /// - Disables Draft-screen empty-rank-flag rejection so dark heroes (Bane, PA, Shadow Demon)
    ///   are never dropped as `Empty`.
    pub fn match_ingame_topbar_slot(
        &self,
        raw_crop: &RgbaImage,
        inner_crop_ratio: f32,
        threshold: f32,
        margin_req: f32,
    ) -> MatchOutcome {
        self.match_slot_internal(raw_crop, 0.0, inner_crop_ratio, threshold, margin_req, true)
    }

    fn match_slot_internal(
        &self,
        raw_crop: &RgbaImage,
        slant_dir: f32,
        inner_crop_ratio: f32,
        threshold: f32,
        margin_req: f32,
        is_ingame_topbar: bool,
    ) -> MatchOutcome {
        if self.templates.is_empty() {
            return MatchOutcome::Empty;
        }
        let (mean_l, std_l, mean_sat) = Self::portrait_zone_stats(raw_crop);
        if mean_l < 0.055 || std_l < 0.045 {
            return MatchOutcome::Empty;
        }
        let looks_like_empty_card = !is_ingame_topbar && Self::is_empty_rank_flag_card(raw_crop);

        // Hovered (pre-selected) ally portrait is dimmed/low-contrast (std ~0.06 vs locked >=0.11).
        let is_low_contrast_hover =
            !is_ingame_topbar && std_l < 0.085 && mean_l >= 0.16 && mean_sat < 0.35;

        let rectified = Self::rectify_slant(raw_crop, slant_dir);
        let Some(base_masked) = FeatureVec::from_image(&rectified, true) else {
            return MatchOutcome::Empty;
        };
        let mut stage1_feats: Vec<FeatureVec> = Vec::with_capacity(4);
        stage1_feats.push(base_masked);
        if slant_dir.abs() > 1e-3 {
            if let Some(raw_f) = FeatureVec::from_image(raw_crop, true) {
                stage1_feats.push(raw_f);
            }
        }
        if is_ingame_topbar {
            // Absorb top player color bar (~12% on y=0.0 configs) and slanted outer bevel corners
            // right inside Stage 1 so the true hero never falls out of Stage-1 Top-10!
            let trim_top = crop_rect_rel(raw_crop, 0.06, 0.12, 0.88, 0.86);
            if let Some(f) = FeatureVec::from_image(&trim_top, true) {
                stage1_feats.push(f);
            }
            let trim_sides = crop_rect_rel(raw_crop, 0.07, 0.04, 0.86, 0.92);
            if let Some(f) = FeatureVec::from_image(&trim_sides, true) {
                stage1_feats.push(f);
            }
        }
        let has_custom = self.templates.iter().any(|t| t.is_custom);
        let base_full = if has_custom {
            FeatureVec::from_image(&rectified, false)
        } else {
            None
        };

        // Stage 1: coarse score per distinct hero_id using clutter-masked ZNCC (plus raw if custom).
        let mut best_by_hero: HashMap<u32, f32> = HashMap::with_capacity(140);
        for tpl in &self.templates {
            let mut s = f32::NEG_INFINITY;
            for sf in &stage1_feats {
                let v = tpl.masked.score(sf);
                if v > s {
                    s = v;
                }
            }
            if tpl.is_custom {
                if let (Some(bf), Some(tf)) = (&base_full, &tpl.full) {
                    s = s.max(tf.score(bf)) + 0.06;
                } else {
                    s += 0.06;
                }
            }
            let entry = best_by_hero.entry(tpl.hero_id).or_insert(f32::NEG_INFINITY);
            if s > *entry {
                *entry = s;
            }
        }

        let mut ranked: Vec<(u32, f32)> = best_by_hero.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(if is_ingame_topbar { 14 } else { 10 });

        if ranked.is_empty() {
            return MatchOutcome::Empty;
        }

        // Stage 2: fine shift/scale refinement on top candidate heroes.
        // Generous vertical shift absorbs fullscreen vs windowed/taskbar top-bar offsets (±4-6px).
        let mut fine_feats: Vec<FeatureVec> = Vec::with_capacity(24);
        for dy in [-4i32, -2, 0, 2, 4] {
            for dx in [-3i32, 0, 3] {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let shifted = crop_fraction(&rectified, inner_crop_ratio.min(0.03), 0.0, dx, dy);
                if let Some(f) = FeatureVec::from_image(&shifted, true) {
                    fine_feats.push(f);
                }
            }
        }
        // Also test slightly tighter/wider vertical crops for differing HUD aspect padding.
        let shifted_down = crop_rect_rel(&rectified, 0.02, 0.08, 0.96, 0.92);
        if let Some(f) = FeatureVec::from_image(&shifted_down, true) {
            fine_feats.push(f);
        }
        let shifted_up = crop_rect_rel(&rectified, 0.02, 0.0, 0.96, 0.92);
        if let Some(f) = FeatureVec::from_image(&shifted_up, true) {
            fine_feats.push(f);
        }
        if is_ingame_topbar {
            for (rx, ry, rw, rh) in [
                (0.08, 0.14, 0.84, 0.84),
                (0.04, 0.14, 0.92, 0.84),
                (0.10, 0.10, 0.80, 0.86),
                (0.08, 0.0, 0.84, 0.92),
            ] {
                let sub = crop_rect_rel(raw_crop, rx, ry, rw, rh);
                if let Some(f) = FeatureVec::from_image(&sub, true) {
                    fine_feats.push(f);
                }
            }
        }
        // Also test un-rectified crop in case user calibrated tightly without slant
        if slant_dir.abs() > 1e-3 {
            if let Some(f) = FeatureVec::from_image(raw_crop, true) {
                fine_feats.push(f);
            }
        }

        let top_ids: Vec<u32> = ranked.iter().map(|(id, _)| *id).collect();
        let mut refined_by_hero: HashMap<u32, f32> = ranked.into_iter().collect();

        for tpl in &self.templates {
            if !top_ids.contains(&tpl.hero_id) {
                continue;
            }
            let bonus = if tpl.is_custom { 0.06 } else { 0.0 };
            for ff in &fine_feats {
                let s = tpl.masked.score(ff) + bonus;
                if let Some(cur) = refined_by_hero.get_mut(&tpl.hero_id) {
                    if s > *cur {
                        *cur = s;
                    }
                }
            }
        }

        let mut top: Vec<MatchCandidate> = refined_by_hero
            .into_iter()
            .map(|(hero_id, score)| MatchCandidate { hero_id, score })
            .collect();
        top.sort_by(|a, b| b.score.total_cmp(&a.score));
        top.truncate(5);

        let best = &top[0];
        let second_score = top.get(1).map(|c| c.score).unwrap_or(0.0);
        let margin = best.score - second_score;

        if is_low_contrast_hover {
            // Do not lock hovered ally picks into STRATZ.
            if best.score >= 0.30 {
                return MatchOutcome::Hovered {
                    best_score: best.score.clamp(0.0, 1.0),
                    best_id: Some(best.hero_id),
                };
            }
            return MatchOutcome::Empty;
        }

        // Reject empty rank-flag cards on the Draft screen (never active on in-game topbar where
        // all 5 slots hold heroes and dark portraits like Bane/PA have low mean luminance).
        if !is_ingame_topbar
            && (looks_like_empty_card || (mean_l < 0.24 && std_l < 0.12))
            && !(best.score >= 0.60 && margin >= 0.12)
        {
            return MatchOutcome::Empty;
        }

        let accepted =
            best.score >= threshold && (margin >= margin_req || best.score >= threshold + 0.14);

        if accepted {
            MatchOutcome::Matched {
                hero_id: best.hero_id,
                score: best.score.clamp(0.0, 1.0),
                margin,
                top,
            }
        } else {
            MatchOutcome::Unknown {
                best_score: best.score,
                best_id: Some(best.hero_id),
            }
        }
    }

    /// Jointly resolves all 10 top-bar slots enforcing global hero uniqueness and ban exclusion.
    /// Returns `(hero_ids, confidences)` where higher-confidence slots claim heroes first so two
    /// slots can never duplicate the same hero and banned heroes cannot falsely match noisy slots.
    pub fn resolve_10_slots(
        outcomes: &[MatchOutcome; 10],
        banned: &HashSet<u32>,
        threshold: f32,
        margin_req: f32,
    ) -> ([Option<u32>; 10], [f32; 10]) {
        let mut order: Vec<(usize, f32)> = Vec::with_capacity(10);
        for (i, o) in outcomes.iter().enumerate() {
            if let MatchOutcome::Matched { score, margin, .. } = o {
                order.push((i, score + 0.5 * margin));
            }
        }
        order.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut chosen = [None; 10];
        let mut confs = [0.0f32; 10];
        let mut used: HashSet<u32> = HashSet::with_capacity(10);

        for (slot_idx, _) in order {
            let MatchOutcome::Matched { top, .. } = &outcomes[slot_idx] else {
                continue;
            };
            // Find the best valid candidate that isn't already claimed by a higher-confidence slot
            // and isn't confirmed banned (unless match score is overwhelmingly high >= 0.86).
            let mut pick: Option<(u32, f32)> = None;
            for (ci, cand) in top.iter().enumerate() {
                if used.contains(&cand.hero_id) {
                    continue;
                }
                if banned.contains(&cand.hero_id) && cand.score < 0.86 {
                    continue;
                }
                let next_score = top
                    .iter()
                    .skip(ci + 1)
                    .find(|n| {
                        !used.contains(&n.hero_id)
                            && (!banned.contains(&n.hero_id) || n.score >= 0.86)
                    })
                    .map(|n| n.score)
                    .unwrap_or(0.0);
                let eff_margin = cand.score - next_score;
                if cand.score >= threshold
                    && (eff_margin >= margin_req || cand.score >= threshold + 0.14)
                {
                    pick = Some((cand.hero_id, cand.score));
                }
                break;
            }
            if let Some((hid, sc)) = pick {
                chosen[slot_idx] = Some(hid);
                confs[slot_idx] = sc;
                used.insert(hid);
            }
        }
        (chosen, confs)
    }
}

fn compute_dirs_fingerprint(dirs: &[&Path]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut count: u64 = 0;
    for dir in dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let mut items: Vec<(String, u64, u64)> = Vec::new();
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("png") {
                continue;
            }
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let (len, mt) = ent
                .metadata()
                .map(|m| {
                    let t = m
                        .modified()
                        .ok()
                        .and_then(|x| x.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    (m.len(), t)
                })
                .unwrap_or((0, 0));
            items.push((name, len, mt));
        }
        items.sort_unstable();
        for (name, len, mt) in items {
            count += 1;
            for b in name.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= len.wrapping_mul(0x9e3779b97f4a7c15) ^ mt;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h ^ (count << 32) ^ (active_mask_pixels().len() as u64)
}

fn write_fv(buf: &mut Vec<u8>, fv: &FeatureVec) {
    buf.extend_from_slice(&fv.gray_scale.to_le_bytes());
    buf.extend_from_slice(&fv.rgb_scale.to_le_bytes());
    buf.extend_from_slice(&(fv.gray.len() as u32).to_le_bytes());
    for &v in &fv.gray {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &fv.rgb {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_fv(bytes: &[u8], pos: &mut usize) -> Option<FeatureVec> {
    if *pos + 12 > bytes.len() {
        return None;
    }
    let gray_scale = f32::from_le_bytes(bytes[*pos..*pos + 4].try_into().ok()?);
    let rgb_scale = f32::from_le_bytes(bytes[*pos + 4..*pos + 8].try_into().ok()?);
    let gl = u32::from_le_bytes(bytes[*pos + 8..*pos + 12].try_into().ok()?) as usize;
    *pos += 12;
    let need = (gl + gl * 3) * 2;
    if gl == 0 || gl > NPIX || *pos + need > bytes.len() {
        return None;
    }
    let mut gray = Vec::with_capacity(gl);
    for _ in 0..gl {
        gray.push(i16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]));
        *pos += 2;
    }
    let mut rgb = Vec::with_capacity(gl * 3);
    for _ in 0..(gl * 3) {
        rgb.push(i16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]));
        *pos += 2;
    }
    Some(FeatureVec {
        gray_scale,
        rgb_scale,
        gray,
        rgb,
    })
}

fn save_binary_cache(path: &Path, fp: u64, templates: &[HeroTemplate]) {
    let est = 24 + templates.len() * (16 + active_mask_pixels().len() * 8);
    let mut buf = Vec::with_capacity(est);
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&fp.to_le_bytes());
    buf.extend_from_slice(&(templates.len() as u32).to_le_bytes());
    for t in templates {
        buf.extend_from_slice(&t.hero_id.to_le_bytes());
        let flags = (if t.is_custom { 1u8 } else { 0 }) | (if t.full.is_some() { 2u8 } else { 0 });
        buf.push(flags);
        write_fv(&mut buf, &t.masked);
        if let Some(full) = &t.full {
            write_fv(&mut buf, full);
        }
    }
    let _ = storage::atomic_write(path, &buf);
}

fn load_binary_cache(path: &Path, expected_fp: u64) -> Option<Vec<HeroTemplate>> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 20 || &bytes[0..8] != CACHE_MAGIC {
        return None;
    }
    let fp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    if fp != expected_fp {
        return None;
    }
    let count = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let mut pos = 20usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 5 > bytes.len() {
            return None;
        }
        let hero_id = u32::from_le_bytes(bytes[pos..pos + 4].try_into().ok()?);
        let flags = bytes[pos + 4];
        pos += 5;
        let is_custom = (flags & 1) != 0;
        let has_full = (flags & 2) != 0;
        let masked = read_fv(&bytes, &mut pos)?;
        let full = if has_full {
            Some(read_fv(&bytes, &mut pos)?)
        } else {
            None
        };
        out.push(HeroTemplate {
            hero_id,
            is_custom,
            masked,
            full,
        });
    }
    Some(out)
}

fn crop_fraction(img: &RgbaImage, fx: f32, fy: f32, dx: i32, dy: i32) -> RgbaImage {
    let w = img.width() as i32;
    let h = img.height() as i32;
    if w < 8 || h < 8 {
        return img.clone();
    }
    let mx = (w as f32 * fx.clamp(0.0, 0.25)).round() as i32;
    let my = (h as f32 * fy.clamp(0.0, 0.25)).round() as i32;
    let x0 = (mx + dx).clamp(0, w - 4);
    let y0 = (my + dy).clamp(0, h - 4);
    let x1 = (w - mx + dx).clamp(x0 + 4, w);
    let y1 = (h - my + dy).clamp(y0 + 4, h);
    crop_imm(
        img,
        x0 as u32,
        y0 as u32,
        (x1 - x0) as u32,
        (y1 - y0) as u32,
    )
    .to_image()
}

fn crop_rect_rel(img: &RgbaImage, rx: f32, ry: f32, rw: f32, rh: f32) -> RgbaImage {
    let w = img.width() as f32;
    let h = img.height() as f32;
    let x = (rx * w).round().max(0.0) as u32;
    let y = (ry * h).round().max(0.0) as u32;
    let cw = ((rw * w).round() as u32)
        .max(4)
        .min(img.width().saturating_sub(x));
    let ch = ((rh * h).round() as u32)
        .max(4)
        .min(img.height().saturating_sub(y));
    crop_imm(img, x, y, cw, ch).to_image()
}

/// Debounces noisy frame-by-frame detections across the 10 draft slots with high-confidence
/// temporal locking so once a hero locks cleanly, brief glow/tooltip frames never flicker it out.
pub struct SlotDebouncer {
    committed: [Option<u32>; 10],
    committed_conf: [f32; 10],
    pending: [Option<u32>; 10],
    streak: [u8; 10],
}

impl Default for SlotDebouncer {
    fn default() -> Self {
        Self {
            committed: [None; 10],
            committed_conf: [0.0; 10],
            pending: [None; 10],
            streak: [0; 10],
        }
    }
}

impl SlotDebouncer {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Updates all 10 slots with observed detections. Returns `true` if committed state changed.
    #[allow(dead_code)]
    pub fn update(&mut self, observed: &[Option<u32>; 10], required_frames: u8) -> bool {
        let default_confs = [0.65f32; 10];
        self.update_with_conf(observed, &default_confs, required_frames, false)
    }

    /// Updates all 10 slots with per-slot match confidence. High-confidence locked heroes
    /// resist transient drop/flicker unless replaced cleanly or explicitly reset.
    pub fn update_with_conf(
        &mut self,
        observed: &[Option<u32>; 10],
        confs: &[f32; 10],
        required_frames: u8,
        force_replace: bool,
    ) -> bool {
        let base_req = required_frames.max(1);
        let mut changed = false;
        for i in 0..10 {
            let obs = observed[i];
            if obs == self.committed[i] {
                self.pending[i] = obs;
                self.streak[i] = 0;
                if obs.is_some() && confs[i] > self.committed_conf[i] {
                    self.committed_conf[i] = confs[i];
                }
                continue;
            }
            if obs == self.pending[i] {
                self.streak[i] = self.streak[i].saturating_add(1);
            } else {
                self.pending[i] = obs;
                self.streak[i] = 1;
            }

            // High-confidence locked hero protection:
            // - Transient `None` requires 4 consecutive frames to clear (prevents animation flicker).
            // - Overwriting a high-confidence hero with another hero requires either >=2 frames
            //   with strong confidence (>=0.70, e.g. Strategy Time Hero Swap) or force_replace.
            let is_strong_lock = self.committed[i].is_some() && self.committed_conf[i] >= 0.72;
            let req = if force_replace {
                1
            } else if is_strong_lock && obs.is_none() {
                4u8.max(base_req)
            } else if is_strong_lock && obs.is_some() {
                if confs[i] >= 0.70 {
                    2u8.max(base_req)
                } else {
                    4u8.max(base_req)
                }
            } else if obs.is_some() && confs[i] >= 0.86 {
                // Ultra-high confidence VPK match (0.86+) locks in cleanly without extra delay
                base_req.min(2)
            } else {
                base_req
            };

            if self.streak[i] >= req {
                self.committed[i] = obs;
                self.committed_conf[i] = if obs.is_some() { confs[i] } else { 0.0 };
                self.streak[i] = 0;
                changed = true;
            }
        }
        changed
    }

    pub fn committed(&self) -> &[Option<u32>; 10] {
        &self.committed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_dark_slot_detected() {
        let blank = RgbaImage::from_pixel(64, 36, image::Rgba([18, 20, 22, 255]));
        assert!(PortraitMatcher::is_empty_or_flat(&blank));
    }

    #[test]
    fn debouncer_requires_consecutive_frames() {
        let mut d = SlotDebouncer::default();
        let mut obs = [None; 10];
        obs[0] = Some(32);
        assert!(!d.update(&obs, 2));
        assert_eq!(d.committed()[0], None);
        assert!(d.update(&obs, 2));
        assert_eq!(d.committed()[0], Some(32));
    }
}
