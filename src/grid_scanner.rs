//! Automatic Dota 2 Hero Selection Grid Scanner (7.42a):
//! Detects banned (red-slashed `.Banned`) AND grayed-out (`.Unavailable` / `.AlreadyPicked`)
//! hero cards in Dota 2's hero grid during `DraftPhase::Picking`, working on BOTH Dota 2's
//! default 4-attribute layout (Simplified Chinese UTF-8 & English alphabetical) AND custom
//! layouts (`hero_grid_config.json`) with zero manual setup.
//!
//! Architecture:
//! - Multi-scale coarse-to-fine layout locking:
//!   1. Exact `7.42a` VPK Panorama anchors (`#MainHeroPickScreenContents` + `#HeroGrid` = `ox=126, oy=112`)
//!   2. Zero-allocation `6x8` coarse template pyramid (tolerant to ±5px shift, ~16x faster than 24x32)
//!   3. `24x32` fine refinement + per-category independent micro-snap (`±8px`) + bright-card self-healing
//! - Dual visual state classification calibrated to `7.42a` `hero_grid_new.vcss_c`:
//!   - `.HeroCard.Banned` (`brightness: 0.3; saturation: 0.2; wash-color: #ff4444aa` + red slash)
//!   - `.HeroCard.AlreadyPicked / .Unavailable` (`brightness: 0.2; wash-color: #7ABCCEaa; opacity: 0.5`)
//!     verified with brightness-invariant grayscale ZNCC to reject hover tooltips/popups.

use crate::config::{AppConfig, NormRect};
use crate::heroes::HeroDb;
use crate::storage;
use crate::vpk::{self, CustomHeroGridCategory, CustomHeroGridConfig};
use image::imageops::{resize, FilterType};
use image::RgbaImage;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

const SW: u32 = 24;
const SH: u32 = 32;
const SNPIX: usize = (SW * SH) as usize;

const CW: u32 = 6;
const CH: u32 = 8;
const CNPIX: usize = (CW * CH) as usize;

const GRID_CACHE_MAGIC: &[u8; 8] = b"RGRD0003";

/// Reference 16:9 Panorama HeroGrid capture region covering `#HeroGrid` across 16:9, 16:10, and 4:3.
/// In 1920x1080 (`7.42a` `dota_hud_pregame.vcss_c`), `#HeroGrid` sits at `x=126..1330, y=112..790`;
/// this captures `x=19.2..1392, y=102.6..880.2` with full margin on all sides.
pub const GRID_CAPTURE_RECT: NormRect = NormRect::new(0.010, 0.095, 0.715, 0.720);

#[derive(Clone)]
struct CoarsePatch {
    gray_scale: f32,
    rgb_scale: f32,
    gray: [i16; CNPIX],
    rgb: [i16; CNPIX * 3],
}

impl CoarsePatch {
    /// Zero-allocation 6x8 box-averaged (2x2 taps per cell) sub-rectangle sampler.
    fn from_subrect(img: &RgbaImage, x0: u32, y0: u32, cw: u32, ch: u32) -> Option<Self> {
        let mut gray = [0.0f32; CNPIX];
        let mut rgb = [0.0f32; CNPIX * 3];
        let mut g_sum = 0.0f32;
        let mut rgb_sum = 0.0f32;

        let raw = img.as_raw();
        let stride = (img.width() as usize) * 4;
        let max_x = img.width().saturating_sub(1);
        let max_y = img.height().saturating_sub(1);
        let cwf = cw as f32;
        let chf = ch as f32;

        let mut idx = 0usize;
        for cy in 0..CH {
            let sy0 = (y0 + (((cy as f32 + 0.25) * chf) / CH as f32) as u32).min(max_y) as usize;
            let sy1 = (y0 + (((cy as f32 + 0.75) * chf) / CH as f32) as u32).min(max_y) as usize;
            let r0 = sy0 * stride;
            let r1 = sy1 * stride;
            for cx in 0..CW {
                let sx0 =
                    (x0 + (((cx as f32 + 0.25) * cwf) / CW as f32) as u32).min(max_x) as usize;
                let sx1 =
                    (x0 + (((cx as f32 + 0.75) * cwf) / CW as f32) as u32).min(max_x) as usize;
                let o00 = r0 + sx0 * 4;
                let o01 = r0 + sx1 * 4;
                let o10 = r1 + sx0 * 4;
                let o11 = r1 + sx1 * 4;

                let r =
                    (raw[o00] as f32 + raw[o01] as f32 + raw[o10] as f32 + raw[o11] as f32) * 0.25;
                let g = (raw[o00 + 1] as f32
                    + raw[o01 + 1] as f32
                    + raw[o10 + 1] as f32
                    + raw[o11 + 1] as f32)
                    * 0.25;
                let b = (raw[o00 + 2] as f32
                    + raw[o01 + 2] as f32
                    + raw[o10 + 2] as f32
                    + raw[o11 + 2] as f32)
                    * 0.25;
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                gray[idx] = l;
                rgb[idx * 3] = r;
                rgb[idx * 3 + 1] = g;
                rgb[idx * 3 + 2] = b;
                g_sum += l;
                rgb_sum += r + g + b;
                idx += 1;
            }
        }
        Self::finish(&mut gray, &mut rgb, g_sum, rgb_sum)
    }

    fn from_24x32_rgb_buf(raw_rgb: &[f32]) -> Option<Self> {
        let mut gray = [0.0f32; CNPIX];
        let mut rgb = [0.0f32; CNPIX * 3];
        let mut g_sum = 0.0f32;
        let mut rgb_sum = 0.0f32;
        let mut idx = 0usize;
        for cy in 0..CH as usize {
            for cx in 0..CW as usize {
                let mut rs = 0.0f32;
                let mut gs = 0.0f32;
                let mut bs = 0.0f32;
                for dy in 0..4usize {
                    let y = cy * 4 + dy;
                    for dx in 0..4usize {
                        let x = cx * 4 + dx;
                        let p = (y * SW as usize + x) * 3;
                        rs += raw_rgb[p];
                        gs += raw_rgb[p + 1];
                        bs += raw_rgb[p + 2];
                    }
                }
                let r = rs / 16.0;
                let g = gs / 16.0;
                let b = bs / 16.0;
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                gray[idx] = l;
                rgb[idx * 3] = r;
                rgb[idx * 3 + 1] = g;
                rgb[idx * 3 + 2] = b;
                g_sum += l;
                rgb_sum += r + g + b;
                idx += 1;
            }
        }
        Self::finish(&mut gray, &mut rgb, g_sum, rgb_sum)
    }

    fn finish(
        gray: &mut [f32; CNPIX],
        rgb: &mut [f32; CNPIX * 3],
        g_sum: f32,
        rgb_sum: f32,
    ) -> Option<Self> {
        let g_mean = g_sum / CNPIX as f32;
        let mut g_norm2 = 0.0f32;
        for v in gray.iter_mut() {
            *v -= g_mean;
            g_norm2 += *v * *v;
        }
        let g_norm = g_norm2.sqrt();
        if g_norm < 1e-3 {
            return None;
        }
        for v in gray.iter_mut() {
            *v /= g_norm;
        }

        let rgb_mean = rgb_sum / (CNPIX as f32 * 3.0);
        let mut rgb_norm2 = 0.0f32;
        for v in rgb.iter_mut() {
            *v -= rgb_mean;
            rgb_norm2 += *v * *v;
        }
        let rgb_norm = rgb_norm2.sqrt();
        if rgb_norm < 1e-3 {
            return None;
        }
        for v in rgb.iter_mut() {
            *v /= rgb_norm;
        }

        let (gray_scale, gray_q) = quantize_fixed::<CNPIX>(gray);
        let (rgb_scale, rgb_q) = quantize_fixed::<{ CNPIX * 3 }>(rgb);
        Some(Self {
            gray_scale,
            rgb_scale,
            gray: gray_q,
            rgb: rgb_q,
        })
    }

    #[inline]
    fn score(&self, other: &Self) -> f32 {
        let mut dg: i64 = 0;
        for i in 0..CNPIX {
            dg += (self.gray[i] as i64) * (other.gray[i] as i64);
        }
        let mut dr: i64 = 0;
        for i in 0..(CNPIX * 3) {
            dr += (self.rgb[i] as i64) * (other.rgb[i] as i64);
        }
        let fg = (dg as f32) * (self.gray_scale * other.gray_scale);
        let fr = (dr as f32) * (self.rgb_scale * other.rgb_scale);
        0.55 * fr + 0.45 * fg
    }
}

#[derive(Clone)]
struct SelTemplate {
    gray_scale: f32,
    rgb_scale: f32,
    gray: Vec<i16>,
    rgb: Vec<i16>,
    coarse: CoarsePatch,
    ref_l: f32,
    ref_sat: f32,
    ref_red_excess: f32,
}

fn quantize_sel_vec(src: &[f32]) -> (f32, Vec<i16>) {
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

fn quantize_fixed<const N: usize>(src: &[f32; N]) -> (f32, [i16; N]) {
    let max_abs = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if max_abs <= 1e-12 {
        return (0.0, [0i16; N]);
    }
    let scale = max_abs / 32767.0;
    let inv = 32767.0 / max_abs;
    let mut out = [0i16; N];
    for i in 0..N {
        out[i] = (src[i] * inv).round().clamp(-32767.0, 32767.0) as i16;
    }
    (scale, out)
}

impl SelTemplate {
    fn from_image(img: &RgbaImage) -> Option<Self> {
        let small = resize(img, SW, SH, FilterType::Triangle);
        Self::from_small_24x32(&small)
    }

    /// Zero-allocation direct sub-rectangle sampler onto 24x32 (eliminates thousands of temporary RgbaImages).
    fn from_subrect(img: &RgbaImage, x0: u32, y0: u32, cw: u32, ch: u32) -> Option<Self> {
        let mut gray = Vec::with_capacity(SNPIX);
        let mut rgb = Vec::with_capacity(SNPIX * 3);
        let mut g_sum = 0.0f32;
        let mut rgb_sum = 0.0f32;
        let mut sat_sum = 0.0f32;
        let mut red_ex_sum = 0.0f32;
        let mut n = 0.0f32;

        let raw = img.as_raw();
        let stride = (img.width() as usize) * 4;
        let max_x = img.width().saturating_sub(1);
        let max_y = img.height().saturating_sub(1);

        for y in 0..SH {
            let sy = (y0 + (((y as f32 + 0.5) * ch as f32) / SH as f32) as u32).min(max_y) as usize;
            let row_off = sy * stride;
            for x in 0..SW {
                let sx =
                    (x0 + (((x as f32 + 0.5) * cw as f32) / SW as f32) as u32).min(max_x) as usize;
                let off = row_off + sx * 4;
                let r = raw[off] as f32;
                let g = raw[off + 1] as f32;
                let b = raw[off + 2] as f32;
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                gray.push(l);
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
                g_sum += l;
                rgb_sum += r + g + b;

                if (2..SW - 2).contains(&x) && (2..SH - 2).contains(&y) {
                    let rn = r / 255.0;
                    let gn = g / 255.0;
                    let bn = b / 255.0;
                    let mx = rn.max(gn).max(bn);
                    let mn = rn.min(gn).min(bn);
                    let sat = if mx > 0.01 { (mx - mn) / mx } else { 0.0 };
                    sat_sum += sat;
                    red_ex_sum += (rn - gn.max(bn)).max(0.0);
                    n += 1.0;
                }
            }
        }
        Self::finish_from_bufs(gray, rgb, g_sum, rgb_sum, sat_sum, red_ex_sum, n)
    }

    fn from_small_24x32(small: &RgbaImage) -> Option<Self> {
        let mut gray = Vec::with_capacity(SNPIX);
        let mut rgb = Vec::with_capacity(SNPIX * 3);
        let mut g_sum = 0.0f32;
        let mut rgb_sum = 0.0f32;
        let mut sat_sum = 0.0f32;
        let mut red_ex_sum = 0.0f32;
        let mut n = 0.0f32;

        for (x, y, p) in small.enumerate_pixels() {
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            gray.push(l);
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
            g_sum += l;
            rgb_sum += r + g + b;

            if (2..SW - 2).contains(&x) && (2..SH - 2).contains(&y) {
                let rn = r / 255.0;
                let gn = g / 255.0;
                let bn = b / 255.0;
                let mx = rn.max(gn).max(bn);
                let mn = rn.min(gn).min(bn);
                let sat = if mx > 0.01 { (mx - mn) / mx } else { 0.0 };
                sat_sum += sat;
                red_ex_sum += (rn - gn.max(bn)).max(0.0);
                n += 1.0;
            }
        }
        Self::finish_from_bufs(gray, rgb, g_sum, rgb_sum, sat_sum, red_ex_sum, n)
    }

    fn finish_from_bufs(
        mut gray: Vec<f32>,
        mut rgb: Vec<f32>,
        g_sum: f32,
        rgb_sum: f32,
        sat_sum: f32,
        red_ex_sum: f32,
        n: f32,
    ) -> Option<Self> {
        // Compute 6x8 coarse patch BEFORE zero-meaning/normalizing `rgb`.
        let coarse = CoarsePatch::from_24x32_rgb_buf(&rgb)?;

        let g_mean = g_sum / SNPIX as f32;
        let mut g_norm2 = 0.0f32;
        for v in &mut gray {
            *v -= g_mean;
            g_norm2 += *v * *v;
        }
        let g_norm = g_norm2.sqrt();
        if g_norm < 1e-3 {
            return None;
        }
        for v in &mut gray {
            *v /= g_norm;
        }

        let rgb_mean = rgb_sum / (SNPIX as f32 * 3.0);
        let mut rgb_norm2 = 0.0f32;
        for v in &mut rgb {
            *v -= rgb_mean;
            rgb_norm2 += *v * *v;
        }
        let rgb_norm = rgb_norm2.sqrt();
        if rgb_norm < 1e-3 {
            return None;
        }
        for v in &mut rgb {
            *v /= rgb_norm;
        }

        let (gray_scale, gray_q) = quantize_sel_vec(&gray);
        let (rgb_scale, rgb_q) = quantize_sel_vec(&rgb);
        Some(Self {
            gray_scale,
            rgb_scale,
            gray: gray_q,
            rgb: rgb_q,
            coarse,
            ref_l: (g_mean / 255.0).clamp(0.05, 0.95),
            ref_sat: if n > 0.0 { sat_sum / n } else { 0.4 },
            ref_red_excess: if n > 0.0 { red_ex_sum / n } else { 0.05 },
        })
    }

    #[inline]
    fn score_rgb_gray(&self, other: &SelTemplate) -> f32 {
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
        0.55 * fr + 0.45 * fg
    }

    /// Grayscale-only ZNCC: invariant to linear brightness scaling and single-color washes
    /// (`#7ABCCEaa` / `brightness: 0.2`), while strongly rejecting non-portrait overlays/tooltips.
    #[inline]
    fn score_gray_only(&self, other: &SelTemplate) -> f32 {
        let mut dg: i64 = 0;
        for (&a, &b) in self.gray.iter().zip(&other.gray) {
            dg += (a as i64) * (b as i64);
        }
        (dg as f32) * (self.gray_scale * other.gray_scale)
    }

    #[inline]
    fn score_coarse(&self, patch: &CoarsePatch) -> f32 {
        self.coarse.score(patch)
    }
}

#[derive(Debug, Clone)]
pub struct GridCardBox {
    pub hero_id: u32,
    pub cat_idx: usize,
    /// Coordinates in 1920x1080 Panorama reference space (converted to normalized screen coords via /1920, /1080)
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone)]
struct CandidateLayout {
    name: String,
    /// Relative card boxes inside `#GridCategories` (0,0 = top-left of `#GridCategories` in 1920x1080 px)
    cards: Vec<GridCardBox>,
}

#[derive(Debug, Clone)]
struct LockedLayout {
    name: String,
    /// hero_id -> one or more screen-normalized NormRects (handles custom grids with duplicate favorites)
    hero_rects: HashMap<u32, Vec<NormRect>>,
    /// Small subset of bright landmarks for fast per-tick layout validity verification
    verify_sample: Vec<(u32, NormRect)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CardVisualState {
    Available,
    BannedRed,
    GrayedOut,
}

#[derive(Debug, Clone, Default)]
pub struct GridScanOutput {
    pub layout_name: Option<String>,
    /// Heroes confirmed red-banned OR grayed-out (excluding currently picked top-bar heroes)
    pub banned_heroes: Vec<u32>,
    /// Grayed-out non-red heroes NOT in top-bar picks (can recover an Unknown top-bar pick)
    pub unexplained_gray_heroes: Vec<u32>,
    /// True if >28 cards were dimmed at once (Dota 2 search/filter active -> frame skipped)
    #[allow(dead_code)]
    pub search_filter_active: bool,
    #[allow(dead_code)]
    pub total_gray_or_banned: usize,
    /// Raw count of red-banned cards seen on this frame (for diagnostics).
    pub red_banned_count: usize,
}

pub struct HeroGridScanner {
    templates: HashMap<u32, Vec<SelTemplate>>,
    candidates: Vec<CandidateLayout>,
    locked: Option<LockedLayout>,
    /// Consecutive frame counter per hero_id for red-ban confirmation (2 frames = ~0.9s)
    red_ban_streak: HashMap<u32, u8>,
    /// Consecutive frame counter per hero_id for non-red grayed-out confirmation (3 frames = ~1.35s)
    gray_ban_streak: HashMap<u32, u8>,
    /// Consecutive frame counter per hero_id seen brightly available (auto-heals false/transient bans)
    avail_streak: HashMap<u32, u8>,
    confirmed_bans: HashSet<u32>,
    miss_lock_frames: u8,
}

impl HeroGridScanner {
    pub fn load(hero_db: &HeroDb) -> Self {
        let mut scanner = Self {
            templates: HashMap::new(),
            candidates: Vec::new(),
            locked: None,
            red_ban_streak: HashMap::new(),
            gray_ban_streak: HashMap::new(),
            avail_streak: HashMap::new(),
            confirmed_bans: HashSet::new(),
            miss_lock_frames: 0,
        };
        scanner.reload(hero_db);
        scanner
    }

    pub fn reload(&mut self, hero_db: &HeroDb) {
        self.templates.clear();
        let sel_dir = AppConfig::selection_templates_dir();
        let fp = compute_sel_dir_fingerprint(&sel_dir);
        let cache_path = AppConfig::cache_dir().join("grid_v3.bin");

        if let Some(loaded) = load_grid_binary_cache(&cache_path, fp) {
            self.templates = loaded;
        } else {
            let paths = vpk::load_selection_template_paths();
            for (hero_id, plist) in paths {
                let mut vec = Vec::new();
                for p in plist {
                    if let Ok(img) = image::open(&p) {
                        if let Some(t) = SelTemplate::from_image(&img.to_rgba8()) {
                            vec.push(t);
                        }
                    }
                }
                if !vec.is_empty() {
                    self.templates.insert(hero_id, vec);
                }
            }
            if !self.templates.is_empty() {
                save_grid_binary_cache(&cache_path, fp, &self.templates);
            }
        }
        self.candidates = build_candidate_layouts(hero_db);
        self.locked = None;
        self.miss_lock_frames = 0;
    }

    pub fn reset_draft(&mut self) {
        self.red_ban_streak.clear();
        self.gray_ban_streak.clear();
        self.avail_streak.clear();
        self.confirmed_bans.clear();
        self.locked = None;
        self.miss_lock_frames = 0;
    }

    pub fn has_templates(&self) -> bool {
        self.templates.len() >= 80
    }

    pub fn confirmed_bans_sorted(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.confirmed_bans.iter().copied().collect();
        v.sort_unstable();
        v
    }

    /// Scans a captured image of `GRID_CAPTURE_RECT` during `DraftPhase::Picking`.
    /// `picked_heroes`: heroes already matched in the 10-slot top bar (never marked as banned).
    /// `unknown_topbar_slots`: count of top-bar slots with a portrait that failed matching.
    pub fn scan_grid_crop(
        &mut self,
        grid_crop: &RgbaImage,
        crop_rect: NormRect,
        picked_heroes: &HashSet<u32>,
        unknown_topbar_slots: usize,
    ) -> GridScanOutput {
        if self.templates.len() < 80 || self.candidates.is_empty() {
            return GridScanOutput::default();
        }

        // Step 1: Discover and lock the active layout if not yet locked (or verify existing lock).
        if let Some(ref lock) = self.locked {
            if !self.verify_locked_layout(grid_crop, crop_rect, lock) {
                self.miss_lock_frames = self.miss_lock_frames.saturating_add(1);
                if self.miss_lock_frames >= 3 {
                    self.locked = None;
                    self.miss_lock_frames = 0;
                }
            } else {
                self.miss_lock_frames = 0;
            }
        }

        if self.locked.is_none() {
            if let Some(found) = self.discover_layout(grid_crop, crop_rect) {
                self.locked = Some(found);
                self.miss_lock_frames = 0;
            } else {
                return GridScanOutput {
                    banned_heroes: self.confirmed_bans_sorted(),
                    ..Default::default()
                };
            }
        }

        let Some(ref lock) = self.locked else {
            return GridScanOutput::default();
        };

        // Step 2: Measure pixel stats of every mapped hero card.
        struct HeroObs {
            hero_id: u32,
            best_bounds: (u32, u32, u32, u32),
            mean_l: f32,
            mean_sat: f32,
            red_excess: f32,
            red_frac: f32,
            l_ratio: f32,
        }

        let mut all_obs: Vec<HeroObs> = Vec::with_capacity(lock.hero_rects.len());
        let mut l_ratios: Vec<f32> = Vec::with_capacity(lock.hero_rects.len());

        for (&hero_id, rects) in &lock.hero_rects {
            let Some(tpls) = self.templates.get(&hero_id) else {
                continue;
            };
            let ref_tpl = &tpls[0];

            // If hero appears in multiple categories (e.g. Favorites + Agility), use the brightest/clearest copy
            // to avoid false positives from hover tooltips covering one copy, while still seeing red bans.
            let mut best_obs: Option<HeroObs> = None;
            for r in rects {
                let Some((x0, y0, cw, ch)) = crop_rect_bounds(grid_crop, *r, crop_rect) else {
                    continue;
                };
                let (mean_l, mean_sat, red_excess, red_frac) =
                    card_pixel_stats_sub(grid_crop, x0, y0, cw, ch);
                let l_ratio = mean_l / ref_tpl.ref_l.max(0.08);
                let obs = HeroObs {
                    hero_id,
                    best_bounds: (x0, y0, cw, ch),
                    mean_l,
                    mean_sat,
                    red_excess,
                    red_frac,
                    l_ratio,
                };
                let replace = match &best_obs {
                    None => true,
                    Some(prev) => obs.l_ratio > prev.l_ratio,
                };
                if replace {
                    best_obs = Some(obs);
                }
            }
            if let Some(obs) = best_obs {
                l_ratios.push(obs.l_ratio);
                all_obs.push(obs);
            }
        }

        if l_ratios.len() < 50 {
            return GridScanOutput {
                layout_name: Some(lock.name.clone()),
                banned_heroes: self.confirmed_bans_sorted(),
                ..Default::default()
            };
        }

        // Compute upper-half median brightness ratio across available cards (auto-adapts to HDR/gamma!).
        l_ratios.sort_by(|a, b| a.total_cmp(b));
        let bright_ref_ratio = l_ratios[(l_ratios.len() * 65) / 100].clamp(0.40, 1.80);

        let mut frame_red_banned: Vec<u32> = Vec::new();
        let mut frame_grayed: Vec<u32> = Vec::new();
        let mut frame_clearly_avail: HashSet<u32> = HashSet::new();

        for obs in &all_obs {
            let ref_tpl = &self.templates[&obs.hero_id][0];
            let rel_l = obs.l_ratio / bright_ref_ratio;

            // Fast pre-classification; only compute grayscale ZNCC on darkened non-red candidates
            // so normal available cards incur zero extra cost.
            let mut state = classify_card_state(
                obs.mean_l,
                obs.mean_sat,
                obs.red_excess,
                obs.red_frac,
                rel_l,
                ref_tpl.ref_l,
                ref_tpl.ref_red_excess,
                1.0, // provisional before ZNCC check for GrayedOut
            );
            if state == CardVisualState::GrayedOut {
                let (x0, y0, cw, ch) = obs.best_bounds;
                let g_zncc = self.score_hero_gray_at_sub(grid_crop, x0, y0, cw, ch, obs.hero_id);
                state = classify_card_state(
                    obs.mean_l,
                    obs.mean_sat,
                    obs.red_excess,
                    obs.red_frac,
                    rel_l,
                    ref_tpl.ref_l,
                    ref_tpl.ref_red_excess,
                    g_zncc,
                );
            }

            match state {
                CardVisualState::BannedRed => frame_red_banned.push(obs.hero_id),
                CardVisualState::GrayedOut => frame_grayed.push(obs.hero_id),
                CardVisualState::Available => {
                    if rel_l >= 0.68 && obs.mean_l >= 0.14 && obs.red_frac < 0.08 {
                        frame_clearly_avail.insert(obs.hero_id);
                    }
                }
            }
        }

        let total_dimmed = frame_red_banned.len() + frame_grayed.len();

        // Search / Filter Guard: when user types in Dota 2 hero search or activates a filter,
        // >30 cards suddenly turn `#7ABCCE` gray at once — skip updating bans on that frame!
        if frame_grayed.len() > 28 || total_dimmed > 44 {
            return GridScanOutput {
                layout_name: Some(lock.name.clone()),
                banned_heroes: self.confirmed_bans_sorted(),
                unexplained_gray_heroes: Vec::new(),
                search_filter_active: true,
                total_gray_or_banned: total_dimmed,
                red_banned_count: frame_red_banned.len(),
            };
        }

        // Separate unexplained grayed heroes (grayed-out, NOT red-banned, NOT in picked_heroes).
        let unexplained_gray: Vec<u32> = frame_grayed
            .iter()
            .copied()
            .filter(|id| !picked_heroes.contains(id) && !self.confirmed_bans.contains(id))
            .collect();

        // Build candidate ban sets for this frame:
        // 1. All red-banned cards (not currently picked) -> fast 2-frame confirmation (~0.9s)
        // 2. Grayed-out cards that are NOT picked (when unknown_topbar_slots == 0) -> 3-frame confirmation
        let red_candidates: HashSet<u32> = frame_red_banned
            .iter()
            .copied()
            .filter(|id| !picked_heroes.contains(id))
            .collect();
        let gray_candidates: HashSet<u32> = if unknown_topbar_slots == 0 {
            frame_grayed
                .iter()
                .copied()
                .filter(|id| !picked_heroes.contains(id) && !red_candidates.contains(id))
                .collect()
        } else {
            HashSet::new()
        };

        // Remove any hero that actually got picked in the top bar from confirmed bans.
        self.confirmed_bans.retain(|id| !picked_heroes.contains(id));

        // Update red-ban streaks (confirm on 2 consecutive frames).
        self.red_ban_streak
            .retain(|id, _| red_candidates.contains(id));
        for id in red_candidates {
            let cnt = self.red_ban_streak.entry(id).or_insert(0);
            *cnt = cnt.saturating_add(1);
            if *cnt >= 2 {
                self.confirmed_bans.insert(id);
                self.avail_streak.remove(&id);
            }
        }

        // Update gray-ban streaks (confirm on 3 consecutive frames).
        self.gray_ban_streak
            .retain(|id, _| gray_candidates.contains(id));
        for id in gray_candidates {
            let cnt = self.gray_ban_streak.entry(id).or_insert(0);
            *cnt = cnt.saturating_add(1);
            if *cnt >= 3 {
                self.confirmed_bans.insert(id);
                self.avail_streak.remove(&id);
            }
        }

        // Auto-heal: if a previously confirmed ban becomes clearly bright/Available for 3 frames
        // (e.g. transient overlay cleared), un-confirm it. Real banned heroes stay darkened.
        let confirmed_snapshot: Vec<u32> = self.confirmed_bans.iter().copied().collect();
        for id in confirmed_snapshot {
            if frame_clearly_avail.contains(&id) {
                let cnt = self.avail_streak.entry(id).or_insert(0);
                *cnt = cnt.saturating_add(1);
                if *cnt >= 3 {
                    self.confirmed_bans.remove(&id);
                    self.avail_streak.remove(&id);
                }
            } else {
                self.avail_streak.remove(&id);
            }
        }

        GridScanOutput {
            layout_name: Some(lock.name.clone()),
            banned_heroes: self.confirmed_bans_sorted(),
            unexplained_gray_heroes: unexplained_gray,
            search_filter_active: false,
            total_gray_or_banned: total_dimmed,
            red_banned_count: frame_red_banned.len(),
        }
    }

    fn verify_locked_layout(
        &self,
        grid_crop: &RgbaImage,
        crop_rect: NormRect,
        lock: &LockedLayout,
    ) -> bool {
        let mut bright_checked = 0usize;
        let mut hits = 0usize;
        for &(hero_id, rect) in &lock.verify_sample {
            let Some((x0, y0, cw, ch)) = crop_rect_bounds(grid_crop, rect, crop_rect) else {
                continue;
            };
            let (ml, ms, _, _) = card_pixel_stats_sub(grid_crop, x0, y0, cw, ch);
            if ml < 0.14 || ms < 0.14 {
                continue; // skip banned/grayed sample
            }
            bright_checked += 1;
            if self.score_hero_at_sub(grid_crop, x0, y0, cw, ch, hero_id) >= 0.56 {
                hits += 1;
            }
        }
        if bright_checked < 4 {
            return true; // e.g. user typing a search filter — don't drop lock!
        }
        hits * 10 >= bright_checked * 6
    }

    fn score_hero_at_sub(
        &self,
        grid_crop: &RgbaImage,
        x0: u32,
        y0: u32,
        cw: u32,
        ch: u32,
        hero_id: u32,
    ) -> f32 {
        let Some(tpls) = self.templates.get(&hero_id) else {
            return 0.0;
        };
        let Some(live) = SelTemplate::from_subrect(grid_crop, x0, y0, cw, ch) else {
            return 0.0;
        };
        tpls.iter()
            .map(|t| t.score_rgb_gray(&live))
            .fold(0.0f32, f32::max)
    }

    fn score_hero_gray_at_sub(
        &self,
        grid_crop: &RgbaImage,
        x0: u32,
        y0: u32,
        cw: u32,
        ch: u32,
        hero_id: u32,
    ) -> f32 {
        let Some(tpls) = self.templates.get(&hero_id) else {
            return 0.0;
        };
        let Some(live) = SelTemplate::from_subrect(grid_crop, x0, y0, cw, ch) else {
            return 0.0;
        };
        tpls.iter()
            .map(|t| t.score_gray_only(&live))
            .fold(0.0f32, f32::max)
    }

    fn score_hero_coarse_at_sub(
        &self,
        grid_crop: &RgbaImage,
        x0: u32,
        y0: u32,
        cw: u32,
        ch: u32,
        hero_id: u32,
    ) -> f32 {
        let Some(tpls) = self.templates.get(&hero_id) else {
            return 0.0;
        };
        let Some(patch) = CoarsePatch::from_subrect(grid_crop, x0, y0, cw, ch) else {
            return 0.0;
        };
        tpls.iter()
            .map(|t| t.score_coarse(&patch))
            .fold(0.0f32, f32::max)
    }

    fn discover_layout(&self, grid_crop: &RgbaImage, crop_rect: NormRect) -> Option<LockedLayout> {
        // Stage 1: Fast exact-anchor check using Dota 2 7.42a VPK Panorama origins:
        // - 16:9: #MainHeroPickScreenContents (margin-left 80) + #HeroGrid (margin-left 46) = ox 126, oy 112
        // - 16:10: margin-left 0 + 24 = ox 24, oy 112
        // - fallback anchors: (126, 120), (126, 104), (80, 112), (46, 112)
        const FAST_ANCHORS: &[(f32, f32)] = &[
            (126.0, 112.0),
            (126.0, 120.0),
            (126.0, 104.0),
            (24.0, 112.0),
            (46.0, 112.0),
            (80.0, 112.0),
        ];

        let mut coarse_peaks: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::new();
        for (li, cand) in self.candidates.iter().enumerate() {
            let sample = pick_spread_samples(&cand.cards, 20, &self.templates);
            if sample.len() < 10 {
                continue;
            }
            for &(ox, oy) in FAST_ANCHORS {
                let t = LayoutTransform {
                    ox,
                    oy,
                    sx: 1.0,
                    sy: 1.0,
                };
                let (hits, mean_s) = self.eval_sample_coarse(grid_crop, crop_rect, &sample, t);
                if hits >= 9 && mean_s >= 0.68 {
                    let combined = hits as f32 * 0.1 + mean_s;
                    coarse_peaks.push((li, ox, oy, 1.0, 1.0, combined));
                }
            }
        }

        if let Some(lock) = self.refine_and_build_lock(grid_crop, crop_rect, &coarse_peaks) {
            return Some(lock);
        }

        // Stage 2: Full 6x8 coarse pyramid scan at scale = 1.0 across ox in [16..184], oy in [92..176] step 6px.
        // Because 6x8 coarse ZNCC stays >= 0.74 up to ±4px shift, a 6px step (<=3px error) never misses a peak!
        let peaks_s1 = self.coarse_pyramid_scan(grid_crop, crop_rect, &[1.0]);
        if let Some(lock) = self.refine_and_build_lock(grid_crop, crop_rect, &peaks_s1) {
            return Some(lock);
        }

        // Stage 3: Fallback scales (non-16:9 / 4:3 `ui-scale: 79%` / slight DPI scaling).
        let peaks_alt = self.coarse_pyramid_scan(grid_crop, crop_rect, &[0.96, 1.04, 0.79]);
        self.refine_and_build_lock(grid_crop, crop_rect, &peaks_alt)
    }

    fn coarse_pyramid_scan(
        &self,
        grid_crop: &RgbaImage,
        crop_rect: NormRect,
        scales: &[f32],
    ) -> Vec<(usize, f32, f32, f32, f32, f32)> {
        let mut peaks: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::new();
        for (li, cand) in self.candidates.iter().enumerate() {
            let sample = pick_spread_samples(&cand.cards, 16, &self.templates);
            if sample.len() < 10 {
                continue;
            }
            for &s in scales {
                let mut oy = 92.0f32;
                while oy <= 176.0 {
                    let mut ox = 16.0f32;
                    while ox <= 184.0 {
                        let t = LayoutTransform {
                            ox,
                            oy,
                            sx: s,
                            sy: s,
                        };
                        let (hits, mean_s) =
                            self.eval_sample_coarse(grid_crop, crop_rect, &sample, t);
                        if hits >= 6 && mean_s >= 0.56 {
                            let combined = hits as f32 * 0.1 + mean_s;
                            peaks.push((li, ox, oy, s, s, combined));
                        }
                        ox += 6.0;
                    }
                    oy += 6.0;
                }
            }
        }
        peaks.sort_by(|a, b| b.5.total_cmp(&a.5));
        // Spatial NMS: keep up to 6 diverse peaks across layouts/positions
        let mut deduped: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::with_capacity(6);
        for p in peaks {
            let too_close = deduped.iter().any(|q| {
                q.0 == p.0
                    && (q.1 - p.1).abs() < 12.0
                    && (q.2 - p.2).abs() < 12.0
                    && (q.3 - p.3).abs() < 0.03
            });
            if !too_close {
                deduped.push(p);
                if deduped.len() >= 6 {
                    break;
                }
            }
        }
        deduped
    }

    fn refine_and_build_lock(
        &self,
        grid_crop: &RgbaImage,
        crop_rect: NormRect,
        peaks: &[(usize, f32, f32, f32, f32, f32)],
    ) -> Option<LockedLayout> {
        if peaks.is_empty() {
            return None;
        }
        let mut best_global: Option<(usize, LayoutTransform, usize, f32, f32)> = None;

        for &(li, init_ox, init_oy, init_sx, init_sy, _) in peaks {
            let cand = &self.candidates[li];
            let sample = pick_spread_samples(&cand.cards, 28, &self.templates);
            if sample.len() < 10 {
                continue;
            }

            let mut best_t = LayoutTransform {
                ox: init_ox,
                oy: init_oy,
                sx: init_sx,
                sy: init_sy,
            };
            let (h0, m0) = self.eval_sample_fine(grid_crop, crop_rect, &sample, best_t);
            let mut best_comb = h0 as f32 * 0.1 + m0;

            // Fine pass A: ±6px in 3px steps around coarse peak
            let (b_ox, b_oy) = (best_t.ox, best_t.oy);
            for d_oy in [-6.0f32, -3.0, 0.0, 3.0, 6.0] {
                for d_ox in [-6.0f32, -3.0, 0.0, 3.0, 6.0] {
                    let t = LayoutTransform {
                        ox: b_ox + d_ox,
                        oy: b_oy + d_oy,
                        sx: best_t.sx,
                        sy: best_t.sy,
                    };
                    let (hits, mean_s) = self.eval_sample_fine(grid_crop, crop_rect, &sample, t);
                    let comb = hits as f32 * 0.1 + mean_s;
                    if hits >= 8 && comb > best_comb {
                        best_comb = comb;
                        best_t = t;
                    }
                }
            }

            // Fine pass B: ±2px in 1px steps + ±1.5% scale refinement
            let (b_ox, b_oy, b_sx, b_sy) = (best_t.ox, best_t.oy, best_t.sx, best_t.sy);
            for d_sy in [-0.015f32, 0.0, 0.015] {
                for d_sx in [-0.015f32, 0.0, 0.015] {
                    for d_oy in [-2.0f32, -1.0, 0.0, 1.0, 2.0] {
                        for d_ox in [-2.0f32, -1.0, 0.0, 1.0, 2.0] {
                            let t = LayoutTransform {
                                ox: b_ox + d_ox,
                                oy: b_oy + d_oy,
                                sx: b_sx + d_sx,
                                sy: b_sy + d_sy,
                            };
                            let (hits, mean_s) =
                                self.eval_sample_fine(grid_crop, crop_rect, &sample, t);
                            let comb = hits as f32 * 0.1 + mean_s;
                            if hits >= 10 && comb > best_comb {
                                best_comb = comb;
                                best_t = t;
                            }
                        }
                    }
                }
            }

            let (final_hits, final_mean) =
                self.eval_sample_fine(grid_crop, crop_rect, &sample, best_t);
            if final_hits >= 10 && final_mean >= 0.58 {
                let replace = match &best_global {
                    None => true,
                    Some((_, _, _, _, prev_comb)) => best_comb > *prev_comb,
                };
                if replace {
                    best_global = Some((li, best_t, final_hits, final_mean, best_comb));
                }
            }
        }

        let (li, base_t, _, _, _) = best_global?;
        let cand = &self.candidates[li];

        // Stage 4: Per-Category Micro-Snap (independently absorbs ±8px inter-column/header deltas!).
        let max_cat = cand.cards.iter().map(|c| c.cat_idx).max().unwrap_or(0);
        let mut cat_deltas: Vec<(f32, f32)> = vec![(0.0, 0.0); max_cat + 1];
        for (cat_idx, delta_slot) in cat_deltas.iter_mut().enumerate() {
            let cat_cards: Vec<&GridCardBox> = cand
                .cards
                .iter()
                .filter(|c| c.cat_idx == cat_idx && self.templates.contains_key(&c.hero_id))
                .collect();
            if cat_cards.len() < 3 {
                continue;
            }
            let step = (cat_cards.len() / 8).max(1);
            let cat_sample: Vec<GridCardBox> = cat_cards
                .iter()
                .step_by(step)
                .take(8)
                .map(|c| (*c).clone())
                .collect();

            let (base_hits, base_mean) =
                self.eval_sample_fine(grid_crop, crop_rect, &cat_sample, base_t);
            let mut best_dx = 0.0f32;
            let mut best_dy = 0.0f32;
            let mut best_m = base_mean;
            let mut best_h = base_hits;

            for dcy in [-6.0f32, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0] {
                for dcx in [-8.0f32, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0] {
                    let t = LayoutTransform {
                        ox: base_t.ox + dcx,
                        oy: base_t.oy + dcy,
                        sx: base_t.sx,
                        sy: base_t.sy,
                    };
                    let (hits, mean_s) =
                        self.eval_sample_fine(grid_crop, crop_rect, &cat_sample, t);
                    if hits >= 3 && (hits > best_h || (hits == best_h && mean_s > best_m + 0.015)) {
                        best_h = hits;
                        best_m = mean_s;
                        best_dx = dcx;
                        best_dy = dcy;
                    }
                }
            }
            let (c_dx, c_dy) = (best_dx, best_dy);
            for dcy in [-1.0f32, 0.0, 1.0] {
                for dcx in [-1.0f32, 0.0, 1.0] {
                    let t = LayoutTransform {
                        ox: base_t.ox + c_dx + dcx,
                        oy: base_t.oy + c_dy + dcy,
                        sx: base_t.sx,
                        sy: base_t.sy,
                    };
                    let (hits, mean_s) =
                        self.eval_sample_fine(grid_crop, crop_rect, &cat_sample, t);
                    if hits >= best_h && mean_s > best_m + 0.005 {
                        best_h = hits;
                        best_m = mean_s;
                        best_dx = c_dx + dcx;
                        best_dy = c_dy + dcy;
                    }
                }
            }

            if best_h > base_hits || best_m > base_mean + 0.02 {
                *delta_slot = (best_dx, best_dy);
            }
        }

        // Build locked hero_rects + one-time bright-card self-healing for any mismatched cell.
        let mut hero_rects: HashMap<u32, Vec<NormRect>> = HashMap::new();
        let mut verify_sample: Vec<(u32, NormRect)> = Vec::new();
        for c in &cand.cards {
            let (dcx, dcy) = cat_deltas.get(c.cat_idx).copied().unwrap_or((0.0, 0.0));
            let t = LayoutTransform {
                ox: base_t.ox + dcx,
                oy: base_t.oy + dcy,
                sx: base_t.sx,
                sy: base_t.sy,
            };
            let nr = card_to_norm_rect(c, t);
            let mut mapped_hero = c.hero_id;

            if let Some((x0, y0, cw, ch)) = crop_rect_bounds(grid_crop, nr, crop_rect) {
                let (ml, ms, _, rf) = card_pixel_stats_sub(grid_crop, x0, y0, cw, ch);
                if ml >= 0.15 && ms >= 0.15 && rf < 0.15 {
                    let expected_s = self.score_hero_at_sub(grid_crop, x0, y0, cw, ch, mapped_hero);
                    if expected_s >= 0.62 && verify_sample.len() < 16 {
                        verify_sample.push((mapped_hero, nr));
                    } else if expected_s < 0.45 {
                        // Bright card doesn't match expected hero (e.g. hero renamed or dragged):
                        // self-heal against the selection template library if unambiguous.
                        if let Some(reid) = self.identify_bright_card(grid_crop, x0, y0, cw, ch) {
                            mapped_hero = reid;
                        }
                    }
                }
            }
            hero_rects.entry(mapped_hero).or_default().push(nr);
        }

        if verify_sample.len() < 8 {
            let sample = pick_spread_samples(&cand.cards, 16, &self.templates);
            for c in sample {
                let (dcx, dcy) = cat_deltas.get(c.cat_idx).copied().unwrap_or((0.0, 0.0));
                let t = LayoutTransform {
                    ox: base_t.ox + dcx,
                    oy: base_t.oy + dcy,
                    sx: base_t.sx,
                    sy: base_t.sy,
                };
                let nr = card_to_norm_rect(&c, t);
                if !verify_sample.iter().any(|(id, _)| *id == c.hero_id) {
                    verify_sample.push((c.hero_id, nr));
                }
            }
        }

        Some(LockedLayout {
            name: cand.name.clone(),
            hero_rects,
            verify_sample,
        })
    }

    fn identify_bright_card(
        &self,
        grid_crop: &RgbaImage,
        x0: u32,
        y0: u32,
        cw: u32,
        ch: u32,
    ) -> Option<u32> {
        let live = SelTemplate::from_subrect(grid_crop, x0, y0, cw, ch)?;
        let mut best_id = 0u32;
        let mut best_s = -1.0f32;
        let mut second_s = -1.0f32;
        for (&hid, tpls) in &self.templates {
            let s = tpls
                .iter()
                .map(|t| t.score_rgb_gray(&live))
                .fold(-1.0f32, f32::max);
            if s > best_s {
                second_s = best_s;
                best_s = s;
                best_id = hid;
            } else if s > second_s {
                second_s = s;
            }
        }
        if best_id > 0 && best_s >= 0.72 && (best_s - second_s) >= 0.10 {
            Some(best_id)
        } else {
            None
        }
    }

    fn eval_sample_coarse(
        &self,
        grid_crop: &RgbaImage,
        crop_rect: NormRect,
        sample: &[GridCardBox],
        transform: LayoutTransform,
    ) -> (usize, f32) {
        let mut hits = 0usize;
        let mut sum = 0.0f32;
        for c in sample {
            let nr = card_to_norm_rect(c, transform);
            let Some((x0, y0, cw, ch)) = crop_rect_bounds(grid_crop, nr, crop_rect) else {
                continue;
            };
            let s = self.score_hero_coarse_at_sub(grid_crop, x0, y0, cw, ch, c.hero_id);
            if s >= 0.56 {
                hits += 1;
                sum += s;
            }
        }
        let mean = if hits > 0 { sum / hits as f32 } else { 0.0 };
        (hits, mean)
    }

    fn eval_sample_fine(
        &self,
        grid_crop: &RgbaImage,
        crop_rect: NormRect,
        sample: &[GridCardBox],
        transform: LayoutTransform,
    ) -> (usize, f32) {
        let mut hits = 0usize;
        let mut sum = 0.0f32;
        for c in sample {
            let nr = card_to_norm_rect(c, transform);
            let Some((x0, y0, cw, ch)) = crop_rect_bounds(grid_crop, nr, crop_rect) else {
                continue;
            };
            let s = self.score_hero_at_sub(grid_crop, x0, y0, cw, ch, c.hero_id);
            if s >= 0.58 {
                hits += 1;
                sum += s;
            }
        }
        let mean = if hits > 0 { sum / hits as f32 } else { 0.0 };
        (hits, mean)
    }
}

#[derive(Clone, Copy)]
struct LayoutTransform {
    ox: f32,
    oy: f32,
    sx: f32,
    sy: f32,
}

fn card_to_norm_rect(c: &GridCardBox, transform: LayoutTransform) -> NormRect {
    NormRect::new(
        (transform.ox + c.x * transform.sx) / 1920.0,
        (transform.oy + c.y * transform.sy) / 1080.0,
        (c.w * transform.sx) / 1920.0,
        (c.h * transform.sy) / 1080.0,
    )
}

fn crop_rect_bounds(
    img: &RgbaImage,
    target: NormRect,
    parent: NormRect,
) -> Option<(u32, u32, u32, u32)> {
    let rx = (target.x - parent.x) / parent.w;
    let ry = (target.y - parent.y) / parent.h;
    let rw = target.w / parent.w;
    let rh = target.h / parent.h;
    if rx < -0.01 || ry < -0.01 || rx + rw > 1.01 || ry + rh > 1.01 {
        return None;
    }
    let w = img.width() as f32;
    let h = img.height() as f32;
    let x0 = (rx * w)
        .round()
        .clamp(0.0, (img.width().saturating_sub(4)) as f32) as u32;
    let y0 = (ry * h)
        .round()
        .clamp(0.0, (img.height().saturating_sub(4)) as f32) as u32;
    let cw = ((rw * w).round() as u32)
        .max(4)
        .min(img.width().saturating_sub(x0));
    let ch = ((rh * h).round() as u32)
        .max(4)
        .min(img.height().saturating_sub(y0));
    if cw < 6 || ch < 8 {
        return None;
    }
    Some((x0, y0, cw, ch))
}

/// Computes `(mean_l, mean_sat, mean_red_excess, red_pixel_frac)` directly on an inner sub-rect (zero allocations).
fn card_pixel_stats_sub(
    img: &RgbaImage,
    x0: u32,
    y0: u32,
    cw: u32,
    ch: u32,
) -> (f32, f32, f32, f32) {
    let raw = img.as_raw();
    let stride = (img.width() as usize) * 4;
    let max_x = img.width().saturating_sub(1);
    let max_y = img.height().saturating_sub(1);
    let mut n = 0.0f32;
    let mut sum_l = 0.0f32;
    let mut sum_sat = 0.0f32;
    let mut sum_red_ex = 0.0f32;
    let mut red_px = 0.0f32;

    for y in 2..22u32 {
        let sy = (y0 + (((y as f32 + 0.5) * ch as f32) / 24.0) as u32).min(max_y) as usize;
        let row_off = sy * stride;
        for x in 2..16u32 {
            let sx = (x0 + (((x as f32 + 0.5) * cw as f32) / 18.0) as u32).min(max_x) as usize;
            let off = row_off + sx * 4;
            let r = raw[off] as f32 / 255.0;
            let g = raw[off + 1] as f32 / 255.0;
            let b = raw[off + 2] as f32 / 255.0;
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let sat = if mx > 0.01 { (mx - mn) / mx } else { 0.0 };
            let gb = g.max(b);
            let rex = (r - gb).max(0.0);
            // Low-luminance-aware red pixel check: catches both bright diagonal slash and
            // darkened `#ff4444aa` wash (`brightness: 0.3`).
            if r > gb + 0.05 && r > gb * 1.45 && r > 0.09 {
                red_px += 1.0;
            }
            sum_l += l;
            sum_sat += sat;
            sum_red_ex += rex;
            n += 1.0;
        }
    }
    if n < 1.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    (sum_l / n, sum_sat / n, sum_red_ex / n, red_px / n)
}

fn compute_sel_dir_fingerprint(dir: &Path) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut count: u64 = 0;
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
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
    h ^ (count << 32)
}

fn save_grid_binary_cache(path: &Path, fp: u64, templates: &HashMap<u32, Vec<SelTemplate>>) {
    let tpl_bytes = 28 + SNPIX * 2 + SNPIX * 3 * 2 + CNPIX * 2 + CNPIX * 3 * 2;
    let mut buf = Vec::with_capacity(24 + templates.len() * (tpl_bytes + 16));
    buf.extend_from_slice(GRID_CACHE_MAGIC);
    buf.extend_from_slice(&fp.to_le_bytes());
    buf.extend_from_slice(&(templates.len() as u32).to_le_bytes());
    for (&hero_id, list) in templates {
        buf.extend_from_slice(&hero_id.to_le_bytes());
        buf.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for t in list {
            buf.extend_from_slice(&t.gray_scale.to_le_bytes());
            buf.extend_from_slice(&t.rgb_scale.to_le_bytes());
            buf.extend_from_slice(&t.coarse.gray_scale.to_le_bytes());
            buf.extend_from_slice(&t.coarse.rgb_scale.to_le_bytes());
            buf.extend_from_slice(&t.ref_l.to_le_bytes());
            buf.extend_from_slice(&t.ref_sat.to_le_bytes());
            buf.extend_from_slice(&t.ref_red_excess.to_le_bytes());
            for &v in &t.gray {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &t.rgb {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &t.coarse.gray {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &t.coarse.rgb {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let _ = storage::atomic_write(path, &buf);
}

fn load_grid_binary_cache(path: &Path, expected_fp: u64) -> Option<HashMap<u32, Vec<SelTemplate>>> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 20 || &bytes[0..8] != GRID_CACHE_MAGIC {
        return None;
    }
    let fp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    if fp != expected_fp {
        return None;
    }
    let hero_cnt = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let mut pos = 20usize;
    let mut map = HashMap::with_capacity(hero_cnt);
    let tpl_bytes = 28 + SNPIX * 2 + SNPIX * 3 * 2 + CNPIX * 2 + CNPIX * 3 * 2;
    for _ in 0..hero_cnt {
        if pos + 8 > bytes.len() {
            return None;
        }
        let hero_id = u32::from_le_bytes(bytes[pos..pos + 4].try_into().ok()?);
        let list_len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        if pos + list_len * tpl_bytes > bytes.len() {
            return None;
        }
        let mut list = Vec::with_capacity(list_len);
        for _ in 0..list_len {
            let gray_scale = f32::from_le_bytes(bytes[pos..pos + 4].try_into().ok()?);
            let rgb_scale = f32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?);
            let c_gray_scale = f32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().ok()?);
            let c_rgb_scale = f32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().ok()?);
            let ref_l = f32::from_le_bytes(bytes[pos + 16..pos + 20].try_into().ok()?);
            let ref_sat = f32::from_le_bytes(bytes[pos + 20..pos + 24].try_into().ok()?);
            let ref_red_excess = f32::from_le_bytes(bytes[pos + 24..pos + 28].try_into().ok()?);
            pos += 28;
            let mut gray = Vec::with_capacity(SNPIX);
            for _ in 0..SNPIX {
                gray.push(i16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
                pos += 2;
            }
            let mut rgb = Vec::with_capacity(SNPIX * 3);
            for _ in 0..(SNPIX * 3) {
                rgb.push(i16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
                pos += 2;
            }
            let mut c_gray = [0i16; CNPIX];
            for slot in &mut c_gray {
                *slot = i16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                pos += 2;
            }
            let mut c_rgb = [0i16; CNPIX * 3];
            for slot in &mut c_rgb {
                *slot = i16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                pos += 2;
            }
            list.push(SelTemplate {
                gray_scale,
                rgb_scale,
                gray,
                rgb,
                coarse: CoarsePatch {
                    gray_scale: c_gray_scale,
                    rgb_scale: c_rgb_scale,
                    gray: c_gray,
                    rgb: c_rgb,
                },
                ref_l,
                ref_sat,
                ref_red_excess,
            });
        }
        map.insert(hero_id, list);
    }
    Some(map)
}

/// Classifies a hero card using Valve's exact `7.42a` `hero_grid_new.vcss_c` color/brightness rules:
/// - `HeroCard.Banned`: `brightness: 0.3; saturation: 0.2; wash-color: #ff4444aa` + red slash
/// - `HeroCard.AlreadyPicked / .Unavailable`: `brightness: 0.2; saturation: 0; wash-color: #7ABCCEaa; opacity: 0.5`
///
/// Uses relative red chromaticity (robust at low luminance) for `BannedRed`, and brightness-invariant
/// grayscale ZNCC (`gray_zncc >= 0.40`) for `GrayedOut` so dark tooltips/popups never trigger false bans.
#[allow(clippy::too_many_arguments)]
fn classify_card_state(
    mean_l: f32,
    _mean_sat: f32,
    red_excess: f32,
    red_frac: f32,
    rel_l: f32,
    ref_l: f32,
    ref_red_excess: f32,
    gray_zncc: f32,
) -> CardVisualState {
    let red_chroma = red_excess / mean_l.max(0.025);
    let ref_chroma = ref_red_excess / ref_l.max(0.08);

    // 1. Definite red-slashed Banned card: darkened AND strongly red-tinted relative to baseline
    if rel_l < 0.65
        && mean_l < 0.28
        && (red_frac >= 0.10 || (red_chroma > ref_chroma * 0.65 + 0.22 && red_excess > 0.018))
    {
        return CardVisualState::BannedRed;
    }

    // 2. Grayed-out / Unavailable / AlreadyPicked card: heavily darkened, non-red (`#7ABCCEaa` cyan wash),
    //    AND still retains underlying hero portrait structure (`gray_zncc >= 0.40` rejects tooltips).
    if rel_l < 0.48 && mean_l < 0.18 && red_frac < 0.06 && red_excess < 0.025 && gray_zncc >= 0.40 {
        return CardVisualState::GrayedOut;
    }

    CardVisualState::Available
}

fn pick_spread_samples(
    cards: &[GridCardBox],
    max_n: usize,
    templates: &HashMap<u32, Vec<SelTemplate>>,
) -> Vec<GridCardBox> {
    let valid: Vec<&GridCardBox> = cards
        .iter()
        .filter(|c| templates.contains_key(&c.hero_id))
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }
    let step = (valid.len() / max_n.max(1)).max(1);
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(max_n);
    for c in valid.iter().step_by(step) {
        if seen.insert(c.hero_id) {
            out.push((*c).clone());
            if out.len() >= max_n {
                break;
            }
        }
    }
    out
}

fn build_default_attribute_config(
    name: &str,
    str_h: Vec<u32>,
    agi_h: Vec<u32>,
    int_h: Vec<u32>,
    all_h: Vec<u32>,
) -> CustomHeroGridConfig {
    // Exact `7.42a` `hero_grid_new.vcss_c` `ConfigPreset_Attributes`:
    // `DOTAHeroGridNew: 1204x678`, `#Footer: 66px`, `.HeroCategory: margin-bottom 8px` -> height 604px;
    // `.HeroCategory.BalanceIcon: width 20%` (240.8px); remaining 80% split evenly across 3 cols (321.07px each).
    CustomHeroGridConfig {
        config_name: name.to_string(),
        categories: vec![
            CustomHeroGridCategory {
                x_position: 0.0,
                y_position: 0.0,
                width: 321.07,
                height: 604.0,
                hero_ids: str_h,
            },
            CustomHeroGridCategory {
                x_position: 321.07,
                y_position: 0.0,
                width: 321.07,
                height: 604.0,
                hero_ids: agi_h,
            },
            CustomHeroGridCategory {
                x_position: 642.13,
                y_position: 0.0,
                width: 321.07,
                height: 604.0,
                hero_ids: int_h,
            },
            CustomHeroGridCategory {
                x_position: 963.20,
                y_position: 0.0,
                width: 240.80,
                height: 604.0,
                hero_ids: all_h,
            },
        ],
    }
}

/// Builds candidate HeroGrid layouts:
/// 1. Dota 2's built-in Default 4-Attribute layout sorted by Simplified Chinese UTF-8 (`V_utf8strcmp`)
/// 2. Dota 2's built-in Default 4-Attribute layout sorted by English localized name
/// 3. User's custom layouts from `Steam\userdata\*\570\remote\cfg\hero_grid_config.json`
fn build_candidate_layouts(hero_db: &HeroDb) -> Vec<CandidateLayout> {
    let mut out = Vec::new();

    let mut str_base: Vec<u32> = Vec::new();
    let mut agi_base: Vec<u32> = Vec::new();
    let mut int_base: Vec<u32> = Vec::new();
    let mut all_base: Vec<u32> = Vec::new();
    let mut zh_count = 0usize;

    for h in hero_db.heroes.values() {
        if h.zh_name.as_deref().is_some_and(|s| !s.is_empty()) {
            zh_count += 1;
        }
        match h.primary_attr.as_str() {
            "str" => str_base.push(h.id),
            "agi" => agi_base.push(h.id),
            "int" => int_base.push(h.id),
            _ => all_base.push(h.id),
        }
    }

    // 1. Default 4-Attribute layout sorted by Simplified Chinese UTF-8 byte order (matches Dota 2 client!)
    if zh_count >= 80 {
        let sort_zh = |v: &mut Vec<u32>| {
            v.sort_by(|a, b| {
                let na = hero_db
                    .heroes
                    .get(a)
                    .map(|h| h.display_name())
                    .unwrap_or("");
                let nb = hero_db
                    .heroes
                    .get(b)
                    .map(|h| h.display_name())
                    .unwrap_or("");
                na.cmp(nb)
            });
        };
        let (mut s, mut a, mut i, mut u) = (
            str_base.clone(),
            agi_base.clone(),
            int_base.clone(),
            all_base.clone(),
        );
        sort_zh(&mut s);
        sort_zh(&mut a);
        sort_zh(&mut i);
        sort_zh(&mut u);
        let zh_cfg = build_default_attribute_config("默认属性布局(中文)", s, a, i, u);
        let zh_cards = layout_custom_config(&zh_cfg);
        if zh_cards.len() >= 80 {
            out.push(CandidateLayout {
                name: "默认属性布局(中文)".to_string(),
                cards: zh_cards,
            });
        }
    }

    // 2. Default 4-Attribute layout sorted by English localized name
    {
        let sort_en = |v: &mut Vec<u32>| {
            v.sort_by(|a, b| {
                let na = hero_db
                    .heroes
                    .get(a)
                    .map(|h| h.localized_name.as_str())
                    .unwrap_or("");
                let nb = hero_db
                    .heroes
                    .get(b)
                    .map(|h| h.localized_name.as_str())
                    .unwrap_or("");
                na.cmp(nb)
            });
        };
        let (mut s, mut a, mut i, mut u) = (str_base, agi_base, int_base, all_base);
        sort_en(&mut s);
        sort_en(&mut a);
        sort_en(&mut i);
        sort_en(&mut u);
        let en_cfg = build_default_attribute_config("默认属性布局(英文)", s, a, i, u);
        let en_cards = layout_custom_config(&en_cfg);
        if en_cards.len() >= 80 {
            out.push(CandidateLayout {
                name: "默认属性布局(英文)".to_string(),
                cards: en_cards,
            });
        }
    }

    // 3. Custom configs from user's Steam userdata
    for cfg in vpk::load_custom_hero_grids() {
        let cards = layout_custom_config(&cfg);
        if cards.len() >= 60 {
            out.push(CandidateLayout {
                name: format!("自定义: {}", cfg.config_name),
                cards,
            });
        }
    }

    out
}

/// Computes Valve Panorama `flow-children: right-wrap; overflow: squish squish` card boxes
/// inside every category of a HeroGrid config (`HeroCard: 51x83`, `#HeroImage: margin 4px`,
/// `.HeroCategoryControls: height 20px`, `#HeroList: padding 4px`).
fn layout_custom_config(cfg: &CustomHeroGridConfig) -> Vec<GridCardBox> {
    const BASE_CARD_W: f32 = 51.0;
    const BASE_CARD_H: f32 = 83.0;
    const HEADER_H: f32 = 20.0;
    const PAD: f32 = 4.0;
    const IMG_MARGIN: f32 = 4.0;

    let mut cards = Vec::new();
    for (cat_idx, cat) in cfg.categories.iter().enumerate() {
        let n = cat.hero_ids.len();
        if n == 0 || cat.width < 20.0 || cat.height < 40.0 {
            continue;
        }
        let list_w = (cat.width - PAD * 2.0).max(20.0);
        let list_h = (cat.height - HEADER_H - PAD * 2.0).max(20.0);

        // Pick column count that maximizes uniform Panorama squish scale <= 1.0
        let mut best_cols = 1usize;
        let mut best_scale = 0.0f32;
        for cols in 1..=n {
            let rows = n.div_ceil(cols);
            let sw = list_w / (cols as f32 * BASE_CARD_W);
            let sh = list_h / (rows as f32 * BASE_CARD_H);
            let s = sw.min(sh).min(1.0);
            if s > best_scale + 1e-4 {
                best_scale = s;
                best_cols = cols;
            }
        }

        let cw = BASE_CARD_W * best_scale;
        let ch = BASE_CARD_H * best_scale;
        let im = IMG_MARGIN * best_scale;

        for (idx, &hero_id) in cat.hero_ids.iter().enumerate() {
            let col = idx % best_cols;
            let row = idx / best_cols;
            let x = cat.x_position + PAD + col as f32 * cw + im;
            let y = cat.y_position + HEADER_H + PAD + row as f32 * ch + im;
            let w = (cw - im * 2.0).max(8.0);
            let h = (ch - im * 2.0).max(12.0);
            cards.push(GridCardBox {
                hero_id,
                cat_idx,
                x,
                y,
                w,
                h,
            });
        }
    }
    cards
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heroes::HeroMeta;
    use image::Rgba;

    #[test]
    fn classifies_banned_red_vs_grayed_vs_available_and_rejects_tooltips() {
        // Available bright card
        assert_eq!(
            classify_card_state(0.36, 0.45, 0.04, 0.02, 1.0, 0.36, 0.04, 0.92),
            CardVisualState::Available
        );
        // Red-slashed banned card (`brightness: 0.3; wash-color: #ff4444aa`)
        assert_eq!(
            classify_card_state(0.11, 0.38, 0.10, 0.22, 0.32, 0.36, 0.04, 0.65),
            CardVisualState::BannedRed
        );
        // Low-luminance dark hero banned with weaker slash (high relative red chroma)
        assert_eq!(
            classify_card_state(0.055, 0.48, 0.032, 0.08, 0.24, 0.23, 0.02, 0.60),
            CardVisualState::BannedRed
        );
        // Grayed-out unavailable/picked card (`brightness: 0.2; wash: #7ABCCEaa` -> cyan sat ~0.34!)
        // Must classify as GrayedOut when grayscale portrait structure is preserved (`gray_zncc >= 0.40`).
        assert_eq!(
            classify_card_state(0.08, 0.34, 0.00, 0.00, 0.22, 0.36, 0.04, 0.85),
            CardVisualState::GrayedOut
        );
        // Dark hover tooltip occluding an available hero card: darkened & non-red,
        // but portrait structure is destroyed (`gray_zncc < 0.40`) -> MUST NOT trigger ban!
        assert_eq!(
            classify_card_state(0.09, 0.18, 0.00, 0.00, 0.24, 0.36, 0.04, 0.12),
            CardVisualState::Available
        );
        // Naturally dark hero (Shadow Fiend) that is STILL AVAILABLE
        assert_eq!(
            classify_card_state(0.15, 0.35, 0.03, 0.02, 0.98, 0.16, 0.03, 0.94),
            CardVisualState::Available
        );
        // Naturally red hero (Axe) that is STILL AVAILABLE
        assert_eq!(
            classify_card_state(0.34, 0.55, 0.22, 0.40, 1.00, 0.34, 0.22, 0.95),
            CardVisualState::Available
        );
    }

    fn make_distinct_hero_portrait(hero_id: u32) -> RgbaImage {
        let mut img = RgbaImage::new(48, 64);
        let h1 = (hero_id.wrapping_mul(2654435761)) >> 8;
        let h2 = (hero_id.wrapping_mul(2246822519)) >> 8;
        let base_r = 70.0 + ((h1 & 0x7f) as f32);
        let base_g = 70.0 + (((h1 >> 7) & 0x7f) as f32);
        let base_b = 70.0 + (((h1 >> 14) & 0x7f) as f32);
        let fx = 1.0 + ((h2 & 3) as f32) * 0.7;
        let fy = 1.0 + (((h2 >> 2) & 3) as f32) * 0.7;
        let ph = ((h2 >> 4) & 7) as f32 * 0.8;
        let cx = 12.0 + ((h2 >> 7) & 15) as f32 * 1.5;
        let cy = 14.0 + ((h2 >> 11) & 15) as f32 * 2.0;

        for y in 0..64u32 {
            for x in 0..48u32 {
                let xf = x as f32;
                let yf = y as f32;
                let wave = ((xf * 0.18 * fx + ph).sin() * (yf * 0.14 * fy).cos()) * 65.0;
                let d2 = (xf - cx) * (xf - cx) + (yf - cy) * (yf - cy);
                let spot = if d2 < 140.0 { 70.0 } else { -20.0 };
                let r = (base_r + wave + spot).clamp(18.0, 240.0) as u8;
                let g = (base_g - wave * 0.6 + spot * 0.7).clamp(18.0, 240.0) as u8;
                let b = (base_b + wave * 0.4 - spot * 0.4).clamp(18.0, 240.0) as u8;
                img.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
        img
    }

    #[test]
    fn locks_chinese_742a_grid_at_ox126_and_detects_bans_without_false_positives() {
        // Build a synthetic 100-hero HeroDb with Chinese names and 4 primary attributes
        let mut db = HeroDb::default();
        let attrs = ["str", "agi", "int", "all"];
        let mut portraits: HashMap<u32, RgbaImage> = HashMap::new();
        let mut templates: HashMap<u32, Vec<SelTemplate>> = HashMap::new();

        for i in 0..100u32 {
            let id = i + 1;
            let attr = attrs[(i % 4) as usize].to_string();
            // Reverse English vs Chinese order so English preset CANNOT accidentally match!
            let en = format!("Hero_{:03}", id);
            let zh = format!("英雄_{:03}", 200 - id);
            db.heroes.insert(
                id,
                HeroMeta {
                    id,
                    npc_name: format!("npc_dota_hero_{}", id),
                    short_name: format!("h{}", id),
                    localized_name: en,
                    zh_name: Some(zh),
                    primary_attr: attr,
                    roles: Vec::new(),
                    steam_img_url: String::new(),
                    stratz_img_url: String::new(),
                },
            );
            let p = make_distinct_hero_portrait(id);
            let tpl = SelTemplate::from_image(&p).expect("template");
            portraits.insert(id, p);
            templates.insert(id, vec![tpl]);
        }

        let candidates = build_candidate_layouts(&db);
        assert!(
            candidates.iter().any(|c| c.name == "默认属性布局(中文)"),
            "Chinese default attribute layout must be built"
        );
        let zh_cand = candidates
            .iter()
            .find(|c| c.name == "默认属性布局(中文)")
            .unwrap();

        // Render synthetic Dota 2 7.42a HeroGrid crop at ox=128.0, oy=114.0 (2px offset from anchor)
        // with 6 red-banned heroes, 2 top-bar picked heroes, and 1 tooltip-occluded hero!
        let banned_ids: HashSet<u32> = [3, 14, 27, 45, 68, 91].into_iter().collect();
        let picked_ids: HashSet<u32> = [7, 52].into_iter().collect();
        let tooltip_id: u32 = 33;

        let crop_rect = GRID_CAPTURE_RECT;
        let cw_img = 1280u32;
        let ch_img = 720u32;
        let mut grid_img = RgbaImage::from_pixel(cw_img, ch_img, Rgba([18, 22, 28, 255]));

        let true_t = LayoutTransform {
            ox: 128.0,
            oy: 114.0,
            sx: 1.0,
            sy: 1.0,
        };

        for card in &zh_cand.cards {
            let nr = card_to_norm_rect(card, true_t);
            let (x0, y0, w, h) = crop_rect_bounds(&grid_img, nr, crop_rect).expect("in bounds");
            let src = resize(&portraits[&card.hero_id], w, h, FilterType::Triangle);

            for dy in 0..h {
                for dx in 0..w {
                    let p = src.get_pixel(dx, dy);
                    let (mut r, mut g, mut b) = (p[0] as f32, p[1] as f32, p[2] as f32);
                    let gray = 0.299 * r + 0.587 * g + 0.114 * b;

                    if banned_ids.contains(&card.hero_id) {
                        // `.HeroCard.Banned`: brightness 0.3, saturation 0.2, wash #ff4444aa + red slash
                        r = (gray + 0.2 * (r - gray)) * 0.3;
                        g = (gray + 0.2 * (g - gray))
                            * 0.3
                            * (0.333 + 0.667 * (0x44 as f32 / 255.0));
                        b = (gray + 0.2 * (b - gray))
                            * 0.3
                            * (0.333 + 0.667 * (0x44 as f32 / 255.0));
                        let fx = dx as f32 / w as f32;
                        let fy = dy as f32 / h as f32;
                        if (fx - (1.0 - fy)).abs() < 0.08 {
                            r = r * 0.2 + 215.0 * 0.8;
                            g = g * 0.2 + 18.0 * 0.8;
                            b = b * 0.2 + 18.0 * 0.8;
                        }
                    } else if picked_ids.contains(&card.hero_id) {
                        // `.HeroCard.AlreadyPicked`: brightness 0.2, sat 0, wash #7ABCCEaa, opacity 0.5
                        let l = gray * 0.2;
                        r = (l * (0.333 + 0.667 * (0x7a as f32 / 255.0))) * 0.5 + 18.0 * 0.5;
                        g = (l * (0.333 + 0.667 * (0xbc as f32 / 255.0))) * 0.5 + 22.0 * 0.5;
                        b = (l * (0.333 + 0.667 * (0xce as f32 / 255.0))) * 0.5 + 28.0 * 0.5;
                    } else if card.hero_id == tooltip_id {
                        // Simulated dark hover tooltip box completely covering card
                        r = 20.0;
                        g = 24.0;
                        b = 30.0;
                        if (dy == h / 3 || dy == h / 2) && dx > 3 && dx + 3 < w {
                            r = 56.0;
                            g = 62.0;
                            b = 70.0;
                        }
                    } else {
                        // Normal available card (`saturation: 0.7`)
                        r = gray + 0.7 * (r - gray);
                        g = gray + 0.7 * (g - gray);
                        b = gray + 0.7 * (b - gray);
                    }

                    grid_img.put_pixel(
                        x0 + dx,
                        y0 + dy,
                        Rgba([
                            r.clamp(0.0, 255.0) as u8,
                            g.clamp(0.0, 255.0) as u8,
                            b.clamp(0.0, 255.0) as u8,
                            255,
                        ]),
                    );
                }
            }
        }

        let mut scanner = HeroGridScanner {
            templates,
            candidates,
            locked: None,
            red_ban_streak: HashMap::new(),
            gray_ban_streak: HashMap::new(),
            avail_streak: HashMap::new(),
            confirmed_bans: HashSet::new(),
            miss_lock_frames: 0,
        };

        // Frame 1: locks layout immediately, red bans on streak 1
        let out1 = scanner.scan_grid_crop(&grid_img, crop_rect, &picked_ids, 0);
        assert_eq!(out1.layout_name.as_deref(), Some("默认属性布局(中文)"));
        assert_eq!(out1.red_banned_count, banned_ids.len());

        // Frame 2: all 6 red bans confirm! Picked & tooltip heroes must NOT be in banned_heroes.
        let out2 = scanner.scan_grid_crop(&grid_img, crop_rect, &picked_ids, 0);
        let mut expected_bans: Vec<u32> = banned_ids.iter().copied().collect();
        expected_bans.sort_unstable();
        assert_eq!(out2.banned_heroes, expected_bans);
        assert!(!out2.banned_heroes.contains(&tooltip_id));
        for pid in &picked_ids {
            assert!(!out2.banned_heroes.contains(pid));
        }

        // Frame 3: tooltip still must not trigger a false ban even after 3 frames!
        let out3 = scanner.scan_grid_crop(&grid_img, crop_rect, &picked_ids, 0);
        assert_eq!(out3.banned_heroes, expected_bans);
    }
}
