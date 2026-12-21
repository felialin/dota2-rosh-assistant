//! Automatic Dota 2 Hero Selection Grid Scanner:
//! Detects banned (red-slashed `.Banned`) AND grayed-out (`.Unavailable` / `.AlreadyPicked`)
//! hero cards in Dota 2's hero grid during `DraftPhase::Picking`, working on BOTH custom
//! layouts (`hero_grid_config.json`) AND the default 4-attribute layout with zero manual setup.
//!
//! Also provides cross-verification with Top-Bar picks:
//! - Banned or grayed-out heroes NOT in the top-bar picks -> automatically added to Banned list
//! - If a top-bar slot is `Unknown` while exactly 1 non-red grayed card newly appears -> recovers it!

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
const GRID_CACHE_MAGIC: &[u8; 8] = b"RGRD0002";

/// Reference 16:9 Panorama HeroGrid region covering the entire `#HeroGrid` panel.
pub const GRID_CAPTURE_RECT: NormRect = NormRect::new(0.015, 0.100, 0.670, 0.720);

#[derive(Clone)]
struct SelTemplate {
    gray_scale: f32,
    rgb_scale: f32,
    gray: Vec<i16>,
    rgb: Vec<i16>,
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
}

#[derive(Debug, Clone)]
pub struct GridCardBox {
    pub hero_id: u32,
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
}

pub struct HeroGridScanner {
    templates: HashMap<u32, Vec<SelTemplate>>,
    candidates: Vec<CandidateLayout>,
    locked: Option<LockedLayout>,
    /// Consecutive frame counter per hero_id for ban confirmation (prevents 1-frame flicker)
    ban_streak: HashMap<u32, u8>,
    confirmed_bans: HashSet<u32>,
    miss_lock_frames: u8,
}

impl HeroGridScanner {
    pub fn load(hero_db: &HeroDb) -> Self {
        let mut scanner = Self {
            templates: HashMap::new(),
            candidates: Vec::new(),
            locked: None,
            ban_streak: HashMap::new(),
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
        let cache_path = AppConfig::cache_dir().join("grid_v2.bin");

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
        self.ban_streak.clear();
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
            mean_l: f32,
            mean_sat: f32,
            red_excess: f32,
            red_frac: f32,
            l_ratio: f32,
            sat_ratio: f32,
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
                let sat_ratio = mean_sat / ref_tpl.ref_sat.max(0.12);
                let obs = HeroObs {
                    hero_id,
                    mean_l,
                    mean_sat,
                    red_excess,
                    red_frac,
                    l_ratio,
                    sat_ratio,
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

        for obs in &all_obs {
            let ref_tpl = &self.templates[&obs.hero_id][0];
            let rel_l = obs.l_ratio / bright_ref_ratio;

            let state = classify_card_state(
                obs.mean_l,
                obs.mean_sat,
                obs.red_excess,
                obs.red_frac,
                rel_l,
                obs.sat_ratio,
                ref_tpl.ref_red_excess,
            );
            match state {
                CardVisualState::BannedRed => frame_red_banned.push(obs.hero_id),
                CardVisualState::GrayedOut => frame_grayed.push(obs.hero_id),
                CardVisualState::Available => {}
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
            };
        }

        // Separate unexplained grayed heroes (grayed-out, NOT red-banned, NOT in picked_heroes).
        let unexplained_gray: Vec<u32> = frame_grayed
            .iter()
            .copied()
            .filter(|id| !picked_heroes.contains(id) && !self.confirmed_bans.contains(id))
            .collect();

        // Build candidate ban set for this frame:
        // 1. All red-banned cards (not currently picked)
        // 2. All grayed-out cards that are NOT picked — EXCEPT when there are unmatched unknown
        //    top-bar portraits that could explain those newly grayed cards!
        let mut frame_ban_candidates: HashSet<u32> = HashSet::new();
        for &id in &frame_red_banned {
            if !picked_heroes.contains(&id) {
                frame_ban_candidates.insert(id);
            }
        }
        if unknown_topbar_slots == 0 {
            for &id in &frame_grayed {
                if !picked_heroes.contains(&id) {
                    frame_ban_candidates.insert(id);
                }
            }
        }

        // Remove any hero that actually got picked in the top bar from confirmed bans.
        self.confirmed_bans.retain(|id| !picked_heroes.contains(id));

        // Require 3 consecutive frames before confirming a ban (prevents transient mouse-hover/flash).
        let all_ids: Vec<u32> = self.ban_streak.keys().copied().collect();
        for id in all_ids {
            if !frame_ban_candidates.contains(&id) {
                self.ban_streak.remove(&id);
            }
        }
        for id in frame_ban_candidates {
            let cnt = self.ban_streak.entry(id).or_insert(0);
            *cnt = cnt.saturating_add(1);
            if *cnt >= 3 {
                self.confirmed_bans.insert(id);
            }
        }

        GridScanOutput {
            layout_name: Some(lock.name.clone()),
            banned_heroes: self.confirmed_bans_sorted(),
            unexplained_gray_heroes: unexplained_gray,
            search_filter_active: false,
            total_gray_or_banned: total_dimmed,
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
            if ml < 0.14 || ms < 0.16 {
                continue; // skip banned/grayed sample
            }
            bright_checked += 1;
            if self.score_hero_at_sub(grid_crop, x0, y0, cw, ch, hero_id) >= 0.58 {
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

    fn discover_layout(&self, grid_crop: &RgbaImage, crop_rect: NormRect) -> Option<LockedLayout> {
        let mut best_score = 0.0f32;
        let mut best_choice: Option<(usize, f32, f32, f32, f32)> = None;

        // Coarse search over candidate layouts and Panorama origin offsets (in 1920x1080 ref pixels).
        // Default `#HeroGrid` is at x=46, y=112..140 depending on header/category offset.
        for (li, cand) in self.candidates.iter().enumerate() {
            let sample = pick_spread_samples(&cand.cards, 18, &self.templates);
            if sample.len() < 10 {
                continue;
            }
            for &sy in &[0.92f32, 0.96, 1.00, 1.04] {
                for &sx in &[0.94f32, 0.98, 1.02, 1.06] {
                    for ox in [32.0f32, 44.0, 56.0, 68.0, 80.0, 96.0] {
                        for oy in [108.0f32, 120.0, 132.0, 144.0, 156.0, 170.0] {
                            let transform = LayoutTransform { ox, oy, sx, sy };
                            let (hits, mean_s) =
                                self.eval_sample(grid_crop, crop_rect, &sample, transform);
                            if hits >= 6 {
                                let combined = hits as f32 * 0.1 + mean_s;
                                if combined > best_score {
                                    best_score = combined;
                                    best_choice = Some((li, ox, oy, sx, sy));
                                }
                            }
                        }
                    }
                }
            }
        }

        let (li, mut ox, mut oy, mut sx, mut sy) = best_choice?;
        let cand = &self.candidates[li];
        let sample = pick_spread_samples(&cand.cards, 28, &self.templates);

        // Fine refinement (±8px in 2px steps, ±2% scale)
        let mut fine_best = best_score;
        let (base_ox, base_oy, base_sx, base_sy) = (ox, oy, sx, sy);
        for d_sy in [-0.02f32, 0.0, 0.02] {
            for d_sx in [-0.02f32, 0.0, 0.02] {
                for d_ox in [-8.0f32, -4.0, 0.0, 4.0, 8.0] {
                    for d_oy in [-8.0f32, -4.0, 0.0, 4.0, 8.0] {
                        let c_ox = base_ox + d_ox;
                        let c_oy = base_oy + d_oy;
                        let c_sx = base_sx + d_sx;
                        let c_sy = base_sy + d_sy;
                        let transform = LayoutTransform {
                            ox: c_ox,
                            oy: c_oy,
                            sx: c_sx,
                            sy: c_sy,
                        };
                        let (hits, mean_s) =
                            self.eval_sample(grid_crop, crop_rect, &sample, transform);
                        let combined = hits as f32 * 0.1 + mean_s;
                        if hits >= 8 && combined > fine_best {
                            fine_best = combined;
                            ox = c_ox;
                            oy = c_oy;
                            sx = c_sx;
                            sy = c_sy;
                        }
                    }
                }
            }
        }

        // Require strong confirmation (>= 10 matched cards & mean score >= 0.62) before locking.
        let transform = LayoutTransform { ox, oy, sx, sy };
        let (final_hits, final_mean) = self.eval_sample(grid_crop, crop_rect, &sample, transform);
        if final_hits < 10 || final_mean < 0.62 {
            return None;
        }

        let mut hero_rects: HashMap<u32, Vec<NormRect>> = HashMap::new();
        for c in &cand.cards {
            let nr = card_to_norm_rect(c, transform);
            hero_rects.entry(c.hero_id).or_default().push(nr);
        }
        let verify_sample: Vec<(u32, NormRect)> = sample
            .iter()
            .take(16)
            .map(|c| (c.hero_id, card_to_norm_rect(c, transform)))
            .collect();

        Some(LockedLayout {
            name: cand.name.clone(),
            hero_rects,
            verify_sample,
        })
    }

    fn eval_sample(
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
            if s >= 0.60 {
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
            let rex = (r - g.max(b)).max(0.0);
            if r > g + 0.09 && r > b + 0.09 && r > 0.14 {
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
    let mut buf = Vec::with_capacity(24 + templates.len() * (SNPIX * 8 + 32));
    buf.extend_from_slice(GRID_CACHE_MAGIC);
    buf.extend_from_slice(&fp.to_le_bytes());
    buf.extend_from_slice(&(templates.len() as u32).to_le_bytes());
    for (&hero_id, list) in templates {
        buf.extend_from_slice(&hero_id.to_le_bytes());
        buf.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for t in list {
            buf.extend_from_slice(&t.gray_scale.to_le_bytes());
            buf.extend_from_slice(&t.rgb_scale.to_le_bytes());
            buf.extend_from_slice(&t.ref_l.to_le_bytes());
            buf.extend_from_slice(&t.ref_sat.to_le_bytes());
            buf.extend_from_slice(&t.ref_red_excess.to_le_bytes());
            for &v in &t.gray {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &t.rgb {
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
    let tpl_bytes = 20 + SNPIX * 2 + SNPIX * 3 * 2;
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
            let ref_l = f32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().ok()?);
            let ref_sat = f32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().ok()?);
            let ref_red_excess = f32::from_le_bytes(bytes[pos + 16..pos + 20].try_into().ok()?);
            pos += 20;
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
            list.push(SelTemplate {
                gray_scale,
                rgb_scale,
                gray,
                rgb,
                ref_l,
                ref_sat,
                ref_red_excess,
            });
        }
        map.insert(hero_id, list);
    }
    Some(map)
}

/// Classifies a hero card using Valve's exact `hero_grid_new.vcss_c` color/brightness rules:
/// - `HeroCard.Banned`: `brightness: 0.3; saturation: 0.2; wash-color: #ff4444aa` + red slash
/// - `HeroCard.AlreadyPicked / .Unavailable`: `brightness: 0.2; saturation: 0; wash-color: #7ABCCEaa; opacity: 0.5`
fn classify_card_state(
    mean_l: f32,
    mean_sat: f32,
    red_excess: f32,
    red_frac: f32,
    rel_l: f32,
    sat_ratio: f32,
    ref_red_excess: f32,
) -> CardVisualState {
    // 1. Definite red-slashed Banned card: darkened AND clearly red-washed beyond hero's natural red
    if rel_l < 0.62
        && mean_l < 0.26
        && (red_frac >= 0.16 || red_excess > (ref_red_excess * 0.45 + 0.045))
    {
        return CardVisualState::BannedRed;
    }

    // 2. Grayed-out / Unavailable / AlreadyPicked card: heavily darkened AND desaturated
    if rel_l < 0.52 && mean_l < 0.21 && (mean_sat < 0.26 || sat_ratio < 0.55) {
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

/// Builds candidate HeroGrid layouts:
/// 1. User's custom layouts from `Steam\userdata\*\570\remote\cfg\hero_grid_config.json`
/// 2. Dota 2's built-in Default 4-Attribute layout (sorted by localized English name & Chinese name)
fn build_candidate_layouts(hero_db: &HeroDb) -> Vec<CandidateLayout> {
    let mut out = Vec::new();

    // 1. Custom configs from user's Steam userdata
    for cfg in vpk::load_custom_hero_grids() {
        let cards = layout_custom_config(&cfg);
        if cards.len() >= 60 {
            out.push(CandidateLayout {
                name: format!("自定义: {}", cfg.config_name),
                cards,
            });
        }
    }

    // 2. Default 4-Attribute preset (Strength, Agility, Intelligence, Universal)
    // Valve's `ConfigPreset_Attributes`: 4 columns across 1204x640, Balance(all)=20%, others=26.67% each.
    let mut str_h: Vec<u32> = Vec::new();
    let mut agi_h: Vec<u32> = Vec::new();
    let mut int_h: Vec<u32> = Vec::new();
    let mut all_h: Vec<u32> = Vec::new();
    for h in hero_db.heroes.values() {
        match h.primary_attr.as_str() {
            "str" => str_h.push(h.id),
            "agi" => agi_h.push(h.id),
            "int" => int_h.push(h.id),
            _ => all_h.push(h.id),
        }
    }
    // Sort by localized English name (Valve's default alphabetical sort in HeroGrid)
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
    sort_en(&mut str_h);
    sort_en(&mut agi_h);
    sort_en(&mut int_h);
    sort_en(&mut all_h);

    let default_cfg = CustomHeroGridConfig {
        config_name: "默认属性网格".to_string(),
        categories: vec![
            CustomHeroGridCategory {
                x_position: 0.0,
                y_position: 0.0,
                width: 316.0,
                height: 620.0,
                hero_ids: str_h,
            },
            CustomHeroGridCategory {
                x_position: 320.0,
                y_position: 0.0,
                width: 316.0,
                height: 620.0,
                hero_ids: agi_h,
            },
            CustomHeroGridCategory {
                x_position: 640.0,
                y_position: 0.0,
                width: 316.0,
                height: 620.0,
                hero_ids: int_h,
            },
            CustomHeroGridCategory {
                x_position: 960.0,
                y_position: 0.0,
                width: 240.0,
                height: 620.0,
                hero_ids: all_h,
            },
        ],
    };
    let def_cards = layout_custom_config(&default_cfg);
    if def_cards.len() >= 80 {
        out.push(CandidateLayout {
            name: "默认属性布局".to_string(),
            cards: def_cards,
        });
    }

    out
}

/// Computes Valve Panorama `flow-children: right-wrap; overflow: squish squish` card boxes
/// inside every category of a HeroGrid config (`HeroCard: 51x83`, `#HeroImage: margin 4px`).
fn layout_custom_config(cfg: &CustomHeroGridConfig) -> Vec<GridCardBox> {
    const BASE_CARD_W: f32 = 51.0;
    const BASE_CARD_H: f32 = 83.0;
    const HEADER_H: f32 = 22.0;
    const PAD: f32 = 4.0;
    const IMG_MARGIN: f32 = 4.0;

    let mut cards = Vec::new();
    for cat in &cfg.categories {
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

    #[test]
    fn classifies_banned_red_vs_grayed_vs_available() {
        // Available bright card
        assert_eq!(
            classify_card_state(0.36, 0.45, 0.04, 0.02, 1.0, 1.0, 0.04),
            CardVisualState::Available
        );
        // Red-slashed banned card (`brightness: 0.3; wash-color: #ff4444aa`)
        assert_eq!(
            classify_card_state(0.11, 0.38, 0.14, 0.28, 0.32, 0.80, 0.04),
            CardVisualState::BannedRed
        );
        // Grayed-out unavailable/picked card (`brightness: 0.2; saturation: 0; wash: #7ABCCE`)
        assert_eq!(
            classify_card_state(0.09, 0.12, 0.00, 0.00, 0.28, 0.25, 0.04),
            CardVisualState::GrayedOut
        );
        // Naturally dark hero (Shadow Fiend) that is STILL AVAILABLE
        assert_eq!(
            classify_card_state(0.15, 0.35, 0.03, 0.02, 0.98, 0.96, 0.03),
            CardVisualState::Available
        );
        // Naturally red hero (Axe) that is STILL AVAILABLE
        assert_eq!(
            classify_card_state(0.34, 0.55, 0.22, 0.40, 1.00, 1.00, 0.22),
            CardVisualState::Available
        );
    }
}
