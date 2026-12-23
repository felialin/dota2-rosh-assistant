//! Passive enemy item inspection loop, masked item icon matcher, component omen tracker,
//! consumable delta anti-smoke alerts, and low-noise `待查` inspection prompting.
//!
//! Pure external read-only workflow:
//! - Default `SideQueryPanel` mode (`dota_hud_new_query_panel 0`): watches the right-side
//!   6-slot unit query panel when the player clicks an enemy top-bar portrait (zero control
//!   disruption; never overrides the player's bottom HUD).
//! - Optional `BottomConsole` mode (`dota_hud_new_query_panel 1`): watches 6 main + 3 backpack
//!   + 1 neutral slot when the bottom console displays an enemy hero.
//! - Never clicks or automates any game input.

use crate::config::{AppConfig, Position, UnitQueryPanelMode};
use image::imageops::{resize, FilterType};
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

const ITEM_TW: u32 = 28;
const ITEM_TH: u32 = 20;
const PORT_TW: u32 = 32;
const PORT_TH: u32 = 24;

// ============================================================================
// Core Item Catalog & Enemy Item Intel State Machine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyItemCategory {
    CatchAndInitiate,
    DefensiveSave,
    FarmAndGlobal,
    ComponentOmen,
    ConsumableIntel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyItemSpec {
    pub slug: String,
    pub zh_short: String,
    pub category: KeyItemCategory,
    pub catch_threat_mult: f32,
    pub reach_bonus_world: f32,
    #[serde(default)]
    pub builds_into: Vec<String>,
    #[serde(default)]
    pub countered_by_self_dispel: bool,
    #[serde(default)]
    pub countered_by_self_bkb: bool,
    #[serde(default)]
    pub default_timing_sec: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ItemIntelStatus {
    /// Not yet inspected, but within D2PT/signature expected completion window.
    TimingPrior {
        expected_clock: i32,
        prior_prob: f32,
    },
    /// Saw key precursor component(s) during inspection (e.g. Oblivion Staff -> Orchid).
    ComponentOmen {
        component_slugs: Vec<String>,
        seen_at_clock: i32,
    },
    /// Confirmed held by passive query inspection or manual toggle.
    Confirmed { seen_at_clock: i32, manual: bool },
    /// Recently inspected and confirmed NOT owned yet; suppresses false TimingPrior alarms.
    ConfirmedAbsent {
        checked_at_clock: i32,
        suppress_until_clock: i32,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsumableSnapshot {
    pub checked_at_clock: i32,
    pub smoke_count: u8,
    pub obs_count: u8,
    pub sentry_count: u8,
    pub has_gem: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConsumableDeltaAlert {
    SmokeUsedSuspected {
        hero_id: u32,
        delta_secs: i32,
        clock_time: i32,
    },
    WardPlacedSuspected {
        hero_id: u32,
        delta_secs: i32,
        clock_time: i32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum InspectPromptReason {
    EnteredKeyItemWindow { item_slug: String },
    StaleIntelReappeared { stale_secs: u32 },
    SupportHadSmoke,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemyItemIntel {
    pub hero_id: u32,
    pub assigned_pos: Position,
    pub last_inspected_clock: Option<i32>,
    pub key_items: HashMap<String, ItemIntelStatus>,
    pub last_consumables: Option<ConsumableSnapshot>,
    pub needs_inspect: Option<InspectPromptReason>,
    /// Tracks whether the hero died since our previous inspection to prevent false smoke deltas.
    pub died_since_last_inspect: bool,
}

impl EnemyItemIntel {
    fn new(hero_id: u32, assigned_pos: Position) -> Self {
        Self {
            hero_id,
            assigned_pos,
            last_inspected_clock: None,
            key_items: HashMap::new(),
            last_consumables: None,
            needs_inspect: None,
            died_since_last_inspect: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InspectionCommitResult {
    pub hero_id: u32,
    pub matched_slugs: Vec<String>,
    pub newly_confirmed: Vec<String>,
    pub suppressed_priors: Vec<String>,
    pub delta_alerts: Vec<ConsumableDeltaAlert>,
}

/// Manages enemy item states, D2PT timing priors, 75-second false-positive suppression,
/// consumable delta detection, and low-noise `待查` prompting across all 5 enemy heroes.
pub struct EnemyItemStore {
    pub catalog: HashMap<String, KeyItemSpec>,
    pub enemies: HashMap<u32, EnemyItemIntel>,
    pub recent_delta_alerts: Vec<ConsumableDeltaAlert>,
}

impl EnemyItemStore {
    pub fn new(catalog_specs: &[KeyItemSpec]) -> Self {
        let catalog = catalog_specs
            .iter()
            .map(|s| (s.slug.clone(), s.clone()))
            .collect();
        Self {
            catalog,
            enemies: HashMap::new(),
            recent_delta_alerts: Vec::new(),
        }
    }

    pub fn register_enemy(
        &mut self,
        hero_id: u32,
        assigned_pos: Position,
        signature_items: &[String],
        d2pt_timings: &[(String, i32)],
    ) {
        let mut intel = EnemyItemIntel::new(hero_id, assigned_pos);
        let mut seeded: HashSet<String> = HashSet::new();

        // 1. Prefer real D2PT/STRATZ timings when available from draft handoff
        for (slug, expected_sec) in d2pt_timings {
            if let Some(spec) = self.catalog.get(slug) {
                if matches!(
                    spec.category,
                    KeyItemCategory::CatchAndInitiate
                        | KeyItemCategory::DefensiveSave
                        | KeyItemCategory::FarmAndGlobal
                ) && seeded.insert(slug.clone())
                {
                    intel.key_items.insert(
                        slug.clone(),
                        ItemIntelStatus::TimingPrior {
                            expected_clock: (*expected_sec).max(300),
                            prior_prob: 0.0,
                        },
                    );
                }
            }
        }

        // 2. Fallback to curated hero signature spikes
        for slug in signature_items {
            if seeded.contains(slug) {
                continue;
            }
            if let Some(spec) = self.catalog.get(slug) {
                if spec.default_timing_sec > 0 {
                    seeded.insert(slug.clone());
                    intel.key_items.insert(
                        slug.clone(),
                        ItemIntelStatus::TimingPrior {
                            expected_clock: spec.default_timing_sec,
                            prior_prob: 0.0,
                        },
                    );
                }
            }
        }

        self.enemies.insert(hero_id, intel);
    }

    /// Updates logistic probability curves on uninspected `TimingPrior` items and expires
    /// `ConfirmedAbsent` suppression windows once `clock_time >= suppress_until_clock`.
    pub fn tick_timing_windows(&mut self, clock_time: i32) {
        for intel in self.enemies.values_mut() {
            let mut to_restore: Vec<(String, i32)> = Vec::new();
            for (slug, st) in intel.key_items.iter_mut() {
                match st {
                    ItemIntelStatus::TimingPrior {
                        expected_clock,
                        prior_prob,
                    } => {
                        let dt = (clock_time - *expected_clock) as f32;
                        if dt < -120.0 {
                            *prior_prob = 0.0;
                        } else {
                            // Logistic ramp: ~0.15 at -90s, 0.50 at expected, ~0.85 at +120s
                            let prob = 1.0 / (1.0 + (-dt / 65.0).exp());
                            *prior_prob = prob.clamp(0.0, 0.88);
                        }
                    }
                    ItemIntelStatus::ConfirmedAbsent {
                        suppress_until_clock,
                        ..
                    } if clock_time >= *suppress_until_clock => {
                        if let Some(spec) = self.catalog.get(slug) {
                            if spec.default_timing_sec > 0 {
                                to_restore.push((slug.clone(), spec.default_timing_sec));
                            }
                        }
                    }
                    _ => {}
                }
            }
            for (slug, exp_sec) in to_restore {
                let dt = (clock_time - exp_sec) as f32;
                let prob = (1.0 / (1.0 + (-dt / 65.0).exp())).clamp(0.0, 0.82);
                intel.key_items.insert(
                    slug,
                    ItemIntelStatus::TimingPrior {
                        expected_clock: exp_sec,
                        prior_prob: prob,
                    },
                );
            }
        }
        // Expire old delta alerts older than 45 seconds
        self.recent_delta_alerts.retain(|a| {
            let t = match a {
                ConsumableDeltaAlert::SmokeUsedSuspected { clock_time: ct, .. }
                | ConsumableDeltaAlert::WardPlacedSuspected { clock_time: ct, .. } => *ct,
            };
            clock_time - t <= 45
        });
    }

    pub fn on_enemy_died(&mut self, hero_id: u32) {
        if let Some(intel) = self.enemies.get_mut(&hero_id) {
            intel.died_since_last_inspect = true;
            intel.needs_inspect = None;
        }
    }

    /// Evaluates whether a freshly visible enemy should display the lightweight `待查` badge.
    pub fn on_enemy_reappeared(&mut self, hero_id: u32, clock_time: i32) {
        if clock_time < 300 {
            return;
        }
        let Some(intel) = self.enemies.get_mut(&hero_id) else {
            return;
        };
        let is_high_prio_role = matches!(
            intel.assigned_pos,
            Position::Safe | Position::Mid | Position::Off
        );

        // Priority 1: Support or initiator was holding Smoke last inspection
        if let Some(cons) = &intel.last_consumables {
            if cons.smoke_count > 0 && clock_time - cons.checked_at_clock >= 20 {
                intel.needs_inspect = Some(InspectPromptReason::SupportHadSmoke);
                return;
            }
        }

        // Priority 2: Entered key catch/defensive timing window and not confirmed or suppressed
        for (slug, status) in &intel.key_items {
            if let ItemIntelStatus::TimingPrior {
                expected_clock,
                prior_prob,
            } = status
            {
                let is_spike = self
                    .catalog
                    .get(slug)
                    .map(|s| {
                        matches!(
                            s.category,
                            KeyItemCategory::CatchAndInitiate | KeyItemCategory::DefensiveSave
                        )
                    })
                    .unwrap_or(false);
                if is_spike && (*prior_prob >= 0.35 || clock_time >= *expected_clock - 60) {
                    intel.needs_inspect = Some(InspectPromptReason::EnteredKeyItemWindow {
                        item_slug: slug.clone(),
                    });
                    return;
                }
            }
        }

        // Priority 3: Core hero hasn't been inspected for > 90s
        if is_high_prio_role {
            let stale = intel
                .last_inspected_clock
                .map(|c| (clock_time - c).max(0) as u32)
                .unwrap_or(clock_time.max(0) as u32);
            if stale >= 90 {
                intel.needs_inspect =
                    Some(InspectPromptReason::StaleIntelReappeared { stale_secs: stale });
            }
        }
    }

    /// Commits a passive inspection snapshot of `seen_slugs` (from SideQueryPanel 6 slots
    /// or BottomConsole 6+3+1 slots) for `hero_id`.
    pub fn apply_inspection_snapshot(
        &mut self,
        hero_id: u32,
        seen_slugs: &[String],
        clock_time: i32,
    ) -> Option<InspectionCommitResult> {
        let intel = self.enemies.get_mut(&hero_id)?;
        let seen_set: HashSet<&str> = seen_slugs.iter().map(|s| s.as_str()).collect();

        let mut newly_confirmed = Vec::new();
        let mut suppressed_priors = Vec::new();

        // 1. Confirm directly seen completed items & record component omens
        for slug in seen_slugs {
            let Some(spec) = self.catalog.get(slug) else {
                continue;
            };
            match spec.category {
                KeyItemCategory::CatchAndInitiate
                | KeyItemCategory::DefensiveSave
                | KeyItemCategory::FarmAndGlobal => {
                    let was_confirmed = matches!(
                        intel.key_items.get(slug),
                        Some(ItemIntelStatus::Confirmed { .. })
                    );
                    intel.key_items.insert(
                        slug.clone(),
                        ItemIntelStatus::Confirmed {
                            seen_at_clock: clock_time,
                            manual: false,
                        },
                    );
                    if !was_confirmed {
                        newly_confirmed.push(slug.clone());
                    }
                }
                KeyItemCategory::ComponentOmen => {
                    for target_slug in &spec.builds_into {
                        let already_confirmed = matches!(
                            intel.key_items.get(target_slug),
                            Some(ItemIntelStatus::Confirmed { .. })
                        );
                        if !already_confirmed {
                            let entry =
                                intel
                                    .key_items
                                    .entry(target_slug.clone())
                                    .or_insert_with(|| ItemIntelStatus::ComponentOmen {
                                        component_slugs: Vec::new(),
                                        seen_at_clock: clock_time,
                                    });
                            match entry {
                                ItemIntelStatus::ComponentOmen {
                                    component_slugs,
                                    seen_at_clock,
                                } => {
                                    if !component_slugs.contains(slug) {
                                        component_slugs.push(slug.clone());
                                    }
                                    *seen_at_clock = clock_time;
                                }
                                ItemIntelStatus::TimingPrior { .. }
                                | ItemIntelStatus::ConfirmedAbsent { .. } => {
                                    *entry = ItemIntelStatus::ComponentOmen {
                                        component_slugs: vec![slug.clone()],
                                        seen_at_clock: clock_time,
                                    };
                                }
                                ItemIntelStatus::Confirmed { .. } => {}
                            }
                        }
                    }
                }
                KeyItemCategory::ConsumableIntel => {}
            }
        }

        // 2. False-positive suppression: TimingPrior items absent from this inspection enter 75s cooldown
        let prior_slugs: Vec<String> = intel
            .key_items
            .iter()
            .filter_map(|(k, v)| {
                matches!(v, ItemIntelStatus::TimingPrior { .. }).then_some(k.clone())
            })
            .collect();
        for pslug in prior_slugs {
            if !seen_set.contains(pslug.as_str()) {
                // Also don't suppress if we just spotted its upgraded version (e.g., bloodthorn for orchid)
                let upgraded_seen = self
                    .catalog
                    .get(&pslug)
                    .map(|s| s.builds_into.iter().any(|u| seen_set.contains(u.as_str())))
                    .unwrap_or(false);
                if !upgraded_seen {
                    intel.key_items.insert(
                        pslug.clone(),
                        ItemIntelStatus::ConfirmedAbsent {
                            checked_at_clock: clock_time,
                            suppress_until_clock: clock_time + 75,
                        },
                    );
                    suppressed_priors.push(pslug);
                }
            }
        }

        // 3. Consumable delta detection (Smoke / Observer Ward disappearance within 120s without dying)
        let curr_cons = ConsumableSnapshot {
            checked_at_clock: clock_time,
            smoke_count: seen_slugs
                .iter()
                .filter(|s| s.as_str() == "smoke_of_deceit")
                .count()
                .min(u8::MAX as usize) as u8,
            obs_count: seen_slugs
                .iter()
                .filter(|s| s.as_str() == "ward_observer" || s.as_str() == "ward_dispenser")
                .count()
                .min(u8::MAX as usize) as u8,
            sentry_count: seen_slugs
                .iter()
                .filter(|s| s.as_str() == "ward_sentry" || s.as_str() == "ward_dispenser")
                .count()
                .min(u8::MAX as usize) as u8,
            has_gem: seen_set.contains("gem"),
        };

        let mut delta_alerts = Vec::new();
        if let Some(prev) = &intel.last_consumables {
            let dt = clock_time - prev.checked_at_clock;
            if dt > 0 && dt <= 120 && !intel.died_since_last_inspect {
                if prev.smoke_count > curr_cons.smoke_count {
                    delta_alerts.push(ConsumableDeltaAlert::SmokeUsedSuspected {
                        hero_id,
                        delta_secs: dt,
                        clock_time,
                    });
                }
                if prev.obs_count > curr_cons.obs_count {
                    delta_alerts.push(ConsumableDeltaAlert::WardPlacedSuspected {
                        hero_id,
                        delta_secs: dt,
                        clock_time,
                    });
                }
            }
        }

        intel.last_consumables = Some(curr_cons);
        intel.last_inspected_clock = Some(clock_time);
        intel.needs_inspect = None;
        intel.died_since_last_inspect = false;

        self.recent_delta_alerts.extend(delta_alerts.clone());

        Some(InspectionCommitResult {
            hero_id,
            matched_slugs: seen_slugs.to_vec(),
            newly_confirmed,
            suppressed_priors,
            delta_alerts,
        })
    }

    /// Manual user toggle (via Ctrl+F6 unlocked overlay click): cycles Confirmed <-> ConfirmedAbsent.
    pub fn manual_toggle_item(&mut self, hero_id: u32, slug: &str, clock_time: i32) {
        let Some(intel) = self.enemies.get_mut(&hero_id) else {
            return;
        };
        let is_confirmed = matches!(
            intel.key_items.get(slug),
            Some(ItemIntelStatus::Confirmed { .. })
        );
        if is_confirmed {
            intel.key_items.insert(
                slug.to_string(),
                ItemIntelStatus::ConfirmedAbsent {
                    checked_at_clock: clock_time,
                    suppress_until_clock: clock_time + 120,
                },
            );
        } else {
            intel.key_items.insert(
                slug.to_string(),
                ItemIntelStatus::Confirmed {
                    seen_at_clock: clock_time,
                    manual: true,
                },
            );
        }
    }
}

// ============================================================================
// Masked Quantized ZNCC Item & Query Portrait Matchers
// ============================================================================

fn item_slot_active_mask() -> &'static [(u16, f32)] {
    static MASK: OnceLock<Vec<(u16, f32)>> = OnceLock::new();
    MASK.get_or_init(|| {
        let mut out = Vec::new();
        for y in 0..ITEM_TH {
            let fy = y as f32 / (ITEM_TH - 1) as f32;
            for x in 0..ITEM_TW {
                let fx = x as f32 / (ITEM_TW - 1) as f32;
                // Exclude outer border bevel, bottom-left mana cost tag, and bottom-right stack/charge digits
                let keep = (0.08..=0.92).contains(&fx)
                    && (0.08..=0.90).contains(&fy)
                    && !(fx <= 0.36 && fy >= 0.72)
                    && !(fx >= 0.62 && fy >= 0.64);
                if keep {
                    let w = if (0.20..=0.80).contains(&fx) && (0.18..=0.72).contains(&fy) {
                        1.2
                    } else {
                        1.0
                    };
                    out.push(((y * ITEM_TW + x) as u16, w));
                }
            }
        }
        out
    })
}

fn portrait_sentinel_active_mask() -> &'static [(u16, f32)] {
    static MASK: OnceLock<Vec<(u16, f32)>> = OnceLock::new();
    MASK.get_or_init(|| {
        let mut out = Vec::new();
        for y in 0..PORT_TH {
            let fy = y as f32 / (PORT_TH - 1) as f32;
            for x in 0..PORT_TW {
                let fx = x as f32 / (PORT_TW - 1) as f32;
                if (0.10..=0.90).contains(&fx) && (0.10..=0.82).contains(&fy) {
                    out.push(((y * PORT_TW + x) as u16, 1.0));
                }
            }
        }
        out
    })
}

#[derive(Clone)]
struct QuantizedMaskedVec {
    gray_scale: f32,
    rgb_scale: f32,
    gray: Vec<i16>,
    rgb: Vec<i16>,
}

fn quantize_unit(src: &[f32]) -> (f32, Vec<i16>) {
    let max_abs = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if max_abs <= 1e-12 {
        return (0.0, vec![0i16; src.len()]);
    }
    let scale = max_abs / 32767.0;
    let inv = 32767.0 / max_abs;
    let q = src
        .iter()
        .map(|&v| (v * inv).round().clamp(-32767.0, 32767.0) as i16)
        .collect();
    (scale, q)
}

impl QuantizedMaskedVec {
    fn from_rgba(img: &RgbaImage, tw: u32, th: u32, mask: &[(u16, f32)]) -> Option<Self> {
        let small = if img.width() == tw && img.height() == th {
            std::borrow::Cow::Borrowed(img)
        } else {
            std::borrow::Cow::Owned(resize(img, tw, th, FilterType::Triangle))
        };
        let raw = small.as_raw();
        let n = mask.len();
        if n < 16 {
            return None;
        }
        let mut g = Vec::with_capacity(n);
        let mut rgb = Vec::with_capacity(n * 3);
        let mut w_sum = 0.0f32;
        let mut g_sum = 0.0f32;
        let mut r_sum = 0.0f32;
        let mut gr_sum = 0.0f32;
        let mut b_sum = 0.0f32;

        for &(idx, w) in mask {
            let p = (idx as usize) * 4;
            let r = raw[p] as f32;
            let gr = raw[p + 1] as f32;
            let b = raw[p + 2] as f32;
            let luma = 0.299 * r + 0.587 * gr + 0.114 * b;
            g.push(luma);
            rgb.push(r);
            rgb.push(gr);
            rgb.push(b);
            w_sum += w;
            g_sum += luma * w;
            r_sum += r * w;
            gr_sum += gr * w;
            b_sum += b * w;
        }
        let gm = g_sum / w_sum;
        let rm = r_sum / w_sum;
        let grm = gr_sum / w_sum;
        let bm = b_sum / w_sum;

        let mut g_n2 = 0.0f32;
        let mut rgb_n2 = 0.0f32;
        for (i, &(_, w)) in mask.iter().enumerate() {
            let sw = w.sqrt();
            let gv = (g[i] - gm) * sw;
            g[i] = gv;
            g_n2 += gv * gv;

            let rv = (rgb[i * 3] - rm) * sw;
            let grv = (rgb[i * 3 + 1] - grm) * sw;
            let bv = (rgb[i * 3 + 2] - bm) * sw;
            rgb[i * 3] = rv;
            rgb[i * 3 + 1] = grv;
            rgb[i * 3 + 2] = bv;
            rgb_n2 += rv * rv + grv * grv + bv * bv;
        }
        // Reject dark/flat empty slots
        if g_n2 < 120.0 || rgb_n2 < 360.0 {
            return None;
        }
        let gi = 1.0 / g_n2.sqrt();
        let ri = 1.0 / rgb_n2.sqrt();
        for v in &mut g {
            *v *= gi;
        }
        for v in &mut rgb {
            *v *= ri;
        }
        let (gray_scale, gray) = quantize_unit(&g);
        let (rgb_scale, rgb) = quantize_unit(&rgb);
        Some(Self {
            gray_scale,
            rgb_scale,
            gray,
            rgb,
        })
    }

    fn score(&self, other: &Self) -> f32 {
        let mut gd = 0.0f32;
        for (&a, &b) in self.gray.iter().zip(other.gray.iter()) {
            gd += (a as f32) * (b as f32);
        }
        gd *= self.gray_scale * other.gray_scale;

        let mut rd = 0.0f32;
        for (&a, &b) in self.rgb.iter().zip(other.rgb.iter()) {
            rd += (a as f32) * (b as f32);
        }
        rd *= self.rgb_scale * other.rgb_scale;

        0.65 * rd + 0.35 * gd
    }
}

/// Fast masked ZNCC matcher over the ~60 monitored 7.42a item icons.
pub struct ItemIconMatcher {
    templates: Vec<(String, QuantizedMaskedVec)>,
}

impl ItemIconMatcher {
    pub fn load_from_cache() -> Self {
        let dir = AppConfig::item_icons_dir();
        let mut templates = Vec::new();
        let mask = item_slot_active_mask();
        if let Ok(entries) = fs::read_dir(dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) != Some("png") {
                    continue;
                }
                let Some(slug) = p.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if let Ok(img) = image::open(&p) {
                    if let Some(fv) =
                        QuantizedMaskedVec::from_rgba(&img.to_rgba8(), ITEM_TW, ITEM_TH, mask)
                    {
                        templates.push((slug.to_string(), fv));
                    }
                }
            }
        }
        Self { templates }
    }

    pub fn from_in_memory(items: &[(String, RgbaImage)]) -> Self {
        let mask = item_slot_active_mask();
        let mut templates = Vec::new();
        for (slug, img) in items {
            if let Some(fv) = QuantizedMaskedVec::from_rgba(img, ITEM_TW, ITEM_TH, mask) {
                templates.push((slug.clone(), fv));
            }
        }
        Self { templates }
    }

    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// Matches a single inventory slot crop against monitored items.
    /// Returns `Some((slug, score))` if non-empty and above threshold (`0.60`).
    pub fn match_slot(&self, slot_crop: &RgbaImage) -> Option<(String, f32)> {
        if is_empty_item_slot(slot_crop) || self.templates.is_empty() {
            return None;
        }
        let mask = item_slot_active_mask();
        let fv = QuantizedMaskedVec::from_rgba(slot_crop, ITEM_TW, ITEM_TH, mask)?;
        let mut best: Option<(&str, f32)> = None;
        let mut second = -1.0f32;
        for (slug, tpl) in &self.templates {
            let sc = fv.score(tpl);
            if best.map(|b| sc > b.1).unwrap_or(true) {
                if let Some(prev) = best {
                    second = second.max(prev.1);
                }
                best = Some((slug.as_str(), sc));
            } else if sc > second {
                second = sc;
            }
        }
        let (slug, score) = best?;
        let margin = score - second;
        if score >= 0.60 && (margin >= 0.035 || score >= 0.80) {
            Some((slug.to_string(), score))
        } else {
            None
        }
    }
}

/// Rejects dark, low-contrast empty Dota 2 item slots before running ZNCC.
pub fn is_empty_item_slot(crop: &RgbaImage) -> bool {
    let w = crop.width();
    let h = crop.height();
    if w < 8 || h < 8 {
        return true;
    }
    let mut sum = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut cnt = 0.0f32;
    for y in (h / 5)..((h * 4) / 5) {
        for x in (w / 5)..((w * 4) / 5) {
            let p = crop.get_pixel(x, y);
            let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            sum += l;
            sum2 += l * l;
            cnt += 1.0;
        }
    }
    if cnt <= 0.0 {
        return true;
    }
    let mean = sum / cnt;
    let var = (sum2 / cnt - mean * mean).max(0.0);
    mean < 24.0 && var < 110.0
}

/// 5-enemy query portrait sentinel: identifies which of the 5 enemy heroes is open in the
/// SideQueryPanel (default) or BottomConsole override.
pub struct EnemyItemInspector {
    pub mode: UnitQueryPanelMode,
    enemy_portraits: Vec<(u32, QuantizedMaskedVec)>,
    pub item_matcher: ItemIconMatcher,
}

impl EnemyItemInspector {
    pub fn load_for_enemies(mode: UnitQueryPanelMode, enemy_hero_ids: &[u32]) -> Self {
        let mask = portrait_sentinel_active_mask();
        let wanted: HashSet<u32> = enemy_hero_ids
            .iter()
            .copied()
            .filter(|&id| id > 0)
            .collect();
        let mut enemy_portraits = Vec::new();

        // Load only the 5 active enemies from vertical selection portraits (best match for
        // SideQueryPanel/BottomConsole 3D portraits) + VPK/Steam/Custom portrait directories.
        let dirs: [PathBuf; 4] = [
            AppConfig::selection_templates_dir(),
            AppConfig::vpk_templates_dir(),
            AppConfig::templates_dir(),
            AppConfig::custom_templates_dir(),
        ];
        for dir in dirs {
            let Ok(entries) = fs::read_dir(dir) else {
                continue;
            };
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) != Some("png") {
                    continue;
                }
                let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some(id_str) = stem.split('_').next() else {
                    continue;
                };
                let Ok(hid) = id_str.parse::<u32>() else {
                    continue;
                };
                if !wanted.contains(&hid) {
                    continue;
                }
                if let Ok(img) = image::open(&p) {
                    if let Some(fv) =
                        QuantizedMaskedVec::from_rgba(&img.to_rgba8(), PORT_TW, PORT_TH, mask)
                    {
                        enemy_portraits.push((hid, fv));
                    }
                }
            }
        }

        Self {
            mode,
            enemy_portraits,
            item_matcher: ItemIconMatcher::load_from_cache(),
        }
    }

    pub fn from_in_memory(
        mode: UnitQueryPanelMode,
        portraits: &[(u32, RgbaImage)],
        item_matcher: ItemIconMatcher,
    ) -> Self {
        let mask = portrait_sentinel_active_mask();
        let mut enemy_portraits = Vec::new();
        for (hid, img) in portraits {
            if let Some(fv) = QuantizedMaskedVec::from_rgba(img, PORT_TW, PORT_TH, mask) {
                enemy_portraits.push((*hid, fv));
            }
        }
        Self {
            mode,
            enemy_portraits,
            item_matcher,
        }
    }

    /// Checks whether the unit query portrait currently displays one of the 5 enemy heroes.
    pub fn detect_inspected_enemy(&self, portrait_crop: &RgbaImage) -> Option<(u32, f32)> {
        if self.enemy_portraits.is_empty() {
            return None;
        }
        let mask = portrait_sentinel_active_mask();
        let fv = QuantizedMaskedVec::from_rgba(portrait_crop, PORT_TW, PORT_TH, mask)?;
        let mut best_by_hero: HashMap<u32, f32> = HashMap::new();
        for (hid, tpl) in &self.enemy_portraits {
            let sc = fv.score(tpl);
            best_by_hero
                .entry(*hid)
                .and_modify(|cur| {
                    if sc > *cur {
                        *cur = sc;
                    }
                })
                .or_insert(sc);
        }
        let mut ranked: Vec<(u32, f32)> = best_by_hero.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (top_id, top_sc) = *ranked.first()?;
        let second_sc = ranked.get(1).map(|x| x.1).unwrap_or(-1.0);
        if top_sc >= 0.44 && (top_sc - second_sc >= 0.045 || top_sc >= 0.68) {
            Some((top_id, top_sc))
        } else {
            None
        }
    }

    /// Runs the complete passive inspection cycle when the player clicks an enemy top-bar portrait.
    /// In default `SideQueryPanel` mode, expects 6 main item slot crops; in `BottomConsole` mode,
    /// accepts up to 10 crops (6 main + 3 backpack + 1 neutral).
    pub fn inspect_and_commit(
        &self,
        portrait_crop: &RgbaImage,
        item_slot_crops: &[&RgbaImage],
        store: &mut EnemyItemStore,
        clock_time: i32,
    ) -> Option<InspectionCommitResult> {
        let (hero_id, _conf) = self.detect_inspected_enemy(portrait_crop)?;
        let max_slots = match self.mode {
            UnitQueryPanelMode::SideQueryPanel => 6,
            UnitQueryPanelMode::BottomConsole => 10,
        };
        let mut seen_slugs = Vec::new();
        for crop in item_slot_crops.iter().take(max_slots) {
            if let Some((slug, _sc)) = self.item_matcher.match_slot(crop) {
                seen_slugs.push(slug);
            }
        }
        store.apply_inspection_snapshot(hero_id, &seen_slugs, clock_time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn sample_catalog() -> Vec<KeyItemSpec> {
        vec![
            KeyItemSpec {
                slug: "blink".to_string(),
                zh_short: "跳".to_string(),
                category: KeyItemCategory::CatchAndInitiate,
                catch_threat_mult: 1.75,
                reach_bonus_world: 1200.0,
                builds_into: vec![],
                countered_by_self_dispel: false,
                countered_by_self_bkb: false,
                default_timing_sec: 720,
            },
            KeyItemSpec {
                slug: "orchid".to_string(),
                zh_short: "紫苑".to_string(),
                category: KeyItemCategory::CatchAndInitiate,
                catch_threat_mult: 1.90,
                reach_bonus_world: 600.0,
                builds_into: vec![],
                countered_by_self_dispel: true,
                countered_by_self_bkb: true,
                default_timing_sec: 840,
            },
            KeyItemSpec {
                slug: "oblivion_staff".to_string(),
                zh_short: "空明".to_string(),
                category: KeyItemCategory::ComponentOmen,
                catch_threat_mult: 1.0,
                reach_bonus_world: 0.0,
                builds_into: vec!["orchid".to_string()],
                countered_by_self_dispel: false,
                countered_by_self_bkb: false,
                default_timing_sec: 600,
            },
            KeyItemSpec {
                slug: "smoke_of_deceit".to_string(),
                zh_short: "雾".to_string(),
                category: KeyItemCategory::ConsumableIntel,
                catch_threat_mult: 1.15,
                reach_bonus_world: 0.0,
                builds_into: vec![],
                countered_by_self_dispel: false,
                countered_by_self_bkb: false,
                default_timing_sec: 300,
            },
            KeyItemSpec {
                slug: "ward_observer".to_string(),
                zh_short: "假眼".to_string(),
                category: KeyItemCategory::ConsumableIntel,
                catch_threat_mult: 1.0,
                reach_bonus_world: 0.0,
                builds_into: vec![],
                countered_by_self_dispel: false,
                countered_by_self_bkb: false,
                default_timing_sec: 0,
            },
        ]
    }

    #[test]
    fn inspection_confirms_items_omits_suppress_false_priors_and_detects_smoke_delta() {
        let mut store = EnemyItemStore::new(&sample_catalog());
        // Axe (Pos 3) expected blink at 12:00 (720s); Storm (Pos 2) expected orchid at 14:00 (840s); Lion (Pos 4)
        store.register_enemy(2, Position::Off, &["blink".to_string()], &[]);
        store.register_enemy(17, Position::Mid, &["orchid".to_string()], &[]);
        store.register_enemy(26, Position::SoftSupport, &[], &[]);

        store.tick_timing_windows(740);
        // Axe reappears inside Blink window -> triggers lightweight inspect prompt
        store.on_enemy_reappeared(2, 740);
        assert!(matches!(
            store.enemies[&2].needs_inspect,
            Some(InspectPromptReason::EnteredKeyItemWindow { .. })
        ));

        // Player clicks Axe top-bar portrait -> Axe does NOT have Blink yet -> 75s suppression!
        let res_absent = store
            .apply_inspection_snapshot(2, &[], 745)
            .expect("commit absent");
        assert_eq!(res_absent.suppressed_priors, vec!["blink".to_string()]);
        assert!(store.enemies[&2].needs_inspect.is_none());
        assert!(matches!(
            store.enemies[&2].key_items.get("blink"),
            Some(ItemIntelStatus::ConfirmedAbsent {
                suppress_until_clock: 820,
                ..
            })
        ));

        // Player clicks Storm -> sees Oblivion Staff -> marks Orchid as ComponentOmen!
        store.apply_inspection_snapshot(17, &["oblivion_staff".to_string()], 750);
        assert!(matches!(
            store.enemies[&17].key_items.get("orchid"),
            Some(ItemIntelStatus::ComponentOmen { component_slugs, .. }) if component_slugs == &vec!["oblivion_staff".to_string()]
        ));

        // Lion has Smoke + Obs at 760s; 40s later Smoke & Obs are gone -> delta alerts!
        store.apply_inspection_snapshot(
            26,
            &["smoke_of_deceit".to_string(), "ward_observer".to_string()],
            760,
        );
        let res_delta = store
            .apply_inspection_snapshot(26, &[], 800)
            .expect("commit delta");
        assert_eq!(res_delta.delta_alerts.len(), 2);
        assert!(res_delta.delta_alerts.iter().any(|a| matches!(
            a,
            ConsumableDeltaAlert::SmokeUsedSuspected { hero_id: 26, .. }
        )));
        assert!(res_delta.delta_alerts.iter().any(|a| matches!(
            a,
            ConsumableDeltaAlert::WardPlacedSuspected { hero_id: 26, .. }
        )));
    }

    #[test]
    fn empty_dark_slot_is_rejected_by_item_matcher() {
        let dark = RgbaImage::from_pixel(44, 32, Rgba([16, 18, 20, 255]));
        assert!(is_empty_item_slot(&dark));
    }

    #[test]
    #[ignore = "uses real extracted local Dota 2 7.42a VPK item icons"]
    fn recognizes_real_742a_extracted_item_icons_with_cooldown_dimming() {
        let matcher = ItemIconMatcher::load_from_cache();
        assert!(
            matcher.template_count() >= 45,
            "expected >= 45 cached 7.42a item icons, got {}",
            matcher.template_count()
        );
        let test_slugs = [
            "blink",
            "orchid",
            "black_king_bar",
            "manta",
            "invis_sword",
            "smoke_of_deceit",
        ];
        for slug in test_slugs {
            let p = AppConfig::item_icons_dir().join(format!("{slug}.png"));
            let mut img = image::open(&p).expect("open item icon").to_rgba8();
            // Simulate SideQueryPanel smaller render + 0.72x cooldown dim + white charge digit in bottom-right
            let (iw, ih) = (img.width(), img.height());
            for y in 0..ih {
                for x in 0..iw {
                    let px = img.get_pixel_mut(x, y);
                    px[0] = (px[0] as f32 * 0.72) as u8;
                    px[1] = (px[1] as f32 * 0.72) as u8;
                    px[2] = (px[2] as f32 * 0.72) as u8;
                    if x > (iw * 7) / 10 && y > (ih * 7) / 10 {
                        *px = Rgba([240, 240, 240, 255]);
                    }
                }
            }
            let resized = resize(&img, 42, 30, FilterType::Triangle);
            let (matched, sc) = matcher
                .match_slot(&resized)
                .unwrap_or_else(|| panic!("failed to match real 7.42a item {slug}"));
            println!("Real 7.42a Item CV: {slug:<18} -> {matched:<18} (conf={sc:.3})");
            assert_eq!(matched, slug);
        }
    }
}
