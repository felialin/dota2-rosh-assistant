//! Dedicated lightweight live-match tactical runtime thread.
//!
//! - Completely dormant (blocking on `mpsc::Receiver::recv()`, 0% CPU, 0 MB templates) when not
//!   in a live Dota 2 match (`DOTA_GAMERULES_STATE_GAME_IN_PROGRESS`).
//! - On entering a match, loads ONLY the 5 active enemy minimap/portrait templates + ~60 key item
//!   templates + cached `7.42a` `MapGeometry742a`.
//! - Runs cadenced local GDI captures (5 Hz query sentinel, 3 Hz minimap, 2 Hz topbar & HMM tick)
//!   while Dota 2 is foreground, emitting `TacticalSnapshotPayload` updates to the transparent
//!   minimap-coincident overlay.

use crate::capture;
use crate::config::{
    self, AppConfig, NormRect, Position, Side, SidePref, TacticalHudMode, UnitQueryPanelMode,
    TARGET_DOTA_PATCH,
};
use crate::diagnostics;
use crate::enemy_items::{EnemyItemInspector, EnemyItemStore};
use crate::farm_planner::FarmRoutePlanner;
use crate::farm_state::CampStateTracker;
use crate::gsi::{SharedGsi, SpectatorGroundTruth};
use crate::hero_farm_profile::HeroFarmProfile;
use crate::heroes::HeroDb;
use crate::lane_forecast::LaneWaveForecaster;
use crate::map_data::MapGeometry742a;
use crate::matcher::{MatchOutcome, PortraitMatcher};
use crate::minimap_tracker::{MinimapFrameResult, MinimapTracker};
use crate::solver::{self, RolePriorData};
use crate::tactical_engine::{
    RiskLevel, TacticalEngine, TacticalPriorsCatalog, TacticalSnapshotPayload, ZoneDecisionState,
    ZoneThreatSource, ZONE_RISK_CAUTION_MIN, ZONE_RISK_CRITICAL_MIN, ZONE_RISK_DANGER_MIN,
};
use crate::vpk;
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct MatchContextHandoff {
    pub ally_side: Side,
    /// Draft-resolved allied heroes with assigned positions 1..=5 (used to track Pos 1/2/3 cores
    /// on the minimap while intentionally ignoring Pos 4/5 supports for safe wave claims).
    pub ally_roster: Vec<(u32, Position)>,
    /// Draft-resolved enemy heroes with assigned positions 1..=5.
    /// May be empty if the assistant was started mid-match (triggers one-shot topbar discovery).
    pub enemy_roster: Vec<(u32, Position)>,
    /// Optional D2PT timing priors per enemy hero (`hero_id -> [(item_slug, expected_sec)]`).
    pub d2pt_timings: HashMap<u32, Vec<(String, i32)>>,
}

pub enum TacticalCmd {
    UpdateConfig(Box<AppConfig>),
    UpdateHeroDb(HeroDb),
    StartMatch(MatchContextHandoff),
    StopMatch,
    SetMode(TacticalHudMode),
    SetClickThrough(bool),
    ManualToggleItem { hero_id: u32, slug: String },
    Shutdown,
}

struct LiveTacticalSession {
    match_id: String,
    ally_side: Side,
    authoritative_roster: bool,
    topbar_layout_verified: bool,
    enemy_topbar_rects: [NormRect; 5],
    /// Maps visual top-bar slot `0..5` -> exact `hero_id` so alive/dead detection never mixes up heroes!
    enemy_topbar_slot_ids: [Option<u32>; 5],
    geom: MapGeometry742a,
    tracker: MinimapTracker,
    inspector: EnemyItemInspector,
    item_store: EnemyItemStore,
    engine: TacticalEngine,
    camp_tracker: CampStateTracker,
    lane_forecaster: LaneWaveForecaster,
    farm_planner: FarmRoutePlanner,
    ally_roster: Vec<(u32, Position)>,
    enemy_roster: Vec<(u32, Position)>,
    enemy_ids: Vec<u32>,
    spectator_focus_hero: Option<u32>,
    last_route_diag_state: Option<&'static str>,
    last_minimap_frame: Option<MinimapFrameResult>,
    /// Currently open enemy portrait in the Unit Query Panel (used to detect a NEW inspection).
    active_inspected_hero: Option<u32>,
    /// Set ONCE when the user newly opens an enemy portrait (never refreshed every 200ms).
    last_inspected_hero: Option<(u32, Instant)>,
    prev_camera_box_uv: Option<[f32; 2]>,
    prev_visible: HashMap<u32, bool>,
    prev_alive: HashMap<u32, bool>,
    last_query_at: Instant,
    last_minimap_at: Instant,
    last_flash_probe_at: Instant,
    last_eval_at: Instant,
    roster_retry_count: u8,
    last_roster_retry_at: Instant,
    ally_roster_retry_count: u8,
    last_ally_retry_at: Instant,
}

struct PrescannedTopbar {
    rects: Option<[NormRect; 5]>,
    slots: [Option<u32>; 5],
}

struct SessionBuildInputs {
    handoff: MatchContextHandoff,
    match_id: String,
    exclude_hero_id: Option<u32>,
    auth_enemy_ids: Vec<u32>,
    auth_slot_ids: [Option<u32>; 5],
    auth_ally_ids: Vec<u32>,
    allow_screen_scan: bool,
    prescanned: Option<PrescannedTopbar>,
}

impl LiveTacticalSession {
    fn build(
        cfg: &AppConfig,
        hero_db: &HeroDb,
        inputs: SessionBuildInputs,
    ) -> Result<Self, String> {
        let SessionBuildInputs {
            handoff,
            match_id,
            exclude_hero_id,
            auth_enemy_ids,
            auth_slot_ids,
            auth_ally_ids,
            allow_screen_scan,
            prescanned,
        } = inputs;
        let geom = crate::map_data::load_or_extract_map_geometry(false)?;
        let _ = vpk::ensure_tactical_vpk_assets_extracted(hero_db, false);
        let priors = TacticalPriorsCatalog::load_embedded()?;

        let mut enemy_topbar_rects = match handoff.ally_side.opposite() {
            Side::Radiant => cfg.tactical.ingame_radiant_topbar,
            Side::Dire => cfg.tactical.ingame_dire_topbar,
        };
        let authoritative_roster = !auth_enemy_ids.is_empty();
        let (roster, enemy_topbar_slot_ids, topbar_layout_verified) = if authoritative_roster {
            let roster = infer_roster_positions(&auth_enemy_ids, cfg, hero_db);
            let enemy_ids: Vec<u32> = roster.iter().map(|(id, _)| *id).collect();
            let (rects_opt, raw_slots, verified) = if let Some(pre) = prescanned {
                (
                    pre.rects,
                    merge_slot_bindings(pre.slots, auth_slot_ids, &enemy_ids),
                    true,
                )
            } else if allow_screen_scan {
                let disc = discover_enemy_roster_oneshot(
                    cfg,
                    hero_db,
                    handoff.ally_side,
                    exclude_hero_id,
                    Some(&enemy_ids),
                );
                let merged = merge_slot_bindings(disc.slot_ids, auth_slot_ids, &enemy_ids);
                (disc.winning_rects, merged, disc.winning_rects.is_some())
            } else {
                (
                    None,
                    sanitize_topbar_slot_ids(auth_slot_ids, &enemy_ids),
                    false,
                )
            };
            if let Some(br) = rects_opt {
                enemy_topbar_rects = br;
            }
            (roster, raw_slots, verified)
        } else {
            let existing: Vec<(u32, Position)> = handoff
                .enemy_roster
                .into_iter()
                .filter(|(id, _)| Some(*id) != exclude_hero_id)
                .collect();
            if let Some(pre) = prescanned {
                if let Some(br) = pre.rects {
                    enemy_topbar_rects = br;
                }
                let enemy_ids: Vec<u32> = existing.iter().map(|(id, _)| *id).collect();
                (
                    existing,
                    sanitize_topbar_slot_ids(pre.slots, &enemy_ids),
                    pre.rects.is_some(),
                )
            } else if allow_screen_scan {
                let disc = discover_enemy_roster_oneshot(
                    cfg,
                    hero_db,
                    handoff.ally_side,
                    exclude_hero_id,
                    None,
                );
                if let Some(br) = disc.winning_rects {
                    enemy_topbar_rects = br;
                }
                let roster = reconcile_enemy_rosters(&existing, &disc.roster, cfg, hero_db);
                let enemy_ids: Vec<u32> = roster.iter().map(|(id, _)| *id).collect();
                let mut slot_ids = sanitize_topbar_slot_ids(disc.slot_ids, &enemy_ids);
                // If we preserved a high-confidence 5-hero Draft roster and one slot had a
                // mismatched topbar read, re-run whitelist slot binding against the Draft heroes
                // so alive/dead topbar tracking binds all 5 exact slots cleanly.
                if existing.len() == 5
                    && slot_ids.iter().flatten().count() < 5
                    && disc.winning_rects.is_some()
                {
                    let wl_disc = discover_enemy_roster_oneshot(
                        cfg,
                        hero_db,
                        handoff.ally_side,
                        exclude_hero_id,
                        Some(&enemy_ids),
                    );
                    slot_ids = merge_slot_bindings(wl_disc.slot_ids, slot_ids, &enemy_ids);
                }
                (roster, slot_ids, disc.winning_rects.is_some())
            } else {
                (existing, [None; 5], false)
            }
        };
        let enemy_ids: Vec<u32> = roster.iter().map(|(id, _)| *id).collect();
        let ally_roster = if !auth_ally_ids.is_empty() {
            infer_roster_positions(&auth_ally_ids, cfg, hero_db)
        } else if !handoff.ally_roster.is_empty() {
            handoff.ally_roster.clone()
        } else if allow_screen_scan {
            // One-shot scan of allied topbar when launched mid-match so we can identify allied
            // Pos 1/2/3 cores (and exclude Pos 4/5 supports) for TP wave competition checks.
            discover_enemy_roster_oneshot(cfg, hero_db, handoff.ally_side.opposite(), None, None)
                .roster
        } else {
            Vec::new()
        };
        let mut all_ally_ids: Vec<u32> = ally_roster.iter().map(|&(hid, _)| hid).collect();
        if let Some(self_hid) = exclude_hero_id {
            if self_hid > 0 && !all_ally_ids.contains(&self_hid) {
                all_ally_ids.push(self_hid);
            }
        }
        let ally_core_ids: Vec<u32> = ally_roster
            .iter()
            .filter(|&&(hid, pos)| {
                Some(hid) != exclude_hero_id
                    && matches!(pos, Position::Safe | Position::Mid | Position::Off)
            })
            .map(|&(hid, _)| hid)
            .collect();

        let backdrop_name = if cfg.tactical.minimap_simple_bg {
            format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png")
        } else {
            format!("map_overview_{TARGET_DOTA_PATCH}.png")
        };
        let backdrop_path = AppConfig::cache_dir().join(backdrop_name);
        let backdrop_opt = backdrop_path.exists().then_some(backdrop_path.as_path());

        let mut tracker = MinimapTracker::new(
            handoff.ally_side,
            &enemy_ids,
            cfg.tactical.minimap_visual_mode,
            cfg.tactical.minimap_icon_px,
            &geom,
            backdrop_opt,
        );
        tracker.set_detector_backend(cfg.tactical.minimap_detector_backend);
        tracker.set_ally_hero_ids(&all_ally_ids);
        tracker.set_ally_core_ids(&ally_core_ids);
        let inspector =
            EnemyItemInspector::load_for_enemies(cfg.tactical.unit_query_mode, &enemy_ids);
        let mut item_store = EnemyItemStore::new(&priors.key_items);
        for &(hid, pos) in &roster {
            let prof = priors.profile_for(hid, pos);
            let d2pt = handoff
                .d2pt_timings
                .get(&hid)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            item_store.register_enemy(hid, pos, &prof.signature_items, d2pt);
        }
        let engine = TacticalEngine::new(handoff.ally_side, &roster, &geom, priors);
        let camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
        let lane_forecaster = LaneWaveForecaster::new(&geom);
        let farm_planner = FarmRoutePlanner::new(&geom);

        let now = Instant::now();
        Ok(Self {
            match_id,
            ally_side: handoff.ally_side,
            authoritative_roster,
            topbar_layout_verified,
            enemy_topbar_rects,
            enemy_topbar_slot_ids,
            geom,
            tracker,
            inspector,
            item_store,
            engine,
            camp_tracker,
            lane_forecaster,
            farm_planner,
            ally_roster,
            enemy_roster: roster,
            enemy_ids,
            spectator_focus_hero: None,
            last_route_diag_state: None,
            last_minimap_frame: None,
            active_inspected_hero: None,
            last_inspected_hero: None,
            prev_camera_box_uv: None,
            prev_visible: HashMap::new(),
            prev_alive: HashMap::new(),
            last_query_at: now - Duration::from_secs(1),
            last_minimap_at: now - Duration::from_secs(1),
            last_flash_probe_at: now - Duration::from_secs(1),
            last_eval_at: now - Duration::from_secs(1),
            roster_retry_count: 0,
            last_roster_retry_at: now - Duration::from_secs(4),
            ally_roster_retry_count: 0,
            last_ally_retry_at: now - Duration::from_secs(4),
        })
    }

    fn enemy_topbar_rects(&self) -> &[NormRect; 5] {
        &self.enemy_topbar_rects
    }
}

/// Stricter single-frame thresholds for in-game top-bar discovery.
/// Live aligned portraits score `0.72..1.00`, whereas tournament team logos, spectator overlays,
/// and non-game windows often hit spurious `0.40..0.54` matches across 300+ templates.
const INGAME_TOPBAR_MIN_THRESHOLD: f32 = 0.58;
const INGAME_TOPBAR_MIN_MARGIN: f32 = 0.05;
const INGAME_TOPBAR_DEAD_MIN_SCORE: f32 = 0.62;
const INGAME_TOPBAR_WHITELIST_MIN_SCORE: f32 = 0.52;

fn infer_roster_positions(ids: &[u32], cfg: &AppConfig, hero_db: &HeroDb) -> Vec<(u32, Position)> {
    let mut uniq = Vec::with_capacity(5);
    for &id in ids {
        if id > 0 && !uniq.contains(&id) && uniq.len() < 5 {
            uniq.push(id);
        }
    }
    if uniq.is_empty() {
        return Vec::new();
    }
    let role_tags: HashMap<u32, Vec<String>> = hero_db
        .heroes
        .iter()
        .map(|(&id, h)| (id, h.roles.clone()))
        .collect();
    let prior_data = RolePriorData {
        pos_rates: hero_db.pos_rates.clone(),
        stratz_qualified: HashMap::new(),
        lane_probs: hero_db.lane_probs.clone(),
        role_tags,
        user_overrides: cfg.role_overrides.clone(),
    };
    let assigned = solver::infer_enemy_positions(&uniq, &HashMap::new(), &prior_data);
    assigned
        .slots
        .into_iter()
        .flatten()
        .filter_map(|slot| Position::from_pos_id(slot.position).map(|pos| (slot.hero_id, pos)))
        .collect()
}

/// Extracts public, authoritative enemy hero IDs from Valve GSI when available:
/// - Watch Live / Replay spectator payloads (`hero.team2`/`team3` public hero IDs + slot order).
/// - Captains Mode / Lobby `draft` picks when all 5 enemy picks are present.
///
/// Never reads fog-of-war coordinates.
fn extract_authoritative_enemy_roster(
    spectator_truth: &SpectatorGroundTruth,
    draft_rad_picks: &[u32],
    draft_dire_picks: &[u32],
    ally_side: Side,
    exclude_hero_id: Option<u32>,
) -> (Vec<u32>, [Option<u32>; 5]) {
    let enemy_side = ally_side.opposite();
    if spectator_truth.is_spectator_payload {
        let ids: Vec<u32> = spectator_truth
            .team_hero_ids(enemy_side)
            .into_iter()
            .filter(|&id| Some(id) != exclude_hero_id)
            .collect();
        if !ids.is_empty() {
            let slots = sanitize_topbar_slot_ids(spectator_truth.team_slot_ids(enemy_side), &ids);
            return (ids, slots);
        }
    }
    let gsi_draft = match enemy_side {
        Side::Radiant => draft_rad_picks,
        Side::Dire => draft_dire_picks,
    };
    let mut draft_ids = Vec::with_capacity(5);
    for &id in gsi_draft {
        if id > 0 && Some(id) != exclude_hero_id && !draft_ids.contains(&id) && draft_ids.len() < 5
        {
            draft_ids.push(id);
        }
    }
    if draft_ids.len() == 5 {
        return (draft_ids, [None; 5]);
    }
    (Vec::new(), [None; 5])
}

/// Extracts public, authoritative allied hero IDs from Valve GSI when available (Watch Live /
/// Replay spectator payloads or full 5-pick GSI draft) so the minimap tracker can distinguish
/// allied heroes cleanly from enemies standing next to allied creeps/wards.
fn extract_authoritative_ally_ids(
    spectator_truth: &SpectatorGroundTruth,
    draft_rad_picks: &[u32],
    draft_dire_picks: &[u32],
    ally_side: Side,
) -> Vec<u32> {
    if spectator_truth.is_spectator_payload {
        let ids: Vec<u32> = spectator_truth
            .team_hero_ids(ally_side)
            .into_iter()
            .filter(|&id| id > 0)
            .collect();
        if !ids.is_empty() {
            return ids;
        }
    }
    let gsi_draft = match ally_side {
        Side::Radiant => draft_rad_picks,
        Side::Dire => draft_dire_picks,
    };
    let mut draft_ids = Vec::with_capacity(5);
    for &id in gsi_draft {
        if id > 0 && !draft_ids.contains(&id) && draft_ids.len() < 5 {
            draft_ids.push(id);
        }
    }
    if draft_ids.len() == 5 {
        return draft_ids;
    }
    Vec::new()
}

/// Resolves 5 single-frame top-bar slot outcomes highest-confidence first, enforcing global
/// uniqueness and optional authoritative hero whitelist so noisy slots never steal or invent heroes.
fn resolve_topbar_slot_outcomes(
    outcomes: &[MatchOutcome; 5],
    exclude_hero_id: Option<u32>,
    allowed_ids: Option<&[u32]>,
    threshold: f32,
    margin_req: f32,
) -> ([Option<u32>; 5], Vec<u32>, f32) {
    let is_allowed = |hid: u32| -> bool {
        if hid == 0 || Some(hid) == exclude_hero_id {
            return false;
        }
        allowed_ids.map(|wl| wl.contains(&hid)).unwrap_or(true)
    };

    let mut order: Vec<(usize, f32)> = Vec::with_capacity(5);
    for (idx, out) in outcomes.iter().enumerate() {
        let prio = match out {
            MatchOutcome::Matched {
                score, margin, top, ..
            } => top
                .iter()
                .find(|c| is_allowed(c.hero_id))
                .map(|c| c.score + 0.5 * margin.max(0.0))
                .unwrap_or(*score),
            MatchOutcome::Hovered {
                best_id: Some(hid),
                best_score,
            } if is_allowed(*hid) => *best_score,
            MatchOutcome::Unknown {
                best_id: Some(hid),
                best_score,
            } if allowed_ids.is_some() && is_allowed(*hid) => *best_score,
            _ => continue,
        };
        order.push((idx, prio));
    }
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut slot_ids = [None; 5];
    let mut detected_ids = Vec::with_capacity(5);
    let mut score_sum = 0.0f32;

    for (idx, _) in order {
        let chosen: Option<(u32, f32)> = match &outcomes[idx] {
            MatchOutcome::Matched { top, .. } => {
                let min_sc = if allowed_ids.is_some() {
                    INGAME_TOPBAR_WHITELIST_MIN_SCORE
                } else {
                    threshold
                };
                let mut pick = None;
                for (ci, cand) in top.iter().enumerate() {
                    if !is_allowed(cand.hero_id) || detected_ids.contains(&cand.hero_id) {
                        continue;
                    }
                    let next_sc = top
                        .iter()
                        .skip(ci + 1)
                        .find(|n| is_allowed(n.hero_id) && !detected_ids.contains(&n.hero_id))
                        .map(|n| n.score)
                        .unwrap_or(0.0);
                    let eff_margin = cand.score - next_sc;
                    let margin_ok = allowed_ids.is_some()
                        || eff_margin >= margin_req
                        || cand.score >= threshold + 0.14;
                    if cand.score >= min_sc && margin_ok {
                        pick = Some((cand.hero_id, cand.score));
                        break;
                    }
                }
                pick
            }
            // On the in-game top bar (unlike the draft screen), a desaturated portrait with
            // high correlation is a dead hero rather than a hovered draft pick.
            MatchOutcome::Hovered {
                best_id: Some(hid),
                best_score,
            } => {
                let min_dead = if allowed_ids.is_some() {
                    INGAME_TOPBAR_WHITELIST_MIN_SCORE
                } else {
                    INGAME_TOPBAR_DEAD_MIN_SCORE
                };
                if is_allowed(*hid) && !detected_ids.contains(hid) && *best_score >= min_dead {
                    Some((*hid, *best_score))
                } else {
                    None
                }
            }
            MatchOutcome::Unknown {
                best_id: Some(hid),
                best_score,
            } if allowed_ids.is_some() => {
                if is_allowed(*hid)
                    && !detected_ids.contains(hid)
                    && *best_score >= INGAME_TOPBAR_WHITELIST_MIN_SCORE
                {
                    Some((*hid, *best_score))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((hid, sc)) = chosen {
            slot_ids[idx] = Some(hid);
            detected_ids.push(hid);
            score_sum += sc;
        }
    }

    (slot_ids, detected_ids, score_sum)
}

/// Evaluates one candidate set of 5 in-game top-bar slots from a shared captured strip and returns
/// `(slot_hero_ids, unique_ids, score_sum)`.
#[allow(clippy::too_many_arguments)]
fn scan_topbar_candidate_rects_in_strip(
    matcher: &PortraitMatcher,
    cfg: &AppConfig,
    strip_img: &image::RgbaImage,
    strip_rect: NormRect,
    rects: &[NormRect; 5],
    _enemy_side: Side,
    exclude_hero_id: Option<u32>,
    allowed_ids: Option<&[u32]>,
) -> ([Option<u32>; 5], Vec<u32>, f32) {
    let live_threshold = cfg.match_threshold.max(INGAME_TOPBAR_MIN_THRESHOLD);
    let live_margin = cfg.match_margin.max(INGAME_TOPBAR_MIN_MARGIN);
    let match_thresh = if allowed_ids.is_some() {
        INGAME_TOPBAR_WHITELIST_MIN_SCORE
    } else {
        live_threshold
    };
    let match_margin = if allowed_ids.is_some() {
        0.02
    } else {
        live_margin
    };

    let outcomes = std::array::from_fn(|idx| {
        let crop = capture::crop_norm_inside_strip(strip_img, rects[idx], strip_rect);
        matcher.match_ingame_topbar_slot(&crop, cfg.inner_crop_ratio, match_thresh, match_margin)
    });
    resolve_topbar_slot_outcomes(
        &outcomes,
        exclude_hero_id,
        allowed_ids,
        live_threshold,
        live_margin,
    )
}

/// Mid-match launch fallback + visual slot binder: loads `PortraitMatcher` once, captures one
/// unified top-bar strip, tests user-calibrated, standard 7.42a 16:9, and tournament-shifted
/// (`.TournamentGame .TopBarTeamInfo` +62px) ROIs, preserves exact visual `slot_idx -> hero_id`
/// mapping for alive/dead tracking, infers 1–5 positions, and immediately drops the template library.
struct TopbarDiscovery {
    roster: Vec<(u32, Position)>,
    winning_rects: Option<[NormRect; 5]>,
    slot_ids: [Option<u32>; 5],
    layout_name: &'static str,
}

fn discover_enemy_roster_oneshot(
    cfg: &AppConfig,
    hero_db: &HeroDb,
    ally_side: Side,
    exclude_hero_id: Option<u32>,
    allowed_ids: Option<&[u32]>,
) -> TopbarDiscovery {
    let enemy_side = ally_side.opposite();
    let cfg_rects = match enemy_side {
        Side::Radiant => cfg.tactical.ingame_radiant_topbar,
        Side::Dire => cfg.tactical.ingame_dire_topbar,
    };
    let (def_rad, def_dire) = config::default_16x9_ingame_topbar_rois();
    let def_rects = match enemy_side {
        Side::Radiant => def_rad,
        Side::Dire => def_dire,
    };
    let (tourney_rad, tourney_dire) = config::default_16x9_tournament_ingame_topbar_rois();
    let tourney_rects = match enemy_side {
        Side::Radiant => tourney_rad,
        Side::Dire => tourney_dire,
    };

    let mut all_rects = Vec::with_capacity(15);
    all_rects.extend_from_slice(&cfg_rects);
    all_rects.extend_from_slice(&def_rects);
    all_rects.extend_from_slice(&tourney_rects);
    let combined_strip = bounding_rect(&all_rects);
    let Ok(strip_img) = capture::capture_primary_region(combined_strip) else {
        return TopbarDiscovery {
            roster: Vec::new(),
            winning_rects: None,
            slot_ids: [None; 5],
            layout_name: "none",
        };
    };

    let matcher = PortraitMatcher::load_all();
    let candidates = [
        ("cfg", cfg_rects),
        ("def", def_rects),
        ("tourney", tourney_rects),
    ];
    let mut best_name = "cfg";
    let mut best_rects = cfg_rects;
    let mut best_slots = [None; 5];
    let mut best_ids: Vec<u32> = Vec::new();
    let mut best_score = -1.0f32;

    for (idx, &(name, rects)) in candidates.iter().enumerate() {
        let (slots, ids, sc) = scan_topbar_candidate_rects_in_strip(
            &matcher,
            cfg,
            &strip_img,
            combined_strip,
            &rects,
            enemy_side,
            exclude_hero_id,
            allowed_ids,
        );
        let tie_bias = if idx > 0 && best_name == "cfg" {
            0.05
        } else {
            0.0
        };
        let is_better = ids.len() > best_ids.len()
            || (ids.len() == best_ids.len() && !ids.is_empty() && sc > best_score + tie_bias);
        if is_better {
            best_name = name;
            best_rects = rects;
            best_slots = slots;
            best_ids = ids;
            best_score = sc;
        }
    }
    drop(matcher);
    capture::trim_process_memory();

    if best_ids.is_empty() {
        return TopbarDiscovery {
            roster: Vec::new(),
            winning_rects: None,
            slot_ids: [None; 5],
            layout_name: "none",
        };
    }
    let roster = infer_roster_positions(&best_ids, cfg, hero_db);
    TopbarDiscovery {
        roster,
        winning_rects: Some(best_rects),
        slot_ids: best_slots,
        layout_name: best_name,
    }
}

/// Reconciles the draft roster with a live top-bar scan.  Five stale draft IDs must not lock the
/// tracker onto a previous game, while a partial scan on the same match (e.g. 4 visible + 1 dead)
/// must never shrink a valid 5-hero roster down to 4.
fn reconcile_enemy_rosters(
    existing: &[(u32, Position)],
    discovered: &[(u32, Position)],
    cfg: &AppConfig,
    hero_db: &HeroDb,
) -> Vec<(u32, Position)> {
    let mut existing_ids = Vec::with_capacity(5);
    for &(id, _) in existing {
        if id > 0 && !existing_ids.contains(&id) {
            existing_ids.push(id);
        }
    }
    let mut discovered_ids = Vec::with_capacity(5);
    for &(id, _) in discovered {
        if id > 0 && !discovered_ids.contains(&id) {
            discovered_ids.push(id);
        }
    }
    let overlap = discovered_ids
        .iter()
        .filter(|id| existing_ids.contains(id))
        .count();
    // Never let a single-frame in-game topbar scan overwrite a complete 5-hero Draft Strategy
    // roster from the SAME match (overlap >= 3). Only replace `existing` when it is stale from
    // an older match (overlap <= 1) or incomplete (< 5 heroes).
    let replace_existing = if existing_ids.len() >= 5 {
        discovered_ids.len() >= 4 && overlap <= 1
    } else {
        discovered_ids.len() > existing_ids.len() || (discovered_ids.len() >= 4 && overlap <= 1)
    };

    let mut ids = if replace_existing {
        discovered_ids
    } else {
        existing_ids
    };
    if !replace_existing {
        for &(id, _) in discovered {
            if ids.len() >= 5 {
                break;
            }
            if id > 0 && !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids.truncate(5);
    infer_roster_positions(&ids, cfg, hero_db)
}

fn sanitize_topbar_slot_ids(raw: [Option<u32>; 5], enemy_ids: &[u32]) -> [Option<u32>; 5] {
    raw.map(|id| id.filter(|hid| enemy_ids.contains(hid)))
}

fn merge_slot_bindings(
    visual: [Option<u32>; 5],
    fallback: [Option<u32>; 5],
    enemy_ids: &[u32],
) -> [Option<u32>; 5] {
    let vis = sanitize_topbar_slot_ids(visual, enemy_ids);
    let vis_count = vis.iter().flatten().count();
    // If visual top-bar discovery bound at least 4 distinct heroes, prefer its exact slot order
    // and only fill any remaining empty slot with an unused fallback hero.
    if vis_count >= 4 {
        let mut out = vis;
        for (i, fb) in fallback.into_iter().enumerate() {
            if out[i].is_none() {
                if let Some(hid) =
                    fb.filter(|id| enemy_ids.contains(id) && !out.contains(&Some(*id)))
                {
                    out[i] = Some(hid);
                }
            }
        }
        return out;
    }
    let mut out = sanitize_topbar_slot_ids(fallback, enemy_ids);
    for (i, v) in vis.into_iter().enumerate() {
        if out[i].is_none() {
            if let Some(hid) = v.filter(|id| !out.contains(&Some(*id))) {
                out[i] = Some(hid);
            }
        }
    }
    out
}

fn build_spectator_neutral_zones(
    preview_side: Side,
    template: &[ZoneDecisionState],
) -> Vec<ZoneDecisionState> {
    let opp = preview_side.opposite();
    let opp_base = match opp {
        Side::Radiant => crate::map_data::TacticalZoneId::RadiantBase,
        Side::Dire => crate::map_data::TacticalZoneId::DireBase,
    };
    template
        .iter()
        .map(|z| {
            let mut copy = z.clone();
            let d = if z.zone_id == opp_base {
                0.95
            } else if z.zone_id.owner_side() == Some(opp) {
                0.55
            } else if z.zone_id.owner_side() == Some(preview_side) {
                0.15
            } else {
                0.26
            };
            copy.danger_score = d;
            copy.risk_level = if d >= ZONE_RISK_CRITICAL_MIN {
                RiskLevel::Critical
            } else if d >= ZONE_RISK_DANGER_MIN {
                RiskLevel::Danger
            } else if d >= ZONE_RISK_CAUTION_MIN {
                RiskLevel::Caution
            } else {
                RiskLevel::Safe
            };
            copy.top_threat_hero = None;
            copy.threat_source = ZoneThreatSource::None;
            copy.anchor_uv = None;
            copy.map_tag_short.clear();
            copy
        })
        .collect()
}

fn bounding_rect(rects: &[NormRect]) -> NormRect {
    let mut min_x = 1.0f32;
    let mut min_y = 1.0f32;
    let mut max_x = 0.0f32;
    let mut max_y = 0.0f32;
    for r in rects {
        min_x = min_x.min(r.x);
        min_y = min_y.min(r.y);
        max_x = max_x.max(r.x + r.w);
        max_y = max_y.max(r.y + r.h);
    }
    NormRect::new(
        (min_x - 0.004).max(0.0),
        (min_y - 0.004).max(0.0),
        (max_x - min_x + 0.008).min(1.0),
        (max_y - min_y + 0.008).min(1.0),
    )
    .clamp()
}

/// Spawns the live-match tactical background thread.
/// Calls `on_snapshot` at ~2 Hz whenever a live match session is active and not hidden.
pub fn spawn_tactical_worker<F>(
    initial_cfg: AppConfig,
    shared_gsi: SharedGsi,
    initial_hero_db: HeroDb,
    on_snapshot: F,
) -> Sender<TacticalCmd>
where
    F: Fn(TacticalSnapshotPayload) + Send + 'static,
{
    let (tx, rx): (Sender<TacticalCmd>, Receiver<TacticalCmd>) = mpsc::channel();

    thread::spawn(move || {
        let mut cfg = initial_cfg;
        let mut hero_db = initial_hero_db;
        let mut mode = TacticalHudMode::Farm;
        let mut click_through = cfg.tactical.overlay_click_through;
        let mut session: Option<LiveTacticalSession> = None;
        let mut last_handoff: Option<MatchContextHandoff> = None;

        loop {
            // Sleep completely (0% CPU) whenever no live match is running or overlay is hidden
            let pending = if session.is_none() || mode == TacticalHudMode::Hidden {
                match rx.recv() {
                    Ok(first) => {
                        let mut v = vec![first];
                        while let Ok(c) = rx.try_recv() {
                            v.push(c);
                        }
                        v
                    }
                    Err(_) => return,
                }
            } else {
                match rx.recv_timeout(Duration::from_millis(30)) {
                    Ok(first) => {
                        let mut v = vec![first];
                        while let Ok(c) = rx.try_recv() {
                            v.push(c);
                        }
                        v
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => Vec::new(),
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            };

            let mut force_emit = false;
            for cmd in pending {
                match cmd {
                    TacticalCmd::UpdateConfig(new_cfg) => {
                        let visual_changed = cfg.tactical.minimap_visual_mode
                            != new_cfg.tactical.minimap_visual_mode
                            || cfg.tactical.unit_query_mode != new_cfg.tactical.unit_query_mode
                            || cfg.tactical.minimap_simple_bg != new_cfg.tactical.minimap_simple_bg
                            || cfg.tactical.minimap_icon_px != new_cfg.tactical.minimap_icon_px;
                        click_through = new_cfg.tactical.overlay_click_through;
                        cfg = *new_cfg;
                        if visual_changed && session.is_some() {
                            if let Some(h) = last_handoff.clone() {
                                let (
                                    gsi_my_hero,
                                    gsi_match_id,
                                    spectator_truth,
                                    draft_rad,
                                    draft_dire,
                                ) = shared_gsi
                                    .lock()
                                    .ok()
                                    .map(|g| {
                                        (
                                            g.my_hero_id,
                                            g.match_id.clone(),
                                            g.spectator_truth.clone(),
                                            g.draft_rad_picks.clone(),
                                            g.draft_dire_picks.clone(),
                                        )
                                    })
                                    .unwrap_or_default();
                                let (auth_enemy_ids, auth_slot_ids) =
                                    extract_authoritative_enemy_roster(
                                        &spectator_truth,
                                        &draft_rad,
                                        &draft_dire,
                                        h.ally_side,
                                        gsi_my_hero,
                                    );
                                let auth_ally_ids = extract_authoritative_ally_ids(
                                    &spectator_truth,
                                    &draft_rad,
                                    &draft_dire,
                                    h.ally_side,
                                );
                                if let Ok(mut rebuilt) = LiveTacticalSession::build(
                                    &cfg,
                                    &hero_db,
                                    SessionBuildInputs {
                                        handoff: h,
                                        match_id: gsi_match_id,
                                        exclude_hero_id: gsi_my_hero,
                                        auth_enemy_ids,
                                        auth_slot_ids,
                                        auth_ally_ids,
                                        allow_screen_scan: capture::is_dota2_foreground(),
                                        prescanned: None,
                                    },
                                ) {
                                    if let Some(old_s) = session.take() {
                                        rebuilt.tracker.carry_over_tracks(&old_s.tracker);
                                        rebuilt.prev_visible = old_s.prev_visible;
                                        rebuilt.prev_alive = old_s.prev_alive;
                                    }
                                    session = Some(rebuilt);
                                    force_emit = true;
                                }
                            }
                        }
                    }
                    TacticalCmd::UpdateHeroDb(db) => {
                        hero_db = db;
                    }
                    TacticalCmd::StartMatch(mut handoff) => {
                        let (
                            gsi_team,
                            gsi_my_hero,
                            gsi_match_id,
                            spectator_truth,
                            draft_rad,
                            draft_dire,
                        ) = shared_gsi
                            .lock()
                            .ok()
                            .map(|g| {
                                (
                                    g.team,
                                    g.my_hero_id,
                                    g.match_id.clone(),
                                    g.spectator_truth.clone(),
                                    g.draft_rad_picks.clone(),
                                    g.draft_dire_picks.clone(),
                                )
                            })
                            .unwrap_or_default();
                        if cfg.side_pref == SidePref::Auto {
                            if let Some(true_side) = gsi_team {
                                if handoff.ally_side != true_side {
                                    handoff.ally_side = true_side;
                                    // Stale roster belonged to the wrong side: re-discover fresh
                                    handoff.enemy_roster.clear();
                                }
                            }
                        }
                        let (auth_enemy_ids, auth_slot_ids) = extract_authoritative_enemy_roster(
                            &spectator_truth,
                            &draft_rad,
                            &draft_dire,
                            handoff.ally_side,
                            gsi_my_hero,
                        );
                        let auth_ally_ids = extract_authoritative_ally_ids(
                            &spectator_truth,
                            &draft_rad,
                            &draft_dire,
                            handoff.ally_side,
                        );
                        last_handoff = Some(handoff.clone());
                        match LiveTacticalSession::build(
                            &cfg,
                            &hero_db,
                            SessionBuildInputs {
                                handoff,
                                match_id: gsi_match_id,
                                exclude_hero_id: gsi_my_hero,
                                auth_enemy_ids,
                                auth_slot_ids,
                                auth_ally_ids,
                                allow_screen_scan: capture::is_dota2_foreground(),
                                prescanned: None,
                            },
                        ) {
                            Ok(s) => {
                                if !s.enemy_roster.is_empty() {
                                    if let Some(ref mut lh) = last_handoff {
                                        lh.enemy_roster = s.enemy_roster.clone();
                                    }
                                }
                                let names: Vec<String> = s
                                    .enemy_ids
                                    .iter()
                                    .map(|&id| hero_db.hero_name(id))
                                    .collect();
                                let source = if s.authoritative_roster {
                                    "GSI"
                                } else {
                                    "顶栏"
                                };
                                diagnostics::info(
                                    "局内战术引擎已启动",
                                    format!(
                                        "我方 {:?} · 敌方 {} 人({}) [{}] · 模式 {:?}",
                                        s.ally_side,
                                        s.enemy_ids.len(),
                                        source,
                                        names.join("/"),
                                        cfg.tactical.unit_query_mode
                                    ),
                                );
                                session = Some(s);
                                force_emit = true;
                            }
                            Err(err) => {
                                diagnostics::warn("启动局内战术引擎失败", err);
                            }
                        }
                    }
                    TacticalCmd::StopMatch => {
                        if session.take().is_some() {
                            last_handoff = None;
                            capture::trim_process_memory();
                        }
                    }
                    TacticalCmd::SetMode(m) => {
                        mode = m;
                        force_emit = true;
                    }
                    TacticalCmd::SetClickThrough(ct) => {
                        click_through = ct;
                        force_emit = true;
                    }
                    TacticalCmd::ManualToggleItem { hero_id, slug } => {
                        if let Some(s) = session.as_mut() {
                            let clock = shared_gsi
                                .lock()
                                .ok()
                                .map(|g| g.map_clock.clock_time)
                                .unwrap_or(0);
                            s.item_store.manual_toggle_item(hero_id, &slug, clock);
                            force_emit = true;
                        }
                    }
                    TacticalCmd::Shutdown => return,
                }
            }

            let Some(s) = session.as_mut() else {
                continue;
            };
            if mode == TacticalHudMode::Hidden {
                continue;
            }

            let (
                map_clock,
                self_hero,
                spectator_truth,
                gsi_team,
                gsi_my_hero,
                gsi_match_id,
                draft_rad,
                draft_dire,
            ) = match shared_gsi.lock() {
                Ok(g) => (
                    g.map_clock.clone(),
                    g.self_hero.clone(),
                    g.spectator_truth.clone(),
                    g.team,
                    g.my_hero_id,
                    g.match_id.clone(),
                    g.draft_rad_picks.clone(),
                    g.draft_dire_picks.clone(),
                ),
                Err(_) => continue,
            };

            let dota_fg = capture::is_dota2_foreground();

            // Reset cleanly when switching directly between two live/spectated matches.
            if !gsi_match_id.is_empty() && !s.match_id.is_empty() && gsi_match_id != s.match_id {
                let next_side = if cfg.side_pref == SidePref::Auto {
                    gsi_team.unwrap_or(s.ally_side)
                } else {
                    s.ally_side
                };
                let (auth_enemy_ids, auth_slot_ids) = extract_authoritative_enemy_roster(
                    &spectator_truth,
                    &draft_rad,
                    &draft_dire,
                    next_side,
                    gsi_my_hero,
                );
                let auth_ally_ids = extract_authoritative_ally_ids(
                    &spectator_truth,
                    &draft_rad,
                    &draft_dire,
                    next_side,
                );
                let fresh = MatchContextHandoff {
                    ally_side: next_side,
                    ally_roster: Vec::new(),
                    enemy_roster: Vec::new(),
                    d2pt_timings: HashMap::new(),
                };
                last_handoff = Some(fresh.clone());
                if let Ok(rebuilt) = LiveTacticalSession::build(
                    &cfg,
                    &hero_db,
                    SessionBuildInputs {
                        handoff: fresh,
                        match_id: gsi_match_id.clone(),
                        exclude_hero_id: gsi_my_hero,
                        auth_enemy_ids,
                        auth_slot_ids,
                        auth_ally_ids,
                        allow_screen_scan: dota_fg,
                        prescanned: None,
                    },
                ) {
                    if !rebuilt.enemy_roster.is_empty() {
                        if let Some(ref mut lh) = last_handoff {
                            lh.enemy_roster = rebuilt.enemy_roster.clone();
                        }
                    }
                    let names: Vec<String> = rebuilt
                        .enemy_ids
                        .iter()
                        .map(|&id| hero_db.hero_name(id))
                        .collect();
                    diagnostics::info(
                        "切换对局并重建战术引擎",
                        format!(
                            "match={} · 我方 {:?} · 敌方 {} 人 [{}]",
                            rebuilt.match_id,
                            rebuilt.ally_side,
                            rebuilt.enemy_ids.len(),
                            names.join("/")
                        ),
                    );
                    session = Some(rebuilt);
                    continue;
                }
            } else if s.match_id.is_empty() && !gsi_match_id.is_empty() {
                s.match_id = gsi_match_id.clone();
            }

            // Self-heal ally_side immediately if GSI reports a different team than initial handoff
            if cfg.side_pref == SidePref::Auto {
                if let Some(true_side) = gsi_team {
                    if true_side != s.ally_side {
                        let (auth_enemy_ids, auth_slot_ids) = extract_authoritative_enemy_roster(
                            &spectator_truth,
                            &draft_rad,
                            &draft_dire,
                            true_side,
                            gsi_my_hero,
                        );
                        let auth_ally_ids = extract_authoritative_ally_ids(
                            &spectator_truth,
                            &draft_rad,
                            &draft_dire,
                            true_side,
                        );
                        let corrected = MatchContextHandoff {
                            ally_side: true_side,
                            ally_roster: Vec::new(),
                            enemy_roster: Vec::new(),
                            d2pt_timings: last_handoff
                                .as_ref()
                                .map(|h| h.d2pt_timings.clone())
                                .unwrap_or_default(),
                        };
                        last_handoff = Some(corrected.clone());
                        if let Ok(rebuilt) = LiveTacticalSession::build(
                            &cfg,
                            &hero_db,
                            SessionBuildInputs {
                                handoff: corrected,
                                match_id: gsi_match_id.clone(),
                                exclude_hero_id: gsi_my_hero,
                                auth_enemy_ids,
                                auth_slot_ids,
                                auth_ally_ids,
                                allow_screen_scan: dota_fg,
                                prescanned: None,
                            },
                        ) {
                            if !rebuilt.enemy_roster.is_empty() {
                                if let Some(ref mut lh) = last_handoff {
                                    lh.enemy_roster = rebuilt.enemy_roster.clone();
                                }
                            }
                            let names: Vec<String> = rebuilt
                                .enemy_ids
                                .iter()
                                .map(|&id| hero_db.hero_name(id))
                                .collect();
                            diagnostics::info(
                                "GSI 修正我方阵营并重建战术引擎",
                                format!(
                                    "我方 {:?} · 敌方 {} 人 [{}]",
                                    rebuilt.ally_side,
                                    rebuilt.enemy_ids.len(),
                                    names.join("/")
                                ),
                            );
                            session = Some(rebuilt);
                            continue;
                        }
                    }
                }
            }

            // Sync authoritative public enemy lineup from GSI (spectator multi-team payload or
            // full 5-pick GSI draft) so CV noise can never inject phantom heroes like Lycan.
            let (auth_enemy_ids, auth_slot_ids) = extract_authoritative_enemy_roster(
                &spectator_truth,
                &draft_rad,
                &draft_dire,
                s.ally_side,
                gsi_my_hero,
            );
            if !auth_enemy_ids.is_empty() {
                let mut auth_sorted = auth_enemy_ids.clone();
                let mut cur_sorted = s.enemy_ids.clone();
                auth_sorted.sort_unstable();
                cur_sorted.sort_unstable();
                if !s.authoritative_roster || auth_sorted != cur_sorted {
                    let h = last_handoff.clone().unwrap_or_else(|| MatchContextHandoff {
                        ally_side: s.ally_side,
                        ally_roster: s.ally_roster.clone(),
                        enemy_roster: Vec::new(),
                        d2pt_timings: HashMap::new(),
                    });
                    let auth_ally_ids = extract_authoritative_ally_ids(
                        &spectator_truth,
                        &draft_rad,
                        &draft_dire,
                        s.ally_side,
                    );
                    if let Ok(mut rebuilt) = LiveTacticalSession::build(
                        &cfg,
                        &hero_db,
                        SessionBuildInputs {
                            handoff: h,
                            match_id: gsi_match_id.clone(),
                            exclude_hero_id: gsi_my_hero,
                            auth_enemy_ids,
                            auth_slot_ids,
                            auth_ally_ids,
                            allow_screen_scan: dota_fg,
                            prescanned: None,
                        },
                    ) {
                        if let Some(ref mut lh) = last_handoff {
                            lh.enemy_roster = rebuilt.enemy_roster.clone();
                        }
                        if let Some(old_s) = session.take() {
                            rebuilt.tracker.carry_over_tracks(&old_s.tracker);
                            rebuilt.prev_visible = old_s.prev_visible;
                            rebuilt.prev_alive = old_s.prev_alive;
                            rebuilt.camp_tracker = old_s.camp_tracker;
                            rebuilt.lane_forecaster = old_s.lane_forecaster;
                            rebuilt.farm_planner = old_s.farm_planner;
                            rebuilt.spectator_focus_hero = old_s.spectator_focus_hero;
                            rebuilt.last_route_diag_state = old_s.last_route_diag_state;
                            rebuilt.last_minimap_frame = old_s.last_minimap_frame;
                        }
                        let names: Vec<String> = rebuilt
                            .enemy_ids
                            .iter()
                            .map(|&id| hero_db.hero_name(id))
                            .collect();
                        diagnostics::info(
                            "GSI 同步观战/公开敌方阵容",
                            format!("敌方 {} 人 [{}]", rebuilt.enemy_ids.len(), names.join("/")),
                        );
                        session = Some(rebuilt);
                        continue;
                    }
                }
            }

            let clock = map_clock.clock_time;
            let now = Instant::now();

            // 0. If roster OR visual topbar slot bindings / tournament layout are not settled yet, retry
            let bound_slots = s
                .enemy_topbar_slot_ids
                .iter()
                .flatten()
                .filter(|id| s.enemy_ids.contains(id))
                .count();
            let retry_interval = if s.enemy_ids.is_empty() {
                Duration::from_secs(1)
            } else {
                Duration::from_secs(5)
            };
            let needs_retry = if s.authoritative_roster {
                !s.topbar_layout_verified && s.roster_retry_count < 6
            } else {
                (s.enemy_ids.len() < 5 || bound_slots < s.enemy_ids.len())
                    && s.roster_retry_count < 12
            };
            if dota_fg
                && needs_retry
                && now.duration_since(s.last_roster_retry_at) >= retry_interval
            {
                s.last_roster_retry_at = now;
                s.roster_retry_count += 1;
                let whitelist = s.authoritative_roster.then_some(s.enemy_ids.as_slice());
                let disc = discover_enemy_roster_oneshot(
                    &cfg,
                    &hero_db,
                    s.ally_side,
                    gsi_my_hero,
                    whitelist,
                );
                if s.authoritative_roster {
                    if let Some(br) = disc.winning_rects {
                        s.enemy_topbar_rects = br;
                        s.enemy_topbar_slot_ids = merge_slot_bindings(
                            disc.slot_ids,
                            s.enemy_topbar_slot_ids,
                            &s.enemy_ids,
                        );
                        s.topbar_layout_verified = true;
                        diagnostics::info(
                            "顶部栏布局对齐",
                            format!(
                                "layout={} · 绑定 {}/{} 槽位",
                                disc.layout_name,
                                s.enemy_topbar_slot_ids.iter().flatten().count(),
                                s.enemy_ids.len()
                            ),
                        );
                    }
                } else {
                    let slot_ids = sanitize_topbar_slot_ids(disc.slot_ids, &s.enemy_ids);
                    let new_bound = slot_ids.iter().filter(|x| x.is_some()).count();
                    if new_bound > bound_slots
                        || (new_bound >= 4 && slot_ids != s.enemy_topbar_slot_ids)
                    {
                        s.enemy_topbar_slot_ids = slot_ids;
                        if let Some(br) = disc.winning_rects {
                            s.enemy_topbar_rects = br;
                            s.topbar_layout_verified = true;
                        }
                    }
                    if let Some(mut h) = last_handoff.clone() {
                        let merged =
                            reconcile_enemy_rosters(&s.enemy_roster, &disc.roster, &cfg, &hero_db);
                        let mut merged_ids: Vec<_> = merged.iter().map(|(id, _)| *id).collect();
                        let mut current_ids = s.enemy_ids.clone();
                        merged_ids.sort_unstable();
                        current_ids.sort_unstable();
                        let should_rebuild = merged_ids != current_ids
                            && (merged_ids.len() > current_ids.len()
                                || (merged_ids.len() >= current_ids.len()
                                    && disc.roster.len() >= 4));
                        if should_rebuild {
                            let retry_used = s.roster_retry_count;
                            h.enemy_roster = merged;
                            last_handoff = Some(h.clone());
                            if let Ok(mut rebuilt) = LiveTacticalSession::build(
                                &cfg,
                                &hero_db,
                                SessionBuildInputs {
                                    handoff: h,
                                    match_id: gsi_match_id.clone(),
                                    exclude_hero_id: gsi_my_hero,
                                    auth_enemy_ids: Vec::new(),
                                    auth_slot_ids: [None; 5],
                                    auth_ally_ids: Vec::new(),
                                    allow_screen_scan: false,
                                    prescanned: Some(PrescannedTopbar {
                                        rects: disc.winning_rects,
                                        slots: disc.slot_ids,
                                    }),
                                },
                            ) {
                                rebuilt.roster_retry_count = retry_used;
                                if let Some(old_s) = session.take() {
                                    // Preserve warm farming route, camp states, lane fronts, and
                                    // spectator focus across roster-completion rebuilds.
                                    rebuilt.tracker.carry_over_tracks(&old_s.tracker);
                                    rebuilt.prev_visible = old_s.prev_visible;
                                    rebuilt.prev_alive = old_s.prev_alive;
                                    rebuilt.camp_tracker = old_s.camp_tracker;
                                    rebuilt.lane_forecaster = old_s.lane_forecaster;
                                    rebuilt.farm_planner = old_s.farm_planner;
                                    rebuilt.spectator_focus_hero = old_s.spectator_focus_hero;
                                    rebuilt.last_route_diag_state = old_s.last_route_diag_state;
                                    rebuilt.last_minimap_frame = old_s.last_minimap_frame;
                                }
                                let names: Vec<String> = rebuilt
                                    .enemy_ids
                                    .iter()
                                    .map(|&id| hero_db.hero_name(id))
                                    .collect();
                                diagnostics::info(
                                    "局内顶部栏补全敌方阵容",
                                    format!(
                                        "layout={} · 敌方 {} 人 [{}]",
                                        disc.layout_name,
                                        rebuilt.enemy_ids.len(),
                                        names.join("/")
                                    ),
                                );
                                session = Some(rebuilt);
                                continue;
                            }
                        }
                    }
                }
            }

            // 0b. Retry allied topbar scan in-place if match started while alt-tabbed so
            // `ally_matcher` always distinguishes allied heroes from enemies near green creeps/Watchers.
            if dota_fg
                && s.ally_roster.len() < 4
                && s.ally_roster_retry_count < 3
                && now.duration_since(s.last_ally_retry_at) >= Duration::from_secs(4)
            {
                s.last_ally_retry_at = now;
                s.ally_roster_retry_count += 1;
                let disc_ally = discover_enemy_roster_oneshot(
                    &cfg,
                    &hero_db,
                    s.ally_side.opposite(),
                    None,
                    None,
                );
                if disc_ally.roster.len() > s.ally_roster.len() {
                    s.ally_roster = disc_ally.roster;
                    let mut all_ally_ids: Vec<u32> =
                        s.ally_roster.iter().map(|&(hid, _)| hid).collect();
                    if let Some(self_hid) = gsi_my_hero {
                        if self_hid > 0 && !all_ally_ids.contains(&self_hid) {
                            all_ally_ids.push(self_hid);
                        }
                    }
                    let ally_core_ids: Vec<u32> = s
                        .ally_roster
                        .iter()
                        .filter(|&&(hid, pos)| {
                            Some(hid) != gsi_my_hero
                                && matches!(pos, Position::Safe | Position::Mid | Position::Off)
                        })
                        .map(|&(hid, _)| hid)
                        .collect();
                    s.tracker.set_ally_hero_ids(&all_ally_ids);
                    s.tracker.set_ally_core_ids(&ally_core_ids);
                }
            }

            // 1. 5 Hz passive Unit Query Panel item sentinel (SideQueryPanel default: 6 slots)
            if dota_fg && now.duration_since(s.last_query_at) >= Duration::from_millis(200) {
                s.last_query_at = now;
                let (port_rect, item_rects): (NormRect, Vec<NormRect>) =
                    match cfg.tactical.unit_query_mode {
                        UnitQueryPanelMode::SideQueryPanel => (
                            cfg.tactical.side_query_portrait,
                            cfg.tactical.side_query_items.to_vec(),
                        ),
                        UnitQueryPanelMode::BottomConsole => {
                            let mut v = cfg.tactical.bottom_query_items.to_vec();
                            v.extend_from_slice(&cfg.tactical.bottom_query_backpack);
                            v.push(cfg.tactical.bottom_query_neutral);
                            (cfg.tactical.bottom_query_portrait, v)
                        }
                    };
                if let Ok(port_img) = capture::capture_primary_region(port_rect) {
                    if let Some((insp_hid, _)) = s.inspector.detect_inspected_enemy(&port_img) {
                        let newly_opened = s.active_inspected_hero != Some(insp_hid);
                        s.active_inspected_hero = Some(insp_hid);
                        let items_strip = bounding_rect(&item_rects);
                        if let Ok(strip_img) = capture::capture_primary_region(items_strip) {
                            let crops: Vec<_> = item_rects
                                .iter()
                                .map(|r| {
                                    capture::crop_norm_inside_strip(&strip_img, *r, items_strip)
                                })
                                .collect();
                            let refs: Vec<&_> = crops.iter().collect();
                            if s.inspector
                                .inspect_and_commit(&port_img, &refs, &mut s.item_store, clock)
                                .is_some()
                            {
                                if newly_opened {
                                    s.last_inspected_hero = Some((insp_hid, now));
                                }
                                force_emit = true;
                            }
                        }
                    } else {
                        s.active_inspected_hero = None;
                    }
                }
            }

            // 2. Two-tier minimap scan:
            //    - Full scan at ~3.3 Hz (300ms): all enemies, towers, vision grid, creep fronts, camps.
            //    - Fast flash probe at 10 Hz (100ms intermediate frames): diff-only scan catching
            //      split-second enemy flashes (Watcher captures / wave nukes) and rapid ghost display.
            if dota_fg && now.duration_since(s.last_minimap_at) >= Duration::from_millis(300) {
                s.last_minimap_at = now;
                s.last_flash_probe_at = now;
                if let Ok(mm_img) =
                    capture::capture_primary_region_scaled(cfg.tactical.minimap_rect, 288, 288)
                {
                    let mut hero_excl: Vec<(Side, [f32; 2])> = Vec::with_capacity(10);
                    if spectator_truth.is_spectator_payload {
                        for h in spectator_truth.heroes.values() {
                            if let Some(side) = h.side {
                                if h.alive && h.live_state.has_pos {
                                    hero_excl.push((side, [h.xpos, h.ypos]));
                                }
                            }
                        }
                    } else if self_hero.alive && self_hero.has_pos {
                        hero_excl.push((s.ally_side, [self_hero.xpos, self_hero.ypos]));
                    }
                    s.tracker.set_known_hero_exclusions(hero_excl);
                    let res = s.tracker.process_minimap_frame(&mm_img, &s.geom, clock);

                    // Trigger lightweight `待查` prompt and instant HUD refresh when a fogged
                    // enemy reappears (or a visible enemy newly drops into fog).
                    for (&hid, motion) in &s.tracker.enemies {
                        let was_vis = s.prev_visible.get(&hid).copied().unwrap_or(false);
                        if !was_vis && motion.visible_now {
                            s.item_store.on_enemy_reappeared(hid, clock);
                            force_emit = true;
                        } else if was_vis && !motion.visible_now {
                            force_emit = true;
                        }
                        s.prev_visible.insert(hid, motion.visible_now);
                    }

                    // Double-click topbar fallback (live play ONLY — disabled in spectator mode
                    // where the viewer pans cameras freely across all 10 heroes!).
                    // Only fires ONCE per newly opened hero portrait when the white camera box
                    // snapped sharply (>= 0.14 UV) within 0.8s, preventing panning from overwriting
                    // real minimap detections and causing 1-second ping-pong jumps.
                    if !spectator_truth.is_spectator_payload {
                        if let (Some((insp_hid, insp_t)), Some(cam_uv)) =
                            (s.last_inspected_hero, res.camera_box_uv)
                        {
                            if now.duration_since(insp_t) <= Duration::from_millis(800) {
                                let jumped = s.prev_camera_box_uv.is_some_and(|prev| {
                                    ((cam_uv[0] - prev[0]).powi(2) + (cam_uv[1] - prev[1]).powi(2))
                                        .sqrt()
                                        >= 0.14
                                });
                                if jumped {
                                    let self_uv = self_hero.has_pos.then(|| {
                                        s.geom.overview.world_to_uv(self_hero.xpos, self_hero.ypos)
                                    });
                                    s.tracker.apply_double_click_camera_anchor(
                                        insp_hid, cam_uv, self_uv, &s.geom, clock,
                                    );
                                    s.last_inspected_hero = None;
                                }
                            } else {
                                s.last_inspected_hero = None;
                            }
                        }
                    } else {
                        s.last_inspected_hero = None;
                    }
                    s.prev_camera_box_uv = res.camera_box_uv;

                    s.last_minimap_frame = Some(res);
                }
            } else if dota_fg
                && s.last_minimap_frame.is_some()
                && s.tracker.needs_flash_probe()
                && now.duration_since(s.last_flash_probe_at) >= Duration::from_millis(100)
            {
                s.last_flash_probe_at = now;
                if let Ok(mm_img) =
                    capture::capture_primary_region_scaled(cfg.tactical.minimap_rect, 288, 288)
                {
                    let flash_changed =
                        s.tracker.probe_brief_enemy_flashes(&mm_img, &s.geom, clock);
                    if flash_changed {
                        force_emit = true;
                    }
                    for (&hid, motion) in &s.tracker.enemies {
                        let was_vis = s.prev_visible.get(&hid).copied().unwrap_or(false);
                        if !was_vis && motion.visible_now {
                            s.item_store.on_enemy_reappeared(hid, clock);
                            force_emit = true;
                        } else if was_vis && !motion.visible_now {
                            force_emit = true;
                        }
                        s.prev_visible.insert(hid, motion.visible_now);
                    }
                }
            }

            // 3. 2 Hz enemy top-bar alive/dead scan + 18-zone HMM diffusion & decision push
            if force_emit || now.duration_since(s.last_eval_at) >= Duration::from_millis(500) {
                let eval_dt_secs = now
                    .duration_since(s.last_eval_at)
                    .as_secs_f32()
                    .clamp(0.02, 4.0);
                s.last_eval_at = now;

                if dota_fg && !s.enemy_ids.is_empty() {
                    let mut visual_fallback_slots: Vec<(usize, u32)> = Vec::new();
                    if spectator_truth.is_spectator_payload {
                        for (slot_idx, opt_hid) in s.enemy_topbar_slot_ids.iter().enumerate() {
                            if let Some(hid) = *opt_hid {
                                if let Some(sh) = spectator_truth.heroes.get(&hid) {
                                    s.tracker.set_enemy_alive_authoritative(
                                        hid, sh.alive, &s.geom, clock,
                                    );
                                } else {
                                    visual_fallback_slots.push((slot_idx, hid));
                                }
                            }
                        }
                    } else {
                        for (slot_idx, opt_hid) in s.enemy_topbar_slot_ids.iter().enumerate() {
                            if let Some(hid) = *opt_hid {
                                visual_fallback_slots.push((slot_idx, hid));
                            }
                        }
                    }

                    if !visual_fallback_slots.is_empty() {
                        let tb_rects = *s.enemy_topbar_rects();
                        let strip = bounding_rect(&tb_rects);
                        if let Ok(strip_img) = capture::capture_primary_region(strip) {
                            let crops: Vec<_> = tb_rects
                                .iter()
                                .map(|r| capture::crop_norm_inside_strip(&strip_img, *r, strip))
                                .collect();
                            // Strictly pair each visual topbar slot crop with its exact bound hero_id
                            // (NEVER zip position-sorted `enemy_ids` against visual slot order!).
                            let pairs: Vec<(u32, &_)> = visual_fallback_slots
                                .iter()
                                .filter_map(|&(slot_idx, hid)| {
                                    crops.get(slot_idx).map(|c| (hid, c))
                                })
                                .collect();
                            if !pairs.is_empty() {
                                s.tracker.update_enemy_topbar_alive(&pairs, &s.geom, clock);
                            }
                        }
                    }
                    for (&hid, motion) in &s.tracker.enemies {
                        let was_alive = s.prev_alive.get(&hid).copied().unwrap_or(true);
                        if was_alive && !motion.alive {
                            s.item_store.on_enemy_died(hid);
                        }
                        s.prev_alive.insert(hid, motion.alive);
                    }
                }

                s.item_store.tick_timing_windows(clock);
                if let Some(ref mm_frame) = s.last_minimap_frame {
                    // In Watch Live / Replay spectator mode (`hero.team2`/`team3`), Valve GSI does
                    // not populate `self_hero`. Preview the farming route for the currently selected
                    // or camera-centered hero so routes can be audited live while spectating.
                    let spectator_preview =
                        if spectator_truth.is_spectator_payload && !self_hero.has_pos {
                            let cam_world = mm_frame
                                .camera_box_uv
                                .map(|uv| s.geom.overview.uv_to_world(uv[0], uv[1]));
                            spectator_truth.resolve_preview_hero(
                                cam_world,
                                s.ally_side,
                                s.spectator_focus_hero,
                            )
                        } else {
                            None
                        };

                    let (
                        effective_hero_id,
                        effective_farm_side,
                        effective_self_hero,
                        spectator_label,
                    ) = if let Some((focus_hid, focus_side, focus_self)) = spectator_preview {
                        if s.spectator_focus_hero != Some(focus_hid) {
                            s.spectator_focus_hero = Some(focus_hid);
                            s.farm_planner.reset();
                            s.camp_tracker.reset_self_tracking(focus_self.last_hits);
                            s.lane_forecaster.reset_self_tracking(focus_self.last_hits);
                            diagnostics::info(
                                "观战打钱路线预览",
                                format!(
                                    "跟随 {} ({:?}) · clock={}s",
                                    hero_db.hero_name(focus_hid),
                                    focus_side,
                                    clock
                                ),
                            );
                        }
                        let label = hero_db.hero_name(focus_hid);
                        (Some(focus_hid), focus_side, focus_self, Some(label))
                    } else {
                        if s.spectator_focus_hero.is_some() && !spectator_truth.is_spectator_payload
                        {
                            s.spectator_focus_hero = None;
                        }
                        (gsi_my_hero, s.ally_side, self_hero.clone(), None)
                    };

                    let mut snap = s.engine.evaluate_tick_with_dt(
                        &s.geom,
                        &map_clock,
                        &effective_self_hero,
                        mm_frame,
                        &s.tracker.enemies,
                        &s.item_store,
                        &hero_db,
                        mode,
                        click_through,
                        Some(eval_dt_secs),
                    );

                    // Merge live GSI building HP + minimap outer towers for lane & camp tracking
                    let mut tower_alive = mm_frame.outer_tower_alive.clone();
                    for (bname, &(hp, _)) in &map_clock.building_hp {
                        tower_alive.insert(bname.clone(), hp > 0);
                    }

                    // Keep camp availability & fused lane fronts warm continuously during match
                    let newly_cleared = s.camp_tracker.update(
                        &s.geom,
                        clock,
                        map_clock.paused,
                        &effective_self_hero,
                        Some(mm_frame),
                    );
                    s.lane_forecaster.update(
                        &s.geom,
                        clock,
                        map_clock.paused,
                        &mm_frame.creep_fronts,
                        &tower_alive,
                        &effective_self_hero,
                    );

                    // In Farm mode, automatically plan the 1-minute rolling 7.42a farming route
                    // for the current hero (or focused hero in spectator preview mode).
                    if mode == TacticalHudMode::Farm {
                        let profile = HeroFarmProfile::build(
                            effective_hero_id,
                            &s.geom,
                            &effective_self_hero,
                            s.camp_tracker.recent_observations(),
                        )
                        .with_wave_clear_observations(s.lane_forecaster.recent_wave_clear_secs());
                        let simulated_enemy_waves = s.lane_forecaster.simulate_enemy_waves(
                            &s.geom,
                            effective_farm_side,
                            clock,
                            &tower_alive,
                        );
                        snap.simulated_enemy_waves = simulated_enemy_waves;
                        let lane_waves = s.lane_forecaster.forecast_farmable_waves(
                            &s.geom,
                            effective_farm_side,
                            clock,
                            75.0,
                            &tower_alive,
                        );
                        // Collect allied Pos 1/2/3 core world positions (explicitly excluding Pos 4/5
                        // supports who do not clear safe lane waves) so TP / wave routing avoids
                        // overlapping with an allied core already farming that wave.
                        let ally_core_positions: Vec<[f32; 2]> = if spectator_label.is_some() {
                            let team_ids = spectator_truth.team_hero_ids(effective_farm_side);
                            let inferred = infer_roster_positions(&team_ids, &cfg, &hero_db);
                            inferred
                                .into_iter()
                                .filter(|&(hid, pos)| {
                                    Some(hid) != effective_hero_id
                                        && matches!(
                                            pos,
                                            Position::Safe | Position::Mid | Position::Off
                                        )
                                })
                                .filter_map(|(hid, _)| {
                                    spectator_truth
                                        .heroes
                                        .get(&hid)
                                        .filter(|h| h.alive && h.live_state.has_pos)
                                        .map(|h| [h.xpos, h.ypos])
                                })
                                .collect()
                        } else {
                            mm_frame
                                .ally_core_positions
                                .iter()
                                .filter(|&&(hid, world)| {
                                    if Some(hid) == effective_hero_id {
                                        return false;
                                    }
                                    if effective_self_hero.has_pos {
                                        let dx = world[0] - effective_self_hero.xpos;
                                        let dy = world[1] - effective_self_hero.ypos;
                                        if (dx * dx + dy * dy).sqrt() < 450.0 {
                                            return false;
                                        }
                                    }
                                    true
                                })
                                .map(|&(_, world)| world)
                                .collect()
                        };
                        let hero_pos_rates =
                            effective_hero_id.and_then(|hid| hero_db.pos_rates.get(&hid).copied());

                        // When spectating a hero on the opposite team from `s.ally_side`, avoid
                        // feeding `snap.zones` (which treat their own teammates as red threats).
                        let opposite_side_zones =
                            if spectator_label.is_some() && effective_farm_side != s.ally_side {
                                Some(build_spectator_neutral_zones(
                                    effective_farm_side,
                                    &snap.zones,
                                ))
                            } else {
                                None
                            };
                        let planner_zones = opposite_side_zones.as_deref().unwrap_or(&snap.zones);
                        let planner_smoke = if opposite_side_zones.is_some() {
                            RiskLevel::Safe
                        } else {
                            snap.smoke_risk
                        };

                        let route_opt = s.farm_planner.update_with_context(
                            &s.geom,
                            effective_farm_side,
                            clock,
                            map_clock.paused,
                            &effective_self_hero,
                            &profile,
                            &s.camp_tracker,
                            &newly_cleared,
                            &lane_waves,
                            planner_zones,
                            planner_smoke,
                            &tower_alive,
                            &ally_core_positions,
                            hero_pos_rates.as_ref(),
                        );

                        let diag_state = match route_opt.as_ref() {
                            Some(r) if !r.steps.is_empty() => "active",
                            Some(_) => "empty_steps",
                            None if !effective_self_hero.has_pos => "no_pos",
                            None if !effective_self_hero.alive => "dead",
                            None if clock < 0 => "pre_horn",
                            None => "none",
                        };
                        if s.last_route_diag_state != Some(diag_state) {
                            s.last_route_diag_state = Some(diag_state);
                            diagnostics::info(
                                "打钱路线状态",
                                format!(
                                    "state={} steps={} role={} clock={}s paused={} spectator={} hero={:?}",
                                    diag_state,
                                    route_opt.as_ref().map(|r| r.steps.len()).unwrap_or(0),
                                    route_opt
                                        .as_ref()
                                        .map(|r| r.role_style.zh_short())
                                        .unwrap_or("-"),
                                    clock,
                                    map_clock.paused,
                                    spectator_label.is_some(),
                                    effective_hero_id
                                ),
                            );
                        }

                        if opposite_side_zones.is_some() {
                            // Spectator is previewing a hero on the opposite team from `s.ally_side`:
                            // never draw opposite-team red "危" danger rings (which would mark that
                            // hero's own teammates as danger zones!).
                            snap.top_danger_zones.clear();
                            snap.threat_tracks.clear();
                            snap.hunt_targets.clear();
                            snap.hunt_counter_gank_zones.clear();
                            snap.evacuation_safe_zones.clear();
                            snap.risk_field_32.clear();
                            snap.evacuating = false;
                            snap.self_danger_level = RiskLevel::Safe;
                            snap.self_danger_score = 0.0;
                            snap.smoke_risk = RiskLevel::Safe;
                            snap.global_alerts.clear();
                        }

                        if let Some(route) = route_opt {
                            if !route.steps.is_empty() {
                                let base_summary = if let Some(ref hero_nm) = spectator_label {
                                    format!("观战·{hero_nm} | {}", route.summary_short)
                                } else {
                                    route.summary_short.clone()
                                };
                                snap.summary_line = if opposite_side_zones.is_none() {
                                    if snap.evacuating {
                                        let evac_str = snap
                                            .evacuation_safe_zones
                                            .first()
                                            .map(|z| z.zh_name())
                                            .unwrap_or("塔后");
                                        format!("⚠撤→{evac_str} | {base_summary}")
                                    } else if let Some(tr) = snap
                                        .threat_tracks
                                        .iter()
                                        .filter(|t| t.confirmed && t.opacity > 0.15)
                                        .max_by(|a, b| a.score.total_cmp(&b.score))
                                    {
                                        if !tr.label.is_empty() {
                                            format!(
                                                "{} · 禁:{}({})",
                                                base_summary,
                                                tr.zone_id.zh_name(),
                                                tr.label
                                            )
                                        } else {
                                            format!(
                                                "{} · 禁:{}",
                                                base_summary,
                                                tr.zone_id.zh_name()
                                            )
                                        }
                                    } else if let Some(&dz) =
                                        snap.top_danger_zones.iter().find(|&&zid| {
                                            snap.zones[zid.index()].threat_source
                                                == ZoneThreatSource::Visible
                                        })
                                    {
                                        let tag = &snap.zones[dz.index()].map_tag_short;
                                        if !tag.is_empty() {
                                            format!(
                                                "{} · 禁:{}({})",
                                                base_summary,
                                                dz.zh_name(),
                                                tag
                                            )
                                        } else {
                                            format!("{} · 禁:{}", base_summary, dz.zh_name())
                                        }
                                    } else {
                                        base_summary
                                    }
                                } else {
                                    base_summary
                                };
                            }
                            snap.farm_route = Some(route);
                        }
                    }

                    on_snapshot(snap);
                }
            }
        }
    });

    tx
}

#[cfg(test)]
#[path = "tactical_runtime_tests.rs"]
mod live_audit_tests;
