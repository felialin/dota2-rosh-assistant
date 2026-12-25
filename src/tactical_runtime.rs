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
                let eval_dt_secs = now.duration_since(s.last_eval_at).as_secs_f32().clamp(0.02, 4.0);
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
                                            format!("{} · 禁:{}", base_summary, tr.zone_id.zh_name())
                                        }
                                    } else if let Some(&dz) = snap.top_danger_zones.iter().find(|&&zid| {
                                        snap.zones[zid.index()].threat_source
                                            == ZoneThreatSource::Visible
                                    }) {
                                        let tag = &snap.zones[dz.index()].map_tag_short;
                                        if !tag.is_empty() {
                                            format!("{} · 禁:{}({})", base_summary, dz.zh_name(), tag)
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
mod live_audit_tests {
    use super::*;
    use crate::gsi::{LiveMapClockState, SelfLiveHeroState};
    use image::imageops::FilterType;

    #[test]
    #[ignore = "live 4K screenshot audit; set ROSH_LIVE_PROBE_PNG and run with --ignored --nocapture"]
    fn live_742a_full_screen_audit() {
        let png_path = std::env::var("ROSH_LIVE_PROBE_PNG")
            .expect("Set ROSH_LIVE_PROBE_PNG to a captured Dota 2 screenshot");
        let full = capture::load_image_file(std::path::Path::new(&png_path))
            .expect("Failed to load live screenshot");
        let cfg = AppConfig::load();
        let hero_db = HeroDb::load_from_cache();
        let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a geom");
        let _ = vpk::ensure_tactical_vpk_assets_extracted(&hero_db, false);
        let matcher = PortraitMatcher::load_all();

        println!(
            "=== LIVE AUDIT: {}x{} (patch {}) ===",
            full.width(),
            full.height(),
            TARGET_DOTA_PATCH
        );

        let hname = |id: u32| -> String {
            hero_db
                .heroes
                .get(&id)
                .map(|h| h.display_name().to_string())
                .unwrap_or_else(|| format!("#{id}"))
        };

        // 1. Exact 7.42a 16:9 default ingame topbar ROIs (accepting dead grayscale portraits >= 0.55)
        println!("\n--- [1] EXACT 7.42a INGAME TOPBAR ROIS ---");
        let (def_rad, def_dire) = config::default_16x9_ingame_topbar_rois();
        let mut detected_rad_ids: Vec<u32> = Vec::new();
        let mut detected_dire_ids: Vec<u32> = Vec::new();
        for (side_name, rects, is_rad) in [("Radiant", &def_rad, true), ("Dire", &def_dire, false)]
        {
            for (i, r) in rects.iter().enumerate() {
                let crop = capture::crop_norm(&full, *r);
                let out = matcher.match_slot(&crop, cfg.inner_crop_ratio, 0.35, 0.02);
                match out {
                    MatchOutcome::Matched {
                        hero_id,
                        score,
                        margin,
                        ..
                    } => {
                        if is_rad {
                            detected_rad_ids.push(hero_id);
                        } else {
                            detected_dire_ids.push(hero_id);
                        }
                        println!(
                            "  {side_name}[{i}] MATCHED #{hero_id} {} score={score:.3} margin={margin:.3}",
                            hname(hero_id)
                        );
                    }
                    MatchOutcome::Hovered {
                        best_score,
                        best_id: Some(hero_id),
                    } if best_score >= 0.55 => {
                        if is_rad {
                            detected_rad_ids.push(hero_id);
                        } else {
                            detected_dire_ids.push(hero_id);
                        }
                        println!(
                            "  {side_name}[{i}] DEAD_MATCHED #{hero_id} {} score={best_score:.3}",
                            hname(hero_id)
                        );
                    }
                    MatchOutcome::Unknown {
                        best_score,
                        best_id,
                    }
                    | MatchOutcome::Hovered {
                        best_score,
                        best_id,
                    } => {
                        let name = best_id.map(hname).unwrap_or_else(|| "?".to_string());
                        println!(
                            "  {side_name}[{i}] UNKNOWN best={best_id:?} {name} score={best_score:.3}"
                        );
                    }
                    MatchOutcome::Empty => println!("  {side_name}[{i}] EMPTY"),
                }
            }
        }

        // 2. Fast grid search exact 7.42a 16:9 topbar alignment on live screenshot
        println!("\n--- [2] FAST GRID SEARCH EXACT 7.42a TOPBAR ROIS ---");
        println!(
            "  Current defaults: rad[0]={:?} step={:.5} | dire[0]={:?} step={:.5}",
            cfg.tactical.ingame_radiant_topbar[0],
            cfg.tactical.ingame_radiant_topbar[1].x - cfg.tactical.ingame_radiant_topbar[0].x,
            cfg.tactical.ingame_dire_topbar[0],
            cfg.tactical.ingame_dire_topbar[1].x - cfg.tactical.ingame_dire_topbar[0].x,
        );
        let w_n = 64.0f32 / 1920.0;
        let h_n = 34.0f32 / 1080.0;
        for (side_name, base_min, base_max) in [
            ("Radiant", 0.275f32, 0.305f32),
            ("Dire", 0.540f32, 0.580f32),
        ] {
            let mut best_sum = -1.0f32;
            let mut best_cfg = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut best_hits: Vec<(usize, u32, f32, f32)> = Vec::new();
            for step_px in [62.0f32, 63.0, 64.0] {
                let st = step_px / 1920.0;
                for y_px in [0.0f32, 2.0, 4.0] {
                    let yy = y_px / 1080.0;
                    let mut x = base_min;
                    while x <= base_max {
                        let mut sum = 0.0f32;
                        let mut hits = Vec::new();
                        for i in 0..5 {
                            let r = NormRect::new(x + i as f32 * st, yy, w_n, h_n);
                            let crop = capture::crop_norm(&full, r);
                            match matcher.match_slot(&crop, cfg.inner_crop_ratio, 0.35, 0.02) {
                                MatchOutcome::Matched {
                                    hero_id,
                                    score,
                                    margin,
                                    ..
                                } => {
                                    sum += score + 0.5;
                                    hits.push((i, hero_id, score, margin));
                                }
                                MatchOutcome::Unknown {
                                    best_score,
                                    best_id,
                                }
                                | MatchOutcome::Hovered {
                                    best_score,
                                    best_id,
                                } => {
                                    sum += best_score;
                                    hits.push((i, best_id.unwrap_or(0), best_score, 0.0));
                                }
                                MatchOutcome::Empty => {}
                            }
                        }
                        if sum > best_sum {
                            best_sum = sum;
                            best_cfg = (x, st, yy, h_n);
                            best_hits = hits;
                        }
                        x += 0.003;
                    }
                }
            }
            println!(
                "  BEST {side_name}: start_x={:.5} ({:.1}px@1080p) step={:.5} ({:.1}px) y={:.5} h={:.5} sum={:.3}",
                best_cfg.0,
                best_cfg.0 * 1920.0,
                best_cfg.1,
                best_cfg.1 * 1920.0,
                best_cfg.2,
                best_cfg.3,
                best_sum
            );
            for (i, hid, sc, mg) in &best_hits {
                println!(
                    "    slot[{i}]: #{hid} {} score={sc:.3} margin={mg:.3}",
                    hname(*hid)
                );
            }
        }

        // 3. Minimap alignment & hero icon detection audit
        println!("\n--- [3] MINIMAP ALIGNMENT & HERO ICON DETECTION ---");
        let backdrop_path =
            AppConfig::cache_dir().join(format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png"));
        let backdrop_opt = backdrop_path.exists().then_some(backdrop_path.as_path());
        println!(
            "  Backdrop cached: {} ({})",
            backdrop_path.exists(),
            backdrop_path.display()
        );

        // Find best minimap square alignment against overview minimal image
        if let Some(bp) = backdrop_opt {
            if let Ok(bg_img) = image::open(bp) {
                let bg128 = bg_img
                    .resize_exact(128, 128, FilterType::Triangle)
                    .to_luma8();
                let bg_f: Vec<f32> = bg128.pixels().map(|p| p[0] as f32).collect();
                let bg_mean = bg_f.iter().sum::<f32>() / bg_f.len() as f32;
                let bg_std = (bg_f.iter().map(|v| (v - bg_mean).powi(2)).sum::<f32>()
                    / bg_f.len() as f32)
                    .sqrt()
                    .max(1e-5);
                let mut best = (-1.0f32, 0u32, 0u32, 0u32);
                for sz in (448..=492).step_by(4) {
                    for x0 in (0..=28).step_by(4) {
                        for y0 in (full.height() - sz - 28..=full.height() - sz).step_by(4) {
                            let crop = image::imageops::crop_imm(&full, x0, y0, sz, sz).to_image();
                            let c128 =
                                image::imageops::resize(&crop, 128, 128, FilterType::Triangle);
                            let mut sum = 0.0f32;
                            let mut cf = Vec::with_capacity(128 * 128);
                            for p in c128.pixels() {
                                let l =
                                    0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                                sum += l;
                                cf.push(l);
                            }
                            let cm = sum / cf.len() as f32;
                            let cs = (cf.iter().map(|v| (v - cm).powi(2)).sum::<f32>()
                                / cf.len() as f32)
                                .sqrt()
                                .max(1e-5);
                            let corr = cf
                                .iter()
                                .zip(bg_f.iter())
                                .map(|(a, b)| ((a - cm) / cs) * ((b - bg_mean) / bg_std))
                                .sum::<f32>()
                                / cf.len() as f32;
                            if corr > best.0 {
                                best = (corr, x0, y0, sz);
                            }
                        }
                    }
                }
                println!(
                    "  BEST MINIMAP OVERVIEW FIT: corr={:.4} px=({},{},{}x{}) norm=({:.5},{:.5},{:.5},{:.5})",
                    best.0,
                    best.1,
                    best.2,
                    best.3,
                    best.3,
                    best.1 as f32 / full.width() as f32,
                    best.2 as f32 / full.height() as f32,
                    best.3 as f32 / full.width() as f32,
                    best.3 as f32 / full.height() as f32
                );
            }
        }

        // Dynamically use the detected topbar heroes from this live screenshot
        let ally_side = match std::env::var("ROSH_LIVE_SIDE").as_deref() {
            Ok("Radiant") | Ok("radiant") => Side::Radiant,
            _ => Side::Dire,
        };
        let mm_raw = capture::crop_norm(&full, cfg.tactical.minimap_rect);
        let mm_288 = image::imageops::resize(&mm_raw, 288, 288, FilterType::Triangle);

        let rad_ids: Vec<u32> = if detected_rad_ids.len() == 5 {
            detected_rad_ids.clone()
        } else {
            vec![35, 20, 23, 44, 37]
        };
        let dire_ids: Vec<u32> = if detected_dire_ids.len() == 5 {
            detected_dire_ids.clone()
        } else {
            vec![39, 14, 71, 30, 48]
        };
        let enemy_ids_for_side: Vec<u32> = match ally_side {
            Side::Radiant => dire_ids.clone(),
            Side::Dire => rad_ids.clone(),
        };

        for icon_px in [None, Some(22.0f32), Some(24.0), Some(26.0)] {
            let mut tr = MinimapTracker::new(
                ally_side,
                &enemy_ids_for_side,
                cfg.tactical.minimap_visual_mode,
                icon_px,
                &geom,
                backdrop_opt,
            );
            let t0 = Instant::now();
            let res = tr.process_minimap_frame(&mm_288, &geom, 1172);
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
            let vis_pct = res.vision_grid.visible.iter().filter(|&&v| v).count() as f32 / 10.24;
            println!(
                "  MinimapTracker(ally={ally_side:?} icon_px={icon_px:?}, {elapsed_ms:.2}ms): {} detections, vision={vis_pct:.1}%, cam={:?}",
                res.detections.len(),
                res.camera_box_uv,
            );
            for d in &res.detections {
                let nm = d.hero_id.map(&hname).unwrap_or_else(|| "anon".to_string());
                println!(
                    "    -> {:?} {} conf={:.3} uv=({:.3},{:.3}) zone={}",
                    d.hero_id,
                    nm,
                    d.confidence,
                    d.uv[0],
                    d.uv[1],
                    d.zone_id.zh_name()
                );
            }
        }

        // 4. Farm & Hunt Mode live evaluation (5 frames so tower status settles)
        println!("\n--- [4] FARM & HUNT MODE LIVE EVALUATION (ally={ally_side:?}) ---");
        let priors = TacticalPriorsCatalog::load_embedded().expect("priors");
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
        let assigned =
            solver::infer_enemy_positions(&enemy_ids_for_side, &HashMap::new(), &prior_data);
        let rad_roster: Vec<(u32, Position)> = assigned
            .slots
            .into_iter()
            .flatten()
            .filter_map(|s| Position::from_pos_id(s.position).map(|p| (s.hero_id, p)))
            .collect();
        let mut tracker = MinimapTracker::new(
            ally_side,
            &enemy_ids_for_side,
            cfg.tactical.minimap_visual_mode,
            None,
            &geom,
            backdrop_opt,
        );
        let mut mm_res = tracker.process_minimap_frame(&mm_288, &geom, 1170);
        for f in 1..6 {
            mm_res = tracker.process_minimap_frame(&mm_288, &geom, 1170 + f);
        }
        let mut alive_towers: Vec<_> = mm_res
            .outer_tower_alive
            .iter()
            .filter(|(_, &v)| v)
            .map(|(k, _)| k.as_str())
            .collect();
        alive_towers.sort();
        let mut dead_towers: Vec<_> = mm_res
            .outer_tower_alive
            .iter()
            .filter(|(_, &v)| !v)
            .map(|(k, _)| k.as_str())
            .collect();
        dead_towers.sort();
        println!(
            "  OUTER TOWERS (5f): alive={} {:?} | dead={} {:?}",
            alive_towers.len(),
            alive_towers,
            dead_towers.len(),
            dead_towers
        );
        let vis_pct = mm_res.vision_grid.visible.iter().filter(|&&v| v).count() as f32 / 10.24;
        println!(
            "  VISION GRID: {vis_pct:.1}% lit | fronts={:?}",
            mm_res.creep_fronts
        );
        let mut item_store = EnemyItemStore::new(&priors.key_items);
        for &(hid, pos) in &rad_roster {
            let prof = priors.profile_for(hid, pos);
            item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
        }
        item_store.tick_timing_windows(1172);
        let mut engine = TacticalEngine::new(ally_side, &rad_roster, &geom, priors);
        let clock_state = LiveMapClockState {
            clock_time: 1172,
            daytime: false,
            nightstalker_night: false,
            ..Default::default()
        };
        let self_hero = SelfLiveHeroState {
            level: 4,
            alive: true,
            xpos: 6000.0,
            ypos: 5800.0,
            has_pos: true,
            has_bkb: false,
            has_dispel: false,
            has_escape_item: true,
            tp_ready: true,
            health_percent: 100,
            ..Default::default()
        };

        for m in [TacticalHudMode::Farm, TacticalHudMode::Hunt] {
            let snap = engine.evaluate_tick(
                &geom,
                &clock_state,
                &self_hero,
                &mm_res,
                &tracker.enemies,
                &item_store,
                &hero_db,
                m,
                true,
            );
            println!(
                "  MODE={m:?} smoke={:?} summary='{}'",
                snap.smoke_risk, snap.summary_line
            );
            println!("    top_safe_farm={:?}", snap.top_safe_farm);
            println!("    top_danger_zones={:?}", snap.top_danger_zones);
            for ht in &snap.hunt_targets {
                println!(
                    "    hunt: {} -> {} ({:.0}%) iso={:.2} cg={:?} score={:.2} '{}'",
                    ht.hero_name,
                    ht.primary_zone_name,
                    ht.primary_prob * 100.0,
                    ht.isolation_score,
                    ht.counter_gank_risk,
                    ht.gank_window_score,
                    ht.reason_short
                );
            }
            for e in &snap.enemies {
                let badges: Vec<String> = e
                    .item_badges
                    .iter()
                    .map(|b| format!("{}({})", b.zh_short, b.state))
                    .collect();
                println!(
                    "    enemy: {} pos={} alive={} vis={} miss={}s pred={:?}({:.0}%) insp={} items={:?}",
                    e.hero_name,
                    e.assigned_pos,
                    e.alive,
                    e.visible_now,
                    e.missing_secs,
                    e.predicted_zone,
                    e.predicted_prob * 100.0,
                    e.needs_inspect,
                    badges
                );
            }
        }
        let _ = dire_ids;
    }

    #[test]
    fn authoritative_spectator_roster_uses_public_team_ids_without_phantom_heroes() {
        use crate::gsi::SpectatorHeroTruth;
        let mut truth = SpectatorGroundTruth {
            is_spectator_payload: true,
            heroes: HashMap::new(),
        };
        for (idx, hid) in [19u32, 21, 50, 126, 7].into_iter().enumerate() {
            truth.heroes.insert(
                hid,
                SpectatorHeroTruth {
                    hero_id: hid,
                    side: Some(Side::Dire),
                    slot_index: Some(idx as u8),
                    alive: true,
                    ..Default::default()
                },
            );
        }
        truth.heroes.insert(
            1,
            SpectatorHeroTruth {
                hero_id: 1,
                side: Some(Side::Radiant),
                slot_index: Some(0),
                alive: true,
                ..Default::default()
            },
        );
        let (ids, slots) =
            extract_authoritative_enemy_roster(&truth, &[], &[], Side::Radiant, None);
        assert_eq!(ids, vec![19, 21, 50, 126, 7]);
        assert!(!ids.contains(&77), "Lycan must not appear");
        assert_eq!(slots, [Some(19), Some(21), Some(50), Some(126), Some(7)]);
    }

    #[test]
    fn resolve_topbar_rejects_low_confidence_phantom_lycan_and_respects_whitelist() {
        use crate::matcher::MatchCandidate;
        let outcomes = [
            // Simulated tournament team banner matching Lycan (#77) weakly at 0.48
            MatchOutcome::Matched {
                hero_id: 77,
                score: 0.48,
                margin: 0.04,
                top: vec![
                    MatchCandidate {
                        hero_id: 77,
                        score: 0.48,
                    },
                    MatchCandidate {
                        hero_id: 19,
                        score: 0.44,
                    },
                ],
            },
            MatchOutcome::Matched {
                hero_id: 19,
                score: 0.91,
                margin: 0.32,
                top: vec![MatchCandidate {
                    hero_id: 19,
                    score: 0.91,
                }],
            },
            MatchOutcome::Matched {
                hero_id: 21,
                score: 0.89,
                margin: 0.28,
                top: vec![MatchCandidate {
                    hero_id: 21,
                    score: 0.89,
                }],
            },
            MatchOutcome::Matched {
                hero_id: 50,
                score: 0.86,
                margin: 0.25,
                top: vec![MatchCandidate {
                    hero_id: 50,
                    score: 0.86,
                }],
            },
            MatchOutcome::Hovered {
                best_id: Some(77),
                best_score: 0.56,
            },
        ];

        // Without whitelist, strict in-game thresholds reject both noisy Lycan matches
        let (slots, ids, _) = resolve_topbar_slot_outcomes(
            &outcomes,
            None,
            None,
            INGAME_TOPBAR_MIN_THRESHOLD,
            INGAME_TOPBAR_MIN_MARGIN,
        );
        assert!(!ids.contains(&77));
        assert_eq!(ids.len(), 3);
        assert_eq!(slots[0], None);
        assert_eq!(slots[4], None);

        // With authoritative whitelist, even a higher-scoring phantom hero cannot enter
        let wl = [19u32, 21, 50, 126, 7];
        let mut with_strong_phantom = outcomes.clone();
        with_strong_phantom[0] = MatchOutcome::Matched {
            hero_id: 77,
            score: 0.72,
            margin: 0.20,
            top: vec![MatchCandidate {
                hero_id: 77,
                score: 0.72,
            }],
        };
        let (wl_slots, wl_ids, _) = resolve_topbar_slot_outcomes(
            &with_strong_phantom,
            None,
            Some(&wl),
            INGAME_TOPBAR_MIN_THRESHOLD,
            INGAME_TOPBAR_MIN_MARGIN,
        );
        assert!(!wl_ids.contains(&77));
        assert_eq!(wl_slots[0], None);
        assert_eq!(wl_ids.len(), 3);
    }

    #[test]
    fn reconcile_keeps_five_hero_roster_on_same_match_partial_scan_but_replaces_stale_draft() {
        let cfg = AppConfig::default();
        let hero_db = HeroDb::default();
        let existing = vec![
            (19, Position::Safe),
            (21, Position::Mid),
            (50, Position::HardSupport),
            (126, Position::SoftSupport),
            (7, Position::Off),
        ];
        // Same match, 1 hero occluded (4/5 overlap) -> keep all 5
        let same_partial = vec![
            (19, Position::Safe),
            (21, Position::Mid),
            (50, Position::HardSupport),
            (7, Position::Off),
        ];
        let kept = reconcile_enemy_rosters(&existing, &same_partial, &cfg, &hero_db);
        assert_eq!(kept.len(), 5);
        assert!(kept.iter().any(|(id, _)| *id == 126));

        // Same match, 1 hero misread in 1-frame topbar scan (4/5 overlap) -> MUST preserve Draft roster!
        let same_one_misread = vec![
            (19, Position::Safe),
            (21, Position::Mid),
            (50, Position::HardSupport),
            (131, Position::SoftSupport),
            (7, Position::Off),
        ];
        let kept_draft = reconcile_enemy_rosters(&existing, &same_one_misread, &cfg, &hero_db);
        assert_eq!(kept_draft.len(), 5);
        assert!(kept_draft.iter().any(|(id, _)| *id == 126));
        assert!(!kept_draft.iter().any(|(id, _)| *id == 131));

        // New match, 4 completely different heroes (0 overlap) -> replace stale draft
        let new_match = vec![
            (1, Position::Safe),
            (2, Position::Off),
            (3, Position::HardSupport),
            (4, Position::Mid),
        ];
        let replaced = reconcile_enemy_rosters(&existing, &new_match, &cfg, &hero_db);
        assert_eq!(replaced.len(), 4);
        assert!(replaced.iter().all(|(id, _)| [1, 2, 3, 4].contains(id)));
    }

    #[test]
    fn tournament_topbar_rois_shift_outward_by_one_slot() {
        let (std_rad, std_dire) = config::default_16x9_ingame_topbar_rois();
        let (t_rad, t_dire) = config::default_16x9_tournament_ingame_topbar_rois();
        let step = 62.0 / 1920.0;
        assert!(((std_rad[0].x - t_rad[0].x) - step).abs() < 1e-5);
        assert!(((t_dire[0].x - std_dire[0].x) - step).abs() < 1e-5);
    }

    #[test]
    #[ignore = "read-only live desktop minimap + engine watch audit; set ROSH_WATCH_SECS and ROSH_WATCH_DIR"]
    fn live_5min_watch_audit() {
        use crate::map_data::{MapOverviewBounds, TacticalZoneId};
        use std::io::Write;
        let duration_secs: u64 = std::env::var("ROSH_WATCH_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(300);
        let out_dir = std::path::PathBuf::from(
            std::env::var("ROSH_WATCH_DIR").unwrap_or_else(|_| "scratch/live_watch".to_string()),
        );
        let frames_dir = out_dir.join("frames");
        let _ = std::fs::create_dir_all(&frames_dir);
        let mut log = std::fs::File::create(out_dir.join("events.log")).expect("create events.log");

        let cfg = AppConfig::load();
        let hero_db = HeroDb::load_from_cache();
        let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a geom");
        let _ = vpk::ensure_tactical_vpk_assets_extracted(&hero_db, false);
        let priors = TacticalPriorsCatalog::load_embedded().expect("load 7.42a priors");

        // Parse latest roster + side from diagnostics.log so we match the running app's exact match
        let parse_latest_diag_roster = |hdb: &HeroDb| -> (Side, Vec<u32>) {
            let mut side = Side::Radiant;
            let mut ids: Vec<u32> = Vec::new();
            let diag_path = AppConfig::app_data_dir().join("diagnostics.log");
            if let Ok(txt) = std::fs::read_to_string(&diag_path) {
                for line in txt.lines().rev() {
                    if line.contains("局内战术引擎已启动")
                        || line.contains("GSI 同步观战/公开敌方阵容")
                    {
                        if line.contains("我方 Dire") {
                            side = Side::Dire;
                        } else if line.contains("我方 Radiant") {
                            side = Side::Radiant;
                        }
                        if let (Some(lb), Some(rb)) = (line.find('['), line.rfind(']')) {
                            let names = &line[lb + 1..rb];
                            for nm in names.split('/') {
                                let nm = nm.trim();
                                if let Some(h) = hdb.heroes.values().find(|h| {
                                    h.display_name() == nm
                                        || h.zh_name.as_deref() == Some(nm)
                                        || h.localized_name == nm
                                }) {
                                    if !ids.contains(&h.id) {
                                        ids.push(h.id);
                                    }
                                }
                            }
                        }
                        if ids.len() >= 5 {
                            break;
                        }
                    }
                }
            }
            (side, ids)
        };

        let (mut ally_side, mut enemy_ids) = parse_latest_diag_roster(&hero_db);
        // Also scan live topbar to discover all 5 allied heroes (and fallback enemy IDs if needed)
        let ally_disc =
            discover_enemy_roster_oneshot(&cfg, &hero_db, ally_side.opposite(), None, None);
        let ally_ids: Vec<u32> = ally_disc.roster.iter().map(|&(id, _)| id).collect();
        if enemy_ids.len() < 5 {
            let e_disc = discover_enemy_roster_oneshot(&cfg, &hero_db, ally_side, None, None);
            if !e_disc.roster.is_empty() {
                enemy_ids = e_disc.roster.iter().map(|&(id, _)| id).collect();
            }
        }
        let enemy_disc_slots = discover_enemy_roster_oneshot(
            &cfg,
            &hero_db,
            ally_side,
            None,
            (!enemy_ids.is_empty()).then_some(enemy_ids.as_slice()),
        );
        let enemy_tb_rects = enemy_disc_slots
            .winning_rects
            .unwrap_or(match ally_side.opposite() {
                Side::Radiant => cfg.tactical.ingame_radiant_topbar,
                Side::Dire => cfg.tactical.ingame_dire_topbar,
            });
        let enemy_tb_slots = sanitize_topbar_slot_ids(enemy_disc_slots.slot_ids, &enemy_ids);

        let enemy_roster = infer_roster_positions(&enemy_ids, &cfg, &hero_db);
        let backdrop_name = if cfg.tactical.minimap_simple_bg {
            format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png")
        } else {
            format!("map_overview_{TARGET_DOTA_PATCH}.png")
        };
        let backdrop_path = AppConfig::cache_dir().join(&backdrop_name);
        let backdrop_opt = backdrop_path.exists().then_some(backdrop_path.as_path());

        let mut tracker = MinimapTracker::new(
            ally_side,
            &enemy_ids,
            cfg.tactical.minimap_visual_mode,
            cfg.tactical.minimap_icon_px,
            &geom,
            backdrop_opt,
        );
        tracker.set_ally_hero_ids(&ally_ids);
        let mut hunt_engine = TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
        let mut farm_engine = TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
        let mut item_store = EnemyItemStore::new(&priors.key_items);
        for &(hid, pos) in &enemy_roster {
            let prof = priors.profile_for(hid, pos);
            item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
        }

        let enemy_names: Vec<String> = enemy_ids.iter().map(|&id| hero_db.hero_name(id)).collect();
        let ally_names: Vec<String> = ally_ids.iter().map(|&id| hero_db.hero_name(id)).collect();
        let _ = writeln!(
            log,
            "WATCH START duration={}s side={:?} simple_bg={} mode={:?} icon_px={:?} rect=({:.4},{:.4},{:.4},{:.4})\n  enemies=[{}]\n  allies=[{}]\n  topbar_slots={:?}",
            duration_secs,
            ally_side,
            cfg.tactical.minimap_simple_bg,
            cfg.tactical.minimap_visual_mode,
            cfg.tactical.minimap_icon_px,
            cfg.tactical.minimap_rect.x,
            cfg.tactical.minimap_rect.y,
            cfg.tactical.minimap_rect.w,
            cfg.tactical.minimap_rect.h,
            enemy_names.join("/"),
            ally_names.join("/"),
            enemy_tb_slots
        );
        println!(
            "LIVE WATCH STARTED: {}s, side={:?}, enemies=[{}], allies=[{}]",
            duration_secs,
            ally_side,
            enemy_names.join("/"),
            ally_names.join("/")
        );

        let draw_box =
            |img: &mut image::RgbaImage, cx: i32, cy: i32, r: i32, col: image::Rgba<u8>| {
                let (w, h) = (img.width() as i32, img.height() as i32);
                for dx in -r..=r {
                    for &y in &[cy - r, cy + r] {
                        let x = cx + dx;
                        if x >= 0 && x < w && y >= 0 && y < h {
                            img.put_pixel(x as u32, y as u32, col);
                        }
                    }
                }
                for dy in -r..=r {
                    for &x in &[cx - r, cx + r] {
                        let y = cy + dy;
                        if x >= 0 && x < w && y >= 0 && y < h {
                            img.put_pixel(x as u32, y as u32, col);
                        }
                    }
                }
            };

        let start = Instant::now();
        let mut tick: usize = 0;
        let mut saved_frames: usize = 0;
        let mut last_periodic_save: u64 = 0;
        let mut prev_vis: HashMap<u32, bool> = HashMap::new();
        let mut prev_det_uv: HashMap<u32, [f32; 2]> = HashMap::new();
        let mut prev_hunt_pos: HashMap<u32, (TacticalZoneId, [f32; 2])> = HashMap::new();
        let mut prev_hunt_pair: Vec<u32> = Vec::new();
        let mut vis_flip_count: HashMap<u32, usize> = HashMap::new();
        let mut det_frame_count: HashMap<u32, usize> = HashMap::new();
        let mut total_fg_frames: usize = 0;
        let mut jump_events: usize = 0;
        let mut hunt_jump_events: usize = 0;
        let mut hunt_swap_events: usize = 0;
        let mut last_roster_check = Instant::now();

        while start.elapsed().as_secs() < duration_secs {
            let loop_t0 = Instant::now();
            tick += 1;
            let elapsed_s = start.elapsed().as_secs();
            let dota_fg = capture::is_dota2_foreground();

            // Periodically check if the user switched matches in diagnostics.log
            if last_roster_check.elapsed().as_secs() >= 15 {
                last_roster_check = Instant::now();
                let (nside, nids) = parse_latest_diag_roster(&hero_db);
                if nids.len() == 5 && (nids != enemy_ids || nside != ally_side) {
                    ally_side = nside;
                    enemy_ids = nids;
                    let new_roster = infer_roster_positions(&enemy_ids, &cfg, &hero_db);
                    tracker = MinimapTracker::new(
                        ally_side,
                        &enemy_ids,
                        cfg.tactical.minimap_visual_mode,
                        cfg.tactical.minimap_icon_px,
                        &geom,
                        backdrop_opt,
                    );
                    tracker.set_ally_hero_ids(&ally_ids);
                    hunt_engine =
                        TacticalEngine::new(ally_side, &new_roster, &geom, priors.clone());
                    farm_engine =
                        TacticalEngine::new(ally_side, &new_roster, &geom, priors.clone());
                    let names: Vec<String> =
                        enemy_ids.iter().map(|&id| hero_db.hero_name(id)).collect();
                    let _ = writeln!(
                        log,
                        "[t={elapsed_s}s] MATCH SWITCHED -> side={ally_side:?} enemies=[{}]",
                        names.join("/")
                    );
                }
            }

            if !dota_fg && tick.is_multiple_of(10) {
                let _ = writeln!(
                    log,
                    "[t={elapsed_s}s] note: dota_fg=false (still capturing primary monitor)"
                );
            }
            total_fg_frames += 1;

            let mm_img =
                match capture::capture_primary_region_scaled(cfg.tactical.minimap_rect, 288, 288) {
                    Ok(img) => img,
                    Err(e) => {
                        let _ = writeln!(log, "[t={elapsed_s}s] minimap capture error: {e}");
                        std::thread::sleep(Duration::from_millis(500));
                        continue;
                    }
                };

            // Update enemy alive/dead from topbar crops every 2 ticks (~1s)
            if tick.is_multiple_of(2) {
                let strip = bounding_rect(&enemy_tb_rects);
                if let Ok(strip_img) = capture::capture_primary_region(strip) {
                    let crops: Vec<_> = enemy_tb_rects
                        .iter()
                        .map(|r| capture::crop_norm_inside_strip(&strip_img, *r, strip))
                        .collect();
                    let pairs: Vec<(u32, &_)> = enemy_tb_slots
                        .iter()
                        .enumerate()
                        .filter_map(|(i, oh)| (*oh).zip(crops.get(i)))
                        .collect();
                    if !pairs.is_empty() {
                        tracker.update_enemy_topbar_alive(&pairs, &geom, 1200 + elapsed_s as i32);
                    }
                }
            }

            let sim_clock = 1200 + elapsed_s as i32;
            let res = tracker.process_minimap_frame(&mm_img, &geom, sim_clock);
            let map_clock = LiveMapClockState {
                clock_time: sim_clock,
                daytime: true,
                ..Default::default()
            };
            let self_hero = SelfLiveHeroState {
                alive: true,
                has_pos: true,
                xpos: 0.0,
                ypos: 0.0,
                health_percent: 100,
                ..Default::default()
            };
            let hunt_snap = hunt_engine.evaluate_tick(
                &geom,
                &map_clock,
                &self_hero,
                &res,
                &tracker.enemies,
                &item_store,
                &hero_db,
                TacticalHudMode::Hunt,
                true,
            );
            let farm_snap = farm_engine.evaluate_tick(
                &geom,
                &map_clock,
                &self_hero,
                &res,
                &tracker.enemies,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            );

            let mut anomaly_tag: Option<String> = None;
            let mut per_hero_parts = Vec::new();
            let mut missing_probe_ids: Vec<u32> = Vec::new();
            for &hid in &enemy_ids {
                let hname = hero_db.hero_name(hid);
                let raw_det = res.detections.iter().find(|d| d.hero_id == Some(hid));
                if raw_det.is_some() {
                    *det_frame_count.entry(hid).or_default() += 1;
                }
                if let Some(st) = tracker.enemies.get(&hid) {
                    if let Some(&pv) = prev_vis.get(&hid) {
                        if pv != st.visible_now {
                            *vis_flip_count.entry(hid).or_default() += 1;
                            anomaly_tag.get_or_insert_with(|| format!("vis_flip_{hid}"));
                        }
                    }
                    prev_vis.insert(hid, st.visible_now);

                    if let Some(d) = raw_det {
                        if let Some(&puv) = prev_det_uv.get(&hid) {
                            let duv =
                                ((d.uv[0] - puv[0]).powi(2) + (d.uv[1] - puv[1]).powi(2)).sqrt();
                            if duv > 0.14 {
                                jump_events += 1;
                                anomaly_tag = Some(format!("det_jump_{hid}_{:.2}", duv));
                                let _ = writeln!(
                                    log,
                                    "  !! DET_JUMP {hname}({hid}): ({:.2},{:.2}) -> ({:.2},{:.2}) duv={:.2} conf={:.2} z={}",
                                    puv[0], puv[1], d.uv[0], d.uv[1], duv, d.confidence, d.zone_id.zh_name()
                                );
                            }
                        }
                        prev_det_uv.insert(hid, d.uv);
                    } else if st.alive {
                        missing_probe_ids.push(hid);
                    }

                    let uv_s = st
                        .last_seen_uv
                        .map(|u| format!("({:.2},{:.2})", u[0], u[1]))
                        .unwrap_or_else(|| "(-)".to_string());
                    let z_s = st.last_seen_zone.map(|z| z.zh_name()).unwrap_or("-");
                    let r_s = raw_det
                        .map(|d| format!("{:.2}", d.confidence))
                        .unwrap_or_else(|| "-".to_string());
                    per_hero_parts.push(format!(
                        "{}:a={} v={} r={} m={:.0}s {} {}",
                        hname,
                        if st.alive { 1 } else { 0 },
                        if st.visible_now { 1 } else { 0 },
                        r_s,
                        st.missing_secs,
                        z_s,
                        uv_s
                    ));
                }
            }

            // Track Hunt target jumps and target-pair swaps
            let cur_pair: Vec<u32> = hunt_snap
                .hunt_targets
                .iter()
                .take(2)
                .map(|t| t.hero_id)
                .collect();
            if !prev_hunt_pair.is_empty() && cur_pair != prev_hunt_pair {
                hunt_swap_events += 1;
                anomaly_tag.get_or_insert_with(|| "hunt_swap".to_string());
            }
            prev_hunt_pair = cur_pair;

            let mut hunt_parts = Vec::new();
            for t in hunt_snap.hunt_targets.iter().take(2) {
                if let Some(&(pz, puv)) = prev_hunt_pos.get(&t.hero_id) {
                    let duv = ((t.primary_uv[0] - puv[0]).powi(2)
                        + (t.primary_uv[1] - puv[1]).powi(2))
                    .sqrt();
                    if duv > 0.10 || pz != t.primary_zone {
                        hunt_jump_events += 1;
                        anomaly_tag = Some(format!("hunt_jump_{}", t.hero_id));
                        let _ = writeln!(
                            log,
                            "  !! HUNT_JUMP {}({}): {}({:.2},{:.2}) -> {}({:.2},{:.2}) vis={} m={}s p={:.0}%",
                            t.hero_name, t.hero_id, pz.zh_name(), puv[0], puv[1],
                            t.primary_zone.zh_name(), t.primary_uv[0], t.primary_uv[1],
                            t.visible_now, t.missing_secs, t.primary_prob * 100.0
                        );
                    }
                }
                prev_hunt_pos.insert(t.hero_id, (t.primary_zone, t.primary_uv));
                hunt_parts.push(format!(
                    "{}[v={} m={}s {} {:.0}% uv=({:.2},{:.2}) sc={:.2}]",
                    t.hero_name,
                    if t.visible_now { 1 } else { 0 },
                    t.missing_secs,
                    t.primary_zone.zh_name(),
                    t.primary_prob * 100.0,
                    t.primary_uv[0],
                    t.primary_uv[1],
                    t.gank_window_score
                ));
            }

            let mean_vis: f32 = TacticalZoneId::ALL
                .iter()
                .map(|&z| res.vision_grid.zone_coverage(&geom, z))
                .sum::<f32>()
                / TacticalZoneId::COUNT as f32;
            let danger_str: Vec<&str> = farm_snap
                .top_danger_zones
                .iter()
                .map(|z| z.zh_name())
                .collect();
            let crowded_str: Vec<String> = res
                .zone_crowded_enemy_floor
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .map(|(zi, &c)| format!("{}={}", TacticalZoneId::ALL[zi].zh_name(), c))
                .collect();

            if tick.is_multiple_of(2) || anomaly_tag.is_some() {
                let _ = writeln!(
                    log,
                    "[t={elapsed_s:>3}s] cal={:?} r_grn={} mvis={:.2} crowd=[{}] danger=[{}] smoke={:?}\n  heroes: {}\n  hunt:   {} | sum={}",
                    tracker.debug_calibrated_icon_px(),
                    tracker.debug_radiant_is_green(),
                    mean_vis,
                    crowded_str.join(","),
                    danger_str.join(","),
                    farm_snap.smoke_risk,
                    per_hero_parts.join(" | "),
                    hunt_parts.join(" ; "),
                    hunt_snap.summary_line
                );
            }

            // Every 10s OR on jump anomaly, run exhaustive unconstrained peak scan for undetected heroes!
            let periodic_probe = elapsed_s >= last_periodic_save + 15 || tick == 1;
            if (periodic_probe || anomaly_tag.is_some()) && !missing_probe_ids.is_empty() {
                for &hid in missing_probe_ids.iter().take(5) {
                    let peaks = tracker.debug_top_peaks_for_hero(&mm_img, &geom, hid, 2);
                    let _ = writeln!(
                        log,
                        "  PEAK_PROBE {}({hid}): {}",
                        hero_db.hero_name(hid),
                        if peaks.is_empty() {
                            "none>=0.38".to_string()
                        } else {
                            peaks.join(" || ")
                        }
                    );
                }
            }

            // Save raw + annotated minimap PNG on periodic checkpoints (every 30s) or major jumps (cap 18)
            let should_save_png = saved_frames < 18
                && (elapsed_s >= last_periodic_save + 30
                    || tick == 1
                    || anomaly_tag
                        .as_deref()
                        .is_some_and(|t| t.starts_with("det_jump") || t.starts_with("hunt_jump")));
            if should_save_png {
                if elapsed_s >= last_periodic_save + 30 || tick == 1 {
                    last_periodic_save = elapsed_s;
                }
                let tag = anomaly_tag
                    .clone()
                    .unwrap_or_else(|| "periodic".to_string());
                let raw_path = frames_dir.join(format!("t{:03}_{tag}_raw.png", elapsed_s));
                let _ = mm_img.save(&raw_path);

                let mut ann = mm_img.clone();
                for d in &res.detections {
                    let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(d.uv[0], d.uv[1]);
                    draw_box(
                        &mut ann,
                        (bu * 288.0) as i32,
                        (bv * 288.0) as i32,
                        11,
                        image::Rgba([0, 255, 80, 255]),
                    );
                }
                for t in hunt_snap.hunt_targets.iter().take(2) {
                    let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(
                        t.primary_uv[0],
                        t.primary_uv[1],
                    );
                    draw_box(
                        &mut ann,
                        (bu * 288.0) as i32,
                        (bv * 288.0) as i32,
                        14,
                        image::Rgba([255, 210, 0, 255]),
                    );
                }
                for &dz in &farm_snap.top_danger_zones {
                    let cuv = geom.zones[dz.index()].center_uv;
                    let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(cuv[0], cuv[1]);
                    draw_box(
                        &mut ann,
                        (bu * 288.0) as i32,
                        (bv * 288.0) as i32,
                        17,
                        image::Rgba([255, 50, 50, 255]),
                    );
                }
                let ann_path = frames_dir.join(format!("t{:03}_{tag}_ann.png", elapsed_s));
                let _ = ann.save(&ann_path);
                saved_frames += 1;
            }

            let _ = log.flush();
            let spent = loop_t0.elapsed();
            if spent < Duration::from_millis(500) {
                std::thread::sleep(Duration::from_millis(500) - spent);
            }
        }

        let summary = format!(
            "\n=== WATCH SUMMARY ({duration_secs}s, fg_frames={total_fg_frames}) ===\n  det_jumps={jump_events}, hunt_jumps={hunt_jump_events}, hunt_swaps={hunt_swap_events}, saved_frames={saved_frames}\n  per_hero_det_frames={:?}\n  per_hero_vis_flips={:?}\n",
            det_frame_count, vis_flip_count
        );
        let _ = writeln!(log, "{summary}");
        println!("{summary}");
    }

    #[test]
    #[ignore = "replays captured 288x288 live frames to verify 0 static FPs & full TP recall"]
    fn replay_16_live_watch_frames() {
        use crate::config::MinimapVisualMode;
        use crate::map_data::{MapOverviewBounds, TacticalZoneId};

        let frames_dir = std::path::PathBuf::from(
            std::env::var("ROSH_WATCH_DIR").unwrap_or_else(|_| "scratch/live_watch".to_string()),
        )
        .join("frames");
        let mut raw_paths: Vec<std::path::PathBuf> = std::fs::read_dir(&frames_dir)
            .expect("read frames dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.ends_with("_raw.png"))
            })
            .collect();
        raw_paths.sort();

        let cfg = AppConfig::load();
        let hero_db = HeroDb::load_from_cache();
        let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a geom");
        let priors = TacticalPriorsCatalog::load_embedded().expect("load 7.42a priors");
        let backdrop_name = if cfg.tactical.minimap_simple_bg {
            format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png")
        } else {
            format!("map_overview_{TARGET_DOTA_PATCH}.png")
        };
        let backdrop_path = AppConfig::cache_dir().join(&backdrop_name);
        let backdrop_opt = backdrop_path.exists().then_some(backdrop_path.as_path());

        let parse_ids = |var: &str, default: Vec<u32>| -> Vec<u32> {
            std::env::var(var)
                .ok()
                .map(|s| {
                    s.split(',')
                        .filter_map(|p| p.trim().parse::<u32>().ok())
                        .collect::<Vec<_>>()
                })
                .filter(|v| !v.is_empty())
                .unwrap_or(default)
        };
        let enemies = parse_ids("ROSH_WATCH_ENEMIES", vec![18u32, 19, 55, 63, 43]);
        let allies = parse_ids("ROSH_WATCH_ALLIES", vec![121u32]);
        let is_match1 = enemies == vec![18u32, 19, 55, 63, 43];
        let enemy_roster = infer_roster_positions(&enemies, &cfg, &hero_db);

        let backend_mode = std::env::var("ROSH_WATCH_BACKEND").unwrap_or_default();
        if backend_mode == "ab" {
            let mut tr_nn = MinimapTracker::new(
                Side::Radiant,
                &enemies,
                MinimapVisualMode::HeroIcons,
                None,
                &geom,
                backdrop_opt,
            );
            tr_nn.set_detector_backend(crate::config::MinimapDetectorBackend::NeuralOnnx);
            tr_nn.set_ally_hero_ids(&allies);

            let mut tr_zncc = MinimapTracker::new(
                Side::Radiant,
                &enemies,
                MinimapVisualMode::HeroIcons,
                None,
                &geom,
                backdrop_opt,
            );
            tr_zncc.set_detector_backend(crate::config::MinimapDetectorBackend::LegacyZncc);
            tr_zncc.set_ally_hero_ids(&allies);

            let mut nn_total_ms = 0.0f64;
            let mut zn_total_ms = 0.0f64;
            let mut nn_dets = 0usize;
            let mut zn_dets = 0usize;
            let mut agree_pairs = 0usize;
            for (idx, p) in raw_paths.iter().enumerate() {
                let fname = p.file_name().unwrap().to_string_lossy().to_string();
                let img = image::open(p).expect("open raw").to_rgba8();
                let clock = 1200 + (idx as i32) * 2;
                let t0 = Instant::now();
                let r_nn = tr_nn.process_minimap_frame(&img, &geom, clock);
                let dt_nn = t0.elapsed().as_secs_f64() * 1000.0;
                let t1 = Instant::now();
                let r_zn = tr_zncc.process_minimap_frame(&img, &geom, clock);
                let dt_zn = t1.elapsed().as_secs_f64() * 1000.0;
                if idx > 0 {
                    nn_total_ms += dt_nn;
                    zn_total_ms += dt_zn;
                }
                nn_dets += r_nn.detections.len();
                zn_dets += r_zn.detections.len();
                let fmt = |dets: &[crate::minimap_tracker::EnemyDetection]| -> String {
                    dets.iter()
                        .map(|d| {
                            let [bu, bv] =
                                MapOverviewBounds::overview_uv_to_block_uv(d.uv[0], d.uv[1]);
                            format!(
                                "{}({:.2} @{:.0},{:.0})",
                                hero_db.hero_name(d.hero_id.unwrap_or(0)),
                                d.confidence,
                                bu * 256.0,
                                bv * 256.0
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                for dn in &r_nn.detections {
                    if r_zn.detections.iter().any(|dz| {
                        dz.hero_id == dn.hero_id
                            && ((dz.uv[0] - dn.uv[0]).powi(2) + (dz.uv[1] - dn.uv[1]).powi(2))
                                .sqrt()
                                < 0.045
                    }) {
                        agree_pairs += 1;
                    }
                }
                println!(
                    "{fname:14} | NN({dt_nn:5.1}ms): [{}]\n               | ZN({dt_zn:5.1}ms): [{}]",
                    fmt(&r_nn.detections),
                    fmt(&r_zn.detections)
                );
            }
            let n = (raw_paths.len().saturating_sub(1)).max(1) as f64;
            println!(
                "\n=== REAL-GAME A/B SUMMARY ({} frames, excluding cold frame 0) ===\n  NeuralOnnx: total_dets={nn_dets}, avg_ms={:.2}ms/frame, cal_px={:?}\n  LegacyZncc: total_dets={zn_dets}, avg_ms={:.2}ms/frame, cal_px={:?}\n  Exact Same-Hero Same-Spot Agreement: {agree_pairs} detections",
                raw_paths.len(),
                nn_total_ms / n,
                tr_nn.debug_calibrated_icon_px(),
                zn_total_ms / n,
                tr_zncc.debug_calibrated_icon_px(),
            );
            return;
        }

        let mut tracker = MinimapTracker::new(
            Side::Radiant,
            &enemies,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            backdrop_opt,
        );
        if backend_mode == "zncc" {
            tracker.set_detector_backend(crate::config::MinimapDetectorBackend::LegacyZncc);
        }
        tracker.set_ally_hero_ids(&allies);
        let mut farm_engine =
            TacticalEngine::new(Side::Radiant, &enemy_roster, &geom, priors.clone());
        let mut hunt_engine =
            TacticalEngine::new(Side::Radiant, &enemy_roster, &geom, priors.clone());
        let mut item_store = EnemyItemStore::new(&priors.key_items);
        for &(hid, pos) in &enemy_roster {
            let prof = priors.profile_for(hid, pos);
            item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
        }
        let self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: -5200.0,
            ypos: -4900.0,
            health_percent: 100,
            ..Default::default()
        };

        let mut prev_det: HashMap<u32, [f32; 2]> = HashMap::new();
        let mut det_jumps = 0usize;
        let mut total_dets = 0usize;

        for (idx, p) in raw_paths.iter().enumerate() {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            // Skip the 2 alt-tab/desktop dark frames in Match 1 (t028, t030) just like live dota_fg gate
            if is_match1 && (fname.starts_with("t028_") || fname.starts_with("t030_")) {
                println!("{fname:28} [SKIPPED: dota_fg=false alt-tab frame]");
                continue;
            }
            let img = image::open(p).expect("open raw").to_rgba8();
            let clock = 1800 + (idx as i32) * 5;
            let map_clock = LiveMapClockState {
                clock_time: clock,
                daytime: true,
                ..Default::default()
            };
            let res = tracker.process_minimap_frame(&img, &geom, clock);
            let _ = tracker.probe_brief_enemy_flashes(&img, &geom, clock);

            let farm_snap = farm_engine.evaluate_tick(
                &geom,
                &map_clock,
                &self_hero,
                &res,
                &tracker.enemies,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            );
            let hunt_snap = hunt_engine.evaluate_tick(
                &geom,
                &map_clock,
                &self_hero,
                &res,
                &tracker.enemies,
                &item_store,
                &hero_db,
                TacticalHudMode::Hunt,
                true,
            );

            let mut dets_str = Vec::new();
            for d in &res.detections {
                total_dets += 1;
                let hid = d.hero_id.unwrap_or(0);
                if let Some(&puv) = prev_det.get(&hid) {
                    let duv = ((d.uv[0] - puv[0]).powi(2) + (d.uv[1] - puv[1]).powi(2)).sqrt();
                    if duv > 0.16 {
                        det_jumps += 1;
                    }
                }
                prev_det.insert(hid, d.uv);
                let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(d.uv[0], d.uv[1]);
                dets_str.push(format!(
                    "{}({:.2} @{:.0},{:.0} {})",
                    hero_db.hero_name(hid),
                    d.confidence,
                    bu * 288.0,
                    bv * 288.0,
                    d.zone_id.zh_name()
                ));
            }
            let danger: Vec<&str> = farm_snap
                .top_danger_zones
                .iter()
                .map(|z| z.zh_name())
                .collect();
            let hunt: Vec<String> = hunt_snap
                .hunt_targets
                .iter()
                .take(2)
                .map(|t| {
                    format!(
                        "{}[v={} m={}s {} {:.0}%]",
                        t.hero_name,
                        if t.visible_now { 1 } else { 0 },
                        t.missing_secs,
                        t.primary_zone.zh_name(),
                        t.primary_prob * 100.0
                    )
                })
                .collect();
            let mvis: f32 = TacticalZoneId::ALL
                .iter()
                .map(|&z| res.vision_grid.zone_coverage(&geom, z))
                .sum::<f32>()
                / TacticalZoneId::COUNT as f32;
            println!(
                "{fname:28} shift={:?} cal={:?} mvis={mvis:.2} dets=[{}] danger=[{}] hunt=[{}]",
                tracker.debug_calibrated_bg_shift(),
                tracker
                    .debug_calibrated_icon_px()
                    .map(|v| (v * 10.0).round() / 10.0),
                dets_str.join(", "),
                danger.join(","),
                hunt.join("; ")
            );

            let assert_mode = std::env::var("ROSH_WATCH_ASSERT").unwrap_or_default();
            if assert_mode == "none" {
                continue;
            }
            // Key ground-truth assertions from pixel audits:
            if is_match1 {
                if fname.starts_with("t000_") || fname.starts_with("t042_") {
                    assert_eq!(
                        res.detections.len(),
                        0,
                        "{fname} has 0 enemies visible; must produce 0 FPs, got {:?}",
                        dets_str
                    );
                }
                if fname.starts_with("t060_") {
                    let ids: Vec<u32> = res.detections.iter().filter_map(|d| d.hero_id).collect();
                    assert!(
                        ids.contains(&55),
                        "t060 must detect Dark Seer (55), got {:?}",
                        dets_str
                    );
                }
                if fname.starts_with("t084_") {
                    assert!(
                        !res.detections
                            .iter()
                            .any(|d| d.hero_id == Some(18) && d.uv[1] < 0.55),
                        "t084 must NOT falsely place Sven in top lane! got {:?}",
                        dets_str
                    );
                }
            } else if assert_mode == "v3" {
                // Match 3 (`live_watch_v3`): t009 has a giant golden `!` ping and 0 enemies!
                if fname.starts_with("t009_") {
                    assert_eq!(
                        res.detections.len(),
                        0,
                        "v3 t009 golden '!' ping must produce 0 FPs, got {:?}",
                        dets_str
                    );
                }
            } else {
                // Match 2 pixel-audited assertions (`live_watch_v2`):
                if fname.starts_with("t000_") || fname.starts_with("t047_") {
                    assert_eq!(
                        res.detections.len(),
                        0,
                        "Match 2 {fname} has 0 enemies visible; must produce 0 FPs, got {:?}",
                        dets_str
                    );
                }
                if fname.starts_with("t062_") {
                    assert!(
                        !res.detections.iter().any(|d| d.hero_id == Some(105)),
                        "Match 2 t062 must NOT trigger arrow-rider Techies FP below Dawnbreaker! got {:?}",
                        dets_str
                    );
                }
                if fname.starts_with("t095_") {
                    assert!(
                        !res.detections.iter().any(|d| d.hero_id == Some(112)),
                        "Match 2 t095 must NOT trigger top-HUD-bezel Winter Wyvern FP! got {:?}",
                        dets_str
                    );
                }
            }
        }
        println!(
            "REPLAY TOTAL: frames={}, total_dets={}, det_jumps={}",
            raw_paths.len(),
            total_dets,
            det_jumps
        );
    }

    #[test]
    fn real_4k_ingame_topbar_strip_matches_all_five_radiant_heroes() {
        let strip_path = std::path::Path::new("data/live_spectator_742a/topbar_strip_mid.png");
        if !strip_path.exists() {
            return;
        }
        let strip = capture::load_image_file(strip_path).expect("load topbar_strip_mid.png");
        let cfg = AppConfig::load();
        let hero_db = HeroDb::load_from_cache();
        let matcher = PortraitMatcher::load_all();
        if matcher.template_vec_count() == 0 {
            return;
        }
        let hname = |id: u32| -> String {
            hero_db
                .heroes
                .get(&id)
                .map(|h| h.display_name().to_string())
                .unwrap_or_else(|| format!("#{id}"))
        };
        let (def_rad, def_dire) = config::default_16x9_ingame_topbar_rois();
        let strip_rect = NormRect::new(0.18, 0.0, 0.64, 0.055);
        for (lbl, rects) in [
            ("def_RAD", &def_rad),
            ("cfg_RAD", &cfg.tactical.ingame_radiant_topbar),
            ("def_DIRE", &def_dire),
        ] {
            let (slots, ids, sc) = scan_topbar_candidate_rects_in_strip(
                &matcher,
                &cfg,
                &strip,
                strip_rect,
                rects,
                Side::Radiant,
                None,
                None,
            );
            let names: Vec<String> = slots
                .iter()
                .map(|o| o.map(&hname).unwrap_or_else(|| "-".into()))
                .collect();
            println!("{lbl:8} -> {}/5 sum={sc:.2} | {:?}", ids.len(), names);
            if lbl == "def_RAD" {
                // Known 5 Radiant heroes in topbar_strip_mid.png: Slark(93), SK(16), BM(38), DB(135), Lion(26)
                for expected in [93u32, 16, 38, 135, 26] {
                    assert!(
                        ids.contains(&expected),
                        "def_RAD must detect #{} ({}) cleanly, got {:?} ({:?})",
                        expected,
                        hname(expected),
                        ids,
                        names
                    );
                }
            }
        }
    }
}
