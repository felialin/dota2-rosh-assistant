//! Microscope 2: Decision & Farming Map Visual-Diff (`visual-snapshot` + `visual-diff`).
//!
//! - `visual-snapshot`: Drives the EXACT live causal `rosh-core` pipeline (`TacticalEngine` +
//!   `CampStateTracker` + `LaneWaveForecaster` + `FarmRoutePlanner`) over a `7.42a`
//!   `GoldenFixture742a`, curating deterministic high-signal keyframes across 4 scenarios
//!   (`pre_gank`, `stack_pull`, `core_farm`, `mid_late_pressure`) with strict zero fog leakage.
//! - `visual-diff`: Pairs BEFORE vs AFTER snapshots by deterministic `keyframe_id`, computes
//!   exact route/step-1/danger/gold/pre-gank diff metrics, auto-embeds `map_overview_7.42a.png`
//!   as base64 (or dark procedural fallback), and writes a single self-contained dark-mode
//!   interactive HTML inspection report (`decision_diff.html`).

use crate::ci_gate::GoldenFixture742a;
use crate::core_replay_eval::{
    assign_team_positions, index_combat_log_sightings, is_enemy_visible_to_ally,
    reconstruct_minimap_and_clock, replay_hero_id,
};
use crate::{HeroSample, ReplayDataset, TickSample};
use flate2::read::GzDecoder;
use rosh_core::enemy_items::EnemyItemStore;
use rosh_core::farm_graph::dist2d;
use rosh_core::farm_planner::{FarmRoutePlanner, FarmStepKind};
use rosh_core::farm_state::{CampStateTracker, CampStatus};
use rosh_core::farm_value_model::{FarmValueModels, PlannerWeights};
use rosh_core::hero_farm_profile::{FarmRoleStyle, HeroFarmProfile};
use rosh_core::lane_forecast::{LaneSplineSampler, LaneWaveForecaster};
use rosh_core::map_data::{MapGeometry742a, TacticalZoneId};
use rosh_core::tactical_engine::{
    RiskLevel, TacticalEngine, TacticalPriorsCatalog, ZoneThreatSource,
};
use rosh_core::types::{Position, SelfLiveHeroState, Side, TacticalHudMode, TARGET_DOTA_PATCH};
use rosh_core::vision::TrackedEnemyMotion;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const VISUAL_SNAPSHOT_SCHEMA_VERSION: u32 = 1;

// ============================================================================
// Serialized Snapshot & Diff Data Schema
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualSnapshot {
    pub schema_version: u32,
    pub patch: String,
    pub label: String,
    pub source_fixture: String,
    pub use_value_models: bool,
    pub weights_mode: String,
    pub total_frames: usize,
    pub avg_solve_us: f64,
    pub avg_gbdt_us: f64,
    pub keyframes: Vec<VisualKeyframe>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualKeyframe {
    pub keyframe_id: String,
    pub category: String,
    pub match_id: u64,
    pub ally_side: Side,
    pub clock_secs: i32,
    pub self_hero_id: u32,
    pub self_hero_name: String,
    pub self_role: String,
    pub self_uv: [f32; 2],
    pub self_level: u8,
    pub self_hp_pct: u8,
    pub smoke_risk: RiskLevel,
    pub zones: Vec<ZoneVisualState>,
    pub enemies: Vec<EnemyVisualState>,
    pub plan: Option<PlannedRouteVisual>,
    pub candidates: Vec<CandidateBreakdownVisual>,
    pub pro_future_25s_uv: Option<[f32; 2]>,
    pub pro_future_25s_zone: Option<TacticalZoneId>,
    pub ally_died_within_10s: bool,
    pub ally_death_zone: Option<TacticalZoneId>,
    pub ally_death_uv: Option<[f32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZoneVisualState {
    pub zone_id: TacticalZoneId,
    pub zh_name: String,
    pub center_uv: [f32; 2],
    pub radius_uv: f32,
    pub danger_score: f32,
    pub risk_level: RiskLevel,
    pub expected_enemies: f32,
    pub threat_source: ZoneThreatSource,
    pub has_ally_vision: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemyVisualState {
    pub hero_id: u32,
    pub hero_name: String,
    pub alive: bool,
    pub visible_to_ally: bool,
    pub missing_secs: f32,
    pub true_uv: [f32; 2],
    pub true_zone: TacticalZoneId,
    pub last_seen_uv: Option<[f32; 2]>,
    pub predicted_uv: [f32; 2],
    pub predicted_zone: TacticalZoneId,
    pub predicted_prob: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedRouteVisual {
    pub summary_short: String,
    pub replan_reason: String,
    pub total_expected_gold: u32,
    pub solve_us: f32,
    pub gbdt_us: f32,
    pub steps: Vec<RouteStepVisual>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteStepVisual {
    pub step_index: u8,
    pub node_key: String,
    pub label_zh: String,
    pub kind: FarmStepKind,
    pub uv: [f32; 2],
    pub waypoints_uv: Vec<[f32; 2]>,
    pub expected_gold: f32,
    pub eta_secs: f32,
    pub clear_secs: f32,
    pub risk_score: f32,
    pub via_tp: bool,
    pub tp_tower_uv: Option<[f32; 2]>,
    pub via_twin_gate: bool,
    pub twin_gate_uvs: Option<([f32; 2], [f32; 2])>,
    pub is_next_minute: bool,
    pub stack_second: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateBreakdownVisual {
    pub node_key: String,
    pub label_zh: String,
    pub kind: FarmStepKind,
    pub uv: [f32; 2],
    pub total_score: f32,
    pub base_gross_surv: f32,
    pub lane_term: f32,
    pub camp_term: f32,
    pub rune_term: f32,
    pub v_delta_c2: f32,
    pub v_raw_c2: f32,
    pub heur_end_pot: f32,
    pub death_cost_p: f32,
    pub tp_and_sustain_cost: f32,
    pub gross_contrib: f32,
    pub role_contrib: f32,
    pub terminal_contrib: f32,
    pub terminal_source: String,
    pub death_penalty: f32,
    pub tp_sustain_penalty: f32,
    pub travel_secs: f32,
    pub clear_secs: f32,
    pub risk_score: f32,
    pub via_tp: bool,
    pub is_next_minute: bool,
    pub is_chosen: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameDiffMetrics {
    pub step1_changed: bool,
    pub route_changed: bool,
    pub gold_delta: i32,
    pub max_danger_delta: f32,
    pub signed_max_danger_delta: f32,
    pub risk_level_flips: usize,
    pub pre_gank_hit_before: bool,
    pub pre_gank_hit_after: bool,
    pub cand_top1_changed: bool,
    pub solve_us_delta: f32,
    pub any_changed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedKeyframeDiff {
    pub keyframe_id: String,
    pub category: String,
    pub before: VisualKeyframe,
    pub after: VisualKeyframe,
    pub diff: FrameDiffMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualDiffSummary {
    pub patch: String,
    pub before_label: String,
    pub after_label: String,
    pub before_weights: String,
    pub after_weights: String,
    pub before_c2: bool,
    pub after_c2: bool,
    pub frames_compared: usize,
    pub route_changed_count: usize,
    pub step1_changed_count: usize,
    pub total_risk_flips: usize,
    pub avg_gold_delta: f64,
    pub avg_solve_us_before: f64,
    pub avg_solve_us_after: f64,
    pub avg_gbdt_us_before: f64,
    pub avg_gbdt_us_after: f64,
    pub pre_gank_total: usize,
    pub pre_gank_hits_before: usize,
    pub pre_gank_hits_after: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VisualDiffReportPayload {
    summary: VisualDiffSummary,
    map_bg_data_uri: Option<String>,
    frames: Vec<PairedKeyframeDiff>,
}

// ============================================================================
// Pure Utility Helpers (Hero Names, Base64, Deterministic Keyframe Curation)
// ============================================================================

fn pretty_hero_name(raw: &str) -> String {
    let stripped = raw
        .trim()
        .to_ascii_lowercase()
        .replace("cdota_unit_hero_", "")
        .replace("npc_dota_hero_", "");
    let mapped = match stripped.as_str() {
        "nevermore" => "Shadow Fiend",
        "windrunner" => "Windranger",
        "furion" => "Nature's Prophet",
        "zuus" => "Zeus",
        "wisp" => "Io",
        "shredder" => "Timbersaw",
        "rattletrap" => "Clockwerk",
        "skeleton_king" | "skeletonking" => "Wraith King",
        "obsidian_destroyer" | "obsidiandestroyer" => "Outworld Destroyer",
        "magnataur" => "Magnus",
        "life_stealer" | "lifestealer" => "Lifestealer",
        "doom_bringer" | "doombringer" => "Doom",
        "treant" => "Treant Protector",
        "abyssal_underlord" | "abyssalunderlord" => "Underlord",
        "centaur" => "Centaur Warrunner",
        "antimage" => "Anti-Mage",
        "queenofpain" => "Queen of Pain",
        "necrolyte" => "Necrophos",
        "vengefulspirit" => "Vengeful Spirit",
        "bex" | "bexandbogg" => "Bex",
        _ => "",
    };
    if !mapped.is_empty() {
        return mapped.to_string();
    }
    stripped
        .split('_')
        .filter(|p| !p.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_hero_name_map(dataset: &ReplayDataset) -> HashMap<u32, String> {
    let mut map = HashMap::new();
    for entry in &dataset.roster {
        let hid = replay_hero_id(&entry.hero);
        map.entry(hid)
            .or_insert_with(|| pretty_hero_name(&entry.hero));
    }
    for sample in dataset.samples.iter().take(5) {
        for h in &sample.heroes {
            let hid = replay_hero_id(&h.hero);
            map.entry(hid).or_insert_with(|| pretty_hero_name(&h.hero));
        }
    }
    map
}

/// Zero-dependency RFC 4648 base64 encoder for embedding `map_overview_7.42a.png`.
pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn load_pos_rates_742a() -> HashMap<u32, [f32; 5]> {
    let raw = include_str!("../../../assets/default_pos_rates.json");
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    let obj = val
        .get("rates")
        .and_then(|v| v.as_object())
        .or_else(|| val.as_object());
    let Some(map) = obj else {
        return out;
    };
    for (k, v) in map {
        let Ok(hid) = k.parse::<u32>() else {
            continue;
        };
        if let Some(arr) = v.as_array() {
            if arr.len() >= 5 {
                let mut r = [0.0f32; 5];
                for (i, slot) in r.iter_mut().enumerate() {
                    *slot = arr[i].as_f64().unwrap_or(0.0) as f32;
                }
                out.insert(hid, r);
            }
        }
    }
    out
}

fn load_golden_fixture(path: &Path) -> Result<GoldenFixture742a, Box<dyn Error>> {
    let raw = if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
    {
        let mut dec = GzDecoder::new(BufReader::new(File::open(path)?));
        let mut buf = Vec::new();
        dec.read_to_end(&mut buf)?;
        buf
    } else {
        fs::read(path)?
    };
    let fixture: GoldenFixture742a = serde_json::from_slice(&raw)?;
    if fixture.patch != TARGET_DOTA_PATCH {
        return Err(format!(
            "黄金夹具补丁不匹配: 要求 {}, 实际 {}",
            TARGET_DOTA_PATCH, fixture.patch
        )
        .into());
    }
    fixture.geometry.validate_source_quality()?;
    Ok(fixture)
}

fn side_str(side: Side) -> &'static str {
    match side {
        Side::Radiant => "radiant",
        Side::Dire => "dire",
    }
}

fn role_label(pos: Position, style: FarmRoleStyle) -> String {
    let p = match pos {
        Position::Safe => "Pos1",
        Position::Mid => "Pos2",
        Position::Off => "Pos3",
        Position::SoftSupport => "Pos4",
        Position::HardSupport => "Pos5",
    };
    let s = match style {
        FarmRoleStyle::SafeCarry => "SafeCarry",
        FarmRoleStyle::MidTempo => "MidTempo",
        FarmRoleStyle::OfflaneCore => "OfflaneCore",
    };
    format!("{p} ({s})")
}

#[derive(Debug, Clone)]
struct PerspectiveInfo {
    match_idx: usize,
    match_id: u64,
    ally_team: u32,
    ally_side: Side,
    enemy_team: u32,
    focal_hid: u32,
    focal_pos: Position,
    ally_roster: Vec<(u32, Position)>,
    enemy_roster: Vec<(u32, Position)>,
}

fn build_perspectives(
    replays: &[ReplayDataset],
    pos_rates: &HashMap<u32, [f32; 5]>,
) -> Vec<PerspectiveInfo> {
    let models = FarmValueModels::global();
    let is_active_farm_core = |hid: u32| -> bool {
        if models.is_illusion_multi(Some(hid)) {
            return false;
        }
        if let Some(r) = pos_rates.get(&hid) {
            let s = (r[0] + r[1] + r[2]).max(1e-3);
            let off_share = r[2] / s;
            let safe_share = r[0] / s;
            let mid_share = r[1] / s;
            // Exclude heroes whose static prior routes them to OfflaneCore
            !(off_share > safe_share && off_share > mid_share && off_share >= 0.42)
        } else {
            true
        }
    };

    let mut out = Vec::new();
    for (match_idx, dataset) in replays.iter().enumerate() {
        for (side_idx, ally_team) in [2u32, 3u32].into_iter().enumerate() {
            let ally_side = if ally_team == 2 {
                Side::Radiant
            } else {
                Side::Dire
            };
            let enemy_team = if ally_team == 2 { 3 } else { 2 };
            let mut ally_ids = Vec::new();
            let mut enemy_ids = Vec::new();
            for f in &dataset.samples {
                if f.heroes.len() >= 10 {
                    for h in &f.heroes {
                        let hid = replay_hero_id(&h.hero);
                        if h.team == ally_team && !ally_ids.contains(&hid) {
                            ally_ids.push(hid);
                        } else if h.team == enemy_team && !enemy_ids.contains(&hid) {
                            enemy_ids.push(hid);
                        }
                    }
                    break;
                }
            }
            if ally_ids.len() < 5 || enemy_ids.len() < 5 {
                continue;
            }
            let ally_roster = assign_team_positions(&ally_ids, pos_rates);
            let enemy_roster = assign_team_positions(&enemy_ids, pos_rates);

            // Deterministic balanced Pos 1 / Pos 2 focal coverage across matches and sides
            // (purely from static draft roster + default_pos_rates, never from model outputs).
            let primary_pos = if (match_idx + side_idx) % 2 == 0 {
                Position::Safe
            } else {
                Position::Mid
            };
            let fallback_pos = if primary_pos == Position::Safe {
                Position::Mid
            } else {
                Position::Safe
            };
            let primary_hero = ally_roster.iter().find(|(_, p)| *p == primary_pos).copied();
            let fallback_hero = ally_roster
                .iter()
                .find(|(_, p)| *p == fallback_pos)
                .copied();
            let (focal_hid, focal_pos) = match (primary_hero, fallback_hero) {
                (Some(ph), _) if is_active_farm_core(ph.0) => ph,
                (_, Some(fh)) if is_active_farm_core(fh.0) => fh,
                (Some(ph), _) => ph,
                (_, Some(fh)) => fh,
                _ => ally_roster[0],
            };

            out.push(PerspectiveInfo {
                match_idx,
                match_id: dataset.match_id,
                ally_team,
                ally_side,
                enemy_team,
                focal_hid,
                focal_pos,
                ally_roster,
                enemy_roster,
            });
        }
    }
    out
}

#[derive(Debug, Clone)]
struct CuratedCandidate {
    persp_idx: usize,
    match_id: u64,
    ally_side: Side,
    sample_idx: usize,
    clock_secs: i32,
    category: &'static str,
    quality: f32,
}

#[derive(Debug, Clone)]
struct FutureOutcome {
    pro_future_25s_uv: Option<[f32; 2]>,
    pro_future_25s_zone: Option<TacticalZoneId>,
    ally_died_within_10s: bool,
    ally_death_zone: Option<TacticalZoneId>,
    ally_death_uv: Option<[f32; 2]>,
}

fn compute_future_outcome(
    samples: &[TickSample],
    si: usize,
    ally_team: u32,
    focal_hid: u32,
    ally_side: Side,
    geom: &MapGeometry742a,
) -> FutureOutcome {
    let base_clock = samples[si].clock_secs;
    let target_clock = base_clock + 25;

    // Nearest alive focal hero sample around +25s ([+18..+32], fallback [+12..+38])
    let mut best_future: Option<(i32, [f32; 2])> = None;
    for s in samples.iter().skip(si + 1) {
        let dt = s.clock_secs - base_clock;
        if dt > 38 {
            break;
        }
        if dt < 12 {
            continue;
        }
        if let Some(h) = s
            .heroes
            .iter()
            .find(|h| h.team == ally_team && replay_hero_id(&h.hero) == focal_hid)
        {
            let err = (s.clock_secs - target_clock).abs() + if h.alive { 0 } else { 20 };
            if best_future.map(|(be, _)| err < be).unwrap_or(true) {
                best_future = Some((err, [h.x, h.y]));
            }
        }
    }
    let (pro_future_25s_uv, pro_future_25s_zone) = match best_future {
        Some((_, w)) => (
            Some(geom.overview.world_to_uv(w[0], w[1])),
            Some(geom.locate_zone(w[0], w[1])),
        ),
        None => (None, None),
    };

    // Detect ally hero death transitions strictly within (clock, clock + 10]
    let mut prev_alive: HashMap<u32, bool> = samples[si]
        .heroes
        .iter()
        .filter(|h| h.team == ally_team)
        .map(|h| (replay_hero_id(&h.hero), h.alive))
        .collect();
    let enemy_base = match ally_side.opposite() {
        Side::Radiant => TacticalZoneId::RadiantBase,
        Side::Dire => TacticalZoneId::DireBase,
    };

    let mut best_death: Option<(i32, TacticalZoneId, [f32; 2])> = None;
    for s in samples.iter().skip(si + 1) {
        let dt = s.clock_secs - base_clock;
        if dt > 10 {
            break;
        }
        for h in &s.heroes {
            if h.team != ally_team {
                continue;
            }
            let hid = replay_hero_id(&h.hero);
            let was_alive = prev_alive.get(&hid).copied().unwrap_or(true);
            if was_alive && !h.alive && dt >= 1 {
                let dz = geom.locate_zone(h.x, h.y);
                let mut priority = 0i32;
                if hid == focal_hid {
                    priority += 50;
                }
                if (6..=10).contains(&dt) {
                    priority += 30;
                }
                if dz != enemy_base {
                    priority += 20;
                }
                if dz.owner_side() == Some(ally_side) || dz.owner_side().is_none() {
                    priority += 15;
                }
                let uv = geom.overview.world_to_uv(h.x, h.y);
                if best_death.map(|(bp, _, _)| priority > bp).unwrap_or(true) {
                    best_death = Some((priority, dz, uv));
                }
            }
            prev_alive.insert(hid, h.alive);
        }
    }

    match best_death {
        Some((_, dz, uv)) => FutureOutcome {
            pro_future_25s_uv,
            pro_future_25s_zone,
            ally_died_within_10s: true,
            ally_death_zone: Some(dz),
            ally_death_uv: Some(uv),
        },
        None => FutureOutcome {
            pro_future_25s_uv,
            pro_future_25s_zone,
            ally_died_within_10s: false,
            ally_death_zone: None,
            ally_death_uv: None,
        },
    }
}

/// Deterministic, purely ground-truth keyframe curation across 4 categories.
/// Never touches any model prediction, ensuring BEFORE and AFTER align 1:1 on identical timestamps.
fn curate_keyframes_deterministic(
    fixture: &GoldenFixture742a,
    perspectives: &[PerspectiveInfo],
    max_frames: usize,
) -> Vec<CuratedCandidate> {
    let geom = &fixture.geometry;
    let models = FarmValueModels::global();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];

    let mut by_cat: [Vec<CuratedCandidate>; 4] = Default::default();

    for (persp_idx, p) in perspectives.iter().enumerate() {
        let ds = &fixture.replays[p.match_idx];
        let cl_sightings = index_combat_log_sightings(&ds.visibility_events, p.ally_team);
        let ally_base = match p.ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let enemy_base = match p.ally_side.opposite() {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let ally_base_pos = geom.zones[ally_base.index()].center_world;
        let is_single_body = !models.is_illusion_multi(Some(p.focal_hid));

        // Pre-index allied deaths `(death_sample_idx, death_clock, victim_hid, death_zone)`
        let mut ally_deaths: Vec<(usize, i32, u32, TacticalZoneId)> = Vec::new();
        let mut prev_alive: HashMap<u32, bool> = HashMap::new();
        for (si, f) in ds.samples.iter().enumerate() {
            if f.paused {
                continue;
            }
            for h in &f.heroes {
                if h.team != p.ally_team {
                    continue;
                }
                let hid = replay_hero_id(&h.hero);
                let was_alive = prev_alive.get(&hid).copied().unwrap_or(true);
                if was_alive && !h.alive && f.clock_secs >= 430 {
                    let dz = geom.locate_zone(h.x, h.y);
                    ally_deaths.push((si, f.clock_secs, hid, dz));
                }
                prev_alive.insert(hid, h.alive);
            }
        }

        for (si, f) in ds.samples.iter().enumerate() {
            if f.paused || f.clock_secs < 420 || f.clock_secs > 1525 {
                continue;
            }
            let Some(fh) = f
                .heroes
                .iter()
                .find(|h| h.team == p.ally_team && replay_hero_id(&h.hero) == p.focal_hid)
            else {
                continue;
            };
            if !fh.alive {
                continue;
            }
            let self_pos = [fh.x, fh.y];
            if dist2d(self_pos, ally_base_pos) < 2500.0 {
                continue;
            }

            // Count alive enemies in fog and near ally side/river
            let mut fog_enemies = 0usize;
            let mut fog_near_ally = 0usize;
            for h in &f.heroes {
                if h.team != p.enemy_team || !h.alive {
                    continue;
                }
                let vis = is_enemy_visible_to_ally(f, h, p.ally_team, &cl_sightings);
                if !vis {
                    fog_enemies += 1;
                    let ez = geom.locate_zone(h.x, h.y);
                    if ez.owner_side() == Some(p.ally_side)
                        || ez.owner_side().is_none()
                        || dist2d(self_pos, [h.x, h.y]) <= 5200.0
                    {
                        fog_near_ally += 1;
                    }
                }
            }

            let camps_within_2400 = geom
                .camps
                .iter()
                .filter(|c| dist2d(self_pos, [c.world_x, c.world_y]) <= 2400.0)
                .count();
            let nearest_camp_dist = geom
                .camps
                .iter()
                .map(|c| dist2d(self_pos, [c.world_x, c.world_y]))
                .fold(f32::MAX, f32::min);
            let nearest_lane_dist = lane_samplers
                .iter()
                .filter(|ls| ls.is_valid())
                .map(|ls| ls.project_world(self_pos).1)
                .fold(f32::MAX, f32::min);

            // 1. `pre_gank`: 6..=10s before an allied hero death
            let mut best_gank_q: Option<f32> = None;
            for &(_, dclk, vhid, dz) in &ally_deaths {
                let dt = dclk - f.clock_secs;
                if (6..=10).contains(&dt) && dz != enemy_base && fog_enemies >= 1 {
                    let mut q = 10.0 + (fog_near_ally as f32) * 3.0 + (fog_enemies as f32);
                    if vhid == p.focal_hid {
                        q += 12.0;
                    }
                    if dz.owner_side() == Some(p.ally_side) || dz.owner_side().is_none() {
                        q += 8.0;
                    }
                    if dt == 8 {
                        q += 2.0;
                    }
                    if is_single_body {
                        q += 2.0;
                    }
                    if best_gank_q.map(|bq| q > bq).unwrap_or(true) {
                        best_gank_q = Some(q);
                    }
                }
            }
            if let Some(q) = best_gank_q {
                by_cat[0].push(CuratedCandidate {
                    persp_idx,
                    match_id: p.match_id,
                    ally_side: p.ally_side,
                    sample_idx: si,
                    clock_secs: f.clock_secs,
                    category: "pre_gank",
                    quality: q,
                });
            }

            // 2. `stack_pull`: `:50..=:56` within 6..22m near camps
            let sec_in_min = f.clock_secs % 60;
            if (50..=56).contains(&sec_in_min)
                && (410..=1320).contains(&f.clock_secs)
                && camps_within_2400 >= 2
                && nearest_camp_dist <= 1850.0
            {
                let mut q = (camps_within_2400 as f32) * 3.0
                    + (1850.0 - nearest_camp_dist) / 300.0
                    + if (52..=54).contains(&sec_in_min) {
                        5.0
                    } else {
                        1.5
                    };
                if is_single_body {
                    q += 8.0;
                }
                if nearest_lane_dist <= 2800.0 {
                    q += 2.5;
                }
                by_cat[1].push(CuratedCandidate {
                    persp_idx,
                    match_id: p.match_id,
                    ally_side: p.ally_side,
                    sample_idx: si,
                    clock_secs: f.clock_secs,
                    category: "stack_pull",
                    quality: q,
                });
            }

            // 3. `core_farm`: Pos 1 / Pos 2 active farming windows (7:00..24:00) with competing camps & waves
            if (420..=1440).contains(&f.clock_secs)
                && !(50..=56).contains(&sec_in_min)
                && camps_within_2400 >= 2
                && nearest_lane_dist <= 3000.0
            {
                // Encourage frames where the real pro actually rotated meaningfully in +25s
                let moved_25s = ds
                    .samples
                    .iter()
                    .skip(si + 1)
                    .find(|s| {
                        s.clock_secs >= f.clock_secs + 22 && s.clock_secs <= f.clock_secs + 28
                    })
                    .and_then(|s| {
                        s.heroes.iter().find(|h| {
                            h.team == p.ally_team
                                && replay_hero_id(&h.hero) == p.focal_hid
                                && h.alive
                        })
                    })
                    .map(|h| dist2d(self_pos, [h.x, h.y]))
                    .unwrap_or(0.0);
                if moved_25s >= 550.0 {
                    let mut q = (camps_within_2400 as f32) * 2.5
                        + (3000.0 - nearest_lane_dist) / 500.0
                        + (moved_25s.min(3200.0) / 600.0);
                    if is_single_body {
                        q += 10.0;
                    }
                    if p.focal_pos == Position::Safe || p.focal_pos == Position::Mid {
                        q += 3.0;
                    }
                    by_cat[2].push(CuratedCandidate {
                        persp_idx,
                        match_id: p.match_id,
                        ally_side: p.ally_side,
                        sample_idx: si,
                        clock_secs: f.clock_secs,
                        category: "core_farm",
                        quality: q,
                    });
                }
            }

            // 4. `mid_late_pressure`: 15:00..28:00 high-tempo ticks with 2+ enemies in fog near ally side
            if (900..=1680).contains(&f.clock_secs) && fog_enemies >= 2 && fog_near_ally >= 2 {
                let mut q = (fog_near_ally as f32) * 4.5
                    + (fog_enemies as f32) * 1.5
                    + (camps_within_2400 as f32) * 1.5
                    + ((f.clock_secs - 900) as f32 / 300.0);
                if is_single_body {
                    q += 6.0;
                }
                by_cat[3].push(CuratedCandidate {
                    persp_idx,
                    match_id: p.match_id,
                    ally_side: p.ally_side,
                    sample_idx: si,
                    clock_secs: f.clock_secs,
                    category: "mid_late_pressure",
                    quality: q,
                });
            }
        }
    }

    for bucket in &mut by_cat {
        bucket.sort_by(|a, b| {
            b.quality
                .total_cmp(&a.quality)
                .then_with(|| a.match_id.cmp(&b.match_id))
                .then_with(|| side_str(a.ally_side).cmp(side_str(b.ally_side)))
                .then_with(|| a.clock_secs.cmp(&b.clock_secs))
        });
    }

    // Balanced quotas across 4 categories with match-level round-robin diversity & 75s spacing.
    let base_q = max_frames / 4;
    let rem_q = max_frames % 4;
    let mut quotas = [base_q; 4];
    for q in quotas.iter_mut().take(rem_q) {
        *q += 1;
    }

    let mut selected: Vec<CuratedCandidate> = Vec::with_capacity(max_frames);
    let mut per_match_count: HashMap<u64, usize> = HashMap::new();
    let mut per_cat_count = [0usize; 4];

    let can_accept = |cand: &CuratedCandidate, existing: &[CuratedCandidate]| -> bool {
        !existing.iter().any(|e| {
            e.match_id == cand.match_id
                && e.ally_side == cand.ally_side
                && (e.clock_secs - cand.clock_secs).abs() < 75
        })
    };

    // Pass 1: satisfy each category's target quota, preferring under-represented matches first
    for round in 0..max_frames {
        let mut progress = false;
        for cat_idx in 0..4 {
            if selected.len() >= max_frames || per_cat_count[cat_idx] >= quotas[cat_idx] {
                continue;
            }
            let best = by_cat[cat_idx]
                .iter()
                .filter(|c| can_accept(c, &selected))
                .min_by(|a, b| {
                    let ma = per_match_count.get(&a.match_id).copied().unwrap_or(0);
                    let mb = per_match_count.get(&b.match_id).copied().unwrap_or(0);
                    ma.cmp(&mb)
                        .then_with(|| b.quality.total_cmp(&a.quality))
                        .then_with(|| a.match_id.cmp(&b.match_id))
                        .then_with(|| a.clock_secs.cmp(&b.clock_secs))
                })
                .cloned();
            if let Some(chosen) = best {
                *per_match_count.entry(chosen.match_id).or_insert(0) += 1;
                per_cat_count[cat_idx] += 1;
                selected.push(chosen);
                progress = true;
            }
        }
        if !progress || round > max_frames {
            break;
        }
    }

    // Pass 2: if any category had fewer candidates than quota, fill remaining slots across others
    while selected.len() < max_frames {
        let mut added = false;
        for bucket in &by_cat {
            if selected.len() >= max_frames {
                break;
            }
            let best = bucket
                .iter()
                .filter(|c| can_accept(c, &selected))
                .min_by(|a, b| {
                    let ma = per_match_count.get(&a.match_id).copied().unwrap_or(0);
                    let mb = per_match_count.get(&b.match_id).copied().unwrap_or(0);
                    ma.cmp(&mb)
                        .then_with(|| b.quality.total_cmp(&a.quality))
                        .then_with(|| a.match_id.cmp(&b.match_id))
                        .then_with(|| a.clock_secs.cmp(&b.clock_secs))
                })
                .cloned();
            if let Some(chosen) = best {
                *per_match_count.entry(chosen.match_id).or_insert(0) += 1;
                selected.push(chosen);
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    selected.sort_by(|a, b| {
        a.match_id
            .cmp(&b.match_id)
            .then_with(|| side_str(a.ally_side).cmp(side_str(b.ally_side)))
            .then_with(|| a.clock_secs.cmp(&b.clock_secs))
    });
    selected
}

// ============================================================================
// Subcommand 1: `visual-snapshot`
// ============================================================================

#[derive(Debug, Clone)]
struct SnapshotArgs {
    golden_path: PathBuf,
    out_path: PathBuf,
    max_frames: usize,
    label: Option<String>,
    disable_value_models: bool,
    baseline_weights: bool,
}

fn parse_snapshot_args(args: &[OsString]) -> Result<SnapshotArgs, Box<dyn Error>> {
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut max_frames = 20usize;
    let mut label: Option<String> = None;
    let mut disable_value_models = false;
    let mut baseline_weights = false;

    let mut i = 0usize;
    while i < args.len() {
        let s = args[i].to_string_lossy();
        match s.as_ref() {
            "--max-frames" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--max-frames 缺少整数参数")?
                    .to_string_lossy();
                max_frames = v.parse::<usize>()?.clamp(1, 200);
            }
            "--label" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--label 缺少名称参数")?
                    .to_string_lossy()
                    .to_string();
                label = Some(v);
            }
            "--disable-value-models" => {
                disable_value_models = true;
            }
            "--baseline-weights" => {
                baseline_weights = true;
            }
            other if other.starts_with("--") => {
                return Err(format!("未知参数: {other}").into());
            }
            _ => positional.push(PathBuf::from(&args[i])),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err(
            "用法: rosh-replay-audit visual-snapshot <golden_7.42a.json.gz> <out_snapshot.json> [--max-frames 20] [--label <name>] [--disable-value-models] [--baseline-weights]"
                .into(),
        );
    }

    Ok(SnapshotArgs {
        golden_path: positional.remove(0),
        out_path: positional.remove(0),
        max_frames,
        label,
        disable_value_models,
        baseline_weights,
    })
}

pub fn run_visual_snapshot(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let cfg = parse_snapshot_args(args)?;
    let fixture = load_golden_fixture(&cfg.golden_path)?;
    let geom = &fixture.geometry;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_pos_rates_742a();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];

    let perspectives = build_perspectives(&fixture.replays, &pos_rates);
    let curated = curate_keyframes_deterministic(&fixture, &perspectives, cfg.max_frames);
    if curated.is_empty() {
        return Err("未在黄金夹具中找到满足条件的 7.42a 关键帧".into());
    }

    // Group curated targets by `persp_idx` -> `sample_idx -> category`
    let mut targets_by_persp: HashMap<usize, HashMap<usize, &'static str>> = HashMap::new();
    let mut max_si_by_persp: HashMap<usize, usize> = HashMap::new();
    for c in &curated {
        targets_by_persp
            .entry(c.persp_idx)
            .or_default()
            .insert(c.sample_idx, c.category);
        max_si_by_persp
            .entry(c.persp_idx)
            .and_modify(|m| *m = (*m).max(c.sample_idx))
            .or_insert(c.sample_idx);
    }

    let use_value_models = !cfg.disable_value_models;
    let weights_mode = if cfg.baseline_weights {
        "baseline_b".to_string()
    } else {
        "embedded_c3".to_string()
    };
    let label = cfg.label.unwrap_or_else(|| {
        if !use_value_models && cfg.baseline_weights {
            "Heuristic-Baseline".to_string()
        } else if !use_value_models {
            "No-C2-GBDT".to_string()
        } else if cfg.baseline_weights {
            "Baseline-Weights".to_string()
        } else {
            "C2+C3-GBDT".to_string()
        }
    });

    let mut keyframes: Vec<VisualKeyframe> = Vec::with_capacity(curated.len());
    let mut solve_us_sum = 0.0f64;
    let mut gbdt_us_sum = 0.0f64;
    let mut plan_count = 0usize;

    let mut persp_indices: Vec<usize> = targets_by_persp.keys().copied().collect();
    persp_indices.sort_unstable();

    for persp_idx in persp_indices {
        let p = &perspectives[persp_idx];
        let dataset = &fixture.replays[p.match_idx];
        let target_map = &targets_by_persp[&persp_idx];
        let max_target_si = max_si_by_persp[&persp_idx];

        let hero_names = build_hero_name_map(dataset);
        let cl_sightings = index_combat_log_sightings(&dataset.visibility_events, p.ally_team);
        let enemy_base = match p.ally_side.opposite() {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let ally_core_ids: HashSet<u32> = p
            .ally_roster
            .iter()
            .filter(|(_, pos)| matches!(pos, Position::Safe | Position::Mid | Position::Off))
            .map(|&(hid, _)| hid)
            .collect();
        let focal_pos_rates = pos_rates.get(&p.focal_hid).copied();

        // Pre-extract causal focal-hero camp visits (matching `ci_gate.rs`)
        let mut focal_camp_visits: Vec<(i32, usize)> = Vec::new();
        let mut cur_camp: Option<(usize, i32, usize)> = None;
        for f in &dataset.samples {
            if f.clock_secs < 300 || f.paused {
                continue;
            }
            let Some(ch) = f.heroes.iter().find(|h| {
                h.team == p.ally_team && replay_hero_id(&h.hero) == p.focal_hid && h.alive
            }) else {
                continue;
            };
            let near_camp = geom
                .camps
                .iter()
                .enumerate()
                .map(|(ci, c)| (ci, dist2d([ch.x, ch.y], [c.world_x, c.world_y])))
                .filter(|&(_, d)| d <= 680.0)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(ci, _)| ci);
            match (cur_camp, near_camp) {
                (Some((ci, sc, cnt)), Some(nci)) if ci == nci => {
                    cur_camp = Some((ci, sc, cnt + 1));
                }
                (Some((ci, sc, cnt)), other) => {
                    if cnt >= 2 {
                        focal_camp_visits.push((sc, ci));
                    }
                    cur_camp = other.map(|nci| (nci, f.clock_secs, 1));
                }
                (None, Some(nci)) => cur_camp = Some((nci, f.clock_secs, 1)),
                (None, None) => {}
            }
        }

        // Pre-extract causal creep kills count for `last_hits` continuity
        let mut focal_lh_clocks: Vec<i32> = Vec::new();
        if !dataset.resource_events.is_empty() && !dataset.samples.is_empty() {
            for ev in &dataset.resource_events {
                if ev.event_type != "DotaCombatlogGold" || !matches!(ev.gold_reason, Some(13 | 14))
                {
                    continue;
                }
                let (Some(val), Some(gx), Some(gy)) = (ev.value, ev.location_x, ev.location_y)
                else {
                    continue;
                };
                if val == 0 || val > 400 {
                    continue;
                }
                let idx = dataset
                    .samples
                    .partition_point(|s| s.tick < ev.tick)
                    .min(dataset.samples.len() - 1);
                let f = if idx > 0
                    && ev.tick.abs_diff(dataset.samples[idx - 1].tick)
                        < ev.tick.abs_diff(dataset.samples[idx].tick)
                {
                    &dataset.samples[idx - 1]
                } else {
                    &dataset.samples[idx]
                };
                if f.tick.abs_diff(ev.tick) > 90 {
                    continue;
                }
                let nearest = f
                    .heroes
                    .iter()
                    .filter(|h| h.alive)
                    .map(|h| (h, dist2d([h.x, h.y], [gx, gy])))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((nh, d)) = nearest {
                    if nh.team == p.ally_team
                        && replay_hero_id(&nh.hero) == p.focal_hid
                        && d <= 1250.0
                    {
                        focal_lh_clocks.push(f.clock_secs);
                    }
                }
            }
            focal_lh_clocks.sort_unstable();
        }

        let mut engine = TacticalEngine::new(p.ally_side, &p.enemy_roster, geom, priors.clone());
        let item_store = EnemyItemStore::new(&priors.key_items);
        let mut planner = FarmRoutePlanner::new(geom);
        planner.set_use_value_models(use_value_models);
        if cfg.baseline_weights {
            planner.set_weights(PlannerWeights::baseline_b());
        }
        let mut camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
        let mut lane_forecaster = LaneWaveForecaster::new(geom);

        let mut tracked: HashMap<u32, TrackedEnemyMotion> = p
            .enemy_roster
            .iter()
            .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
            .collect();
        let mut was_enemy_alive: HashMap<u32, bool> =
            p.enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
        let mut prev_clock: Option<i32> = None;

        for (si, frame) in dataset.samples.iter().enumerate() {
            if si > max_target_si {
                break;
            }
            if frame.paused || frame.clock_secs < 0 {
                continue;
            }
            let dt = prev_clock
                .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                .unwrap_or(1.0);
            prev_clock = Some(frame.clock_secs);

            let (mm, map_clock) = reconstruct_minimap_and_clock(
                frame,
                geom,
                &lane_samplers,
                p.ally_team,
                &ally_core_ids,
            );

            // Strictly causal enemy tracking (ZERO fog leakage!)
            let mut enemy_truth: HashMap<u32, &HeroSample> = HashMap::new();
            for h in &frame.heroes {
                if h.team != p.enemy_team {
                    continue;
                }
                let hid = replay_hero_id(&h.hero);
                enemy_truth.insert(hid, h);
                let Some(tr) = tracked.get_mut(&hid) else {
                    continue;
                };
                let prev_alive = was_enemy_alive.get(&hid).copied().unwrap_or(true);
                tr.alive = h.alive;
                if !h.alive {
                    tr.visible_now = false;
                    tr.missing_secs = 0.0;
                    was_enemy_alive.insert(hid, false);
                    continue;
                }
                if !prev_alive && h.alive {
                    was_enemy_alive.insert(hid, true);
                    let bc = geom.zones[enemy_base.index()].center_world;
                    tr.visible_now = false;
                    tr.last_seen_world = Some(bc);
                    tr.last_seen_uv = Some(geom.overview.world_to_uv(bc[0], bc[1]));
                    tr.last_seen_zone = Some(enemy_base);
                    tr.last_seen_clock = Some(frame.clock_secs);
                    tr.missing_secs = 1.0;
                    tr.velocity_world_per_sec = [0.0, 0.0];
                    tr.last_facing_world = None;
                    tr.last_facing_confidence = 0.0;
                    continue;
                }
                let vis = is_enemy_visible_to_ally(frame, h, p.ally_team, &cl_sightings);
                if vis {
                    let cur_w = [h.x, h.y];
                    if let Some(prev_w) = tr.last_seen_world {
                        if tr.visible_now {
                            let vx = (cur_w[0] - prev_w[0]) / dt;
                            let vy = (cur_w[1] - prev_w[1]) / dt;
                            tr.velocity_world_per_sec = [
                                0.5 * tr.velocity_world_per_sec[0] + 0.5 * vx,
                                0.5 * tr.velocity_world_per_sec[1] + 0.5 * vy,
                            ];
                        } else {
                            tr.velocity_world_per_sec = [0.0, 0.0];
                        }
                    }
                    let rad = h.yaw_deg.to_radians();
                    tr.visible_now = true;
                    tr.last_seen_world = Some(cur_w);
                    tr.last_seen_uv = Some(geom.overview.world_to_uv(cur_w[0], cur_w[1]));
                    tr.last_seen_zone = Some(geom.locate_zone(cur_w[0], cur_w[1]));
                    tr.last_seen_clock = Some(frame.clock_secs);
                    tr.last_facing_world = Some([rad.cos(), rad.sin()]);
                    tr.last_facing_confidence = 0.85;
                    tr.missing_secs = 0.0;
                    tr.observation_confidence = 0.95;
                } else {
                    tr.visible_now = false;
                    if tr.last_seen_clock.is_some() {
                        tr.missing_secs += dt;
                    }
                }
            }

            let focal_sample = frame
                .heroes
                .iter()
                .find(|h| h.team == p.ally_team && replay_hero_id(&h.hero) == p.focal_hid);
            let causal_lh = focal_lh_clocks.partition_point(|&c| c <= frame.clock_secs) as u32;
            let self_hero = if let Some(cs) = focal_sample {
                let hp_pct = if cs.max_health > 0 {
                    ((cs.health.max(0) as f32 / cs.max_health as f32) * 100.0).round() as u8
                } else {
                    85
                };
                let inv = if frame.clock_secs >= 900 {
                    vec!["power_treads".into(), "bfury".into(), "manta".into()]
                } else if frame.clock_secs >= 480 {
                    vec!["power_treads".into()]
                } else {
                    vec!["boots".into()]
                };
                SelfLiveHeroState {
                    hero_id: Some(p.focal_hid),
                    level: cs.level.max(1),
                    xpos: cs.x,
                    ypos: cs.y,
                    has_pos: true,
                    alive: cs.alive,
                    health_percent: hp_pct,
                    mana_percent: 80,
                    last_hits: causal_lh,
                    tp_ready: true,
                    inventory_slugs: inv,
                    ..Default::default()
                }
            } else {
                SelfLiveHeroState::default()
            };

            let snap = engine.evaluate_tick(
                geom,
                &map_clock,
                &self_hero,
                &mm,
                &tracked,
                &item_store,
                &hero_names,
                TacticalHudMode::Farm,
                true,
            );

            let mut plan_opt = None;
            let mut solve_us = 0.0f32;
            let mut gbdt_us = 0.0f32;
            let mut waves = Vec::new();
            let mut tower_alive: HashMap<String, bool> = HashMap::new();
            let mut ally_others: Vec<[f32; 2]> = Vec::new();
            let mut profile_opt: Option<HeroFarmProfile> = None;

            if (300..=1560).contains(&frame.clock_secs) && self_hero.alive && self_hero.has_pos {
                let newly_cleared =
                    camp_tracker.update(geom, frame.clock_secs, false, &self_hero, None);
                for &(vc, vci) in &focal_camp_visits {
                    if vc + 4 == frame.clock_secs || vc + 5 == frame.clock_secs {
                        camp_tracker.set_camp_status(vci, CampStatus::Cleared);
                    }
                }
                tower_alive = map_clock
                    .building_hp
                    .iter()
                    .map(|(k, &(hp, _))| (k.clone(), hp > 0))
                    .collect();
                lane_forecaster.update(
                    geom,
                    frame.clock_secs,
                    false,
                    &mm.creep_fronts,
                    &tower_alive,
                    &self_hero,
                );
                waves = lane_forecaster.forecast_farmable_waves(
                    geom,
                    p.ally_side,
                    frame.clock_secs,
                    60.0,
                    &tower_alive,
                );
                ally_others = mm
                    .ally_core_positions
                    .iter()
                    .filter(|&&(hid, _)| hid != p.focal_hid)
                    .map(|&(_, w)| w)
                    .collect();
                let profile = HeroFarmProfile::build(
                    Some(p.focal_hid),
                    geom,
                    &self_hero,
                    camp_tracker.recent_observations(),
                );
                let t0 = Instant::now();
                plan_opt = planner.update_with_context(
                    geom,
                    p.ally_side,
                    frame.clock_secs,
                    false,
                    &self_hero,
                    &profile,
                    &camp_tracker,
                    &newly_cleared,
                    &waves,
                    &snap.zones,
                    snap.smoke_risk,
                    &tower_alive,
                    &ally_others,
                    focal_pos_rates.as_ref(),
                );
                solve_us = (t0.elapsed().as_secs_f64() * 1e6) as f32;
                gbdt_us = planner.last_gbdt_infer_us();
                profile_opt = Some(profile);
            }

            let Some(&category) = target_map.get(&si) else {
                continue;
            };

            let role_style =
                plan_opt
                    .as_ref()
                    .map(|pl| pl.role_style)
                    .unwrap_or(match p.focal_pos {
                        Position::Mid => FarmRoleStyle::MidTempo,
                        Position::Off => FarmRoleStyle::OfflaneCore,
                        _ => FarmRoleStyle::SafeCarry,
                    });

            let chosen_step1_key = plan_opt
                .as_ref()
                .and_then(|pl| pl.steps.first().map(|s| s.node_key.clone()));

            // Export exact Step-1 candidate score breakdown
            let mut candidates: Vec<CandidateBreakdownVisual> = Vec::new();
            if let Some(base_profile) = profile_opt.as_ref() {
                let eff_profile = base_profile.clone().with_role_style(role_style);
                let past60_lh = planner.past60_last_hits(frame.clock_secs);
                let raw_cands = planner.export_ltr_candidates(
                    geom,
                    p.ally_side,
                    frame.clock_secs,
                    &self_hero,
                    &eff_profile,
                    &camp_tracker,
                    &waves,
                    &snap.zones,
                    snap.smoke_risk,
                    &tower_alive,
                    &ally_others,
                    past60_lh,
                );
                let w = planner.weights();
                let mut scored: Vec<CandidateBreakdownVisual> = raw_cands
                    .into_iter()
                    .map(|c| {
                        let br = c.weighted_score_breakdown(&w, role_style, use_value_models);
                        let is_chosen = chosen_step1_key.as_deref() == Some(c.node_key.as_str());
                        let label_zh = if c.label_zh.is_empty() {
                            c.node_key.clone()
                        } else {
                            c.label_zh
                        };
                        let uv = if c.uv[0] > 0.0 || c.uv[1] > 0.0 {
                            c.uv
                        } else {
                            geom.overview.world_to_uv(c.world_pos[0], c.world_pos[1])
                        };
                        CandidateBreakdownVisual {
                            node_key: c.node_key,
                            label_zh,
                            kind: c.kind,
                            uv,
                            total_score: br.total_score,
                            base_gross_surv: c.base_gross_surv,
                            lane_term: c.lane_term,
                            camp_term: c.camp_term,
                            rune_term: c.rune_term,
                            v_delta_c2: c.v_delta_c2,
                            v_raw_c2: c.v_raw_c2,
                            heur_end_pot: c.heur_end_pot,
                            death_cost_p: c.death_cost_p,
                            tp_and_sustain_cost: c.tp_and_sustain_cost,
                            gross_contrib: br.gross_disc,
                            role_contrib: br.lane_disc + br.camp_disc + br.rune_disc,
                            terminal_contrib: br.terminal_bonus,
                            terminal_source: if br.used_c2 {
                                "c2_gbdt".to_string()
                            } else {
                                "heuristic".to_string()
                            },
                            death_penalty: br.death_disc,
                            tp_sustain_penalty: br.tp_sustain_disc,
                            travel_secs: c.travel_secs,
                            clear_secs: c.clear_secs,
                            risk_score: c.risk_score,
                            via_tp: c.via_tp,
                            is_next_minute: c.is_next_minute,
                            is_chosen,
                        }
                    })
                    .collect();
                scored.sort_by(|a, b| {
                    b.total_score
                        .total_cmp(&a.total_score)
                        .then_with(|| a.node_key.cmp(&b.node_key))
                });
                if scored.len() > 8 {
                    let chosen_pos = scored.iter().position(|c| c.is_chosen);
                    let mut top8: Vec<CandidateBreakdownVisual> =
                        scored.iter().take(8).cloned().collect();
                    if let Some(cpos) = chosen_pos {
                        if cpos >= 8 {
                            top8[7] = scored[cpos].clone();
                        }
                    }
                    candidates = top8;
                } else {
                    candidates = scored;
                }
            }

            let zones: Vec<ZoneVisualState> = snap
                .zones
                .iter()
                .map(|z| ZoneVisualState {
                    zone_id: z.zone_id,
                    zh_name: z.zh_name.clone(),
                    center_uv: z.center_uv,
                    radius_uv: z.radius_uv,
                    danger_score: z.danger_score,
                    risk_level: z.risk_level,
                    expected_enemies: z.expected_enemies,
                    threat_source: z.threat_source,
                    has_ally_vision: z.has_ally_vision,
                })
                .collect();

            let enemies: Vec<EnemyVisualState> = snap
                .enemies
                .iter()
                .map(|e| {
                    let tr = tracked.get(&e.hero_id);
                    let truth = enemy_truth.get(&e.hero_id);
                    let (true_uv, true_zone) = match truth {
                        Some(th) => (
                            geom.overview.world_to_uv(th.x, th.y),
                            geom.locate_zone(th.x, th.y),
                        ),
                        None => (e.predicted_uv, e.predicted_zone),
                    };
                    EnemyVisualState {
                        hero_id: e.hero_id,
                        hero_name: e.hero_name.clone(),
                        alive: e.alive,
                        visible_to_ally: tr.map(|t| t.visible_now).unwrap_or(e.visible_now),
                        missing_secs: tr.map(|t| t.missing_secs).unwrap_or(e.missing_secs as f32),
                        true_uv,
                        true_zone,
                        last_seen_uv: e.last_seen_uv,
                        predicted_uv: e.predicted_uv,
                        predicted_zone: e.predicted_zone,
                        predicted_prob: e.predicted_prob,
                    }
                })
                .collect();

            let plan_visual = plan_opt.map(|pl| {
                solve_us_sum += solve_us as f64;
                gbdt_us_sum += gbdt_us as f64;
                plan_count += 1;
                PlannedRouteVisual {
                    summary_short: pl.summary_short,
                    replan_reason: pl.replan_reason,
                    total_expected_gold: pl.total_expected_gold,
                    solve_us,
                    gbdt_us,
                    steps: pl
                        .steps
                        .into_iter()
                        .map(|s| RouteStepVisual {
                            step_index: s.step_index,
                            node_key: s.node_key,
                            label_zh: s.label_zh,
                            kind: s.kind,
                            uv: s.uv,
                            waypoints_uv: s.waypoints_uv,
                            expected_gold: s.expected_gold,
                            eta_secs: s.eta_secs,
                            clear_secs: s.clear_secs,
                            risk_score: s.risk_score,
                            via_tp: s.via_tp,
                            tp_tower_uv: s.tp_tower_uv,
                            via_twin_gate: s.via_twin_gate,
                            twin_gate_uvs: s.twin_gate_uvs,
                            is_next_minute: s.is_next_minute,
                            stack_second: s.stack_second,
                        })
                        .collect(),
                }
            });

            let outcome = compute_future_outcome(
                &dataset.samples,
                si,
                p.ally_team,
                p.focal_hid,
                p.ally_side,
                geom,
            );
            let keyframe_id = format!(
                "{}_{}_{}",
                p.match_id,
                side_str(p.ally_side),
                frame.clock_secs
            );
            let self_hero_name = hero_names
                .get(&p.focal_hid)
                .cloned()
                .unwrap_or_else(|| format!("#{}", p.focal_hid));

            keyframes.push(VisualKeyframe {
                keyframe_id,
                category: category.to_string(),
                match_id: p.match_id,
                ally_side: p.ally_side,
                clock_secs: frame.clock_secs,
                self_hero_id: p.focal_hid,
                self_hero_name,
                self_role: role_label(p.focal_pos, role_style),
                self_uv: geom.overview.world_to_uv(self_hero.xpos, self_hero.ypos),
                self_level: self_hero.level,
                self_hp_pct: self_hero.health_percent,
                smoke_risk: snap.smoke_risk,
                zones,
                enemies,
                plan: plan_visual,
                candidates,
                pro_future_25s_uv: outcome.pro_future_25s_uv,
                pro_future_25s_zone: outcome.pro_future_25s_zone,
                ally_died_within_10s: outcome.ally_died_within_10s,
                ally_death_zone: outcome.ally_death_zone,
                ally_death_uv: outcome.ally_death_uv,
            });
        }
    }

    keyframes.sort_by(|a, b| {
        a.match_id
            .cmp(&b.match_id)
            .then_with(|| side_str(a.ally_side).cmp(side_str(b.ally_side)))
            .then_with(|| a.clock_secs.cmp(&b.clock_secs))
    });

    let snapshot = VisualSnapshot {
        schema_version: VISUAL_SNAPSHOT_SCHEMA_VERSION,
        patch: TARGET_DOTA_PATCH.to_string(),
        label,
        source_fixture: cfg
            .golden_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("golden_7.42a.json.gz")
            .to_string(),
        use_value_models,
        weights_mode,
        total_frames: keyframes.len(),
        avg_solve_us: if plan_count > 0 {
            solve_us_sum / plan_count as f64
        } else {
            0.0
        },
        avg_gbdt_us: if plan_count > 0 {
            gbdt_us_sum / plan_count as f64
        } else {
            0.0
        },
        keyframes,
    };

    if let Some(parent) = cfg.out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut writer = BufWriter::new(File::create(&cfg.out_path)?);
    serde_json::to_writer_pretty(&mut writer, &snapshot)?;
    writer.write_all(b"\n")?;
    writer.flush()?;

    let mut cat_counts: HashMap<&str, usize> = HashMap::new();
    for kf in &snapshot.keyframes {
        *cat_counts.entry(kf.category.as_str()).or_insert(0) += 1;
    }
    println!(
        "[visual-snapshot] {} | patch={} | {} 帧 (pre_gank={} stack_pull={} core_farm={} mid_late_pressure={}) | avg_solve={:.1}us (gbdt={:.1}us) -> {}",
        snapshot.label,
        snapshot.patch,
        snapshot.total_frames,
        cat_counts.get("pre_gank").copied().unwrap_or(0),
        cat_counts.get("stack_pull").copied().unwrap_or(0),
        cat_counts.get("core_farm").copied().unwrap_or(0),
        cat_counts.get("mid_late_pressure").copied().unwrap_or(0),
        snapshot.avg_solve_us,
        snapshot.avg_gbdt_us,
        cfg.out_path.display(),
    );
    Ok(())
}

// ============================================================================
// Subcommand 2: `visual-diff` + Diff Computation + Interactive HTML Emitter
// ============================================================================

pub fn is_pre_gank_hit(kf: &VisualKeyframe) -> bool {
    if !kf.ally_died_within_10s {
        return false;
    }
    let Some(dz) = kf.ally_death_zone else {
        return false;
    };
    let mut ranked: Vec<(TacticalZoneId, f32)> = kf
        .zones
        .iter()
        .filter(|z| {
            !matches!(
                z.zone_id,
                TacticalZoneId::RadiantBase | TacticalZoneId::DireBase
            )
        })
        .map(|z| (z.zone_id, z.danger_score))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
        .iter()
        .take(3)
        .any(|&(zid, sc)| zid == dz && sc >= 0.38)
}

pub fn compute_frame_diff(before: &VisualKeyframe, after: &VisualKeyframe) -> FrameDiffMetrics {
    let b_keys: Vec<&str> = before
        .plan
        .as_ref()
        .map(|p| p.steps.iter().map(|s| s.node_key.as_str()).collect())
        .unwrap_or_default();
    let a_keys: Vec<&str> = after
        .plan
        .as_ref()
        .map(|p| p.steps.iter().map(|s| s.node_key.as_str()).collect())
        .unwrap_or_default();

    let step1_changed = b_keys.first() != a_keys.first();
    let route_changed = b_keys != a_keys;
    let b_gold = before
        .plan
        .as_ref()
        .map(|p| p.total_expected_gold as i32)
        .unwrap_or(0);
    let a_gold = after
        .plan
        .as_ref()
        .map(|p| p.total_expected_gold as i32)
        .unwrap_or(0);
    let gold_delta = a_gold - b_gold;

    let mut max_abs_delta = 0.0f32;
    let mut signed_max_delta = 0.0f32;
    let mut risk_level_flips = 0usize;
    let before_z: HashMap<TacticalZoneId, &ZoneVisualState> =
        before.zones.iter().map(|z| (z.zone_id, z)).collect();
    for az in &after.zones {
        if let Some(bz) = before_z.get(&az.zone_id) {
            let d = az.danger_score - bz.danger_score;
            if d.abs() > max_abs_delta {
                max_abs_delta = d.abs();
                signed_max_delta = d;
            }
            if az.risk_level != bz.risk_level {
                risk_level_flips += 1;
            }
        }
    }

    let pre_gank_hit_before = is_pre_gank_hit(before);
    let pre_gank_hit_after = is_pre_gank_hit(after);
    let cand_top1_changed = before.candidates.first().map(|c| c.node_key.as_str())
        != after.candidates.first().map(|c| c.node_key.as_str());
    let b_solve = before.plan.as_ref().map(|p| p.solve_us).unwrap_or(0.0);
    let a_solve = after.plan.as_ref().map(|p| p.solve_us).unwrap_or(0.0);
    let any_changed = route_changed
        || cand_top1_changed
        || risk_level_flips > 0
        || max_abs_delta >= 0.03
        || gold_delta != 0;

    FrameDiffMetrics {
        step1_changed,
        route_changed,
        gold_delta,
        max_danger_delta: max_abs_delta,
        signed_max_danger_delta: signed_max_delta,
        risk_level_flips,
        pre_gank_hit_before,
        pre_gank_hit_after,
        cand_top1_changed,
        solve_us_delta: a_solve - b_solve,
        any_changed,
    }
}

pub fn pair_and_diff_snapshots(
    before: &VisualSnapshot,
    after: &VisualSnapshot,
) -> Result<(VisualDiffSummary, Vec<PairedKeyframeDiff>), Box<dyn Error>> {
    if before.patch != TARGET_DOTA_PATCH || after.patch != TARGET_DOTA_PATCH {
        return Err(format!(
            "快照补丁不匹配: 要求 {}, 实际 before={}, after={}",
            TARGET_DOTA_PATCH, before.patch, after.patch
        )
        .into());
    }
    let before_map: HashMap<&str, &VisualKeyframe> = before
        .keyframes
        .iter()
        .map(|k| (k.keyframe_id.as_str(), k))
        .collect();

    let mut pairs: Vec<PairedKeyframeDiff> = Vec::new();
    for ak in &after.keyframes {
        if let Some(&bk) = before_map.get(ak.keyframe_id.as_str()) {
            let diff = compute_frame_diff(bk, ak);
            pairs.push(PairedKeyframeDiff {
                keyframe_id: ak.keyframe_id.clone(),
                category: ak.category.clone(),
                before: bk.clone(),
                after: ak.clone(),
                diff,
            });
        }
    }
    if pairs.is_empty() {
        return Err("BEFORE 与 AFTER 快照之间没有任何匹配的 keyframe_id".into());
    }

    let n = pairs.len();
    let route_changed_count = pairs.iter().filter(|p| p.diff.route_changed).count();
    let step1_changed_count = pairs.iter().filter(|p| p.diff.step1_changed).count();
    let total_risk_flips: usize = pairs.iter().map(|p| p.diff.risk_level_flips).sum();
    let avg_gold_delta = pairs.iter().map(|p| p.diff.gold_delta as f64).sum::<f64>() / n as f64;
    let avg_solve_us_before = pairs
        .iter()
        .filter_map(|p| p.before.plan.as_ref().map(|pl| pl.solve_us as f64))
        .sum::<f64>()
        / pairs
            .iter()
            .filter(|p| p.before.plan.is_some())
            .count()
            .max(1) as f64;
    let avg_solve_us_after = pairs
        .iter()
        .filter_map(|p| p.after.plan.as_ref().map(|pl| pl.solve_us as f64))
        .sum::<f64>()
        / pairs
            .iter()
            .filter(|p| p.after.plan.is_some())
            .count()
            .max(1) as f64;
    let avg_gbdt_us_before = pairs
        .iter()
        .filter_map(|p| p.before.plan.as_ref().map(|pl| pl.gbdt_us as f64))
        .sum::<f64>()
        / pairs
            .iter()
            .filter(|p| p.before.plan.is_some())
            .count()
            .max(1) as f64;
    let avg_gbdt_us_after = pairs
        .iter()
        .filter_map(|p| p.after.plan.as_ref().map(|pl| pl.gbdt_us as f64))
        .sum::<f64>()
        / pairs
            .iter()
            .filter(|p| p.after.plan.is_some())
            .count()
            .max(1) as f64;
    let pre_gank_total = pairs
        .iter()
        .filter(|p| p.after.ally_died_within_10s)
        .count();
    let pre_gank_hits_before = pairs.iter().filter(|p| p.diff.pre_gank_hit_before).count();
    let pre_gank_hits_after = pairs.iter().filter(|p| p.diff.pre_gank_hit_after).count();

    let summary = VisualDiffSummary {
        patch: TARGET_DOTA_PATCH.to_string(),
        before_label: before.label.clone(),
        after_label: after.label.clone(),
        before_weights: before.weights_mode.clone(),
        after_weights: after.weights_mode.clone(),
        before_c2: before.use_value_models,
        after_c2: after.use_value_models,
        frames_compared: n,
        route_changed_count,
        step1_changed_count,
        total_risk_flips,
        avg_gold_delta,
        avg_solve_us_before,
        avg_solve_us_after,
        avg_gbdt_us_before,
        avg_gbdt_us_after,
        pre_gank_total,
        pre_gank_hits_before,
        pre_gank_hits_after,
    };
    Ok((summary, pairs))
}

fn default_map_bg_path() -> Option<PathBuf> {
    let local_app_data = std::env::var_os("LOCALAPPDATA")?;
    let p = PathBuf::from(local_app_data)
        .join("dota2rosh")
        .join("dota2-rosh-assistant")
        .join("data")
        .join("cache")
        .join("map_overview_7.42a.png");
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

fn load_map_bg_data_uri(explicit: Option<&Path>) -> Option<String> {
    let candidate = explicit.map(PathBuf::from).or_else(default_map_bg_path)?;
    let bytes = fs::read(&candidate).ok()?;
    if bytes.is_empty() {
        return None;
    }
    Some(format!("data:image/png;base64,{}", base64_encode(&bytes)))
}

fn escape_script_json(raw: &str) -> String {
    raw.replace("</", "<\\/")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

pub fn render_visual_diff_html(
    summary: &VisualDiffSummary,
    frames: &[PairedKeyframeDiff],
    map_bg_data_uri: Option<String>,
) -> Result<String, Box<dyn Error>> {
    let payload = VisualDiffReportPayload {
        summary: summary.clone(),
        map_bg_data_uri,
        frames: frames.to_vec(),
    };
    let json = escape_script_json(&serde_json::to_string(&payload)?);
    let mut html = String::with_capacity(json.len() + 36_000);
    html.push_str(HTML_PREFIX);
    html.push_str(&json);
    html.push_str(HTML_SUFFIX);
    Ok(html)
}

#[derive(Debug, Clone)]
struct DiffArgs {
    before_path: PathBuf,
    after_path: PathBuf,
    out_html: PathBuf,
    map_bg: Option<PathBuf>,
}

fn parse_diff_args(args: &[OsString]) -> Result<DiffArgs, Box<dyn Error>> {
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut map_bg: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let s = args[i].to_string_lossy();
        match s.as_ref() {
            "--map-bg" => {
                i += 1;
                let v = args.get(i).ok_or("--map-bg 缺少 PNG 路径参数")?;
                map_bg = Some(PathBuf::from(v));
            }
            other if other.starts_with("--") => {
                return Err(format!("未知参数: {other}").into());
            }
            _ => positional.push(PathBuf::from(&args[i])),
        }
        i += 1;
    }
    if positional.len() != 3 {
        return Err(
            "用法: rosh-replay-audit visual-diff <before.json> <after.json> <out_html> [--map-bg <png_path>]"
                .into(),
        );
    }
    Ok(DiffArgs {
        before_path: positional.remove(0),
        after_path: positional.remove(0),
        out_html: positional.remove(0),
        map_bg,
    })
}

pub fn run_visual_diff(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let cfg = parse_diff_args(args)?;
    let before: VisualSnapshot = serde_json::from_slice(&fs::read(&cfg.before_path)?)?;
    let after: VisualSnapshot = serde_json::from_slice(&fs::read(&cfg.after_path)?)?;
    let (summary, pairs) = pair_and_diff_snapshots(&before, &after)?;
    let map_bg = load_map_bg_data_uri(cfg.map_bg.as_deref());
    let has_bg = map_bg.is_some();
    let html = render_visual_diff_html(&summary, &pairs, map_bg)?;

    if let Some(parent) = cfg.out_html.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_html, html.as_bytes())?;

    println!(
        "[visual-diff] {} vs {} | {} frames | RouteChanged={}/{} | Step1Changed={}/{} | RiskFlips={} | AvgGoldDelta={:+.1}g | Solve={:.1}us->{:.1}us (GBDT {:.1}us) | MapPNG={} -> {}",
        summary.before_label,
        summary.after_label,
        summary.frames_compared,
        summary.route_changed_count,
        summary.frames_compared,
        summary.step1_changed_count,
        summary.frames_compared,
        summary.total_risk_flips,
        summary.avg_gold_delta,
        summary.avg_solve_us_before,
        summary.avg_solve_us_after,
        summary.avg_gbdt_us_after,
        if has_bg { "embedded" } else { "procedural" },
        cfg.out_html.display(),
    );
    Ok(())
}

// ============================================================================
// Self-Contained Dark-Mode Interactive HTML5 Visual-Diff Template
// ============================================================================

const HTML_PREFIX: &str = r##"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>R.O.S.H. 7.42a Decision &amp; Farming Visual-Diff</title>
<style>
  :root {
    --bg: #090d14;
    --panel: #101623;
    --panel2: #161f31;
    --border: #243149;
    --border-hi: #3a4f75;
    --text: #e6edf7;
    --muted: #8b9bb8;
    --emerald: #22c55e;
    --emerald-dim: rgba(34, 197, 94, 0.16);
    --amber: #f59e0b;
    --amber-dim: rgba(245, 158, 11, 0.16);
    --rose: #ef4444;
    --rose-dim: rgba(239, 68, 68, 0.18);
    --cyan: #06b6d4;
    --cyan-dim: rgba(6, 182, 212, 0.18);
    --violet: #a855f7;
    --violet-dim: rgba(168, 85, 247, 0.2);
    --sky: #38bdf8;
    --orange: #f97316;
    --teal: #14b8a6;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei UI", Roboto, sans-serif;
    font-size: 13px; line-height: 1.4;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
  .topbar {
    position: sticky; top: 0; z-index: 30;
    background: rgba(9, 13, 20, 0.94); backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
  }
  .title-row {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    margin-bottom: 10px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0.3px; }
  .patch-badge {
    background: var(--cyan-dim); color: #67e8f9; border: 1px solid rgba(6, 182, 212, 0.45);
    padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700;
  }
  .compare-pills { display: flex; align-items: center; gap: 8px; font-size: 12px; }
  .pill-before {
    background: rgba(148, 163, 184, 0.14); border: 1px solid #475569; color: #cbd5e1;
    padding: 3px 9px; border-radius: 999px; font-weight: 600;
  }
  .pill-after {
    background: var(--violet-dim); border: 1px solid rgba(168, 85, 247, 0.6); color: #e9d5ff;
    padding: 3px 9px; border-radius: 999px; font-weight: 600;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 8px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 11px;
  }
  .kpi .k-lbl { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .k-val { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .kpi .k-sub { color: var(--muted); font-size: 11px; margin-top: 1px; }
  .pos { color: var(--emerald); }
  .neg { color: var(--rose); }
  .warn { color: var(--amber); }
  .accent { color: var(--sky); }

  .workspace {
    display: grid; grid-template-columns: 295px minmax(0, 1fr); min-height: calc(100vh - 118px);
  }
  @media (max-width: 1020px) {
    .workspace { grid-template-columns: 1fr; }
  }
  .sidebar {
    background: var(--panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; max-height: calc(100vh - 118px); position: sticky; top: 118px;
  }
  .side-controls {
    padding: 10px 10px 8px; border-bottom: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 7px;
  }
  .cat-tabs { display: flex; flex-wrap: wrap; gap: 4px; }
  .cat-btn {
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
    padding: 3px 7px; border-radius: 5px; cursor: pointer; font-size: 11px; font-weight: 600;
  }
  .cat-btn:hover { border-color: var(--border-hi); color: var(--text); }
  .cat-btn.active { background: #1e3a5f; border-color: var(--sky); color: #e0f2fe; }
  .filter-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .toggle-pill {
    display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
    background: var(--panel2); border: 1px solid var(--border); color: var(--text);
    padding: 4px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; user-select: none;
  }
  .toggle-pill.on { background: var(--amber-dim); border-color: var(--amber); color: #fde68a; }
  .kbd-hint { color: var(--muted); font-size: 11px; }
  .frame-list {
    overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 6px; flex: 1;
  }
  .frame-item {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 9px; cursor: pointer; transition: border-color 0.12s, background 0.12s;
  }
  .frame-item:hover { border-color: var(--border-hi); }
  .frame-item.active { border-color: var(--sky); background: #182840; box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35); }
  .frame-item.changed { border-left: 3px solid var(--amber); }
  .fi-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .fi-title { font-weight: 700; font-size: 12px; color: var(--text); }
  .fi-meta { color: var(--muted); font-size: 11px; margin-top: 2px; display: flex; justify-content: space-between; }
  .fi-badges { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 5px; }
  .badge {
    font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 4px;
    border: 1px solid transparent; letter-spacing: 0.2px;
  }
  .b-cat { background: rgba(148,163,184,0.14); color: #cbd5e1; border-color: #334155; }
  .b-step1 { background: var(--rose-dim); color: #fca5a5; border-color: rgba(239,68,68,0.45); }
  .b-route { background: var(--amber-dim); color: #fcd34d; border-color: rgba(245,158,11,0.45); }
  .b-risk { background: var(--violet-dim); color: #d8b4fe; border-color: rgba(168,85,247,0.45); }
  .b-gank-ok { background: var(--emerald-dim); color: #86efac; border-color: rgba(34,197,94,0.45); }
  .b-gank-miss { background: var(--rose-dim); color: #fca5a5; border-color: rgba(239,68,68,0.45); }
  .b-rad { color: #86efac; }
  .b-dire { color: #fca5a5; }

  .main { padding: 12px 16px 24px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .toolbar {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 12px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px;
  }
  .layer-cb {
    display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
    font-size: 12px; color: var(--text); user-select: none;
  }
  .layer-cb input { accent-color: var(--sky); cursor: pointer; }
  .context-ribbon {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 12px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
  }
  .ctx-left { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .ctx-hero { font-size: 15px; font-weight: 700; }
  .ctx-stat { color: var(--muted); font-size: 12px; }
  .ctx-stat b { color: var(--text); }

  .maps-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px;
  }
  @media (max-width: 900px) {
    .maps-grid { grid-template-columns: 1fr; }
  }
  .map-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column;
  }
  .map-hdr {
    padding: 8px 12px; background: var(--panel2); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }
  .map-hdr .side-tag { font-weight: 700; font-size: 13px; }
  .map-hdr .route-sum { font-size: 11px; color: var(--muted); }
  .canvas-wrap {
    position: relative; width: 100%; aspect-ratio: 1 / 1; background: #070b11;
    display: flex; align-items: center; justify-content: center;
  }
  canvas.minimap { width: 100%; height: 100%; display: block; cursor: crosshair; }
  .map-ftr {
    padding: 6px 12px; border-top: 1px solid var(--border); background: #0c121d;
    font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }
  .legend-bar {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 7px 12px; display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: var(--muted);
  }
  .lg-item { display: inline-flex; align-items: center; gap: 5px; }
  .lg-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .lg-dia { width: 9px; height: 9px; transform: rotate(45deg); display: inline-block; }
  .lg-line { width: 16px; height: 3px; display: inline-block; border-radius: 2px; }

  .section-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px;
  }
  .sec-hdr {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    margin-bottom: 10px;
  }
  .sec-hdr h2 { margin: 0; font-size: 14px; font-weight: 700; }
  .bar-legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); }
  .bl-sw { width: 10px; height: 10px; border-radius: 2px; display: inline-block; margin-right: 4px; vertical-align: -1px; }

  .cands-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 980px) { .cands-grid { grid-template-columns: 1fr; } }
  .cand-col-hdr {
    font-size: 12px; font-weight: 700; color: var(--muted); margin-bottom: 7px;
    display: flex; justify-content: space-between;
  }
  .cand-row {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
    padding: 7px 9px; margin-bottom: 6px;
  }
  .cand-row.chosen { border-color: var(--emerald); background: rgba(34, 197, 94, 0.08); }
  .cand-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .cand-name { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-weight: 600; }
  .rank-num { color: var(--muted); font-size: 11px; width: 20px; }
  .chosen-pill {
    background: var(--emerald); color: #052e16; font-size: 10px; font-weight: 800;
    padding: 1px 5px; border-radius: 4px;
  }
  .shift-up { color: var(--emerald); font-size: 10px; font-weight: 700; }
  .shift-dn { color: var(--rose); font-size: 10px; font-weight: 700; }
  .cand-score { font-weight: 800; font-size: 13px; }
  .contrib-bar-track {
    position: relative; height: 11px; background: #0a101b; border-radius: 4px;
    overflow: hidden; display: flex; margin: 5px 0; border: 1px solid #1e293b;
  }
  .bar-seg { height: 100%; transition: width 0.15s; }
  .cand-terms {
    display: flex; flex-wrap: wrap; gap: 6px 10px; font-size: 11px; color: var(--muted);
  }
  .t-gross { color: #6ee7b7; }
  .t-role { color: #7dd3fc; }
  .t-c2 { color: #d8b4fe; }
  .t-heur { color: #5eead4; }
  .t-death { color: #fca5a5; }
  .t-tp { color: #fdba74; }

  .diag-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 980px) { .diag-grid { grid-template-columns: 1fr; } }
  table.mini { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  table.mini th {
    text-align: left; color: var(--muted); font-weight: 600; padding: 5px 6px;
    border-bottom: 1px solid var(--border);
  }
  table.mini td { padding: 4px 6px; border-bottom: 1px solid rgba(36, 49, 73, 0.55); }

  #tooltip {
    position: fixed; z-index: 99; pointer-events: none; display: none;
    background: rgba(10, 15, 24, 0.96); border: 1px solid var(--border-hi);
    border-radius: 8px; padding: 8px 10px; max-width: 300px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.65); font-size: 11.5px; color: var(--text);
  }
  #tooltip .tt-hdr { font-weight: 700; margin-bottom: 4px; color: #f8fafc; }
  #tooltip .tt-row { display: flex; justify-content: space-between; gap: 12px; color: var(--muted); }
  #tooltip .tt-row b { color: var(--text); }
</style>
</head>
<body>
<div class="topbar">
  <div class="title-row">
    <div class="brand">
      <h1>R.O.S.H. Decision &amp; Farming Map Visual-Diff</h1>
      <span class="patch-badge mono" id="patchBadge">7.42a</span>
    </div>
    <div class="compare-pills" id="comparePills"></div>
  </div>
  <div class="kpi-grid" id="kpiGrid"></div>
</div>

<div class="workspace">
  <aside class="sidebar">
    <div class="side-controls">
      <div class="cat-tabs" id="catTabs"></div>
      <div class="filter-row">
        <label class="toggle-pill" id="changedOnlyBtn">
          <input type="checkbox" id="changedOnlyCb" style="display:none" />
          <span id="changedOnlyLabel">Changed Only</span>
        </label>
        <span class="kbd-hint mono">&larr;/&rarr; 切换帧</span>
      </div>
    </div>
    <div class="frame-list" id="frameList"></div>
  </aside>

  <main class="main">
    <div class="toolbar">
      <label class="layer-cb"><input type="checkbox" id="layZones" checked /> 29-Zone Danger Heatmap</label>
      <label class="layer-cb"><input type="checkbox" id="layEnemies" checked /> Enemy Truth (◆) vs Fog Pred (○)</label>
      <label class="layer-cb"><input type="checkbox" id="layRoute" checked /> Farm Route 1→2→3 (+GridNav/TP/Gate)</label>
      <label class="layer-cb"><input type="checkbox" id="layPro" checked /> Pro Real +25s (★)</label>
      <label class="layer-cb"><input type="checkbox" id="layDelta" /> After &minus; Before Danger Delta</label>
    </div>

    <div class="context-ribbon" id="contextRibbon"></div>

    <div class="maps-grid">
      <div class="map-card">
        <div class="map-hdr">
          <span class="side-tag" id="hdrBefore">BEFORE</span>
          <span class="route-sum mono" id="sumBefore"></span>
        </div>
        <div class="canvas-wrap"><canvas class="minimap" id="cvBefore"></canvas></div>
        <div class="map-ftr mono" id="ftrBefore"></div>
      </div>
      <div class="map-card">
        <div class="map-hdr">
          <span class="side-tag" id="hdrAfter">AFTER</span>
          <span class="route-sum mono" id="sumAfter"></span>
        </div>
        <div class="canvas-wrap"><canvas class="minimap" id="cvAfter"></canvas></div>
        <div class="map-ftr mono" id="ftrAfter"></div>
      </div>
    </div>

    <div class="legend-bar">
      <span class="lg-item"><span class="lg-dot" style="background:#22c55e;border:2px solid #fff"></span> Self Hero</span>
      <span class="lg-item"><span class="lg-line" style="background:#22c55e"></span> Immediate Step (1/2)</span>
      <span class="lg-item"><span class="lg-line" style="background:repeating-linear-gradient(90deg,#38bdf8 0 5px,transparent 5px 8px)"></span> Next-Min Anchor (:00)</span>
      <span class="lg-item"><span class="lg-line" style="background:#a855f7"></span> TP / Twin Gate</span>
      <span class="lg-item"><span style="color:#06b6d4;font-weight:700">★</span> Pro Real +25s</span>
      <span class="lg-item"><span class="lg-dia" style="background:#ef4444"></span> Enemy Truth (God-View)</span>
      <span class="lg-item"><span class="lg-dot" style="border:2px solid #f59e0b;background:rgba(245,158,11,0.2)"></span> Fog Prediction</span>
      <span class="lg-item"><span style="color:#ef4444;font-weight:900">✕</span> Ally Death (&lt;10s)</span>
    </div>

    <div class="section-card">
      <div class="sec-hdr">
        <h2>Step-1 Candidate Route Score Breakdown (Top-6)</h2>
        <div class="bar-legend">
          <span><i class="bl-sw" style="background:#10b981"></i>Gross</span>
          <span><i class="bl-sw" style="background:#38bdf8"></i>Lane/Camp/Rune</span>
          <span><i class="bl-sw" style="background:#a855f7"></i>C2 GBDT Δ (+)</span>
          <span><i class="bl-sw" style="background:#14b8a6"></i>Heur Pot</span>
          <span><i class="bl-sw" style="background:#ec4899"></i>C2 Δ (&minus;)</span>
          <span><i class="bl-sw" style="background:#ef4444"></i>&minus;Death Risk</span>
          <span><i class="bl-sw" style="background:#f97316"></i>&minus;TP/Sustain</span>
        </div>
      </div>
      <div class="cands-grid" id="candsGrid"></div>
    </div>

    <div class="diag-grid">
      <div class="section-card">
        <div class="sec-hdr"><h2>Enemy Truth vs Causal Fog Prediction</h2></div>
        <div id="enemyTableWrap"></div>
      </div>
      <div class="section-card">
        <div class="sec-hdr"><h2>Elevated / Changed Danger Zones (29-Zone)</h2></div>
        <div id="zoneTableWrap"></div>
      </div>
    </div>
  </main>
</div>

<div id="tooltip"></div>

<script>
const REPORT = "##;

const HTML_SUFFIX: &str = r##";

const state = {
  category: 'all',
  changedOnly: false,
  selectedId: null,
  hoverUv: null,
  hoverSide: null,
  layers: {
    zones: true,
    enemies: true,
    route: true,
    pro: true,
    delta: false,
  },
  bgImg: null,
  bgLoaded: false,
};

function fmtClock(sec) {
  const neg = sec < 0;
  const a = Math.abs(sec);
  const m = Math.floor(a / 60);
  const s = a % 60;
  return (neg ? '-' : '') + String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
}
function fmtSign(v, d = 1) {
  const s = Number(v).toFixed(d);
  return v > 0 ? '+' + s : s;
}
function esc(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function initBgImage() {
  if (REPORT.map_bg_data_uri) {
    const img = new Image();
    img.onload = () => { state.bgImg = img; state.bgLoaded = true; renderMaps(); };
    img.src = REPORT.map_bg_data_uri;
  }
}

function getFilteredFrames() {
  let list = REPORT.frames.slice();
  if (state.category !== 'all') {
    list = list.filter(f => f.category === state.category);
  }
  if (state.changedOnly) {
    list = list.filter(f => f.diff.any_changed);
  }
  // Sort changed frames prominently first (Step-1 changed -> Route changed -> Cand#1 / Risk flip -> Chrono)
  list.sort((a, b) => {
    const sa = (a.diff.step1_changed ? 8 : 0) + (a.diff.route_changed ? 4 : 0) + (a.diff.cand_top1_changed ? 2 : 0) + (a.diff.risk_level_flips > 0 ? 1 : 0);
    const sb = (b.diff.step1_changed ? 8 : 0) + (b.diff.route_changed ? 4 : 0) + (b.diff.cand_top1_changed ? 2 : 0) + (b.diff.risk_level_flips > 0 ? 1 : 0);
    if (sb !== sa) return sb - sa;
    if (a.after.match_id !== b.after.match_id) return a.after.match_id - b.after.match_id;
    return a.after.clock_secs - b.after.clock_secs;
  });
  return list;
}

function getActiveFrame() {
  const list = getFilteredFrames();
  if (!list.length) return null;
  let found = list.find(f => f.keyframe_id === state.selectedId);
  if (!found) {
    found = list[0];
    state.selectedId = found.keyframe_id;
  }
  return found;
}

function renderTopBar() {
  const s = REPORT.summary;
  document.getElementById('patchBadge').textContent = 'Dota 2 ' + s.patch;
  document.getElementById('comparePills').innerHTML =
    `<span class="pill-before">BEFORE: ${esc(s.before_label)} (${esc(s.before_weights)}${s.before_c2 ? ' + C2' : ''})</span>` +
    `<span style="color:var(--muted)">&rarr;</span>` +
    `<span class="pill-after">AFTER: ${esc(s.after_label)} (${esc(s.after_weights)}${s.after_c2 ? ' + C2' : ''})</span>`;

  const rPct = s.frames_compared ? (100 * s.route_changed_count / s.frames_compared).toFixed(0) : '0';
  const s1Pct = s.frames_compared ? (100 * s.step1_changed_count / s.frames_compared).toFixed(0) : '0';
  const goldCls = s.avg_gold_delta > 0.5 ? 'pos' : (s.avg_gold_delta < -0.5 ? 'neg' : '');
  const gankSub = s.pre_gank_total > 0
    ? `Pre-Gank Top-3 Hit: ${s.pre_gank_hits_before}/${s.pre_gank_total} &rarr; ${s.pre_gank_hits_after}/${s.pre_gank_total}`
    : 'No pre-gank events in slice';

  document.getElementById('kpiGrid').innerHTML = `
    <div class="kpi">
      <div class="k-lbl">Frames Compared</div>
      <div class="k-val mono">${s.frames_compared}</div>
      <div class="k-sub">${gankSub}</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Route Changed</div>
      <div class="k-val mono ${s.route_changed_count > 0 ? 'warn' : ''}">${s.route_changed_count} / ${s.frames_compared} <span style="font-size:13px">(${rPct}%)</span></div>
      <div class="k-sub">Any 1→2→3 step diff</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Step-1 Changed</div>
      <div class="k-val mono ${s.step1_changed_count > 0 ? 'accent' : ''}">${s.step1_changed_count} / ${s.frames_compared} <span style="font-size:13px">(${s1Pct}%)</span></div>
      <div class="k-sub">Immediate target flip</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Risk Level Flips</div>
      <div class="k-val mono">${s.total_risk_flips}</div>
      <div class="k-sub">Across 29 zones &times; ${s.frames_compared}f</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Avg Gold Delta</div>
      <div class="k-val mono ${goldCls}">${fmtSign(s.avg_gold_delta, 1)}g</div>
      <div class="k-sub">Planned route expected gold</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Avg Solve Latency</div>
      <div class="k-val mono" style="font-size:15px">${s.avg_solve_us_before.toFixed(0)} &rarr; ${s.avg_solve_us_after.toFixed(0)} &mu;s</div>
      <div class="k-sub mono">C2 GBDT: ${s.avg_gbdt_us_before.toFixed(0)} &rarr; ${s.avg_gbdt_us_after.toFixed(0)} &mu;s</div>
    </div>
  `;
}

function renderSidebar() {
  const cats = ['all', 'pre_gank', 'stack_pull', 'core_farm', 'mid_late_pressure'];
  const catNames = {
    all: 'All', pre_gank: 'Pre-Gank', stack_pull: 'Stack :53',
    core_farm: 'Core Farm', mid_late_pressure: 'Mid/Late'
  };
  const tabsEl = document.getElementById('catTabs');
  tabsEl.innerHTML = cats.map(c => {
    const cnt = c === 'all' ? REPORT.frames.length : REPORT.frames.filter(f => f.category === c).length;
    return `<button class="cat-btn ${state.category === c ? 'active' : ''}" data-cat="${c}">${catNames[c]} (${cnt})</button>`;
  }).join('');
  tabsEl.querySelectorAll('button').forEach(btn => {
    btn.onclick = () => { state.category = btn.dataset.cat; renderAll(); };
  });

  const changedCnt = REPORT.frames.filter(f => f.diff.any_changed).length;
  const coBtn = document.getElementById('changedOnlyBtn');
  coBtn.classList.toggle('on', state.changedOnly);
  document.getElementById('changedOnlyLabel').textContent = `Changed Only (${changedCnt})`;

  const list = getFilteredFrames();
  const active = getActiveFrame();
  const listEl = document.getElementById('frameList');
  if (!list.length) {
    listEl.innerHTML = `<div style="padding:14px;color:var(--muted);text-align:center">No frames match this filter.</div>`;
    return;
  }
  listEl.innerHTML = list.map(f => {
    const kf = f.after;
    const d = f.diff;
    const isAct = active && active.keyframe_id === f.keyframe_id;
    const sideCls = kf.ally_side === 'radiant' ? 'b-rad' : 'b-dire';
    const sideTxt = kf.ally_side === 'radiant' ? 'RAD' : 'DIRE';
    const badges = [`<span class="badge b-cat">${esc(f.category)}</span>`];
    if (d.step1_changed) badges.push(`<span class="badge b-step1">STEP-1 Δ</span>`);
    else if (d.route_changed) badges.push(`<span class="badge b-route">ROUTE Δ</span>`);
    else if (d.cand_top1_changed) badges.push(`<span class="badge b-risk">CAND #1 Δ</span>`);
    if (d.risk_level_flips > 0) badges.push(`<span class="badge b-risk">RISK ×${d.risk_level_flips}</span>`);
    if (kf.ally_died_within_10s) {
      badges.push(d.pre_gank_hit_after
        ? `<span class="badge b-gank-ok">GANK HIT</span>`
        : `<span class="badge b-gank-miss">GANK MISS</span>`);
    }
    const gTxt = d.gold_delta !== 0
      ? `<span class="mono ${d.gold_delta > 0 ? 'pos' : 'neg'}">${fmtSign(d.gold_delta, 0)}g</span>`
      : `<span class="mono" style="color:var(--muted)">0g</span>`;
    return `
      <div class="frame-item ${isAct ? 'active' : ''} ${d.any_changed ? 'changed' : ''}" data-id="${esc(f.keyframe_id)}">
        <div class="fi-top">
          <span class="fi-title">${esc(kf.self_hero_name)} <span class="${sideCls}">${sideTxt}</span></span>
          <span class="mono" style="font-size:11px;color:#cbd5e1">${fmtClock(kf.clock_secs)}</span>
        </div>
        <div class="fi-meta">
          <span class="mono">#${kf.match_id} · ${esc(kf.self_role.split(' ')[0])}</span>
          ${gTxt}
        </div>
        <div class="fi-badges">${badges.join('')}</div>
      </div>
    `;
  }).join('');
  listEl.querySelectorAll('.frame-item').forEach(el => {
    el.onclick = () => { state.selectedId = el.dataset.id; renderAll(); };
  });
}

function renderContextRibbon(pair) {
  const el = document.getElementById('contextRibbon');
  if (!pair) { el.innerHTML = ''; return; }
  const b = pair.before, a = pair.after, d = pair.diff;
  const gankHtml = a.ally_died_within_10s
    ? `<span class="badge ${d.pre_gank_hit_after ? 'b-gank-ok' : 'b-gank-miss'}">Ally Death &lt;10s (${esc(a.ally_death_zone || '?')}): ${d.pre_gank_hit_before ? '✓' : '✗'} &rarr; ${d.pre_gank_hit_after ? '✓' : '✗'}</span>`
    : '';
  el.innerHTML = `
    <div class="ctx-left">
      <span class="ctx-hero">${esc(a.self_hero_name)}</span>
      <span class="badge b-cat">${esc(a.self_role)}</span>
      <span class="ctx-stat mono">Match <b>${a.match_id}</b> · <b>${fmtClock(a.clock_secs)}</b> · ${a.ally_side.toUpperCase()}</span>
      <span class="ctx-stat mono">Lv <b>${a.self_level}</b> · HP <b>${a.self_hp_pct}%</b> · Smoke <b>${esc(a.smoke_risk)}</b></span>
      ${gankHtml}
    </div>
    <div class="ctx-stat mono">
      Gold Δ: <b class="${d.gold_delta > 0 ? 'pos' : (d.gold_delta < 0 ? 'neg' : '')}">${fmtSign(d.gold_delta, 0)}g</b> ·
      Max Danger Δ: <b>${fmtSign(d.signed_max_danger_delta, 3)}</b> ·
      Pro +25s: <b style="color:var(--cyan)">${esc(a.pro_future_25s_zone || 'N/A')}</b>
    </div>
  `;
  document.getElementById('hdrBefore').textContent = 'BEFORE · ' + REPORT.summary.before_label;
  document.getElementById('hdrAfter').textContent = 'AFTER · ' + REPORT.summary.after_label;
  document.getElementById('sumBefore').textContent = b.plan ? `${b.plan.summary_short} (${b.plan.total_expected_gold}g)` : 'No Plan';
  document.getElementById('sumAfter').textContent = a.plan ? `${a.plan.summary_short} (${a.plan.total_expected_gold}g)` : 'No Plan';
  document.getElementById('ftrBefore').textContent = b.plan
    ? `Replan: ${b.plan.replan_reason} | Solve: ${b.plan.solve_us.toFixed(0)}us | GBDT: ${b.plan.gbdt_us.toFixed(0)}us`
    : 'No active farm route';
  document.getElementById('ftrAfter').textContent = a.plan
    ? `Replan: ${a.plan.replan_reason} | Solve: ${a.plan.solve_us.toFixed(0)}us | GBDT: ${a.plan.gbdt_us.toFixed(0)}us`
    : 'No active farm route';
}

function drawProceduralMap(ctx, w, h) {
  const g = ctx.createLinearGradient(0, h, w, 0);
  g.addColorStop(0, '#0d2219');
  g.addColorStop(0.45, '#0e1724');
  g.addColorStop(0.55, '#121928');
  g.addColorStop(1, '#231118');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);

  // Subtle grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 8; i++) {
    ctx.beginPath(); ctx.moveTo(w * i / 8, 0); ctx.lineTo(w * i / 8, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, h * i / 8); ctx.lineTo(w, h * i / 8); ctx.stroke();
  }
  // River diagonal
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.24)';
  ctx.lineWidth = w * 0.055;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(w * 0.14, h * 0.22);
  ctx.quadraticCurveTo(w * 0.5, h * 0.5, w * 0.86, h * 0.78);
  ctx.stroke();

  // Three lane guidelines
  ctx.strokeStyle = 'rgba(203, 213, 225, 0.14)';
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(w * 0.12, h * 0.88); ctx.lineTo(w * 0.12, h * 0.12); ctx.lineTo(w * 0.88, h * 0.12); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(w * 0.12, h * 0.88); ctx.lineTo(w * 0.88, h * 0.88); ctx.lineTo(w * 0.88, h * 0.12); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(w * 0.12, h * 0.88); ctx.lineTo(w * 0.88, h * 0.12); ctx.stroke();
}

function drawStar(ctx, cx, cy, outerR, innerR, pts) {
  ctx.beginPath();
  for (let i = 0; i < pts * 2; i++) {
    const r = i % 2 === 0 ? outerR : innerR;
    const ang = (Math.PI / pts) * i - Math.PI / 2;
    const x = cx + Math.cos(ang) * r;
    const y = cy + Math.sin(ang) * r;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
}

function drawArrowHead(ctx, x1, y1, x2, y2, size, color) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - size * Math.cos(ang - 0.45), y2 - size * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - size * Math.cos(ang + 0.45), y2 - size * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
}

function dangerRgba(score, alpha) {
  if (score >= 0.72) return `rgba(239, 68, 68, ${alpha})`;
  if (score >= 0.56) return `rgba(249, 115, 22, ${alpha})`;
  if (score >= 0.38) return `rgba(245, 158, 11, ${alpha})`;
  return `rgba(34, 197, 94, ${alpha * 0.35})`;
}

function drawSingleMap(canvas, kf, peerKf, sideTag) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.floor(rect.width));
  const cssH = cssW;
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = cssW, H = cssH;
  const px = uv => [uv[0] * W, uv[1] * H];

  // 1. Map background
  if (state.bgLoaded && state.bgImg) {
    ctx.drawImage(state.bgImg, 0, 0, W, H);
    ctx.fillStyle = 'rgba(7, 11, 18, 0.30)';
    ctx.fillRect(0, 0, W, H);
  } else {
    drawProceduralMap(ctx, W, H);
  }

  // 2. 29-Zone Danger Heatmap or After-Before Delta
  if (state.layers.delta && peerKf) {
    const peerMap = new Map(peerKf.zones.map(z => [z.zone_id, z]));
    for (const z of kf.zones) {
      const pz = peerMap.get(z.zone_id);
      if (!pz) continue;
      // Always show (AFTER - BEFORE) consistently on both panes when Delta is active
      const delta = sideTag === 'after' ? (z.danger_score - pz.danger_score) : (pz.danger_score - z.danger_score);
      const [cx, cy] = px(z.center_uv);
      const r = Math.max(16, z.radius_uv * W * 0.85);
      if (Math.abs(delta) >= 0.015) {
        const mag = Math.min(1, Math.abs(delta) / 0.25);
        const col = delta > 0 ? `rgba(239, 68, 68, ${0.18 + 0.45 * mag})` : `rgba(6, 182, 212, ${0.18 + 0.45 * mag})`;
        const stroke = delta > 0 ? '#f87171' : '#22d3ee';
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.fillStyle = '#f8fafc';
        ctx.font = 'bold 10px ui-monospace, Consolas, monospace';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(fmtSign(delta, 2), cx, cy);
      } else {
        ctx.strokeStyle = 'rgba(148,163,184,0.16)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(cx, cy, r * 0.6, 0, Math.PI * 2); ctx.stroke();
      }
    }
  } else if (state.layers.zones) {
    for (const z of kf.zones) {
      const [cx, cy] = px(z.center_uv);
      const r = Math.max(15, z.radius_uv * W * 0.85);
      if (z.danger_score >= 0.34) {
        const grad = ctx.createRadialGradient(cx, cy, 2, cx, cy, r);
        const alpha = Math.min(0.62, 0.16 + (z.danger_score - 0.30) * 0.85);
        grad.addColorStop(0, dangerRgba(z.danger_score, alpha));
        grad.addColorStop(1, dangerRgba(z.danger_score, 0.02));
        ctx.fillStyle = grad;
        ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();

        ctx.strokeStyle = dangerRgba(z.danger_score, 0.72);
        ctx.lineWidth = z.danger_score >= 0.72 ? 2.2 : 1.25;
        ctx.beginPath(); ctx.arc(cx, cy, r * 0.78, 0, Math.PI * 2); ctx.stroke();

        ctx.fillStyle = 'rgba(248,250,252,0.88)';
        ctx.font = 'bold 10px ui-monospace, Consolas, monospace';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(z.danger_score.toFixed(2), cx, cy);
      } else {
        ctx.strokeStyle = z.has_ally_vision ? 'rgba(56,189,248,0.22)' : 'rgba(148,163,184,0.12)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(cx, cy, r * 0.55, 0, Math.PI * 2); ctx.stroke();
      }
    }
  }

  // 3. Impending Ally Death marker (pre_gank)
  if (kf.ally_died_within_10s && kf.ally_death_uv) {
    const [dx, dy] = px(kf.ally_death_uv);
    ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.arc(dx, dy, 13, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(dx - 6, dy - 6); ctx.lineTo(dx + 6, dy + 6);
    ctx.moveTo(dx + 6, dy - 6); ctx.lineTo(dx - 6, dy + 6);
    ctx.stroke();
  }

  // 4. Pro Real +25s Destination (Cyan Star)
  if (state.layers.pro && kf.pro_future_25s_uv) {
    const [sx, sy] = px(kf.self_uv);
    const [fx, fy] = px(kf.pro_future_25s_uv);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.70)';
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(fx, fy); ctx.stroke();
    ctx.restore();

    drawStar(ctx, fx, fy, 9.5, 4.2, 5);
    ctx.fillStyle = '#06b6d4'; ctx.fill();
    ctx.strokeStyle = '#ecfeff'; ctx.lineWidth = 1.4; ctx.stroke();
  }

  // 5. Farm Route 1 -> 2 -> 3 (+ GridNav curves, TP, Twin Gate)
  if (state.layers.route && kf.plan && kf.plan.steps.length) {
    let prevUv = kf.self_uv;
    for (const step of kf.plan.steps) {
      const isNext = step.is_next_minute;
      const strokeCol = step.via_tp ? '#c084fc' : (isNext ? '#38bdf8' : '#22c55e');

      if (step.via_tp && step.tp_tower_uv) {
        const [p0x, p0y] = px(prevUv);
        const [tx, ty] = px(step.tp_tower_uv);
        ctx.save();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = '#a855f7'; ctx.lineWidth = 2.4;
        ctx.beginPath();
        const mx = (p0x + tx) / 2, my = (p0y + ty) / 2 - 22;
        ctx.moveTo(p0x, p0y); ctx.quadraticCurveTo(mx, my, tx, ty); ctx.stroke();
        ctx.restore();
        drawArrowHead(ctx, mx, my, tx, ty, 7, '#a855f7');
        prevUv = step.tp_tower_uv;
      }

      if (step.via_twin_gate && step.twin_gate_uvs) {
        const [gIn, gOut] = step.twin_gate_uvs;
        const [p0x, p0y] = px(prevUv);
        const [ix, iy] = px(gIn);
        const [ox, oy] = px(gOut);
        const [ex, ey] = px(step.uv);
        ctx.strokeStyle = strokeCol; ctx.lineWidth = 2.4;
        ctx.beginPath(); ctx.moveTo(p0x, p0y); ctx.lineTo(ix, iy); ctx.stroke();
        ctx.save();
        ctx.setLineDash([3, 4]);
        ctx.strokeStyle = '#e879f9'; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(ix, iy); ctx.lineTo(ox, oy); ctx.stroke();
        ctx.restore();
        ctx.strokeStyle = strokeCol; ctx.lineWidth = 2.4;
        ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ex, ey); ctx.stroke();
        drawArrowHead(ctx, ox, oy, ex, ey, 7, strokeCol);
      } else {
        const pts = [prevUv, ...(step.waypoints_uv || []), step.uv].map(px);
        ctx.save();
        if (isNext) ctx.setLineDash([6, 4]);
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = isNext ? 2.2 : 3.0;
        ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        ctx.beginPath();
        pts.forEach(([x, y], idx) => { if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
        ctx.stroke();
        ctx.restore();
        if (pts.length >= 2) {
          const a = pts[pts.length - 2], b = pts[pts.length - 1];
          drawArrowHead(ctx, a[0], a[1], b[0], b[1], 7.5, strokeCol);
        }
      }

      // Step numbered badge & crisp short label
      const [sx, sy] = px(step.uv);
      ctx.fillStyle = isNext ? '#0c4a6e' : (step.stack_second ? '#78350f' : '#14532d');
      ctx.strokeStyle = step.stack_second ? '#fbbf24' : strokeCol;
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(sx, sy, 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 11px ui-monospace, Consolas, monospace';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(String(step.step_index), sx, sy + 0.5);

      const tag = step.stack_second ? `:${step.stack_second} ${step.label_zh}` : step.label_zh;
      ctx.font = 'bold 10px -apple-system, "Microsoft YaHei UI", sans-serif';
      const tw = ctx.measureText(tag).width + 8;
      const lx = Math.min(W - tw / 2 - 4, Math.max(tw / 2 + 4, sx));
      const ly = sy > 24 ? sy - 17 : sy + 18;
      ctx.fillStyle = 'rgba(9, 13, 20, 0.82)';
      ctx.fillRect(lx - tw / 2, ly - 7, tw, 14);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(tag, lx, ly + 0.5);

      prevUv = step.uv;
    }
  }

  // 6. Enemy Truth (Red Diamond) vs Fog Pred (Amber Circle)
  if (state.layers.enemies) {
    for (const e of kf.enemies) {
      if (!e.alive) continue;
      const [tx, ty] = px(e.true_uv);
      const shortName = e.hero_name.slice(0, 6);

      if (!e.visible_to_ally) {
        const [px0, py0] = px(e.predicted_uv);
        // Error tether from predicted -> truth
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.60)';
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(px0, py0); ctx.lineTo(tx, ty); ctx.stroke();
        ctx.restore();

        if (e.last_seen_uv) {
          const [lsx, lsy] = px(e.last_seen_uv);
          ctx.strokeStyle = 'rgba(148,163,184,0.55)'; ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(lsx - 3.5, lsy - 3.5); ctx.lineTo(lsx + 3.5, lsy + 3.5);
          ctx.moveTo(lsx + 3.5, lsy - 3.5); ctx.lineTo(lsx - 3.5, lsy + 3.5);
          ctx.stroke();
        }

        // Amber fog prediction ring
        ctx.fillStyle = 'rgba(245, 158, 11, 0.22)';
        ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(px0, py0, 8.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#fde68a';
        ctx.font = 'bold 9px ui-monospace, Consolas, monospace';
        ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
        ctx.fillText(`${Math.round(e.predicted_prob * 100)}%`, px0, py0 - 10);
      }

      // God-view Red Diamond at true_uv
      ctx.save();
      ctx.translate(tx, ty);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = e.visible_to_ally ? '#ef4444' : 'rgba(239, 68, 68, 0.78)';
      ctx.strokeStyle = e.visible_to_ally ? '#ffffff' : '#fecaca';
      ctx.lineWidth = e.visible_to_ally ? 1.8 : 1.3;
      ctx.fillRect(-5, -5, 10, 10);
      ctx.strokeRect(-5, -5, 10, 10);
      ctx.restore();

      ctx.fillStyle = '#fecaca';
      ctx.font = 'bold 9.5px -apple-system, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      ctx.fillText(shortName, tx, ty + 8);
    }
  }

  // 7. Self Hero marker
  const [hx, hy] = px(kf.self_uv);
  ctx.fillStyle = '#22c55e';
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2.4;
  ctx.beginPath(); ctx.arc(hx, hy, 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

  // 8. Synchronized hover crosshair
  if (state.hoverUv) {
    const [mx, my] = px(state.hoverUv);
    ctx.save();
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.45)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(mx, 0); ctx.lineTo(mx, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, my); ctx.lineTo(W, my); ctx.stroke();
    ctx.restore();
  }
}

function renderMaps() {
  const pair = getActiveFrame();
  if (!pair) return;
  drawSingleMap(document.getElementById('cvBefore'), pair.before, pair.after, 'before');
  drawSingleMap(document.getElementById('cvAfter'), pair.after, pair.before, 'after');
}

function renderCandidateColumn(title, cands, peerCands, maxMag) {
  const peerRank = new Map();
  if (peerCands) {
    peerCands.forEach((c, idx) => peerRank.set(c.node_key, idx));
  }
  const top6 = cands.slice(0, 6);
  if (!top6.length) {
    return `<div><div class="cand-col-hdr"><span>${esc(title)}</span></div><div style="color:var(--muted)">No scored candidates.</div></div>`;
  }
  const rows = top6.map((c, idx) => {
    let shiftHtml = '';
    if (peerCands) {
      if (!peerRank.has(c.node_key)) {
        shiftHtml = `<span class="shift-up">NEW</span>`;
      } else {
        const deltaRank = peerRank.get(c.node_key) - idx;
        if (deltaRank > 0) shiftHtml = `<span class="shift-up">▲+${deltaRank}</span>`;
        else if (deltaRank < 0) shiftHtml = `<span class="shift-dn">▼${deltaRank}</span>`;
      }
    }
    const wPct = v => Math.max(0, Math.min(100, (Math.abs(v) / maxMag) * 100)).toFixed(1) + '%';
    const termCol = c.terminal_source === 'c2_gbdt'
      ? (c.terminal_contrib >= 0 ? '#a855f7' : '#ec4899')
      : '#14b8a6';
    const termLbl = c.terminal_source === 'c2_gbdt'
      ? `<span class="t-c2">C2 Δ ${fmtSign(c.terminal_contrib, 1)} (v=${c.v_raw_c2.toFixed(0)})</span>`
      : `<span class="t-heur">Heur ${fmtSign(c.terminal_contrib, 1)}</span>`;
    const tags = [];
    if (c.via_tp) tags.push('<span class="badge b-risk">TP</span>');
    if (c.is_next_minute) tags.push('<span class="badge b-cat">:00</span>');

    return `
      <div class="cand-row ${c.is_chosen ? 'chosen' : ''}">
        <div class="cand-top">
          <div class="cand-name">
            <span class="rank-num mono">#${idx + 1}</span>
            ${c.is_chosen ? '<span class="chosen-pill">CHOSEN</span>' : ''}
            <span>${esc(c.label_zh)}</span>
            ${tags.join('')}
            ${shiftHtml}
          </div>
          <span class="cand-score mono">${c.total_score.toFixed(1)}</span>
        </div>
        <div class="contrib-bar-track" title="Magnitude-scaled objective terms">
          <div class="bar-seg" style="width:${wPct(c.gross_contrib)};background:#10b981"></div>
          ${Math.abs(c.role_contrib) > 0.1 ? `<div class="bar-seg" style="width:${wPct(c.role_contrib)};background:#38bdf8"></div>` : ''}
          ${Math.abs(c.terminal_contrib) > 0.1 ? `<div class="bar-seg" style="width:${wPct(c.terminal_contrib)};background:${termCol}"></div>` : ''}
          ${c.death_penalty > 0.1 ? `<div class="bar-seg" style="width:${wPct(c.death_penalty)};background:#ef4444"></div>` : ''}
          ${c.tp_sustain_penalty > 0.1 ? `<div class="bar-seg" style="width:${wPct(c.tp_sustain_penalty)};background:#f97316"></div>` : ''}
        </div>
        <div class="cand-terms mono">
          <span class="t-gross">Gross +${c.gross_contrib.toFixed(1)}</span>
          ${Math.abs(c.role_contrib) > 0.05 ? `<span class="t-role">Role ${fmtSign(c.role_contrib, 1)}</span>` : ''}
          ${termLbl}
          <span class="t-death">Death -${c.death_penalty.toFixed(1)}</span>
          ${c.tp_sustain_penalty > 0.05 ? `<span class="t-tp">TP/Sus -${c.tp_sustain_penalty.toFixed(1)}</span>` : ''}
          <span>walk ${c.travel_secs.toFixed(1)}s · clr ${c.clear_secs.toFixed(1)}s · R${c.risk_score.toFixed(2)}</span>
        </div>
      </div>
    `;
  }).join('');
  return `<div><div class="cand-col-hdr"><span>${esc(title)}</span><span class="mono">${top6.length}/${cands.length} shown</span></div>${rows}</div>`;
}

function renderCandidates(pair) {
  const el = document.getElementById('candsGrid');
  if (!pair) { el.innerHTML = ''; return; }
  const all = [...pair.before.candidates.slice(0, 6), ...pair.after.candidates.slice(0, 6)];
  let maxMag = 120;
  for (const c of all) {
    const sumAbs = Math.abs(c.gross_contrib) + Math.abs(c.role_contrib) + Math.abs(c.terminal_contrib) + Math.abs(c.death_penalty) + Math.abs(c.tp_sustain_penalty);
    if (sumAbs > maxMag) maxMag = sumAbs;
  }
  el.innerHTML =
    renderCandidateColumn('BEFORE · ' + REPORT.summary.before_label, pair.before.candidates, null, maxMag) +
    renderCandidateColumn('AFTER · ' + REPORT.summary.after_label, pair.after.candidates, pair.before.candidates, maxMag);
}

function renderTables(pair) {
  if (!pair) return;
  const eRows = pair.after.enemies.map(e => {
    const err = Math.hypot(e.true_uv[0] - e.predicted_uv[0], e.true_uv[1] - e.predicted_uv[1]);
    const st = !e.alive ? 'DEAD' : (e.visible_to_ally ? 'VISIBLE' : `FOG ${e.missing_secs.toFixed(0)}s`);
    const match = e.true_zone === e.predicted_zone;
    return `<tr>
      <td><b>${esc(e.hero_name)}</b></td>
      <td class="mono">${st}</td>
      <td>${esc(e.true_zone)}</td>
      <td class="${match ? 'pos' : 'warn'}">${esc(e.predicted_zone)} <span class="mono">(${Math.round(e.predicted_prob*100)}%)</span></td>
      <td class="mono">${e.visible_to_ally || !e.alive ? '-' : err.toFixed(3)}</td>
    </tr>`;
  }).join('');
  document.getElementById('enemyTableWrap').innerHTML = `
    <table class="mini"><thead><tr><th>Enemy</th><th>Status</th><th>True Zone</th><th>Pred Zone</th><th>UV Err</th></tr></thead>
    <tbody>${eRows}</tbody></table>`;

  const bzMap = new Map(pair.before.zones.map(z => [z.zone_id, z]));
  const zRows = pair.after.zones
    .map(az => ({ az, bz: bzMap.get(az.zone_id) }))
    .filter(x => x.bz)
    .sort((a, b) => Math.max(b.az.danger_score, b.bz.danger_score) - Math.max(a.az.danger_score, a.bz.danger_score))
    .slice(0, 8)
    .map(({ az, bz }) => {
      const d = az.danger_score - bz.danger_score;
      const flip = az.risk_level !== bz.risk_level;
      return `<tr>
        <td><b>${esc(az.zh_name)}</b></td>
        <td class="mono">${bz.danger_score.toFixed(2)} (${esc(bz.risk_level)})</td>
        <td class="mono ${flip ? 'warn' : ''}">${az.danger_score.toFixed(2)} (${esc(az.risk_level)})</td>
        <td class="mono ${d > 0.01 ? 'neg' : (d < -0.01 ? 'pos' : '')}">${fmtSign(d, 3)}</td>
        <td class="mono">${esc(az.threat_source)}</td>
      </tr>`;
    }).join('');
  document.getElementById('zoneTableWrap').innerHTML = `
    <table class="mini"><thead><tr><th>Zone</th><th>Before</th><th>After</th><th>Δ</th><th>Source</th></tr></thead>
    <tbody>${zRows}</tbody></table>`;
}

function updateTooltip(clientX, clientY, uv, side) {
  const tt = document.getElementById('tooltip');
  const pair = getActiveFrame();
  if (!pair || !uv) { tt.style.display = 'none'; return; }
  const kf = side === 'before' ? pair.before : pair.after;
  const peer = side === 'before' ? pair.after : pair.before;
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

  let html = '';
  // 1. Check route steps
  if (state.layers.route && kf.plan) {
    for (const st of kf.plan.steps) {
      if (dist(uv, st.uv) < 0.032) {
        html = `<div class="tt-hdr">Step #${st.step_index}: ${esc(st.label_zh)} (${esc(st.kind)})</div>` +
          `<div class="tt-row"><span>Expected Gold</span><b class="mono">${st.expected_gold.toFixed(0)}g</b></div>` +
          `<div class="tt-row"><span>ETA / Clear</span><b class="mono">${st.eta_secs.toFixed(1)}s / ${st.clear_secs.toFixed(1)}s</b></div>` +
          `<div class="tt-row"><span>Risk Score</span><b class="mono">${st.risk_score.toFixed(2)}</b></div>` +
          (st.via_tp ? `<div class="tt-row"><span>Transport</span><b>TP Scroll</b></div>` : '') +
          (st.via_twin_gate ? `<div class="tt-row"><span>Transport</span><b>Twin Gate</b></div>` : '') +
          (st.stack_second ? `<div class="tt-row"><span>Stack Pull</span><b class="mono">:${st.stack_second}</b></div>` : '');
        break;
      }
    }
  }
  // 2. Check Pro +25s
  if (!html && state.layers.pro && kf.pro_future_25s_uv && dist(uv, kf.pro_future_25s_uv) < 0.030) {
    html = `<div class="tt-hdr" style="color:var(--cyan)">★ Pro Real +25s Destination</div>` +
      `<div class="tt-row"><span>Actual Zone</span><b>${esc(kf.pro_future_25s_zone || '?')}</b></div>`;
  }
  // 3. Check enemies (truth or fog prediction)
  if (!html && state.layers.enemies) {
    for (const e of kf.enemies) {
      if (!e.alive) continue;
      if (dist(uv, e.true_uv) < 0.028 || (!e.visible_to_ally && dist(uv, e.predicted_uv) < 0.028)) {
        html = `<div class="tt-hdr">${esc(e.hero_name)} (${e.visible_to_ally ? 'Visible' : 'Fog ' + e.missing_secs.toFixed(0) + 's'})</div>` +
          `<div class="tt-row"><span>True Zone</span><b>${esc(e.true_zone)}</b></div>` +
          `<div class="tt-row"><span>Predicted</span><b>${esc(e.predicted_zone)} (${Math.round(e.predicted_prob*100)}%)</b></div>`;
        break;
      }
    }
  }
  // 4. Nearest zone
  if (!html) {
    let bestZ = null, bestD = 0.095;
    for (const z of kf.zones) {
      const d = dist(uv, z.center_uv);
      if (d < bestD) { bestD = d; bestZ = z; }
    }
    if (bestZ) {
      const pz = peer.zones.find(x => x.zone_id === bestZ.zone_id);
      const bScore = side === 'before' ? bestZ.danger_score : (pz ? pz.danger_score : bestZ.danger_score);
      const aScore = side === 'after' ? bestZ.danger_score : (pz ? pz.danger_score : bestZ.danger_score);
      html = `<div class="tt-hdr">${esc(bestZ.zh_name)} (${esc(bestZ.zone_id)})</div>` +
        `<div class="tt-row"><span>Danger (Before &rarr; After)</span><b class="mono">${bScore.toFixed(3)} &rarr; ${aScore.toFixed(3)} (${fmtSign(aScore - bScore, 3)})</b></div>` +
        `<div class="tt-row"><span>Risk / Source</span><b class="mono">${esc(bestZ.risk_level)} / ${esc(bestZ.threat_source)}</b></div>` +
        `<div class="tt-row"><span>Expected Enemies</span><b class="mono">${bestZ.expected_enemies.toFixed(2)}</b></div>` +
        `<div class="tt-row"><span>Ally Vision</span><b>${bestZ.has_ally_vision ? 'Yes' : 'Fog'}</b></div>`;
    }
  }
  if (!html) { tt.style.display = 'none'; return; }
  tt.innerHTML = html;
  tt.style.display = 'block';
  const left = Math.min(window.innerWidth - 315, clientX + 14);
  const top = Math.min(window.innerHeight - 160, clientY + 14);
  tt.style.left = left + 'px';
  tt.style.top = top + 'px';
}

function bindCanvasHover(canvas, side) {
  canvas.addEventListener('mousemove', ev => {
    const r = canvas.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
    const v = Math.max(0, Math.min(1, (ev.clientY - r.top) / r.height));
    state.hoverUv = [u, v];
    state.hoverSide = side;
    renderMaps();
    updateTooltip(ev.clientX, ev.clientY, state.hoverUv, side);
  });
  canvas.addEventListener('mouseleave', () => {
    state.hoverUv = null;
    state.hoverSide = null;
    document.getElementById('tooltip').style.display = 'none';
    renderMaps();
  });
}

function renderAll() {
  renderSidebar();
  const pair = getActiveFrame();
  renderContextRibbon(pair);
  renderMaps();
  renderCandidates(pair);
  renderTables(pair);
}

function bindEvents() {
  document.getElementById('changedOnlyBtn').onclick = () => {
    state.changedOnly = !state.changedOnly;
    renderAll();
  };
  const bindLay = (id, key) => {
    document.getElementById(id).onchange = ev => { state.layers[key] = ev.target.checked; renderMaps(); };
  };
  bindLay('layZones', 'zones');
  bindLay('layEnemies', 'enemies');
  bindLay('layRoute', 'route');
  bindLay('layPro', 'pro');
  bindLay('layDelta', 'delta');

  bindCanvasHover(document.getElementById('cvBefore'), 'before');
  bindCanvasHover(document.getElementById('cvAfter'), 'after');

  window.addEventListener('keydown', ev => {
    if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
      const list = getFilteredFrames();
      if (!list.length) return;
      const idx = list.findIndex(f => f.keyframe_id === state.selectedId);
      const next = ev.key === 'ArrowRight'
        ? (idx + 1) % list.length
        : (idx - 1 + list.length) % list.length;
      state.selectedId = list[next].keyframe_id;
      ev.preventDefault();
      renderAll();
    }
  });
  window.addEventListener('resize', () => renderMaps());
}

initBgImage();
renderTopBar();
bindEvents();
renderAll();
</script>
</body>
</html>
"##;

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_zone(id: TacticalZoneId, danger: f32, level: RiskLevel) -> ZoneVisualState {
        ZoneVisualState {
            zone_id: id,
            zh_name: id.zh_name().to_string(),
            center_uv: [0.5, 0.5],
            radius_uv: 0.08,
            danger_score: danger,
            risk_level: level,
            expected_enemies: danger,
            threat_source: ZoneThreatSource::FogAmbush,
            has_ally_vision: false,
        }
    }

    fn sample_keyframe(
        step1_key: &str,
        gold: u32,
        mid_danger: f32,
        mid_risk: RiskLevel,
    ) -> VisualKeyframe {
        VisualKeyframe {
            keyframe_id: "9162386948_radiant_720".to_string(),
            category: "pre_gank".to_string(),
            match_id: 9162386948,
            ally_side: Side::Radiant,
            clock_secs: 720,
            self_hero_id: 70,
            self_hero_name: "Ursa".to_string(),
            self_role: "Pos1 (SafeCarry)".to_string(),
            self_uv: [0.32, 0.68],
            self_level: 10,
            self_hp_pct: 92,
            smoke_risk: RiskLevel::Safe,
            zones: vec![
                sample_zone(TacticalZoneId::MidRiver, mid_danger, mid_risk),
                sample_zone(TacticalZoneId::RadiantMainJungle, 0.22, RiskLevel::Safe),
                sample_zone(TacticalZoneId::RadiantTriangle, 0.18, RiskLevel::Safe),
                sample_zone(TacticalZoneId::DireMidLane, 0.45, RiskLevel::Caution),
            ],
            enemies: vec![EnemyVisualState {
                hero_id: 14,
                hero_name: "Pudge".to_string(),
                alive: true,
                visible_to_ally: false,
                missing_secs: 14.0,
                true_uv: [0.49, 0.51],
                true_zone: TacticalZoneId::MidRiver,
                last_seen_uv: Some([0.55, 0.45]),
                predicted_uv: [0.50, 0.50],
                predicted_zone: TacticalZoneId::MidRiver,
                predicted_prob: 0.42,
            }],
            plan: Some(PlannedRouteVisual {
                summary_short: "中路兵线 → 大野".to_string(),
                replan_reason: "初始化".to_string(),
                total_expected_gold: gold,
                solve_us: 85.0,
                gbdt_us: 14.0,
                steps: vec![RouteStepVisual {
                    step_index: 1,
                    node_key: step1_key.to_string(),
                    label_zh: "中路兵线".to_string(),
                    kind: FarmStepKind::LaneWave,
                    uv: [0.46, 0.54],
                    waypoints_uv: vec![[0.39, 0.61]],
                    expected_gold: gold as f32,
                    eta_secs: 4.5,
                    clear_secs: 5.0,
                    risk_score: 0.25,
                    via_tp: false,
                    tp_tower_uv: None,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    is_next_minute: false,
                    stack_second: None,
                }],
            }),
            candidates: vec![CandidateBreakdownVisual {
                node_key: step1_key.to_string(),
                label_zh: "中路兵线".to_string(),
                kind: FarmStepKind::LaneWave,
                uv: [0.46, 0.54],
                total_score: 215.0,
                base_gross_surv: 240.0,
                lane_term: 0.98,
                camp_term: 0.0,
                rune_term: 0.0,
                v_delta_c2: 65.0,
                v_raw_c2: 520.0,
                heur_end_pot: 9.0,
                death_cost_p: 18.0,
                tp_and_sustain_cost: 0.0,
                gross_contrib: 205.0,
                role_contrib: 0.0,
                terminal_contrib: 16.5,
                terminal_source: "c2_gbdt".to_string(),
                death_penalty: 15.4,
                tp_sustain_penalty: 0.0,
                travel_secs: 4.5,
                clear_secs: 5.0,
                risk_score: 0.25,
                via_tp: false,
                is_next_minute: false,
                is_chosen: true,
            }],
            pro_future_25s_uv: Some([0.44, 0.56]),
            pro_future_25s_zone: Some(TacticalZoneId::RadiantMidLane),
            ally_died_within_10s: true,
            ally_death_zone: Some(TacticalZoneId::MidRiver),
            ally_death_uv: Some([0.50, 0.50]),
        }
    }

    #[test]
    fn pos_rates_742a_loads_real_core_priors() {
        let rates = load_pos_rates_742a();
        assert!(rates.len() > 100, "expected full 7.42a hero pos_rates map");
        let am = rates.get(&1).expect("Anti-Mage pos rates must exist");
        assert!(am[0] > 0.8, "Anti-Mage should be strongly Pos 1: {am:?}");
        let puck = rates.get(&13).expect("Puck pos rates must exist");
        assert!(puck[1] > 0.8, "Puck should be strongly Pos 2: {puck:?}");
    }

    #[test]
    fn base64_encode_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(&[0x89, 0x50, 0x4E, 0x47]), "iVBORw==");
    }

    #[test]
    fn frame_diff_detects_step1_gold_risk_and_pre_gank_hit() {
        let before = sample_keyframe("camp:5", 310, 0.30, RiskLevel::Safe);
        let after = sample_keyframe("lane:1:720", 395, 0.62, RiskLevel::Danger);

        let diff = compute_frame_diff(&before, &after);
        assert!(diff.step1_changed);
        assert!(diff.route_changed);
        assert_eq!(diff.gold_delta, 85);
        assert!((diff.max_danger_delta - 0.32).abs() < 1e-4);
        assert_eq!(diff.risk_level_flips, 1);
        assert!(!diff.pre_gank_hit_before);
        assert!(diff.pre_gank_hit_after);
        assert!(diff.any_changed);
    }

    #[test]
    fn html_generation_is_self_contained_and_escapes_script_tags() {
        let mut before_kf = sample_keyframe("camp:5", 310, 0.30, RiskLevel::Safe);
        before_kf.plan.as_mut().unwrap().replan_reason = "test </script> tag".to_string();
        let after_kf = sample_keyframe("lane:1:720", 395, 0.62, RiskLevel::Danger);

        let before_snap = VisualSnapshot {
            schema_version: VISUAL_SNAPSHOT_SCHEMA_VERSION,
            patch: TARGET_DOTA_PATCH.to_string(),
            label: "Heuristic-Baseline".to_string(),
            source_fixture: "golden_7.42a.json.gz".to_string(),
            use_value_models: false,
            weights_mode: "baseline_b".to_string(),
            total_frames: 1,
            avg_solve_us: 70.0,
            avg_gbdt_us: 0.0,
            keyframes: vec![before_kf],
        };
        let after_snap = VisualSnapshot {
            schema_version: VISUAL_SNAPSHOT_SCHEMA_VERSION,
            patch: TARGET_DOTA_PATCH.to_string(),
            label: "C2+C3-GBDT".to_string(),
            source_fixture: "golden_7.42a.json.gz".to_string(),
            use_value_models: true,
            weights_mode: "embedded_c3".to_string(),
            total_frames: 1,
            avg_solve_us: 85.0,
            avg_gbdt_us: 14.0,
            keyframes: vec![after_kf],
        };

        let (summary, pairs) = pair_and_diff_snapshots(&before_snap, &after_snap).unwrap();
        assert_eq!(summary.frames_compared, 1);
        assert_eq!(summary.step1_changed_count, 1);
        assert_eq!(summary.route_changed_count, 1);
        assert_eq!(summary.pre_gank_hits_before, 0);
        assert_eq!(summary.pre_gank_hits_after, 1);

        let html = render_visual_diff_html(
            &summary,
            &pairs,
            Some("data:image/png;base64,iVBORw==".to_string()),
        )
        .unwrap();
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("R.O.S.H. Decision"));
        assert!(html.contains("data:image/png;base64,iVBORw=="));
        assert!(html.contains("test <\\/script> tag"));
        assert!(!html.contains("test </script> tag"));
    }
}
