//! Stage C2 + C3 zero-skew `rosh-core` replay feature exporter, LTR candidate exporter,
//! and strictly unseen Pos 1 / Pos 2 pro-replay end-to-end evaluator.
//!
//! Strictly enforces:
//! - Dota 2 `7.42a` (`game_build >= 7045`, `"patch": "7.42a"`),
//! - Zero leakage vs the 10 pinned CI held-out matches (`HELD_OUT_TEST_MATCH_IDS`),
//! - Causal player-perspective fog-of-war reconstruction (identical to `ci_gate.rs` and live desktop),
//! - Shared `rosh_core::farm_value_model::FarmValueTickCache::extract_features()` and
//!   `rosh_core::farm_planner::FarmRoutePlanner` (zero train-serve skew).

use crate::core_replay_eval::{
    assign_team_positions, index_combat_log_sightings, is_enemy_visible_to_ally,
    reconstruct_minimap_and_clock, replay_hero_id,
};
use crate::{load_replay_dataset, ReplayDataset, TickSample};
use rosh_core::enemy_items::EnemyItemStore;
use rosh_core::farm_graph::dist2d;
use rosh_core::farm_planner::FarmRoutePlanner;
use rosh_core::farm_state::{CampStateTracker, CampStatus};
use rosh_core::farm_value_model::{
    FarmValueModels, FarmValueTickCache, PlannerWeights, FARM_VALUE_FEATURE_NAMES,
};
use rosh_core::hero_farm_profile::{FarmRoleStyle, HeroFarmProfile};
use rosh_core::lane_forecast::{LaneSplineSampler, LaneWaveForecaster};
use rosh_core::map_data::{MapGeometry742a, TacticalZoneId};
use rosh_core::tactical_engine::{
    RiskLevel, TacticalEngine, TacticalPriorsCatalog, ZONE_RISK_DANGER_MIN,
};
use rosh_core::types::{
    FallbackHeroNames, Position, SelfLiveHeroState, Side, TacticalHudMode, TARGET_DOTA_PATCH,
};
use rosh_core::vision::TrackedEnemyMotion;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// 10 pinned CI golden held-out matches loaded from `benchmarks/splits_7.42a.json`.
fn held_out_test_match_ids() -> &'static [u64] {
    static IDS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        #[derive(Deserialize)]
        struct SplitsFile {
            patch: String,
            pinned_held_out_match_ids: Vec<u64>,
        }
        let raw = include_str!("../../../benchmarks/splits_7.42a.json");
        let parsed: SplitsFile = serde_json::from_str(raw).expect("parse splits_7.42a.json");
        assert_eq!(
            parsed.patch, TARGET_DOTA_PATCH,
            "splits_7.42a.json patch mismatch"
        );
        assert!(
            !parsed.pinned_held_out_match_ids.is_empty(),
            "empty held-out match list"
        );
        parsed.pinned_held_out_match_ids
    })
}

fn is_heldout(mid: u64) -> bool {
    held_out_test_match_ids().contains(&mid)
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

#[derive(Debug, Clone, Deserialize)]
struct TargetEntry {
    r: u8,
    t: u32,
    h: u32,
    c: i32,
    y60: f32,
    y60l: f32,
    y60n: f32,
    y30: f32,
    tier: i8,
    src: i8,
    w: f32,
    ill: i8,
    rem: f32,
    nz: i16,
    nw15: i32,
    nw20: i32,
}

#[derive(Debug, Deserialize)]
struct TargetsManifest {
    patch: String,
    matches: HashMap<String, Vec<TargetEntry>>,
}

#[derive(Debug, Clone, Deserialize)]
struct RoleEntry {
    team: u32,
    role: String,
    hero_id: u32,
    source_tier: i8,
    match_source_code: i8,
    sample_weight: f32,
    is_illusion_multi: i8,
}

#[derive(Debug, Deserialize)]
struct RolesManifest {
    patch: String,
    matches: HashMap<String, Vec<RoleEntry>>,
}

#[derive(Debug, Deserialize)]
struct SplitRoleInfo {
    train_match_ids: Vec<u64>,
    val_match_ids: Vec<u64>,
    test_match_ids: Vec<u64>,
}

#[derive(Debug, Deserialize)]
struct SplitManifest {
    patch: String,
    roles: HashMap<String, SplitRoleInfo>,
}

fn find_replay_file(dir: &Path, match_id: u64) -> Option<PathBuf> {
    let gz = dir.join(format!("{match_id}.json.gz"));
    if gz.exists() {
        return Some(gz);
    }
    let plain = dir.join(format!("{match_id}.json"));
    if plain.exists() {
        return Some(plain);
    }
    None
}

fn nearest_sample_idx(samples: &[TickSample], target_tick: u32) -> usize {
    let idx = samples
        .partition_point(|s| s.tick < target_tick)
        .min(samples.len().saturating_sub(1));
    if idx > 0
        && target_tick.abs_diff(samples[idx - 1].tick) < target_tick.abs_diff(samples[idx].tick)
    {
        idx - 1
    } else {
        idx
    }
}

type HeroAnchorCurve = Vec<(i32, u32, u32)>;
type HeroAnchorMap = HashMap<(u32, u32), HeroAnchorCurve>;
type HeroTimelineMap = HashMap<(u32, u32), Vec<(i32, [f32; 2], bool, usize)>>;

/// Pre-extracts strictly causal `(clock, last_hits, networth)` anchor curves, ally-visible
/// neutral camp clears `(clock, camp_idx)`, and real creep+neutral gold events per hero.
struct MatchTelemetry {
    /// `(team, hero_id)` -> sorted `(clock_secs, last_hits, networth)`
    anchors: HeroAnchorMap,
    /// `(team, hero_id)` -> sorted `(clock_secs, gold_val)` for `gold_reason in {13, 14}`
    creep_gold: HashMap<(u32, u32), Vec<(i32, u32)>>,
    /// `team` -> sorted `(clock_secs, camp_idx)` when an ally clears a neutral camp
    ally_camp_clears: HashMap<u32, Vec<(i32, usize)>>,
}

fn extract_match_telemetry(ds: &ReplayDataset, geom: &MapGeometry742a) -> MatchTelemetry {
    let mut deaths_by_tick: HashMap<u32, Vec<(u32, u32, u32)>> = HashMap::new();
    for ev in &ds.resource_events {
        if ev.event_type == "DotaCombatlogDeath"
            && ev.attacker_is_hero == Some(true)
            && ev.target_is_hero == Some(false)
        {
            if let (Some(at), Some(lh), Some(nw)) = (ev.attacker_team, ev.last_hits, ev.networth) {
                if at == 2 || at == 3 {
                    deaths_by_tick
                        .entry(ev.tick)
                        .or_default()
                        .push((at, lh, nw));
                }
            }
        }
    }

    let mut anchors: HeroAnchorMap = HashMap::new();
    let mut creep_gold: HashMap<(u32, u32), Vec<(i32, u32)>> = HashMap::new();
    let mut ally_camp_clears: HashMap<u32, Vec<(i32, usize)>> = HashMap::new();

    if ds.samples.is_empty() {
        return MatchTelemetry {
            anchors,
            creep_gold,
            ally_camp_clears,
        };
    }

    for ev in &ds.resource_events {
        if ev.event_type != "DotaCombatlogGold" {
            continue;
        }
        let Some(reason) = ev.gold_reason else {
            continue;
        };
        if reason != 13 && reason != 14 {
            continue;
        }
        let (Some(val), Some(gx), Some(gy)) = (ev.value, ev.location_x, ev.location_y) else {
            continue;
        };
        if val == 0 || val > 400 {
            continue;
        }
        let si = nearest_sample_idx(&ds.samples, ev.tick);
        let f = &ds.samples[si];
        if f.tick.abs_diff(ev.tick) > 90 || f.clock_secs < 0 {
            continue;
        }

        let paired = deaths_by_tick.get(&ev.tick);
        let mut best: Option<(u32, u32, f32)> = None;
        for h in &f.heroes {
            if !h.alive || (h.team != 2 && h.team != 3) {
                continue;
            }
            if let Some(pd) = paired {
                if !pd.iter().any(|&(t, _, _)| t == h.team) {
                    continue;
                }
            }
            let d = dist2d([h.x, h.y], [gx, gy]);
            if best.map(|b| d < b.2).unwrap_or(true) {
                best = Some((h.team, replay_hero_id(&h.hero), d));
            }
        }
        let Some((team, hid, d)) = best else {
            continue;
        };
        if d <= 1250.0 {
            creep_gold
                .entry((team, hid))
                .or_default()
                .push((f.clock_secs, val));
            if reason == 14 {
                // Record camp clear visible to the clearing hero's team
                let near_camp = geom
                    .camps
                    .iter()
                    .enumerate()
                    .map(|(ci, c)| (ci, dist2d([gx, gy], [c.world_x, c.world_y])))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((ci, cd)) = near_camp {
                    if cd <= 750.0 {
                        ally_camp_clears
                            .entry(team)
                            .or_default()
                            .push((f.clock_secs, ci));
                    }
                }
            }
            if let Some(pd) = paired {
                let mut same_team = pd.iter().filter(|&&(t, _, _)| t == team);
                if let (Some(&(_, lh, nw)), None) = (same_team.next(), same_team.next()) {
                    anchors
                        .entry((team, hid))
                        .or_default()
                        .push((f.clock_secs, lh, nw));
                }
            }
        }
    }

    for v in anchors.values_mut() {
        v.sort_by_key(|&(c, _, _)| c);
    }
    for v in creep_gold.values_mut() {
        v.sort_by_key(|&(c, _)| c);
    }
    for v in ally_camp_clears.values_mut() {
        v.sort_by_key(|&(c, _)| c);
    }

    MatchTelemetry {
        anchors,
        creep_gold,
        ally_camp_clears,
    }
}

fn causal_lh_nw_at(anchors: &[(i32, u32, u32)], clock: i32) -> (u32, u32) {
    let idx = anchors.partition_point(|&(c, _, _)| c <= clock);
    if idx == 0 {
        (0, 0)
    } else {
        let (_, lh, nw) = anchors[idx - 1];
        (lh, nw)
    }
}

fn causal_past60_lh(anchors: &[(i32, u32, u32)], clock: i32) -> u32 {
    let (lh_now, _) = causal_lh_nw_at(anchors, clock);
    let (lh_prev, _) = causal_lh_nw_at(anchors, (clock - 60).max(0));
    lh_now.saturating_sub(lh_prev)
}

#[allow(clippy::too_many_arguments)]
fn update_enemy_tracks(
    frame: &TickSample,
    geom: &MapGeometry742a,
    ally_team: u32,
    enemy_team: u32,
    enemy_base: TacticalZoneId,
    dt: f32,
    cl_sightings: &HashSet<(u32, String)>,
    tracked: &mut HashMap<u32, TrackedEnemyMotion>,
    was_enemy_alive: &mut HashMap<u32, bool>,
) {
    for h in &frame.heroes {
        if h.team != enemy_team {
            continue;
        }
        let hid = replay_hero_id(&h.hero);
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
        let vis = is_enemy_visible_to_ally(frame, h, ally_team, cl_sightings);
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
}

fn discover_rosters(
    ds: &ReplayDataset,
    ally_team: u32,
    enemy_team: u32,
) -> Option<(Vec<u32>, Vec<u32>)> {
    for f in &ds.samples {
        if f.heroes.len() >= 10 {
            let mut ally_ids = Vec::with_capacity(5);
            let mut enemy_ids = Vec::with_capacity(5);
            for h in &f.heroes {
                let hid = replay_hero_id(&h.hero);
                if h.team == ally_team && !ally_ids.contains(&hid) {
                    ally_ids.push(hid);
                } else if h.team == enemy_team && !enemy_ids.contains(&hid) {
                    enemy_ids.push(hid);
                }
            }
            if ally_ids.len() >= 5 && enemy_ids.len() >= 5 {
                return Some((ally_ids, enemy_ids));
            }
        }
    }
    None
}

fn make_self_hero_causal(
    hero_id: u32,
    hs: &crate::HeroSample,
    anchors: &[(i32, u32, u32)],
    clock_secs: i32,
) -> SelfLiveHeroState {
    let hp_pct = if hs.max_health > 0 {
        ((hs.health.max(0) as f32 / hs.max_health as f32) * 100.0).round() as u8
    } else {
        90
    };
    let (lh, nw) = causal_lh_nw_at(anchors, clock_secs);
    let mins = (clock_secs.max(0) as f32 / 60.0).max(1.0);
    let gpm = if nw > 0 {
        (nw as f32 / mins).round().clamp(100.0, 2000.0) as u32
    } else {
        0
    };
    SelfLiveHeroState {
        hero_id: Some(hero_id),
        level: hs.level.max(1),
        xpos: hs.x,
        ypos: hs.y,
        has_pos: true,
        alive: hs.alive,
        health_percent: hp_pct,
        mana_percent: 80,
        last_hits: lh,
        gpm,
        tp_ready: true,
        inventory_slugs: Vec::new(),
        ..Default::default()
    }
}

fn run_parallel_matches<T: Send>(
    match_ids: &[u64],
    worker: impl Fn(u64) -> Option<T> + Sync,
) -> Vec<T> {
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let chunk_size = match_ids.len().div_ceil(n_threads).max(1);
    let mut results = Vec::with_capacity(match_ids.len());
    std::thread::scope(|s| {
        let handles: Vec<_> = match_ids
            .chunks(chunk_size)
            .map(|chunk| {
                let w = &worker;
                s.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for &mid in chunk {
                        if let Some(res) = w(mid) {
                            local.push(res);
                        }
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            if let Ok(local) = h.join() {
                results.extend(local);
            }
        }
    });
    results
}

// ============================================================================
// Subcommand 1: `export-farm-experts <audit_dir> <geom_json> <targets_json> <out_csv>`
// ============================================================================

pub fn run_export_farm_experts(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 4 {
        eprintln!(
            "用法: rosh-replay-audit export-farm-experts <replay_v4目录> <map_geometry_7.42a.json> <targets.json> <输出.csv>"
        );
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let audit_dir = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let targets_path = PathBuf::from(&args[2]);
    let out_csv = PathBuf::from(&args[3]);

    let geom = MapGeometry742a::load_from_file(&geom_path)?;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_pos_rates_742a();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];

    let manifest: TargetsManifest = serde_json::from_slice(&fs::read(&targets_path)?)?;
    if manifest.patch != TARGET_DOTA_PATCH {
        return Err(format!(
            "targets manifest 补丁不匹配: 要求 {}, 实际 {}",
            TARGET_DOTA_PATCH, manifest.patch
        )
        .into());
    }

    let mut match_ids: Vec<u64> = manifest
        .matches
        .keys()
        .filter_map(|k| k.parse::<u64>().ok())
        .collect();
    match_ids.sort_unstable();
    for &mid in &match_ids {
        if is_heldout(mid) {
            return Err(
                format!("CRITICAL LEAKAGE: pinned held-out match {mid} in targets!").into(),
            );
        }
    }

    println!(
        "[EXPORT-C2] Zero-skew rosh-core feature export for {} matches ({} threads, patch={})",
        match_ids.len(),
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4),
        TARGET_DOTA_PATCH
    );

    let per_match_lines = run_parallel_matches(&match_ids, |mid| {
        let targets = manifest.matches.get(&mid.to_string())?;
        if targets.is_empty() {
            return None;
        }
        let path = find_replay_file(&audit_dir, mid)?;
        let ds = load_replay_dataset(&path).ok()?;
        if ds.game_build < 7045 {
            return None;
        }
        let tel = extract_match_telemetry(&ds, &geom);
        let hero_names = FallbackHeroNames;

        // Group targets by (team, clock) for O(1) lookup while advancing frames causally
        let mut by_team_clock: HashMap<u32, HashMap<i32, Vec<&TargetEntry>>> = HashMap::new();
        for te in targets {
            by_team_clock
                .entry(te.t)
                .or_default()
                .entry(te.c)
                .or_default()
                .push(te);
        }

        let mut out_lines: Vec<String> = Vec::with_capacity(targets.len());

        for (&ally_team, clock_map) in &by_team_clock {
            let ally_side = if ally_team == 2 {
                Side::Radiant
            } else {
                Side::Dire
            };
            let enemy_team = if ally_team == 2 { 3 } else { 2 };
            let enemy_base = match ally_side.opposite() {
                Side::Radiant => TacticalZoneId::RadiantBase,
                Side::Dire => TacticalZoneId::DireBase,
            };
            let Some((ally_ids, enemy_ids)) = discover_rosters(&ds, ally_team, enemy_team) else {
                continue;
            };
            let ally_roster = assign_team_positions(&ally_ids, &pos_rates);
            let enemy_roster = assign_team_positions(&enemy_ids, &pos_rates);
            let ally_core_ids: HashSet<u32> = ally_roster
                .iter()
                .filter(|(_, p)| matches!(p, Position::Safe | Position::Mid | Position::Off))
                .map(|&(hid, _)| hid)
                .collect();
            let cl_sightings = index_combat_log_sightings(&ds.visibility_events, ally_team);

            let mut engine = TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
            let item_store = EnemyItemStore::new(&priors.key_items);
            let mut camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
            let mut lane_forecaster = LaneWaveForecaster::new(&geom);

            let mut tracked: HashMap<u32, TrackedEnemyMotion> = enemy_roster
                .iter()
                .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
                .collect();
            let mut was_enemy_alive: HashMap<u32, bool> =
                enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
            let clears = tel
                .ally_camp_clears
                .get(&ally_team)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut clear_cursor = 0usize;
            let mut prev_clock: Option<i32> = None;
            let mut seen_clocks: HashSet<i32> = HashSet::new();
            let max_needed_clock = clock_map.keys().copied().max().unwrap_or(0);

            for frame in &ds.samples {
                if frame.paused || frame.clock_secs < 0 {
                    continue;
                }
                if frame.clock_secs > max_needed_clock + 2 {
                    break;
                }
                let dt = prev_clock
                    .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                    .unwrap_or(1.0);
                prev_clock = Some(frame.clock_secs);

                let (mm, map_clock) = reconstruct_minimap_and_clock(
                    frame,
                    &geom,
                    &lane_samplers,
                    ally_team,
                    &ally_core_ids,
                );
                update_enemy_tracks(
                    frame,
                    &geom,
                    ally_team,
                    enemy_team,
                    enemy_base,
                    dt,
                    &cl_sightings,
                    &mut tracked,
                    &mut was_enemy_alive,
                );

                // Keep camp tracker synchronized with causal respawn + ally-visible clears
                let dummy_self = SelfLiveHeroState::default();
                camp_tracker.update(&geom, frame.clock_secs, false, &dummy_self, None);
                while clear_cursor < clears.len() && clears[clear_cursor].0 <= frame.clock_secs {
                    if clears[clear_cursor].0 / 60 == frame.clock_secs / 60 {
                        camp_tracker.set_camp_status(clears[clear_cursor].1, CampStatus::Cleared);
                    }
                    clear_cursor += 1;
                }

                let tower_alive: HashMap<String, bool> = map_clock
                    .building_hp
                    .iter()
                    .map(|(k, &(hp, _))| (k.clone(), hp > 0))
                    .collect();
                lane_forecaster.update(
                    &geom,
                    frame.clock_secs,
                    false,
                    &mm.creep_fronts,
                    &tower_alive,
                    &dummy_self,
                );

                let Some(ents) = clock_map.get(&frame.clock_secs) else {
                    continue;
                };
                if !seen_clocks.insert(frame.clock_secs) {
                    continue;
                }

                // Evaluate TacticalEngine ONCE at this clock for all target heroes on this team
                let snap = engine.evaluate_tick(
                    &geom,
                    &map_clock,
                    &dummy_self,
                    &mm,
                    &tracked,
                    &item_store,
                    &hero_names,
                    TacticalHudMode::Farm,
                    true,
                );
                let mut danger_arr = [0.25f32; TacticalZoneId::COUNT];
                for z in &snap.zones {
                    danger_arr[z.zone_id.index()] = z.danger_score;
                }
                let max_allowed_danger = match snap.smoke_risk {
                    RiskLevel::Critical => 0.44,
                    RiskLevel::Danger => 0.50,
                    _ => ZONE_RISK_DANGER_MIN,
                };
                let waves = lane_forecaster.forecast_farmable_waves(
                    &geom,
                    ally_side,
                    frame.clock_secs,
                    60.0,
                    &tower_alive,
                );

                for te in ents {
                    let Some(hs) = frame
                        .heroes
                        .iter()
                        .find(|h| h.team == ally_team && replay_hero_id(&h.hero) == te.h)
                    else {
                        continue;
                    };
                    if !hs.alive {
                        continue;
                    }
                    let anc = tel
                        .anchors
                        .get(&(ally_team, te.h))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let self_hero = make_self_hero_causal(te.h, hs, anc, frame.clock_secs);
                    let past60_lh = causal_past60_lh(anc, frame.clock_secs);
                    let profile = HeroFarmProfile::build(
                        Some(te.h),
                        &geom,
                        &self_hero,
                        camp_tracker.recent_observations(),
                    );
                    let ally_others: Vec<[f32; 2]> = mm
                        .ally_core_positions
                        .iter()
                        .filter(|&&(hid, _)| hid != te.h)
                        .map(|&(_, w)| w)
                        .collect();
                    let cache = FarmValueTickCache::build(
                        &geom,
                        &lane_samplers,
                        ally_side,
                        frame.clock_secs,
                        &self_hero,
                        &profile,
                        &camp_tracker,
                        &waves,
                        danger_arr,
                        &tower_alive,
                        &ally_others,
                        past60_lh,
                        max_allowed_danger,
                    );
                    let feats = cache.extract_features([hs.x, hs.y], frame.clock_secs, 0, 0);
                    let z_idx = geom.locate_zone(hs.x, hs.y).index();

                    let mut line = String::with_capacity(512);
                    use std::fmt::Write as FmtWrite;
                    let _ = write!(
                        line,
                        "{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{},{},{:.3},{},{:.4},{},{}",
                        mid,
                        te.r,
                        ally_team,
                        te.h,
                        frame.clock_secs,
                        z_idx,
                        te.nz,
                        te.y60,
                        te.y60l,
                        te.y60n,
                        te.y30,
                        te.tier,
                        te.src,
                        te.w,
                        te.ill,
                        te.rem,
                        te.nw15,
                        te.nw20,
                    );
                    for v in feats {
                        let _ = write!(line, ",{v:.6}");
                    }
                    out_lines.push(line);
                }
            }
        }
        Some(out_lines)
    });

    if let Some(parent) = out_csv.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(&out_csv)?);
    let mut header = String::from(
        "match_id,role_code,team,hero_id,clock,zone_idx,next_zone_idx,y60,y60_lane,y60_neut,y30,source_tier,match_source_code,sample_weight,is_illusion_multi,remote_gold_ratio,nw_15m,nw_20m",
    );
    for fn_name in FARM_VALUE_FEATURE_NAMES {
        header.push(',');
        header.push_str(fn_name);
    }
    writeln!(w, "{header}")?;
    let mut total_rows = 0usize;
    for lines in per_match_lines {
        for l in lines {
            writeln!(w, "{l}")?;
            total_rows += 1;
        }
    }
    w.flush()?;
    println!(
        "[EXPORT-C2] Done: {total_rows} zero-skew rows -> {} ({:.1}s)",
        out_csv.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

// ============================================================================
// Subcommand 2: `export-farm-ltr <audit_dir> <geom_json> <roles_json> <split_json> <out_csv>`
// ============================================================================

pub fn run_export_farm_ltr(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 5 {
        eprintln!(
            "用法: rosh-replay-audit export-farm-ltr <replay_v4目录> <map_geometry_7.42a.json> <roles.json> <split.json> <输出.csv>"
        );
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let audit_dir = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let roles_path = PathBuf::from(&args[2]);
    let split_path = PathBuf::from(&args[3]);
    let out_csv = PathBuf::from(&args[4]);

    let geom = MapGeometry742a::load_from_file(&geom_path)?;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_pos_rates_742a();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];

    let roles_manifest: RolesManifest = serde_json::from_slice(&fs::read(&roles_path)?)?;
    let split_manifest: SplitManifest = serde_json::from_slice(&fs::read(&split_path)?)?;
    if roles_manifest.patch != TARGET_DOTA_PATCH || split_manifest.patch != TARGET_DOTA_PATCH {
        return Err("roles 或 split manifest 补丁版本不是 7.42a".into());
    }

    let mut match_set: HashSet<u64> = HashSet::new();
    for info in split_manifest.roles.values() {
        for &m in info
            .train_match_ids
            .iter()
            .chain(info.val_match_ids.iter())
            .chain(info.test_match_ids.iter())
        {
            if is_heldout(m) {
                return Err(format!("CRITICAL LEAKAGE: held-out {m} in split!").into());
            }
            match_set.insert(m);
        }
    }
    let mut match_ids: Vec<u64> = match_set.into_iter().collect();
    match_ids.sort_unstable();

    println!(
        "[EXPORT-LTR] Exporting candidate-ranking queries from {} split matches (strict 7.42a, zero held-out, illusion_multi excluded)",
        match_ids.len()
    );

    let per_match = run_parallel_matches(&match_ids, |mid| {
        let role_entries = roles_manifest.matches.get(&mid.to_string())?;
        let single_roles: Vec<&RoleEntry> = role_entries
            .iter()
            .filter(|re| re.is_illusion_multi == 0 && (re.role == "pos1" || re.role == "pos2"))
            .collect();
        if single_roles.is_empty() {
            return None;
        }
        let path = find_replay_file(&audit_dir, mid)?;
        let ds = load_replay_dataset(&path).ok()?;
        if ds.game_build < 7045 {
            return None;
        }
        let tel = extract_match_telemetry(&ds, &geom);
        let hero_names = FallbackHeroNames;

        // Precompute hero (clock -> (x, y, alive, zone_idx)) timelines for fast +2..+25s destination lookup
        let mut timelines: HeroTimelineMap = HashMap::new();
        for re in &single_roles {
            let mut tl = Vec::with_capacity(ds.samples.len());
            for f in &ds.samples {
                if f.paused || f.clock_secs < 0 {
                    continue;
                }
                if let Some(h) = f
                    .heroes
                    .iter()
                    .find(|x| x.team == re.team && replay_hero_id(&x.hero) == re.hero_id)
                {
                    tl.push((
                        f.clock_secs,
                        [h.x, h.y],
                        h.alive,
                        geom.locate_zone(h.x, h.y).index(),
                    ));
                }
            }
            timelines.insert((re.team, re.hero_id), tl);
        }

        let mut by_team: HashMap<u32, Vec<&RoleEntry>> = HashMap::new();
        for re in single_roles {
            by_team.entry(re.team).or_default().push(re);
        }

        let mut out_lines: Vec<String> = Vec::new();
        let mut q_local = 0u32;

        for (&ally_team, team_roles) in &by_team {
            let ally_side = if ally_team == 2 {
                Side::Radiant
            } else {
                Side::Dire
            };
            let enemy_team = if ally_team == 2 { 3 } else { 2 };
            let enemy_base = match ally_side.opposite() {
                Side::Radiant => TacticalZoneId::RadiantBase,
                Side::Dire => TacticalZoneId::DireBase,
            };
            let Some((ally_ids, enemy_ids)) = discover_rosters(&ds, ally_team, enemy_team) else {
                continue;
            };
            let ally_roster = assign_team_positions(&ally_ids, &pos_rates);
            let enemy_roster = assign_team_positions(&enemy_ids, &pos_rates);
            let ally_core_ids: HashSet<u32> = ally_roster
                .iter()
                .filter(|(_, p)| matches!(p, Position::Safe | Position::Mid | Position::Off))
                .map(|&(hid, _)| hid)
                .collect();
            let cl_sightings = index_combat_log_sightings(&ds.visibility_events, ally_team);

            let mut engine = TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
            let item_store = EnemyItemStore::new(&priors.key_items);
            let mut camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
            let mut lane_forecaster = LaneWaveForecaster::new(&geom);
            let planner = FarmRoutePlanner::new(&geom);
            let mut tracked: HashMap<u32, TrackedEnemyMotion> = enemy_roster
                .iter()
                .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
                .collect();
            let mut was_enemy_alive: HashMap<u32, bool> =
                enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
            let clears = tel
                .ally_camp_clears
                .get(&ally_team)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut clear_cursor = 0usize;
            let mut prev_clock: Option<i32> = None;
            let mut last_q_clock = -999i32;

            for frame in &ds.samples {
                if frame.paused || frame.clock_secs < 0 {
                    continue;
                }
                if frame.clock_secs > 1805 {
                    break;
                }
                let dt = prev_clock
                    .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                    .unwrap_or(1.0);
                prev_clock = Some(frame.clock_secs);

                let (mm, map_clock) = reconstruct_minimap_and_clock(
                    frame,
                    &geom,
                    &lane_samplers,
                    ally_team,
                    &ally_core_ids,
                );
                update_enemy_tracks(
                    frame,
                    &geom,
                    ally_team,
                    enemy_team,
                    enemy_base,
                    dt,
                    &cl_sightings,
                    &mut tracked,
                    &mut was_enemy_alive,
                );

                let dummy_self = SelfLiveHeroState::default();
                camp_tracker.update(&geom, frame.clock_secs, false, &dummy_self, None);
                while clear_cursor < clears.len() && clears[clear_cursor].0 <= frame.clock_secs {
                    if clears[clear_cursor].0 / 60 == frame.clock_secs / 60 {
                        camp_tracker.set_camp_status(clears[clear_cursor].1, CampStatus::Cleared);
                    }
                    clear_cursor += 1;
                }
                let tower_alive: HashMap<String, bool> = map_clock
                    .building_hp
                    .iter()
                    .map(|(k, &(hp, _))| (k.clone(), hp > 0))
                    .collect();
                lane_forecaster.update(
                    &geom,
                    frame.clock_secs,
                    false,
                    &mm.creep_fronts,
                    &tower_alive,
                    &dummy_self,
                );

                // Sample every 5s strictly in effective farming window 6:00..30:00
                if frame.clock_secs < 360 || frame.clock_secs > 1800 {
                    continue;
                }
                if frame.clock_secs - last_q_clock < 5 {
                    continue;
                }
                last_q_clock = frame.clock_secs;

                let snap = engine.evaluate_tick(
                    &geom,
                    &map_clock,
                    &dummy_self,
                    &mm,
                    &tracked,
                    &item_store,
                    &hero_names,
                    TacticalHudMode::Farm,
                    true,
                );
                let waves = lane_forecaster.forecast_farmable_waves(
                    &geom,
                    ally_side,
                    frame.clock_secs,
                    60.0,
                    &tower_alive,
                );

                for re in team_roles {
                    let Some(hs) = frame
                        .heroes
                        .iter()
                        .find(|h| h.team == ally_team && replay_hero_id(&h.hero) == re.hero_id)
                    else {
                        continue;
                    };
                    if !hs.alive {
                        continue;
                    }
                    let hp_frac = if hs.max_health > 0 {
                        hs.health.max(0) as f32 / hs.max_health as f32
                    } else {
                        0.9
                    };
                    if hp_frac < 0.25 {
                        continue;
                    }
                    // Skip teamfight frames (>= 2 alive enemies within 1500u)
                    let en_near = frame
                        .heroes
                        .iter()
                        .filter(|h| h.team == enemy_team && h.alive)
                        .filter(|h| dist2d([h.x, h.y], [hs.x, hs.y]) <= 1500.0)
                        .count();
                    if en_near >= 2 {
                        continue;
                    }

                    // Determine actual next destination within [t+2..t+22s] (and check no death in next 30s)
                    let Some(tl) = timelines.get(&(ally_team, re.hero_id)) else {
                        continue;
                    };
                    let t_lo = tl.partition_point(|&(c, _, _, _)| c <= frame.clock_secs);
                    let mut died_soon = false;
                    let mut dest_camp: Option<usize> = None;
                    let mut dest_zone: Option<usize> = None;
                    let mut dest_pos: Option<[f32; 2]> = None;
                    let mut dest_lane: Option<u8> = None;
                    let mut streak_camp: Option<(usize, usize)> = None;
                    for &(c, pos, alive, zi) in &tl[t_lo..] {
                        if c > frame.clock_secs + 30 {
                            break;
                        }
                        if !alive {
                            died_soon = true;
                            break;
                        }
                        let dt_f = c - frame.clock_secs;
                        if (2..=22).contains(&dt_f) {
                            if dest_camp.is_none() {
                                if let Some((ci, d)) = geom
                                    .camps
                                    .iter()
                                    .enumerate()
                                    .map(|(ci, camp)| {
                                        (ci, dist2d(pos, [camp.world_x, camp.world_y]))
                                    })
                                    .min_by(|a, b| a.1.total_cmp(&b.1))
                                {
                                    if d <= 680.0 && dist2d([hs.x, hs.y], pos) >= 350.0 {
                                        let next_cnt = match streak_camp {
                                            Some((prev_ci, cnt)) if prev_ci == ci => cnt + 1,
                                            _ => 1,
                                        };
                                        streak_camp = Some((ci, next_cnt));
                                        // Require >= 2 frames inside camp (eliminates 1s drive-by bias)
                                        if next_cnt >= 2 {
                                            dest_camp = Some(ci);
                                            dest_zone = Some(zi);
                                            dest_pos = Some(pos);
                                        }
                                    } else {
                                        streak_camp = None;
                                    }
                                }
                            }
                            if (10..=18).contains(&dt_f) && dest_pos.is_none() {
                                dest_zone = Some(zi);
                                dest_pos = Some(pos);
                            }
                        }
                    }
                    if died_soon {
                        continue;
                    }
                    let (Some(dpos), Some(dz)) = (dest_pos, dest_zone) else {
                        continue;
                    };
                    // If no specific camp destination, check nearest lane spline at destination
                    if dest_camp.is_none() {
                        let best_l = (0..3usize)
                            .map(|li| (li as u8, lane_samplers[li].project_world(dpos).1))
                            .min_by(|a, b| a.1.total_cmp(&b.1));
                        if let Some((li, ld)) = best_l {
                            if ld <= 1050.0 {
                                dest_lane = Some(li);
                            }
                        }
                    }

                    let anc = tel
                        .anchors
                        .get(&(ally_team, re.hero_id))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let self_hero = make_self_hero_causal(re.hero_id, hs, anc, frame.clock_secs);
                    let past60_lh = causal_past60_lh(anc, frame.clock_secs);
                    let role_style = if re.role == "pos2" {
                        FarmRoleStyle::MidTempo
                    } else {
                        FarmRoleStyle::SafeCarry
                    };
                    let profile = HeroFarmProfile::build(
                        Some(re.hero_id),
                        &geom,
                        &self_hero,
                        camp_tracker.recent_observations(),
                    )
                    .with_role_style(role_style);
                    let ally_others: Vec<[f32; 2]> = mm
                        .ally_core_positions
                        .iter()
                        .filter(|&&(hid, _)| hid != re.hero_id)
                        .map(|&(_, w)| w)
                        .collect();

                    let cands = planner.export_ltr_candidates(
                        &geom,
                        ally_side,
                        frame.clock_secs,
                        &self_hero,
                        &profile,
                        &camp_tracker,
                        &waves,
                        &snap.zones,
                        snap.smoke_risk,
                        &tower_alive,
                        &ally_others,
                        past60_lh,
                    );
                    if cands.len() < 3 {
                        continue;
                    }

                    // Mark exact positive candidate (unique closest match to actual destination)
                    let mut best_pos_idx: Option<usize> = None;
                    let mut best_pos_dist = f32::MAX;
                    let mut has_zone_pos = false;
                    for (ci, c) in cands.iter().enumerate() {
                        let d_dest = dist2d(c.world_pos, dpos);
                        let exact_match = if let Some(dc) = dest_camp {
                            c.camp_idx == Some(dc)
                        } else if let Some(dl) = dest_lane {
                            c.is_lane_wave && c.wave_lane == Some(dl) && d_dest <= 1800.0
                        } else {
                            c.zone_idx as usize == dz && d_dest <= 1400.0
                        };
                        if exact_match && d_dest < best_pos_dist {
                            best_pos_dist = d_dest;
                            best_pos_idx = Some(ci);
                        }
                        if c.zone_idx as usize == dz {
                            has_zone_pos = true;
                        }
                    }
                    let Some(pos_idx) = best_pos_idx else {
                        continue;
                    };
                    if !has_zone_pos {
                        continue;
                    }

                    // Compute real 30s creep+neutral gold for diagnostics
                    let cg = tel
                        .creep_gold
                        .get(&(ally_team, re.hero_id))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let g0 = cg.partition_point(|&(c, _)| c <= frame.clock_secs);
                    let g1 = cg.partition_point(|&(c, _)| c <= frame.clock_secs + 30);
                    let g30: u32 = cg[g0..g1].iter().map(|&(_, v)| v).sum();

                    let role_code = if re.role == "pos2" { 2u8 } else { 1u8 };
                    let qid = (mid % 100_000_000) * 10000 + (q_local as u64);
                    q_local = q_local.saturating_add(1);

                    use std::fmt::Write as FmtWrite;
                    for (ci, c) in cands.iter().enumerate() {
                        let is_pos_exact = if ci == pos_idx { 1u8 } else { 0u8 };
                        let is_pos_zone = if c.zone_idx as usize == dz { 1u8 } else { 0u8 };
                        let mut line = String::with_capacity(256);
                        let _ = write!(
                            line,
                            "{},{},{},{},{},{},{},{},{:.3},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{},{},{},{},{},{},{},{},{},{},{},{}",
                            qid,
                            mid,
                            role_code,
                            ally_team,
                            re.hero_id,
                            frame.clock_secs,
                            re.source_tier,
                            re.match_source_code,
                            re.sample_weight,
                            is_pos_exact,
                            is_pos_zone,
                            g30,
                            c.base_gross_surv,
                            c.death_cost_p,
                            c.tp_and_sustain_cost,
                            c.lane_term,
                            c.camp_term,
                            c.rune_term,
                            c.v_delta_c2,
                            c.heur_end_pot,
                            c.t_mid_secs,
                            c.end_elapsed_secs,
                            c.travel_secs,
                            c.wait_secs,
                            c.clear_secs,
                            c.p_die,
                            c.risk_score,
                            c.is_lane_wave as u8,
                            c.is_tower_threat as u8,
                            c.is_camp as u8,
                            c.is_ancient as u8,
                            c.is_stack as u8,
                            c.is_rune as u8,
                            c.is_obj as u8,
                            c.via_tp as u8,
                            c.via_twin_gate as u8,
                            c.is_next_minute as u8,
                            c.is_enemy_territory as u8,
                            c.zone_idx,
                        );
                        out_lines.push(line);
                    }
                }
            }
        }
        Some(out_lines)
    });

    if let Some(parent) = out_csv.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(&out_csv)?);
    writeln!(
        w,
        "query_id,match_id,role_code,team,hero_id,clock,source_tier,match_source_code,sample_weight,is_pos_exact,is_pos_zone,actual_30s_gold,base_gross_surv,death_cost_p,tp_and_sustain_cost,lane_term,camp_term,rune_term,v_delta_c2,heur_end_pot,t_mid_secs,end_elapsed_secs,travel_secs,wait_secs,clear_secs,p_die,risk_score,is_lane_wave,is_tower_threat,is_camp,is_ancient,is_stack,is_rune,is_obj,via_tp,via_twin_gate,is_next_minute,is_enemy_territory,zone_idx"
    )?;
    let mut rows = 0usize;
    for lines in per_match {
        for l in lines {
            writeln!(w, "{l}")?;
            rows += 1;
        }
    }
    w.flush()?;
    println!(
        "[EXPORT-LTR] Done: {rows} candidate rows -> {} ({:.1}s)",
        out_csv.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

// ============================================================================
// Subcommand 3: `eval-farm-pro <audit_dir> <geom_json> <roles_json> <split_json> [out_json]`
// ============================================================================

#[derive(Debug, Default, Clone, Serialize)]
struct ModeMetrics {
    matches: usize,
    pro_matches: usize,
    ticks: usize,
    transitions: usize,
    step1_zone_hit_pct: f64,
    top2_zone_hit_pct: f64,
    short_horizon_zone_hit_pct: f64,
    step1_camp_hit_pct: f64,
    short_horizon_camp_hit_pct: f64,
    pro_only_transitions: usize,
    pro_only_step1_zone_pct: f64,
    pro_only_sh_zone_pct: f64,
    gold_windows: usize,
    aligned_windows: usize,
    diverged_windows: usize,
    actual_gpm: f64,
    aligned_gpm: f64,
    diverged_gpm: f64,
    gpm_lift_pct: f64,
    critical_danger_violations: usize,
    replans_per_min: f64,
    avg_gbdt_infer_us: f64,
    avg_solve_us: f64,
    max_total_steps: usize,
    max_imm_steps: usize,
    max_anchor_steps: usize,
}

#[derive(Default)]
struct ModeAccum {
    matches: usize,
    pro_matches: usize,
    ticks: usize,
    transitions: usize,
    step1_z: usize,
    top2_z: usize,
    sh_z: usize,
    step1_c: usize,
    sh_c: usize,
    pro_trans: usize,
    pro_step1_z: usize,
    pro_sh_z: usize,
    gold_w: usize,
    aligned_w: usize,
    diverged_w: usize,
    actual_gpm_sum: f64,
    aligned_gpm_sum: f64,
    diverged_gpm_sum: f64,
    danger_viol: usize,
    replans: usize,
    farm_mins: f64,
    gbdt_us_sum: f64,
    solve_us_sum: f64,
    max_steps: usize,
    max_imm: usize,
    max_anc: usize,
}

impl ModeAccum {
    fn merge(&mut self, o: &Self) {
        self.matches += o.matches;
        self.pro_matches += o.pro_matches;
        self.ticks += o.ticks;
        self.transitions += o.transitions;
        self.step1_z += o.step1_z;
        self.top2_z += o.top2_z;
        self.sh_z += o.sh_z;
        self.step1_c += o.step1_c;
        self.sh_c += o.sh_c;
        self.pro_trans += o.pro_trans;
        self.pro_step1_z += o.pro_step1_z;
        self.pro_sh_z += o.pro_sh_z;
        self.gold_w += o.gold_w;
        self.aligned_w += o.aligned_w;
        self.diverged_w += o.diverged_w;
        self.actual_gpm_sum += o.actual_gpm_sum;
        self.aligned_gpm_sum += o.aligned_gpm_sum;
        self.diverged_gpm_sum += o.diverged_gpm_sum;
        self.danger_viol += o.danger_viol;
        self.replans += o.replans;
        self.farm_mins += o.farm_mins;
        self.gbdt_us_sum += o.gbdt_us_sum;
        self.solve_us_sum += o.solve_us_sum;
        self.max_steps = self.max_steps.max(o.max_steps);
        self.max_imm = self.max_imm.max(o.max_imm);
        self.max_anc = self.max_anc.max(o.max_anc);
    }

    fn finish(&self) -> ModeMetrics {
        let pct = |h: usize, n: usize| {
            if n == 0 {
                0.0
            } else {
                (1000.0 * h as f64 / n as f64).round() / 10.0
            }
        };
        let aligned_gpm = if self.aligned_w > 0 {
            self.aligned_gpm_sum / self.aligned_w as f64
        } else {
            0.0
        };
        let diverged_gpm = if self.diverged_w > 0 {
            self.diverged_gpm_sum / self.diverged_w as f64
        } else {
            0.0
        };
        let lift_pct = if diverged_gpm > 1.0 {
            100.0 * (aligned_gpm - diverged_gpm) / diverged_gpm
        } else {
            0.0
        };
        ModeMetrics {
            matches: self.matches,
            pro_matches: self.pro_matches,
            ticks: self.ticks,
            transitions: self.transitions,
            step1_zone_hit_pct: pct(self.step1_z, self.transitions),
            top2_zone_hit_pct: pct(self.top2_z, self.transitions),
            short_horizon_zone_hit_pct: pct(self.sh_z, self.transitions),
            step1_camp_hit_pct: pct(self.step1_c, self.transitions),
            short_horizon_camp_hit_pct: pct(self.sh_c, self.transitions),
            pro_only_transitions: self.pro_trans,
            pro_only_step1_zone_pct: pct(self.pro_step1_z, self.pro_trans),
            pro_only_sh_zone_pct: pct(self.pro_sh_z, self.pro_trans),
            gold_windows: self.gold_w,
            aligned_windows: self.aligned_w,
            diverged_windows: self.diverged_w,
            actual_gpm: if self.gold_w > 0 {
                (self.actual_gpm_sum / self.gold_w as f64).round()
            } else {
                0.0
            },
            aligned_gpm: aligned_gpm.round(),
            diverged_gpm: diverged_gpm.round(),
            gpm_lift_pct: (lift_pct * 10.0).round() / 10.0,
            critical_danger_violations: self.danger_viol,
            replans_per_min: if self.farm_mins > 0.0 {
                (10.0 * self.replans as f64 / self.farm_mins).round() / 10.0
            } else {
                0.0
            },
            avg_gbdt_infer_us: if self.ticks > 0 {
                (10.0 * self.gbdt_us_sum / self.ticks as f64).round() / 10.0
            } else {
                0.0
            },
            avg_solve_us: if self.ticks > 0 {
                (10.0 * self.solve_us_sum / self.ticks as f64).round() / 10.0
            } else {
                0.0
            },
            max_total_steps: self.max_steps,
            max_imm_steps: self.max_imm,
            max_anchor_steps: self.max_anc,
        }
    }
}

pub fn run_eval_farm_pro(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() < 4 || args.len() > 5 {
        eprintln!(
            "用法: rosh-replay-audit eval-farm-pro <replay_v4目录> <map_geometry_7.42a.json> <roles.json> <split.json> [out.json]"
        );
        std::process::exit(2);
    }
    let audit_dir = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let roles_path = PathBuf::from(&args[2]);
    let split_path = PathBuf::from(&args[3]);
    let out_json = args.get(4).map(PathBuf::from);

    let geom = MapGeometry742a::load_from_file(&geom_path)?;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_pos_rates_742a();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];
    let roles_manifest: RolesManifest = serde_json::from_slice(&fs::read(&roles_path)?)?;
    let split_manifest: SplitManifest = serde_json::from_slice(&fs::read(&split_path)?)?;
    let embedded_w = PlannerWeights::load_embedded()?;
    let _ = FarmValueModels::global(); // warm up OnceLock before timing!

    let c2_only_w = PlannerWeights {
        alpha_c2_pos1: 0.35,
        alpha_c2_pos2: 0.35,
        ..PlannerWeights::baseline_b()
    };
    let modes: [(&str, bool, PlannerWeights); 3] = [
        ("B_Baseline", false, PlannerWeights::baseline_b()),
        ("C2_GBDT_Only", true, c2_only_w),
        ("C2_plus_C3_LTR", true, embedded_w),
    ];

    let mut report_root: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    report_root.insert("patch".into(), serde_json::json!(TARGET_DOTA_PATCH));
    report_root.insert(
        "pinned_heldout_excluded".into(),
        serde_json::json!(held_out_test_match_ids()),
    );
    report_root.insert(
        "embedded_weights".into(),
        serde_json::json!({
            "alpha_c2_pos1": embedded_w.alpha_c2_pos1,
            "alpha_c2_pos2": embedded_w.alpha_c2_pos2,
            "lane_wave_bonus_pos1": embedded_w.lane_wave_bonus_pos1,
            "lane_wave_bonus_pos2": embedded_w.lane_wave_bonus_pos2,
            "camp_gold_mult_pos1": embedded_w.camp_gold_mult_pos1,
            "camp_gold_mult_pos2": embedded_w.camp_gold_mult_pos2,
            "mid_rune_mult": embedded_w.mid_rune_mult,
            "danger_aversion_mult": embedded_w.danger_aversion_mult,
            "time_discount_tau_secs": embedded_w.time_discount_tau_secs,
        }),
    );

    let mut roles_out = serde_json::Map::new();
    for role_name in ["pos1", "pos2"] {
        let sinfo = split_manifest
            .roles
            .get(role_name)
            .ok_or_else(|| format!("split_manifest 缺少 {role_name}"))?;
        let test_ids: Vec<u64> = sinfo.test_match_ids.clone();
        for &m in &test_ids {
            if is_heldout(m) {
                return Err(format!("CRITICAL LEAKAGE: held-out {m} in {role_name} test!").into());
            }
        }
        println!(
            "\n==================== UNSEEN TEST EVAL: {} ({} matches) ====================",
            role_name.to_uppercase(),
            test_ids.len()
        );
        let mut mode_map = serde_json::Map::new();
        for &(m_name, use_c2, weights) in &modes {
            // Single-threaded timing pass for crisp, contention-free latency (`avg_gbdt_infer_us` / `avg_solve_us`)
            let mut total_acc = ModeAccum::default();
            for &mid in &test_ids {
                let Some(role_entries) = roles_manifest.matches.get(&mid.to_string()) else {
                    continue;
                };
                let target_roles: Vec<&RoleEntry> = role_entries
                    .iter()
                    .filter(|r| r.role == role_name && r.is_illusion_multi == 0)
                    .collect();
                if target_roles.is_empty() {
                    continue;
                }
                let Some(path) = find_replay_file(&audit_dir, mid) else {
                    continue;
                };
                let Ok(ds) = load_replay_dataset(&path) else {
                    continue;
                };
                if ds.game_build < 7045 {
                    continue;
                }
                let tel = extract_match_telemetry(&ds, &geom);
                let hero_names = FallbackHeroNames;

                for re in target_roles {
                    let ally_team = re.team;
                    let ally_side = if ally_team == 2 {
                        Side::Radiant
                    } else {
                        Side::Dire
                    };
                    let enemy_team = if ally_team == 2 { 3 } else { 2 };
                    let enemy_base = match ally_side.opposite() {
                        Side::Radiant => TacticalZoneId::RadiantBase,
                        Side::Dire => TacticalZoneId::DireBase,
                    };
                    let Some((ally_ids, enemy_ids)) = discover_rosters(&ds, ally_team, enemy_team)
                    else {
                        continue;
                    };
                    let ally_roster = assign_team_positions(&ally_ids, &pos_rates);
                    let enemy_roster = assign_team_positions(&enemy_ids, &pos_rates);
                    let ally_core_ids: HashSet<u32> = ally_roster
                        .iter()
                        .filter(|(_, p)| {
                            matches!(p, Position::Safe | Position::Mid | Position::Off)
                        })
                        .map(|&(hid, _)| hid)
                        .collect();
                    let cl_sightings = index_combat_log_sightings(&ds.visibility_events, ally_team);

                    // Pre-extract real camp visits & zone timeline for this evaluated hero
                    let mut camp_visits: Vec<(i32, usize, TacticalZoneId)> = Vec::new();
                    let mut zone_timeline: Vec<(i32, TacticalZoneId)> = Vec::new();
                    let mut cur_camp: Option<(usize, i32, usize)> = None;
                    for f in &ds.samples {
                        if f.paused || f.clock_secs < 300 {
                            continue;
                        }
                        let Some(ch) = f.heroes.iter().find(|h| {
                            h.team == ally_team && replay_hero_id(&h.hero) == re.hero_id && h.alive
                        }) else {
                            continue;
                        };
                        zone_timeline.push((f.clock_secs, geom.locate_zone(ch.x, ch.y)));
                        let near = geom
                            .camps
                            .iter()
                            .enumerate()
                            .map(|(ci, c)| (ci, dist2d([ch.x, ch.y], [c.world_x, c.world_y])))
                            .filter(|&(_, d)| d <= 680.0)
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(ci, _)| ci);
                        match (cur_camp, near) {
                            (Some((ci, sc, cnt)), Some(nci)) if ci == nci => {
                                cur_camp = Some((ci, sc, cnt + 1));
                            }
                            (Some((ci, sc, cnt)), other) => {
                                if cnt >= 2 {
                                    camp_visits.push((sc, ci, geom.camps[ci].zone_id));
                                }
                                cur_camp = other.map(|nci| (nci, f.clock_secs, 1));
                            }
                            (None, Some(nci)) => cur_camp = Some((nci, f.clock_secs, 1)),
                            (None, None) => {}
                        }
                    }

                    let mut engine =
                        TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
                    let item_store = EnemyItemStore::new(&priors.key_items);
                    let mut camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
                    let mut lane_forecaster = LaneWaveForecaster::new(&geom);
                    let mut planner = FarmRoutePlanner::new(&geom);
                    planner.set_use_value_models(use_c2);
                    planner.set_weights(weights);
                    let hero_rates = pos_rates.get(&re.hero_id).copied();

                    let mut tracked: HashMap<u32, TrackedEnemyMotion> = enemy_roster
                        .iter()
                        .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
                        .collect();
                    let mut was_enemy_alive: HashMap<u32, bool> =
                        enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
                    let clears = tel
                        .ally_camp_clears
                        .get(&ally_team)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let anc = tel
                        .anchors
                        .get(&(ally_team, re.hero_id))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let cg = tel
                        .creep_gold
                        .get(&(ally_team, re.hero_id))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let mut clear_cursor = 0usize;
                    let mut visit_cursor = 0usize;
                    let mut last_replan = -999i32;
                    let mut last_gold_eval = -999i32;
                    let mut first_clk: Option<i32> = None;
                    let mut last_clk = 360i32;
                    let mut prev_clock: Option<i32> = None;
                    let is_pro = re.match_source_code >= 2;

                    let mut acc = ModeAccum {
                        matches: 1,
                        pro_matches: usize::from(is_pro),
                        ..Default::default()
                    };

                    for frame in &ds.samples {
                        if frame.paused || frame.clock_secs < 0 {
                            continue;
                        }
                        if frame.clock_secs > 1800 {
                            break;
                        }
                        let dt = prev_clock
                            .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                            .unwrap_or(1.0);
                        prev_clock = Some(frame.clock_secs);

                        let (mm, map_clock) = reconstruct_minimap_and_clock(
                            frame,
                            &geom,
                            &lane_samplers,
                            ally_team,
                            &ally_core_ids,
                        );
                        update_enemy_tracks(
                            frame,
                            &geom,
                            ally_team,
                            enemy_team,
                            enemy_base,
                            dt,
                            &cl_sightings,
                            &mut tracked,
                            &mut was_enemy_alive,
                        );
                        let Some(hs) = frame
                            .heroes
                            .iter()
                            .find(|h| h.team == ally_team && replay_hero_id(&h.hero) == re.hero_id)
                        else {
                            continue;
                        };
                        let self_hero =
                            make_self_hero_causal(re.hero_id, hs, anc, frame.clock_secs);

                        // Warm up planner role auto-detection during 0:00..5:59
                        if frame.clock_secs < 360 {
                            planner.update_role_style(
                                &geom,
                                ally_side,
                                frame.clock_secs,
                                [hs.x, hs.y],
                                hero_rates.as_ref(),
                                dt,
                            );
                            continue;
                        }
                        if !hs.alive {
                            continue;
                        }
                        if first_clk.is_none() {
                            first_clk = Some(frame.clock_secs);
                        }
                        last_clk = frame.clock_secs;

                        let snap = engine.evaluate_tick(
                            &geom,
                            &map_clock,
                            &self_hero,
                            &mm,
                            &tracked,
                            &item_store,
                            &hero_names,
                            TacticalHudMode::Farm,
                            true,
                        );
                        let newly_cleared =
                            camp_tracker.update(&geom, frame.clock_secs, false, &self_hero, None);
                        while clear_cursor < clears.len()
                            && clears[clear_cursor].0 <= frame.clock_secs
                        {
                            if clears[clear_cursor].0 / 60 == frame.clock_secs / 60 {
                                camp_tracker
                                    .set_camp_status(clears[clear_cursor].1, CampStatus::Cleared);
                            }
                            clear_cursor += 1;
                        }
                        let tower_alive: HashMap<String, bool> = map_clock
                            .building_hp
                            .iter()
                            .map(|(k, &(hp, _))| (k.clone(), hp > 0))
                            .collect();
                        lane_forecaster.update(
                            &geom,
                            frame.clock_secs,
                            false,
                            &mm.creep_fronts,
                            &tower_alive,
                            &self_hero,
                        );
                        let waves = lane_forecaster.forecast_farmable_waves(
                            &geom,
                            ally_side,
                            frame.clock_secs,
                            60.0,
                            &tower_alive,
                        );
                        let ally_others: Vec<[f32; 2]> = mm
                            .ally_core_positions
                            .iter()
                            .filter(|&&(hid, _)| hid != re.hero_id)
                            .map(|&(_, w)| w)
                            .collect();
                        let profile = HeroFarmProfile::build(
                            Some(re.hero_id),
                            &geom,
                            &self_hero,
                            camp_tracker.recent_observations(),
                        );

                        let t_solve = Instant::now();
                        let plan_opt = planner.update_with_context(
                            &geom,
                            ally_side,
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
                            hero_rates.as_ref(),
                        );
                        acc.solve_us_sum += t_solve.elapsed().as_secs_f64() * 1e6;
                        acc.gbdt_us_sum += planner.last_gbdt_infer_us() as f64;
                        acc.ticks += 1;

                        if let Some(plan) = plan_opt {
                            let imm_cnt = plan.steps.iter().filter(|s| !s.is_next_minute).count();
                            let anc_cnt = plan.steps.iter().filter(|s| s.is_next_minute).count();
                            acc.max_steps = acc.max_steps.max(plan.steps.len());
                            acc.max_imm = acc.max_imm.max(imm_cnt);
                            acc.max_anc = acc.max_anc.max(anc_cnt);
                            if plan.planned_at_clock == frame.clock_secs
                                && !plan.replan_reason.contains("暂无安全新路线")
                            {
                                for st in &plan.steps {
                                    if let Some(zs) = snap.zones.get(st.zone_id.index()) {
                                        if zs.danger_score >= 0.72 {
                                            acc.danger_viol += 1;
                                        }
                                    }
                                }
                            }
                            if plan.planned_at_clock != last_replan {
                                acc.replans += 1;
                                last_replan = plan.planned_at_clock;
                            }

                            while visit_cursor < camp_visits.len()
                                && camp_visits[visit_cursor].0 < frame.clock_secs + 2
                            {
                                visit_cursor += 1;
                            }
                            if let Some(&(next_c, next_ci, next_z)) = camp_visits.get(visit_cursor)
                            {
                                let dt_n = next_c - frame.clock_secs;
                                if (3..=12).contains(&dt_n) && !plan.steps.is_empty() {
                                    let nk = format!("camp:{next_ci}");
                                    let nkm = format!("camp_next:{next_ci}");
                                    acc.transitions += 1;
                                    let s1_z = plan.steps[0].zone_id == next_z;
                                    let t2_z = plan
                                        .steps
                                        .iter()
                                        .filter(|s| !s.is_next_minute)
                                        .take(2)
                                        .any(|s| s.zone_id == next_z);
                                    let sh_z = plan.steps.iter().any(|s| s.zone_id == next_z);
                                    let s1_c = plan.steps[0].node_key == nk
                                        || plan.steps[0].node_key == nkm;
                                    let sh_c = plan
                                        .steps
                                        .iter()
                                        .any(|s| s.node_key == nk || s.node_key == nkm);
                                    if s1_z {
                                        acc.step1_z += 1;
                                    }
                                    if t2_z {
                                        acc.top2_z += 1;
                                    }
                                    if sh_z {
                                        acc.sh_z += 1;
                                    }
                                    if s1_c {
                                        acc.step1_c += 1;
                                    }
                                    if sh_c {
                                        acc.sh_c += 1;
                                    }
                                    if is_pro {
                                        acc.pro_trans += 1;
                                        if s1_z {
                                            acc.pro_step1_z += 1;
                                        }
                                        if sh_z {
                                            acc.pro_sh_z += 1;
                                        }
                                    }
                                    visit_cursor += 1;
                                }
                            }

                            if !cg.is_empty()
                                && !plan.steps.is_empty()
                                && frame.clock_secs <= 1740
                                && frame.clock_secs - last_gold_eval >= 10
                            {
                                last_gold_eval = frame.clock_secs;
                                let ts = frame.clock_secs;
                                let te_c = ts + 30;
                                let g0 = cg.partition_point(|&(c, _)| c < ts);
                                let g1 = cg.partition_point(|&(c, _)| c <= te_c);
                                let actual_30s: u32 = cg[g0..g1].iter().map(|&(_, v)| v).sum();
                                let gpm = (actual_30s as f64) * 2.0;
                                let z0 = zone_timeline.partition_point(|&(c, _)| c < ts + 2);
                                let z1 = zone_timeline.partition_point(|&(c, _)| c <= ts + 16);
                                let followed = zone_timeline[z0..z1]
                                    .iter()
                                    .any(|&(_, z)| plan.steps.iter().any(|s| s.zone_id == z));
                                acc.gold_w += 1;
                                acc.actual_gpm_sum += gpm;
                                if followed {
                                    acc.aligned_w += 1;
                                    acc.aligned_gpm_sum += gpm;
                                } else {
                                    acc.diverged_w += 1;
                                    acc.diverged_gpm_sum += gpm;
                                }
                            }
                        }
                    }
                    if let Some(fc) = first_clk {
                        acc.farm_mins += ((last_clk - fc).max(60) as f64) / 60.0;
                    }
                    total_acc.merge(&acc);
                }
            }
            let m = total_acc.finish();
            println!(
                "  {m_name:<15} | n={:3} trans (pro={:3}) | Top-1={:4.1}% Top-2={:4.1}% SH={:4.1}% (Pro S1={:4.1}% SH={:4.1}%) | Camp S1={:4.1}% SH={:4.1}% | GPM aligned={:.0} vs div={:.0} ({:+.1}%) | viol={} | gbdt={:.1}us solve={:.1}us",
                m.transitions,
                m.pro_only_transitions,
                m.step1_zone_hit_pct,
                m.top2_zone_hit_pct,
                m.short_horizon_zone_hit_pct,
                m.pro_only_step1_zone_pct,
                m.pro_only_sh_zone_pct,
                m.step1_camp_hit_pct,
                m.short_horizon_camp_hit_pct,
                m.aligned_gpm,
                m.diverged_gpm,
                m.gpm_lift_pct,
                m.critical_danger_violations,
                m.avg_gbdt_infer_us,
                m.avg_solve_us,
            );
            mode_map.insert(m_name.to_string(), serde_json::to_value(m)?);
        }
        roles_out.insert(role_name.to_string(), serde_json::Value::Object(mode_map));
    }

    report_root.insert("roles".into(), serde_json::Value::Object(roles_out));
    if let Some(p) = out_json {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(&p, serde_json::to_vec_pretty(&report_root)?)?;
        println!("\n[EVAL-FARM-PRO] Saved report -> {}", p.display());
    }
    Ok(())
}

/// Strictly Val-only (`val_match_ids`, zero Test & zero held-out touch!) end-to-end 65s TD-OPTW
/// weight sweep for selecting clean, non-overfit physical parameters (`tau`, `alpha_c2`, `camp_mult`, `lane_bonus`).
pub fn run_sweep_farm_val(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 4 {
        eprintln!(
            "用法: rosh-replay-audit sweep-farm-val <replay_v4目录> <map_geometry_7.42a.json> <roles.json> <split.json>"
        );
        std::process::exit(2);
    }
    let audit_dir = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let roles_path = PathBuf::from(&args[2]);
    let split_path = PathBuf::from(&args[3]);

    let geom = MapGeometry742a::load_from_file(&geom_path)?;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_pos_rates_742a();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];
    let roles_manifest: RolesManifest = serde_json::from_slice(&fs::read(&roles_path)?)?;
    let split_manifest: SplitManifest = serde_json::from_slice(&fs::read(&split_path)?)?;
    let _ = FarmValueModels::global();

    let configs: Vec<(&str, bool, PlannerWeights)> = vec![
        ("B_tau45_heur", false, PlannerWeights::baseline_b()),
        (
            "tau45_a0.25",
            true,
            PlannerWeights {
                alpha_c2_pos1: 0.25,
                alpha_c2_pos2: 0.25,
                time_discount_tau_secs: 45.0,
                ..PlannerWeights::baseline_b()
            },
        ),
        (
            "tau45_a0.45",
            true,
            PlannerWeights {
                alpha_c2_pos1: 0.45,
                alpha_c2_pos2: 0.45,
                time_discount_tau_secs: 45.0,
                ..PlannerWeights::baseline_b()
            },
        ),
        (
            "tau38_a0.25",
            true,
            PlannerWeights {
                alpha_c2_pos1: 0.25,
                alpha_c2_pos2: 0.25,
                time_discount_tau_secs: 38.0,
                ..PlannerWeights::baseline_b()
            },
        ),
        (
            "tau38_a0.45",
            true,
            PlannerWeights {
                alpha_c2_pos1: 0.45,
                alpha_c2_pos2: 0.45,
                time_discount_tau_secs: 38.0,
                ..PlannerWeights::baseline_b()
            },
        ),
        (
            "tau34_a0.30",
            true,
            PlannerWeights {
                alpha_c2_pos1: 0.30,
                alpha_c2_pos2: 0.30,
                time_discount_tau_secs: 34.0,
                ..PlannerWeights::baseline_b()
            },
        ),
        (
            "tau32_a0.30",
            true,
            PlannerWeights {
                alpha_c2_pos1: 0.30,
                alpha_c2_pos2: 0.30,
                time_discount_tau_secs: 32.0,
                ..PlannerWeights::baseline_b()
            },
        ),
        (
            "tau45_a0.35_c1.05",
            true,
            PlannerWeights {
                alpha_c2_pos1: 0.35,
                alpha_c2_pos2: 0.35,
                camp_gold_mult_pos1: 1.05,
                camp_gold_mult_pos2: 1.05,
                time_discount_tau_secs: 45.0,
                ..PlannerWeights::baseline_b()
            },
        ),
    ];

    for role_name in ["pos1", "pos2"] {
        let sinfo = split_manifest.roles.get(role_name).unwrap();
        let val_ids: Vec<u64> = sinfo.val_match_ids.clone();
        for &m in &val_ids {
            if is_heldout(m) {
                return Err(format!("CRITICAL LEAKAGE: held-out {m} in val!").into());
            }
        }
        println!(
            "\n==================== VAL-ONLY SWEEP: {} ({} matches) ====================",
            role_name.to_uppercase(),
            val_ids.len()
        );
        for &(cname, use_c2, weights) in &configs {
            let locals = run_parallel_matches(&val_ids, |mid| {
                let role_entries = roles_manifest.matches.get(&mid.to_string())?;
                let target_roles: Vec<&RoleEntry> = role_entries
                    .iter()
                    .filter(|r| r.role == role_name && r.is_illusion_multi == 0)
                    .collect();
                if target_roles.is_empty() {
                    return None;
                }
                let path = find_replay_file(&audit_dir, mid)?;
                let ds = load_replay_dataset(&path).ok()?;
                if ds.game_build < 7045 {
                    return None;
                }
                let tel = extract_match_telemetry(&ds, &geom);
                let hero_names = FallbackHeroNames;
                let mut acc = ModeAccum::default();

                for re in target_roles {
                    let ally_team = re.team;
                    let ally_side = if ally_team == 2 {
                        Side::Radiant
                    } else {
                        Side::Dire
                    };
                    let enemy_team = if ally_team == 2 { 3 } else { 2 };
                    let enemy_base = match ally_side.opposite() {
                        Side::Radiant => TacticalZoneId::RadiantBase,
                        Side::Dire => TacticalZoneId::DireBase,
                    };
                    let Some((ally_ids, enemy_ids)) = discover_rosters(&ds, ally_team, enemy_team)
                    else {
                        continue;
                    };
                    let ally_roster = assign_team_positions(&ally_ids, &pos_rates);
                    let enemy_roster = assign_team_positions(&enemy_ids, &pos_rates);
                    let ally_core_ids: HashSet<u32> = ally_roster
                        .iter()
                        .filter(|(_, p)| {
                            matches!(p, Position::Safe | Position::Mid | Position::Off)
                        })
                        .map(|&(hid, _)| hid)
                        .collect();
                    let cl_sightings = index_combat_log_sightings(&ds.visibility_events, ally_team);
                    let mut camp_visits: Vec<(i32, usize, TacticalZoneId)> = Vec::new();
                    let mut zone_timeline: Vec<(i32, TacticalZoneId)> = Vec::new();
                    let mut cur_camp: Option<(usize, i32, usize)> = None;
                    for f in &ds.samples {
                        if f.paused || f.clock_secs < 300 {
                            continue;
                        }
                        let Some(ch) = f.heroes.iter().find(|h| {
                            h.team == ally_team && replay_hero_id(&h.hero) == re.hero_id && h.alive
                        }) else {
                            continue;
                        };
                        zone_timeline.push((f.clock_secs, geom.locate_zone(ch.x, ch.y)));
                        let near = geom
                            .camps
                            .iter()
                            .enumerate()
                            .map(|(ci, c)| (ci, dist2d([ch.x, ch.y], [c.world_x, c.world_y])))
                            .filter(|&(_, d)| d <= 680.0)
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(ci, _)| ci);
                        match (cur_camp, near) {
                            (Some((ci, sc, cnt)), Some(nci)) if ci == nci => {
                                cur_camp = Some((ci, sc, cnt + 1))
                            }
                            (Some((ci, sc, cnt)), other) => {
                                if cnt >= 2 {
                                    camp_visits.push((sc, ci, geom.camps[ci].zone_id));
                                }
                                cur_camp = other.map(|nci| (nci, f.clock_secs, 1));
                            }
                            (None, Some(nci)) => cur_camp = Some((nci, f.clock_secs, 1)),
                            (None, None) => {}
                        }
                    }
                    let mut engine =
                        TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
                    let item_store = EnemyItemStore::new(&priors.key_items);
                    let mut camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
                    let mut lane_forecaster = LaneWaveForecaster::new(&geom);
                    let mut planner = FarmRoutePlanner::new(&geom);
                    planner.set_use_value_models(use_c2);
                    planner.set_weights(weights);
                    let hero_rates = pos_rates.get(&re.hero_id).copied();
                    let mut tracked: HashMap<u32, TrackedEnemyMotion> = enemy_roster
                        .iter()
                        .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
                        .collect();
                    let mut was_enemy_alive: HashMap<u32, bool> =
                        enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
                    let clears = tel
                        .ally_camp_clears
                        .get(&ally_team)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let anc = tel
                        .anchors
                        .get(&(ally_team, re.hero_id))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let cg = tel
                        .creep_gold
                        .get(&(ally_team, re.hero_id))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let mut clear_cursor = 0usize;
                    let mut visit_cursor = 0usize;
                    let mut last_gold_eval = -999i32;
                    let mut prev_clock: Option<i32> = None;

                    for frame in &ds.samples {
                        if frame.paused || frame.clock_secs < 0 {
                            continue;
                        }
                        if frame.clock_secs > 1800 {
                            break;
                        }
                        let dt = prev_clock
                            .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                            .unwrap_or(1.0);
                        prev_clock = Some(frame.clock_secs);
                        let (mm, map_clock) = reconstruct_minimap_and_clock(
                            frame,
                            &geom,
                            &lane_samplers,
                            ally_team,
                            &ally_core_ids,
                        );
                        update_enemy_tracks(
                            frame,
                            &geom,
                            ally_team,
                            enemy_team,
                            enemy_base,
                            dt,
                            &cl_sightings,
                            &mut tracked,
                            &mut was_enemy_alive,
                        );
                        let Some(hs) = frame
                            .heroes
                            .iter()
                            .find(|h| h.team == ally_team && replay_hero_id(&h.hero) == re.hero_id)
                        else {
                            continue;
                        };
                        let self_hero =
                            make_self_hero_causal(re.hero_id, hs, anc, frame.clock_secs);
                        if frame.clock_secs < 360 {
                            planner.update_role_style(
                                &geom,
                                ally_side,
                                frame.clock_secs,
                                [hs.x, hs.y],
                                hero_rates.as_ref(),
                                dt,
                            );
                            continue;
                        }
                        if !hs.alive {
                            continue;
                        }
                        let snap = engine.evaluate_tick(
                            &geom,
                            &map_clock,
                            &self_hero,
                            &mm,
                            &tracked,
                            &item_store,
                            &hero_names,
                            TacticalHudMode::Farm,
                            true,
                        );
                        let newly_cleared =
                            camp_tracker.update(&geom, frame.clock_secs, false, &self_hero, None);
                        while clear_cursor < clears.len()
                            && clears[clear_cursor].0 <= frame.clock_secs
                        {
                            if clears[clear_cursor].0 / 60 == frame.clock_secs / 60 {
                                camp_tracker
                                    .set_camp_status(clears[clear_cursor].1, CampStatus::Cleared);
                            }
                            clear_cursor += 1;
                        }
                        let tower_alive: HashMap<String, bool> = map_clock
                            .building_hp
                            .iter()
                            .map(|(k, &(hp, _))| (k.clone(), hp > 0))
                            .collect();
                        lane_forecaster.update(
                            &geom,
                            frame.clock_secs,
                            false,
                            &mm.creep_fronts,
                            &tower_alive,
                            &self_hero,
                        );
                        let waves = lane_forecaster.forecast_farmable_waves(
                            &geom,
                            ally_side,
                            frame.clock_secs,
                            60.0,
                            &tower_alive,
                        );
                        let ally_others: Vec<[f32; 2]> = mm
                            .ally_core_positions
                            .iter()
                            .filter(|&&(hid, _)| hid != re.hero_id)
                            .map(|&(_, w)| w)
                            .collect();
                        let profile = HeroFarmProfile::build(
                            Some(re.hero_id),
                            &geom,
                            &self_hero,
                            camp_tracker.recent_observations(),
                        );
                        let Some(plan) = planner.update_with_context(
                            &geom,
                            ally_side,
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
                            hero_rates.as_ref(),
                        ) else {
                            continue;
                        };
                        acc.ticks += 1;
                        if plan.planned_at_clock == frame.clock_secs
                            && !plan.replan_reason.contains("暂无安全新路线")
                        {
                            for st in &plan.steps {
                                if snap
                                    .zones
                                    .get(st.zone_id.index())
                                    .is_some_and(|zs| zs.danger_score >= 0.72)
                                {
                                    acc.danger_viol += 1;
                                }
                            }
                        }
                        while visit_cursor < camp_visits.len()
                            && camp_visits[visit_cursor].0 < frame.clock_secs + 2
                        {
                            visit_cursor += 1;
                        }
                        if let Some(&(next_c, next_ci, next_z)) = camp_visits.get(visit_cursor) {
                            if (3..=12).contains(&(next_c - frame.clock_secs))
                                && !plan.steps.is_empty()
                            {
                                let nk = format!("camp:{next_ci}");
                                let nkm = format!("camp_next:{next_ci}");
                                acc.transitions += 1;
                                if plan.steps[0].zone_id == next_z {
                                    acc.step1_z += 1;
                                }
                                if plan
                                    .steps
                                    .iter()
                                    .filter(|s| !s.is_next_minute)
                                    .take(2)
                                    .any(|s| s.zone_id == next_z)
                                {
                                    acc.top2_z += 1;
                                }
                                if plan.steps.iter().any(|s| s.zone_id == next_z) {
                                    acc.sh_z += 1;
                                }
                                if plan.steps[0].node_key == nk || plan.steps[0].node_key == nkm {
                                    acc.step1_c += 1;
                                }
                                if plan
                                    .steps
                                    .iter()
                                    .any(|s| s.node_key == nk || s.node_key == nkm)
                                {
                                    acc.sh_c += 1;
                                }
                                visit_cursor += 1;
                            }
                        }
                        if !cg.is_empty()
                            && !plan.steps.is_empty()
                            && frame.clock_secs <= 1740
                            && frame.clock_secs - last_gold_eval >= 10
                        {
                            last_gold_eval = frame.clock_secs;
                            let ts = frame.clock_secs;
                            let g0 = cg.partition_point(|&(c, _)| c < ts);
                            let g1 = cg.partition_point(|&(c, _)| c <= ts + 30);
                            let gpm =
                                (cg[g0..g1].iter().map(|&(_, v)| v).sum::<u32>() as f64) * 2.0;
                            let z0 = zone_timeline.partition_point(|&(c, _)| c < ts + 2);
                            let z1 = zone_timeline.partition_point(|&(c, _)| c <= ts + 16);
                            let followed = zone_timeline[z0..z1]
                                .iter()
                                .any(|&(_, z)| plan.steps.iter().any(|s| s.zone_id == z));
                            acc.gold_w += 1;
                            if followed {
                                acc.aligned_w += 1;
                                acc.aligned_gpm_sum += gpm;
                            } else {
                                acc.diverged_w += 1;
                                acc.diverged_gpm_sum += gpm;
                            }
                        }
                    }
                }
                Some(acc)
            });
            let mut tot = ModeAccum::default();
            for l in locals {
                tot.merge(&l);
            }
            let m = tot.finish();
            println!(
                "  {cname:<22} | n={:4} | T1={:4.1}% T2={:4.1}% SH={:4.1}% | Camp S1={:4.1}% SH={:4.1}% | GPM al={:.0} dv={:.0} ({:+.1}%) | viol={}",
                m.transitions, m.step1_zone_hit_pct, m.top2_zone_hit_pct, m.short_horizon_zone_hit_pct,
                m.step1_camp_hit_pct, m.short_horizon_camp_hit_pct, m.aligned_gpm, m.diverged_gpm, m.gpm_lift_pct, m.critical_danger_violations
            );
        }
    }
    Ok(())
}
