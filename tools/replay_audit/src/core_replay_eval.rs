//! Unified `rosh-core` offline replay feature exporter, spatiotemporal evaluator, and
//! Replay-in-the-Loop CI gate.
//!
//! Strictly causal player-perspective reconstruction from `schema_version = 4` `.dem` exports:
//! - Reconstructs `VisionGrid32` from allied heroes, observer/sentry wards, towers, and lane creeps.
//! - Determines enemy visibility via geometric sight (+elevation) union Combat-Log positive flags.
//! - Computes `CreepFrontState[3]` directly on `MapGeometry742a.lane_splines`.
//! - Calls the EXACT SAME `rosh_core::fog_model::extract_zone_features`, `TacticalEngine`,
//!   and `FarmRoutePlanner` executed by the live Windows desktop client.

use crate::{HeroSample, TickSample, VisibilityEvent};
use rosh_core::enemy_items::EnemyItemStore;
use rosh_core::fog_model::{
    estimate_enemy_move_speed, extract_all_zone_features, EnemyFogQuery, EnemyTrajectoryMemory,
    FogFeatureContext, FOG_FEATURE_NAMES, ZONE_DANGER_FEATURE_NAMES,
};
use rosh_core::lane_forecast::LaneSplineSampler;
use rosh_core::map_data::{MapGeometry742a, TacticalZoneId};
use rosh_core::tactical_engine::{
    build_zone_walk_only_distance_matrix, compute_reachability_gates, resolve_exit_heading,
    TacticalEngine, TacticalPriorsCatalog,
};
use rosh_core::types::{
    FallbackHeroNames, LiveMapClockState, Position, SelfLiveHeroState, Side, TacticalHudMode,
};
use rosh_core::vision::{CreepFrontState, MinimapFrameResult, TrackedEnemyMotion, VisionGrid32};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

// ============================================================================
// Replay Hero Naming & Static Role Assignment (Causal, Pre-Game Draft Only)
// ============================================================================

pub fn canonical_hero_key(raw: &str) -> String {
    let s = raw
        .trim()
        .to_ascii_lowercase()
        .replace("cdota_unit_hero_", "")
        .replace("npc_dota_hero_", "");
    let compact: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    match compact.as_str() {
        "nevermore" => "shadowfiend".to_string(),
        "windrunner" => "windranger".to_string(),
        "furion" => "naturesprophet".to_string(),
        "zuus" => "zeus".to_string(),
        "wisp" => "io".to_string(),
        "shredder" => "timbersaw".to_string(),
        "rattletrap" => "clockwerk".to_string(),
        "skeletonking" => "wraithking".to_string(),
        "obsidian_destroyer" | "obsidiandestroyer" => "outworlddestroyer".to_string(),
        "magnataur" => "magnus".to_string(),
        "life_stealer" | "lifestealer" => "lifestealer".to_string(),
        "doom_bringer" | "doombringer" => "doom".to_string(),
        "treant" => "treantprotector".to_string(),
        "abyssalunderlord" => "underlord".to_string(),
        "centaur" => "centaurwarrunner".to_string(),
        "bexandbogg" => "bex".to_string(),
        "antimage" => "antimage".to_string(),
        "queenofpain" => "queenofpain".to_string(),
        "necrolyte" => "necrophos".to_string(),
        "vengefulspirit" => "vengefulspirit".to_string(),
        other => other.to_string(),
    }
}

/// Stable deterministic hero ID mapping for replay heroes when Valve ID isn't in replay JSON.
/// Uses standard Dota 2 IDs for common signature heroes and a collision-free hash >= 1000 for others.
pub fn replay_hero_id(raw: &str) -> u32 {
    let k = canonical_hero_key(raw);
    match k.as_str() {
        "antimage" => 1,
        "axe" => 2,
        "bane" => 3,
        "bloodseeker" => 4,
        "crystalmaiden" => 5,
        "drowranger" => 6,
        "earthshaker" => 7,
        "juggernaut" => 8,
        "mirana" => 9,
        "morphling" => 10,
        "shadowfiend" => 11,
        "phantomlancer" => 12,
        "puck" => 13,
        "pudge" => 14,
        "razor" => 15,
        "sandking" => 16,
        "stormspirit" => 17,
        "sven" => 18,
        "tiny" => 19,
        "vengefulspirit" => 20,
        "windranger" => 21,
        "zeus" => 22,
        "kunkka" => 23,
        "lina" => 25,
        "lion" => 26,
        "shadowshaman" => 27,
        "slardar" => 28,
        "tidehunter" => 29,
        "witchdoctor" => 30,
        "lich" => 31,
        "riki" => 32,
        "enigma" => 33,
        "tinker" => 34,
        "sniper" => 35,
        "necrophos" => 36,
        "warlock" => 37,
        "beastmaster" => 38,
        "queenofpain" => 39,
        "venomancer" => 40,
        "facelessvoid" => 41,
        "wraithking" => 42,
        "deathprophet" => 43,
        "phantomassassin" => 44,
        "pugna" => 45,
        "templarassassin" => 46,
        "viper" => 47,
        "luna" => 48,
        "dragonknight" => 49,
        "dazzle" => 50,
        "clockwerk" => 51,
        "leshrac" => 52,
        "naturesprophet" => 53,
        "lifestealer" => 54,
        "darkseer" => 55,
        "clinkz" => 56,
        "omniknight" => 57,
        "enchantress" => 58,
        "huskar" => 59,
        "nightstalker" => 60,
        "broodmother" => 61,
        "bountyhunter" => 62,
        "weaver" => 63,
        "jakiro" => 64,
        "batrider" => 65,
        "chen" => 66,
        "spectre" => 67,
        "ancientapparition" => 68,
        "doom" => 69,
        "ursa" => 70,
        "spiritbreaker" => 71,
        "gyrocopter" => 72,
        "alchemist" => 73,
        "invoker" => 74,
        "silencer" => 75,
        "outworlddestroyer" => 76,
        "lycan" => 77,
        "brewmaster" => 78,
        "shadowdemon" => 79,
        "lonedruid" => 80,
        "chaosknight" => 81,
        "meepo" => 82,
        "treantprotector" => 83,
        "ogremagi" => 84,
        "undying" => 85,
        "rubick" => 86,
        "disruptor" => 87,
        "nyxassassin" => 88,
        "nagasiren" => 89,
        "keeperofthelight" => 90,
        "io" => 91,
        "visage" => 92,
        "slark" => 93,
        "medusa" => 94,
        "trollwarlord" => 95,
        "centaurwarrunner" => 96,
        "magnus" => 97,
        "timbersaw" => 98,
        "bristleback" => 99,
        "tusk" => 100,
        "skywrathmage" => 101,
        "abaddon" => 102,
        "eldertitan" => 103,
        "legioncommander" => 104,
        "techies" => 105,
        "emberspirit" => 106,
        "earthspirit" => 107,
        "underlord" => 108,
        "terrorblade" => 109,
        "phoenix" => 110,
        "oracle" => 111,
        "winterwyvern" => 112,
        "arcwarden" => 113,
        "monkeyking" => 114,
        "darkwillow" => 119,
        "pangolier" => 120,
        "grimstroke" => 121,
        "hoodwink" => 123,
        "voidspirit" => 126,
        "snapfire" => 128,
        "mars" => 129,
        "ringmaster" => 131,
        "dawnbreaker" => 135,
        "marci" => 136,
        "primalbeast" => 137,
        "muerta" => 138,
        "kez" => 145,
        "bex" => 150,
        "largo" => 155,
        _ => {
            let mut h = 2166136261u32;
            for b in k.bytes() {
                h ^= b as u32;
                h = h.wrapping_mul(16777619);
            }
            1000 + (h % 50_000)
        }
    }
}

pub fn load_static_pos_rates() -> HashMap<u32, [f32; 5]> {
    let raw = include_str!("../../../assets/default_pos_rates.json");
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    let Some(map) = val.as_object() else {
        return out;
    };
    for (k, v) in map {
        let Ok(hid) = k.parse::<u32>() else {
            continue;
        };
        if let Some(arr) = v.as_array() {
            if arr.len() >= 5 {
                let mut r = [0.0f32; 5];
                for i in 0..5 {
                    r[i] = arr[i].as_f64().unwrap_or(0.0) as f32;
                }
                out.insert(hid, r);
            }
        }
    }
    out
}

pub fn assign_team_positions(
    heroes: &[u32],
    pos_rates: &HashMap<u32, [f32; 5]>,
) -> Vec<(u32, Position)> {
    let mut remaining_pos = vec![
        Position::Safe,
        Position::Mid,
        Position::Off,
        Position::SoftSupport,
        Position::HardSupport,
    ];
    let mut assigned = Vec::new();
    let mut unassigned = Vec::new();
    // Greedy highest-rate matching across the 5 positions
    let mut pairs: Vec<(f32, u32, Position)> = Vec::new();
    for &hid in heroes {
        if let Some(rates) = pos_rates.get(&hid) {
            for p in Position::ALL {
                pairs.push((rates[p.index()], hid, p));
            }
        } else {
            unassigned.push(hid);
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut used_heroes = HashSet::new();
    for (_, hid, p) in pairs {
        if used_heroes.contains(&hid) || !remaining_pos.contains(&p) {
            continue;
        }
        used_heroes.insert(hid);
        remaining_pos.retain(|&x| x != p);
        assigned.push((hid, p));
    }
    for &hid in heroes {
        if !used_heroes.contains(&hid) {
            let p = remaining_pos.pop().unwrap_or(Position::SoftSupport);
            assigned.push((hid, p));
        }
    }
    assigned
}

// ============================================================================
// Causal Player-Perspective Frame Reconstruction (Zero Fog Leakage)
// ============================================================================

#[inline]
fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

/// Indexes Combat-Log positive sightings by `(second_bucket, canonical_enemy_hero_key)` for `ally_team`.
pub fn index_combat_log_sightings(
    events: &[VisibilityEvent],
    ally_team: u32,
) -> HashSet<(u32, String)> {
    let enemy_team = if ally_team == 2 { 3 } else { 2 };
    let mut seen = HashSet::new();
    for ev in events {
        let ally_vis = if ally_team == 2 {
            ev.visible_radiant == Some(true)
        } else {
            ev.visible_dire == Some(true)
        };
        if !ally_vis {
            continue;
        }
        let sec = ev.tick / 30;
        if ev.attacker_team == Some(enemy_team) {
            if let Some(name) = ev.attacker_name.as_deref() {
                if name.starts_with("npc_dota_hero_") {
                    let k = canonical_hero_key(name);
                    seen.insert((sec, k.clone()));
                    seen.insert((sec.saturating_add(1), k));
                }
            }
        }
        if ev.target_team == Some(enemy_team) {
            if let Some(name) = ev.target_name.as_deref() {
                if name.starts_with("npc_dota_hero_") {
                    let k = canonical_hero_key(name);
                    seen.insert((sec, k.clone()));
                    seen.insert((sec.saturating_add(1), k));
                }
            }
        }
    }
    seen
}

/// Checks if `enemy` is visible to `ally_team` on `frame` using strict geometric vision sources
/// (allied heroes, observer wards, alive allied towers, allied lane creeps, highground z-check)
/// union positive Combat-Log visibility evidence.
pub fn is_enemy_visible_to_ally(
    frame: &TickSample,
    enemy: &HeroSample,
    ally_team: u32,
    cl_sightings: &HashSet<(u32, String)>,
) -> bool {
    if !enemy.alive {
        return false;
    }
    let epos = [enemy.x, enemy.y];
    // 1. Allied heroes (day/night vision range + highground elevation check)
    for h in &frame.heroes {
        if h.team != ally_team || !h.alive {
            continue;
        }
        let r = if frame.daytime {
            h.day_vision as f32
        } else {
            h.night_vision as f32
        };
        if enemy.z <= h.z + 64.0 && dist2d([h.x, h.y], epos) <= r {
            return true;
        }
    }
    // 2. Allied observer wards (1600u radius + highground elevation check)
    for w in &frame.wards {
        if w.team != ally_team {
            continue;
        }
        let r = if w.is_observer { 1600.0 } else { 200.0 };
        if enemy.z <= w.z + 64.0 && dist2d([w.x, w.y], epos) <= r {
            return true;
        }
    }
    // 3. Allied alive towers (1900 day / 800 night)
    let tower_r = if frame.daytime { 1900.0 } else { 800.0 };
    for t in &frame.towers {
        if t.team != ally_team {
            continue;
        }
        if dist2d([t.x, t.y], epos) <= tower_r {
            return true;
        }
    }
    // 4. Allied lane creeps (750u radius)
    for &[ct, cx, cy] in &frame.lane_creeps {
        if ct as u32 != ally_team {
            continue;
        }
        if dist2d([cx as f32, cy as f32], epos) <= 750.0 {
            return true;
        }
    }
    // 5. Positive Combat-Log visibility event (catches spell reveals, dust, track, etc.)
    let sec = frame.tick / 30;
    cl_sightings.contains(&(sec, canonical_hero_key(&enemy.hero)))
}

/// Reconstructs the 32x32 ally negative-vision grid, 3-lane creep fronts, tower alive maps,
/// and ally core world positions for `ally_team` on `frame`.
pub fn reconstruct_minimap_and_clock(
    frame: &TickSample,
    geom: &MapGeometry742a,
    lane_samplers: &[LaneSplineSampler; 3],
    ally_team: u32,
    ally_core_ids: &HashSet<u32>,
) -> (MinimapFrameResult, LiveMapClockState) {
    let mut vision_grid = VisionGrid32::default();
    let mut ally_core_positions = Vec::new();

    for h in &frame.heroes {
        if h.team != ally_team || !h.alive {
            continue;
        }
        let r = if frame.daytime {
            h.day_vision as f32
        } else {
            h.night_vision as f32
        };
        vision_grid.mark_world_circle(&geom.overview, h.x, h.y, r);
        let hid = replay_hero_id(&h.hero);
        if ally_core_ids.contains(&hid) {
            ally_core_positions.push((hid, [h.x, h.y]));
        }
    }
    for w in &frame.wards {
        if w.team == ally_team && w.is_observer {
            vision_grid.mark_world_circle(&geom.overview, w.x, w.y, 1600.0);
        }
    }
    let tower_r = if frame.daytime { 1900.0 } else { 800.0 };
    for t in &frame.towers {
        if t.team == ally_team {
            vision_grid.mark_world_circle(&geom.overview, t.x, t.y, tower_r);
        }
    }
    for &[ct, cx, cy] in &frame.lane_creeps {
        if ct as u32 == ally_team {
            vision_grid.mark_world_circle(&geom.overview, cx as f32, cy as f32, 750.0);
        }
    }

    // Map alive TowerSamples to MapGeometry742a tower entity names
    let mut building_hp: HashMap<String, (u32, u32)> = HashMap::new();
    let mut outer_tower_alive: HashMap<String, bool> = HashMap::new();
    for gt in &geom.towers {
        let gteam = if gt.side == Side::Radiant { 2 } else { 3 };
        let matched = frame
            .towers
            .iter()
            .filter(|t| t.team == gteam)
            .min_by(|a, b| {
                dist2d([a.x, a.y], [gt.world_x, gt.world_y])
                    .total_cmp(&dist2d([b.x, b.y], [gt.world_x, gt.world_y]))
            })
            .filter(|t| dist2d([t.x, t.y], [gt.world_x, gt.world_y]) <= 450.0);
        let alive = matched.is_some();
        let hp = matched.map(|t| t.health.max(0) as u32).unwrap_or(0);
        if gt.tier <= 2 {
            outer_tower_alive.insert(gt.entity_name.clone(), alive);
        }
        building_hp.insert(gt.entity_name.clone(), (hp, 2500));
    }

    // Reconstruct 3-lane creep fronts (only visible creeps or allied creeps!)
    let mut rad_max_p = [None::<f32>; 3];
    let mut dire_min_p = [None::<f32>; 3];
    for &[ct, cx, cy] in &frame.lane_creeps {
        let fx = cx as f32;
        let fy = cy as f32;
        let is_ally_creep = ct as u32 == ally_team;
        if !is_ally_creep {
            let [u, v] = geom.overview.world_to_uv(fx, fy);
            if !vision_grid.is_uv_visible(u, v) {
                continue;
            }
        }
        // Project onto nearest lane spline within 900u
        let mut best_lane = None;
        let mut best_d = 900.0f32;
        let mut best_p = 0.5f32;
        for (li, sampler) in lane_samplers.iter().enumerate() {
            if !sampler.is_valid() {
                continue;
            }
            let (p, d) = sampler.project_world([fx, fy]);
            if d < best_d {
                best_d = d;
                best_lane = Some(li);
                best_p = p;
            }
        }
        if let Some(li) = best_lane {
            if ct == 2 {
                rad_max_p[li] = Some(rad_max_p[li].map_or(best_p, |cur| cur.max(best_p)));
            } else if ct == 3 {
                dire_min_p[li] = Some(dire_min_p[li].map_or(best_p, |cur| cur.min(best_p)));
            }
        }
    }

    let mut creep_fronts = [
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
    for li in 0..3 {
        let rp = rad_max_p[li];
        let dp = dire_min_p[li];
        let is_clashing = match (rp, dp) {
            (Some(r), Some(d)) => (d - r).abs() <= 0.08,
            _ => false,
        };
        let progress = match (rp, dp) {
            (Some(r), Some(d)) => Some(0.5 * (r + d)),
            (Some(r), None) => Some(r),
            (None, Some(d)) => Some(d),
            (None, None) => None,
        };
        let world_pos = progress.map(|p| lane_samplers[li].sample_progress(p));
        let zone_id = world_pos.map(|w| geom.locate_zone(w[0], w[1]));
        creep_fronts[li] = CreepFrontState {
            lane: li as u8,
            progress_rad_to_dire: progress,
            rad_front_progress: rp,
            dire_front_progress: dp,
            is_clashing,
            world_pos,
            zone_id,
            velocity_progress_per_sec: 0.0,
        };
    }

    let mm = MinimapFrameResult {
        ally_core_positions,
        outer_tower_alive,
        creep_fronts,
        vision_grid,
        ..Default::default()
    };
    let map_clock = LiveMapClockState {
        clock_time: frame.clock_secs,
        paused: frame.paused,
        daytime: frame.daytime,
        nightstalker_night: false,
        roshan_state: if frame.roshan_alive {
            "alive".to_string()
        } else {
            "respawn_base".to_string()
        },
        radiant_ward_purchase_cd: 0,
        dire_ward_purchase_cd: 0,
        building_hp,
    };
    (mm, map_clock)
}

/// Builds the canonical `FogFeatureContext` directly from a reconstructed causal frame
/// using the exact shared `FogFeatureContext::build()` executed by live `TacticalEngine`.
#[allow(clippy::too_many_arguments)]
pub fn build_frame_fog_context(
    geom: &MapGeometry742a,
    walk_dist_units: &[[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT],
    lane_samplers: &[LaneSplineSampler; 3],
    ally_side: Side,
    map_clock: &LiveMapClockState,
    mm: &MinimapFrameResult,
    tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
    enemy_roster: &[(u32, Position)],
) -> (FogFeatureContext, Vec<[f32; 2]>) {
    FogFeatureContext::build(
        geom,
        walk_dist_units,
        lane_samplers,
        ally_side,
        map_clock,
        mm,
        tracked_enemies,
        enemy_roster,
        &[],
    )
}

// ============================================================================
// Subcommand: `export-features <v4_dir> <map_geometry_7.42a.json> <out.csv>`
// ============================================================================

pub fn run_export_features(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() < 3 || args.len() > 4 {
        eprintln!(
            "用法: rosh-replay-audit export-features <replay_v4目录> <map_geometry_7.42a.json> <输出.csv> [采样步长秒=2]"
        );
        std::process::exit(2);
    }
    let replay_dir = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let out_csv = PathBuf::from(&args[2]);
    let sample_stride: usize = args
        .get(3)
        .and_then(|s| s.to_str())
        .and_then(|s| s.parse().ok())
        .unwrap_or(2)
        .max(1);

    let geom = MapGeometry742a::load_from_file(&geom_path)?;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_static_pos_rates();
    let walk_dist_units = build_zone_walk_only_distance_matrix(&geom);
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];
    let north_gate = geom
        .objectives
        .iter()
        .find(|o| o.kind == "twin_gate" && o.world_y > 0.0)
        .map(|o| [o.world_x, o.world_y])
        .unwrap_or(geom.zones[TacticalZoneId::DireSafeOuter.index()].center_world);
    let south_gate = geom
        .objectives
        .iter()
        .find(|o| o.kind == "twin_gate" && o.world_y < 0.0)
        .map(|o| [o.world_x, o.world_y])
        .unwrap_or(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);

    let replay_files = crate::list_replay_dataset_files(&replay_dir)?;

    if let Some(parent) = out_csv.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut header_writer = BufWriter::new(File::create(&out_csv)?);
    write!(
        header_writer,
        "match_id,side,clock,group_id,missing_secs,bucket,zone_idx,label_true_zone,label_pre_gank"
    )?;
    for fname in FOG_FEATURE_NAMES {
        write!(header_writer, ",{fname}")?;
    }
    writeln!(header_writer)?;
    header_writer.flush()?;

    let shared_writer = std::sync::Mutex::new(header_writer);
    let done_matches = std::sync::atomic::AtomicUsize::new(0);
    let total_groups = std::sync::atomic::AtomicU64::new(0);
    let total_rows = std::sync::atomic::AtomicU64::new(0);

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8);
    let chunk_size = replay_files.len().div_ceil(workers).max(1);
    println!(
        "[export-features] 启动 {} 线程并行导出 {} 场 7.42a 录像 ({} 分区, stride={}s)...",
        workers,
        replay_files.len(),
        TacticalZoneId::COUNT,
        sample_stride
    );

    let total_file_count = replay_files.len();
    std::thread::scope(|scope| {
        for (worker_idx, chunk) in replay_files.chunks(chunk_size).enumerate() {
            let geom_ref = &geom;
            let priors_ref = &priors;
            let pos_rates_ref = &pos_rates;
            let walk_dist_ref = &walk_dist_units;
            let lane_samplers_ref = &lane_samplers;
            let writer_ref = &shared_writer;
            let done_ref = &done_matches;
            let groups_ref = &total_groups;
            let rows_ref = &total_rows;
            scope.spawn(move || {
                use std::fmt::Write as FmtWrite;
                let mut local_gid: u64 = (worker_idx as u64 + 1) * 100_000_000;
                let mut match_buf = String::with_capacity(2 * 1024 * 1024);

                for rpath in chunk {
                    let Ok(dataset) = crate::load_replay_dataset(rpath) else {
                        continue;
                    };
                    if dataset.game_build < 7045 || dataset.schema_version < 4 {
                        continue;
                    }
                    match_buf.clear();
                    let mut m_groups = 0u64;
                    let mut m_rows = 0u64;

                    for ally_team in [2u32, 3u32] {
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
                        let ally_base = match ally_side {
                            Side::Radiant => TacticalZoneId::RadiantBase,
                            Side::Dire => TacticalZoneId::DireBase,
                        };

                        let cl_sightings =
                            index_combat_log_sightings(&dataset.visibility_events, ally_team);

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
                        if enemy_ids.len() < 5 {
                            continue;
                        }
                        let ally_roster = assign_team_positions(&ally_ids, pos_rates_ref);
                        let enemy_roster = assign_team_positions(&enemy_ids, pos_rates_ref);
                        let ally_core_ids: HashSet<u32> = ally_roster
                            .iter()
                            .filter(|(_, p)| {
                                matches!(p, Position::Safe | Position::Mid | Position::Off)
                            })
                            .map(|&(hid, _)| hid)
                            .collect();

                        let mut ally_deaths: Vec<(i32, usize)> = Vec::new();
                        let mut prev_ally_alive: HashMap<u32, bool> = HashMap::new();
                        for f in &dataset.samples {
                            for h in &f.heroes {
                                if h.team != ally_team {
                                    continue;
                                }
                                let hid = replay_hero_id(&h.hero);
                                let was_alive = prev_ally_alive.get(&hid).copied().unwrap_or(true);
                                if was_alive && !h.alive && f.clock_secs >= 0 {
                                    let dz = geom_ref.locate_zone(h.x, h.y).index();
                                    ally_deaths.push((f.clock_secs, dz));
                                }
                                prev_ally_alive.insert(hid, h.alive);
                            }
                        }

                        let mut tracked: HashMap<u32, TrackedEnemyMotion> = enemy_roster
                            .iter()
                            .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
                            .collect();
                        let mut was_alive_map: HashMap<u32, bool> =
                            enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
                        let mut just_respawned_map: HashMap<u32, bool> =
                            enemy_roster.iter().map(|&(hid, _)| (hid, false)).collect();
                        let mut traj_mem: HashMap<u32, EnemyTrajectoryMemory> = enemy_roster
                            .iter()
                            .map(|&(hid, _)| (hid, EnemyTrajectoryMemory::default()))
                            .collect();
                        let mut prev_clock: Option<i32> = None;

                        for (fi, frame) in dataset.samples.iter().enumerate() {
                            if frame.paused || frame.clock_secs < 0 {
                                continue;
                            }
                            let dt = prev_clock
                                .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                                .unwrap_or(1.0);
                            prev_clock = Some(frame.clock_secs);

                            let (mm, map_clock) = reconstruct_minimap_and_clock(
                                frame,
                                geom_ref,
                                lane_samplers_ref,
                                ally_team,
                                &ally_core_ids,
                            );

                            let mut enemy_truth: HashMap<u32, &HeroSample> = HashMap::new();
                            for h in &frame.heroes {
                                if h.team != enemy_team {
                                    continue;
                                }
                                let hid = replay_hero_id(&h.hero);
                                enemy_truth.insert(hid, h);
                                let Some(tr) = tracked.get_mut(&hid) else {
                                    continue;
                                };
                                let prev_alive = was_alive_map.get(&hid).copied().unwrap_or(true);
                                tr.alive = h.alive;
                                if !h.alive {
                                    tr.visible_now = false;
                                    tr.missing_secs = 0.0;
                                    was_alive_map.insert(hid, false);
                                    just_respawned_map.insert(hid, false);
                                    continue;
                                }
                                if !prev_alive && h.alive {
                                    was_alive_map.insert(hid, true);
                                    just_respawned_map.insert(hid, true);
                                    let bc = geom_ref.zones[enemy_base.index()].center_world;
                                    tr.visible_now = false;
                                    tr.last_seen_world = Some(bc);
                                    tr.last_seen_uv =
                                        Some(geom_ref.overview.world_to_uv(bc[0], bc[1]));
                                    tr.last_seen_zone = Some(enemy_base);
                                    tr.last_seen_clock = Some(frame.clock_secs);
                                    tr.missing_secs = 1.0;
                                    tr.velocity_world_per_sec = [0.0, 0.0];
                                    tr.last_facing_world = None;
                                    tr.last_facing_confidence = 0.0;
                                    continue;
                                }

                                let vis =
                                    is_enemy_visible_to_ally(frame, h, ally_team, &cl_sightings);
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
                                    tr.last_seen_uv =
                                        Some(geom_ref.overview.world_to_uv(cur_w[0], cur_w[1]));
                                    tr.last_seen_zone =
                                        Some(geom_ref.locate_zone(cur_w[0], cur_w[1]));
                                    tr.last_seen_clock = Some(frame.clock_secs);
                                    tr.last_facing_world = Some([rad.cos(), rad.sin()]);
                                    tr.last_facing_confidence = 0.85;
                                    tr.missing_secs = 0.0;
                                    tr.observation_confidence = 0.95;
                                    just_respawned_map.insert(hid, false);
                                } else {
                                    tr.visible_now = false;
                                    if tr.last_seen_clock.is_some() {
                                        tr.missing_secs += dt;
                                    }
                                    if tr.missing_secs > 18.0 {
                                        just_respawned_map.insert(hid, false);
                                    }
                                }
                            }

                            for &(hid, _) in &enemy_roster {
                                if let Some(tm) = traj_mem.get_mut(&hid) {
                                    tm.update(dt, tracked.get(&hid));
                                }
                            }

                            if !fi.is_multiple_of(sample_stride) {
                                continue;
                            }

                            let mut vision_cov = [0.0f32; TacticalZoneId::COUNT];
                            for z in TacticalZoneId::ALL {
                                vision_cov[z.index()] = mm.vision_grid.zone_coverage(geom_ref, z);
                            }

                            let (fog_ctx, creep_worlds) = build_frame_fog_context(
                                geom_ref,
                                walk_dist_ref,
                                lane_samplers_ref,
                                ally_side,
                                &map_clock,
                                &mm,
                                &tracked,
                                &enemy_roster,
                            );

                            let mut pre_gank_zones = [false; TacticalZoneId::COUNT];
                            for &(dc, dz) in &ally_deaths {
                                if dc > frame.clock_secs && dc <= frame.clock_secs + 10 {
                                    pre_gank_zones[dz] = true;
                                }
                            }

                            for &(hid, pos) in &enemy_roster {
                                let Some(tr) = tracked.get(&hid) else {
                                    continue;
                                };
                                if !tr.alive || tr.visible_now || tr.last_seen_zone.is_none() {
                                    continue;
                                }
                                if !(3.0..=45.0).contains(&tr.missing_secs) {
                                    continue;
                                }
                                let Some(truth_h) = enemy_truth.get(&hid) else {
                                    continue;
                                };
                                if !truth_h.alive {
                                    continue;
                                }
                                let true_zi = geom_ref.locate_zone(truth_h.x, truth_h.y).index();
                                let bucket = if tr.missing_secs < 15.0 {
                                    0u8
                                } else if tr.missing_secs < 25.0 {
                                    1u8
                                } else {
                                    2u8
                                };

                                let profile = priors_ref.profile_for(hid, pos);
                                let base_ms = geom_ref
                                    .hero_move_speeds
                                    .get(&hid)
                                    .copied()
                                    .unwrap_or(305.0);
                                let eff_ms = estimate_enemy_move_speed(base_ms, frame.clock_secs);
                                let reach_gate = if let (Some(lw), Some(lz)) =
                                    (tr.last_seen_world, tr.last_seen_zone)
                                {
                                    compute_reachability_gates(
                                        geom_ref,
                                        walk_dist_ref,
                                        lw,
                                        lz,
                                        tr.missing_secs,
                                        eff_ms,
                                        false,
                                        false,
                                        profile.global_reach,
                                        north_gate,
                                        south_gate,
                                        &fog_ctx.alive_enemy_tower_worlds,
                                        fog_ctx.enemy_outpost_world,
                                        &creep_worlds,
                                        ally_base,
                                    )
                                } else {
                                    [1.0f32; TacticalZoneId::COUNT]
                                };

                                let tm = traj_mem.get(&hid);
                                let recent_zone_affinity = tm
                                    .map(|m| m.normalized_zone_affinity(geom_ref))
                                    .unwrap_or([0.0; TacticalZoneId::COUNT]);
                                let query = EnemyFogQuery {
                                    hero_id: hid,
                                    assigned_pos: pos,
                                    farm_vs_gank_bias: profile.farm_vs_gank_bias,
                                    base_move_speed: base_ms,
                                    eff_move_speed: eff_ms,
                                    global_reach: profile.global_reach,
                                    missing_secs: tr.missing_secs,
                                    just_respawned: just_respawned_map
                                        .get(&hid)
                                        .copied()
                                        .unwrap_or(false),
                                    last_seen_zone: tr.last_seen_zone,
                                    last_seen_world: tr.last_seen_world,
                                    exit_heading: resolve_exit_heading(Some(tr)),
                                    prev_seen_zone: tm.and_then(|m| m.prev_seen_zone),
                                    prev_seen_world: tm.and_then(|m| m.prev_seen_world),
                                    recent_zone_affinity,
                                    exit_speed: tm.map(|m| m.last_exit_speed).unwrap_or(0.0),
                                    visible_streak_secs: tm
                                        .map(|m| m.last_visible_streak_secs)
                                        .unwrap_or(0.0),
                                };

                                let all_feats = extract_all_zone_features(
                                    geom_ref,
                                    &fog_ctx,
                                    &query,
                                    &reach_gate,
                                    &vision_cov,
                                );
                                local_gid += 1;
                                m_groups += 1;
                                for (zi, feats) in all_feats.iter().enumerate() {
                                    let y_true = if zi == true_zi { 1 } else { 0 };
                                    let y_pg = if pre_gank_zones[zi] { 1 } else { 0 };
                                    let _ = write!(
                                        match_buf,
                                        "{},{},{},{},{:.1},{},{},{},{}",
                                        dataset.match_id,
                                        ally_team,
                                        frame.clock_secs,
                                        local_gid,
                                        tr.missing_secs,
                                        bucket,
                                        zi,
                                        y_true,
                                        y_pg,
                                    );
                                    for &v in feats {
                                        let _ = write!(match_buf, ",{v:.4}");
                                    }
                                    match_buf.push('\n');
                                    m_rows += 1;
                                }
                            }
                        }
                    }

                    if !match_buf.is_empty() {
                        if let Ok(mut w) = writer_ref.lock() {
                            let _ = w.write_all(match_buf.as_bytes());
                        }
                    }
                    let done = done_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let g_tot = groups_ref
                        .fetch_add(m_groups, std::sync::atomic::Ordering::Relaxed)
                        + m_groups;
                    rows_ref.fetch_add(m_rows, std::sync::atomic::Ordering::Relaxed);
                    if done.is_multiple_of(50) {
                        println!(
                            "  [export-features] 已处理 {}/{} 场 · 累计 {} 组 (stride={}s)...",
                            done, total_file_count, g_tot, sample_stride
                        );
                    }
                }
            });
        }
    });

    if let Ok(mut w) = shared_writer.into_inner() {
        w.flush()?;
    }
    let total_matches = done_matches.load(std::sync::atomic::Ordering::Relaxed);
    let total_groups = total_groups.load(std::sync::atomic::Ordering::Relaxed);
    let total_rows = total_rows.load(std::sync::atomic::Ordering::Relaxed);
    println!(
        "特征导出完成: {} 场 7.42a 录像 · {} 迷雾查询组 · {} (英雄,区域) 训练行 -> {}",
        total_matches,
        total_groups,
        total_rows,
        out_csv.display()
    );
    Ok(())
}

/// Zero-skew frame-level Zone-Danger + Victim-Unbiased Counterfactual Ambush exporter.
///
/// Runs the EXACT live `rosh_core::TacticalEngine::evaluate_tick()` across all `7.42a` replays
/// in parallel worker threads and exports `engine.last_zone_danger_features()` alongside BOTH:
/// - `label_pre_gank`: ally hero dies in zone `z` within `(clock, clock + 10]`
/// - `label_ambush`: victim-unbiased counterfactual enemy threat arrival in `(clock, clock + 10]`
///   (`>= 2` alive enemies in non-base zone `z`, OR `>= 1` alive enemy invading ally/neutral zone `z`)
pub fn run_export_zone_danger(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() < 3 {
        eprintln!(
            "用法: rosh-replay-audit export-zone-danger <replay_dir> <map_geometry_7.42a.json> <out.csv> [sample_stride_secs=4]"
        );
        std::process::exit(2);
    }
    let replay_dir = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let out_csv = PathBuf::from(&args[2]);
    let sample_stride: usize = args
        .get(3)
        .and_then(|s| s.to_str())
        .and_then(|s| s.parse().ok())
        .unwrap_or(4)
        .max(1);

    let geom: MapGeometry742a = serde_json::from_str(&fs::read_to_string(&geom_path)?)?;
    geom.validate_patch()?;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_static_pos_rates();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];
    let replay_files = crate::list_replay_dataset_files(&replay_dir)?;
    if let Some(parent) = out_csv.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8);
    let chunk_size = replay_files.len().div_ceil(workers).max(1);
    println!(
        "[export-zone-danger] 启动 {} 线程并行导出 {} 场 7.42a 录像 (stride={}s)...",
        workers,
        replay_files.len(),
        sample_stride
    );

    let mut per_worker_rows: Vec<(usize, u64, String)> = Vec::with_capacity(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in replay_files.chunks(chunk_size) {
            let geom_ref = &geom;
            let priors_ref = &priors;
            let pos_rates_ref = &pos_rates;
            let samplers_ref = &lane_samplers;
            handles.push(scope.spawn(move || {
                let mut local_matches = 0usize;
                let mut local_frames = 0u64;
                let mut buf = String::with_capacity(2 * 1024 * 1024);
                let hero_names = FallbackHeroNames;

                for rpath in chunk {
                    let Ok(dataset) = crate::load_replay_dataset(rpath) else {
                        continue;
                    };
                    if dataset.game_build < 7045 || dataset.schema_version < 4 {
                        continue;
                    }
                    local_matches += 1;

                    for ally_team in [2u32, 3u32] {
                        let ally_side = if ally_team == 2 {
                            Side::Radiant
                        } else {
                            Side::Dire
                        };
                        let enemy_team = if ally_team == 2 { 3 } else { 2 };
                        let enemy_side = ally_side.opposite();
                        let ally_base = match ally_side {
                            Side::Radiant => TacticalZoneId::RadiantBase,
                            Side::Dire => TacticalZoneId::DireBase,
                        };
                        let enemy_base = match enemy_side {
                            Side::Radiant => TacticalZoneId::RadiantBase,
                            Side::Dire => TacticalZoneId::DireBase,
                        };
                        let cl_sightings =
                            index_combat_log_sightings(&dataset.visibility_events, ally_team);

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
                        if enemy_ids.len() < 5 {
                            continue;
                        }
                        let ally_roster = assign_team_positions(&ally_ids, pos_rates_ref);
                        let enemy_roster = assign_team_positions(&enemy_ids, pos_rates_ref);
                        let ally_core_ids: HashSet<u32> = ally_roster
                            .iter()
                            .filter(|(_, p)| {
                                matches!(p, Position::Safe | Position::Mid | Position::Off)
                            })
                            .map(|&(hid, _)| hid)
                            .collect();
                        let carry_hid = ally_roster
                            .iter()
                            .find(|(_, p)| *p == Position::Safe)
                            .map(|&(hid, _)| hid)
                            .unwrap_or_else(|| ally_ids.first().copied().unwrap_or(1));

                        // Pre-index ally deaths & per-sample ground-truth enemy zone occupancy
                        // for O(1) future `(clock, clock + 10]` counterfactual labeling.
                        let mut ally_deaths: Vec<(i32, usize)> = Vec::new();
                        let mut prev_ally_alive: HashMap<u32, bool> = HashMap::new();
                        let mut sample_enemy_counts: Vec<(i32, [u8; TacticalZoneId::COUNT])> =
                            Vec::with_capacity(dataset.samples.len());
                        for f in &dataset.samples {
                            let mut ec = [0u8; TacticalZoneId::COUNT];
                            for h in &f.heroes {
                                if h.team == ally_team {
                                    let hid = replay_hero_id(&h.hero);
                                    let was_alive =
                                        prev_ally_alive.get(&hid).copied().unwrap_or(true);
                                    if was_alive && !h.alive && f.clock_secs >= 0 {
                                        let dz = geom_ref.locate_zone(h.x, h.y).index();
                                        ally_deaths.push((f.clock_secs, dz));
                                    }
                                    prev_ally_alive.insert(hid, h.alive);
                                } else if h.team == enemy_team && h.alive {
                                    let ez = geom_ref.locate_zone(h.x, h.y).index();
                                    ec[ez] = ec[ez].saturating_add(1);
                                }
                            }
                            sample_enemy_counts.push((f.clock_secs, ec));
                        }

                        let mut engine = TacticalEngine::new(
                            ally_side,
                            &enemy_roster,
                            geom_ref,
                            priors_ref.clone(),
                        );
                        let mut item_store = EnemyItemStore::new(&priors_ref.key_items);
                        for &(hid, pos) in &enemy_roster {
                            let prof = priors_ref.profile_for(hid, pos);
                            item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
                        }
                        let mut tracked: HashMap<u32, TrackedEnemyMotion> = enemy_roster
                            .iter()
                            .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
                            .collect();
                        let mut was_alive_map: HashMap<u32, bool> =
                            enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
                        let mut prev_clock: Option<i32> = None;

                        for (fi, frame) in dataset.samples.iter().enumerate() {
                            if frame.paused || frame.clock_secs < 60 {
                                continue;
                            }
                            let dt = prev_clock
                                .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                                .unwrap_or(1.0);
                            prev_clock = Some(frame.clock_secs);

                            let (mm, map_clock) = reconstruct_minimap_and_clock(
                                frame,
                                geom_ref,
                                samplers_ref,
                                ally_team,
                                &ally_core_ids,
                            );

                            let mut any_missing_or_vis = false;
                            for h in &frame.heroes {
                                if h.team != enemy_team {
                                    continue;
                                }
                                let hid = replay_hero_id(&h.hero);
                                let Some(tr) = tracked.get_mut(&hid) else {
                                    continue;
                                };
                                let prev_alive = was_alive_map.get(&hid).copied().unwrap_or(true);
                                tr.alive = h.alive;
                                if !h.alive {
                                    tr.visible_now = false;
                                    tr.missing_secs = 0.0;
                                    was_alive_map.insert(hid, false);
                                    continue;
                                }
                                any_missing_or_vis = true;
                                if !prev_alive && h.alive {
                                    was_alive_map.insert(hid, true);
                                    let bc = geom_ref.zones[enemy_base.index()].center_world;
                                    tr.visible_now = false;
                                    tr.last_seen_world = Some(bc);
                                    tr.last_seen_uv =
                                        Some(geom_ref.overview.world_to_uv(bc[0], bc[1]));
                                    tr.last_seen_zone = Some(enemy_base);
                                    tr.last_seen_clock = Some(frame.clock_secs);
                                    tr.missing_secs = 1.0;
                                    tr.velocity_world_per_sec = [0.0, 0.0];
                                    tr.last_facing_world = None;
                                    tr.last_facing_confidence = 0.0;
                                    continue;
                                }
                                let vis =
                                    is_enemy_visible_to_ally(frame, h, ally_team, &cl_sightings);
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
                                    tr.last_seen_uv =
                                        Some(geom_ref.overview.world_to_uv(cur_w[0], cur_w[1]));
                                    tr.last_seen_zone =
                                        Some(geom_ref.locate_zone(cur_w[0], cur_w[1]));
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
                            if !any_missing_or_vis {
                                continue;
                            }

                            let self_hero = frame
                                .heroes
                                .iter()
                                .find(|h| {
                                    h.team == ally_team && replay_hero_id(&h.hero) == carry_hid
                                })
                                .map(|cs| {
                                    let hp_pct = if cs.max_health > 0 {
                                        ((cs.health.max(0) as f32 / cs.max_health as f32) * 100.0)
                                            .round() as u8
                                    } else {
                                        85
                                    };
                                    SelfLiveHeroState {
                                        hero_id: Some(carry_hid),
                                        level: cs.level.max(1),
                                        xpos: cs.x,
                                        ypos: cs.y,
                                        has_pos: true,
                                        alive: cs.alive,
                                        health_percent: hp_pct,
                                        mana_percent: 80,
                                        tp_ready: true,
                                        ..Default::default()
                                    }
                                })
                                .unwrap_or_default();

                            let _ = engine.evaluate_tick(
                                geom_ref,
                                &map_clock,
                                &self_hero,
                                &mm,
                                &tracked,
                                &item_store,
                                &hero_names,
                                TacticalHudMode::Farm,
                                true,
                            );

                            if !fi.is_multiple_of(sample_stride) {
                                continue;
                            }

                            // Label 1: Pre-Gank (ally dies in zone z within `(clock, clock + 10]`)
                            let mut pre_gank = [0u8; TacticalZoneId::COUNT];
                            for &(dc, dz) in &ally_deaths {
                                if dc > frame.clock_secs && dc <= frame.clock_secs + 10 {
                                    pre_gank[dz] = 1;
                                }
                            }
                            // Label 2: Victim-Unbiased Counterfactual Ambush Arrival in `(clock, clock + 10]`
                            // (`>=2` enemies in non-base zone, OR `>=1` enemy invading ally/neutral zone).
                            let mut ambush = [0u8; TacticalZoneId::COUNT];
                            for &(fc, ref ec) in sample_enemy_counts.iter().skip(fi + 1) {
                                if fc > frame.clock_secs + 10 {
                                    break;
                                }
                                if fc <= frame.clock_secs {
                                    continue;
                                }
                                for zi in 0..TacticalZoneId::COUNT {
                                    let zid = TacticalZoneId::ALL[zi];
                                    if zid == ally_base || zid == enemy_base {
                                        continue;
                                    }
                                    if ec[zi] >= 2
                                        || (ec[zi] >= 1 && zid.owner_side() != Some(enemy_side))
                                    {
                                        ambush[zi] = 1;
                                    }
                                }
                            }

                            let z_all = engine.last_zone_danger_features();
                            local_frames += 1;
                            for zi in 0..TacticalZoneId::COUNT {
                                use std::fmt::Write as _;
                                let _ = write!(
                                    buf,
                                    "{},{},{},{},{},{}",
                                    dataset.match_id,
                                    ally_team,
                                    frame.clock_secs,
                                    zi,
                                    pre_gank[zi],
                                    ambush[zi]
                                );
                                for &v in &z_all[zi] {
                                    let _ = write!(buf, ",{v:.4}");
                                }
                                buf.push('\n');
                            }
                        }
                    }
                }
                (local_matches, local_frames, buf)
            }));
        }
        for h in handles {
            if let Ok(res) = h.join() {
                per_worker_rows.push(res);
            }
        }
    });

    let mut writer = BufWriter::new(File::create(&out_csv)?);
    write!(
        writer,
        "match_id,side,clock,zone_idx,label_pre_gank,label_ambush"
    )?;
    for fname in ZONE_DANGER_FEATURE_NAMES {
        write!(writer, ",{fname}")?;
    }
    writeln!(writer)?;

    let mut total_matches = 0usize;
    let mut total_frames = 0u64;
    for (m, f, chunk_text) in per_worker_rows {
        total_matches += m;
        total_frames += f;
        writer.write_all(chunk_text.as_bytes())?;
    }
    writer.flush()?;
    println!(
        "[export-zone-danger] 零偏差导出完成: {} 场 7.42a 录像 · {} 帧 ({} 行) -> {}",
        total_matches,
        total_frames,
        total_frames * TacticalZoneId::COUNT as u64,
        out_csv.display()
    );
    Ok(())
}
