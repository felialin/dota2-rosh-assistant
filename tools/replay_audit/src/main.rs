use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use source2_demo::prelude::*;
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

mod ci_gate;
mod core_replay_eval;
mod farm_eval;
mod forecast_eval;
mod intent_eval;
mod resource_eval;
mod route_eval;
mod visibility_eval;
mod visual_diff;

const SCHEMA_VERSION: u32 = 4;
const MIN_742A_GAME_BUILD: u32 = 7045;
const SOURCE2_CELL_SIZE: f32 = 128.0;
const SOURCE2_WORLD_MIN: f32 = -16_384.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayRosterEntry {
    pub team: u32,
    pub hero: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroSample {
    pub team: u32,
    pub player_slot: u32,
    pub hero: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub health: i32,
    #[serde(default)]
    pub max_health: i32,
    #[serde(default)]
    pub level: u8,
    pub alive: bool,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default = "default_day_vision")]
    pub day_vision: u16,
    #[serde(default = "default_night_vision")]
    pub night_vision: u16,
}

fn default_day_vision() -> u16 {
    1800
}

fn default_night_vision() -> u16 {
    800
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WardSample {
    pub team: u32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub is_observer: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TowerSample {
    pub team: u32,
    pub x: f32,
    pub y: f32,
    pub health: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickSample {
    pub tick: u32,
    pub replay_seconds: f32,
    #[serde(default)]
    pub clock_secs: i32,
    #[serde(default = "default_true")]
    pub daytime: bool,
    #[serde(default)]
    pub paused: bool,
    #[serde(default)]
    pub roshan_alive: bool,
    #[serde(default)]
    pub roshan_pos: Option<[f32; 2]>,
    pub heroes: Vec<HeroSample>,
    #[serde(default)]
    pub wards: Vec<WardSample>,
    #[serde(default)]
    pub towers: Vec<TowerSample>,
    /// Compact `[team, x_round, y_round]` snapshots of alive lane/siege creeps for
    /// exact creep-front projection and ally creep negative-vision reconstruction.
    #[serde(default)]
    pub lane_creeps: Vec<[i32; 3]>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayDataset {
    pub schema_version: u32,
    pub target_patch: String,
    pub replay_major_patch: Option<String>,
    pub replay_minor_patch_verified: bool,
    pub source_file: String,
    pub match_id: u64,
    pub game_build: u32,
    pub playback_seconds: f32,
    pub sample_period_seconds: f32,
    /// True when ward/tower/creep/hero entities are included to reconstruct player-perspective
    /// vision & negative-information fog maps (never leaks hidden enemies into model inputs).
    pub perspective_visibility_reconstructed: bool,
    pub roster: Vec<ReplayRosterEntry>,
    pub samples: Vec<TickSample>,
    pub visibility_events: Vec<VisibilityEvent>,
    pub resource_events: Vec<ResourceEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisibilityEvent {
    pub tick: u32,
    pub attacker_name: Option<String>,
    pub target_name: Option<String>,
    pub attacker_team: Option<u32>,
    pub target_team: Option<u32>,
    pub location_x: Option<f32>,
    pub location_y: Option<f32>,
    pub visible_radiant: Option<bool>,
    pub visible_dire: Option<bool>,
    pub event_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceEvent {
    pub tick: u32,
    pub event_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attacker_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attacker_team: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_team: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gold_reason: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xp_reason: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_hits: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpm: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xpm: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub networth: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neutral_camp_type: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neutral_camp_team: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location_x: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location_y: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attacker_is_hero: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_is_hero: Option<bool>,
}

#[derive(Default)]
struct PositionSampler {
    sample_every_ticks: u32,
    playback_ticks: u32,
    playback_seconds: f32,
    last_sample_tick: Option<u32>,
    horn_tick: Option<u32>,
    samples: Vec<TickSample>,
    visibility_events: Vec<VisibilityEvent>,
    resource_events: Vec<ResourceEvent>,
}

fn read_entity_xyz(entity: &Entity) -> Option<(f32, f32, f32)> {
    let cell_x = try_property!(
        entity,
        u16,
        "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellX"
    )?;
    let cell_y = try_property!(
        entity,
        u16,
        "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellY"
    )?;
    let cell_z = try_property!(
        entity,
        u16,
        "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellZ"
    )?;
    let local_x = try_property!(
        entity,
        f32,
        "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecX"
    )?;
    let local_y = try_property!(
        entity,
        f32,
        "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecY"
    )?;
    let local_z = try_property!(
        entity,
        f32,
        "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecZ"
    )?;
    Some((
        unpack_source2_cell(cell_x, local_x),
        unpack_source2_cell(cell_y, local_y),
        unpack_source2_cell(cell_z, local_z),
    ))
}

impl Observer for PositionSampler {
    fn interests(&self) -> Interests {
        Interests::ENTITY_STATE | Interests::TICK_END | Interests::COMBAT_LOG_ENTRIES
    }

    fn on_combat_log(&mut self, ctx: &Context, entry: &CombatLogEntry) -> ObserverResult {
        let event_type = format!("{:?}", entry.r#type());
        let attacker_name = entry.attacker_name().ok().map(str::to_string);
        let target_name = entry.target_name().ok().map(str::to_string);
        let visible_radiant = entry.is_visible_radiant().ok();
        let visible_dire = entry.is_visible_dire().ok();
        let log = entry.log();
        let value = entry.value().ok();
        if event_type == "DotaCombatlogGameState" && value == Some(5) && self.horn_tick.is_none() {
            self.horn_tick = Some(ctx.tick());
        }

        // Keep visibility events involving heroes (or explicit visibility flags) to stay compact.
        let involves_hero = log.is_attacker_hero == Some(true)
            || log.is_target_hero == Some(true)
            || attacker_name
                .as_deref()
                .is_some_and(|n| n.starts_with("npc_dota_hero_"))
            || target_name
                .as_deref()
                .is_some_and(|n| n.starts_with("npc_dota_hero_"));
        if involves_hero && (visible_radiant.is_some() || visible_dire.is_some()) {
            self.visibility_events.push(VisibilityEvent {
                tick: ctx.tick(),
                attacker_name: attacker_name.clone(),
                target_name: target_name.clone(),
                attacker_team: entry.attacker_team().ok(),
                target_team: entry.target_team().ok(),
                location_x: entry.location_x().ok(),
                location_y: entry.location_y().ok(),
                visible_radiant,
                visible_dire,
                event_type: event_type.clone(),
            });
        }

        let gold_reason = entry.gold_reason().ok();
        let xp_reason = entry.xp_reason().ok();
        let last_hits = entry.last_hits().ok();
        let gpm = entry.gpm().ok();
        let xpm = entry.xpm().ok();
        let networth = entry.networth().ok();
        let neutral_camp_type = entry.neutral_camp_type().ok();
        let neutral_camp_team = entry.neutral_camp_team().ok();
        let is_key_resource = event_type.contains("Gold")
            || event_type.contains("Playerstats")
            || event_type.contains("Death")
            || event_type == "DotaCombatlogGameState"
            || neutral_camp_type.is_some();
        if is_key_resource {
            self.resource_events.push(ResourceEvent {
                tick: ctx.tick(),
                event_type,
                attacker_name,
                target_name,
                attacker_team: entry.attacker_team().ok(),
                target_team: entry.target_team().ok(),
                value,
                gold_reason,
                xp_reason,
                last_hits,
                gpm,
                xpm,
                networth,
                neutral_camp_type,
                neutral_camp_team,
                location_x: entry.location_x().ok(),
                location_y: entry.location_y().ok(),
                attacker_is_hero: log.is_attacker_hero,
                target_is_hero: log.is_target_hero,
            });
        }
        Ok(())
    }

    fn on_tick_end(&mut self, ctx: &Context) -> ObserverResult {
        let tick = ctx.tick();
        if self.sample_every_ticks == 0
            || !tick.is_multiple_of(self.sample_every_ticks)
            || self.last_sample_tick == Some(tick)
        {
            return Ok(());
        }
        self.last_sample_tick = Some(tick);

        // Read global Dota 2 game rules (clock, pause, day/night, game state)
        let mut game_state: i32 = 0;
        let mut paused = false;
        let mut daytime = true;
        let mut total_paused_ticks: i32 = 0;
        let mut game_start_time: f32 = 0.0;
        let mut pre_game_start_time: f32 = 0.0;
        let mut rules_game_time: Option<f32> = None;

        for entity in ctx.entities().iter() {
            if entity.class().name() == "CDOTAGamerulesProxy" {
                game_state = try_property!(entity, i32, "m_pGameRules.m_nGameState").unwrap_or(0);
                paused = try_property!(entity, bool, "m_pGameRules.m_bGamePaused").unwrap_or(false);
                total_paused_ticks =
                    try_property!(entity, i32, "m_pGameRules.m_nTotalPausedTicks").unwrap_or(0);
                game_start_time =
                    try_property!(entity, f32, "m_pGameRules.m_flGameStartTime").unwrap_or(0.0);
                pre_game_start_time =
                    try_property!(entity, f32, "m_pGameRules.m_flPreGameStartTime").unwrap_or(0.0);
                rules_game_time = try_property!(entity, f32, "m_pGameRules.m_fGameTime")
                    .or_else(|| try_property!(entity, f32, "m_pGameRules.m_flGameTime"));
                let tod =
                    try_property!(entity, i32, "m_pGameRules.m_iNetTimeOfDay").unwrap_or(24576);
                let ns_night = try_property!(entity, bool, "m_pGameRules.m_bIsNightstalkerNight")
                    .unwrap_or(false);
                let temp_night = try_property!(entity, bool, "m_pGameRules.m_bIsTemporaryNight")
                    .unwrap_or(false);
                let frac = (tod.rem_euclid(65536) as f32) / 65536.0;
                daytime = (0.25..0.75).contains(&frac) && !ns_night && !temp_night;
                break;
            }
        }

        // Skip draft / strategy ticks (game_state < 4) so samples focus strictly on live map play.
        if game_state < 4 {
            return Ok(());
        }

        let eff_game_time = rules_game_time
            .unwrap_or_else(|| ((tick as i64 - total_paused_ticks as i64).max(0) as f32) / 30.0);
        let clock_secs = if game_start_time > 1.0 {
            (eff_game_time - game_start_time).round() as i32
        } else if let Some(ht) = self.horn_tick {
            ((tick as i64 - ht as i64) / 30) as i32
        } else if pre_game_start_time > 1.0 {
            (eff_game_time - pre_game_start_time - 90.0).round() as i32
        } else {
            -60
        };

        let mut heroes_by_player = BTreeMap::new();
        let mut wards = Vec::new();
        let mut towers = Vec::new();
        let mut lane_creeps = Vec::new();
        let mut roshan_alive = false;
        let mut roshan_pos = None;

        for entity in ctx.entities().iter() {
            let cname = entity.class().name();
            if cname.starts_with("CDOTA_Unit_Hero_") {
                let team = try_property!(entity, u32, "m_iTeamNum").unwrap_or(0);
                let Some(player_slot) = try_property!(entity, u32, "m_iPlayerID") else {
                    continue;
                };
                if !(team == 2 || team == 3) || player_slot >= 24 {
                    continue;
                }
                if try_property!(entity, bool, "m_bIsIllusion").unwrap_or(false)
                    || try_property!(entity, bool, "m_bIsClone").unwrap_or(false)
                    || try_property!(entity, bool, "m_bIsTempestDouble").unwrap_or(false)
                {
                    continue;
                }
                let Some((x, y, z)) = read_entity_xyz(entity) else {
                    continue;
                };
                let alive = try_property!(entity, u8, "m_lifeState").unwrap_or(2) == 0;
                let yaw_deg = try_property!(
                    entity,
                    [f32; 3],
                    "CBodyComponent.m_skeletonInstance.m_angRotation"
                )
                .map(|r| r[1])
                .unwrap_or(0.0);
                let level = try_property!(entity, i32, "m_iCurrentLevel")
                    .unwrap_or(1)
                    .clamp(1, 30) as u8;
                let day_vision = try_property!(entity, i32, "m_iDayTimeVisionRange")
                    .unwrap_or(1800)
                    .clamp(400, 2600) as u16;
                let night_vision = try_property!(entity, i32, "m_iNightTimeVisionRange")
                    .unwrap_or(800)
                    .clamp(400, 2600) as u16;
                let sample = HeroSample {
                    team,
                    player_slot,
                    hero: cname.to_string(),
                    x,
                    y,
                    z,
                    health: try_property!(entity, i32, "m_iHealth").unwrap_or(0),
                    max_health: try_property!(entity, i32, "m_iMaxHealth").unwrap_or(0),
                    level,
                    alive,
                    yaw_deg,
                    day_vision,
                    night_vision,
                };
                heroes_by_player.insert((team, player_slot), sample);
            } else if cname == "CDOTA_NPC_Observer_Ward"
                || cname == "CDOTA_NPC_Observer_Ward_TrueSight"
            {
                let alive = try_property!(entity, u8, "m_lifeState").unwrap_or(2) == 0;
                let team = try_property!(entity, u32, "m_iTeamNum").unwrap_or(0);
                if alive && (team == 2 || team == 3) {
                    if let Some((x, y, z)) = read_entity_xyz(entity) {
                        wards.push(WardSample {
                            team,
                            x,
                            y,
                            z,
                            is_observer: cname == "CDOTA_NPC_Observer_Ward",
                        });
                    }
                }
            } else if cname == "CDOTA_BaseNPC_Tower" {
                let alive = try_property!(entity, u8, "m_lifeState").unwrap_or(2) == 0;
                let health = try_property!(entity, i32, "m_iHealth").unwrap_or(0);
                let team = try_property!(entity, u32, "m_iTeamNum").unwrap_or(0);
                if alive && health > 0 && (team == 2 || team == 3) {
                    if let Some((x, y, _)) = read_entity_xyz(entity) {
                        towers.push(TowerSample { team, x, y, health });
                    }
                }
            } else if cname == "CDOTA_BaseNPC_Creep_Lane" || cname == "CDOTA_BaseNPC_Creep_Siege" {
                let alive = try_property!(entity, u8, "m_lifeState").unwrap_or(2) == 0;
                let team = try_property!(entity, u32, "m_iTeamNum").unwrap_or(0);
                if alive && (team == 2 || team == 3) {
                    if let Some((x, y, _)) = read_entity_xyz(entity) {
                        lane_creeps.push([team as i32, x.round() as i32, y.round() as i32]);
                    }
                }
            } else if cname == "CDOTA_Unit_Roshan" {
                let alive = try_property!(entity, u8, "m_lifeState").unwrap_or(2) == 0;
                let health = try_property!(entity, i32, "m_iHealth").unwrap_or(0);
                if alive && health > 0 {
                    roshan_alive = true;
                    if let Some((x, y, _)) = read_entity_xyz(entity) {
                        roshan_pos = Some([x, y]);
                    }
                }
            }
        }

        if !heroes_by_player.is_empty() {
            self.samples.push(TickSample {
                tick,
                replay_seconds: tick as f32 / self.playback_ticks.max(1) as f32
                    * self.playback_seconds,
                clock_secs,
                daytime,
                paused,
                roshan_alive,
                roshan_pos,
                heroes: heroes_by_player.into_values().collect(),
                wards,
                towers,
                lane_creeps,
            });
        }
        Ok(())
    }
}

fn unpack_source2_cell(cell: u16, local: f32) -> f32 {
    cell as f32 * SOURCE2_CELL_SIZE + local + SOURCE2_WORLD_MIN
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "route") {
        return route_eval::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "visibility") {
        return visibility_eval::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "resources") {
        return resource_eval::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "forecast") {
        return forecast_eval::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "intent") {
        return intent_eval::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "batch-export") {
        return run_batch_export(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "export-features") {
        return core_replay_eval::run_export_features(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "export-zone-danger") {
        return core_replay_eval::run_export_zone_danger(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "export-farm-experts") {
        return farm_eval::run_export_farm_experts(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "export-farm-ltr") {
        return farm_eval::run_export_farm_ltr(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "eval-farm-pro") {
        return farm_eval::run_eval_farm_pro(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "sweep-farm-val") {
        return farm_eval::run_sweep_farm_val(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "eval-core") {
        return ci_gate::run_eval_core(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "build-golden") {
        return ci_gate::run_build_golden(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "ci-gate") {
        return ci_gate::run_ci_gate(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "visual-snapshot") {
        return visual_diff::run_visual_snapshot(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "visual-diff") {
        return visual_diff::run_visual_diff(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "compress-dir") {
        return run_compress_dir(&args[1..]);
    }
    let mut args = args.into_iter();
    let Some(replay_path) = args.next().map(PathBuf::from) else {
        eprintln!(
            "用法:\n  单局解析: rosh-replay-audit <录像.dem> [输出.json|.json.gz]\n  批量解析 7.42a: rosh-replay-audit batch-export <dem目录> <输出目录> [min_build=7045]\n  目录无损压缩: rosh-replay-audit compress-dir <replay_v4目录>"
        );
        std::process::exit(2);
    };
    let output_path = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err("只接受录像路径和可选输出路径".into());
    }

    let dataset = parse_replay(&replay_path)?;
    println!(
        "比赛 {} · build {} · {:.1} 分钟 · {} 帧 · {} 英雄样本 · schema v{}",
        dataset.match_id,
        dataset.game_build,
        dataset.playback_seconds / 60.0,
        dataset.samples.len(),
        dataset
            .samples
            .iter()
            .map(|s| s.heroes.len())
            .sum::<usize>(),
        dataset.schema_version,
    );
    if let Some(output_path) = output_path {
        write_dataset_json(&dataset, &output_path)?;
        println!("已写入 {}", output_path.display());
    }
    Ok(())
}

/// Returns true for `.json` or `.json.gz` replay dataset files (excluding CSV/NPZ/aux files).
pub fn is_replay_dataset_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    name.ends_with(".json") || name.ends_with(".json.gz")
}

/// Lists replay dataset files in `dir` sorted by name, preferring `.json.gz` if both exist.
pub fn list_replay_dataset_files(dir: &Path) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let mut by_stem: BTreeMap<String, PathBuf> = BTreeMap::new();
    for ent in fs::read_dir(dir)? {
        let p = ent?.path();
        if !p.is_file() || !is_replay_dataset_file(&p) {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let stem = name
            .strip_suffix(".json.gz")
            .or_else(|| name.strip_suffix(".json"))
            .unwrap_or(name)
            .to_string();
        if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let is_gz = name.ends_with(".json.gz");
        by_stem
            .entry(stem)
            .and_modify(|cur| {
                if is_gz {
                    *cur = p.clone();
                }
            })
            .or_insert(p);
    }
    Ok(by_stem.into_values().collect())
}

/// Transparently reads raw JSON bytes from either `.json` or gzip-compressed `.json.gz`.
pub fn read_replay_bytes(path: &Path) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    if is_gz {
        let f = File::open(path)?;
        let mut dec = GzDecoder::new(BufReader::new(f));
        let mut buf = Vec::new();
        dec.read_to_end(&mut buf)?;
        Ok(buf)
    } else {
        Ok(fs::read(path)?)
    }
}

/// Transparently loads a `ReplayDataset` from either `.json` or `.json.gz`.
pub fn load_replay_dataset(path: &Path) -> Result<ReplayDataset, Box<dyn std::error::Error>> {
    let bytes = read_replay_bytes(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn write_dataset_json(
    dataset: &ReplayDataset,
    output_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let is_gz = output_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    let file = File::create(output_path)?;
    if is_gz {
        let mut enc = GzEncoder::new(BufWriter::new(file), Compression::fast());
        serde_json::to_writer(&mut enc, dataset)?;
        enc.write_all(b"\n")?;
        enc.finish()?.flush()?;
    } else {
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, dataset)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    Ok(())
}

/// Losslessly compresses all plain `.json` replay datasets in `dir` to `.json.gz` and removes
/// the uncompressed originals after verifying gzip decode integrity.
fn run_compress_dir(args: &[std::ffi::OsString]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 1 {
        eprintln!("用法: rosh-replay-audit compress-dir <replay_v4目录>");
        std::process::exit(2);
    }
    let dir = PathBuf::from(&args[0]);
    let mut plain_files: Vec<PathBuf> = fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.ends_with(".json"))
        })
        .collect();
    plain_files.sort();
    let mut raw_total = 0u64;
    let mut gz_total = 0u64;
    let mut count = 0usize;
    for p in &plain_files {
        let raw = fs::read(p)?;
        raw_total += raw.len() as u64;
        let gz_path = PathBuf::from(format!("{}.gz", p.display()));
        let tmp_path = PathBuf::from(format!("{}.gz.part", p.display()));
        {
            let mut enc = GzEncoder::new(
                BufWriter::new(File::create(&tmp_path)?),
                Compression::fast(),
            );
            enc.write_all(&raw)?;
            enc.finish()?.flush()?;
        }
        // Verify round-trip byte length before removing plain JSON
        let verify_len = {
            let mut dec = GzDecoder::new(BufReader::new(File::open(&tmp_path)?));
            let mut chk = Vec::with_capacity(raw.len());
            dec.read_to_end(&mut chk)?;
            chk.len()
        };
        if verify_len != raw.len() {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("压缩校验失败: {}", p.display()).into());
        }
        fs::rename(&tmp_path, &gz_path)?;
        gz_total += fs::metadata(&gz_path)?.len();
        fs::remove_file(p)?;
        count += 1;
    }
    println!(
        "无损压缩完成: {} 个录像 JSON · {:.1} MB -> {:.1} MB (压缩比 {:.1}x)",
        count,
        raw_total as f64 / (1024.0 * 1024.0),
        gz_total as f64 / (1024.0 * 1024.0),
        raw_total as f64 / gz_total.max(1) as f64,
    );
    Ok(())
}

fn run_batch_export(args: &[std::ffi::OsString]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() < 2 || args.len() > 3 {
        eprintln!("用法: rosh-replay-audit batch-export <dem目录> <输出目录> [min_build=7045]");
        std::process::exit(2);
    }
    let dem_dir = PathBuf::from(&args[0]);
    let out_dir = PathBuf::from(&args[1]);
    let min_build: u32 = args
        .get(2)
        .and_then(|s| s.to_str())
        .and_then(|s| s.parse().ok())
        .unwrap_or(MIN_742A_GAME_BUILD);
    fs::create_dir_all(&out_dir)?;

    let mut dems: Vec<PathBuf> = fs::read_dir(&dem_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("dem"))
        .collect();
    dems.sort();

    let mut exported = 0usize;
    let mut skipped_legacy = 0usize;
    let mut skipped_existing = 0usize;

    for dem in &dems {
        let stem = dem.file_stem().and_then(|s| s.to_str()).unwrap_or("replay");
        // Write compact gzip-compressed `.json.gz` by default; skip if `.json.gz` or `.json` exists
        let out_path = out_dir.join(format!("{stem}.json.gz"));
        let legacy_plain = out_dir.join(format!("{stem}.json"));
        let existing = if out_path.exists() {
            Some(&out_path)
        } else if legacy_plain.exists() {
            Some(&legacy_plain)
        } else {
            None
        };
        if let Some(ep) = existing {
            if let Ok(raw) = read_replay_bytes(ep) {
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) {
                    if val.get("schema_version").and_then(|v| v.as_u64())
                        == Some(SCHEMA_VERSION as u64)
                    {
                        skipped_existing += 1;
                        continue;
                    }
                }
            }
        }
        // Peek build cheaply before full parse by checking header or parsing once
        if let Ok(match_num) = stem.parse::<u64>() {
            if match_num < 9_150_000_000 {
                skipped_legacy += 1;
                continue;
            }
        }
        let dataset = match parse_replay(dem) {
            Ok(ds) => ds,
            Err(err) => {
                eprintln!("[WARN] 跳过 {}: {}", dem.display(), err);
                continue;
            }
        };
        if dataset.game_build < min_build {
            println!(
                "[SKIP legacy] {} build={} < {} (strict 7.42a policy)",
                stem, dataset.game_build, min_build
            );
            skipped_legacy += 1;
            continue;
        }
        write_dataset_json(&dataset, &out_path)?;
        let ward_frames = dataset
            .samples
            .iter()
            .filter(|s| !s.wards.is_empty())
            .count();
        let creep_frames = dataset
            .samples
            .iter()
            .filter(|s| !s.lane_creeps.is_empty())
            .count();
        println!(
            "[OK 7.42a] {} build={} samples={} (wards={}f creeps={}f vis_ev={})",
            stem,
            dataset.game_build,
            dataset.samples.len(),
            ward_frames,
            creep_frames,
            dataset.visibility_events.len(),
        );
        exported += 1;
    }

    println!(
        "\n批量导出完成: 新增 7.42a={exported}, 已存在跳过={skipped_existing}, 过滤旧版本={skipped_legacy}"
    );
    Ok(())
}

fn parse_replay(path: &Path) -> Result<ReplayDataset, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let mut parser = Parser::from_reader(BufReader::new(file))?;
    let replay_info = parser.replay_info().clone();
    let playback_seconds = replay_info.playback_time.unwrap_or_default().max(0.0);
    let playback_ticks = u32::try_from(replay_info.playback_ticks.unwrap_or_default()).unwrap_or(0);
    let sample_every_ticks = if playback_seconds > 0.0 {
        (playback_ticks as f32 / playback_seconds).round().max(1.0) as u32
    } else {
        30
    };
    let dota = replay_info
        .game_info
        .as_ref()
        .and_then(|game| game.dota.as_ref());
    let match_id = dota.and_then(|game| game.match_id).unwrap_or_default();
    let roster = dota
        .map(|game| {
            game.player_info
                .iter()
                .filter_map(|player| {
                    Some(ReplayRosterEntry {
                        team: u32::try_from(player.game_team?).ok()?,
                        hero: player.hero_name.clone()?,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let sampler = parser.add_observer(PositionSampler {
        sample_every_ticks,
        playback_ticks,
        playback_seconds,
        ..Default::default()
    });
    parser.run_to_end()?;
    let game_build = parser.context().game_build();
    let (samples, visibility_events, resource_events) = {
        let mut sampler = sampler.borrow_mut();
        (
            std::mem::take(&mut sampler.samples),
            std::mem::take(&mut sampler.visibility_events),
            std::mem::take(&mut sampler.resource_events),
        )
    };

    Ok(ReplayDataset {
        schema_version: SCHEMA_VERSION,
        target_patch: rosh_core::types::TARGET_DOTA_PATCH.to_string(),
        replay_major_patch: None,
        replay_minor_patch_verified: game_build >= MIN_742A_GAME_BUILD,
        source_file: path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("replay.dem")
            .to_string(),
        match_id,
        game_build,
        playback_seconds,
        sample_period_seconds: sample_every_ticks as f32 / playback_ticks.max(1) as f32
            * playback_seconds,
        perspective_visibility_reconstructed: true,
        roster,
        samples,
        visibility_events,
        resource_events,
    })
}

#[cfg(test)]
mod tests {
    use super::unpack_source2_cell;

    #[test]
    fn source2_cell_decode_matches_current_742a_vpk_tower_anchor() {
        // Replay tower `dota_goodguys_tower3_bot` decodes to the exact coordinate extracted
        // from the installed 7.42a maps/dota.vpk.
        assert_eq!(unpack_source2_cell(96, 144.0), -3952.0);
        assert_eq!(unpack_source2_cell(80, 32.0), -6112.0);
    }
}
