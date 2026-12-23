use serde::Serialize;
use source2_demo::prelude::*;
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

mod forecast_eval;
mod intent_eval;
mod resource_eval;
mod route_eval;
mod visibility_eval;

const SCHEMA_VERSION: u32 = 3;
const SOURCE2_CELL_SIZE: f32 = 128.0;
const SOURCE2_WORLD_MIN: f32 = -16_384.0;

#[derive(Debug, Serialize)]
struct ReplayRosterEntry {
    team: u32,
    hero: String,
}

#[derive(Debug, Serialize)]
struct HeroSample {
    team: u32,
    player_slot: u32,
    hero: String,
    x: f32,
    y: f32,
    z: f32,
    health: i32,
    alive: bool,
}

#[derive(Debug, Serialize)]
struct TickSample {
    tick: u32,
    replay_seconds: f32,
    heroes: Vec<HeroSample>,
}

#[derive(Debug, Serialize)]
struct ReplayDataset {
    schema_version: u32,
    target_patch: &'static str,
    replay_major_patch: Option<&'static str>,
    replay_minor_patch_verified: bool,
    source_file: String,
    match_id: u64,
    game_build: u32,
    playback_seconds: f32,
    sample_period_seconds: f32,
    /// SourceTV server truth includes heroes hidden by the local player's fog of war.
    perspective_visibility_reconstructed: bool,
    roster: Vec<ReplayRosterEntry>,
    samples: Vec<TickSample>,
    visibility_events: Vec<VisibilityEvent>,
    resource_events: Vec<ResourceEvent>,
}

#[derive(Debug, Serialize)]
struct VisibilityEvent {
    tick: u32,
    attacker_name: Option<String>,
    target_name: Option<String>,
    attacker_team: Option<u32>,
    target_team: Option<u32>,
    location_x: Option<f32>,
    location_y: Option<f32>,
    visible_radiant: Option<bool>,
    visible_dire: Option<bool>,
    event_type: String,
}

#[derive(Debug, Serialize)]
struct ResourceEvent {
    tick: u32,
    event_type: String,
    attacker_name: Option<String>,
    target_name: Option<String>,
    attacker_team: Option<u32>,
    target_team: Option<u32>,
    value: Option<u32>,
    gold_reason: Option<u32>,
    xp_reason: Option<u32>,
    last_hits: Option<u32>,
    gpm: Option<u32>,
    xpm: Option<u32>,
    networth: Option<u32>,
    neutral_camp_type: Option<u32>,
    neutral_camp_team: Option<u32>,
    location_x: Option<f32>,
    location_y: Option<f32>,
    attacker_is_hero: Option<bool>,
    target_is_hero: Option<bool>,
}

#[derive(Default)]
struct PositionSampler {
    sample_every_ticks: u32,
    playback_ticks: u32,
    playback_seconds: f32,
    last_sample_tick: Option<u32>,
    samples: Vec<TickSample>,
    visibility_events: Vec<VisibilityEvent>,
    resource_events: Vec<ResourceEvent>,
}

impl Observer for PositionSampler {
    fn interests(&self) -> Interests {
        Interests::ENTITY_STATE | Interests::TICK_END | Interests::COMBAT_LOG_ENTRIES
    }

    fn on_combat_log(&mut self, ctx: &Context, entry: &CombatLogEntry) -> ObserverResult {
        let event_type = format!("{:?}", entry.r#type());
        self.visibility_events.push(VisibilityEvent {
            tick: ctx.tick(),
            attacker_name: entry.attacker_name().ok().map(str::to_string),
            target_name: entry.target_name().ok().map(str::to_string),
            attacker_team: entry.attacker_team().ok(),
            target_team: entry.target_team().ok(),
            location_x: entry.location_x().ok(),
            location_y: entry.location_y().ok(),
            visible_radiant: entry.is_visible_radiant().ok(),
            visible_dire: entry.is_visible_dire().ok(),
            event_type: event_type.clone(),
        });
        let log = entry.log();
        let value = entry.value().ok();
        let gold_reason = entry.gold_reason().ok();
        let xp_reason = entry.xp_reason().ok();
        let last_hits = entry.last_hits().ok();
        let gpm = entry.gpm().ok();
        let xpm = entry.xpm().ok();
        let networth = entry.networth().ok();
        let neutral_camp_type = entry.neutral_camp_type().ok();
        let neutral_camp_team = entry.neutral_camp_team().ok();
        let has_resource_signal = event_type.contains("Gold")
            || event_type.contains("Playerstats")
            || event_type.contains("Death")
            || value.is_some_and(|v| v > 0)
            || gold_reason.is_some()
            || xp_reason.is_some()
            || last_hits.is_some_and(|v| v > 0)
            || gpm.is_some()
            || xpm.is_some()
            || networth.is_some()
            || neutral_camp_type.is_some();
        if has_resource_signal {
            self.resource_events.push(ResourceEvent {
                tick: ctx.tick(),
                event_type,
                attacker_name: entry.attacker_name().ok().map(str::to_string),
                target_name: entry.target_name().ok().map(str::to_string),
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

        let mut heroes_by_player = BTreeMap::new();
        for entity in ctx
            .entities()
            .iter()
            .filter(|e| e.class().name().starts_with("CDOTA_Unit_Hero_"))
        {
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

            let Some(cell_x) = try_property!(
                entity,
                u16,
                "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellX"
            ) else {
                continue;
            };
            let Some(cell_y) = try_property!(
                entity,
                u16,
                "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellY"
            ) else {
                continue;
            };
            let Some(cell_z) = try_property!(
                entity,
                u16,
                "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellZ"
            ) else {
                continue;
            };
            let Some(local_x) = try_property!(
                entity,
                f32,
                "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecX"
            ) else {
                continue;
            };
            let Some(local_y) = try_property!(
                entity,
                f32,
                "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecY"
            ) else {
                continue;
            };
            let Some(local_z) = try_property!(
                entity,
                f32,
                "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecZ"
            ) else {
                continue;
            };

            let alive = try_property!(entity, u8, "m_lifeState").unwrap_or(2) == 0;
            let sample = HeroSample {
                team,
                player_slot,
                hero: entity.class().name().to_string(),
                x: unpack_source2_cell(cell_x, local_x),
                y: unpack_source2_cell(cell_y, local_y),
                z: unpack_source2_cell(cell_z, local_z),
                health: try_property!(entity, i32, "m_iHealth").unwrap_or(0),
                alive,
            };
            heroes_by_player.insert((team, player_slot), sample);
        }

        if !heroes_by_player.is_empty() {
            self.samples.push(TickSample {
                tick,
                replay_seconds: tick as f32 / self.playback_ticks.max(1) as f32
                    * self.playback_seconds,
                heroes: heroes_by_player.into_values().collect(),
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
    let mut args = args.into_iter();
    let Some(replay_path) = args.next().map(PathBuf::from) else {
        eprintln!("用法: cargo run --manifest-path tools/replay_audit/Cargo.toml -- <录像.dem> [输出.json]");
        std::process::exit(2);
    };
    let output_path = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err("只接受录像路径和可选输出路径".into());
    }

    let dataset = parse_replay(&replay_path)?;
    println!(
        "比赛 {} · build {} · {:.1} 分钟 · {} 帧 · {} 英雄样本",
        dataset.match_id,
        dataset.game_build,
        dataset.playback_seconds / 60.0,
        dataset.samples.len(),
        dataset
            .samples
            .iter()
            .map(|s| s.heroes.len())
            .sum::<usize>()
    );
    println!(
        "阵容 {}",
        dataset
            .roster
            .iter()
            .map(|p| format!("{}:{}", p.team, p.hero))
            .collect::<Vec<_>>()
            .join(" / ")
    );
    println!("录像真值包含迷雾下不可见单位，当前工具不会将其伪装成玩家可见信息。");

    if let Some(output_path) = output_path {
        if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(&output_path)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, &dataset)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        println!("已写入 {}", output_path.display());
    }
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
        target_patch: "7.42a",
        replay_major_patch: None,
        replay_minor_patch_verified: false,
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
        perspective_visibility_reconstructed: false,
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
