use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::path::PathBuf;

#[derive(Default)]
struct HeroResourceStats {
    gold_total: i64,
    gold_events: usize,
    gold_by_reason: BTreeMap<u32, i64>,
    latest_networth: Option<u32>,
    latest_last_hits: Option<u32>,
    max_last_hits: u32,
    stat_samples: usize,
    deaths: usize,
}

pub fn run(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 1 {
        eprintln!(
            "用法: cargo run --manifest-path tools/replay_audit/Cargo.toml -- resources <导出录像.json>"
        );
        std::process::exit(2);
    }
    let replay_path = PathBuf::from(&args[0]);
    let replay: Value = serde_json::from_slice(&crate::read_replay_bytes(&replay_path)?)?;
    let heroes = replay
        .get("roster")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 roster")?
        .iter()
        .filter_map(|row| {
            row.get("hero")
                .and_then(Value::as_str)
                .map(canonical_hero_name)
        })
        .collect::<BTreeSet<_>>();
    let events = replay
        .get("resource_events")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 resource_events，请重新导出 schema_version 3")?;
    let mut stats: BTreeMap<String, HeroResourceStats> = heroes
        .iter()
        .map(|hero| (hero.clone(), HeroResourceStats::default()))
        .collect();

    for event in events {
        let target = event
            .get("target_name")
            .and_then(Value::as_str)
            .map(canonical_hero_name);
        let Some(target) = target else { continue };
        let Some(stat) = stats.get_mut(&target) else {
            continue;
        };
        let event_type = event
            .get("event_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if event_type.contains("Gold") {
            if let Some(value) = event.get("value").and_then(Value::as_u64) {
                // Source 2 stores some negative gold changes in the unsigned protobuf field.
                // Preserve the two's-complement signed value for route accounting.
                let signed_value = (value as u32 as i32) as i64;
                stat.gold_total += signed_value;
                stat.gold_events += 1;
                let reason = event
                    .get("gold_reason")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32;
                *stat.gold_by_reason.entry(reason).or_default() += signed_value;
            }
        }
        if event_type.contains("Playerstats") {
            stat.stat_samples += 1;
            if let Some(networth) = event.get("networth").and_then(Value::as_u64) {
                stat.latest_networth = Some(networth as u32);
            }
            if let Some(last_hits) = event.get("last_hits").and_then(Value::as_u64) {
                stat.latest_last_hits = Some(last_hits as u32);
                stat.max_last_hits = stat.max_last_hits.max(last_hits as u32);
            }
        }
    }

    let mut previous_alive: BTreeMap<String, bool> = BTreeMap::new();
    if let Some(samples) = replay.get("samples").and_then(Value::as_array) {
        for frame in samples {
            let Some(hero_rows) = frame.get("heroes").and_then(Value::as_array) else {
                continue;
            };
            for hero in hero_rows {
                let Some(name) = hero.get("hero").and_then(Value::as_str) else {
                    continue;
                };
                let name = canonical_hero_name(name);
                let Some(stat) = stats.get_mut(&name) else {
                    continue;
                };
                let alive = hero.get("alive").and_then(Value::as_bool).unwrap_or(false);
                if previous_alive.get(&name).copied().unwrap_or(alive) && !alive {
                    stat.deaths += 1;
                }
                previous_alive.insert(name, alive);
            }
        }
    }

    println!("录像资源汇总 · {}", replay_path.display());
    println!("说明：Gold 事件是真实 Combat Log 金币事件的汇总，Playerstats 是周期性快照。它们仍需按 gold_reason 过滤后才能用于严格的路线收益比较。");
    for (hero, stat) in stats {
        let reasons = stat
            .gold_by_reason
            .iter()
            .map(|(reason, value)| format!("{}:{}", reason, value))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{} gold={}({} events) reasons=[{}] networth={:?} last_hits={:?} stats={} deaths={}",
            hero,
            stat.gold_total,
            stat.gold_events,
            reasons,
            stat.latest_networth,
            stat.latest_last_hits,
            stat.stat_samples,
            stat.deaths
        );
    }
    Ok(())
}

fn canonical_hero_name(name: &str) -> String {
    let mut value = name.to_lowercase();
    for prefix in ["cdota_unit_hero_", "npc_dota_hero_"] {
        value = value.trim_start_matches(prefix).to_string();
    }
    value.retain(|c| c.is_ascii_alphanumeric());
    match value.as_str() {
        "skeletonking" => "wraithking".to_string(),
        "magnataur" => "magnus".to_string(),
        "shredder" => "timbersaw".to_string(),
        "doombringer" => "doom".to_string(),
        "necrolyte" => "necrophos".to_string(),
        _ => value,
    }
}
