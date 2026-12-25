use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::path::PathBuf;

#[derive(Clone)]
struct Zone {
    center_x: f32,
    center_y: f32,
    edges: Vec<usize>,
}

#[derive(Default)]
struct HeroStats {
    sightings: usize,
    buckets: BTreeMap<u32, (usize, usize, usize)>,
    errors: Vec<f32>,
}

pub fn run(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 3 {
        eprintln!(
            "用法: cargo run --manifest-path tools/replay_audit/Cargo.toml -- visibility <导出录像.json> <map_geometry_7.42a.json> <视角阵营2或3>"
        );
        std::process::exit(2);
    }
    let replay_path = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let perspective_team: u32 = args[2].to_string_lossy().parse()?;
    if perspective_team != 2 && perspective_team != 3 {
        return Err("视角阵营只能是 2（天辉）或 3（夜魇）".into());
    }
    let replay: Value = serde_json::from_slice(&crate::read_replay_bytes(&replay_path)?)?;
    let geometry: Value = serde_json::from_slice(&fs::read(&geom_path)?)?;
    if geometry.get("patch").and_then(Value::as_str) != Some("7.42a") {
        return Err("地图数据缺少精确的 7.42a patch 标记".into());
    }
    let zones = parse_zones(&geometry)?;
    let enemy_team = if perspective_team == 2 { 3 } else { 2 };
    let enemy_heroes = replay
        .get("roster")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 roster")?
        .iter()
        .filter_map(|p| {
            let team = p.get("team")?.as_u64()? as u32;
            if team != enemy_team {
                return None;
            }
            p.get("hero")?.as_str().map(canonical_hero_name)
        })
        .collect::<BTreeSet<_>>();
    if enemy_heroes.is_empty() {
        return Err("录像中没有找到敌方英雄阵容".into());
    }

    let samples = replay
        .get("samples")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 samples")?;
    let mut truth_positions: BTreeMap<String, Vec<(f32, f32, f32, usize)>> = BTreeMap::new();
    for frame in samples {
        let Some(t) = frame.get("replay_seconds").and_then(Value::as_f64) else {
            continue;
        };
        let Some(heroes) = frame.get("heroes").and_then(Value::as_array) else {
            continue;
        };
        for hero in heroes {
            let Some(name) = hero.get("hero").and_then(Value::as_str) else {
                continue;
            };
            let name = canonical_hero_name(name);
            if !enemy_heroes.contains(&name) {
                continue;
            }
            let (Some(x), Some(y)) = (
                hero.get("x").and_then(Value::as_f64),
                hero.get("y").and_then(Value::as_f64),
            ) else {
                continue;
            };
            truth_positions.entry(name).or_default().push((
                t as f32,
                x as f32,
                y as f32,
                locate_zone(&zones, x as f32, y as f32),
            ));
        }
    }
    let events = replay
        .get("visibility_events")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 visibility_events，请重新导出 schema_version 2")?;
    let mut sightings: BTreeMap<String, Vec<(f32, f32, f32, usize)>> = BTreeMap::new();
    for event in events {
        let Some(target) = event.get("target_name").and_then(Value::as_str) else {
            continue;
        };
        let target = canonical_hero_name(target);
        if !enemy_heroes.contains(&target) {
            continue;
        }
        let visible = if perspective_team == 2 {
            event.get("visible_radiant").and_then(Value::as_bool)
        } else {
            event.get("visible_dire").and_then(Value::as_bool)
        } == Some(true);
        if !visible {
            continue;
        }
        let tick = event.get("tick").and_then(Value::as_u64).unwrap_or(0) as f32;
        let replay_seconds = tick / 30.0;
        let position = match (
            event.get("location_x").and_then(Value::as_f64),
            event.get("location_y").and_then(Value::as_f64),
        ) {
            (Some(x), Some(y)) => {
                Some((x as f32, y as f32, locate_zone(&zones, x as f32, y as f32)))
            }
            _ => truth_positions.get(&target).and_then(|positions| {
                positions
                    .iter()
                    .min_by(|a, b| {
                        (a.0 - replay_seconds)
                            .abs()
                            .total_cmp(&(b.0 - replay_seconds).abs())
                    })
                    .map(|(_, x, y, zone)| (*x, *y, *zone))
            }),
        };
        let Some((x, y, zone)) = position else {
            continue;
        };
        sightings
            .entry(target)
            .or_default()
            .push((replay_seconds, x, y, zone));
    }
    for values in sightings.values_mut() {
        values.sort_by(|a, b| a.0.total_cmp(&b.0));
        values.dedup_by(|a, b| (a.0 - b.0).abs() < 0.05 && a.3 == b.3);
    }

    let mut stats: BTreeMap<String, HeroStats> = enemy_heroes
        .iter()
        .map(|hero| (hero.clone(), HeroStats::default()))
        .collect();
    for (hero, events) in &sightings {
        stats.get_mut(hero).unwrap().sightings = events.len();
    }

    for frame in samples {
        let Some(t) = frame.get("replay_seconds").and_then(Value::as_f64) else {
            continue;
        };
        let Some(heroes) = frame.get("heroes").and_then(Value::as_array) else {
            continue;
        };
        for hero in heroes {
            let Some(name) = hero.get("hero").and_then(Value::as_str) else {
                continue;
            };
            let name = canonical_hero_name(name);
            let Some(stat) = stats.get_mut(&name) else {
                continue;
            };
            let Some((sighting_t, sx, sy, predicted_zone)) = sightings
                .get(&name)
                .and_then(|events| events.iter().rev().find(|event| event.0 <= t as f32))
                .copied()
            else {
                continue;
            };
            let age = t as f32 - sighting_t;
            let bucket = if (8.0..15.0).contains(&age) {
                Some(10)
            } else if (15.0..25.0).contains(&age) {
                Some(20)
            } else if (25.0..=40.0).contains(&age) {
                Some(30)
            } else {
                None
            };
            let Some(bucket) = bucket else { continue };
            let Some(x) = hero.get("x").and_then(Value::as_f64) else {
                continue;
            };
            let Some(y) = hero.get("y").and_then(Value::as_f64) else {
                continue;
            };
            let true_zone = locate_zone(&zones, x as f32, y as f32);
            let hit = true_zone == predicted_zone;
            let one_hop = hit || zones[predicted_zone].edges.contains(&true_zone);
            let entry = stat.buckets.entry(bucket).or_default();
            entry.0 += 1;
            entry.1 += usize::from(hit);
            entry.2 += usize::from(one_hop);
            stat.errors.push(distance(sx, sy, x as f32, y as f32));
        }
    }

    println!(
        "战争迷雾正证据评估 · {} · 视角阵营 {} · 敌方 {} 人",
        replay_path.display(),
        perspective_team,
        enemy_heroes.len()
    );
    println!("注意：这是 last-seen hold 基线，不是当前 HMM 的成绩。visibility_events 只代表事件级看见证据，没有事件不代表不可见。");
    for (hero, stat) in stats {
        let bucket_line = [10u32, 20, 30]
            .iter()
            .filter_map(|bucket| {
                let (n, top1, one_hop) = *stat.buckets.get(bucket)?;
                Some(format!(
                    "{}s n={} exact={:.1}% 1-hop={:.1}%",
                    bucket,
                    n,
                    ratio(top1, n),
                    ratio(one_hop, n)
                ))
            })
            .collect::<Vec<_>>()
            .join(" · ");
        let median_error = median(stat.errors);
        println!(
            "{} sightings={} · {} · last-seen median error={:.0} world units",
            hero, stat.sightings, bucket_line, median_error
        );
    }
    Ok(())
}

fn parse_zones(geometry: &Value) -> Result<Vec<Zone>, Box<dyn Error>> {
    let zones = geometry
        .get("zones")
        .and_then(Value::as_array)
        .ok_or("地图数据缺少 zones")?;
    let names = zones
        .iter()
        .enumerate()
        .filter_map(|(index, zone)| {
            zone.get("id")
                .and_then(Value::as_str)
                .map(|name| (name.to_string(), index))
        })
        .collect::<BTreeMap<_, _>>();
    zones
        .iter()
        .map(|zone| {
            let center = zone
                .get("center_world")
                .and_then(Value::as_array)
                .ok_or("zone 缺少 center_world")?;
            let edges = zone
                .get("edges")
                .and_then(Value::as_array)
                .ok_or("zone 缺少 edges")?
                .iter()
                .filter_map(|edge| {
                    edge.get("to")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize)
                        .or_else(|| {
                            edge.get("to")
                                .and_then(Value::as_str)
                                .and_then(|name| names.get(name).copied())
                        })
                })
                .collect();
            Ok(Zone {
                center_x: center.first().and_then(Value::as_f64).unwrap_or(0.0) as f32,
                center_y: center.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                edges,
            })
        })
        .collect()
}

fn locate_zone(zones: &[Zone], x: f32, y: f32) -> usize {
    zones
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            distance(a.center_x, a.center_y, x, y)
                .total_cmp(&distance(b.center_x, b.center_y, x, y))
        })
        .map(|(index, _)| index)
        .unwrap_or(0)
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

fn distance(x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    ((x1 - x2).powi(2) + (y1 - y2).powi(2)).sqrt()
}

fn ratio(hit: usize, total: usize) -> f32 {
    if total == 0 {
        0.0
    } else {
        hit as f32 * 100.0 / total as f32
    }
}

fn median(mut values: Vec<f32>) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}
