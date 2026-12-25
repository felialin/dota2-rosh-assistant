use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::path::PathBuf;

#[derive(Clone)]
struct Edge {
    to: usize,
    walk_distance: f32,
    via_gate: bool,
    gate_secs: f32,
}

#[derive(Clone)]
struct Zone {
    center_x: f32,
    center_y: f32,
    tower: bool,
    edges: Vec<Edge>,
}

#[derive(Default)]
struct Stats {
    sightings: usize,
    samples: [usize; 3],
    exact: [usize; 3],
    top2: [usize; 3],
    baseline_exact: [usize; 3],
}

impl Stats {
    fn add(&mut self, other: &Self) {
        self.sightings += other.sightings;
        for bucket in 0..3 {
            self.samples[bucket] += other.samples[bucket];
            self.exact[bucket] += other.exact[bucket];
            self.top2[bucket] += other.top2[bucket];
            self.baseline_exact[bucket] += other.baseline_exact[bucket];
        }
    }
}

pub fn run(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 3 {
        eprintln!(
            "用法: cargo run --manifest-path tools/replay_audit/Cargo.toml -- forecast <导出录像.json> <map_geometry_7.42a.json> <视角阵营2或3>"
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
        .filter_map(|row| {
            let team = row.get("team")?.as_u64()? as u32;
            (team == enemy_team)
                .then(|| row.get("hero")?.as_str().map(canonical_hero_name))
                .flatten()
        })
        .collect::<BTreeSet<_>>();
    let samples = replay
        .get("samples")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 samples")?;
    let truth = index_truth(samples, &enemy_heroes, &zones);
    let sightings = collect_sightings(&replay, perspective_team, &enemy_heroes, &truth, &zones);
    let mut stats: BTreeMap<String, Stats> = enemy_heroes
        .iter()
        .map(|hero| (hero.clone(), Stats::default()))
        .collect();

    for hero in &enemy_heroes {
        let Some(hero_truth) = truth.get(hero) else {
            continue;
        };
        let Some(hero_sightings) = sightings.get(hero) else {
            continue;
        };
        if hero_sightings.is_empty() {
            continue;
        }
        let stat = stats.get_mut(hero).unwrap();
        stat.sightings = hero_sightings.len();
        let mut probs = vec![0.0f32; zones.len()];
        let mut initialized = false;
        let mut sighting_idx = 0usize;
        let mut last_seen_time = None::<f32>;
        let mut baseline_zone = 0usize;
        // `state_time` is the time through which `probs` has already been
        // propagated.  Keeping it separate from the last sighting time is
        // important because a sighting can happen between two one-second
        // truth samples.  The old implementation advanced `sighting_idx` in
        // a pre-pass, which skipped every sighting during evaluation.
        let mut state_time = 0.0f32;
        for &(time, _x, _y, true_zone) in hero_truth {
            while let Some(&(s_time, _sx, _sy, s_zone)) = hero_sightings.get(sighting_idx) {
                if s_time > time {
                    break;
                }
                if s_time <= 0.0 {
                    sighting_idx += 1;
                    continue;
                }
                if initialized && s_time > state_time {
                    diffuse(&mut probs, &zones, s_time - state_time, s_time);
                }
                probs.fill(0.0);
                probs[s_zone] = 1.0;
                baseline_zone = s_zone;
                last_seen_time = Some(s_time);
                initialized = true;
                state_time = s_time;
                sighting_idx += 1;
            }
            if initialized && time > state_time {
                let propagation_dt = time - state_time;
                diffuse(&mut probs, &zones, propagation_dt, time);
                state_time = time;
                if let Some(last_seen) = last_seen_time {
                    apply_tower_prior(&mut probs, &zones, time - last_seen, propagation_dt);
                }
            }
            let Some(last_seen) = last_seen_time else {
                continue;
            };
            let age = time - last_seen;
            let Some(bucket) = bucket_index(age) else {
                continue;
            };
            let mut ranked: Vec<usize> = (0..probs.len()).collect();
            ranked.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
            stat.samples[bucket] += 1;
            stat.exact[bucket] += usize::from(ranked.first().copied() == Some(true_zone));
            stat.top2[bucket] += usize::from(ranked.iter().take(2).any(|zone| *zone == true_zone));
            stat.baseline_exact[bucket] += usize::from(baseline_zone == true_zone);
        }
    }

    println!(
        "离线区域转移预测 · {} · 视角阵营 {} · 敌方 {} 人",
        replay_path.display(),
        perspective_team,
        enemy_heroes.len()
    );
    println!("这是当前图转移原型与 last-seen 基线的比较，还没有接入完整英雄意图和装备先验。");
    let mut aggregate = Stats::default();
    for (hero, stat) in stats {
        aggregate.add(&stat);
        let line = [0usize, 1, 2]
            .iter()
            .map(|bucket| {
                format!(
                    "{}s n={} hmm_top1={:.1}% hmm_top2={:.1}% hold={:.1}%",
                    [10, 20, 30][*bucket],
                    stat.samples[*bucket],
                    ratio(stat.exact[*bucket], stat.samples[*bucket]),
                    ratio(stat.top2[*bucket], stat.samples[*bucket]),
                    ratio(stat.baseline_exact[*bucket], stat.samples[*bucket])
                )
            })
            .collect::<Vec<_>>()
            .join(" · ");
        println!("{} sightings={} · {}", hero, stat.sightings, line);
    }
    let aggregate_line = [0usize, 1, 2]
        .iter()
        .map(|bucket| {
            let n = aggregate.samples[*bucket];
            let hmm = ratio(aggregate.exact[*bucket], n);
            let hold = ratio(aggregate.baseline_exact[*bucket], n);
            format!(
                "{}s n={} HMM={:.1}% hold={:.1}% Δ={:+.1}pp",
                [10, 20, 30][*bucket],
                n,
                hmm,
                hold,
                hmm - hold
            )
        })
        .collect::<Vec<_>>()
        .join(" · ");
    println!("汇总 Top-1 · {aggregate_line}");
    println!("校准门禁：仅当批量结果持续超过 hold 基线并完成视野重建后，才允许升级为运行时参数");
    Ok(())
}

fn bucket_index(age: f32) -> Option<usize> {
    if (8.0..15.0).contains(&age) {
        Some(0)
    } else if (15.0..25.0).contains(&age) {
        Some(1)
    } else if (25.0..=40.0).contains(&age) {
        Some(2)
    } else {
        None
    }
}

fn diffuse(probs: &mut [f32], zones: &[Zone], dt: f32, clock: f32) {
    // Integrate long fog intervals in bounded steps. A single large Euler step
    // would saturate every edge rate and understate reachable zones.
    let mut remaining = dt.max(0.0);
    while remaining > 1e-4 {
        let step = remaining.min(1.0);
        diffuse_step(probs, zones, step, clock);
        remaining -= step;
    }
}

fn diffuse_step(probs: &mut [f32], zones: &[Zone], dt: f32, clock: f32) {
    let speed = 315.0 + if clock >= 360.0 { 45.0 } else { 0.0 };
    let mut next = vec![0.0f32; probs.len()];
    for (index, zone) in zones.iter().enumerate() {
        let mass = probs[index];
        if mass <= 1e-6 {
            continue;
        }
        let mut weights = Vec::new();
        let mut inverse_travel_sum = 0.0;
        let mut shortest_travel = f32::INFINITY;
        for edge in &zone.edges {
            let travel = if edge.via_gate {
                edge.gate_secs + 1.5
            } else {
                (edge.walk_distance / speed).max(2.0)
            };
            let inverse_travel = 1.0 / travel;
            weights.push((edge.to, inverse_travel));
            inverse_travel_sum += inverse_travel;
            shortest_travel = shortest_travel.min(travel);
        }
        if inverse_travel_sum <= 1e-6 {
            next[index] += mass;
            continue;
        }
        // A zone observation does not imply the hero is continuously sprinting
        // toward every adjacent zone. Use a conservative leave hazard and
        // distribute that small amount by reachable travel time. This keeps
        // the last-seen zone dominant for the first several fog seconds while
        // still allowing plausible rotations and Twin Gate exits.
        let effective_travel = (shortest_travel * 1.6).max(8.0);
        let leave = (dt / effective_travel).clamp(0.0, 0.20);
        next[index] += mass * (1.0 - leave);
        for (to, inverse_travel) in weights {
            next[to] += mass * leave * inverse_travel / inverse_travel_sum;
        }
    }
    let sum: f32 = next.iter().sum();
    if sum > 1e-6 {
        for (index, value) in next.into_iter().enumerate() {
            probs[index] = value / sum;
        }
    }
}

/// Add a conservative support prior for a TP that could have completed while
/// the hero was missing. This is applied once per replay interval, using the
/// actual fog age, rather than once per integration sub-step. Keeping it out of
/// `diffuse_step` prevents the <=1s numerical integration slices from making a
/// four-second threshold impossible to reach.
fn apply_tower_prior(probs: &mut [f32], zones: &[Zone], fog_age: f32, dt: f32) {
    if fog_age <= 4.0 || dt <= 0.0 {
        return;
    }
    let tower_indices = zones
        .iter()
        .enumerate()
        .filter_map(|(i, zone)| zone.tower.then_some(i))
        .collect::<Vec<_>>();
    if tower_indices.is_empty() {
        return;
    }
    // Five percent per second is deliberately a weak prior. It represents the
    // chance of a completed enemy TP landing at any tower, not certainty that
    // the missing hero used TP. Cap one update so a sparse replay sample cannot
    // inject a disproportionate amount of mass.
    let alpha = (0.05 * dt).clamp(0.0, 0.20);
    let tower_mass = alpha / tower_indices.len() as f32;
    for probability in probs.iter_mut() {
        *probability *= 1.0 - alpha;
    }
    for index in tower_indices {
        probs[index] += tower_mass;
    }
    let sum = probs.iter().sum::<f32>();
    if sum > 1e-6 {
        for probability in probs {
            *probability /= sum;
        }
    }
}

fn index_truth(
    samples: &[Value],
    heroes: &BTreeSet<String>,
    zones: &[Zone],
) -> BTreeMap<String, Vec<(f32, f32, f32, usize)>> {
    let mut result: BTreeMap<String, Vec<(f32, f32, f32, usize)>> = BTreeMap::new();
    for frame in samples {
        let Some(time) = frame.get("replay_seconds").and_then(Value::as_f64) else {
            continue;
        };
        let Some(rows) = frame.get("heroes").and_then(Value::as_array) else {
            continue;
        };
        for hero in rows {
            let Some(raw) = hero.get("hero").and_then(Value::as_str) else {
                continue;
            };
            let name = canonical_hero_name(raw);
            if !heroes.contains(&name) {
                continue;
            }
            let (Some(x), Some(y)) = (
                hero.get("x").and_then(Value::as_f64),
                hero.get("y").and_then(Value::as_f64),
            ) else {
                continue;
            };
            result.entry(name).or_default().push((
                time as f32,
                x as f32,
                y as f32,
                locate_zone(zones, x as f32, y as f32),
            ));
        }
    }
    result
}

fn collect_sightings(
    replay: &Value,
    perspective_team: u32,
    heroes: &BTreeSet<String>,
    truth: &BTreeMap<String, Vec<(f32, f32, f32, usize)>>,
    zones: &[Zone],
) -> BTreeMap<String, Vec<(f32, f32, f32, usize)>> {
    let mut result = BTreeMap::new();
    let Some(events) = replay.get("visibility_events").and_then(Value::as_array) else {
        return result;
    };
    let tick_rate = replay_tick_rate(replay);
    for event in events {
        let Some(raw) = event.get("target_name").and_then(Value::as_str) else {
            continue;
        };
        let name = canonical_hero_name(raw);
        if !heroes.contains(&name) {
            continue;
        }
        let visible = if perspective_team == 2 {
            event.get("visible_radiant")
        } else {
            event.get("visible_dire")
        };
        if visible.and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let tick = event.get("tick").and_then(Value::as_u64).unwrap_or(0) as f32;
        let time = tick / tick_rate;
        let position = match (
            event.get("location_x").and_then(Value::as_f64),
            event.get("location_y").and_then(Value::as_f64),
        ) {
            (Some(x), Some(y)) => Some((x as f32, y as f32)),
            _ => truth.get(&name).and_then(|rows| {
                rows.iter()
                    .min_by(|a, b| (a.0 - time).abs().total_cmp(&(b.0 - time).abs()))
                    .map(|(_, x, y, _)| (*x, *y))
            }),
        };
        let Some((x, y)) = position else { continue };
        // Prefer the event position.  Falling back to the SourceTV truth
        // sample is only for older combat-log entries without coordinates and
        // is explicitly marked as such by the caller's dataset limitations.
        let zone = if event.get("location_x").and_then(Value::as_f64).is_some()
            && event.get("location_y").and_then(Value::as_f64).is_some()
        {
            locate_zone(zones, x, y)
        } else {
            truth
                .get(&name)
                .and_then(|rows| {
                    rows.iter()
                        .min_by(|a, b| (a.0 - time).abs().total_cmp(&(b.0 - time).abs()))
                        .map(|row| row.3)
                })
                .unwrap_or(0)
        };
        result.entry(name).or_default().push((time, x, y, zone));
    }
    for rows in result.values_mut() {
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        rows.dedup_by(|a, b| (a.0 - b.0).abs() < 0.05 && a.3 == b.3);
    }
    result
}

fn parse_zones(geometry: &Value) -> Result<Vec<Zone>, Box<dyn Error>> {
    let values = geometry
        .get("zones")
        .and_then(Value::as_array)
        .ok_or("地图数据缺少 zones")?;
    let names = values
        .iter()
        .enumerate()
        .filter_map(|(i, z)| {
            z.get("id")
                .and_then(Value::as_str)
                .map(|s| (s.to_string(), i))
        })
        .collect::<BTreeMap<_, _>>();
    let zone_count = values.len();
    values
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
                    let to = edge
                        .get("to")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize)
                        .or_else(|| {
                            edge.get("to")
                                .and_then(Value::as_str)
                                .and_then(|s| names.get(s).copied())
                        })?;
                    (to < zone_count).then_some(Edge {
                        to,
                        walk_distance: edge
                            .get("walk_distance")
                            .and_then(Value::as_f64)
                            .unwrap_or(1000.0) as f32,
                        via_gate: edge
                            .get("via_twin_gate")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                        gate_secs: edge
                            .get("twin_gate_channel_sec")
                            .and_then(Value::as_f64)
                            .unwrap_or(3.5) as f32,
                    })
                })
                .collect();
            Ok(Zone {
                center_x: center.first().and_then(Value::as_f64).unwrap_or(0.0) as f32,
                center_y: center.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                tower: zone
                    .get("tower_names")
                    .and_then(Value::as_array)
                    .is_some_and(|v| !v.is_empty()),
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
        .map(|(i, _)| i)
        .unwrap_or(0)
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
fn canonical_hero_name(name: &str) -> String {
    let mut v = name.to_lowercase();
    for p in ["cdota_unit_hero_", "npc_dota_hero_"] {
        v = v.trim_start_matches(p).to_string();
    }
    v.retain(|c| c.is_ascii_alphanumeric());
    match v.as_str() {
        "skeletonking" => "wraithking".into(),
        "magnataur" => "magnus".into(),
        "shredder" => "timbersaw".into(),
        "doombringer" => "doom".into(),
        "necrolyte" => "necrophos".into(),
        _ => v,
    }
}

fn replay_tick_rate(replay: &Value) -> f32 {
    // Exported datasets do not currently retain `playback_ticks`, so infer
    // the server tick rate from a sampled frame.  Dota 2 replays are usually
    // 30 Hz, but deriving it prevents a silent time skew when a parser emits a
    // different tick cadence.
    if let Some(samples) = replay.get("samples").and_then(Value::as_array) {
        let mut rates = samples
            .iter()
            .filter_map(|sample| {
                let tick = sample.get("tick")?.as_f64()?;
                let seconds = sample.get("replay_seconds")?.as_f64()?;
                (tick > 0.0 && seconds > 0.0).then_some(tick / seconds)
            })
            .collect::<Vec<_>>();
        if !rates.is_empty() {
            rates.sort_by(f64::total_cmp);
            return rates[rates.len() / 2].clamp(1.0, 240.0) as f32;
        }
    }
    30.0
}

#[cfg(test)]
mod tests {
    use super::{apply_tower_prior, diffuse, Edge, Zone};

    #[test]
    fn diffuse_preserves_probability_mass_and_moves_between_zones() {
        let zones = vec![
            Zone {
                center_x: 0.0,
                center_y: 0.0,
                tower: false,
                edges: vec![Edge {
                    to: 1,
                    walk_distance: 300.0,
                    via_gate: false,
                    gate_secs: 0.0,
                }],
            },
            Zone {
                center_x: 300.0,
                center_y: 0.0,
                tower: false,
                edges: vec![Edge {
                    to: 0,
                    walk_distance: 300.0,
                    via_gate: false,
                    gate_secs: 0.0,
                }],
            },
        ];
        let mut probs = vec![1.0, 0.0];
        diffuse(&mut probs, &zones, 1.0, 120.0);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(probs[1] > 0.0);
        assert!(probs[0] < 1.0);
    }

    #[test]
    fn tower_prior_waits_for_fog_threshold_and_preserves_mass() {
        let zones = vec![
            Zone {
                center_x: 0.0,
                center_y: 0.0,
                tower: false,
                edges: vec![],
            },
            Zone {
                center_x: 1.0,
                center_y: 0.0,
                tower: true,
                edges: vec![],
            },
        ];
        let mut probs = vec![1.0, 0.0];
        apply_tower_prior(&mut probs, &zones, 4.0, 1.0);
        assert_eq!(probs, vec![1.0, 0.0]);
        apply_tower_prior(&mut probs, &zones, 5.0, 1.0);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(probs[1] > 0.0);
    }
}
