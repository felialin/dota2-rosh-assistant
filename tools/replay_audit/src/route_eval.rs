use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

const CAMP_PROXIMITY: f32 = 900.0;
const ENEMY_CLOSE: f32 = 1_200.0;
const ENEMY_NEAR: f32 = 2_500.0;

#[derive(Clone)]
struct CampPoint {
    name: String,
    x: f32,
    y: f32,
}

#[derive(Clone)]
struct Visit {
    camp_index: usize,
    start: f32,
    end: f32,
    samples: usize,
}

struct RouteMetrics {
    hero_name: String,
    team: u32,
    total_distance: f64,
    moving_distance: f64,
    moving_seconds: f64,
    close_enemy_seconds: f64,
    near_enemy_seconds: f64,
    total_alive_seconds: f64,
    deaths: usize,
    deaths_after_close_enemy: usize,
    camp_visits: Vec<Visit>,
    combat_gold_total: i64,
    combat_gold_by_reason: BTreeMap<u32, i64>,
    latest_last_hits: Option<u32>,
    latest_networth: Option<u32>,
}

pub fn run(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 3 {
        eprintln!("用法: cargo run --manifest-path tools/replay_audit/Cargo.toml -- route <导出录像.json> <map_geometry_7.42a.json> <英雄单位名>");
        eprintln!("示例英雄名: npc_dota_hero_huskar");
        std::process::exit(2);
    }
    let replay_path = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let hero_query = args[2].to_string_lossy().to_lowercase();
    let replay: Value = serde_json::from_slice(&crate::read_replay_bytes(&replay_path)?)?;
    let geometry: Value = serde_json::from_slice(&fs::read(&geom_path)?)?;
    if !matches!(
        replay.get("schema_version").and_then(Value::as_u64),
        Some(1) | Some(2) | Some(3)
    ) {
        return Err("录像 JSON schema_version 不受支持".into());
    }
    if geometry.get("patch").and_then(Value::as_str) != Some("7.42a") {
        return Err("地图数据缺少精确的 7.42a patch 标记".into());
    }

    let camps = geometry
        .get("camps")
        .and_then(Value::as_array)
        .ok_or("地图数据缺少 camps")?
        .iter()
        .filter_map(|camp| {
            Some(CampPoint {
                name: camp.get("entity_name")?.as_str()?.to_string(),
                x: camp.get("world_x")?.as_f64()? as f32,
                y: camp.get("world_y")?.as_f64()? as f32,
            })
        })
        .collect::<Vec<_>>();
    if camps.is_empty() {
        return Err("7.42a 地图数据里没有中立营地".into());
    }

    let metrics = measure_route(&replay, &camps, &hero_query)?;
    print_report(&metrics, &replay, &replay_path, &camps);
    Ok(())
}

fn measure_route(
    replay: &Value,
    camps: &[CampPoint],
    hero_query: &str,
) -> Result<RouteMetrics, Box<dyn Error>> {
    let samples = replay
        .get("samples")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 samples")?;
    let mut points = Vec::new();
    let mut hero_name = None;
    let mut team = None;
    for frame in samples {
        let t = frame
            .get("replay_seconds")
            .and_then(Value::as_f64)
            .ok_or("录像帧缺少 replay_seconds")? as f32;
        let heroes = frame
            .get("heroes")
            .and_then(Value::as_array)
            .ok_or("录像帧缺少 heroes")?;
        let selected = heroes.iter().find(|hero| {
            hero.get("hero")
                .and_then(Value::as_str)
                .is_some_and(|name| hero_name_matches(name, hero_query))
        });
        let Some(hero) = selected else { continue };
        let Some(x) = hero.get("x").and_then(Value::as_f64) else {
            continue;
        };
        let Some(y) = hero.get("y").and_then(Value::as_f64) else {
            continue;
        };
        let Some(hero_team) = hero.get("team").and_then(Value::as_u64) else {
            continue;
        };
        let alive = hero.get("alive").and_then(Value::as_bool).unwrap_or(false);
        points.push((t, x as f32, y as f32, alive, heroes));
        hero_name.get_or_insert_with(|| {
            hero.get("hero")
                .and_then(Value::as_str)
                .unwrap_or(hero_query)
                .to_string()
        });
        team.get_or_insert(hero_team as u32);
    }
    if points.len() < 2 {
        return Err(format!("录像里找不到英雄 {hero_query} 的有效轨迹").into());
    }

    let mut total_distance = 0.0f64;
    let mut moving_distance = 0.0f64;
    let mut moving_seconds = 0.0f64;
    let mut close_enemy_seconds = 0.0f64;
    let mut near_enemy_seconds = 0.0f64;
    let mut total_alive_seconds = 0.0f64;
    let mut deaths = 0usize;
    let mut deaths_after_close_enemy = 0usize;
    let mut recent_threat: VecDeque<(f32, f32)> = VecDeque::new();
    let mut visits = Vec::<Visit>::new();
    let mut open_visit: Option<Visit> = None;
    let mut previous_alive = points[0].3;

    for (i, (t, x, y, alive, heroes)) in points.iter().enumerate() {
        let mut min_enemy_distance = f32::INFINITY;
        for enemy in *heroes {
            if enemy.get("team").and_then(Value::as_u64).map(|v| v as u32) == team
                || enemy.get("alive").and_then(Value::as_bool) != Some(true)
            {
                continue;
            }
            let Some(ex) = enemy.get("x").and_then(Value::as_f64) else {
                continue;
            };
            let Some(ey) = enemy.get("y").and_then(Value::as_f64) else {
                continue;
            };
            min_enemy_distance = min_enemy_distance.min(distance(*x, *y, ex as f32, ey as f32));
        }

        let dt = if i == 0 {
            0.0
        } else {
            (t - points[i - 1].0).clamp(0.0, 5.0)
        };
        total_alive_seconds += if *alive { dt as f64 } else { 0.0 };
        if i > 0 {
            let d = distance(*x, *y, points[i - 1].1, points[i - 1].2) as f64;
            total_distance += d;
            if d >= 75.0 * dt.max(0.1) as f64 {
                moving_distance += d;
                moving_seconds += dt as f64;
            }
        }
        if min_enemy_distance <= ENEMY_NEAR {
            near_enemy_seconds += dt as f64;
        }
        if min_enemy_distance <= ENEMY_CLOSE {
            close_enemy_seconds += dt as f64;
        }
        recent_threat.push_back((*t, min_enemy_distance));
        while recent_threat
            .front()
            .is_some_and(|(old_t, _)| *t - *old_t > 10.0)
        {
            recent_threat.pop_front();
        }
        if previous_alive && !alive {
            deaths += 1;
            if recent_threat.iter().any(|(_, d)| *d <= ENEMY_NEAR) {
                deaths_after_close_enemy += 1;
            }
        }
        previous_alive = *alive;

        let nearest_camp = camps
            .iter()
            .enumerate()
            .map(|(index, camp)| (index, distance(*x, *y, camp.x, camp.y)))
            .filter(|(_, d)| *d <= CAMP_PROXIMITY)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(index, _)| index);

        match (open_visit.as_mut(), nearest_camp) {
            (Some(visit), Some(index)) if visit.camp_index == index && *t - visit.end <= 2.5 => {
                visit.end = *t;
                visit.samples += 1;
            }
            (Some(_), Some(index)) => {
                close_visit(&mut open_visit, &mut visits);
                open_visit = Some(Visit {
                    camp_index: index,
                    start: *t,
                    end: *t,
                    samples: 1,
                });
            }
            (None, Some(index)) => {
                open_visit = Some(Visit {
                    camp_index: index,
                    start: *t,
                    end: *t,
                    samples: 1,
                });
            }
            (Some(visit), None) if *t - visit.end <= 2.5 => {}
            (Some(_), None) => close_visit(&mut open_visit, &mut visits),
            (None, None) => {}
        }
    }
    close_visit(&mut open_visit, &mut visits);
    let (combat_gold_total, combat_gold_by_reason, latest_last_hits, latest_networth) =
        resource_summary(replay, hero_name.as_deref().unwrap_or(hero_query));

    Ok(RouteMetrics {
        hero_name: hero_name.unwrap_or_else(|| hero_query.to_string()),
        team: team.unwrap_or(0),
        total_distance,
        moving_distance,
        moving_seconds,
        close_enemy_seconds,
        near_enemy_seconds,
        total_alive_seconds,
        deaths,
        deaths_after_close_enemy,
        camp_visits: visits,
        combat_gold_total,
        combat_gold_by_reason,
        latest_last_hits,
        latest_networth,
    })
}

fn close_visit(open_visit: &mut Option<Visit>, visits: &mut Vec<Visit>) {
    if let Some(visit) = open_visit.take() {
        if visit.samples >= 5 {
            visits.push(visit);
        }
    }
}

fn distance(x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    ((x1 - x2).powi(2) + (y1 - y2).powi(2)).sqrt()
}

fn hero_name_matches(actual: &str, query: &str) -> bool {
    let actual = canonical_hero_name(actual);
    let query = canonical_hero_name(query);
    actual == query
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

fn resource_summary(
    replay: &Value,
    hero_query: &str,
) -> (i64, BTreeMap<u32, i64>, Option<u32>, Option<u32>) {
    let query = canonical_hero_name(hero_query);
    let mut gold_total = 0i64;
    let mut by_reason = BTreeMap::new();
    let mut last_hits = None;
    let mut networth = None;
    let Some(events) = replay.get("resource_events").and_then(Value::as_array) else {
        return (0, by_reason, None, None);
    };
    for event in events {
        let Some(target) = event.get("target_name").and_then(Value::as_str) else {
            continue;
        };
        if canonical_hero_name(target) != query {
            continue;
        }
        let event_type = event
            .get("event_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if event_type.contains("Gold") {
            if let Some(raw) = event.get("value").and_then(Value::as_u64) {
                let value = (raw as u32 as i32) as i64;
                gold_total += value;
                let reason = event
                    .get("gold_reason")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32;
                *by_reason.entry(reason).or_default() += value;
            }
        }
        if event_type.contains("Playerstats") {
            if let Some(value) = event.get("last_hits").and_then(Value::as_u64) {
                last_hits = Some(value as u32);
            }
            if let Some(value) = event.get("networth").and_then(Value::as_u64) {
                networth = Some(value as u32);
            }
        }
    }
    (gold_total, by_reason, last_hits, networth)
}

fn print_report(metrics: &RouteMetrics, replay: &Value, replay_path: &Path, camps: &[CampPoint]) {
    let match_id = replay
        .get("match_id")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let build = replay
        .get("game_build")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let period = replay
        .get("sample_period_seconds")
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let camp_seconds: f32 = metrics
        .camp_visits
        .iter()
        .map(|v| v.end - v.start + period as f32)
        .sum();
    let distinct_camps = metrics
        .camp_visits
        .iter()
        .map(|v| v.camp_index)
        .collect::<std::collections::HashSet<_>>()
        .len();
    let repeated = metrics.camp_visits.len().saturating_sub(distinct_camps);
    let moving_speed = if metrics.moving_seconds > 0.0 {
        metrics.moving_distance / metrics.moving_seconds
    } else {
        0.0
    };
    let alive_minutes = metrics.total_alive_seconds / 60.0;
    let reasons = metrics
        .combat_gold_by_reason
        .iter()
        .map(|(reason, value)| format!("{}:{}", reason, value))
        .collect::<Vec<_>>()
        .join(",");

    println!("打钱轨迹离线评估");
    println!(
        "录像 {} · 比赛 {} · replay build {}",
        replay_path.display(),
        match_id,
        build
    );
    println!("英雄 {} · 阵营 {}", metrics.hero_name, metrics.team);
    println!(
        "采样位移总和 {:.0} 世界单位 · 活跃段平均位移速度 {:.0} 世界单位/秒 · 活跃移动 {:.1} 分钟",
        metrics.total_distance,
        moving_speed,
        metrics.moving_seconds / 60.0
    );
    println!("有效存活时间 {:.1} 分钟 · 经过营地附近 {} 次 · 不同营地 {} · 重复访问 {} · 营地邻近停留 {:.1} 分钟", alive_minutes, metrics.camp_visits.len(), distinct_camps, repeated, camp_seconds / 60.0);
    println!("敌方英雄距你 ≤{:.0} 范围 {:.1} 分钟 · ≤{:.0} 范围 {:.1} 分钟 · 死亡 {} 次，其中前 10 秒有敌人 ≤{:.0} 范围 {} 次", ENEMY_CLOSE, metrics.close_enemy_seconds / 60.0, ENEMY_NEAR, metrics.near_enemy_seconds / 60.0, metrics.deaths, ENEMY_NEAR, metrics.deaths_after_close_enemy);
    println!(
        "Combat Log 资源参考 · 金币净变化 {} · gold_reason=[{}] · 最新补刀 {:?} · 最新净资产 {:?}",
        metrics.combat_gold_total, reasons, metrics.latest_last_hits, metrics.latest_networth
    );
    if !metrics.camp_visits.is_empty() {
        println!("营地邻近记录");
        for visit in &metrics.camp_visits {
            let seconds = visit.end - visit.start + period as f32;
            println!(
                "  {:>6.1}–{:>6.1}s  {:<28} 邻近 {:.0}s",
                visit.start, visit.end, camps[visit.camp_index].name, seconds
            );
        }
    }
    println!("注意：靠近营地不能证明清营成功，当前录像样本也没有导出实际金币、经验、兵线收益或玩家视野。上述指标描述轨迹和风险暴露，不能单独评价路线规划器的经济最优性。");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proximity_distance_uses_world_units() {
        assert_eq!(distance(0.0, 0.0, 300.0, 400.0), 500.0);
    }

    #[test]
    fn rejects_short_camp_pass_but_records_sustained_visit() {
        let mut open = Some(Visit {
            camp_index: 2,
            start: 10.0,
            end: 14.0,
            samples: 5,
        });
        let mut visits = Vec::new();
        close_visit(&mut open, &mut visits);
        assert_eq!(visits.len(), 1);
        let mut open = Some(Visit {
            camp_index: 2,
            start: 10.0,
            end: 10.0,
            samples: 1,
        });
        close_visit(&mut open, &mut visits);
        assert_eq!(visits.len(), 1);
    }

    #[test]
    fn matches_common_dota_internal_hero_aliases() {
        assert!(hero_name_matches(
            "CDOTA_Unit_Hero_WraithKing",
            "npc_dota_hero_skeleton_king"
        ));
        assert!(hero_name_matches(
            "CDOTA_Unit_Hero_TrollWarlord",
            "npc_dota_hero_troll_warlord"
        ));
        assert!(hero_name_matches(
            "CDOTA_Unit_Hero_Timbersaw",
            "npc_dota_hero_shredder"
        ));
    }
}
