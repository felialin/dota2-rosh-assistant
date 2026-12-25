//! Visual Lab ④: Offline Draft Recognition & Solver Diff Workbench (`--draft-lab`).
//!
//! Strictly pinned to Dota 2 `7.42a` (`TARGET_DOTA_PATCH`):
//! - Runs completely headless (no WebView2 / tray / hotkeys).
//! - Built-in 6 canonical `7.42a` draft & build scenarios run 100% offline and deterministically.
//! - Optional `--screenshots <dir>` mode runs local `PortraitMatcher` + `RoleOcr` + `HeroGridScanner`
//!   + `solver` on real draft screenshots, rendering annotated JPEG previews directly inside the
//!     single-file zero-dependency HTML report (`draft_diff.html`).

use crate::builds::{self, ItemDb, MatchPlanInputs};
use crate::config::{
    adapt_16x9_rect_to_aspect, default_draft_rois_for_resolution, HudAnchor, NormRect, Position,
    Side, TARGET_DOTA_PATCH,
};
use crate::grid_scanner::{HeroGridScanner, GRID_CAPTURE_RECT};
use crate::heroes::HeroDb;
use crate::matcher::{MatchOutcome, PortraitMatcher};
use crate::meta_snapshot::MetaSnapshot;
use crate::ocr::RoleOcr;
use crate::solver::{self, RolePriorData};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{crop_imm, resize, FilterType};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SNAPSHOT_SCHEMA_VERSION: u32 = 1;
/// Matches `meta_snapshot::LOGIT_TO_SCORE_SCALE`: delta_logit * 25 ~= delta_winrate_pct.
const LOGIT_TO_SCORE_SCALE: f32 = 25.0;
const DEFAULT_BRACKET: &str = "DIVINE";
const MAX_PREVIEW_WIDTH: u32 = 1280;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftLabSnapshot {
    pub schema_version: u32,
    pub patch: String,
    pub label: String,
    pub bracket: String,
    pub only_qualified: bool,
    pub snapshot_source: String,
    pub snapshot_sample_matches: u64,
    pub avg_solve_us: f64,
    #[serde(default)]
    pub screenshot_warnings: Vec<String>,
    pub scenarios: Vec<DraftScenarioSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftScenarioSnapshot {
    pub scenario_id: String,
    pub title: String,
    pub description: String,
    pub source: String,
    pub target_pos: u8,
    pub ally_side: String,
    pub radiant: [Option<u32>; 5],
    pub dire: [Option<u32>; 5],
    pub banned: Vec<u32>,
    pub radiant_names: [Option<String>; 5],
    pub dire_names: [Option<String>; 5],
    pub banned_names: Vec<String>,
    pub radiant_score: f32,
    pub dire_score: f32,
    pub radiant_win_prob: f32,
    pub solve_us: f64,
    pub enemy_total_score: f32,
    pub enemy_assignments: [Option<EnemyRoleRecord>; 5],
    pub top_recs: Vec<RecRecord>,
    pub builds: Vec<HeroBuildSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot: Option<ScreenshotCaptureData>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnemyRoleRecord {
    pub hero_id: u32,
    pub hero_name: String,
    pub position: u8,
    pub confidence: f32,
    pub qualified: bool,
    pub alternatives: Vec<(u8, f32)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecRecord {
    pub rank: usize,
    pub hero_id: u32,
    pub hero_name: String,
    pub score: f32,
    pub base_score: f32,
    pub synergy_delta: f32,
    pub counter_delta: f32,
    pub qualified: bool,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildStepRecord {
    pub order: u8,
    pub slug: String,
    pub name: String,
    pub target_min: String,
    pub quantile_range: String,
    pub p25_min: u8,
    pub p50_min: u8,
    pub p75_min: u8,
    pub tag: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeutralTierRecord {
    pub tier: String,
    pub items: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeroBuildSummary {
    pub hero_id: u32,
    pub hero_name: String,
    pub side: String,
    pub position: u8,
    pub summary: String,
    pub lane_matchup_label: String,
    pub lane_tips: Vec<String>,
    pub steps: Vec<BuildStepRecord>,
    pub neutrals: Vec<NeutralTierRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenshotSlotRecord {
    pub slot_idx: usize,
    pub side: String,
    pub slot_num: u8,
    pub hero_id: Option<u32>,
    pub hero_name: String,
    pub confidence: f32,
    pub status: String,
    pub ocr_role: Option<u8>,
    pub ocr_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenshotCaptureData {
    pub image_path: String,
    pub width: u32,
    pub height: u32,
    pub annotated_jpeg_base64: String,
    pub grid_layout_name: Option<String>,
    pub grid_bans: Vec<u32>,
    pub grid_unexplained_gray: Vec<u32>,
    pub grid_red_count: usize,
    pub slots: Vec<ScreenshotSlotRecord>,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftDiffKpis {
    pub total_scenarios: usize,
    pub changed_scenarios: usize,
    pub total_slot_flips: usize,
    pub total_enemy_role_flips: usize,
    pub total_top5_changes: usize,
    pub total_top8_changes: usize,
    pub total_build_changes: usize,
    pub before_avg_solve_us: f64,
    pub after_avg_solve_us: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoleDiffEntry {
    pub hero_id: u32,
    pub hero_name: String,
    pub before_pos: Option<u8>,
    pub after_pos: Option<u8>,
    pub before_conf: f32,
    pub after_conf: f32,
    pub flipped: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecDiffEntry {
    pub hero_id: u32,
    pub hero_name: String,
    pub before_rank: Option<usize>,
    pub after_rank: Option<usize>,
    pub rank_delta: Option<i32>,
    pub before_score: Option<f32>,
    pub after_score: Option<f32>,
    pub score_delta: Option<f32>,
    pub status: String,
    pub after_rec: Option<RecRecord>,
    pub before_rec: Option<RecRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildStepDiff {
    pub slug: String,
    pub name: String,
    pub before_order: Option<u8>,
    pub after_order: Option<u8>,
    pub before_p50: Option<u8>,
    pub after_p50: Option<u8>,
    pub before_range: String,
    pub after_range: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroBuildDiff {
    pub hero_id: u32,
    pub hero_name: String,
    pub side: String,
    pub position: u8,
    pub changed: bool,
    pub order_changed: bool,
    pub timing_changed: bool,
    pub neutral_changed: bool,
    pub step_diffs: Vec<BuildStepDiff>,
    pub before_build: Option<HeroBuildSummary>,
    pub after_build: Option<HeroBuildSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioDiff {
    pub scenario_id: String,
    pub title: String,
    pub description: String,
    pub source: String,
    pub target_pos: u8,
    pub ally_side: String,
    pub presence: String,
    pub changed: bool,
    pub slot_flips: usize,
    pub enemy_role_flips: usize,
    pub top5_changes: usize,
    pub top8_changes: usize,
    pub build_changes: usize,
    pub win_prob_delta_pct: f32,
    pub role_diffs: Vec<RoleDiffEntry>,
    pub rec_diffs: Vec<RecDiffEntry>,
    pub build_diffs: Vec<HeroBuildDiff>,
    pub before: Option<DraftScenarioSnapshot>,
    pub after: Option<DraftScenarioSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftDiffReport {
    pub patch: String,
    pub patch_mismatch: bool,
    pub before_label: String,
    pub after_label: String,
    pub before_bracket: String,
    pub after_bracket: String,
    pub before_only_qualified: bool,
    pub after_only_qualified: bool,
    pub before_sample_matches: u64,
    pub after_sample_matches: u64,
    pub kpis: DraftDiffKpis,
    pub scenarios: Vec<ScenarioDiff>,
}

struct BuiltinScenarioDef {
    id: &'static str,
    title: &'static str,
    description: &'static str,
    target_pos: Position,
    ally_side: Side,
    radiant: [Option<u32>; 5],
    dire: [Option<u32>; 5],
    banned: &'static [u32],
    build_all_ten: bool,
}

#[derive(Debug, Clone)]
struct SnapshotOptions {
    out_path: PathBuf,
    screenshots_dir: Option<PathBuf>,
    bracket: String,
    only_qualified: bool,
    label: Option<String>,
}

/// Entrypoint for `--draft-lab <subcommand> [options]`.
pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "snapshot" => {
            let opts = parse_snapshot_options(&args[1..])?;
            let snap = run_snapshot(&opts)?;
            write_json_pretty(&opts.out_path, &snap)?;
            println!(
                "Draft Lab snapshot ({} / {} / only_qualified={}): {} scenarios, avg {:.1} us -> {}",
                snap.patch,
                snap.bracket,
                snap.only_qualified,
                snap.scenarios.len(),
                snap.avg_solve_us,
                opts.out_path.display()
            );
            for w in &snap.screenshot_warnings {
                println!("  [warn] {w}");
            }
            Ok(())
        }
        "diff" => {
            if args.len() != 4 {
                return Err(
                    "用法: --draft-lab diff <before.json> <after.json> <out_html>".to_string(),
                );
            }
            let before_path = PathBuf::from(&args[1]);
            let after_path = PathBuf::from(&args[2]);
            let out_html = PathBuf::from(&args[3]);
            let before = read_snapshot(&before_path)?;
            let after = read_snapshot(&after_path)?;
            let report = compute_diff(&before, &after);
            let html = generate_diff_html(&report)?;
            if let Some(parent) = out_html.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("创建输出目录失败 {}: {e}", parent.display()))?;
                }
            }
            fs::write(&out_html, html.as_bytes())
                .map_err(|e| format!("写入 HTML 报告失败 {}: {e}", out_html.display()))?;
            println!(
                "Draft Lab diff ({} vs {}): {}/{} changed | roles={} top5={} top8={} builds={} slots={} | {:.1} -> {:.1} us -> {}",
                report.before_label,
                report.after_label,
                report.kpis.changed_scenarios,
                report.kpis.total_scenarios,
                report.kpis.total_enemy_role_flips,
                report.kpis.total_top5_changes,
                report.kpis.total_top8_changes,
                report.kpis.total_build_changes,
                report.kpis.total_slot_flips,
                report.kpis.before_avg_solve_us,
                report.kpis.after_avg_solve_us,
                out_html.display()
            );
            Ok(())
        }
        other => Err(format!(
            "未知子命令 '{other}'。\n用法:\n  --draft-lab snapshot --out <out.json> [--screenshots <dir>] [--bracket DIVINE|ANCIENT|ALL] [--only-qualified true|false] [--label <name>]\n  --draft-lab diff <before.json> <after.json> <out_html>"
        )),
    }
}

fn print_usage() {
    println!(
        "R.O.S.H. Draft Recognition & Solver Diff Lab (Dota 2 {TARGET_DOTA_PATCH})\n\
         \n\
         Subcommands:\n\
         \x20 snapshot --out <out.json> [--screenshots <dir>] [--bracket DIVINE|ANCIENT|ALL] [--only-qualified true|false] [--label <name>]\n\
         \x20     Evaluates the 6 built-in {TARGET_DOTA_PATCH} offline draft/build scenarios (plus optional screenshots).\n\
         \x20 diff <before.json> <after.json> <out_html>\n\
         \x20     Generates a single-file zero-dependency dark interactive HTML comparison report."
    );
}

fn parse_bool_flag(raw: &str, flag: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(format!("无效的 {flag} 值 '{other}'（期望 true|false）")),
    }
}

fn parse_bracket_flag(raw: &str) -> Result<String, String> {
    let norm = raw.trim().to_ascii_uppercase();
    match norm.as_str() {
        "DIVINE" | "ANCIENT" | "ALL" => Ok(norm),
        other => Err(format!(
            "无效的 --bracket 值 '{other}'（期望 DIVINE|ANCIENT|ALL）"
        )),
    }
}

fn parse_snapshot_options(args: &[String]) -> Result<SnapshotOptions, String> {
    let mut out_path: Option<PathBuf> = None;
    let mut screenshots_dir: Option<PathBuf> = None;
    let mut bracket = DEFAULT_BRACKET.to_string();
    let mut only_qualified = true;
    let mut label: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize, name: &str| -> Result<&String, String> {
            args.get(idx + 1)
                .ok_or_else(|| format!("参数 {name} 缺少取值"))
        };
        match flag {
            "--out" => {
                out_path = Some(PathBuf::from(next(i, "--out")?));
                i += 2;
            }
            "--screenshots" => {
                screenshots_dir = Some(PathBuf::from(next(i, "--screenshots")?));
                i += 2;
            }
            "--bracket" => {
                bracket = parse_bracket_flag(next(i, "--bracket")?)?;
                i += 2;
            }
            "--only-qualified" => {
                only_qualified = parse_bool_flag(next(i, "--only-qualified")?, "--only-qualified")?;
                i += 2;
            }
            "--label" => {
                label = Some(next(i, "--label")?.to_string());
                i += 2;
            }
            other => return Err(format!("未知参数 '{other}'")),
        }
    }

    let out_path = out_path.ok_or_else(|| "snapshot 缺少必填参数 --out <out.json>".to_string())?;
    Ok(SnapshotOptions {
        out_path,
        screenshots_dir,
        bracket,
        only_qualified,
        label,
    })
}

fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("创建输出目录失败 {}: {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(value).map_err(|e| format!("序列化 JSON 失败: {e}"))?;
    fs::write(path, json.as_bytes())
        .map_err(|e| format!("写入快照文件失败 {}: {e}", path.display()))
}

fn read_snapshot(path: &Path) -> Result<DraftLabSnapshot, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("读取快照失败 {}: {e}", path.display()))?;
    let snap: DraftLabSnapshot = serde_json::from_str(&raw)
        .map_err(|e| format!("解析快照 JSON 失败 {}: {e}", path.display()))?;
    if snap.patch.trim().is_empty() {
        return Err(format!("快照缺少 patch 字段: {}", path.display()));
    }
    Ok(snap)
}

fn run_snapshot(opts: &SnapshotOptions) -> Result<DraftLabSnapshot, String> {
    let meta_snap = MetaSnapshot::load_bundled()?;
    if meta_snap.patch != TARGET_DOTA_PATCH {
        return Err(format!(
            "内嵌 meta_snapshot 版本不匹配: 期望 {}, 实际 {}",
            TARGET_DOTA_PATCH, meta_snap.patch
        ));
    }
    let (_, bracket_meta) = meta_snap
        .resolve_bracket(&opts.bracket)
        .ok_or_else(|| format!("快照缺少分段 {}", opts.bracket))?;

    let hero_db = HeroDb::load_from_cache();
    let item_db = ItemDb::load_from_cache();
    let role_prior = RolePriorData {
        pos_rates: {
            let rates = meta_snap.pos_rates_map(&opts.bracket);
            if rates.is_empty() {
                hero_db.pos_rates.clone()
            } else {
                rates
            }
        },
        stratz_qualified: meta_snap.qualification_map(&opts.bracket),
        lane_probs: hero_db.lane_probs.clone(),
        role_tags: hero_db.role_tags_map(),
        user_overrides: HashMap::new(),
    };

    let mut scenarios = Vec::new();
    for def in builtin_scenarios_742a() {
        scenarios.push(evaluate_scenario(
            def.id,
            def.title,
            def.description,
            "builtin",
            def.target_pos,
            def.ally_side,
            def.radiant,
            def.dire,
            def.banned,
            def.build_all_ten,
            opts.only_qualified,
            &opts.bracket,
            &meta_snap,
            &hero_db,
            &item_db,
            &role_prior,
            None,
        ));
    }

    let mut screenshot_warnings = Vec::new();
    if let Some(dir) = &opts.screenshots_dir {
        let (shot_scenarios, warnings) = process_screenshots(
            dir,
            opts.only_qualified,
            &opts.bracket,
            &meta_snap,
            &hero_db,
            &item_db,
            &role_prior,
        )?;
        scenarios.extend(shot_scenarios);
        screenshot_warnings.extend(warnings);
    }

    let avg_solve_us = if scenarios.is_empty() {
        0.0
    } else {
        scenarios.iter().map(|s| s.solve_us).sum::<f64>() / scenarios.len() as f64
    };
    let label = opts
        .label
        .clone()
        .unwrap_or_else(|| format!("{}-{}", opts.bracket, TARGET_DOTA_PATCH));

    Ok(DraftLabSnapshot {
        schema_version: SNAPSHOT_SCHEMA_VERSION,
        patch: meta_snap.patch.clone(),
        label,
        bracket: opts.bracket.clone(),
        only_qualified: opts.only_qualified,
        snapshot_source: meta_snap.source.clone(),
        snapshot_sample_matches: bracket_meta.sample_matches,
        avg_solve_us: round1(avg_solve_us),
        screenshot_warnings,
        scenarios,
    })
}

fn builtin_scenarios_742a() -> Vec<BuiltinScenarioDef> {
    vec![
        BuiltinScenarioDef {
            id: "01_pos1_carry_lastpick",
            title: "1号位 Carry 末手补位",
            description: "天辉已锁定 2-5 号位，夜魇暴露 4 人且禁用核心，对比 Carry Top-8 推荐与敌方分路推断。",
            target_pos: Position::Safe,
            ally_side: Side::Radiant,
            radiant: [None, Some(13), Some(2), Some(86), Some(5)],
            dire: [Some(8), Some(17), Some(29), Some(26), None],
            banned: &[1, 44, 46, 93],
            build_all_ten: false,
        },
        BuiltinScenarioDef {
            id: "02_pos2_mid_counter",
            title: "4v4 末手 2号位中单反制",
            description: "敌方夜魇为先知/船长/大鱼/电炎绝手多摇摆阵容，测试中单反制推荐与敌方分路判断。",
            target_pos: Position::Mid,
            ally_side: Side::Radiant,
            radiant: [Some(1), None, Some(29), Some(123), Some(30)],
            dire: [Some(53), Some(23), Some(28), Some(128), None],
            banned: &[13, 17, 74, 39],
            build_all_ten: false,
        },
        BuiltinScenarioDef {
            id: "03_pos3_offlane_flex",
            title: "3号位劣单协同与对抗",
            description: "夜魇视角缺少 3 号位，面对天辉虚空/卡尔/马尔斯/天怒，评估抗压与先手补强。",
            target_pos: Position::Off,
            ally_side: Side::Dire,
            radiant: [Some(41), Some(74), Some(129), Some(101), None],
            dire: [Some(8), Some(39), None, Some(86), Some(64)],
            banned: &[2, 29, 97],
            build_all_ten: false,
        },
        BuiltinScenarioDef {
            id: "04_pos4_5_support_open",
            title: "前两手 5号位辅助开局",
            description: "仅暴露少量双方英雄（拉比克 vs 斧王/电炎绝手），检验低信息开局阶段的先验排序。",
            target_pos: Position::HardSupport,
            ally_side: Side::Radiant,
            radiant: [None, None, None, Some(86), None],
            dire: [None, None, Some(2), Some(128), None],
            banned: &[5, 30, 121, 110],
            build_all_ten: false,
        },
        BuiltinScenarioDef {
            id: "05_ambiguous_enemy_roles",
            title: "敌方 5 强摇摆全局分路推断",
            description: "夜魇 5 人均为 7.42a 多位置摇摆英雄（屠夫/宙斯/死灵法/先知/电炎绝手），压测 P(5,5) 全局求解稳定性。",
            target_pos: Position::Mid,
            ally_side: Side::Radiant,
            radiant: [Some(18), None, Some(2), Some(121), Some(5)],
            dire: [Some(14), Some(22), Some(36), Some(53), Some(128)],
            banned: &[13, 17],
            build_all_ten: false,
        },
        BuiltinScenarioDef {
            id: "06_full_5v5_build_timeline",
            title: "10人满编出装时间轴验证",
            description: "完整 5v5 阵容，验证离线 1→6 出装顺位（P25/P50/P75 时机）、对线期建议与中立物品优选。",
            target_pos: Position::Safe,
            ally_side: Side::Radiant,
            radiant: [Some(1), Some(13), Some(2), Some(86), Some(5)],
            dire: [Some(8), Some(17), Some(29), Some(26), Some(30)],
            banned: &[14, 74, 46, 93],
            build_all_ten: true,
        },
    ]
}

fn display_hero(hero_db: &HeroDb, hero_id: u32) -> String {
    let name = hero_db.hero_name(hero_id);
    if name.trim().is_empty() {
        format!("#{hero_id}")
    } else {
        name
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2_f32(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[allow(clippy::too_many_arguments)]
fn evaluate_scenario(
    id: &str,
    title: &str,
    description: &str,
    source: &str,
    target_pos: Position,
    ally_side: Side,
    radiant: [Option<u32>; 5],
    dire: [Option<u32>; 5],
    banned: &[u32],
    build_all_ten: bool,
    only_qualified: bool,
    bracket: &str,
    meta_snap: &MetaSnapshot,
    hero_db: &HeroDb,
    item_db: &ItemDb,
    role_prior: &RolePriorData,
    screenshot: Option<ScreenshotCaptureData>,
) -> DraftScenarioSnapshot {
    let (ally_slots, enemy_slots) = match ally_side {
        Side::Radiant => (radiant, dire),
        Side::Dire => (dire, radiant),
    };
    let ally_ids: Vec<u32> = ally_slots.iter().flatten().copied().collect();
    let enemy_ids: Vec<u32> = enemy_slots.iter().flatten().copied().collect();

    let t0 = Instant::now();
    let empty_pins = HashMap::new();
    let assignment = solver::infer_enemy_positions(&enemy_ids, &empty_pins, role_prior);
    let eval = meta_snap.evaluate_draft(bracket, radiant, dire, banned, ally_side, hero_db);
    let solve_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

    let enemy_positions_pairs: Vec<(u32, u8)> = assignment
        .slots
        .iter()
        .flatten()
        .map(|a| (a.hero_id, a.position))
        .collect();

    let enemy_assignments: [Option<EnemyRoleRecord>; 5] = std::array::from_fn(|i| {
        assignment.slots[i].as_ref().map(|a| EnemyRoleRecord {
            hero_id: a.hero_id,
            hero_name: display_hero(hero_db, a.hero_id),
            position: a.position,
            confidence: round2_f32(a.confidence),
            qualified: a.qualified,
            alternatives: a
                .alternatives
                .iter()
                .map(|&(p, c)| (p, round2_f32(c)))
                .collect(),
        })
    });

    let raw_recs = &eval.ally_recs[target_pos.index()];
    let mut filtered: Vec<_> = if only_qualified {
        raw_recs.iter().filter(|r| r.qualified).collect()
    } else {
        raw_recs.iter().collect()
    };
    if filtered.is_empty() {
        filtered = raw_recs.iter().collect();
    }
    let top_recs: Vec<RecRecord> = filtered
        .into_iter()
        .take(8)
        .enumerate()
        .map(|(idx, r)| {
            let base_score =
                (meta_snap.base_logit(bracket, r.hero_id) * LOGIT_TO_SCORE_SCALE * 10.0).round()
                    / 10.0;
            let syn_sum: f32 = ally_ids
                .iter()
                .map(|&aid| meta_snap.synergy_delta(bracket, r.hero_id, aid))
                .sum();
            let ctr_sum: f32 = enemy_ids
                .iter()
                .map(|&eid| meta_snap.counter_delta(bracket, r.hero_id, eid))
                .sum();
            let synergy_delta = (syn_sum * LOGIT_TO_SCORE_SCALE * 10.0).round() / 10.0;
            let counter_delta = (ctr_sum * LOGIT_TO_SCORE_SCALE * 10.0).round() / 10.0;
            RecRecord {
                rank: idx + 1,
                hero_id: r.hero_id,
                hero_name: if r.name.trim().is_empty() {
                    display_hero(hero_db, r.hero_id)
                } else {
                    r.name.clone()
                },
                score: r.score.unwrap_or(0.0),
                base_score,
                synergy_delta,
                counter_delta,
                qualified: r.qualified,
                reason: r.reason.clone(),
            }
        })
        .collect();

    let mut builds_out = Vec::new();
    let rad_ids: Vec<u32> = radiant.iter().flatten().copied().collect();
    let dire_ids: Vec<u32> = dire.iter().flatten().copied().collect();

    if build_all_ten {
        for (idx, hid_opt) in radiant.iter().enumerate() {
            if let Some(hid) = hid_opt {
                if let Some(pos) = Position::from_pos_id((idx + 1) as u8) {
                    let opp_pos: Vec<(u32, u8)> = dire
                        .iter()
                        .enumerate()
                        .filter_map(|(di, dh)| dh.map(|id| (id, (di + 1) as u8)))
                        .collect();
                    builds_out.push(build_hero_summary(
                        *hid, "radiant", pos, &rad_ids, &dire_ids, &opp_pos, bracket, meta_snap,
                        hero_db, item_db,
                    ));
                }
            }
        }
        for (idx, hid_opt) in dire.iter().enumerate() {
            if let Some(hid) = hid_opt {
                if let Some(pos) = Position::from_pos_id((idx + 1) as u8) {
                    let opp_pos: Vec<(u32, u8)> = radiant
                        .iter()
                        .enumerate()
                        .filter_map(|(ri, rh)| rh.map(|id| (id, (ri + 1) as u8)))
                        .collect();
                    builds_out.push(build_hero_summary(
                        *hid, "dire", pos, &dire_ids, &rad_ids, &opp_pos, bracket, meta_snap,
                        hero_db, item_db,
                    ));
                }
            }
        }
    } else if source == "builtin" {
        let side_label = match ally_side {
            Side::Radiant => "radiant",
            Side::Dire => "dire",
        };
        for (idx, hid_opt) in ally_slots.iter().enumerate() {
            if let Some(hid) = hid_opt {
                if let Some(pos) = Position::from_pos_id((idx + 1) as u8) {
                    builds_out.push(build_hero_summary(
                        *hid,
                        side_label,
                        pos,
                        &ally_ids,
                        &enemy_ids,
                        &enemy_positions_pairs,
                        bracket,
                        meta_snap,
                        hero_db,
                        item_db,
                    ));
                }
            }
        }
    } else if let Some(first_rec) = top_recs.first() {
        let side_label = match ally_side {
            Side::Radiant => "radiant",
            Side::Dire => "dire",
        };
        builds_out.push(build_hero_summary(
            first_rec.hero_id,
            side_label,
            target_pos,
            &ally_ids,
            &enemy_ids,
            &enemy_positions_pairs,
            bracket,
            meta_snap,
            hero_db,
            item_db,
        ));
    }

    DraftScenarioSnapshot {
        scenario_id: id.to_string(),
        title: title.to_string(),
        description: description.to_string(),
        source: source.to_string(),
        target_pos: target_pos.pos_id(),
        ally_side: match ally_side {
            Side::Radiant => "radiant".to_string(),
            Side::Dire => "dire".to_string(),
        },
        radiant,
        dire,
        banned: banned.to_vec(),
        radiant_names: radiant.map(|o| o.map(|id| display_hero(hero_db, id))),
        dire_names: dire.map(|o| o.map(|id| display_hero(hero_db, id))),
        banned_names: banned.iter().map(|&id| display_hero(hero_db, id)).collect(),
        radiant_score: eval.radiant_score,
        dire_score: eval.dire_score,
        radiant_win_prob: (eval.radiant_win_prob * 10_000.0).round() / 10_000.0,
        solve_us: round1(solve_us),
        enemy_total_score: (assignment.total_score * 100.0).round() / 100.0,
        enemy_assignments,
        top_recs,
        builds: builds_out,
        screenshot,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_hero_summary(
    hero_id: u32,
    side: &str,
    position: Position,
    ally_ids: &[u32],
    enemy_ids: &[u32],
    enemy_positions: &[(u32, u8)],
    bracket: &str,
    meta_snap: &MetaSnapshot,
    hero_db: &HeroDb,
    item_db: &ItemDb,
) -> HeroBuildSummary {
    let report = meta_snap.build_report_for(hero_id, position, bracket, hero_db, item_db);
    let vs_stats = meta_snap.vs_stats_for(hero_id, position, enemy_ids, enemy_positions, hero_db);
    let tips = builds::build_matchup_tips(enemy_ids, position, report.as_ref(), item_db, |id| {
        display_hero(hero_db, id)
    });
    let plan = builds::synthesize_match_plan(
        MatchPlanInputs {
            my_hero_id: hero_id,
            position,
            ally_ids,
            enemy_ids,
            enemy_positions,
            d2pt: report.as_ref(),
            vs_stats: vs_stats.as_ref(),
            tips: &tips,
        },
        item_db,
        |id| display_hero(hero_db, id),
    );

    let mut quantiles: HashMap<String, (u8, u8, u8)> = HashMap::new();
    if let Some(rep) = &report {
        for st in &rep.stats {
            quantiles.insert(st.slug.clone(), (st.p25_min, st.p50_min, st.p75_min));
        }
    }

    let steps: Vec<BuildStepRecord> = plan
        .steps
        .into_iter()
        .take(6)
        .map(|s| {
            let norm = builds::normalize_item_slug(&s.slug);
            let (p25, p50, p75) = quantiles
                .get(&norm)
                .or_else(|| quantiles.get(&s.slug))
                .copied()
                .unwrap_or_else(|| {
                    let m = s
                        .target_min
                        .trim()
                        .trim_end_matches('m')
                        .parse::<u8>()
                        .unwrap_or(0);
                    (m, m, m)
                });
            BuildStepRecord {
                order: s.order,
                slug: norm,
                name: s.zh_name,
                target_min: s.target_min,
                quantile_range: s.quantile_range,
                p25_min: p25,
                p50_min: p50,
                p75_min: p75,
                tag: s.tag,
                reason: s.reason,
            }
        })
        .collect();

    let neutrals: Vec<NeutralTierRecord> = report
        .as_ref()
        .map(|rep| {
            rep.neutrals
                .iter()
                .map(|nt| NeutralTierRecord {
                    tier: nt.tier.clone(),
                    items: nt.items.iter().take(4).map(|it| it.name.clone()).collect(),
                })
                .collect()
        })
        .unwrap_or_default();

    let summary = report
        .as_ref()
        .map(|r| r.summary.clone())
        .unwrap_or_else(|| format!("无 {} 离线出装样本", TARGET_DOTA_PATCH));

    HeroBuildSummary {
        hero_id,
        hero_name: display_hero(hero_db, hero_id),
        side: side.to_string(),
        position: position.pos_id(),
        summary,
        lane_matchup_label: plan.lane_matchup_label,
        lane_tips: plan.lane_tips.into_iter().take(3).collect(),
        steps,
        neutrals,
    }
}

fn process_screenshots(
    dir: &Path,
    only_qualified: bool,
    bracket: &str,
    meta_snap: &MetaSnapshot,
    hero_db: &HeroDb,
    item_db: &ItemDb,
    role_prior: &RolePriorData,
) -> Result<(Vec<DraftScenarioSnapshot>, Vec<String>), String> {
    if !dir.is_dir() {
        return Err(format!("截图目录不存在: {}", dir.display()));
    }
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("读取截图目录失败 {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| {
                        matches!(
                            ext.to_ascii_lowercase().as_str(),
                            "png" | "jpg" | "jpeg" | "webp"
                        )
                    })
                    .unwrap_or(false)
        })
        .collect();
    paths.sort_by_key(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase()
    });

    let mut warnings = Vec::new();
    if paths.is_empty() {
        warnings.push(format!(
            "截图目录 {} 未找到 .png/.jpg/.jpeg/.webp 文件",
            dir.display()
        ));
        return Ok((Vec::new(), warnings));
    }

    let matcher = PortraitMatcher::load_all();
    let has_portrait_templates = matcher.template_vec_count() > 0;
    if !has_portrait_templates {
        warnings.push(
            "未检测到头像模板（vpk_templates/templates/custom_templates），截图模式已降级跳过头像匹配"
                .to_string(),
        );
    }

    let ocr = RoleOcr::new();
    let mut grid_scanner = HeroGridScanner::load(hero_db);
    let has_grid_templates = grid_scanner.has_templates();
    if !has_grid_templates {
        warnings.push(
            "未检测到选人网格模板（<80 个 selection_templates），截图模式已降级跳过禁用网格检测"
                .to_string(),
        );
    }

    let mut out = Vec::with_capacity(paths.len());
    for (idx, path) in paths.iter().enumerate() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("screenshot");
        let img = match image::open(path) {
            Ok(im) => im.to_rgba8(),
            Err(err) => {
                warnings.push(format!("跳过无法解码的截图 {}: {err}", path.display()));
                continue;
            }
        };

        let (rad_p, dir_p, rad_r, dir_r) =
            default_draft_rois_for_resolution(img.width(), img.height());
        let mut notes = Vec::new();
        let mut outcomes: [MatchOutcome; 10] = std::array::from_fn(|_| MatchOutcome::Empty);
        if has_portrait_templates {
            for i in 0..5 {
                let (x, y, w, h) = rad_p[i].to_pixels(img.width(), img.height());
                let crop = crop_imm(&img, x, y, w, h).to_image();
                outcomes[i] = matcher.match_slot_sided(&crop, 1.0, 0.07, 0.46, 0.03);
            }
            for i in 0..5 {
                let (x, y, w, h) = dir_p[i].to_pixels(img.width(), img.height());
                let crop = crop_imm(&img, x, y, w, h).to_image();
                outcomes[5 + i] = matcher.match_slot_sided(&crop, -1.0, 0.07, 0.46, 0.03);
            }
        } else {
            notes.push("缺少头像模板，未执行 10 槽头像匹配".to_string());
        }

        let rad_role_crops: [RgbaImage; 5] = std::array::from_fn(|i| {
            let (x, y, w, h) = rad_r[i].to_pixels(img.width(), img.height());
            crop_imm(&img, x, y, w, h).to_image()
        });
        let dir_role_crops: [RgbaImage; 5] = std::array::from_fn(|i| {
            let (x, y, w, h) = dir_r[i].to_pixels(img.width(), img.height());
            crop_imm(&img, x, y, w, h).to_image()
        });
        let (rad_roles, rad_hits, rad_texts) = ocr.read_team_roles(&rad_role_crops);
        let (dir_roles, dir_hits, dir_texts) = ocr.read_team_roles(&dir_role_crops);
        if rad_hits + dir_hits == 0 {
            notes.push(
                "OCR 未识别到明确位置标签（可能非天梯位置选择界面或无可用语言包）".to_string(),
            );
        }

        let prov_ban_set = HashSet::new();
        let (prov_ids, _) = PortraitMatcher::resolve_10_slots(&outcomes, &prov_ban_set, 0.46, 0.03);
        let picked_set: HashSet<u32> = prov_ids.iter().flatten().copied().collect();
        let unknown_count = outcomes
            .iter()
            .filter(|o| matches!(o, MatchOutcome::Unknown { .. }))
            .count();

        let grid_rect = adapt_16x9_rect_to_aspect(
            GRID_CAPTURE_RECT,
            img.width(),
            img.height(),
            HudAnchor::Center,
        );
        let grid_out = if has_grid_templates {
            grid_scanner.reset_draft();
            let (gx, gy, gw, gh) = grid_rect.to_pixels(img.width(), img.height());
            let grid_crop = crop_imm(&img, gx, gy, gw, gh).to_image();
            // Confirm single-frame red (2-frame streak) and gray (3-frame streak) bans cleanly.
            let _ = grid_scanner.scan_grid_crop(&grid_crop, grid_rect, &picked_set, unknown_count);
            let _ = grid_scanner.scan_grid_crop(&grid_crop, grid_rect, &picked_set, unknown_count);
            grid_scanner.scan_grid_crop(&grid_crop, grid_rect, &picked_set, unknown_count)
        } else {
            notes.push("缺少网格模板，未执行禁用网格扫描".to_string());
            Default::default()
        };

        let ban_set: HashSet<u32> = grid_out.banned_heroes.iter().copied().collect();
        let (resolved_ids, resolved_confs) =
            PortraitMatcher::resolve_10_slots(&outcomes, &ban_set, 0.46, 0.03);

        let mut radiant = [None; 5];
        let mut dire = [None; 5];
        radiant.copy_from_slice(&resolved_ids[0..5]);
        dire.copy_from_slice(&resolved_ids[5..10]);

        let mut slots = Vec::with_capacity(10);
        for i in 0..10 {
            let side = if i < 5 { "radiant" } else { "dire" };
            let slot_num = (i % 5 + 1) as u8;
            let (ocr_role, ocr_text) = if i < 5 {
                (
                    rad_roles[i].map(|p| p.pos_id()),
                    rad_texts[i].trim().to_string(),
                )
            } else {
                (
                    dir_roles[i - 5].map(|p| p.pos_id()),
                    dir_texts[i - 5].trim().to_string(),
                )
            };
            let status = match &outcomes[i] {
                _ if resolved_ids[i].is_some() => "matched",
                MatchOutcome::Hovered { .. } => "hovered",
                MatchOutcome::Unknown { .. } => "unknown",
                MatchOutcome::Empty => "empty",
                MatchOutcome::Matched { .. } => "unknown",
            };
            let hero_name = resolved_ids[i]
                .map(|id| display_hero(hero_db, id))
                .unwrap_or_default();
            slots.push(ScreenshotSlotRecord {
                slot_idx: i,
                side: side.to_string(),
                slot_num,
                hero_id: resolved_ids[i],
                hero_name,
                confidence: round2_f32(resolved_confs[i]),
                status: status.to_string(),
                ocr_role,
                ocr_text,
            });
        }

        let annotated_b64 = encode_annotated_jpeg_b64(
            &img,
            &rad_p,
            &dir_p,
            &rad_r,
            &dir_r,
            grid_rect,
            &slots,
            grid_out.layout_name.as_deref(),
            grid_out.banned_heroes.len(),
            grid_out.red_banned_count,
        )?;

        let capture_data = ScreenshotCaptureData {
            image_path: path.display().to_string(),
            width: img.width(),
            height: img.height(),
            annotated_jpeg_base64: annotated_b64,
            grid_layout_name: grid_out.layout_name.clone(),
            grid_bans: grid_out.banned_heroes.clone(),
            grid_unexplained_gray: grid_out.unexplained_gray_heroes.clone(),
            grid_red_count: grid_out.red_banned_count,
            slots,
            notes,
        };

        let scen_id = format!("shot_{:02}_{}", idx + 1, sanitize_id(stem));
        let title = format!("截图 #{:02}: {}", idx + 1, stem);
        let desc = format!(
            "真实选人截图 {}x{} · 识别 {}/10 英雄 · 网格禁用 {} 个",
            img.width(),
            img.height(),
            resolved_ids.iter().flatten().count(),
            grid_out.banned_heroes.len()
        );
        out.push(evaluate_scenario(
            &scen_id,
            &title,
            &desc,
            "screenshot",
            Position::Mid,
            Side::Radiant,
            radiant,
            dire,
            &grid_out.banned_heroes,
            false,
            only_qualified,
            bracket,
            meta_snap,
            hero_db,
            item_db,
            role_prior,
            Some(capture_data),
        ));
    }

    Ok((out, warnings))
}

fn sanitize_id(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn encode_annotated_jpeg_b64(
    src: &RgbaImage,
    rad_p: &[NormRect; 5],
    dir_p: &[NormRect; 5],
    rad_r: &[NormRect; 5],
    dir_r: &[NormRect; 5],
    grid_rect: NormRect,
    slots: &[ScreenshotSlotRecord],
    grid_layout: Option<&str>,
    grid_ban_count: usize,
    grid_red_count: usize,
) -> Result<String, String> {
    let mut canvas = if src.width() > MAX_PREVIEW_WIDTH {
        let new_h = ((src.height() as f64 * MAX_PREVIEW_WIDTH as f64) / src.width() as f64)
            .round()
            .max(1.0) as u32;
        resize(src, MAX_PREVIEW_WIDTH, new_h, FilterType::Triangle)
    } else {
        src.clone()
    };
    let cw = canvas.width();
    let ch = canvas.height();

    // Draw HeroGrid capture region outline
    let (gx, gy, gw, gh) = grid_rect.to_pixels(cw, ch);
    draw_rect_outline(&mut canvas, gx, gy, gw, gh, Rgba([56, 189, 248, 255]), 2);
    let grid_badge = format!(
        "GRID {} BAN:{} RED:{}",
        grid_layout.unwrap_or("OFF"),
        grid_ban_count,
        grid_red_count
    );
    draw_ascii_badge(
        &mut canvas,
        gx + 4,
        gy + 4,
        &grid_badge,
        Rgba([56, 189, 248, 255]),
    );

    for (i, slot) in slots.iter().enumerate() {
        let (pr, rr) = if i < 5 {
            (rad_p[i], rad_r[i])
        } else {
            (dir_p[i - 5], dir_r[i - 5])
        };
        let color = match slot.status.as_str() {
            "matched" => Rgba([52, 211, 153, 255]),
            "hovered" => Rgba([251, 191, 36, 255]),
            "unknown" => Rgba([244, 63, 94, 255]),
            _ => Rgba([148, 163, 184, 220]),
        };
        let (px, py, pw, ph) = pr.to_pixels(cw, ch);
        draw_rect_outline(&mut canvas, px, py, pw, ph, color, 2);
        let top_label = match slot.hero_id {
            Some(id) => format!("#{} {:.2}", id, slot.confidence),
            None => slot.status.to_ascii_uppercase(),
        };
        draw_ascii_badge(
            &mut canvas,
            px,
            py.saturating_add(ph + 2),
            &top_label,
            color,
        );

        let (rx, ry, rw, rh) = rr.to_pixels(cw, ch);
        draw_rect_outline(&mut canvas, rx, ry, rw, rh, Rgba([167, 139, 250, 230]), 1);
        if let Some(pos) = slot.ocr_role {
            draw_ascii_badge(
                &mut canvas,
                rx,
                ry.saturating_add(rh + 2),
                &format!("P{pos}"),
                Rgba([167, 139, 250, 255]),
            );
        }
    }

    let rgb = image::DynamicImage::ImageRgba8(canvas).to_rgb8();
    let mut jpeg_buf = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg_buf, 82);
    encoder
        .encode_image(&rgb)
        .map_err(|e| format!("JPEG 编码失败: {e}"))?;
    Ok(BASE64_STD.encode(&jpeg_buf))
}

fn draw_rect_outline(
    img: &mut RgbaImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    color: Rgba<u8>,
    thickness: u32,
) {
    if w == 0 || h == 0 || img.width() == 0 || img.height() == 0 {
        return;
    }
    let max_x = img.width() - 1;
    let max_y = img.height() - 1;
    let x0 = x.min(max_x);
    let y0 = y.min(max_y);
    let x1 = x.saturating_add(w.saturating_sub(1)).min(max_x);
    let y1 = y.saturating_add(h.saturating_sub(1)).min(max_y);
    for t in 0..thickness {
        let ty_top = y0.saturating_add(t).min(y1);
        let ty_bot = y1.saturating_sub(t).max(y0);
        for px in x0..=x1 {
            img.put_pixel(px, ty_top, color);
            img.put_pixel(px, ty_bot, color);
        }
        let tx_left = x0.saturating_add(t).min(x1);
        let tx_right = x1.saturating_sub(t).max(x0);
        for py in y0..=y1 {
            img.put_pixel(tx_left, py, color);
            img.put_pixel(tx_right, py, color);
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0x00; 7],
    }
}

fn draw_ascii_badge(img: &mut RgbaImage, x: u32, y: u32, text: &str, fg: Rgba<u8>) {
    let chars: Vec<char> = text.chars().take(24).collect();
    if chars.is_empty() || img.width() == 0 || img.height() == 0 {
        return;
    }
    let bw = (chars.len() as u32) * 6 + 4;
    let bh = 11u32;
    for dy in 0..bh {
        let py = y.saturating_add(dy);
        if py >= img.height() {
            break;
        }
        for dx in 0..bw {
            let px = x.saturating_add(dx);
            if px >= img.width() {
                break;
            }
            img.put_pixel(px, py, Rgba([8, 12, 20, 230]));
        }
    }
    for (ci, ch) in chars.into_iter().enumerate() {
        let rows = glyph_5x7(ch);
        let gx = x.saturating_add(2 + (ci as u32) * 6);
        for (ry, bits) in rows.iter().enumerate() {
            let py = y.saturating_add(2 + ry as u32);
            if py >= img.height() {
                break;
            }
            for rx in 0..5u32 {
                if (bits & (1 << (4 - rx))) != 0 {
                    let px = gx.saturating_add(rx);
                    if px < img.width() {
                        img.put_pixel(px, py, fg);
                    }
                }
            }
        }
    }
}

pub fn compute_diff(before: &DraftLabSnapshot, after: &DraftLabSnapshot) -> DraftDiffReport {
    let mut order: Vec<String> = Vec::new();
    let mut b_map: HashMap<&str, &DraftScenarioSnapshot> = HashMap::new();
    let mut a_map: HashMap<&str, &DraftScenarioSnapshot> = HashMap::new();
    for s in &before.scenarios {
        order.push(s.scenario_id.clone());
        b_map.insert(s.scenario_id.as_str(), s);
    }
    for s in &after.scenarios {
        if !b_map.contains_key(s.scenario_id.as_str()) {
            order.push(s.scenario_id.clone());
        }
        a_map.insert(s.scenario_id.as_str(), s);
    }

    let mut scenarios = Vec::with_capacity(order.len());
    let mut changed_scenarios = 0usize;
    let mut total_slot_flips = 0usize;
    let mut total_enemy_role_flips = 0usize;
    let mut total_top5_changes = 0usize;
    let mut total_top8_changes = 0usize;
    let mut total_build_changes = 0usize;

    for sid in order {
        let b_opt = b_map.get(sid.as_str()).copied();
        let a_opt = a_map.get(sid.as_str()).copied();
        let diff = match (b_opt, a_opt) {
            (Some(b), Some(a)) => diff_scenario_pair(b, a),
            (Some(b), None) => ScenarioDiff {
                scenario_id: b.scenario_id.clone(),
                title: b.title.clone(),
                description: b.description.clone(),
                source: b.source.clone(),
                target_pos: b.target_pos,
                ally_side: b.ally_side.clone(),
                presence: "only_before".to_string(),
                changed: true,
                slot_flips: 0,
                enemy_role_flips: 0,
                top5_changes: b.top_recs.iter().take(5).count(),
                top8_changes: b.top_recs.len(),
                build_changes: b.builds.len(),
                win_prob_delta_pct: 0.0,
                role_diffs: Vec::new(),
                rec_diffs: Vec::new(),
                build_diffs: Vec::new(),
                before: Some(b.clone()),
                after: None,
            },
            (None, Some(a)) => ScenarioDiff {
                scenario_id: a.scenario_id.clone(),
                title: a.title.clone(),
                description: a.description.clone(),
                source: a.source.clone(),
                target_pos: a.target_pos,
                ally_side: a.ally_side.clone(),
                presence: "only_after".to_string(),
                changed: true,
                slot_flips: 0,
                enemy_role_flips: 0,
                top5_changes: a.top_recs.iter().take(5).count(),
                top8_changes: a.top_recs.len(),
                build_changes: a.builds.len(),
                win_prob_delta_pct: 0.0,
                role_diffs: Vec::new(),
                rec_diffs: Vec::new(),
                build_diffs: Vec::new(),
                before: None,
                after: Some(a.clone()),
            },
            (None, None) => continue,
        };

        if diff.changed {
            changed_scenarios += 1;
        }
        total_slot_flips += diff.slot_flips;
        total_enemy_role_flips += diff.enemy_role_flips;
        total_top5_changes += diff.top5_changes;
        total_top8_changes += diff.top8_changes;
        total_build_changes += diff.build_changes;
        scenarios.push(diff);
    }

    let total_scenarios = scenarios.len();
    DraftDiffReport {
        patch: if before.patch == after.patch {
            after.patch.clone()
        } else {
            format!("{} -> {}", before.patch, after.patch)
        },
        patch_mismatch: before.patch != after.patch,
        before_label: before.label.clone(),
        after_label: after.label.clone(),
        before_bracket: before.bracket.clone(),
        after_bracket: after.bracket.clone(),
        before_only_qualified: before.only_qualified,
        after_only_qualified: after.only_qualified,
        before_sample_matches: before.snapshot_sample_matches,
        after_sample_matches: after.snapshot_sample_matches,
        kpis: DraftDiffKpis {
            total_scenarios,
            changed_scenarios,
            total_slot_flips,
            total_enemy_role_flips,
            total_top5_changes,
            total_top8_changes,
            total_build_changes,
            before_avg_solve_us: before.avg_solve_us,
            after_avg_solve_us: after.avg_solve_us,
        },
        scenarios,
    }
}

fn diff_scenario_pair(b: &DraftScenarioSnapshot, a: &DraftScenarioSnapshot) -> ScenarioDiff {
    let slot_flips = match (&b.screenshot, &a.screenshot) {
        (Some(bs), Some(as_)) => (0..10)
            .filter(|&i| {
                bs.slots.get(i).and_then(|s| s.hero_id) != as_.slots.get(i).and_then(|s| s.hero_id)
            })
            .count(),
        _ => 0,
    };

    let (role_diffs, enemy_role_flips) =
        diff_enemy_roles(&b.enemy_assignments, &a.enemy_assignments);
    let (rec_diffs, top5_changes, top8_changes) = diff_recs(&b.top_recs, &a.top_recs);
    let (build_diffs, build_changes) = diff_builds(&b.builds, &a.builds);
    let win_prob_delta_pct =
        (((a.radiant_win_prob - b.radiant_win_prob) * 100.0) * 10.0).round() / 10.0;

    let changed = slot_flips > 0
        || enemy_role_flips > 0
        || top5_changes > 0
        || top8_changes > 0
        || build_changes > 0
        || win_prob_delta_pct.abs() >= 0.05;

    ScenarioDiff {
        scenario_id: a.scenario_id.clone(),
        title: a.title.clone(),
        description: a.description.clone(),
        source: a.source.clone(),
        target_pos: a.target_pos,
        ally_side: a.ally_side.clone(),
        presence: "both".to_string(),
        changed,
        slot_flips,
        enemy_role_flips,
        top5_changes,
        top8_changes,
        build_changes,
        win_prob_delta_pct,
        role_diffs,
        rec_diffs,
        build_diffs,
        before: Some(b.clone()),
        after: Some(a.clone()),
    }
}

fn diff_enemy_roles(
    before: &[Option<EnemyRoleRecord>; 5],
    after: &[Option<EnemyRoleRecord>; 5],
) -> (Vec<RoleDiffEntry>, usize) {
    let mut b_by_hero: BTreeMap<u32, &EnemyRoleRecord> = BTreeMap::new();
    let mut a_by_hero: BTreeMap<u32, &EnemyRoleRecord> = BTreeMap::new();
    for e in before.iter().flatten() {
        b_by_hero.insert(e.hero_id, e);
    }
    for e in after.iter().flatten() {
        a_by_hero.insert(e.hero_id, e);
    }
    let mut keys: Vec<u32> = b_by_hero.keys().chain(a_by_hero.keys()).copied().collect();
    keys.sort_unstable();
    keys.dedup();

    let mut out = Vec::with_capacity(keys.len());
    let mut flips = 0usize;
    for hid in keys {
        let b_e = b_by_hero.get(&hid).copied();
        let a_e = a_by_hero.get(&hid).copied();
        let bp = b_e.map(|e| e.position);
        let ap = a_e.map(|e| e.position);
        let flipped = bp != ap;
        if flipped {
            flips += 1;
        }
        out.push(RoleDiffEntry {
            hero_id: hid,
            hero_name: a_e
                .or(b_e)
                .map(|e| e.hero_name.clone())
                .unwrap_or_else(|| format!("#{hid}")),
            before_pos: bp,
            after_pos: ap,
            before_conf: b_e.map(|e| e.confidence).unwrap_or(0.0),
            after_conf: a_e.map(|e| e.confidence).unwrap_or(0.0),
            flipped,
        });
    }
    out.sort_by_key(|r| (r.after_pos.or(r.before_pos).unwrap_or(9), r.hero_id));
    (out, flips)
}

fn diff_recs(before: &[RecRecord], after: &[RecRecord]) -> (Vec<RecDiffEntry>, usize, usize) {
    let b_map: HashMap<u32, &RecRecord> = before.iter().map(|r| (r.hero_id, r)).collect();
    let a_map: HashMap<u32, &RecRecord> = after.iter().map(|r| (r.hero_id, r)).collect();

    let mut hero_order: Vec<u32> = Vec::new();
    for r in after {
        hero_order.push(r.hero_id);
    }
    for r in before {
        if !a_map.contains_key(&r.hero_id) {
            hero_order.push(r.hero_id);
        }
    }

    let mut out = Vec::with_capacity(hero_order.len());
    let mut top5_changes = 0usize;
    let mut top8_changes = 0usize;

    for hid in hero_order {
        let b_opt = b_map.get(&hid).copied();
        let a_opt = a_map.get(&hid).copied();
        let br = b_opt.map(|r| r.rank);
        let ar = a_opt.map(|r| r.rank);
        let rank_delta = match (br, ar) {
            (Some(b_r), Some(a_r)) => Some(b_r as i32 - a_r as i32),
            _ => None,
        };
        let score_delta = match (b_opt, a_opt) {
            (Some(b_r), Some(a_r)) => Some(((a_r.score - b_r.score) * 10.0).round() / 10.0),
            _ => None,
        };
        let status = match (br, ar) {
            (None, Some(_)) => "new",
            (Some(_), None) => "dropped",
            (Some(b_r), Some(a_r)) if a_r < b_r => "up",
            (Some(b_r), Some(a_r)) if a_r > b_r => "down",
            _ => "same",
        };
        let in_b5 = br.map(|r| r <= 5).unwrap_or(false);
        let in_a5 = ar.map(|r| r <= 5).unwrap_or(false);
        if (in_b5 || in_a5) && br != ar {
            top5_changes += 1;
        }
        if br != ar {
            top8_changes += 1;
        }
        out.push(RecDiffEntry {
            hero_id: hid,
            hero_name: a_opt
                .or(b_opt)
                .map(|r| r.hero_name.clone())
                .unwrap_or_else(|| format!("#{hid}")),
            before_rank: br,
            after_rank: ar,
            rank_delta,
            before_score: b_opt.map(|r| r.score),
            after_score: a_opt.map(|r| r.score),
            score_delta,
            status: status.to_string(),
            after_rec: a_opt.cloned(),
            before_rec: b_opt.cloned(),
        });
    }
    (out, top5_changes, top8_changes)
}

fn diff_builds(
    before: &[HeroBuildSummary],
    after: &[HeroBuildSummary],
) -> (Vec<HeroBuildDiff>, usize) {
    let b_map: HashMap<(u32, u8), &HeroBuildSummary> = before
        .iter()
        .map(|b| ((b.hero_id, b.position), b))
        .collect();
    let a_map: HashMap<(u32, u8), &HeroBuildSummary> =
        after.iter().map(|b| ((b.hero_id, b.position), b)).collect();

    let mut keys: Vec<(u32, u8)> = Vec::new();
    for b in after {
        keys.push((b.hero_id, b.position));
    }
    for b in before {
        let k = (b.hero_id, b.position);
        if !a_map.contains_key(&k) {
            keys.push(k);
        }
    }

    let mut diffs = Vec::with_capacity(keys.len());
    let mut changed_count = 0usize;

    for key in keys {
        let b_opt = b_map.get(&key).copied();
        let a_opt = a_map.get(&key).copied();
        let (order_changed, timing_changed, neutral_changed, step_diffs) = match (b_opt, a_opt) {
            (Some(b), Some(a)) => {
                let b_steps: HashMap<&str, &BuildStepRecord> =
                    b.steps.iter().map(|s| (s.slug.as_str(), s)).collect();
                let a_steps: HashMap<&str, &BuildStepRecord> =
                    a.steps.iter().map(|s| (s.slug.as_str(), s)).collect();
                let mut slug_order: Vec<&str> = Vec::new();
                for s in &a.steps {
                    slug_order.push(s.slug.as_str());
                }
                for s in &b.steps {
                    if !a_steps.contains_key(s.slug.as_str()) {
                        slug_order.push(s.slug.as_str());
                    }
                }
                let mut order_ch = false;
                let mut time_ch = false;
                let mut s_diffs = Vec::with_capacity(slug_order.len());
                for slug in slug_order {
                    let bs = b_steps.get(slug).copied();
                    let as_ = a_steps.get(slug).copied();
                    let bo = bs.map(|s| s.order);
                    let ao = as_.map(|s| s.order);
                    let bp = bs.map(|s| s.p50_min);
                    let ap = as_.map(|s| s.p50_min);
                    let st = match (bs, as_) {
                        (None, Some(_)) => {
                            order_ch = true;
                            "new"
                        }
                        (Some(_), None) => {
                            order_ch = true;
                            "dropped"
                        }
                        (Some(_), Some(_)) if bo != ao => {
                            order_ch = true;
                            if bp != ap {
                                time_ch = true;
                            }
                            "moved"
                        }
                        (Some(b0), Some(a0))
                            if b0.p25_min != a0.p25_min
                                || b0.p50_min != a0.p50_min
                                || b0.p75_min != a0.p75_min =>
                        {
                            time_ch = true;
                            "timing"
                        }
                        _ => "same",
                    };
                    s_diffs.push(BuildStepDiff {
                        slug: slug.to_string(),
                        name: as_
                            .or(bs)
                            .map(|s| s.name.clone())
                            .unwrap_or_else(|| slug.to_string()),
                        before_order: bo,
                        after_order: ao,
                        before_p50: bp,
                        after_p50: ap,
                        before_range: bs.map(|s| s.quantile_range.clone()).unwrap_or_default(),
                        after_range: as_.map(|s| s.quantile_range.clone()).unwrap_or_default(),
                        status: st.to_string(),
                    });
                }
                let neut_ch = b.neutrals != a.neutrals;
                (order_ch, time_ch, neut_ch, s_diffs)
            }
            (Some(_), None) | (None, Some(_)) => (true, false, false, Vec::new()),
            (None, None) => continue,
        };

        let changed = order_changed || timing_changed || neutral_changed;
        if changed {
            changed_count += 1;
        }
        let sample = a_opt.or(b_opt).unwrap();
        diffs.push(HeroBuildDiff {
            hero_id: key.0,
            hero_name: sample.hero_name.clone(),
            side: sample.side.clone(),
            position: key.1,
            changed,
            order_changed,
            timing_changed,
            neutral_changed,
            step_diffs,
            before_build: b_opt.cloned(),
            after_build: a_opt.cloned(),
        });
    }
    (diffs, changed_count)
}

pub(crate) fn generate_diff_html(report: &DraftDiffReport) -> Result<String, String> {
    let raw_json =
        serde_json::to_string(report).map_err(|e| format!("序列化 DraftDiffReport 失败: {e}"))?;
    let safe_json = raw_json.replace("</", "<\\/");

    let html = format!(
        r##"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>R.O.S.H. Draft &amp; Solver Diff Lab — Dota 2 {patch}</title>
<style>
  :root {{
    --bg: #080c14;
    --panel: #0f172a;
    --panel-2: #162033;
    --border: rgba(148, 163, 184, 0.18);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f43f5e;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei UI", sans-serif;
  }}
  .app {{
    display: grid;
    grid-template-rows: auto 1fr;
    height: 100vh;
    overflow: hidden;
  }}
  .topbar {{
    padding: 12px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .brand-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .brand-row h1 {{
    margin: 0;
    font-size: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: rgba(15, 23, 42, 0.8);
    color: var(--muted);
  }}
  .pill.patch {{ color: var(--accent); border-color: rgba(56, 189, 248, 0.45); background: rgba(56, 189, 248, 0.12); }}
  .pill.ok {{ color: var(--ok); border-color: rgba(52, 211, 153, 0.4); background: rgba(52, 211, 153, 0.1); }}
  .pill.warn {{ color: var(--warn); border-color: rgba(251, 191, 36, 0.4); background: rgba(251, 191, 36, 0.1); }}
  .pill.danger {{ color: var(--danger); border-color: rgba(244, 63, 94, 0.45); background: rgba(244, 63, 94, 0.12); }}
  .pill.purple {{ color: var(--purple); border-color: rgba(167, 139, 250, 0.45); background: rgba(167, 139, 250, 0.12); }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 8px;
  }}
  .kpi {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }}
  .kpi .k {{ font-size: 11px; color: var(--muted); }}
  .kpi .v {{ font-size: 17px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .workspace {{
    display: grid;
    grid-template-columns: 290px 1fr;
    min-height: 0;
    overflow: hidden;
  }}
  .sidebar {{
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}
  .filter-bar {{
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }}
  .filter-bar label {{ display: flex; align-items: center; gap: 6px; cursor: pointer; color: var(--text); }}
  .scen-list {{
    overflow-y: auto;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .scen-item {{
    padding: 9px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: rgba(22, 32, 51, 0.55);
    cursor: pointer;
    text-align: left;
    color: var(--text);
  }}
  .scen-item:hover {{ border-color: rgba(56, 189, 248, 0.5); }}
  .scen-item.active {{ border-color: var(--accent); background: rgba(56, 189, 248, 0.14); }}
  .scen-item.changed {{ border-left: 3px solid var(--warn); }}
  .scen-item .sid {{ font-size: 11px; color: var(--muted); font-family: ui-monospace, Consolas, monospace; }}
  .scen-item .stitle {{ font-size: 13px; font-weight: 600; margin: 2px 0 4px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .main {{
    overflow-y: auto;
    padding: 16px 20px 28px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }}
  .card h2 {{
    margin: 0 0 10px;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .split-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  .side-box {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
  }}
  .side-head {{
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    letter-spacing: 0.4px;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
  }}
  .roster-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 6px;
    border-radius: 6px;
    font-size: 12px;
    margin-bottom: 3px;
    background: rgba(15, 23, 42, 0.55);
  }}
  .roster-row.flipped {{
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(244, 63, 94, 0.45);
  }}
  .roster-row.after-flipped {{
    background: rgba(52, 211, 153, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.4);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    padding: 6px 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    text-align: left;
  }}
  th {{ color: var(--muted); font-weight: 600; }}
  tr.row-new {{ background: rgba(52, 211, 153, 0.1); }}
  tr.row-dropped {{ background: rgba(244, 63, 94, 0.1); opacity: 0.85; }}
  tr.row-up td.delta {{ color: var(--ok); font-weight: 700; }}
  tr.row-down td.delta {{ color: var(--danger); font-weight: 700; }}
  .shot-img {{
    width: 100%;
    border-radius: 6px;
    border: 1px solid var(--border);
    display: block;
  }}
  .build-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 10px;
  }}
  .build-card {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
  }}
  .build-card.changed {{ border-color: rgba(251, 191, 36, 0.55); }}
  .step-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    padding: 4px 6px;
    border-radius: 5px;
    margin-bottom: 3px;
    background: rgba(15, 23, 42, 0.5);
  }}
  .step-row.moved, .step-row.timing, .step-row.new {{
    background: rgba(251, 191, 36, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.35);
  }}
  .step-row.dropped {{
    background: rgba(244, 63, 94, 0.14);
    text-decoration: line-through;
  }}
  .muted {{ color: var(--muted); }}
  .mono {{ font-family: ui-monospace, Consolas, monospace; }}
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand-row">
      <h1>
        <span>R.O.S.H. Draft &amp; Solver Diff Lab</span>
        <span class="pill patch">Dota 2 {patch}</span>
        <span id="patchWarn" class="pill danger" style="display:none;">Patch Mismatch</span>
      </h1>
      <div class="badges" id="runMeta"></div>
    </div>
    <div class="kpis" id="kpiBar"></div>
  </header>
  <div class="workspace">
    <aside class="sidebar">
      <div class="filter-bar">
        <label><input type="checkbox" id="onlyChanged" /> 仅变化场景</label>
        <span class="muted">← / → 切换</span>
      </div>
      <div class="scen-list" id="scenList"></div>
    </aside>
    <main class="main" id="stage"></main>
  </div>
</div>
<script>
const REPORT = {json_blob};
let activeId = null;
let onlyChanged = false;

function esc(v) {{
  return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}}

function fmtNum(v, digits = 1) {{
  if (v === null || v === undefined || Number.isNaN(v)) return '-';
  return Number(v).toFixed(digits);
}}

function fmtSigned(v, digits = 1) {{
  if (v === null || v === undefined || Number.isNaN(v)) return '-';
  const n = Number(v);
  return (n > 0 ? '+' : '') + n.toFixed(digits);
}}

function sortedScenarios() {{
  const list = [...REPORT.scenarios];
  list.sort((a, b) => (b.changed ? 1 : 0) - (a.changed ? 1 : 0) || a.scenario_id.localeCompare(b.scenario_id));
  return onlyChanged ? list.filter(s => s.changed) : list;
}}

function initHeader() {{
  if (REPORT.patch_mismatch) document.getElementById('patchWarn').style.display = 'inline-flex';
  document.getElementById('runMeta').innerHTML = [
    `<span class="pill">BEFORE: ${{esc(REPORT.before_label)}} (${{esc(REPORT.before_bracket)}}, q=${{REPORT.before_only_qualified ? 1 : 0}}, ${{REPORT.before_sample_matches}}场)</span>`,
    `<span class="pill ok">AFTER: ${{esc(REPORT.after_label)}} (${{esc(REPORT.after_bracket)}}, q=${{REPORT.after_only_qualified ? 1 : 0}}, ${{REPORT.after_sample_matches}}场)</span>`
  ].join('');
  const k = REPORT.kpis;
  const items = [
    ['场景总数', k.total_scenarios, ''],
    ['变化场景数', `${{k.changed_scenarios}} / ${{k.total_scenarios}}`, k.changed_scenarios > 0 ? 'color:var(--warn)' : 'color:var(--ok)'],
    ['敌方分路翻转', k.total_enemy_role_flips, k.total_enemy_role_flips > 0 ? 'color:var(--danger)' : ''],
    ['Top-5 变动', k.total_top5_changes, k.total_top5_changes > 0 ? 'color:var(--accent)' : ''],
    ['出装变动', k.total_build_changes, k.total_build_changes > 0 ? 'color:var(--purple)' : ''],
    ['平均求解耗时 (us)', `${{fmtNum(k.before_avg_solve_us)}} → ${{fmtNum(k.after_avg_solve_us)}}`, '']
  ];
  if (k.total_slot_flips > 0) {{
    items.splice(2, 0, ['槽位识别翻转', k.total_slot_flips, 'color:var(--danger)']);
  }}
  document.getElementById('kpiBar').innerHTML = items.map(([label, val, style]) =>
    `<div class="kpi"><div class="k">${{esc(label)}}</div><div class="v" style="${{style}}">${{esc(val)}}</div></div>`
  ).join('');
}}

function renderSidebar() {{
  const list = sortedScenarios();
  if (!list.length) {{
    document.getElementById('scenList').innerHTML = '<div class="muted" style="padding:12px;">无匹配场景</div>';
    document.getElementById('stage').innerHTML = '<div class="card">当前筛选条件下没有变化场景。</div>';
    return;
  }}
  if (!activeId || !list.some(s => s.scenario_id === activeId)) {{
    activeId = list[0].scenario_id;
  }}
  document.getElementById('scenList').innerHTML = list.map(s => {{
    const badges = [];
    if (s.slot_flips > 0) badges.push(`<span class="pill danger">SLOT ${{s.slot_flips}}</span>`);
    if (s.enemy_role_flips > 0) badges.push(`<span class="pill danger">ROLE ${{s.enemy_role_flips}}</span>`);
    if (s.top5_changes > 0) badges.push(`<span class="pill patch">TOP5 ${{s.top5_changes}}</span>`);
    if (s.build_changes > 0) badges.push(`<span class="pill purple">BUILD ${{s.build_changes}}</span>`);
    if (Math.abs(s.win_prob_delta_pct) >= 0.05) badges.push(`<span class="pill warn">WR ${{fmtSigned(s.win_prob_delta_pct)}}%</span>`);
    if (!badges.length) badges.push('<span class="pill ok">UNCHANGED</span>');
    return `<button class="scen-item ${{s.scenario_id === activeId ? 'active' : ''}} ${{s.changed ? 'changed' : ''}}" data-id="${{esc(s.scenario_id)}}">
      <div class="sid">${{esc(s.scenario_id)}}</div>
      <div class="stitle">${{esc(s.title)}}</div>
      <div class="badges">${{badges.join('')}}</div>
    </button>`;
  }}).join('');
  for (const btn of document.querySelectorAll('.scen-item')) {{
    btn.addEventListener('click', () => {{
      activeId = btn.dataset.id;
      renderSidebar();
      renderStage();
    }});
  }}
  renderStage();
}}

function renderScreenshotCard(s) {{
  const bs = s.before && s.before.screenshot;
  const as_ = s.after && s.after.screenshot;
  if (!bs && !as_) return '';
  const pane = (title, shot, otherShot) => {{
    if (!shot) return `<div class="side-box"><div class="side-head">${{esc(title)}}</div><div class="muted">无截图</div></div>`;
    const slotRows = shot.slots.map((sl, i) => {{
      const o = otherShot && otherShot.slots ? otherShot.slots[i] : null;
      const flipped = o && o.hero_id !== sl.hero_id;
      return `<div class="roster-row ${{flipped ? 'flipped' : ''}}">
        <span class="mono">${{esc(sl.side === 'radiant' ? 'R' : 'D')}}${{sl.slot_num}}</span>
        <span>${{sl.hero_id ? esc(sl.hero_name || ('#' + sl.hero_id)) : esc(sl.status)}}</span>
        <span class="muted mono">${{fmtNum(sl.confidence, 2)}} ${{sl.ocr_role ? 'P' + sl.ocr_role : ''}}</span>
      </div>`;
    }}).join('');
    const notes = (shot.notes || []).map(n => `<div class="muted" style="font-size:11px;margin-top:3px;">• ${{esc(n)}}</div>`).join('');
    return `<div class="side-box">
      <div class="side-head"><span>${{esc(title)}}</span><span>${{shot.width}}×${{shot.height}} · 禁用 ${{shot.grid_bans.length}}</span></div>
      <img class="shot-img" src="data:image/jpeg;base64,${{shot.annotated_jpeg_base64}}" alt="annotated draft" />
      <div style="margin-top:8px;">${{slotRows}}</div>
      ${{notes}}
    </div>`;
  }};
  return `<section class="card">
    <h2><span>截图识别叠框对比</span><span class="pill ${{s.slot_flips > 0 ? 'danger' : 'ok'}}">槽位翻转: ${{s.slot_flips}}</span></h2>
    <div class="split-2">${{pane('BEFORE', bs, as_)}}${{pane('AFTER', as_, bs)}}</div>
  </section>`;
}}

function renderRosterAndRoles(s) {{
  const b = s.before;
  const a = s.after;
  const fmtTeam = (snap, key) => {{
    if (!snap) return '<div class="muted">-</div>';
    const ids = snap[key] || [];
    const names = snap[key + '_names'] || [];
    return ids.map((id, i) => `<div class="roster-row"><span class="mono muted">P${{i+1}}</span><span>${{id ? esc(names[i] || ('#' + id)) : '<span class="muted">[空缺]</span>'}}</span></div>`).join('');
  }};
  const rolePane = (isAfter) => {{
    const rows = s.role_diffs.map(r => {{
      const pos = isAfter ? r.after_pos : r.before_pos;
      const conf = isAfter ? r.after_conf : r.before_conf;
      const cls = r.flipped ? (isAfter ? 'after-flipped' : 'flipped') : '';
      return `<div class="roster-row ${{cls}}">
        <span>${{esc(r.hero_name)}} <span class="muted mono">#${{r.hero_id}}</span></span>
        <span class="mono">${{pos ? 'Pos ' + pos : '-'}} · ${{(conf * 100).toFixed(0)}}%</span>
      </div>`;
    }}).join('');
    return rows || '<div class="muted">无敌方分路数据</div>';
  }};
  return `<section class="card">
    <h2>
      <span>5v5 阵容与敌方全局 P(5,5) 分路推断</span>
      <span class="badges">
        <span class="pill ${{Math.abs(s.win_prob_delta_pct) >= 0.05 ? 'warn' : ''}}">天辉胜率: ${{b ? fmtNum(b.radiant_win_prob * 100) + '%' : '-'}} → ${{a ? fmtNum(a.radiant_win_prob * 100) + '%' : '-'}} (${{fmtSigned(s.win_prob_delta_pct)}}%)</span>
        <span class="pill ${{s.enemy_role_flips > 0 ? 'danger' : 'ok'}}">分路翻转: ${{s.enemy_role_flips}}</span>
      </span>
    </h2>
    <div class="split-2">
      <div class="side-box">
        <div class="side-head"><span>BEFORE · ${{esc(REPORT.before_label)}}</span><span>${{b ? fmtNum(b.solve_us) + ' us' : '-'}}</span></div>
        <div class="split-2"><div><div class="muted" style="font-size:11px;margin-bottom:4px;">天辉</div>${{fmtTeam(b, 'radiant')}}</div><div><div class="muted" style="font-size:11px;margin-bottom:4px;">夜魇</div>${{fmtTeam(b, 'dire')}}</div></div>
        <div class="muted" style="font-size:11px;margin:8px 0 4px;">敌方分路推断</div>
        ${{rolePane(false)}}
      </div>
      <div class="side-box">
        <div class="side-head"><span>AFTER · ${{esc(REPORT.after_label)}}</span><span>${{a ? fmtNum(a.solve_us) + ' us' : '-'}}</span></div>
        <div class="split-2"><div><div class="muted" style="font-size:11px;margin-bottom:4px;">天辉</div>${{fmtTeam(a, 'radiant')}}</div><div><div class="muted" style="font-size:11px;margin-bottom:4px;">夜魇</div>${{fmtTeam(a, 'dire')}}</div></div>
        <div class="muted" style="font-size:11px;margin:8px 0 4px;">敌方分路推断</div>
        ${{rolePane(true)}}
      </div>
    </div>
    <div class="muted" style="font-size:11px;margin-top:8px;">禁用: ${{esc(((a || b || {{}}).banned_names || []).join('、') || '无')}}</div>
  </section>`;
}}

function renderRecsTable(s) {{
  const rows = s.rec_diffs.map(r => {{
    let rankTxt = '-';
    if (r.status === 'new') rankTxt = `— → #${{r.after_rank}} (NEW)`;
    else if (r.status === 'dropped') rankTxt = `#${{r.before_rank}} → — (DROP)`;
    else if (r.rank_delta > 0) rankTxt = `#${{r.before_rank}} → #${{r.after_rank}} (+${{r.rank_delta}})`;
    else if (r.rank_delta < 0) rankTxt = `#${{r.before_rank}} → #${{r.after_rank}} (${{r.rank_delta}})`;
    else rankTxt = `#${{r.after_rank}} (=)`;
    const ref = r.after_rec || r.before_rec;
    const brk = ref ? `基础 ${{fmtSigned(ref.base_score)}} · 协同 ${{fmtSigned(ref.synergy_delta)}} · 克制 ${{fmtSigned(ref.counter_delta)}}` : '-';
    const reason = ref ? ref.reason : '';
    return `<tr class="row-${{esc(r.status)}}">
      <td class="mono delta">${{esc(rankTxt)}}</td>
      <td><strong>${{esc(r.hero_name)}}</strong> <span class="muted mono">#${{r.hero_id}}</span></td>
      <td class="mono">${{fmtSigned(r.before_score)}} → ${{fmtSigned(r.after_score)}}</td>
      <td class="mono delta">${{fmtSigned(r.score_delta)}}</td>
      <td class="muted">${{esc(brk)}}</td>
      <td>${{esc(reason)}}</td>
    </tr>`;
  }}).join('');
  return `<section class="card">
    <h2>
      <span>Pos ${{s.target_pos}} 选人推荐 Top-8 排名对比</span>
      <span class="badges">
        <span class="pill patch">Top-5 变动: ${{s.top5_changes}}</span>
        <span class="pill">Top-8 变动: ${{s.top8_changes}}</span>
      </span>
    </h2>
    <table>
      <thead><tr><th>排名变化</th><th>英雄</th><th>得分 (B→A)</th><th>ΔScore</th><th>基础 / 协同 / 克制拆解</th><th>理由</th></tr></thead>
      <tbody>${{rows}}</tbody>
    </table>
  </section>`;
}}

function renderBuildsCard(s) {{
  if (!s.build_diffs.length) return '';
  const cards = s.build_diffs.map(bd => {{
    const ref = bd.after_build || bd.before_build;
    const stepsHtml = bd.step_diffs.map(st => {{
      const ord = st.status === 'new' ? `NEW→#${{st.after_order}}` :
                  st.status === 'dropped' ? `#${{st.before_order}}→DROP` :
                  st.before_order !== st.after_order ? `#${{st.before_order}}→#${{st.after_order}}` : `#${{st.after_order}}`;
      const timing = st.before_p50 !== st.after_p50 ? `${{st.before_p50 ?? '-'}}m→${{st.after_p50 ?? '-'}}m` : `${{st.after_range || st.before_range || (st.after_p50 ? st.after_p50 + 'm' : '-')}}`;
      return `<div class="step-row ${{esc(st.status)}}">
        <span><span class="mono muted">${{esc(ord)}}</span> ${{esc(st.name)}}</span>
        <span class="mono muted">${{esc(timing)}}</span>
      </div>`;
    }}).join('');
    const tips = ref && ref.lane_tips && ref.lane_tips.length
      ? `<div class="muted" style="font-size:11px;margin-top:6px;">对线: ${{esc(ref.lane_tips[0])}}</div>` : '';
    const neuts = ref && ref.neutrals && ref.neutrals.length
      ? `<div class="muted" style="font-size:11px;margin-top:4px;">中立: ${{esc(ref.neutrals.slice(0, 3).map(n => n.tier + ':' + n.items.slice(0, 2).join('/')).join(' · '))}}</div>` : '';
    return `<div class="build-card ${{bd.changed ? 'changed' : ''}}">
      <div class="side-head">
        <span><strong>${{esc(bd.hero_name)}}</strong> · ${{esc(bd.side === 'radiant' ? '天辉' : '夜魇')}} Pos ${{bd.position}}</span>
        <span class="pill ${{bd.changed ? 'warn' : 'ok'}}">${{bd.changed ? 'CHANGED' : 'SAME'}}</span>
      </div>
      ${{stepsHtml || '<div class="muted">无合成出装步骤</div>'}}
      ${{tips}}${{neuts}}
    </div>`;
  }}).join('');
  return `<section class="card">
    <h2><span>出装时间轴与中立物品对比</span><span class="pill ${{s.build_changes > 0 ? 'purple' : 'ok'}}">出装变动: ${{s.build_changes}}</span></h2>
    <div class="build-grid">${{cards}}</div>
  </section>`;
}}

function renderStage() {{
  const list = sortedScenarios();
  const s = list.find(x => x.scenario_id === activeId);
  if (!s) return;
  document.getElementById('stage').innerHTML = `
    <section class="card">
      <h2>
        <span>${{esc(s.title)}} <span class="muted mono" style="font-size:12px;">${{esc(s.scenario_id)}}</span></span>
        <span class="badges">
          <span class="pill">${{esc(s.source)}}</span>
          <span class="pill patch">我方 ${{esc(s.ally_side === 'radiant' ? '天辉' : '夜魇')}} · 焦点 Pos ${{s.target_pos}}</span>
        </span>
      </h2>
      <div class="muted" style="font-size:12px;">${{esc(s.description)}}</div>
    </section>
    ${{renderScreenshotCard(s)}}
    ${{renderRosterAndRoles(s)}}
    ${{renderRecsTable(s)}}
    ${{renderBuildsCard(s)}}
  `;
}}

document.getElementById('onlyChanged').addEventListener('change', (e) => {{
  onlyChanged = e.target.checked;
  renderSidebar();
}});
document.addEventListener('keydown', (e) => {{
  if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
  const list = sortedScenarios();
  if (!list.length) return;
  const idx = Math.max(0, list.findIndex(s => s.scenario_id === activeId));
  const next = e.key === 'ArrowRight' ? (idx + 1) % list.length : (idx - 1 + list.length) % list.length;
  activeId = list[next].scenario_id;
  renderSidebar();
}});

initHeader();
renderSidebar();
</script>
</body>
</html>
"##,
        patch = TARGET_DOTA_PATCH,
        json_blob = safe_json
    );
    Ok(html)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_opts(bracket: &str, only_qualified: bool, label: &str) -> SnapshotOptions {
        SnapshotOptions {
            out_path: PathBuf::from("unused.json"),
            screenshots_dir: None,
            bracket: bracket.to_string(),
            only_qualified,
            label: Some(label.to_string()),
        }
    }

    #[test]
    fn builtin_742a_scenarios_generate_deterministic_snapshots() {
        let s1 = run_snapshot(&make_opts("DIVINE", true, "run-1")).expect("snapshot 1");
        let s2 = run_snapshot(&make_opts("DIVINE", true, "run-1")).expect("snapshot 2");

        assert_eq!(s1.patch, TARGET_DOTA_PATCH);
        assert_eq!(s1.scenarios.len(), 6);
        assert!(s1.screenshot_warnings.is_empty());

        let ids: Vec<&str> = s1
            .scenarios
            .iter()
            .map(|s| s.scenario_id.as_str())
            .collect();
        assert_eq!(
            ids,
            vec![
                "01_pos1_carry_lastpick",
                "02_pos2_mid_counter",
                "03_pos3_offlane_flex",
                "04_pos4_5_support_open",
                "05_ambiguous_enemy_roles",
                "06_full_5v5_build_timeline",
            ]
        );

        let full = &s1.scenarios[5];
        assert_eq!(
            full.builds.len(),
            10,
            "scenario 06 must include all 10 hero builds"
        );
        assert!(
            full.builds.iter().all(|b| !b.steps.is_empty()),
            "every hero in scenario 06 must produce synthesized offline build steps"
        );

        for (a, b) in s1.scenarios.iter().zip(s2.scenarios.iter()) {
            assert_eq!(
                a.top_recs, b.top_recs,
                "recs must be deterministic for {}",
                a.scenario_id
            );
            assert_eq!(
                a.enemy_assignments, b.enemy_assignments,
                "enemy assignments must be deterministic for {}",
                a.scenario_id
            );
            assert_eq!(
                a.builds, b.builds,
                "builds must be deterministic for {}",
                a.scenario_id
            );
            assert_eq!(a.radiant_win_prob, b.radiant_win_prob);
        }
    }

    #[test]
    fn diff_detects_role_flip_rank_shift_and_build_timing_changes() {
        let before = run_snapshot(&make_opts("DIVINE", true, "before")).expect("before");
        let mut after = before.clone();
        after.label = "after".to_string();

        // Mutate enemy role assignment in scenario 05
        let scen5 = &mut after.scenarios[4];
        if let (Some(a), Some(b)) = (
            scen5.enemy_assignments[2].clone(),
            scen5.enemy_assignments[3].clone(),
        ) {
            let mut new_a = b;
            new_a.position = 3;
            let mut new_b = a;
            new_b.position = 4;
            scen5.enemy_assignments[2] = Some(new_a);
            scen5.enemy_assignments[3] = Some(new_b);
        }

        // Mutate Top-8 recommendation ranking & score in scenario 01
        let scen1 = &mut after.scenarios[0];
        scen1.top_recs.swap(0, 2);
        scen1.top_recs[0].rank = 1;
        scen1.top_recs[2].rank = 3;
        scen1.top_recs[0].score += 2.5;
        scen1.top_recs.pop();
        scen1.top_recs.push(RecRecord {
            rank: 8,
            hero_id: 999,
            hero_name: "Test</script>Hero".to_string(),
            score: 1.0,
            base_score: 0.5,
            synergy_delta: 0.3,
            counter_delta: 0.2,
            qualified: true,
            reason: "synthetic".to_string(),
        });

        // Mutate build order and P50 timing in scenario 06
        let scen6 = &mut after.scenarios[5];
        let b0 = &mut scen6.builds[0];
        if b0.steps.len() >= 2 {
            b0.steps.swap(0, 1);
            b0.steps[0].order = 1;
            b0.steps[1].order = 2;
            b0.steps[0].p50_min = b0.steps[0].p50_min.saturating_add(3);
            b0.steps[0].quantile_range =
                format!("{}m-{}m", b0.steps[0].p25_min, b0.steps[0].p75_min);
        }

        let report = compute_diff(&before, &after);
        assert_eq!(report.kpis.total_scenarios, 6);
        assert_eq!(report.kpis.changed_scenarios, 3);
        assert_eq!(report.kpis.total_enemy_role_flips, 2);
        assert!(report.kpis.total_top5_changes >= 2);
        assert_eq!(report.kpis.total_build_changes, 1);

        let html = generate_diff_html(&report).expect("html generation");
        assert!(html.contains("R.O.S.H. Draft &amp; Solver Diff Lab"));
        assert!(html.contains("Dota 2 7.42a"));
        assert!(
            !html.contains("</script>Hero"),
            "embedded JSON must escape </script> sequences"
        );
        assert!(html.contains("<\\/script>Hero"));
        assert!(!html.contains("<script src="));
        assert!(!html.contains("<link rel=\"stylesheet\""));
    }

    #[test]
    fn cli_parsers_validate_bracket_and_bool_flags() {
        assert_eq!(parse_bracket_flag("divine").unwrap(), "DIVINE");
        assert_eq!(parse_bracket_flag("ALL").unwrap(), "ALL");
        assert!(parse_bracket_flag("HERALD").is_err());

        assert!(parse_bool_flag("true", "--only-qualified").unwrap());
        assert!(!parse_bool_flag("false", "--only-qualified").unwrap());
        assert!(parse_bool_flag("maybe", "--only-qualified").is_err());
    }

    #[test]
    fn divine_vs_all_diff_surfaces_real_742a_signal() {
        let before = run_snapshot(&make_opts("DIVINE", true, "DIVINE-7.42a")).expect("divine");
        let after = run_snapshot(&make_opts("ALL", true, "ALL-7.42a")).expect("all");
        let report = compute_diff(&before, &after);
        assert!(
            report.kpis.changed_scenarios > 0 && report.kpis.total_top8_changes > 0,
            "DIVINE vs ALL 7.42a snapshots should show real ranking/win-prob differences"
        );
    }
}
