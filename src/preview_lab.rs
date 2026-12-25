//! Direct2D Overlay UI Offscreen Preview & Before/After Diff Lab (`--preview-lab`).
//!
//! Renders canonical Dota 2 `7.42a` `TacticalSnapshotPayload` scenarios through the EXACT same
//! Direct2D 1.1 offscreen WARP/HW pipeline (`tactical_overlay::render_into_pargb_buffer_d2d`)
//! used by live rendering and unit tests, outputs transparent overlay + in-game composite PNGs,
//! computes before/after pixel deltas + heatmap PNGs, and generates a portable zero-dependency
//! interactive dark-mode `overlay_diff.html`.

use crate::config::{AppConfig, Side, TacticalHudMode, TARGET_DOTA_PATCH};
use crate::farm_planner::{FarmRoutePlan, FarmRouteStep, FarmStepKind};
use crate::hero_farm_profile::FarmRoleStyle;
use crate::lane_forecast::SimulatedEnemyWave;
use crate::tactical_engine::{
    EnemyCardSummary, EnemyItemBadge, GlobalAlert, HuntCounterGankZone, HuntTargetRec, RiskLevel,
    TacticalSnapshotPayload, ThreatTrack, ThreatTrackKind, ZoneDecisionState, ZoneThreatSource,
};
use crate::tactical_overlay::{render_into_pargb_buffer_d2d, CachedHeroIcon, OverlayLayout};
use crate::vpk;
use image::{ImageBuffer, Rgba, RgbaImage};
use rosh_core::map_data::{MapOverviewBounds, TacticalZoneId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_RENDER_OUT: &str = "data/visual_lab/overlay_latest";
const DEFAULT_BASELINE_OUT: &str = "data/visual_lab/overlay_baseline";
const DEFAULT_OPACITY: f32 = 0.85;
const DIFF_CHANNEL_THRESHOLD: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackdropMode {
    Standard,
    Minimal,
    Dark,
}

impl BackdropMode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "standard" | "std" => Ok(Self::Standard),
            "minimal" | "simple" => Ok(Self::Minimal),
            "dark" | "procedural" => Ok(Self::Dark),
            other => Err(format!(
                "无效 --backdrop 值 '{other}'，仅支持 standard | minimal | dark"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Minimal => "minimal",
            Self::Dark => "dark",
        }
    }
}

#[derive(Debug, Clone)]
struct RenderOptions {
    fixtures_dir: Option<PathBuf>,
    out_dir: PathBuf,
    baseline_dir: Option<PathBuf>,
    backdrop: BackdropMode,
    opacity: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct PreviewScenario {
    pub id: String,
    pub title: String,
    pub description: String,
    pub snapshot: TacticalSnapshotPayload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LayoutSummary {
    pub win_w: u32,
    pub win_h: u32,
    pub strip_h: u32,
    pub strip_box_h: u32,
    pub quick_bar_h: u32,
    pub gap: u32,
    pub map_w: u32,
    pub map_h: u32,
    pub ui_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PixelDiffMetrics {
    pub changed_px: u64,
    pub total_px: u64,
    pub changed_pct: f64,
    pub max_delta: u8,
    pub mean_changed_delta: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ScenarioManifestEntry {
    pub id: String,
    pub title: String,
    pub description: String,
    pub patch: String,
    pub mode: String,
    pub clock_time: i32,
    pub click_through: bool,
    pub width: u32,
    pub height: u32,
    pub non_transparent_px: u64,
    pub coverage_pct: f64,
    pub map_non_transparent_px: u64,
    pub map_coverage_pct: f64,
    pub hit_regions_count: usize,
    pub overlay_png: String,
    pub composite_png: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_composite_png: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_overlay_png: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff_png: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<PixelDiffMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LabManifest {
    pub patch: String,
    pub generated_at_unix: u64,
    pub backdrop_mode: String,
    pub backdrop_source: String,
    pub opacity: f32,
    pub layout: LayoutSummary,
    pub has_baseline: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_dir: Option<String>,
    pub scenarios: Vec<ScenarioManifestEntry>,
}

/// Canonical 4K-scaled layout matching `tactical_overlay_tests::test_layout()`.
pub(crate) fn preview_layout() -> OverlayLayout {
    OverlayLayout {
        win_x: 0,
        win_y: 1470,
        win_w: 488,
        win_h: 690,
        strip_h: 202,
        strip_box_h: 128,
        quick_bar_h: 56,
        gap: 8,
        map_w: 488,
        map_h: 488,
        ui_scale: 2.0,
    }
}

/// Entrypoint for `--preview-lab <subcommand> [options]`.
pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "render" => {
            let opts = parse_render_options(&args[1..], PathBuf::from(DEFAULT_RENDER_OUT))?;
            let manifest = execute_render(&opts)?;
            print_render_summary(&opts.out_dir, &manifest);
            Ok(())
        }
        "save-baseline" => {
            let opts = parse_render_options(&args[1..], PathBuf::from(DEFAULT_BASELINE_OUT))?;
            let manifest = execute_render(&opts)?;
            print_render_summary(&opts.out_dir, &manifest);
            Ok(())
        }
        "export-fixtures" => {
            let dir = parse_export_dir(&args[1..])?;
            export_builtin_fixtures(&dir)?;
            println!(
                "Exported 6 canonical {} TacticalSnapshotPayload fixtures to {}",
                TARGET_DOTA_PATCH,
                dir.display()
            );
            Ok(())
        }
        other => Err(format!(
            "未知子命令 '{other}'。\n用法:\n  --preview-lab render [--fixtures <dir>] [--out <dir>] [--baseline <dir>] [--backdrop standard|minimal|dark] [--opacity 0.85]\n  --preview-lab save-baseline [--fixtures <dir>] [--out <dir>] [--backdrop standard|minimal|dark] [--opacity 0.85]\n  --preview-lab export-fixtures <dir>"
        )),
    }
}

fn print_usage() {
    println!(
        "R.O.S.H. Direct2D Overlay Preview & Diff Lab (Dota 2 {TARGET_DOTA_PATCH})\n\
         \n\
         Subcommands:\n\
         \x20 render [--fixtures <dir>] [--out <dir>] [--baseline <dir>] [--backdrop standard|minimal|dark] [--opacity 0.85]\n\
         \x20     Default --out: {DEFAULT_RENDER_OUT}\n\
         \x20 save-baseline [--fixtures <dir>] [--out <dir>] [--backdrop standard|minimal|dark] [--opacity 0.85]\n\
         \x20     Default --out: {DEFAULT_BASELINE_OUT}\n\
         \x20 export-fixtures <dir>\n\
         \x20     Writes the 6 canonical {TARGET_DOTA_PATCH} TacticalSnapshotPayload JSON files into <dir>"
    );
}

fn parse_export_dir(args: &[String]) -> Result<PathBuf, String> {
    if args.is_empty() {
        return Err("export-fixtures 缺少目标目录参数: export-fixtures <dir>".to_string());
    }
    if args[0] == "--out" {
        let dir = args
            .get(1)
            .ok_or_else(|| "--out 缺少路径参数".to_string())?;
        return Ok(PathBuf::from(dir));
    }
    if args.len() > 1 {
        return Err(format!("export-fixtures 多余参数: {}", args[1]));
    }
    Ok(PathBuf::from(&args[0]))
}

fn parse_render_options(args: &[String], default_out: PathBuf) -> Result<RenderOptions, String> {
    let mut opts = RenderOptions {
        fixtures_dir: None,
        out_dir: default_out,
        baseline_dir: None,
        backdrop: BackdropMode::Standard,
        opacity: DEFAULT_OPACITY,
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fixtures" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--fixtures 缺少目录路径".to_string())?;
                opts.fixtures_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--out" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--out 缺少输出目录路径".to_string())?;
                opts.out_dir = PathBuf::from(val);
                i += 2;
            }
            "--baseline" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--baseline 缺少基线目录路径".to_string())?;
                opts.baseline_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--backdrop" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--backdrop 缺少参数 (standard|minimal|dark)".to_string())?;
                opts.backdrop = BackdropMode::parse(val)?;
                i += 2;
            }
            "--opacity" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--opacity 缺少数值 (0.1..=1.0)".to_string())?;
                let parsed: f32 = val
                    .parse()
                    .map_err(|_| format!("无效 --opacity 数值: '{val}'"))?;
                if !parsed.is_finite() || !(0.05..=1.0).contains(&parsed) {
                    return Err(format!(
                        "--opacity 必须在 [0.05, 1.0] 范围内，实际 {parsed}"
                    ));
                }
                opts.opacity = parsed;
                i += 2;
            }
            other => return Err(format!("未知参数: {other}")),
        }
    }

    Ok(opts)
}

fn print_render_summary(out_dir: &Path, manifest: &LabManifest) {
    println!(
        "Direct2D Preview Lab ({}) -> {} [backdrop={} ({}), opacity={:.2}]",
        manifest.patch,
        out_dir.display(),
        manifest.backdrop_mode,
        manifest.backdrop_source,
        manifest.opacity
    );
    for sc in &manifest.scenarios {
        if let Some(diff) = &sc.diff {
            println!(
                "  - {:24} cov={:5.2}% (map {:5.2}%) | diff={:5.2}% ({} px, max_d={})",
                sc.id,
                sc.coverage_pct,
                sc.map_coverage_pct,
                diff.changed_pct,
                diff.changed_px,
                diff.max_delta
            );
        } else {
            println!(
                "  - {:24} cov={:5.2}% (map {:5.2}%) | non_transparent={} px",
                sc.id, sc.coverage_pct, sc.map_coverage_pct, sc.non_transparent_px
            );
        }
    }
    println!(
        "HTML report: {}",
        out_dir.join("overlay_diff.html").display()
    );
}

fn export_builtin_fixtures(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("创建目录 {} 失败: {e}", dir.display()))?;
    for sc in builtin_scenarios_742a() {
        let path = dir.join(format!("{}.json", sc.id));
        let json = serde_json::to_string_pretty(&sc.snapshot)
            .map_err(|e| format!("序列化 {} 失败: {e}", sc.id))?;
        fs::write(&path, json).map_err(|e| format!("写入 {} 失败: {e}", path.display()))?;
    }
    Ok(())
}

fn load_scenarios(fixtures_dir: Option<&Path>) -> Result<Vec<PreviewScenario>, String> {
    let Some(dir) = fixtures_dir else {
        return Ok(builtin_scenarios_742a());
    };
    let entries =
        fs::read_dir(dir).map_err(|e| format!("读取 fixtures 目录 {} 失败: {e}", dir.display()))?;

    let builtin_meta: HashMap<String, (String, String)> = builtin_scenarios_742a()
        .into_iter()
        .map(|s| (s.id, (s.title, s.description)))
        .collect();

    let mut json_paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    json_paths.sort();

    if json_paths.is_empty() {
        return Err(format!(
            "fixtures 目录 {} 下未找到任何 .json 快照",
            dir.display()
        ));
    }

    let mut out = Vec::with_capacity(json_paths.len());
    for path in json_paths {
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("非法快照文件名: {}", path.display()))?
            .to_string();
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("读取快照 {} 失败: {e}", path.display()))?;
        let snapshot: TacticalSnapshotPayload = serde_json::from_str(&text)
            .map_err(|e| format!("解析快照 {} 失败: {e}", path.display()))?;
        if snapshot.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "快照 {} 版本不匹配: 必须为 {}, 实际为 '{}'",
                path.display(),
                TARGET_DOTA_PATCH,
                snapshot.patch
            ));
        }
        let (title, description) = builtin_meta
            .get(&id)
            .cloned()
            .unwrap_or_else(|| (humanize_id(&id), snapshot.summary_line.clone()));
        out.push(PreviewScenario {
            id,
            title,
            description,
            snapshot,
        });
    }
    Ok(out)
}

fn humanize_id(id: &str) -> String {
    id.split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn execute_render(opts: &RenderOptions) -> Result<LabManifest, String> {
    let scenarios = load_scenarios(opts.fixtures_dir.as_deref())?;
    let layout = preview_layout();

    fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("创建输出目录 {} 失败: {e}", opts.out_dir.display()))?;

    let (backdrop_img, backdrop_source) = build_full_backdrop(layout, opts.backdrop);
    let icon_cache = load_hero_icons_for_scenarios(&scenarios);

    let baseline_copy_dir = opts
        .baseline_dir
        .as_ref()
        .map(|_| opts.out_dir.join("baseline"));
    if let Some(ref bdir) = baseline_copy_dir {
        fs::create_dir_all(bdir)
            .map_err(|e| format!("创建 baseline 复制目录 {} 失败: {e}", bdir.display()))?;
    }

    let mut entries = Vec::with_capacity(scenarios.len());
    let mut any_baseline_matched = false;

    for sc in &scenarios {
        let selected_enemy_id = default_selected_enemy_for_preview(&sc.snapshot);
        let mut pargb = vec![0u8; (layout.win_w * layout.win_h * 4) as usize];
        let regions = render_into_pargb_buffer_d2d(
            &mut pargb,
            layout,
            &sc.snapshot,
            opts.opacity,
            selected_enemy_id,
            &icon_cache,
        );

        let overlay_img = unpremultiply_bgra_to_rgba(&pargb, layout.win_w, layout.win_h);
        let composite_img =
            composite_premul_bgra_over_backdrop(&pargb, &backdrop_img, layout.win_w, layout.win_h);

        let overlay_filename = format!("{}_overlay.png", sc.id);
        let composite_filename = format!("{}_composite.png", sc.id);
        overlay_img
            .save(opts.out_dir.join(&overlay_filename))
            .map_err(|e| format!("保存 {} 失败: {e}", overlay_filename))?;
        composite_img
            .save(opts.out_dir.join(&composite_filename))
            .map_err(|e| format!("保存 {} 失败: {e}", composite_filename))?;

        let (non_transparent_px, coverage_pct, map_non_transparent_px, map_coverage_pct) =
            compute_coverage_stats(&pargb, layout);

        let mut baseline_composite_rel = None;
        let mut baseline_overlay_rel = None;
        let mut diff_filename = None;
        let mut diff_metrics = None;

        if let (Some(base_dir), Some(copy_dir)) = (&opts.baseline_dir, &baseline_copy_dir) {
            let base_comp_src = base_dir.join(&composite_filename);
            if base_comp_src.is_file() {
                let base_img = image::open(&base_comp_src)
                    .map_err(|e| format!("读取基线图 {} 失败: {e}", base_comp_src.display()))?
                    .to_rgba8();

                let dst_comp = copy_dir.join(&composite_filename);
                fs::copy(&base_comp_src, &dst_comp)
                    .map_err(|e| format!("复制基线图 {} 失败: {e}", dst_comp.display()))?;
                baseline_composite_rel = Some(format!("baseline/{composite_filename}"));

                let base_ov_src = base_dir.join(&overlay_filename);
                if base_ov_src.is_file() {
                    let dst_ov = copy_dir.join(&overlay_filename);
                    let _ = fs::copy(&base_ov_src, &dst_ov);
                    baseline_overlay_rel = Some(format!("baseline/{overlay_filename}"));
                }

                let (metrics, diff_img) = compute_rgba_diff(&base_img, &composite_img);
                let diff_name = format!("{}_diff.png", sc.id);
                diff_img
                    .save(opts.out_dir.join(&diff_name))
                    .map_err(|e| format!("保存差异图 {} 失败: {e}", diff_name))?;

                diff_filename = Some(diff_name);
                diff_metrics = Some(metrics);
                any_baseline_matched = true;
            }
        }

        entries.push(ScenarioManifestEntry {
            id: sc.id.clone(),
            title: sc.title.clone(),
            description: sc.description.clone(),
            patch: sc.snapshot.patch.clone(),
            mode: hud_mode_label(sc.snapshot.mode).to_string(),
            clock_time: sc.snapshot.clock_time,
            click_through: sc.snapshot.click_through,
            width: layout.win_w,
            height: layout.win_h,
            non_transparent_px,
            coverage_pct,
            map_non_transparent_px,
            map_coverage_pct,
            hit_regions_count: regions.len(),
            overlay_png: overlay_filename,
            composite_png: composite_filename,
            baseline_composite_png: baseline_composite_rel,
            baseline_overlay_png: baseline_overlay_rel,
            diff_png: diff_filename,
            diff: diff_metrics,
        });
    }

    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let manifest = LabManifest {
        patch: TARGET_DOTA_PATCH.to_string(),
        generated_at_unix,
        backdrop_mode: opts.backdrop.as_str().to_string(),
        backdrop_source,
        opacity: opts.opacity,
        layout: LayoutSummary {
            win_w: layout.win_w,
            win_h: layout.win_h,
            strip_h: layout.strip_h,
            strip_box_h: layout.strip_box_h,
            quick_bar_h: layout.quick_bar_h,
            gap: layout.gap,
            map_w: layout.map_w,
            map_h: layout.map_h,
            ui_scale: layout.ui_scale,
        },
        has_baseline: any_baseline_matched,
        baseline_dir: opts
            .baseline_dir
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        scenarios: entries,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("序列化 manifest.json 失败: {e}"))?;
    fs::write(opts.out_dir.join("manifest.json"), &manifest_json)
        .map_err(|e| format!("写入 manifest.json 失败: {e}"))?;

    let html = generate_diff_html(&manifest)?;
    fs::write(opts.out_dir.join("overlay_diff.html"), html)
        .map_err(|e| format!("写入 overlay_diff.html 失败: {e}"))?;

    Ok(manifest)
}

fn hud_mode_label(mode: TacticalHudMode) -> &'static str {
    match mode {
        TacticalHudMode::Farm => "farm",
        TacticalHudMode::Hunt => "hunt",
        TacticalHudMode::Hidden => "hidden",
    }
}

fn default_selected_enemy_for_preview(snap: &TacticalSnapshotPayload) -> Option<u32> {
    if snap.click_through {
        return None;
    }
    snap.enemies
        .iter()
        .find(|e| e.needs_inspect && !e.item_badges.is_empty())
        .or_else(|| snap.enemies.first())
        .map(|e| e.hero_id)
}

fn load_hero_icons_for_scenarios(
    scenarios: &[PreviewScenario],
) -> HashMap<u32, Option<CachedHeroIcon>> {
    let mut ids: HashSet<u32> = HashSet::new();
    for sc in scenarios {
        for enemy in &sc.snapshot.enemies {
            if enemy.hero_id > 0 {
                ids.insert(enemy.hero_id);
            }
        }
        for target in &sc.snapshot.hunt_targets {
            if target.hero_id > 0 {
                ids.insert(target.hero_id);
            }
        }
    }
    let hero_list: Vec<u32> = ids.into_iter().collect();
    if hero_list.is_empty() {
        return HashMap::new();
    }
    let paths_map = vpk::load_minimap_icon_paths_for_heroes(&hero_list);
    let mut cache = HashMap::with_capacity(hero_list.len());
    for hid in hero_list {
        let loaded = paths_map.get(&hid).and_then(|paths| {
            let chosen = paths
                .iter()
                .find(|p| {
                    p.file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.ends_with("_base"))
                })
                .or_else(|| paths.first())?;
            CachedHeroIcon::load_from_path(chosen)
        });
        cache.insert(hid, loaded);
    }
    cache
}

// ============================================================================
// Pixel Un-Premultiplication, Compositing & Diff Heatmap
// ============================================================================

/// Converts Direct2D premultiplied BGRA8 (`[B, G, R, A]`) into straight RGBA8.
pub(crate) fn unpremultiply_bgra_to_rgba(pargb: &[u8], w: u32, h: u32) -> RgbaImage {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for (src, dst) in pargb.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        let b_pm = src[0];
        let g_pm = src[1];
        let r_pm = src[2];
        let a = src[3];
        if a == 0 {
            dst.copy_from_slice(&[0, 0, 0, 0]);
        } else if a == 255 {
            dst.copy_from_slice(&[r_pm, g_pm, b_pm, 255]);
        } else {
            let inv = 255.0 / (a as f32);
            dst[0] = (r_pm as f32 * inv).round().clamp(0.0, 255.0) as u8;
            dst[1] = (g_pm as f32 * inv).round().clamp(0.0, 255.0) as u8;
            dst[2] = (b_pm as f32 * inv).round().clamp(0.0, 255.0) as u8;
            dst[3] = a;
        }
    }
    ImageBuffer::from_raw(w, h, out).expect("valid RGBA image buffer size")
}

/// Porter-Duff SRC_OVER compositing of premultiplied BGRA8 over an opaque RGBA8 backdrop.
pub(crate) fn composite_premul_bgra_over_backdrop(
    pargb: &[u8],
    backdrop: &RgbaImage,
    w: u32,
    h: u32,
) -> RgbaImage {
    assert_eq!(backdrop.width(), w);
    assert_eq!(backdrop.height(), h);
    let bg_raw = backdrop.as_raw();
    let mut out = vec![0u8; (w * h * 4) as usize];
    for ((src, bg), dst) in pargb
        .chunks_exact(4)
        .zip(bg_raw.chunks_exact(4))
        .zip(out.chunks_exact_mut(4))
    {
        let b_pm = src[0] as f32;
        let g_pm = src[1] as f32;
        let r_pm = src[2] as f32;
        let a = src[3];
        if a == 0 {
            dst[0] = bg[0];
            dst[1] = bg[1];
            dst[2] = bg[2];
            dst[3] = 255;
        } else if a == 255 {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        } else {
            let inv_a = 1.0 - (a as f32 / 255.0);
            dst[0] = (r_pm + bg[0] as f32 * inv_a).round().clamp(0.0, 255.0) as u8;
            dst[1] = (g_pm + bg[1] as f32 * inv_a).round().clamp(0.0, 255.0) as u8;
            dst[2] = (b_pm + bg[2] as f32 * inv_a).round().clamp(0.0, 255.0) as u8;
            dst[3] = 255;
        }
    }
    ImageBuffer::from_raw(w, h, out).expect("valid composite RGBA buffer size")
}

fn compute_coverage_stats(pargb: &[u8], layout: OverlayLayout) -> (u64, f64, u64, f64) {
    let total_px = (layout.win_w as u64) * (layout.win_h as u64);
    let map_total_px = (layout.map_w as u64) * (layout.map_h as u64);
    let mut non_transparent_px = 0u64;
    let mut map_non_transparent_px = 0u64;

    for y in 0..layout.win_h {
        let in_map = y >= layout.strip_h;
        let row_off = (y * layout.win_w * 4) as usize;
        for x in 0..layout.win_w {
            let a = pargb[row_off + (x * 4) as usize + 3];
            if a > 0 {
                non_transparent_px += 1;
                if in_map {
                    map_non_transparent_px += 1;
                }
            }
        }
    }

    let coverage_pct = if total_px > 0 {
        (non_transparent_px as f64 / total_px as f64) * 100.0
    } else {
        0.0
    };
    let map_coverage_pct = if map_total_px > 0 {
        (map_non_transparent_px as f64 / map_total_px as f64) * 100.0
    } else {
        0.0
    };
    (
        non_transparent_px,
        round2(coverage_pct),
        map_non_transparent_px,
        round2(map_coverage_pct),
    )
}

/// Computes per-pixel RGBA delta (`channel diff > 2`) and renders a high-contrast diff heatmap
/// (dimmed grayscale background; cyan for brighter/added changes, magenta for darker/removed).
pub(crate) fn compute_rgba_diff(
    baseline: &RgbaImage,
    current: &RgbaImage,
) -> (PixelDiffMetrics, RgbaImage) {
    let w = current.width();
    let h = current.height();
    let base_aligned: RgbaImage = if baseline.width() == w && baseline.height() == h {
        baseline.clone()
    } else {
        image::imageops::resize(baseline, w, h, image::imageops::FilterType::Triangle)
    };

    let base_raw = base_aligned.as_raw();
    let curr_raw = current.as_raw();
    let mut diff_raw = vec![0u8; (w * h * 4) as usize];

    let total_px = (w as u64) * (h as u64);
    let mut changed_px = 0u64;
    let mut max_delta = 0u8;
    let mut changed_delta_sum = 0u64;

    for ((bp, cp), dp) in base_raw
        .chunks_exact(4)
        .zip(curr_raw.chunks_exact(4))
        .zip(diff_raw.chunks_exact_mut(4))
    {
        let dr = bp[0].abs_diff(cp[0]);
        let dg = bp[1].abs_diff(cp[1]);
        let db = bp[2].abs_diff(cp[2]);
        let da = bp[3].abs_diff(cp[3]);
        let delta = dr.max(dg).max(db).max(da);

        if delta > DIFF_CHANNEL_THRESHOLD {
            changed_px += 1;
            max_delta = max_delta.max(delta);
            changed_delta_sum += delta as u64;

            let norm = (delta as f32 / 255.0).sqrt();
            let intensity = (0.58 + 0.42 * norm).clamp(0.0, 1.0);
            let curr_sum = cp[0] as u32 + cp[1] as u32 + cp[2] as u32 + cp[3] as u32;
            let base_sum = bp[0] as u32 + bp[1] as u32 + bp[2] as u32 + bp[3] as u32;
            if curr_sum >= base_sum {
                // Brighter / added -> vivid cyan
                dp[0] = (34.0 + 95.0 * norm).round().clamp(0.0, 255.0) as u8;
                dp[1] = (225.0 * intensity).round().clamp(0.0, 255.0) as u8;
                dp[2] = (255.0 * intensity).round().clamp(0.0, 255.0) as u8;
                dp[3] = 255;
            } else {
                // Darker / removed -> vivid magenta
                dp[0] = (255.0 * intensity).round().clamp(0.0, 255.0) as u8;
                dp[1] = (36.0 + 70.0 * norm).round().clamp(0.0, 255.0) as u8;
                dp[2] = (210.0 * intensity).round().clamp(0.0, 255.0) as u8;
                dp[3] = 255;
            }
        } else {
            let luma = (0.299 * cp[0] as f32 + 0.587 * cp[1] as f32 + 0.114 * cp[2] as f32) * 0.28;
            let g = luma.round().clamp(0.0, 255.0) as u8;
            dp[0] = g;
            dp[1] = g;
            dp[2] = g.saturating_add(6);
            dp[3] = 255;
        }
    }

    let changed_pct = if total_px > 0 {
        (changed_px as f64 / total_px as f64) * 100.0
    } else {
        0.0
    };
    let mean_changed_delta = if changed_px > 0 {
        changed_delta_sum as f64 / changed_px as f64
    } else {
        0.0
    };

    let metrics = PixelDiffMetrics {
        changed_px,
        total_px,
        changed_pct: round2(changed_pct),
        max_delta,
        mean_changed_delta: round2(mean_changed_delta),
    };
    let diff_img = ImageBuffer::from_raw(w, h, diff_raw).expect("valid diff RGBA image");
    (metrics, diff_img)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

// ============================================================================
// 7.42a Minimap Backdrop Loader & Headless Procedural Fallback
// ============================================================================

fn build_full_backdrop(layout: OverlayLayout, mode: BackdropMode) -> (RgbaImage, String) {
    let mut canvas = RgbaImage::new(layout.win_w, layout.win_h);

    // Top viewport strip backdrop: dark in-game Dota 2 lower-left scene ambience above minimap
    for y in 0..layout.strip_h {
        let t = y as f32 / layout.strip_h.max(1) as f32;
        for x in 0..layout.win_w {
            let u = x as f32 / layout.win_w.max(1) as f32;
            let vignette = 1.0 - 0.18 * ((u - 0.5).powi(2) * 2.2);
            let r = ((18.0 + 10.0 * (1.0 - t)) * vignette)
                .round()
                .clamp(8.0, 42.0) as u8;
            let g = ((24.0 + 13.0 * (1.0 - t)) * vignette)
                .round()
                .clamp(10.0, 48.0) as u8;
            let b = ((30.0 + 12.0 * (1.0 - t)) * vignette)
                .round()
                .clamp(14.0, 56.0) as u8;
            canvas.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    if layout.strip_h > 0 {
        let bezel_y = layout.strip_h - 1;
        for x in 0..layout.win_w {
            canvas.put_pixel(x, bezel_y, Rgba([44, 56, 72, 255]));
        }
    }

    let (map_img, source) = load_or_synthesize_minimap(layout.map_w, layout.map_h, mode);
    for y in 0..layout.map_h {
        for x in 0..layout.map_w {
            canvas.put_pixel(x, layout.strip_h + y, *map_img.get_pixel(x, y));
        }
    }

    (canvas, source)
}

fn load_or_synthesize_minimap(w: u32, h: u32, mode: BackdropMode) -> (RgbaImage, String) {
    let candidate_file = match mode {
        BackdropMode::Standard => Some((
            AppConfig::cache_dir().join(format!("map_overview_{TARGET_DOTA_PATCH}.png")),
            "vpk_overview",
        )),
        BackdropMode::Minimal => Some((
            AppConfig::cache_dir().join(format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png")),
            "vpk_minimal",
        )),
        BackdropMode::Dark => None,
    };

    if let Some((path, tag)) = candidate_file {
        if path.is_file() {
            if let Ok(raw) = image::open(&path) {
                let src = raw.to_rgba8();
                if src.width() >= 64 && src.height() >= 64 {
                    let aligned = project_overview_to_minimap_block(&src, w, h);
                    return (aligned, tag.to_string());
                }
            }
        }
    }

    (
        synthesize_dark_742a_minimap(w, h),
        "procedural_dark".to_string(),
    )
}

/// Resamples a full `dota.txt` overview texture (`[0..1]`) through `block_uv_to_overview_uv`
/// so the rendered backdrop aligns `<1px` with `tactical_overlay.rs::overview_uv_to_block_uv`.
fn project_overview_to_minimap_block(overview: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    let sw = overview.width() as f32;
    let sh = overview.height() as f32;
    let mut dst = RgbaImage::new(w, h);
    for y in 0..h {
        let v_blk = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u_blk = (x as f32 + 0.5) / w as f32;
            let [u_ov, v_ov] = MapOverviewBounds::block_uv_to_overview_uv(u_blk, v_blk);
            let px = sample_bilinear_rgba(overview, u_ov * (sw - 1.0), v_ov * (sh - 1.0));
            dst.put_pixel(x, y, px);
        }
    }
    dst
}

fn sample_bilinear_rgba(img: &RgbaImage, fx: f32, fy: f32) -> Rgba<u8> {
    let max_x = img.width().saturating_sub(1);
    let max_y = img.height().saturating_sub(1);
    let x0 = (fx.floor().max(0.0) as u32).min(max_x);
    let y0 = (fy.floor().max(0.0) as u32).min(max_y);
    let x1 = (x0 + 1).min(max_x);
    let y1 = (y0 + 1).min(max_y);
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0u8; 4];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - tx) + p10[c] as f32 * tx;
        let bot = p01[c] as f32 * (1.0 - tx) + p11[c] as f32 * tx;
        out[c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
    }
    out[3] = 255;
    Rgba(out)
}

/// Clean headless dark tactical Dota 2 `7.42a` minimap backdrop (river, 3 lanes, bases,
/// Roshan pits, Twin Gates, outer towers) aligned via `block_uv_to_overview_uv`.
pub(crate) fn synthesize_dark_742a_minimap(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    let roshan_pits = [[0.331f32, 0.374], [0.649, 0.645]];
    let twin_gates = [[0.351f32, 0.053], [0.648, 0.946]];
    let towers_rad = [
        [0.166f32, 0.402],
        [0.157, 0.546],
        [0.341, 0.645],
        [0.757, 0.837],
        [0.481, 0.830],
    ];
    let towers_dire = [
        [0.222f32, 0.181],
        [0.493, 0.182],
        [0.544, 0.455],
        [0.643, 0.380],
        [0.838, 0.480],
    ];

    for y in 0..h {
        let v_blk = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u_blk = (x as f32 + 0.5) / w as f32;
            let [u, v] = MapOverviewBounds::block_uv_to_overview_uv(u_blk, v_blk);

            // Base Radiant (SW) vs Dire (NE) terrain tint
            let side_blend = ((u - v) * 0.5 + 0.5).clamp(0.0, 1.0);
            let mut r = 13.0 + 7.0 * (1.0 - side_blend);
            let mut g = 21.0 + 7.0 * (1.0 - side_blend) - 3.0 * side_blend;
            let mut b = 22.0 + 4.0 * side_blend;

            // Subtle tactical coordinate grid
            let gx = ((u * 8.0).fract() - 0.5).abs();
            let gy = ((v * 8.0).fract() - 0.5).abs();
            if gx > 0.485 || gy > 0.485 {
                r += 4.0;
                g += 6.0;
                b += 8.0;
            }

            // Diagonal 7.42a river (NW -> SE along u ≈ v)
            let river_offset = 0.025 * ((u + v - 1.0) * 5.0).sin();
            let river_dist = ((u - v) + river_offset).abs();
            if u > 0.22 && u < 0.78 && v > 0.22 && v < 0.78 && river_dist < 0.042 {
                let f = (1.0 - river_dist / 0.042).powf(0.75);
                r = r * (1.0 - f) + 12.0 * f;
                g = g * (1.0 - f) + 40.0 * f;
                b = b * (1.0 - f) + 58.0 * f;
            }

            // 3 lanes: Mid (u + v ≈ 0.995), Top (left/top edge), Bot (bottom/right edge)
            let mid_dist = (u + v - 0.995).abs();
            let top_lane = ((u - 0.145).abs() < 0.026 && v > 0.13 && v < 0.78)
                || ((v - 0.155).abs() < 0.026 && u > 0.13 && u < 0.80);
            let bot_lane = ((v - 0.845).abs() < 0.026 && u > 0.22 && u < 0.87)
                || ((u - 0.855).abs() < 0.026 && v > 0.22 && v < 0.86);
            if mid_dist < 0.024 || top_lane || bot_lane {
                r += 11.0;
                g += 13.0;
                b += 14.0;
            }

            // Radiant & Dire Highground Bases
            let rad_base_d = ((u - 0.106).powi(2) + (v - 0.866).powi(2)).sqrt();
            if rad_base_d < 0.155 {
                let f = (1.0 - rad_base_d / 0.155).clamp(0.0, 1.0);
                r += 10.0 * f;
                g += 28.0 * f;
                b += 16.0 * f;
            }
            let dire_base_d = ((u - 0.878).powi(2) + (v - 0.152).powi(2)).sqrt();
            if dire_base_d < 0.155 {
                let f = (1.0 - dire_base_d / 0.155).clamp(0.0, 1.0);
                r += 28.0 * f;
                g += 10.0 * f;
                b += 14.0 * f;
            }

            // Roshan pits
            for [ru, rv] in roshan_pits {
                let d = ((u - ru).powi(2) + (v - rv).powi(2)).sqrt();
                if d < 0.022 {
                    r = 34.0;
                    g = 24.0;
                    b = 46.0;
                }
            }

            // Twin Gates
            for [gu, gv] in twin_gates {
                let d = ((u - gu).powi(2) + (v - gv).powi(2)).sqrt();
                if d < 0.014 {
                    r = 24.0;
                    g = 84.0;
                    b = 112.0;
                }
            }

            // Outer tower pips
            for [tu, tv] in towers_rad {
                let d = ((u - tu).powi(2) + (v - tv).powi(2)).sqrt();
                if d < 0.0085 {
                    r = 46.0;
                    g = 118.0;
                    b = 76.0;
                }
            }
            for [tu, tv] in towers_dire {
                let d = ((u - tu).powi(2) + (v - tv).powi(2)).sqrt();
                if d < 0.0085 {
                    r = 128.0;
                    g = 52.0;
                    b = 58.0;
                }
            }

            img.put_pixel(
                x,
                y,
                Rgba([
                    r.round().clamp(0.0, 255.0) as u8,
                    g.round().clamp(0.0, 255.0) as u8,
                    b.round().clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    img
}

// ============================================================================
// 6 Canonical Dota 2 7.42a Tactical Scenarios
// ============================================================================

fn overview_742a() -> MapOverviewBounds {
    MapOverviewBounds {
        patch: TARGET_DOTA_PATCH.to_string(),
        pos_x: -9472.0,
        pos_y: 9472.0,
        scale: 18.5,
        overview_res: 1024.0,
    }
}

/// Authentic `7.42a` VPK 29-zone centers & world radii matching `tactical_engine_tests::test_geom()`.
fn zone_anchor_742a(id: TacticalZoneId) -> ([f32; 2], f32) {
    match id {
        TacticalZoneId::RadiantBase => ([0.106, 0.866], 2100.0),
        TacticalZoneId::RadiantMidLane => ([0.388, 0.605], 1450.0),
        TacticalZoneId::RadiantMainJungle => ([0.409, 0.716], 1550.0),
        TacticalZoneId::RadiantMainFront => ([0.548, 0.743], 1550.0),
        TacticalZoneId::RadiantSafeBack => ([0.439, 0.893], 1550.0),
        TacticalZoneId::RadiantSafeOuter => ([0.702, 0.891], 1600.0),
        TacticalZoneId::RadiantTriangle => ([0.259, 0.514], 1550.0),
        TacticalZoneId::RadiantOffLane => ([0.161, 0.474], 1450.0),
        TacticalZoneId::RadiantOffOuter => ([0.070, 0.529], 1550.0),
        TacticalZoneId::RadiantTormentor => ([0.896, 0.733], 1500.0),
        TacticalZoneId::DireBase => ([0.878, 0.152], 2100.0),
        TacticalZoneId::DireMidLane => ([0.593, 0.418], 1450.0),
        TacticalZoneId::DireMainJungle => ([0.560, 0.322], 1550.0),
        TacticalZoneId::DireMainFront => ([0.451, 0.253], 1550.0),
        TacticalZoneId::DireSafeBack => ([0.539, 0.120], 1550.0),
        TacticalZoneId::DireSafeOuter => ([0.286, 0.117], 1600.0),
        TacticalZoneId::DireTriangle => ([0.704, 0.511], 1550.0),
        TacticalZoneId::DireOffLane => ([0.834, 0.549], 1450.0),
        TacticalZoneId::DireOffOuter => ([0.932, 0.500], 1550.0),
        TacticalZoneId::DireTormentor => ([0.098, 0.222], 1500.0),
        TacticalZoneId::TopRiverRoshan => ([0.331, 0.374], 1450.0),
        TacticalZoneId::TopPowerRune => ([0.413, 0.441], 1350.0),
        TacticalZoneId::MidRiver => ([0.489, 0.510], 1350.0),
        TacticalZoneId::BotPowerRune => ([0.562, 0.564], 1350.0),
        TacticalZoneId::BotRiverRoshan => ([0.649, 0.645], 1450.0),
        TacticalZoneId::TopLaneMidpoint => ([0.228, 0.198], 1550.0),
        TacticalZoneId::BotLaneMidpoint => ([0.803, 0.805], 1550.0),
        TacticalZoneId::RiverFloodedMid => ([0.301, 0.278], 1450.0),
        TacticalZoneId::RiverFloodedBot => ([0.728, 0.730], 1450.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_zone_state(
    zone_id: TacticalZoneId,
    danger_score: f32,
    farm_yield_score: f32,
    risk_level: RiskLevel,
    expected_enemies: f32,
    threat_source: ZoneThreatSource,
    has_ally_tower: bool,
    has_ally_vision: bool,
    reason_short: &str,
    map_tag_short: &str,
) -> ZoneDecisionState {
    let ov = overview_742a();
    let (center_uv, radius_world) = zone_anchor_742a(zone_id);
    let radius_uv = (radius_world / ov.world_span()).clamp(0.07, 0.13);
    ZoneDecisionState {
        zone_id,
        zh_name: zone_id.zh_name().to_string(),
        center_uv,
        radius_uv,
        danger_score,
        farm_yield_score,
        farm_rec_score: (farm_yield_score * (1.0 - danger_score)).clamp(0.0, 1.0),
        risk_level,
        expected_enemies,
        top_threat_hero: None,
        has_ally_tower,
        has_ally_vision,
        reason_short: reason_short.to_string(),
        threat_source,
        anchor_uv: Some(center_uv),
        map_tag_short: map_tag_short.to_string(),
        barrier_vision: if has_ally_vision { 0.65 } else { 0.0 },
        ally_backup_count: if has_ally_tower { 1 } else { 0 },
    }
}

fn make_badge(slug: &str, zh_short: &str, state: &str) -> EnemyItemBadge {
    EnemyItemBadge {
        slug: slug.to_string(),
        zh_short: zh_short.to_string(),
        state: state.to_string(),
    }
}

fn make_wave(
    lane: u8,
    spawn_clock: i32,
    uv: [f32; 2],
    meet_uv: [f32; 2],
    progress: f32,
    is_clashing: bool,
    is_flagbearer: bool,
) -> SimulatedEnemyWave {
    let ov = overview_742a();
    SimulatedEnemyWave {
        lane,
        wave_spawn_clock: spawn_clock,
        progress_rad_to_dire: progress,
        stop_progress_rad_to_dire: progress,
        world_pos: ov.uv_to_world(uv[0], uv[1]),
        uv,
        meet_uv,
        march_path_uvs: if is_clashing {
            Vec::new()
        } else {
            vec![uv, meet_uv]
        },
        eta_to_meet_secs: if is_clashing { 0.0 } else { 7.5 },
        is_clashing,
        is_flagbearer,
        is_simulated_fog: !is_clashing,
    }
}

/// Builds a smooth 32x32 Gaussian threat risk field (`0..=255`) from `(u_ov, v_ov, sigma, peak)` lobes.
fn synthesize_risk_field_32(lobes: &[([f32; 2], f32, f32)]) -> Vec<u8> {
    let mut grid = vec![0u8; 32 * 32];
    for gy in 0..32usize {
        let v = (gy as f32 + 0.5) / 32.0;
        for gx in 0..32usize {
            let u = (gx as f32 + 0.5) / 32.0;
            let mut acc = 0.0f32;
            for &([lu, lv], sigma, peak) in lobes {
                let d2 = (u - lu).powi(2) + (v - lv).powi(2);
                let val = peak * (-d2 / (2.0 * sigma * sigma)).exp();
                acc = acc.max(val);
            }
            let q = if acc < 0.08 {
                0
            } else {
                (acc.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            grid[gy * 32 + gx] = q;
        }
    }
    grid
}

pub(crate) fn builtin_scenarios_742a() -> Vec<PreviewScenario> {
    vec![
        scenario_01_farm_safe_route(),
        scenario_02_farm_stack_pull_tp(),
        scenario_03_gank_evac_critical(),
        scenario_04_smoke_alert_ghosts(),
        scenario_05_hunt_countergank(),
        scenario_06_unlocked_item_strip(),
    ]
}

fn scenario_01_farm_safe_route() -> PreviewScenario {
    let ov = overview_742a();
    let route = FarmRoutePlan {
        patch: TARGET_DOTA_PATCH.to_string(),
        minute_bucket: 12,
        secs_left_in_minute: 15,
        planned_at_clock: 765,
        total_expected_gold: 465,
        total_expected_xp: 685,
        steps: vec![
            FarmRouteStep {
                step_index: 1,
                kind: FarmStepKind::LaneWave,
                node_key: "lane:2:750".to_string(),
                label_zh: "下路兵线".to_string(),
                world_pos: ov.uv_to_world(0.635, 0.855),
                uv: [0.635, 0.855],
                zone_id: TacticalZoneId::RadiantSafeOuter,
                eta_secs: 5.2,
                clear_secs: 4.0,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: vec![[0.525, 0.880], [0.585, 0.868]],
                expected_gold: 215.0,
                expected_xp: 297.0,
                risk_score: 0.14,
                stack_second: None,
            },
            FarmRouteStep {
                step_index: 2,
                kind: FarmStepKind::NeutralCamp,
                node_key: "camp:neutralcamp_good_4".to_string(),
                label_zh: "前野中野".to_string(),
                world_pos: ov.uv_to_world(0.510, 0.774),
                uv: [0.510, 0.774],
                zone_id: TacticalZoneId::RadiantMainFront,
                eta_secs: 13.4,
                clear_secs: 4.6,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: vec![[0.578, 0.818]],
                expected_gold: 112.0,
                expected_xp: 175.0,
                risk_score: 0.18,
                stack_second: None,
            },
            FarmRouteStep {
                step_index: 3,
                kind: FarmStepKind::NeutralCamp,
                node_key: "camp_next:neutralcamp_good_5".to_string(),
                label_zh: "内野大野".to_string(),
                world_pos: ov.uv_to_world(0.423, 0.677),
                uv: [0.423, 0.677],
                zone_id: TacticalZoneId::RadiantMainJungle,
                eta_secs: 24.0,
                clear_secs: 5.0,
                is_next_minute: true,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 138.0,
                expected_xp: 213.0,
                risk_score: 0.12,
                stack_second: None,
            },
        ],
        summary_short: "剩15s +465g · 下路兵线→前野中野 ⇢ 内野大野".to_string(),
        replan_reason: "7.42a 安全发育路径".to_string(),
        role_style: FarmRoleStyle::SafeCarry,
    };

    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 765,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.462, 0.906]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![
            make_zone_state(
                TacticalZoneId::RadiantSafeBack,
                0.10,
                0.82,
                RiskLevel::Safe,
                0.05,
                ZoneThreatSource::None,
                true,
                true,
                "安全",
                "",
            ),
            make_zone_state(
                TacticalZoneId::RadiantSafeOuter,
                0.14,
                0.88,
                RiskLevel::Safe,
                0.08,
                ZoneThreatSource::None,
                true,
                true,
                "兵线可收",
                "",
            ),
            make_zone_state(
                TacticalZoneId::RadiantMainJungle,
                0.12,
                0.86,
                RiskLevel::Safe,
                0.06,
                ZoneThreatSource::None,
                true,
                true,
                "安全",
                "",
            ),
            make_zone_state(
                TacticalZoneId::DireMainJungle,
                0.46,
                0.68,
                RiskLevel::Caution,
                1.1,
                ZoneThreatSource::Visible,
                false,
                false,
                "敌主野发育",
                "",
            ),
        ],
        top_safe_farm: vec![
            TacticalZoneId::RadiantSafeOuter,
            TacticalZoneId::RadiantMainJungle,
        ],
        top_danger_zones: Vec::new(),
        hunt_targets: Vec::new(),
        enemies: vec![
            EnemyCardSummary {
                hero_id: 44,
                hero_name: "幻影刺客".to_string(),
                assigned_pos: 1,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.286, 0.117]),
                last_facing_world: Some([-0.9, 0.2]),
                last_facing_confidence: 0.85,
                predicted_zone: TacticalZoneId::DireSafeOuter,
                predicted_uv: [0.286, 0.117],
                predicted_prob: 0.95,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("bfury", "狂战", "omen")],
            },
            EnemyCardSummary {
                hero_id: 13,
                hero_name: "帕克".to_string(),
                assigned_pos: 2,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.555, 0.445]),
                last_facing_world: Some([-0.7, -0.7]),
                last_facing_confidence: 0.82,
                predicted_zone: TacticalZoneId::DireMidLane,
                predicted_uv: [0.555, 0.445],
                predicted_prob: 0.92,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("witch_blade", "巫师", "prior")],
            },
            EnemyCardSummary {
                hero_id: 2,
                hero_name: "斧王".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.815, 0.625]),
                last_facing_world: Some([0.0, -1.0]),
                last_facing_confidence: 0.78,
                predicted_zone: TacticalZoneId::DireOffLane,
                predicted_uv: [0.815, 0.625],
                predicted_prob: 0.88,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![make_badge("blink", "跳", "omen")],
            },
            EnemyCardSummary {
                hero_id: 71,
                hero_name: "裂魂人".to_string(),
                assigned_pos: 4,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 6,
                last_seen_uv: Some([0.451, 0.253]),
                last_facing_world: Some([0.4, -0.9]),
                last_facing_confidence: 0.68,
                predicted_zone: TacticalZoneId::DireMainFront,
                predicted_uv: [0.490, 0.300],
                predicted_prob: 0.56,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            },
            EnemyCardSummary {
                hero_id: 26,
                hero_name: "莱恩".to_string(),
                assigned_pos: 5,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.310, 0.145]),
                last_facing_world: Some([-0.6, 0.5]),
                last_facing_confidence: 0.72,
                predicted_zone: TacticalZoneId::DireSafeOuter,
                predicted_uv: [0.310, 0.145],
                predicted_prob: 0.90,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            },
        ],
        summary_line: route.summary_short.clone(),
        farm_route: Some(route),
        simulated_enemy_waves: vec![
            make_wave(0, 750, [0.245, 0.185], [0.228, 0.198], 0.34, false, false),
            make_wave(1, 750, [0.525, 0.475], [0.489, 0.510], 0.54, false, true),
            make_wave(2, 750, [0.648, 0.852], [0.648, 0.852], 0.44, true, false),
        ],
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.12,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    PreviewScenario {
        id: "01_farm_safe_route".to_string(),
        title: "Safe Pos 1 Farm Route".to_string(),
        description: "Calm 12:45 Radiant carry route with 2 curved GridNav steps + 1 post-:00 dashed anchor & enemy creep waves.".to_string(),
        snapshot: snap,
    }
}

fn scenario_02_farm_stack_pull_tp() -> PreviewScenario {
    let ov = overview_742a();
    let route = FarmRoutePlan {
        patch: TARGET_DOTA_PATCH.to_string(),
        minute_bucket: 14,
        secs_left_in_minute: 8,
        planned_at_clock: 892,
        total_expected_gold: 585,
        total_expected_xp: 840,
        steps: vec![
            FarmRouteStep {
                step_index: 1,
                kind: FarmStepKind::StackCamp,
                node_key: "stack:neutralcamp_good_8".to_string(),
                label_zh: "拉远古双野".to_string(),
                world_pos: ov.uv_to_world(0.235, 0.505),
                uv: [0.235, 0.505],
                zone_id: TacticalZoneId::RadiantTriangle,
                eta_secs: 3.1,
                clear_secs: 2.0,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: vec![[0.262, 0.482]],
                expected_gold: 210.0,
                expected_xp: 315.0,
                risk_score: 0.16,
                stack_second: Some(53),
            },
            FarmRouteStep {
                step_index: 2,
                kind: FarmStepKind::LaneWave,
                node_key: "lane:2:870:tp".to_string(),
                label_zh: "TP下路大波".to_string(),
                world_pos: ov.uv_to_world(0.803, 0.805),
                uv: [0.803, 0.805],
                zone_id: TacticalZoneId::BotLaneMidpoint,
                eta_secs: 7.5,
                clear_secs: 4.2,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: true,
                tp_tower_uv: Some([0.757, 0.837]),
                waypoints_uv: Vec::new(),
                expected_gold: 230.0,
                expected_xp: 320.0,
                risk_score: 0.24,
                stack_second: None,
            },
            FarmRouteStep {
                step_index: 3,
                kind: FarmStepKind::Objective,
                node_key: "lane_next:0:900:gate".to_string(),
                label_zh: "传送门上路".to_string(),
                world_pos: ov.uv_to_world(0.286, 0.117),
                uv: [0.286, 0.117],
                zone_id: TacticalZoneId::DireSafeOuter,
                eta_secs: 26.0,
                clear_secs: 5.5,
                is_next_minute: true,
                via_twin_gate: true,
                twin_gate_uvs: Some(([0.648, 0.946], [0.351, 0.053])),
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 145.0,
                expected_xp: 205.0,
                risk_score: 0.34,
                stack_second: None,
            },
        ],
        summary_short: "剩8s +585g · 53s拉远古→TP下路大波 ⇢ 传送门上路".to_string(),
        replan_reason: "52s卡点拉远古+跨图TP收线".to_string(),
        role_style: FarmRoleStyle::SafeCarry,
    };

    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 892,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.288, 0.448]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![
            make_zone_state(
                TacticalZoneId::RadiantTriangle,
                0.16,
                0.92,
                RiskLevel::Safe,
                0.10,
                ZoneThreatSource::None,
                true,
                true,
                "53s可拉远古",
                "",
            ),
            make_zone_state(
                TacticalZoneId::BotLaneMidpoint,
                0.24,
                0.90,
                RiskLevel::Safe,
                0.15,
                ZoneThreatSource::None,
                true,
                true,
                "塔前大波兵",
                "",
            ),
            make_zone_state(
                TacticalZoneId::DireSafeOuter,
                0.34,
                0.76,
                RiskLevel::Safe,
                0.28,
                ZoneThreatSource::None,
                false,
                false,
                "门后可转线",
                "",
            ),
        ],
        top_safe_farm: vec![
            TacticalZoneId::RadiantTriangle,
            TacticalZoneId::BotLaneMidpoint,
        ],
        top_danger_zones: Vec::new(),
        hunt_targets: Vec::new(),
        enemies: vec![
            EnemyCardSummary {
                hero_id: 11,
                hero_name: "影魔".to_string(),
                assigned_pos: 1,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.560, 0.322]),
                last_facing_world: Some([0.5, 0.8]),
                last_facing_confidence: 0.80,
                predicted_zone: TacticalZoneId::DireMainJungle,
                predicted_uv: [0.560, 0.322],
                predicted_prob: 0.94,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("black_king_bar", "BKB", "omen")],
            },
            EnemyCardSummary {
                hero_id: 106,
                hero_name: "灰烬之灵".to_string(),
                assigned_pos: 2,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.580, 0.420]),
                last_facing_world: Some([-0.7, -0.7]),
                last_facing_confidence: 0.84,
                predicted_zone: TacticalZoneId::DireMidLane,
                predicted_uv: [0.580, 0.420],
                predicted_prob: 0.92,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("maelstrom", "电锤", "confirmed")],
            },
            EnemyCardSummary {
                hero_id: 129,
                hero_name: "玛尔斯".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 9,
                last_seen_uv: Some([0.665, 0.495]),
                last_facing_world: Some([-0.8, 0.2]),
                last_facing_confidence: 0.72,
                predicted_zone: TacticalZoneId::DireTriangle,
                predicted_uv: [0.640, 0.490],
                predicted_prob: 0.62,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![make_badge("blink", "跳", "confirmed")],
            },
            EnemyCardSummary {
                hero_id: 19,
                hero_name: "小小".to_string(),
                assigned_pos: 4,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.489, 0.510]),
                last_facing_world: Some([0.3, 0.9]),
                last_facing_confidence: 0.76,
                predicted_zone: TacticalZoneId::MidRiver,
                predicted_uv: [0.489, 0.510],
                predicted_prob: 0.91,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("blink", "跳", "omen")],
            },
            EnemyCardSummary {
                hero_id: 86,
                hero_name: "拉比克".to_string(),
                assigned_pos: 5,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.539, 0.145]),
                last_facing_world: Some([-0.4, 0.8]),
                last_facing_confidence: 0.70,
                predicted_zone: TacticalZoneId::DireSafeBack,
                predicted_uv: [0.539, 0.145],
                predicted_prob: 0.89,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            },
        ],
        summary_line: route.summary_short.clone(),
        farm_route: Some(route),
        simulated_enemy_waves: vec![
            make_wave(2, 870, [0.808, 0.798], [0.765, 0.835], 0.56, false, true),
            make_wave(0, 870, [0.335, 0.165], [0.228, 0.198], 0.42, false, false),
        ],
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.18,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    PreviewScenario {
        id: "02_farm_stack_pull_tp".to_string(),
        title: "Ancient Stack (:52) + TP + Twin Gate".to_string(),
        description: "14:52 Radiant Triangle Ancient stack-pull (:53) chained into cross-map TP to Bot T1 and 7.42a Twin Gate rotation.".to_string(),
        snapshot: snap,
    }
}

fn scenario_03_gank_evac_critical() -> PreviewScenario {
    let risk_field_32 = synthesize_risk_field_32(&[
        ([0.728, 0.730], 0.095, 0.96),
        ([0.649, 0.645], 0.085, 0.78),
        ([0.585, 0.735], 0.080, 0.62),
    ]);

    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 1090,
        daytime: false,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.665, 0.855]),
        smoke_risk: RiskLevel::Danger,
        global_alerts: Vec::new(),
        zones: vec![
            make_zone_state(
                TacticalZoneId::RadiantSafeBack,
                0.15,
                0.74,
                RiskLevel::Safe,
                0.10,
                ZoneThreatSource::None,
                true,
                true,
                "安全撤退点",
                "",
            ),
            make_zone_state(
                TacticalZoneId::RadiantMainJungle,
                0.20,
                0.78,
                RiskLevel::Safe,
                0.15,
                ZoneThreatSource::None,
                true,
                true,
                "次选安全区",
                "",
            ),
            make_zone_state(
                TacticalZoneId::RadiantSafeOuter,
                0.86,
                0.72,
                RiskLevel::Critical,
                2.4,
                ZoneThreatSource::FogAmbush,
                false,
                false,
                "敌包抄高危",
                "危",
            ),
            make_zone_state(
                TacticalZoneId::RiverFloodedBot,
                0.88,
                0.58,
                RiskLevel::Critical,
                2.2,
                ZoneThreatSource::FogAmbush,
                false,
                false,
                "下河道疑抓",
                "疑抓",
            ),
            make_zone_state(
                TacticalZoneId::BotRiverRoshan,
                0.68,
                0.50,
                RiskLevel::Danger,
                1.5,
                ZoneThreatSource::FogAmbush,
                false,
                false,
                "河道包抄",
                "包抄",
            ),
        ],
        top_safe_farm: vec![
            TacticalZoneId::RadiantSafeBack,
            TacticalZoneId::RadiantMainJungle,
        ],
        top_danger_zones: vec![
            TacticalZoneId::RiverFloodedBot,
            TacticalZoneId::BotRiverRoshan,
        ],
        hunt_targets: Vec::new(),
        enemies: vec![
            EnemyCardSummary {
                hero_id: 2,
                hero_name: "斧王".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 5,
                last_seen_uv: Some([0.755, 0.675]),
                last_facing_world: Some([-0.55, -0.84]),
                last_facing_confidence: 0.90,
                predicted_zone: TacticalZoneId::RiverFloodedBot,
                predicted_uv: [0.728, 0.730],
                predicted_prob: 0.76,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("blink", "跳", "confirmed")],
            },
            EnemyCardSummary {
                hero_id: 13,
                hero_name: "帕克".to_string(),
                assigned_pos: 2,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 7,
                last_seen_uv: Some([0.612, 0.610]),
                last_facing_world: Some([0.45, -0.89]),
                last_facing_confidence: 0.86,
                predicted_zone: TacticalZoneId::BotRiverRoshan,
                predicted_uv: [0.649, 0.645],
                predicted_prob: 0.68,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![
                    make_badge("blink", "跳", "confirmed"),
                    make_badge("orchid", "紫苑", "omen"),
                ],
            },
            EnemyCardSummary {
                hero_id: 71,
                hero_name: "裂魂人".to_string(),
                assigned_pos: 4,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 11,
                last_seen_uv: Some([0.562, 0.564]),
                last_facing_world: Some([0.65, -0.76]),
                last_facing_confidence: 0.78,
                predicted_zone: TacticalZoneId::RadiantMainFront,
                predicted_uv: [0.600, 0.700],
                predicted_prob: 0.61,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("invis_sword", "隐刀", "prior")],
            },
            EnemyCardSummary {
                hero_id: 44,
                hero_name: "幻影刺客".to_string(),
                assigned_pos: 1,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.286, 0.117]),
                last_facing_world: Some([-0.8, 0.1]),
                last_facing_confidence: 0.82,
                predicted_zone: TacticalZoneId::DireSafeOuter,
                predicted_uv: [0.286, 0.117],
                predicted_prob: 0.96,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("black_king_bar", "BKB", "omen")],
            },
            EnemyCardSummary {
                hero_id: 26,
                hero_name: "莱恩".to_string(),
                assigned_pos: 5,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.790, 0.760]),
                last_facing_world: Some([-0.7, -0.7]),
                last_facing_confidence: 0.88,
                predicted_zone: TacticalZoneId::BotLaneMidpoint,
                predicted_uv: [0.790, 0.760],
                predicted_prob: 0.94,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("blink", "跳", "confirmed")],
            },
        ],
        summary_line: "高危撤退! 敌方下河道包抄 · 速退天辉下后野".to_string(),
        farm_route: None,
        simulated_enemy_waves: vec![make_wave(
            2,
            1080,
            [0.745, 0.840],
            [0.675, 0.855],
            0.48,
            true,
            false,
        )],
        self_danger_level: RiskLevel::Critical,
        self_danger_score: 0.86,
        evacuating: true,
        evacuation_safe_zones: vec![
            TacticalZoneId::RadiantSafeBack,
            TacticalZoneId::RadiantMainJungle,
        ],
        risk_field_32,
        threat_tracks: vec![
            ThreatTrack {
                track_id: 101,
                uv: [0.715, 0.735],
                radius_uv: 0.105,
                score: 0.88,
                risk_level: RiskLevel::Critical,
                kind: ThreatTrackKind::FogAmbush,
                zone_id: TacticalZoneId::RiverFloodedBot,
                label: "疑抓".to_string(),
                opacity: 1.0,
                confirmed: true,
                age_secs: 4.2,
                missing_ttl_secs: 2.4,
            },
            ThreatTrack {
                track_id: 102,
                uv: [0.605, 0.655],
                radius_uv: 0.095,
                score: 0.68,
                risk_level: RiskLevel::Danger,
                kind: ThreatTrackKind::FogAmbush,
                zone_id: TacticalZoneId::BotRiverRoshan,
                label: "包抄".to_string(),
                opacity: 0.92,
                confirmed: true,
                age_secs: 2.6,
                missing_ttl_secs: 2.4,
            },
        ],
        hunt_counter_gank_zones: Vec::new(),
    };

    PreviewScenario {
        id: "03_gank_evac_critical".to_string(),
        title: "Critical Gank Evacuation + 32x32 Risk Cloud".to_string(),
        description: "18:10 nighttime gank pincer with Critical self danger, active evacuation cues, 32x32 threat heatmap, and confirmed ThreatTracks.".to_string(),
        snapshot: snap,
    }
}

fn scenario_04_smoke_alert_ghosts() -> PreviewScenario {
    let risk_field_32 =
        synthesize_risk_field_32(&[([0.562, 0.564], 0.105, 0.88), ([0.635, 0.485], 0.090, 0.74)]);

    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 1280,
        daytime: false,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.409, 0.716]),
        smoke_risk: RiskLevel::Critical,
        global_alerts: vec![GlobalAlert {
            id: "smoke_1280".to_string(),
            severity: RiskLevel::Critical,
            title: "疑似开雾!".to_string(),
            detail: "3名敌方在夜魇中路/三角集体消失 · 警惕开雾抓人".to_string(),
            clock_time: 1280,
        }],
        zones: vec![
            make_zone_state(
                TacticalZoneId::RadiantBase,
                0.08,
                0.45,
                RiskLevel::Safe,
                0.05,
                ZoneThreatSource::None,
                true,
                true,
                "高地安全",
                "",
            ),
            make_zone_state(
                TacticalZoneId::RadiantTriangle,
                0.24,
                0.80,
                RiskLevel::Safe,
                0.20,
                ZoneThreatSource::None,
                true,
                true,
                "高台视野",
                "",
            ),
            make_zone_state(
                TacticalZoneId::BotPowerRune,
                0.90,
                0.40,
                RiskLevel::Critical,
                2.8,
                ZoneThreatSource::SmokeFog,
                false,
                false,
                "开雾路径",
                "开雾",
            ),
        ],
        top_safe_farm: vec![TacticalZoneId::RadiantTriangle, TacticalZoneId::RadiantBase],
        top_danger_zones: vec![TacticalZoneId::BotPowerRune],
        hunt_targets: Vec::new(),
        enemies: vec![
            // 1. Visible hero
            EnemyCardSummary {
                hero_id: 11,
                hero_name: "影魔".to_string(),
                assigned_pos: 1,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.286, 0.117]),
                last_facing_world: Some([-0.9, 0.1]),
                last_facing_confidence: 0.88,
                predicted_zone: TacticalZoneId::DireSafeOuter,
                predicted_uv: [0.286, 0.117],
                predicted_prob: 0.96,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("black_king_bar", "BKB", "confirmed")],
            },
            // 2. Fresh 0s fog ghost (amber highlight + "刚" tag)
            EnemyCardSummary {
                hero_id: 13,
                hero_name: "帕克".to_string(),
                assigned_pos: 2,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.593, 0.418]),
                last_facing_world: Some([-0.707, -0.707]),
                last_facing_confidence: 0.92,
                predicted_zone: TacticalZoneId::BotPowerRune,
                predicted_uv: [0.562, 0.564],
                predicted_prob: 0.66,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![
                    make_badge("blink", "跳", "confirmed"),
                    make_badge("smoke_of_deceit", "雾", "omen"),
                ],
            },
            // 3. Aged 16s fog ghost (attenuated red ring + "16s" tag)
            EnemyCardSummary {
                hero_id: 129,
                hero_name: "玛尔斯".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 16,
                last_seen_uv: Some([0.704, 0.511]),
                last_facing_world: Some([-0.65, -0.76]),
                last_facing_confidence: 0.72,
                predicted_zone: TacticalZoneId::BotPowerRune,
                predicted_uv: [0.585, 0.575],
                predicted_prob: 0.58,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![
                    make_badge("blink", "跳", "confirmed"),
                    make_badge("black_king_bar", "BKB", "omen"),
                ],
            },
            // 4. Fresh 3s fog ghost (amber highlight)
            EnemyCardSummary {
                hero_id: 26,
                hero_name: "莱恩".to_string(),
                assigned_pos: 5,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 3,
                last_seen_uv: Some([0.648, 0.468]),
                last_facing_world: Some([-0.82, -0.57]),
                last_facing_confidence: 0.85,
                predicted_zone: TacticalZoneId::BotPowerRune,
                predicted_uv: [0.570, 0.550],
                predicted_prob: 0.64,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("smoke_of_deceit", "雾", "confirmed")],
            },
            // 5. Dead hero (grayed in top strip, no map ghost)
            EnemyCardSummary {
                hero_id: 71,
                hero_name: "裂魂人".to_string(),
                assigned_pos: 4,
                alive: false,
                visible_now: false,
                ever_seen: true,
                missing_secs: 28,
                last_seen_uv: Some([0.489, 0.510]),
                last_facing_world: None,
                last_facing_confidence: 0.0,
                predicted_zone: TacticalZoneId::DireBase,
                predicted_uv: [0.878, 0.152],
                predicted_prob: 1.0,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("invis_sword", "隐刀", "prior")],
            },
        ],
        summary_line: "疑似开雾! 3敌在夜魇中路/三角消失 · 靠拢高地与视野".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Danger,
        self_danger_score: 0.72,
        evacuating: true,
        evacuation_safe_zones: vec![TacticalZoneId::RadiantBase, TacticalZoneId::RadiantTriangle],
        risk_field_32,
        threat_tracks: vec![ThreatTrack {
            track_id: 201,
            uv: [0.562, 0.564],
            radius_uv: 0.115,
            score: 0.91,
            risk_level: RiskLevel::Critical,
            kind: ThreatTrackKind::SmokeFog,
            zone_id: TacticalZoneId::BotPowerRune,
            label: "开雾".to_string(),
            opacity: 1.0,
            confirmed: true,
            age_secs: 3.4,
            missing_ttl_secs: 2.4,
        }],
        hunt_counter_gank_zones: Vec::new(),
    };

    PreviewScenario {
        id: "04_smoke_alert_ghosts".to_string(),
        title: "Critical Smoke Alert + Fog Ghost Lifecycle".to_string(),
        description: "21:20 Critical smoke banner + SmokeFog track + full enemy state matrix (visible, fresh 0s amber ghost, 16s aged ghost, dead hero).".to_string(),
        snapshot: snap,
    }
}

fn scenario_05_hunt_countergank() -> PreviewScenario {
    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 1410,
        daytime: true,
        mode: TacticalHudMode::Hunt,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.388, 0.605]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![
            make_zone_state(
                TacticalZoneId::DireSafeOuter,
                0.26,
                0.65,
                RiskLevel::Safe,
                1.0,
                ZoneThreatSource::Visible,
                false,
                true,
                "孤立1号位",
                "",
            ),
            make_zone_state(
                TacticalZoneId::DireMainJungle,
                0.48,
                0.70,
                RiskLevel::Caution,
                1.2,
                ZoneThreatSource::FogAmbush,
                false,
                false,
                "疑单刷野",
                "",
            ),
            make_zone_state(
                TacticalZoneId::DireMidLane,
                0.74,
                0.52,
                RiskLevel::Danger,
                1.9,
                ZoneThreatSource::FogAmbush,
                false,
                false,
                "反蹲集结",
                "2人反蹲",
            ),
        ],
        top_safe_farm: Vec::new(),
        top_danger_zones: vec![TacticalZoneId::DireMidLane],
        hunt_targets: vec![
            HuntTargetRec {
                hero_id: 44,
                hero_name: "幻影刺客".to_string(),
                assigned_pos: 1,
                visible_now: true,
                missing_secs: 0,
                primary_zone: TacticalZoneId::DireSafeOuter,
                primary_zone_name: TacticalZoneId::DireSafeOuter.zh_name().to_string(),
                primary_uv: [0.286, 0.117],
                primary_prob: 0.96,
                secondary_zone: Some((
                    TacticalZoneId::DireSafeBack,
                    TacticalZoneId::DireSafeBack.zh_name().to_string(),
                    0.04,
                )),
                isolation_score: 0.88,
                counter_gank_risk: RiskLevel::Safe,
                gank_window_score: 0.91,
                approach_secs: 11.5,
                defensive_items: vec!["BKB".to_string(), "分身".to_string()],
                reason_short: "孤立带线 · 队友远离".to_string(),
            },
            HuntTargetRec {
                hero_id: 106,
                hero_name: "灰烬之灵".to_string(),
                assigned_pos: 2,
                visible_now: false,
                missing_secs: 9,
                primary_zone: TacticalZoneId::DireMainJungle,
                primary_zone_name: TacticalZoneId::DireMainJungle.zh_name().to_string(),
                primary_uv: [0.560, 0.322],
                primary_prob: 0.68,
                secondary_zone: Some((
                    TacticalZoneId::DireMidLane,
                    TacticalZoneId::DireMidLane.zh_name().to_string(),
                    0.22,
                )),
                isolation_score: 0.72,
                counter_gank_risk: RiskLevel::Caution,
                gank_window_score: 0.74,
                approach_secs: 8.2,
                defensive_items: vec!["盘子".to_string(), "吹风".to_string()],
                reason_short: "打野落单 · 警惕中路支援".to_string(),
            },
        ],
        enemies: vec![
            EnemyCardSummary {
                hero_id: 44,
                hero_name: "幻影刺客".to_string(),
                assigned_pos: 1,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.286, 0.117]),
                last_facing_world: Some([-0.9, 0.0]),
                last_facing_confidence: 0.86,
                predicted_zone: TacticalZoneId::DireSafeOuter,
                predicted_uv: [0.286, 0.117],
                predicted_prob: 0.96,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![
                    make_badge("black_king_bar", "BKB", "confirmed"),
                    make_badge("manta", "分身", "omen"),
                ],
            },
            EnemyCardSummary {
                hero_id: 106,
                hero_name: "灰烬之灵".to_string(),
                assigned_pos: 2,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 9,
                last_seen_uv: Some([0.542, 0.355]),
                last_facing_world: Some([0.3, 0.9]),
                last_facing_confidence: 0.76,
                predicted_zone: TacticalZoneId::DireMainJungle,
                predicted_uv: [0.560, 0.322],
                predicted_prob: 0.68,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("cyclone", "吹风", "confirmed")],
            },
            EnemyCardSummary {
                hero_id: 2,
                hero_name: "斧王".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.825, 0.560]),
                last_facing_world: Some([0.1, -0.9]),
                last_facing_confidence: 0.80,
                predicted_zone: TacticalZoneId::DireOffLane,
                predicted_uv: [0.825, 0.560],
                predicted_prob: 0.93,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("blink", "跳", "confirmed")],
            },
            EnemyCardSummary {
                hero_id: 19,
                hero_name: "小小".to_string(),
                assigned_pos: 4,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 12,
                last_seen_uv: Some([0.625, 0.425]),
                last_facing_world: Some([-0.4, 0.8]),
                last_facing_confidence: 0.74,
                predicted_zone: TacticalZoneId::DireMidLane,
                predicted_uv: [0.615, 0.405],
                predicted_prob: 0.64,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("blink", "跳", "confirmed")],
            },
            EnemyCardSummary {
                hero_id: 86,
                hero_name: "拉比克".to_string(),
                assigned_pos: 5,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 7,
                last_seen_uv: Some([0.505, 0.165]),
                last_facing_world: Some([-0.9, 0.3]),
                last_facing_confidence: 0.70,
                predicted_zone: TacticalZoneId::DireSafeBack,
                predicted_uv: [0.495, 0.145],
                predicted_prob: 0.61,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![make_badge("glimmer_cape", "微光", "confirmed")],
            },
        ],
        summary_line: "狩猎: 抓·幻影刺客(上路孤立) · 防夜魇中路2人反蹲".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.18,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: vec![
            HuntCounterGankZone {
                zone_id: TacticalZoneId::DireMidLane,
                anchor_uv: [0.615, 0.405],
                risk_level: RiskLevel::Danger,
                expected_backup: 1.9,
                label_short: "2人反蹲".to_string(),
            },
            HuntCounterGankZone {
                zone_id: TacticalZoneId::DireSafeBack,
                anchor_uv: [0.495, 0.145],
                risk_level: RiskLevel::Caution,
                expected_backup: 1.1,
                label_short: "辅助TP".to_string(),
            },
        ],
    };

    PreviewScenario {
        id: "05_hunt_countergank".to_string(),
        title: "Hunt Mode: Isolated Targets + Counter-Gank".to_string(),
        description: "23:30 Hunt mode showing visible + fog target reticles, defensive item counters, and linked counter-gank backup zones.".to_string(),
        snapshot: snap,
    }
}

fn scenario_06_unlocked_item_strip() -> PreviewScenario {
    let ov = overview_742a();
    let route = FarmRoutePlan {
        patch: TARGET_DOTA_PATCH.to_string(),
        minute_bucket: 27,
        secs_left_in_minute: 38,
        planned_at_clock: 1620,
        total_expected_gold: 390,
        total_expected_xp: 560,
        steps: vec![
            FarmRouteStep {
                step_index: 1,
                kind: FarmStepKind::AncientCamp,
                node_key: "camp:neutralcamp_good_8".to_string(),
                label_zh: "三角远古".to_string(),
                world_pos: ov.uv_to_world(0.235, 0.505),
                uv: [0.235, 0.505],
                zone_id: TacticalZoneId::RadiantTriangle,
                eta_secs: 4.8,
                clear_secs: 4.5,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: vec![[0.315, 0.555]],
                expected_gold: 215.0,
                expected_xp: 310.0,
                risk_score: 0.16,
                stack_second: None,
            },
            FarmRouteStep {
                step_index: 2,
                kind: FarmStepKind::NeutralCamp,
                node_key: "camp:neutralcamp_good_7".to_string(),
                label_zh: "三角中野".to_string(),
                world_pos: ov.uv_to_world(0.288, 0.448),
                uv: [0.288, 0.448],
                zone_id: TacticalZoneId::RadiantTriangle,
                eta_secs: 11.2,
                clear_secs: 3.5,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 175.0,
                expected_xp: 250.0,
                risk_score: 0.22,
                stack_second: None,
            },
        ],
        summary_short: "剩38s +390g · 三角远古→三角中野".to_string(),
        replan_reason: "交互解锁预览".to_string(),
        role_style: FarmRoleStyle::MidTempo,
    };

    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 1620,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: false,
        ally_side: Side::Radiant,
        self_uv: Some([0.388, 0.605]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![
            make_zone_state(
                TacticalZoneId::RadiantTriangle,
                0.16,
                0.90,
                RiskLevel::Safe,
                0.10,
                ZoneThreatSource::None,
                true,
                true,
                "安全远古",
                "",
            ),
            make_zone_state(
                TacticalZoneId::TopRiverRoshan,
                0.62,
                0.55,
                RiskLevel::Danger,
                1.4,
                ZoneThreatSource::FogAmbush,
                false,
                false,
                "肉山控盾",
                "肉山",
            ),
        ],
        top_safe_farm: vec![TacticalZoneId::RadiantTriangle],
        top_danger_zones: vec![TacticalZoneId::TopRiverRoshan],
        hunt_targets: Vec::new(),
        enemies: vec![
            EnemyCardSummary {
                hero_id: 2,
                hero_name: "斧王".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 12,
                last_seen_uv: Some([0.395, 0.360]),
                last_facing_world: Some([-0.6, -0.8]),
                last_facing_confidence: 0.80,
                predicted_zone: TacticalZoneId::TopRiverRoshan,
                predicted_uv: [0.331, 0.374],
                predicted_prob: 0.64,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![
                    make_badge("blink", "跳", "confirmed"),
                    make_badge("black_king_bar", "BKB", "confirmed"),
                    make_badge("smoke_of_deceit", "雾", "omen"),
                ],
            },
            EnemyCardSummary {
                hero_id: 17,
                hero_name: "风暴之灵".to_string(),
                assigned_pos: 2,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 8,
                last_seen_uv: Some([0.520, 0.445]),
                last_facing_world: Some([-0.7, -0.5]),
                last_facing_confidence: 0.84,
                predicted_zone: TacticalZoneId::TopPowerRune,
                predicted_uv: [0.413, 0.441],
                predicted_prob: 0.59,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![
                    make_badge("orchid", "紫苑", "confirmed"),
                    make_badge("black_king_bar", "BKB", "omen"),
                    make_badge("witch_blade", "巫师", "prior"),
                ],
            },
            EnemyCardSummary {
                hero_id: 11,
                hero_name: "影魔".to_string(),
                assigned_pos: 1,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.560, 0.322]),
                last_facing_world: Some([-0.5, 0.4]),
                last_facing_confidence: 0.78,
                predicted_zone: TacticalZoneId::DireMainJungle,
                predicted_uv: [0.560, 0.322],
                predicted_prob: 0.94,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![
                    make_badge("silver_edge", "大隐", "confirmed"),
                    make_badge("black_king_bar", "BKB", "confirmed"),
                    make_badge("manta", "分身", "prior"),
                ],
            },
            EnemyCardSummary {
                hero_id: 19,
                hero_name: "小小".to_string(),
                assigned_pos: 4,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 15,
                last_seen_uv: Some([0.445, 0.285]),
                last_facing_world: Some([-0.8, -0.4]),
                last_facing_confidence: 0.74,
                predicted_zone: TacticalZoneId::TopRiverRoshan,
                predicted_uv: [0.355, 0.365],
                predicted_prob: 0.55,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![
                    make_badge("blink", "跳", "confirmed"),
                    make_badge("invis_sword", "隐刀", "omen"),
                ],
            },
            EnemyCardSummary {
                hero_id: 5,
                hero_name: "水晶室女".to_string(),
                assigned_pos: 5,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some([0.593, 0.418]),
                last_facing_world: Some([-0.6, -0.7]),
                last_facing_confidence: 0.72,
                predicted_zone: TacticalZoneId::DireMidLane,
                predicted_uv: [0.593, 0.418],
                predicted_prob: 0.92,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: vec![
                    make_badge("glimmer_cape", "微光", "confirmed"),
                    make_badge("black_king_bar", "BKB", "prior"),
                ],
            },
        ],
        summary_line: "已解锁交互 · 点击敌方头像切换关键装 (BKB/跳刀/紫苑/大隐)".to_string(),
        farm_route: Some(route),
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.20,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: vec![ThreatTrack {
            track_id: 301,
            uv: [0.331, 0.374],
            radius_uv: 0.10,
            score: 0.66,
            risk_level: RiskLevel::Danger,
            kind: ThreatTrackKind::FogAmbush,
            zone_id: TacticalZoneId::TopRiverRoshan,
            label: "肉山".to_string(),
            opacity: 0.94,
            confirmed: true,
            age_secs: 3.0,
            missing_ttl_secs: 2.4,
        }],
        hunt_counter_gank_zones: Vec::new(),
    };

    PreviewScenario {
        id: "06_unlocked_item_strip".to_string(),
        title: "Unlocked Strip + Quick Item Bar".to_string(),
        description: "Interactive unlocked overlay (click_through=false) showcasing quick-toggle item bar and confirmed/omen/prior badges (BKB, Blink, Orchid, Silver Edge).".to_string(),
        snapshot: snap,
    }
}

// ============================================================================
// Portable Zero-Dependency Dark-Mode Interactive HTML Diff Report
// ============================================================================

pub(crate) fn generate_diff_html(manifest: &LabManifest) -> Result<String, String> {
    let raw_json = serde_json::to_string(manifest)
        .map_err(|e| format!("序列化内嵌 manifest JSON 失败: {e}"))?;
    // Prevent accidental </script> termination inside inline JSON script block
    let safe_json = raw_json.replace("</", "<\\/");

    let html = format!(
        r##"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>R.O.S.H. Direct2D Overlay Preview &amp; Diff Lab — Dota 2 {patch}</title>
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
    --magenta: #ec4899;
    --cyan: #22d3ee;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei UI", sans-serif;
    overflow: hidden;
  }}
  .app {{
    display: grid;
    grid-template-columns: 300px 1fr;
    height: 100vh;
  }}
  .sidebar {{
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .brand {{
    padding: 16px 16px 12px;
    border-bottom: 1px solid var(--border);
  }}
  .brand h1 {{
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.3px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: rgba(15, 23, 42, 0.7);
    color: var(--muted);
  }}
  .pill.patch {{ color: var(--accent); border-color: rgba(56, 189, 248, 0.4); background: rgba(56, 189, 248, 0.12); }}
  .pill.farm {{ color: var(--ok); border-color: rgba(52, 211, 153, 0.35); }}
  .pill.hunt {{ color: var(--warn); border-color: rgba(251, 191, 36, 0.35); }}
  .pill.unlocked {{ color: var(--accent); border-color: rgba(56, 189, 248, 0.45); }}
  .meta-row {{
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 11px;
    color: var(--muted);
  }}
  .scenario-list {{
    flex: 1;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .sc-card {{
    width: 100%;
    text-align: left;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    color: var(--text);
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s, transform 0.1s;
  }}
  .sc-card:hover {{
    background: var(--panel-2);
    border-color: rgba(148, 163, 184, 0.35);
  }}
  .sc-card.active {{
    background: rgba(56, 189, 248, 0.12);
    border-color: var(--accent);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25) inset;
  }}
  .sc-card.has-diff {{
    border-left: 3px solid var(--magenta);
  }}
  .sc-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }}
  .sc-id {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: #f8fafc;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .diff-badge {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 6px;
    flex-shrink: 0;
  }}
  .diff-badge.zero {{ background: rgba(52, 211, 153, 0.14); color: var(--ok); }}
  .diff-badge.low {{ background: rgba(251, 191, 36, 0.16); color: var(--warn); }}
  .diff-badge.high {{ background: rgba(236, 72, 153, 0.20); color: #f9a8d4; border: 1px solid rgba(236, 72, 153, 0.45); }}
  .sc-title {{
    margin-top: 4px;
    font-size: 12px;
    color: var(--muted);
  }}
  .sc-sub {{
    margin-top: 6px;
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: var(--muted);
  }}
  .main {{
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: radial-gradient(circle at top center, #111b2e 0%, #080c14 65%);
  }}
  .toolbar {{
    padding: 12px 18px;
    border-bottom: 1px solid var(--border);
    background: rgba(15, 23, 42, 0.82);
    backdrop-filter: blur(8px);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  .btn-group {{
    display: inline-flex;
    background: rgba(8, 12, 20, 0.85);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
    gap: 3px;
  }}
  .btn {{
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    padding: 6px 11px;
    border-radius: 6px;
    cursor: pointer;
    transition: background 0.12s, color 0.12s;
  }}
  .btn:hover:not(:disabled) {{ color: var(--text); background: rgba(148, 163, 184, 0.12); }}
  .btn.active {{ background: var(--accent); color: #04101d; }}
  .btn:disabled {{ opacity: 0.38; cursor: not-allowed; }}
  .info-bar {{
    padding: 10px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: rgba(15, 23, 42, 0.45);
  }}
  .info-title {{ font-size: 14px; font-weight: 700; }}
  .info-desc {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .stats {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .stat-chip {{
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }}
  .stat-chip b {{ color: #f8fafc; }}
  .stat-chip.diff-stat {{ border-color: rgba(236, 72, 153, 0.45); color: #fbcfe8; }}
  .stage-wrap {{
    flex: 1;
    overflow: auto;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }}
  .checkerboard {{
    background-color: #0e1420;
    background-image:
      linear-gradient(45deg, #1b2436 25%, transparent 25%),
      linear-gradient(-45deg, #1b2436 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #1b2436 75%),
      linear-gradient(-45deg, transparent 75%, #1b2436 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0;
  }}
  .frame-box {{
    position: relative;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid rgba(148, 163, 184, 0.26);
    box-shadow: 0 20px 55px rgba(0, 0, 0, 0.55);
    user-select: none;
    line-height: 0;
  }}
  .frame-box img {{
    display: block;
    image-rendering: auto;
    pointer-events: none;
  }}
  .side-grid {{
    display: flex;
    align-items: flex-start;
    justify-content: center;
    gap: 20px;
    flex-wrap: wrap;
  }}
  .panel-col {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
  }}
  .panel-label {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.4px;
    color: var(--muted);
    text-transform: uppercase;
  }}
  .curtain {{
    position: relative;
    cursor: ew-resize;
  }}
  .curtain-after {{
    position: absolute;
    inset: 0;
    overflow: hidden;
  }}
  .curtain-line {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: var(--accent);
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.9);
    pointer-events: none;
  }}
  .curtain-handle {{
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 34px;
    height: 34px;
    border-radius: 999px;
    background: #0f172a;
    border: 2px solid var(--accent);
    color: var(--accent);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 700;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.65);
    pointer-events: none;
  }}
  .corner-tag {{
    position: absolute;
    top: 10px;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    background: rgba(8, 12, 20, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.32);
    pointer-events: none;
  }}
  .corner-tag.left {{ left: 10px; color: #cbd5e1; }}
  .corner-tag.right {{ right: 10px; color: var(--accent); border-color: rgba(56, 189, 248, 0.45); }}
  .legend {{
    margin-top: 10px;
    display: flex;
    gap: 14px;
    justify-content: center;
    font-size: 12px;
    color: var(--muted);
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 5px;
    vertical-align: middle;
  }}
  .footer-hint {{
    padding: 8px 18px;
    border-top: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    background: rgba(15, 23, 42, 0.65);
  }}
  kbd {{
    background: #1e293b;
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-radius: 4px;
    padding: 1px 5px;
    font-size: 10.5px;
    color: #f8fafc;
  }}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <h1>R.O.S.H. Direct2D Lab <span class="pill patch">{patch}</span></h1>
      <div class="meta-row" id="meta-row"></div>
    </div>
    <div class="scenario-list" id="scenario-list"></div>
  </aside>

  <main class="main">
    <header class="toolbar">
      <div class="btn-group" id="view-modes">
        <button class="btn" data-mode="curtain">Slider Curtain</button>
        <button class="btn" data-mode="side">Side-by-Side</button>
        <button class="btn" data-mode="diff">Pixel Diff Heatmap</button>
      </div>
      <div class="btn-group" id="layer-modes">
        <button class="btn" data-layer="composite">In-Game Composite</button>
        <button class="btn" data-layer="overlay">Raw Overlay</button>
      </div>
      <div class="btn-group" id="zoom-modes">
        <button class="btn" data-zoom="fit">Fit</button>
        <button class="btn" data-zoom="1">1x</button>
        <button class="btn" data-zoom="1.5">1.5x</button>
      </div>
    </header>

    <section class="info-bar">
      <div>
        <div class="info-title" id="sc-title"></div>
        <div class="info-desc" id="sc-desc"></div>
      </div>
      <div class="stats" id="sc-stats"></div>
    </section>

    <section class="stage-wrap" id="stage"></section>

    <footer class="footer-hint">
      <span><kbd>&larr;</kbd> / <kbd>&rarr;</kbd> Switch Scenario &middot; <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> View Mode &middot; <kbd>L</kbd> Toggle Layer</span>
      <span id="baseline-note"></span>
    </footer>
  </main>
</div>

<script id="lab-data" type="application/json">{safe_json}</script>
<script>
(function() {{
  const data = JSON.parse(document.getElementById('lab-data').textContent);
  const state = {{
    index: 0,
    viewMode: data.has_baseline ? 'curtain' : 'single',
    layer: 'composite',
    zoom: 'fit',
    split: 0.5,
  }};

  const listEl = document.getElementById('scenario-list');
  const metaEl = document.getElementById('meta-row');
  const titleEl = document.getElementById('sc-title');
  const descEl = document.getElementById('sc-desc');
  const statsEl = document.getElementById('sc-stats');
  const stageEl = document.getElementById('stage');
  const noteEl = document.getElementById('baseline-note');

  function fmtClock(sec) {{
    const neg = sec < 0;
    const s = Math.abs(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return (neg ? '-' : '') + String(m).padStart(2, '0') + ':' + String(r).padStart(2, '0');
  }}

  function renderMeta() {{
    const changedCnt = data.scenarios.filter(s => s.diff && s.diff.changed_px > 0).length;
    const chips = [
      `Backdrop: ${{data.backdrop_mode}} (${{data.backdrop_source}})`,
      `Opacity: ${{Number(data.opacity).toFixed(2)}}`,
      `Canvas: ${{data.layout.win_w}}x${{data.layout.win_h}}`,
      data.has_baseline ? `Changed: ${{changedCnt}}/${{data.scenarios.length}}` : `Scenarios: ${{data.scenarios.length}}`,
    ];
    metaEl.innerHTML = chips.map(c => `<span class="pill">${{c}}</span>`).join('');
    noteEl.textContent = data.has_baseline
      ? `Baseline: ${{data.baseline_dir || 'embedded'}}`
      : 'Single preview mode (pass --baseline <dir> to enable Before/After diff)';
  }}

  function renderSidebar() {{
    listEl.innerHTML = '';
    data.scenarios.forEach((sc, idx) => {{
      const btn = document.createElement('button');
      const hasChange = sc.diff && sc.diff.changed_px > 0;
      btn.className = 'sc-card' + (idx === state.index ? ' active' : '') + (hasChange ? ' has-diff' : '');
      let badgeHtml = '';
      if (sc.diff) {{
        const pct = sc.diff.changed_pct;
        const cls = pct === 0 ? 'zero' : (pct < 2.0 ? 'low' : 'high');
        badgeHtml = `<span class="diff-badge ${{cls}}">${{pct.toFixed(2)}}%</span>`;
      }} else {{
        badgeHtml = `<span class="diff-badge zero">${{sc.map_coverage_pct.toFixed(1)}}%</span>`;
      }}
      const modeCls = !sc.click_through ? 'unlocked' : (sc.mode === 'hunt' ? 'hunt' : 'farm');
      const modeTxt = !sc.click_through ? 'UNLOCKED' : sc.mode.toUpperCase();
      btn.innerHTML = `
        <div class="sc-top">
          <span class="sc-id">${{sc.id}}</span>
          ${{badgeHtml}}
        </div>
        <div class="sc-title">${{sc.title}}</div>
        <div class="sc-sub">
          <span class="pill ${{modeCls}}">${{modeTxt}}</span>
          <span>${{fmtClock(sc.clock_time)}}</span>
          <span>cov ${{sc.coverage_pct.toFixed(1)}}%</span>
        </div>
      `;
      btn.addEventListener('click', () => {{
        state.index = idx;
        renderAll();
      }});
      listEl.appendChild(btn);
    }});
  }}

  function syncToolbar() {{
    const sc = data.scenarios[state.index];
    const canDiff = Boolean(sc && sc.baseline_composite_png && sc.diff_png);
    document.querySelectorAll('#view-modes .btn').forEach(btn => {{
      const m = btn.dataset.mode;
      btn.disabled = !canDiff;
      btn.classList.toggle('active', canDiff && state.viewMode === m);
    }});
    document.querySelectorAll('#layer-modes .btn').forEach(btn => {{
      btn.classList.toggle('active', state.layer === btn.dataset.layer);
    }});
    document.querySelectorAll('#zoom-modes .btn').forEach(btn => {{
      btn.classList.toggle('active', state.zoom === btn.dataset.zoom);
    }});
  }}

  function computeDisplaySize(sc) {{
    if (state.zoom === '1') return {{ w: sc.width, h: sc.height }};
    if (state.zoom === '1.5') return {{ w: Math.round(sc.width * 1.5), h: Math.round(sc.height * 1.5) }};
    const rect = stageEl.getBoundingClientRect();
    const maxH = Math.max(260, rect.height - 76);
    const cols = (state.viewMode === 'side' && sc.baseline_composite_png) ? 2 : 1;
    const maxW = Math.max(260, (rect.width - 70 - (cols - 1) * 24) / cols);
    const scale = Math.min(maxW / sc.width, maxH / sc.height, 1.5);
    return {{ w: Math.round(sc.width * scale), h: Math.round(sc.height * scale) }};
  }}

  function pickImages(sc) {{
    if (state.layer === 'overlay') {{
      return {{
        after: sc.overlay_png,
        before: sc.baseline_overlay_png || sc.baseline_composite_png,
        isOverlay: true,
      }};
    }}
    return {{
      after: sc.composite_png,
      before: sc.baseline_composite_png,
      isOverlay: false,
    }};
  }}

  function renderStage() {{
    const sc = data.scenarios[state.index];
    if (!sc) return;

    titleEl.textContent = `${{sc.id}} — ${{sc.title}}`;
    descEl.textContent = sc.description;

    const chips = [
      `<span class="stat-chip">Non-Transparent: <b>${{sc.non_transparent_px.toLocaleString()}} px</b></span>`,
      `<span class="stat-chip">Full Cov: <b>${{sc.coverage_pct.toFixed(2)}}%</b></span>`,
      `<span class="stat-chip">Map Cov: <b>${{sc.map_coverage_pct.toFixed(2)}}%</b></span>`,
    ];
    if (sc.diff) {{
      chips.push(`<span class="stat-chip diff-stat">Changed: <b>${{sc.diff.changed_px.toLocaleString()}} px (${{sc.diff.changed_pct.toFixed(2)}}%)</b></span>`);
      chips.push(`<span class="stat-chip diff-stat">Max &Delta;: <b>${{sc.diff.max_delta}}</b></span>`);
    }}
    statsEl.innerHTML = chips.join('');

    const size = computeDisplaySize(sc);
    const imgs = pickImages(sc);
    const bgCls = imgs.isOverlay ? ' checkerboard' : '';
    const canDiff = Boolean(sc.baseline_composite_png && sc.diff_png);
    const mode = canDiff ? state.viewMode : 'single';

    stageEl.innerHTML = '';

    if (mode === 'single') {{
      const col = document.createElement('div');
      col.className = 'panel-col';
      col.innerHTML = `
        <div class="panel-label">${{imgs.isOverlay ? 'Raw Transparent Overlay' : 'In-Game Composite'}}</div>
        <div class="frame-box${{bgCls}}" style="width:${{size.w}}px;height:${{size.h}}px;">
          <img src="${{imgs.after}}" alt="${{sc.id}}" style="width:${{size.w}}px;height:${{size.h}}px;" />
        </div>
      `;
      stageEl.appendChild(col);
      return;
    }}

    if (mode === 'curtain') {{
      const col = document.createElement('div');
      col.className = 'panel-col';
      const box = document.createElement('div');
      box.className = 'frame-box curtain' + bgCls;
      box.style.width = size.w + 'px';
      box.style.height = size.h + 'px';
      box.innerHTML = `
        <img src="${{imgs.before}}" alt="Before" style="width:${{size.w}}px;height:${{size.h}}px;" />
        <div class="curtain-after" style="clip-path: inset(0 0 0 ${{(state.split * 100).toFixed(2)}}%);">
          <img src="${{imgs.after}}" alt="After" style="width:${{size.w}}px;height:${{size.h}}px;" />
        </div>
        <div class="curtain-line" style="left:${{(state.split * 100).toFixed(2)}}%;"></div>
        <div class="curtain-handle" style="left:${{(state.split * 100).toFixed(2)}}%;">&#8596;</div>
        <div class="corner-tag left">BEFORE (Baseline)</div>
        <div class="corner-tag right">AFTER (Current)</div>
      `;

      const afterLayer = box.querySelector('.curtain-after');
      const line = box.querySelector('.curtain-line');
      const handle = box.querySelector('.curtain-handle');

      function updateSplit(clientX) {{
        const rect = box.getBoundingClientRect();
        const ratio = Math.max(0.0, Math.min(1.0, (clientX - rect.left) / rect.width));
        state.split = ratio;
        const pct = (ratio * 100).toFixed(2) + '%';
        afterLayer.style.clipPath = `inset(0 0 0 ${{pct}})`;
        line.style.left = pct;
        handle.style.left = pct;
      }}

      let dragging = false;
      box.addEventListener('pointerdown', e => {{
        dragging = true;
        box.setPointerCapture(e.pointerId);
        updateSplit(e.clientX);
      }});
      box.addEventListener('pointermove', e => {{
        if (dragging) updateSplit(e.clientX);
      }});
      box.addEventListener('pointerup', () => {{ dragging = false; }});
      box.addEventListener('pointercancel', () => {{ dragging = false; }});

      col.appendChild(box);
      stageEl.appendChild(col);
      return;
    }}

    if (mode === 'side') {{
      const grid = document.createElement('div');
      grid.className = 'side-grid';
      grid.innerHTML = `
        <div class="panel-col">
          <div class="panel-label">Before (Baseline)</div>
          <div class="frame-box${{bgCls}}" style="width:${{size.w}}px;height:${{size.h}}px;">
            <img src="${{imgs.before}}" alt="Before" style="width:${{size.w}}px;height:${{size.h}}px;" />
          </div>
        </div>
        <div class="panel-col">
          <div class="panel-label">After (Current)</div>
          <div class="frame-box${{bgCls}}" style="width:${{size.w}}px;height:${{size.h}}px;">
            <img src="${{imgs.after}}" alt="After" style="width:${{size.w}}px;height:${{size.h}}px;" />
          </div>
        </div>
      `;
      stageEl.appendChild(grid);
      return;
    }}

    if (mode === 'diff') {{
      const col = document.createElement('div');
      col.className = 'panel-col';
      col.innerHTML = `
        <div class="panel-label">Pixel Diff Heatmap (Channel &Delta; &gt; 2)</div>
        <div class="frame-box" style="width:${{size.w}}px;height:${{size.h}}px;">
          <img src="${{sc.diff_png}}" alt="Diff" style="width:${{size.w}}px;height:${{size.h}}px;" />
        </div>
        <div class="legend">
          <span><i class="dot" style="background:#22d3ee;"></i>Brighter / Added</span>
          <span><i class="dot" style="background:#ec4899;"></i>Darker / Removed</span>
          <span><i class="dot" style="background:#334155;"></i>Unchanged (&Delta; &le; 2)</span>
        </div>
      `;
      stageEl.appendChild(col);
    }}
  }}

  function renderAll() {{
    renderSidebar();
    syncToolbar();
    renderStage();
  }}

  document.querySelectorAll('#view-modes .btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      if (btn.disabled) return;
      state.viewMode = btn.dataset.mode;
      syncToolbar();
      renderStage();
    }});
  }});
  document.querySelectorAll('#layer-modes .btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      state.layer = btn.dataset.layer;
      syncToolbar();
      renderStage();
    }});
  }});
  document.querySelectorAll('#zoom-modes .btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      state.zoom = btn.dataset.zoom;
      syncToolbar();
      renderStage();
    }});
  }});

  window.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {{
      e.preventDefault();
      state.index = (state.index + 1) % data.scenarios.length;
      renderAll();
    }} else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {{
      e.preventDefault();
      state.index = (state.index - 1 + data.scenarios.length) % data.scenarios.length;
      renderAll();
    }} else if (e.key === '1' && data.has_baseline) {{
      state.viewMode = 'curtain';
      syncToolbar();
      renderStage();
    }} else if (e.key === '2' && data.has_baseline) {{
      state.viewMode = 'side';
      syncToolbar();
      renderStage();
    }} else if (e.key === '3' && data.has_baseline) {{
      state.viewMode = 'diff';
      syncToolbar();
      renderStage();
    }} else if (e.key === 'l' || e.key === 'L') {{
      state.layer = state.layer === 'composite' ? 'overlay' : 'composite';
      syncToolbar();
      renderStage();
    }}
  }});
  window.addEventListener('resize', () => {{
    if (state.zoom === 'fit') renderStage();
  }});

  renderMeta();
  renderAll();
}})();
</script>
</body>
</html>
"##,
        patch = manifest.patch,
        safe_json = safe_json
    );
    Ok(html)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_742a_fixtures_roundtrip_and_validate_patch() {
        let scenarios = builtin_scenarios_742a();
        assert_eq!(
            scenarios.len(),
            6,
            "must provide 6 canonical 7.42a scenarios"
        );

        let expected_ids = [
            "01_farm_safe_route",
            "02_farm_stack_pull_tp",
            "03_gank_evac_critical",
            "04_smoke_alert_ghosts",
            "05_hunt_countergank",
            "06_unlocked_item_strip",
        ];
        for (sc, expected_id) in scenarios.iter().zip(expected_ids.iter()) {
            assert_eq!(sc.id, *expected_id);
            assert_eq!(sc.snapshot.patch, TARGET_DOTA_PATCH);
            let json = serde_json::to_string(&sc.snapshot).expect("serialize scenario");
            let parsed: TacticalSnapshotPayload =
                serde_json::from_str(&json).expect("deserialize scenario");
            assert_eq!(parsed.patch, TARGET_DOTA_PATCH);
            assert_eq!(parsed.clock_time, sc.snapshot.clock_time);
            assert_eq!(parsed.mode, sc.snapshot.mode);
            assert_eq!(parsed.click_through, sc.snapshot.click_through);
        }

        // Verify scenario-specific invariants
        assert!(scenarios[1]
            .snapshot
            .farm_route
            .as_ref()
            .unwrap()
            .steps
            .iter()
            .any(|s| s.stack_second == Some(53)));
        assert!(scenarios[1]
            .snapshot
            .farm_route
            .as_ref()
            .unwrap()
            .steps
            .iter()
            .any(|s| s.via_tp && s.tp_tower_uv.is_some()));
        assert!(scenarios[1]
            .snapshot
            .farm_route
            .as_ref()
            .unwrap()
            .steps
            .iter()
            .any(|s| s.via_twin_gate && s.twin_gate_uvs.is_some()));
        assert_eq!(scenarios[2].snapshot.risk_field_32.len(), 32 * 32);
        assert!(scenarios[2].snapshot.evacuating);
        assert_eq!(scenarios[3].snapshot.smoke_risk, RiskLevel::Critical);
        assert!(!scenarios[3].snapshot.global_alerts.is_empty());
        assert_eq!(scenarios[4].snapshot.mode, TacticalHudMode::Hunt);
        assert!(!scenarios[4].snapshot.hunt_counter_gank_zones.is_empty());
        assert!(!scenarios[5].snapshot.click_through);
    }

    #[test]
    fn offscreen_d2d_render_composite_and_pixel_diff_detect_controlled_changes() {
        let layout = preview_layout();
        let scenario = scenario_01_farm_safe_route();
        let (backdrop, _) = build_full_backdrop(layout, BackdropMode::Dark);
        let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();

        let mut buf_hi = vec![0u8; (layout.win_w * layout.win_h * 4) as usize];
        let regions = render_into_pargb_buffer_d2d(
            &mut buf_hi,
            layout,
            &scenario.snapshot,
            0.85,
            None,
            &icons,
        );
        assert!(!regions.is_empty(), "expected non-empty hit regions");

        let ov_hi = unpremultiply_bgra_to_rgba(&buf_hi, layout.win_w, layout.win_h);
        let comp_hi =
            composite_premul_bgra_over_backdrop(&buf_hi, &backdrop, layout.win_w, layout.win_h);
        let (non_trans, cov, map_non_trans, map_cov) = compute_coverage_stats(&buf_hi, layout);
        assert!(
            non_trans > 5000,
            "expected drawn overlay pixels, got {non_trans}"
        );
        assert!(cov > 1.0 && cov < 95.0, "unexpected coverage {cov}%");
        assert!(
            map_non_trans > 1000,
            "expected drawn minimap pixels, got {map_non_trans}"
        );
        assert!(
            map_cov > 0.3 && map_cov < 35.0,
            "unexpected map coverage {map_cov}%"
        );
        assert_eq!(ov_hi.dimensions(), (layout.win_w, layout.win_h));
        assert_eq!(comp_hi.dimensions(), (layout.win_w, layout.win_h));

        // Identical comparison must report zero diff
        let (same_metrics, _) = compute_rgba_diff(&comp_hi, &comp_hi);
        assert_eq!(same_metrics.changed_px, 0);
        assert_eq!(same_metrics.max_delta, 0);

        // Render with significantly lower opacity -> pixel diff must detect real changes
        let mut buf_lo = vec![0u8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer_d2d(
            &mut buf_lo,
            layout,
            &scenario.snapshot,
            0.40,
            None,
            &icons,
        );
        let comp_lo =
            composite_premul_bgra_over_backdrop(&buf_lo, &backdrop, layout.win_w, layout.win_h);
        let (diff_metrics, diff_img) = compute_rgba_diff(&comp_hi, &comp_lo);
        assert!(
            diff_metrics.changed_px > 500,
            "expected opacity shift to alter >500 pixels, got {}",
            diff_metrics.changed_px
        );
        assert!(
            diff_metrics.max_delta >= 15,
            "expected max_delta >= 15, got {}",
            diff_metrics.max_delta
        );
        assert_eq!(diff_img.dimensions(), (layout.win_w, layout.win_h));
    }

    #[test]
    fn html_report_emits_valid_document_referencing_all_scenarios() {
        let layout = preview_layout();
        let scenarios = builtin_scenarios_742a();
        let manifest = LabManifest {
            patch: TARGET_DOTA_PATCH.to_string(),
            generated_at_unix: 1_700_000_000,
            backdrop_mode: "dark".to_string(),
            backdrop_source: "procedural_dark".to_string(),
            opacity: 0.85,
            layout: LayoutSummary {
                win_w: layout.win_w,
                win_h: layout.win_h,
                strip_h: layout.strip_h,
                strip_box_h: layout.strip_box_h,
                quick_bar_h: layout.quick_bar_h,
                gap: layout.gap,
                map_w: layout.map_w,
                map_h: layout.map_h,
                ui_scale: layout.ui_scale,
            },
            has_baseline: true,
            baseline_dir: Some("data/visual_lab/overlay_baseline".to_string()),
            scenarios: scenarios
                .iter()
                .map(|sc| ScenarioManifestEntry {
                    id: sc.id.clone(),
                    title: sc.title.clone(),
                    description: sc.description.clone(),
                    patch: sc.snapshot.patch.clone(),
                    mode: hud_mode_label(sc.snapshot.mode).to_string(),
                    clock_time: sc.snapshot.clock_time,
                    click_through: sc.snapshot.click_through,
                    width: layout.win_w,
                    height: layout.win_h,
                    non_transparent_px: 12345,
                    coverage_pct: 3.67,
                    map_non_transparent_px: 4567,
                    map_coverage_pct: 1.92,
                    hit_regions_count: 7,
                    overlay_png: format!("{}_overlay.png", sc.id),
                    composite_png: format!("{}_composite.png", sc.id),
                    baseline_composite_png: Some(format!("baseline/{}_composite.png", sc.id)),
                    baseline_overlay_png: Some(format!("baseline/{}_overlay.png", sc.id)),
                    diff_png: Some(format!("{}_diff.png", sc.id)),
                    diff: Some(PixelDiffMetrics {
                        changed_px: 321,
                        total_px: (layout.win_w * layout.win_h) as u64,
                        changed_pct: 0.10,
                        max_delta: 42,
                        mean_changed_delta: 18.5,
                    }),
                })
                .collect(),
        };

        let html = generate_diff_html(&manifest).expect("generate HTML");
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.contains("Slider Curtain"));
        assert!(html.contains("Side-by-Side"));
        assert!(html.contains("Pixel Diff Heatmap"));
        assert!(html.contains("In-Game Composite"));
        assert!(html.contains("Raw Overlay"));
        assert!(html.contains(TARGET_DOTA_PATCH));
        for sc in &scenarios {
            assert!(
                html.contains(&sc.id),
                "HTML report missing scenario id {}",
                sc.id
            );
            assert!(
                html.contains(&format!("{}_composite.png", sc.id)),
                "HTML report missing composite PNG for {}",
                sc.id
            );
            assert!(
                html.contains(&format!("{}_diff.png", sc.id)),
                "HTML report missing diff PNG for {}",
                sc.id
            );
        }
    }
}
