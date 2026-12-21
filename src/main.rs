#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod builds;
mod capture;
mod config;
mod diagnostics;
mod grid_scanner;
mod gsi;
mod heroes;
mod matcher;
mod ocr;
mod solver;
mod storage;
mod tray;
mod vpk;
mod webview_opt;

use builds::{
    D2ptBuildReport, D2ptVsEnemySlice, D2ptVsItem, D2ptVsStatsReport, FullBuildAdvice, ItemDb,
    ItemMeta, RealMatchBuild,
};
use config::{AppConfig, NormRect, Position, Side, SidePref};
use global_hotkey::hotkey::{Code, HotKey};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use grid_scanner::{HeroGridScanner, GRID_CAPTURE_RECT};
use gsi::SharedGsi;
use heroes::HeroDb;
use image::RgbaImage;
use matcher::{MatchOutcome, PortraitMatcher, SlotDebouncer};
use ocr::{DraftPhase, RoleOcr};
use serde::{Deserialize, Serialize};
use solver::{AssignedHero, RolePriorData};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tao::dpi::{LogicalPosition, LogicalSize, PhysicalPosition};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy, EventLoopWindowTarget};
use tao::platform::windows::WindowExtWindows;
use tao::window::{Window, WindowBuilder};
use tray::{TrayAction, TrayHandle};
use wry::{WebContext, WebView, WebViewBuilder, WebViewBuilderExtWindows};

const STRATZ_BRIDGE_JS: &str = include_str!("../assets/stratz_bridge.js");
const D2PT_BRIDGE_JS: &str = include_str!("../assets/d2pt_bridge.js");
const HUD_HTML: &str = include_str!("../assets/hud.html");
const CAL_HTML: &str = include_str!("../assets/calibration.html");

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecHero {
    #[serde(rename = "heroId")]
    hero_id: u32,
    #[serde(rename = "shortName")]
    short_name: String,
    #[serde(default)]
    name: String,
    #[serde(rename = "imgUrl", default)]
    img_url: String,
    #[serde(default)]
    score: Option<f32>,
    #[serde(rename = "scoreText", default)]
    score_text: String,
    #[serde(default = "default_true")]
    qualified: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
struct HudHeroInfo {
    id: u32,
    display_name: String,
    localized_name: String,
    short_name: String,
    stratz_img_url: String,
    steam_img_url: String,
}

#[derive(Debug, Clone, Serialize)]
struct HudAllySlot {
    hero_id: u32,
}

#[derive(Debug, Clone, Serialize)]
struct HudStatePayload {
    monitoring: bool,
    stratz_active: bool,
    stratz_ready: bool,
    stratz_visible: bool,
    stratz_logged_in: Option<bool>,
    stratz_needs_verify: bool,
    bracket: String,
    side_pref: SidePref,
    ally_side: Side,
    player_name: String,
    my_hero_id: Option<u32>,
    radiant_score: Option<f32>,
    dire_score: Option<f32>,
    only_qualified: bool,
    favorites: Vec<u32>,
    banned_heroes: Vec<u32>,
    gsi_active: bool,
    gsi_error: Option<String>,
    grid_layout_name: Option<String>,
    template_count: usize,
    ocr_lang: String,
    status_message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    heroes: Option<HashMap<String, HudHeroInfo>>,
    ally_slots: [Option<HudAllySlot>; 5],
    enemy_slots: [Option<AssignedHero>; 5],
    ally_recs: [Vec<RecHero>; 5],
    item_map: HashMap<String, ItemMeta>,
    build_advice: Option<FullBuildAdvice>,
}

#[derive(Debug, Clone)]
struct ScanTick {
    radiant_heroes: [Option<u32>; 5],
    dire_heroes: [Option<u32>; 5],
    radiant_roles: [Option<Position>; 5],
    dire_roles: [Option<Position>; 5],
    rad_role_hits: usize,
    dire_role_hits: usize,
    my_hero_id: Option<u32>,
    my_slot: Option<(Side, usize)>,
    banned_heroes: Vec<u32>,
    gsi_active: bool,
    gsi_error: Option<String>,
    gsi_in_live_match: bool,
    gsi_side: Option<Side>,
    grid_layout_name: Option<String>,
    slot_crops: Vec<(String, RgbaImage)>,
    force: bool,
    manual_scan: bool,
    auto_reset: bool,
    draft_phase: DraftPhase,
    ocr_lang: String,
}

#[derive(Debug)]
enum UserEvent {
    HudIpc(String),
    StratzIpc(String),
    D2ptIpc(String),
    CalIpc(String),
    ScanResult(ScanTick),
    GsiPhaseChanged {
        phase: DraftPhase,
        in_live_match: bool,
    },
    GsiError(String),
    LibraryUpdated {
        heroes: usize,
        templates: usize,
        status: String,
        db: Option<HeroDb>,
    },
    ItemsUpdated(ItemDb),
    MatchupBuildsLoaded {
        request_id: u64,
        hero_id: u32,
        position: u8,
        matches: Vec<RealMatchBuild>,
        err: Option<String>,
    },
    LaneRolesLoaded {
        hero_id: u32,
        probs: [f32; 3],
    },
    LaneRoleFailed {
        hero_id: u32,
        error: String,
    },
    Hotkey(u32),
    Tray(TrayAction),
}

enum WorkerCmd {
    UpdateConfig(AppConfig),
    SetMonitoring(bool),
    ScanOnce,
    ReloadMatcher,
    ResetDebouncer,
    ResetSelfHero,
    ForceSleep,
    GsiWake,
    RefreshLibrary(bool),
    ApplyLibrary(HeroDb),
    FetchLaneRole(u32),
    FetchMatchupBuilds {
        request_id: u64,
        hero_id: u32,
        position: Position,
        enemy_ids: Vec<u32>,
    },
    Shutdown,
}

fn compute_top_strip(cfg: &AppConfig) -> NormRect {
    let mut max_y = 0.12f32;
    for r in cfg
        .radiant_portraits
        .iter()
        .chain(cfg.dire_portraits.iter())
        .chain(cfg.radiant_roles.iter())
        .chain(cfg.dire_roles.iter())
    {
        max_y = max_y.max(r.y + r.h);
    }
    NormRect::new(0.0, 0.0, 1.0, (max_y + 0.025).clamp(0.10, 0.45))
}

/// Player names sit between the portrait card and the ranked-role label. Keep this derived from
/// the calibrated portrait ROI so custom horizontal layouts continue to work without another
/// calibration surface.
fn player_name_rect(portrait: NormRect) -> NormRect {
    let y = (portrait.y + portrait.h + 0.002).min(0.94);
    NormRect::new(portrait.x, y, portrait.w, 0.024)
}

fn normalize_player_name(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn player_name_matches(raw: &str, expected: &str) -> bool {
    let got = normalize_player_name(raw);
    let want = normalize_player_name(expected);
    if got.is_empty() || want.is_empty() {
        return false;
    }
    got == want || (want.len() >= 3 && (got.contains(&want) || want.contains(&got)))
}

fn unload_worker_heavy_resources(
    matcher: &mut Option<PortraitMatcher>,
    grid_scanner: &mut Option<HeroGridScanner>,
    ocr: &mut Option<RoleOcr>,
    worker_items: &mut Option<ItemDb>,
) {
    let had_any =
        matcher.is_some() || grid_scanner.is_some() || ocr.is_some() || worker_items.is_some();
    *matcher = None;
    *grid_scanner = None;
    *ocr = None;
    *worker_items = None;
    if had_any {
        capture::trim_process_memory();
    }
}

fn spawn_vision_worker(
    initial_cfg: AppConfig,
    proxy: EventLoopProxy<UserEvent>,
) -> Sender<WorkerCmd> {
    let (tx, rx): (Sender<WorkerCmd>, Receiver<WorkerCmd>) = mpsc::channel();
    let gsi_tx = tx.clone();
    let worker_command_tx = tx.clone();
    thread::spawn(move || {
        let mut cfg = initial_cfg;
        let mut monitoring = true;
        // Lazy-loaded heavy vision resources: stay `None` (0 MB) while idle / not in draft!
        let mut matcher: Option<PortraitMatcher> = None;
        let mut grid_scanner: Option<HeroGridScanner> = None;
        let mut ocr: Option<RoleOcr> = None;
        let mut ocr_lang = "zh-Hans-CN".to_string();
        let mut debouncer = SlotDebouncer::default();
        let mut worker_db = HeroDb::load_from_cache();
        let mut worker_items: Option<ItemDb> = None;
        let mut last_scan = Instant::now() - Duration::from_secs(10);
        let mut tick_counter = 0u64;

        // Install official Dota 2 GSI config and start local listener (100% VAC-safe, <0.1 MB RAM).
        if let Err(err) = gsi::ensure_gsi_config_installed(cfg.gsi_port) {
            diagnostics::warn("安装 Dota 2 GSI 配置失败", &err);
            let _ = proxy.send_event(UserEvent::LibraryUpdated {
                heroes: worker_db.heroes.len(),
                templates: worker_db.template_count(),
                status: format!("GSI 未配置 · {}", err),
                db: None,
            });
        }
        let npc_to_id: HashMap<String, u32> = worker_db
            .heroes
            .values()
            .map(|h| (h.npc_name.clone(), h.id))
            .collect();
        let gsi_proxy = proxy.clone();
        let gsi_error_proxy = proxy.clone();
        let shared_gsi = gsi::spawn_gsi_listener(
            cfg.gsi_port,
            npc_to_id,
            move |phase| {
                let _ = gsi_tx.send(WorkerCmd::GsiWake);
                let _ = gsi_proxy.send_event(UserEvent::GsiPhaseChanged {
                    phase,
                    in_live_match: false,
                });
            },
            move |error| {
                let _ = gsi_error_proxy.send_event(UserEvent::GsiError(error));
            },
        );

        // One-time lightweight startup check: only hit network / VPK if cache is missing or stale.
        let need_zh = worker_db
            .heroes
            .values()
            .filter(|h| h.zh_name.is_some())
            .count()
            < 100;
        let need_bootstrap =
            !HeroDb::is_cache_fresh() || worker_db.template_count() < 100 || need_zh;
        if need_bootstrap {
            let _ = proxy.send_event(UserEvent::LibraryUpdated {
                heroes: worker_db.heroes.len(),
                templates: worker_db.template_count() + vpk::vpk_topbar_count(),
                status: "正在拉取英雄库与头像模板...".to_string(),
                db: None,
            });
            let _ = worker_db.refresh_from_opendota(need_zh);
            let _ = worker_db.download_missing_templates(false, |_, _| {});
        }
        // Fast metadata-only manifest check (0 MB when already extracted).
        let vpk_note = match vpk::ensure_vpk_portraits_extracted(&worker_db, false) {
            Ok(sum) => format!(
                "待机就绪 · VPK {} + 网格 {}（闲时 0 占用）",
                sum.topbar_count, sum.selection_count
            ),
            Err(_) => format!(
                "待机就绪 · {} 英雄 · 模板 {}",
                worker_db.heroes.len(),
                worker_db.template_count()
            ),
        };
        if need_bootstrap {
            let _ = proxy.send_event(UserEvent::LibraryUpdated {
                heroes: worker_db.heroes.len(),
                templates: worker_db.template_count() + vpk::vpk_topbar_count(),
                status: vpk_note,
                db: Some(worker_db.clone()),
            });
        }
        capture::trim_process_memory();

        let mut last_rad_roles: [Option<Position>; 5] = [None; 5];
        let mut last_dire_roles: [Option<Position>; 5] = [None; 5];
        let mut last_rad_hits = 0usize;
        let mut last_dire_hits = 0usize;
        let mut last_phase = DraftPhase::NotDraft;
        let mut last_my_hero: Option<u32> = None;
        let mut last_my_slot: Option<(Side, usize)> = None;
        let mut last_gsi_match_id = String::new();
        let mut last_bans: Vec<u32> = Vec::new();
        let mut last_grid_layout: Option<String> = None;
        let mut last_gsi_active = false;
        let mut saved_grid_debug = false;
        let mut zh_heroes: Vec<(u32, String)> = worker_db
            .heroes
            .iter()
            .filter_map(|(id, h)| h.zh_name.clone().map(|z| (*id, z)))
            .collect();

        loop {
            // Adaptive sleep: zero busy-waiting when idle!
            // Wakes instantly (<1ms) on ANY command including GsiWake / ScanOnce / Shutdown.
            let wait_dur = if !monitoring {
                Duration::from_secs(5)
            } else if last_phase == DraftPhase::NotDraft {
                let gsi_idle_known = shared_gsi
                    .lock()
                    .ok()
                    .map(|g| g.draft_phase() == Some(DraftPhase::NotDraft))
                    .unwrap_or(false);
                if gsi_idle_known {
                    Duration::from_secs(4)
                } else {
                    Duration::from_millis(1600)
                }
            } else {
                let interval = Duration::from_millis(cfg.scan_interval_ms.clamp(250, 3000));
                interval.saturating_sub(last_scan.elapsed())
            };

            let mut pending_cmds = Vec::new();
            if wait_dur.is_zero() {
                while let Ok(c) = rx.try_recv() {
                    pending_cmds.push(c);
                }
            } else {
                match rx.recv_timeout(wait_dur) {
                    Ok(first) => {
                        pending_cmds.push(first);
                        while let Ok(c) = rx.try_recv() {
                            pending_cmds.push(c);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }

            let mut gsi_woke = false;
            for cmd in pending_cmds {
                match cmd {
                    WorkerCmd::UpdateConfig(new_cfg) => cfg = new_cfg,
                    WorkerCmd::SetMonitoring(m) => {
                        monitoring = m;
                        if !m {
                            unload_worker_heavy_resources(
                                &mut matcher,
                                &mut grid_scanner,
                                &mut ocr,
                                &mut worker_items,
                            );
                        }
                    }
                    WorkerCmd::ReloadMatcher => {
                        if let Some(m) = matcher.as_mut() {
                            m.reload();
                        }
                    }
                    WorkerCmd::ResetDebouncer => {
                        debouncer.reset();
                        if let Some(gs) = grid_scanner.as_mut() {
                            gs.reset_draft();
                        }
                        last_rad_roles = [None; 5];
                        last_dire_roles = [None; 5];
                        last_rad_hits = 0;
                        last_dire_hits = 0;
                        last_phase = DraftPhase::NotDraft;
                        last_my_hero = None;
                        last_my_slot = None;
                        last_bans.clear();
                        last_grid_layout = None;
                        saved_grid_debug = false;
                    }
                    WorkerCmd::ResetSelfHero => {
                        last_my_hero = None;
                        last_my_slot = None;
                    }
                    WorkerCmd::ForceSleep => {
                        last_phase = DraftPhase::NotDraft;
                        last_my_hero = None;
                        last_my_slot = None;
                        unload_worker_heavy_resources(
                            &mut matcher,
                            &mut grid_scanner,
                            &mut ocr,
                            &mut worker_items,
                        );
                    }
                    WorkerCmd::GsiWake => {
                        gsi_woke = true;
                        // Forward accurate in_live_match status if GSI just entered a live game
                        if let Ok(snap) = shared_gsi.lock() {
                            if let Some(p) = snap.draft_phase() {
                                if snap.is_in_live_match() {
                                    let _ = proxy.send_event(UserEvent::GsiPhaseChanged {
                                        phase: p,
                                        in_live_match: true,
                                    });
                                }
                            }
                        }
                    }
                    WorkerCmd::RefreshLibrary(force) => {
                        let mut db = worker_db.clone();
                        let event_proxy = proxy.clone();
                        let worker_tx = worker_command_tx.clone();
                        thread::spawn(move || {
                            let meta_res = db.refresh_from_opendota(force);
                            let mut items = ItemDb::load_from_cache();
                            if items.refresh_from_valve(force).is_ok() {
                                let _ = event_proxy.send_event(UserEvent::ItemsUpdated(items));
                            }
                            let (ok, failed) = db.download_missing_templates(force, |_, _| {});
                            let vpk_res = vpk::ensure_vpk_portraits_extracted(&db, true);
                            let vpk_cnt = vpk_res.as_ref().map(|s| s.topbar_count).unwrap_or(0);
                            let status = match meta_res {
                                Ok(n) => format!(
                                    "库已更新：{} 英雄 / VPK至宝 {} / 常规 {} (新增 {}, 失败 {})",
                                    n,
                                    vpk_cnt,
                                    db.template_count(),
                                    ok,
                                    failed
                                ),
                                Err(e) => e,
                            };
                            let _ = event_proxy.send_event(UserEvent::LibraryUpdated {
                                heroes: db.heroes.len(),
                                templates: db.template_count() + vpk::vpk_topbar_count(),
                                status,
                                db: Some(db.clone()),
                            });
                            let _ = worker_tx.send(WorkerCmd::ApplyLibrary(db));
                        });
                    }
                    WorkerCmd::ApplyLibrary(new_db) => {
                        worker_db = new_db;
                        zh_heroes = worker_db
                            .heroes
                            .iter()
                            .filter_map(|(id, h)| h.zh_name.clone().map(|z| (*id, z)))
                            .collect();
                        if let Some(m) = matcher.as_mut() {
                            m.reload();
                        }
                        if let Some(gs) = grid_scanner.as_mut() {
                            gs.reload(&worker_db);
                        }
                        if last_phase == DraftPhase::NotDraft {
                            unload_worker_heavy_resources(
                                &mut matcher,
                                &mut grid_scanner,
                                &mut ocr,
                                &mut worker_items,
                            );
                        }
                    }
                    WorkerCmd::FetchLaneRole(hero_id) => {
                        let mut db = worker_db.clone();
                        let event_proxy = proxy.clone();
                        thread::spawn(move || {
                            if let Some(probs) = db.fetch_lane_role_if_missing(hero_id) {
                                let _ = event_proxy
                                    .send_event(UserEvent::LaneRolesLoaded { hero_id, probs });
                            } else {
                                let _ = event_proxy.send_event(UserEvent::LaneRoleFailed {
                                    hero_id,
                                    error: format!("英雄 {} 的分路数据暂时不可用", hero_id),
                                });
                            }
                        });
                    }
                    WorkerCmd::FetchMatchupBuilds {
                        request_id,
                        hero_id,
                        position,
                        enemy_ids,
                    } => {
                        let event_proxy = proxy.clone();
                        thread::spawn(move || {
                            let mut items = ItemDb::load_from_cache();
                            if !ItemDb::is_cache_fresh() || items.by_id.len() < 150 {
                                if items.refresh_from_valve(false).is_ok() {
                                    let _ = event_proxy
                                        .send_event(UserEvent::ItemsUpdated(items.clone()));
                                }
                            }
                            let result = builds::fetch_opendota_matchup_builds(
                                hero_id, position, &enemy_ids, &items,
                            );
                            let (matches, err) = match result {
                                Ok(matches) => (matches, None),
                                Err(e) => (Vec::new(), Some(e)),
                            };
                            let _ = event_proxy.send_event(UserEvent::MatchupBuildsLoaded {
                                request_id,
                                hero_id,
                                position: position.pos_id(),
                                matches,
                                err,
                            });
                        });
                    }
                    WorkerCmd::ScanOnce => {
                        if let Some(tick) = run_one_scan(
                            &cfg,
                            &worker_db,
                            &mut matcher,
                            &mut grid_scanner,
                            &mut ocr,
                            &mut debouncer,
                            &shared_gsi,
                            &mut last_rad_roles,
                            &mut last_dire_roles,
                            &mut last_rad_hits,
                            &mut last_dire_hits,
                            &mut last_phase,
                            &mut last_my_hero,
                            &mut last_my_slot,
                            &mut last_gsi_match_id,
                            &mut last_bans,
                            &mut last_grid_layout,
                            &mut last_gsi_active,
                            &mut saved_grid_debug,
                            &zh_heroes,
                            true,
                            true,
                            &mut ocr_lang,
                        ) {
                            let _ = proxy.send_event(UserEvent::ScanResult(tick));
                        }
                        last_scan = Instant::now();
                        if last_phase == DraftPhase::NotDraft {
                            unload_worker_heavy_resources(
                                &mut matcher,
                                &mut grid_scanner,
                                &mut ocr,
                                &mut worker_items,
                            );
                        }
                    }
                    WorkerCmd::Shutdown => return,
                }
            }

            let interval = if last_phase == DraftPhase::NotDraft {
                Duration::from_millis(1600)
            } else {
                Duration::from_millis(cfg.scan_interval_ms.clamp(250, 3000))
            };
            if monitoring && (gsi_woke || last_scan.elapsed() >= interval) {
                tick_counter = tick_counter.wrapping_add(1);
                let run_ocr_now = tick_counter % 3 == 1;
                if let Some(tick) = run_one_scan(
                    &cfg,
                    &worker_db,
                    &mut matcher,
                    &mut grid_scanner,
                    &mut ocr,
                    &mut debouncer,
                    &shared_gsi,
                    &mut last_rad_roles,
                    &mut last_dire_roles,
                    &mut last_rad_hits,
                    &mut last_dire_hits,
                    &mut last_phase,
                    &mut last_my_hero,
                    &mut last_my_slot,
                    &mut last_gsi_match_id,
                    &mut last_bans,
                    &mut last_grid_layout,
                    &mut last_gsi_active,
                    &mut saved_grid_debug,
                    &zh_heroes,
                    run_ocr_now,
                    false,
                    &mut ocr_lang,
                ) {
                    let _ = proxy.send_event(UserEvent::ScanResult(tick));
                }
                last_scan = Instant::now();
                if last_phase == DraftPhase::NotDraft {
                    unload_worker_heavy_resources(
                        &mut matcher,
                        &mut grid_scanner,
                        &mut ocr,
                        &mut worker_items,
                    );
                }
            }
        }
    });
    tx
}

#[allow(clippy::too_many_arguments)]
fn run_one_scan(
    cfg: &AppConfig,
    worker_db: &HeroDb,
    matcher_opt: &mut Option<PortraitMatcher>,
    grid_scanner_opt: &mut Option<HeroGridScanner>,
    ocr_opt: &mut Option<RoleOcr>,
    debouncer: &mut SlotDebouncer,
    shared_gsi: &SharedGsi,
    last_rad_roles: &mut [Option<Position>; 5],
    last_dire_roles: &mut [Option<Position>; 5],
    last_rad_hits: &mut usize,
    last_dire_hits: &mut usize,
    last_phase: &mut DraftPhase,
    last_my_hero: &mut Option<u32>,
    last_my_slot: &mut Option<(Side, usize)>,
    last_gsi_match_id: &mut String,
    last_bans: &mut Vec<u32>,
    last_grid_layout: &mut Option<String>,
    last_gsi_active: &mut bool,
    saved_grid_debug: &mut bool,
    zh_heroes: &[(u32, String)],
    force_ocr: bool,
    manual_scan: bool,
    ocr_lang: &mut String,
) -> Option<ScanTick> {
    let scan_started = Instant::now();
    let gsi_snap = shared_gsi.lock().map(|g| g.clone()).unwrap_or_default();
    let gsi_active = gsi_snap.is_fresh();
    let gsi_error = gsi_snap.listener_error.clone();
    let gsi_in_live_match = gsi_snap.is_in_live_match();
    let gsi_match_changed = if gsi_active && !gsi_snap.match_id.is_empty() {
        if last_gsi_match_id.is_empty() {
            *last_gsi_match_id = gsi_snap.match_id.clone();
            false
        } else if *last_gsi_match_id != gsi_snap.match_id {
            *last_gsi_match_id = gsi_snap.match_id.clone();
            true
        } else {
            false
        }
    } else {
        false
    };
    if gsi_match_changed {
        // The listener already clears its own snapshot. Clear worker identity too so a new match
        // cannot inherit the previous local hero when the game state stays in Strategy Time.
        *last_my_hero = None;
        *last_my_slot = None;
    }
    let gsi_changed = gsi_active != *last_gsi_active || gsi_error.is_some();
    *last_gsi_active = gsi_active;
    let gsi_side = if gsi_active { gsi_snap.team } else { None };
    let gsi_phase = gsi_snap.draft_phase();

    let make_idle_tick = |phase: DraftPhase,
                          debouncer: &SlotDebouncer,
                          last_rad_roles: &[Option<Position>; 5],
                          last_dire_roles: &[Option<Position>; 5],
                          last_rad_hits: usize,
                          last_dire_hits: usize,
                          last_my_hero: Option<u32>,
                          last_my_slot: Option<(Side, usize)>,
                          last_bans: &[u32],
                          last_grid_layout: &Option<String>,
                          ocr_lang: &str| {
        ScanTick {
            radiant_heroes: std::array::from_fn(|i| debouncer.committed()[i]),
            dire_heroes: std::array::from_fn(|i| debouncer.committed()[5 + i]),
            radiant_roles: *last_rad_roles,
            dire_roles: *last_dire_roles,
            rad_role_hits: last_rad_hits,
            dire_role_hits: last_dire_hits,
            my_hero_id: last_my_hero,
            my_slot: last_my_slot,
            banned_heroes: last_bans.to_vec(),
            gsi_active,
            gsi_error: gsi_error.clone(),
            gsi_in_live_match,
            gsi_side,
            grid_layout_name: last_grid_layout.clone(),
            slot_crops: Vec::new(),
            force: false,
            manual_scan: false,
            auto_reset: false,
            draft_phase: phase,
            ocr_lang: ocr_lang.to_string(),
        }
    };

    // 1. If official Dota 2 GSI is live and explicitly says NOT in draft/strategy (main menu,
    //    pre-game, in-game, post-game), stay 100% idle with ZERO capture, ZERO OCR, ZERO templates!
    if !manual_scan && gsi_phase == Some(DraftPhase::NotDraft) {
        if *last_phase != DraftPhase::NotDraft || gsi_changed || gsi_in_live_match {
            let was_active = *last_phase != DraftPhase::NotDraft;
            *last_phase = DraftPhase::NotDraft;
            if was_active || gsi_changed {
                return Some(make_idle_tick(
                    DraftPhase::NotDraft,
                    debouncer,
                    last_rad_roles,
                    last_dire_roles,
                    *last_rad_hits,
                    *last_dire_hits,
                    *last_my_hero,
                    *last_my_slot,
                    last_bans,
                    last_grid_layout,
                    ocr_lang,
                ));
            }
        }
        return None;
    }

    // 2. When NOT yet in a draft and GSI isn't telling us we're in draft, strictly require Dota 2
    //    itself (not our own HUD) to be the foreground window before touching GDI/OCR.
    let dota_fg = if *last_phase == DraftPhase::NotDraft && gsi_phase.is_none() {
        capture::is_dota2_foreground_strict()
    } else {
        capture::is_dota2_foreground()
    };
    if !manual_scan && !dota_fg {
        if gsi_changed {
            return Some(make_idle_tick(
                *last_phase,
                debouncer,
                last_rad_roles,
                last_dire_roles,
                *last_rad_hits,
                *last_dire_hits,
                *last_my_hero,
                *last_my_slot,
                last_bans,
                last_grid_layout,
                ocr_lang,
            ));
        }
        return None;
    }

    // 3. Phase detection: prefer 100%-exact zero-cost GSI `game_state`; only fall back to
    //    tiny center-banner capture + lazy OCR when GSI is absent!
    let strip_rect = compute_top_strip(cfg);
    let (phase, center_raw, strip) = if let Some(gp) = gsi_phase {
        let strip = capture::capture_primary_region(strip_rect).ok()?;
        (gp, format!("GSI:{}", gsi_snap.game_state), strip)
    } else {
        let center_rect = NormRect::new(0.43, 0.00, 0.14, 0.11);
        let center_crop = capture::capture_primary_region(center_rect).ok()?;
        let ocr = ocr_opt.get_or_insert_with(RoleOcr::new);
        *ocr_lang = ocr.lang_tag.clone();
        let (ph, raw) = ocr.read_draft_phase(&center_crop);
        if !manual_scan && ph == DraftPhase::NotDraft {
            if *last_phase != DraftPhase::NotDraft || gsi_changed {
                *last_phase = DraftPhase::NotDraft;
                return Some(make_idle_tick(
                    DraftPhase::NotDraft,
                    debouncer,
                    last_rad_roles,
                    last_dire_roles,
                    *last_rad_hits,
                    *last_dire_hits,
                    *last_my_hero,
                    *last_my_slot,
                    last_bans,
                    last_grid_layout,
                    ocr_lang,
                ));
            }
            return None;
        }
        let strip = capture::capture_primary_region(strip_rect).ok()?;
        (ph, raw, strip)
    };

    if !manual_scan && phase == DraftPhase::NotDraft {
        if *last_phase != DraftPhase::NotDraft || gsi_changed {
            *last_phase = DraftPhase::NotDraft;
            return Some(make_idle_tick(
                DraftPhase::NotDraft,
                debouncer,
                last_rad_roles,
                last_dire_roles,
                *last_rad_hits,
                *last_dire_hits,
                *last_my_hero,
                *last_my_slot,
                last_bans,
                last_grid_layout,
                ocr_lang,
            ));
        }
        return None;
    }

    let prev_phase = *last_phase;
    let entered_draft = prev_phase == DraftPhase::NotDraft && phase != DraftPhase::NotDraft;
    if phase != DraftPhase::NotDraft {
        *last_phase = phase;
    }

    // Lazily load compact PortraitMatcher (~2.8 MB, <4ms from binary cache) ONLY during active draft!
    let matcher = matcher_opt.get_or_insert_with(PortraitMatcher::load_all);

    let mut match_outcomes: [MatchOutcome; 10] = std::array::from_fn(|_| MatchOutcome::Empty);
    let mut raw_crops: Vec<RgbaImage> = Vec::with_capacity(10);

    for i in 0..5 {
        let crop = capture::crop_norm_inside_strip(&strip, cfg.radiant_portraits[i], strip_rect);
        match_outcomes[i] = matcher.match_slot(
            &crop,
            cfg.inner_crop_ratio,
            cfg.match_threshold,
            cfg.match_margin,
        );
        raw_crops.push(crop);
    }

    for i in 0..5 {
        let crop = capture::crop_norm_inside_strip(&strip, cfg.dire_portraits[i], strip_rect);
        match_outcomes[5 + i] = matcher.match_slot(
            &crop,
            cfg.inner_crop_ratio,
            cfg.match_threshold,
            cfg.match_margin,
        );
        raw_crops.push(crop);
    }

    let known_ban_set: HashSet<u32> = last_bans.iter().copied().collect();
    let (mut observed, mut confs) = PortraitMatcher::resolve_10_slots(
        &match_outcomes,
        &known_ban_set,
        cfg.match_threshold,
        cfg.match_margin,
    );

    // Auto-reset cleanly when entering a brand-new draft after a previous completed draft/Strategy.
    let obs_count = observed.iter().filter(|x| x.is_some()).count();
    let prev_committed_count = debouncer.committed().iter().filter(|x| x.is_some()).count();
    let auto_reset = !manual_scan
        && (gsi_match_changed
            || ((prev_phase == DraftPhase::Strategy || entered_draft)
                && phase == DraftPhase::Picking
                && obs_count <= 1
                && prev_committed_count >= 5));
    if auto_reset {
        debouncer.reset();
        if let Some(gs) = grid_scanner_opt.as_mut() {
            gs.reset_draft();
        }
        *last_rad_roles = [None; 5];
        *last_dire_roles = [None; 5];
        *last_rad_hits = 0;
        *last_dire_hits = 0;
        *last_my_hero = None;
        *last_my_slot = None;
        last_bans.clear();
        *last_grid_layout = None;
        *saved_grid_debug = false;
    }

    // Automatic Hero-Grid Ban & Grayed-Out Scanner: ONLY loaded during Picking (unloaded in Strategy!).
    let mut bans_changed = false;
    let mut grid_debug_img: Option<RgbaImage> = None;
    if cfg.auto_detect_bans
        && (phase == DraftPhase::Picking || (manual_scan && phase != DraftPhase::Strategy))
    {
        let grid_scanner = grid_scanner_opt.get_or_insert_with(|| HeroGridScanner::load(worker_db));
        if grid_scanner.has_templates() {
            // Downscale 4K HeroGrid capture in GDI to max 1280x800 (~3.8 MB vs 16 MB!).
            if let Ok(grid_img) =
                capture::capture_primary_region_scaled(GRID_CAPTURE_RECT, 1280, 800)
            {
                let mut picked_set: HashSet<u32> = HashSet::with_capacity(10);
                for id in observed
                    .iter()
                    .chain(debouncer.committed().iter())
                    .flatten()
                {
                    picked_set.insert(*id);
                }
                let unknown_slots: Vec<usize> = match_outcomes
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, o)| matches!(o, MatchOutcome::Unknown { .. }).then_some(idx))
                    .collect();

                let grid_out = grid_scanner.scan_grid_crop(
                    &grid_img,
                    GRID_CAPTURE_RECT,
                    &picked_set,
                    unknown_slots.len(),
                );

                // Zero-error cross-check recovery: if 1 top-bar portrait is Unknown while
                // exactly 1 unexplained non-red grayed hero appeared in the grid, recover it!
                if unknown_slots.len() == 1 && grid_out.unexplained_gray_heroes.len() == 1 {
                    let u_idx = unknown_slots[0];
                    let recovered = grid_out.unexplained_gray_heroes[0];
                    if !picked_set.contains(&recovered) {
                        observed[u_idx] = Some(recovered);
                        confs[u_idx] = 0.78;
                        picked_set.insert(recovered);
                    }
                }

                let mut merged_bans = grid_out.banned_heroes;
                if gsi_active {
                    for &b in &gsi_snap.draft_bans {
                        if !picked_set.contains(&b) && !merged_bans.contains(&b) {
                            merged_bans.push(b);
                        }
                    }
                }
                merged_bans.sort_unstable();
                merged_bans.dedup();
                merged_bans.retain(|id| !picked_set.contains(id));

                if merged_bans != *last_bans {
                    *last_bans = merged_bans;
                    bans_changed = true;
                }
                if grid_out.layout_name != *last_grid_layout {
                    *last_grid_layout = grid_out.layout_name;
                }
                if manual_scan || (bans_changed && !last_bans.is_empty() && !*saved_grid_debug) {
                    grid_debug_img = Some(grid_img);
                    *saved_grid_debug = true;
                }
            }
        }
    } else if phase == DraftPhase::Strategy && grid_scanner_opt.is_some() {
        // Hero grid is no longer visible in Strategy Time — immediately release its memory.
        *grid_scanner_opt = None;
    }

    // Identify YOU only after the draft has entered Strategy Time. GSI's hero block can be
    // empty or stale during picking, so it is a fallback rather than the primary identity source.
    let mut self_hero_changed = false;
    let need_self_lookup = (phase == DraftPhase::Strategy
        && (last_my_hero.is_none() || manual_scan || auto_reset))
        || (phase == DraftPhase::Picking
            && last_my_hero.is_none()
            && (force_ocr || manual_scan || auto_reset));
    if need_self_lookup {
        let ocr = ocr_opt.get_or_insert_with(RoleOcr::new);
        *ocr_lang = ocr.lang_tag.clone();

        // Strategy's "使用英雄" banner is the strongest signal because it names the hero that
        // the local player is currently using, independent of lobby slot ordering.
        if phase == DraftPhase::Strategy {
            if let Ok(left_crop) =
                capture::capture_primary_region(NormRect::new(0.05, 0.10, 0.28, 0.14))
            {
                let (found, _) = ocr.read_self_hero(&left_crop, zh_heroes);
                if let Some(found) = found {
                    if Some(found) != *last_my_hero {
                        *last_my_hero = Some(found);
                        self_hero_changed = true;
                    }
                }
            }
        }

        // If the banner is unavailable, match the configured player ID against the names above
        // the ten portraits. This also tells us which ally slot belongs to the user, so a
        // teammate's Skeleton King can never become the current build target by position guess.
        if !cfg.player_name.trim().is_empty()
            && (last_my_slot.is_none() || last_my_hero.is_none() || manual_scan || auto_reset)
        {
            let committed = debouncer.committed();
            let side_order = [Side::Radiant, Side::Dire];
            'find_player_slot: for side in side_order {
                if let Some(preferred) = gsi_side {
                    if side != preferred {
                        continue;
                    }
                }
                let (heroes, portraits, offset) = match side {
                    Side::Radiant => (&observed[0..5], &cfg.radiant_portraits, 0usize),
                    Side::Dire => (&observed[5..10], &cfg.dire_portraits, 5usize),
                };
                for i in 0..5 {
                    let name_rect = player_name_rect(portraits[i]);
                    let crop = capture::crop_norm_inside_strip(&strip, name_rect, strip_rect);
                    let name_texts = ocr.read_text_variants(&crop);
                    if !name_texts
                        .iter()
                        .any(|text| player_name_matches(text, &cfg.player_name))
                    {
                        continue;
                    }
                    let slot = Some((side, i));
                    if *last_my_slot != slot {
                        *last_my_slot = slot;
                        self_hero_changed = true;
                    }
                    let hero_id = heroes[i].or(committed[offset + i]);
                    if last_my_hero.is_none() {
                        if let Some(hero_id) = hero_id {
                            *last_my_hero = Some(hero_id);
                            self_hero_changed = true;
                        }
                    }
                    break 'find_player_slot;
                }
            }
        }
    }

    // GSI is retained as a compatibility fallback for users who deliberately leave the player
    // ID blank. With a configured ID, accepting an unverified GSI hero would recreate the exact
    // teammate-as-self bug reported by the user.
    if phase == DraftPhase::Strategy
        && last_my_hero.is_none()
        && cfg.player_name.trim().is_empty()
        && gsi_active
    {
        if let Some(mh) = gsi_snap.my_hero_id {
            let committed = debouncer.committed();
            let in_radiant =
                observed[0..5].contains(&Some(mh)) || committed[0..5].contains(&Some(mh));
            let in_dire =
                observed[5..10].contains(&Some(mh)) || committed[5..10].contains(&Some(mh));
            let on_ally_side = match gsi_side {
                Some(Side::Radiant) => in_radiant,
                Some(Side::Dire) => in_dire,
                None => in_radiant || in_dire,
            };
            if on_ally_side {
                *last_my_hero = Some(mh);
                self_hero_changed = true;
            }
        }
    }

    // In Strategy Time ("决策时间") or manual scan, lock heroes immediately (1 frame).
    let req_frames = if manual_scan || phase == DraftPhase::Strategy {
        1
    } else {
        cfg.debounce_frames
    };
    let changed = debouncer.update_with_conf(&observed, &confs, req_frames, manual_scan);
    let any_detected = debouncer.committed().iter().any(|x| x.is_some());

    // Keep confirmed bans disjoint from any committed picked hero.
    if changed {
        let committed_set: HashSet<u32> = debouncer.committed().iter().flatten().copied().collect();
        let before = last_bans.len();
        last_bans.retain(|id| !committed_set.contains(id));
        if last_bans.len() != before {
            bans_changed = true;
        }
    }

    // Stop repeating expensive WinRT role OCR once all 5 ally roles are cleanly resolved!
    let roles_already_complete = *last_rad_hits >= 4 || *last_dire_hits >= 4;
    let mut roles_changed = false;
    let mut rad_raw_roles: [String; 5] = Default::default();
    let mut dire_raw_roles: [String; 5] = Default::default();
    if auto_reset
        || manual_scan
        || (!roles_already_complete && (force_ocr || (changed && any_detected)))
    {
        let ocr = ocr_opt.get_or_insert_with(RoleOcr::new);
        *ocr_lang = ocr.lang_tag.clone();
        let rad_role_crops: [RgbaImage; 5] = std::array::from_fn(|i| {
            capture::crop_norm_inside_strip(&strip, cfg.radiant_roles[i], strip_rect)
        });
        let dire_role_crops: [RgbaImage; 5] = std::array::from_fn(|i| {
            capture::crop_norm_inside_strip(&strip, cfg.dire_roles[i], strip_rect)
        });
        let (r_roles, r_hits, r_raw) = ocr.read_team_roles(&rad_role_crops);
        let (d_roles, d_hits, d_raw) = ocr.read_team_roles(&dire_role_crops);
        rad_raw_roles = r_raw;
        dire_raw_roles = d_raw;

        if r_hits >= 2 || r_hits > *last_rad_hits {
            if r_roles != *last_rad_roles || r_hits != *last_rad_hits {
                *last_rad_roles = r_roles;
                *last_rad_hits = r_hits;
                roles_changed = true;
            }
        }
        if d_hits >= 2 || d_hits > *last_dire_hits {
            if d_roles != *last_dire_roles || d_hits != *last_dire_hits {
                *last_dire_roles = d_roles;
                *last_dire_hits = d_hits;
                roles_changed = true;
            }
        }
    }

    let phase_became_strategy = phase == DraftPhase::Strategy && prev_phase != DraftPhase::Strategy;
    if phase_became_strategy || manual_scan || grid_debug_img.is_some() {
        save_draft_debug_snapshot(
            &strip,
            grid_debug_img.as_ref(),
            phase,
            &center_raw,
            *last_my_hero,
            last_bans,
            last_grid_layout.as_deref(),
            &match_outcomes,
            &rad_raw_roles,
            &dire_raw_roles,
            zh_heroes,
        );
    }
    if !changed
        && !roles_changed
        && !bans_changed
        && !auto_reset
        && !entered_draft
        && !phase_became_strategy
        && !self_hero_changed
        && !manual_scan
        && !gsi_changed
    {
        return None;
    }

    let slot_crops: Vec<(String, RgbaImage)> = raw_crops
        .into_iter()
        .enumerate()
        .map(|(idx, img)| {
            let key = if idx < 5 {
                format!("rad_{}", idx)
            } else {
                format!("dire_{}", idx - 5)
            };
            (key, img)
        })
        .collect();

    let committed = debouncer.committed();
    let radiant_heroes: [Option<u32>; 5] = std::array::from_fn(|i| committed[i]);
    let dire_heroes: [Option<u32>; 5] = std::array::from_fn(|i| committed[5 + i]);

    let scan_elapsed_ms = scan_started.elapsed().as_millis();
    if scan_elapsed_ms >= 250 || manual_scan {
        diagnostics::info(
            "视觉扫描耗时",
            format!(
                "{}ms phase={:?} changed={} roles={} bans={} manual={}",
                scan_elapsed_ms, phase, changed, roles_changed, bans_changed, manual_scan
            ),
        );
    }

    Some(ScanTick {
        radiant_heroes,
        dire_heroes,
        radiant_roles: *last_rad_roles,
        dire_roles: *last_dire_roles,
        rad_role_hits: *last_rad_hits,
        dire_role_hits: *last_dire_hits,
        my_hero_id: *last_my_hero,
        my_slot: *last_my_slot,
        banned_heroes: last_bans.clone(),
        gsi_active,
        gsi_error,
        gsi_in_live_match,
        gsi_side,
        grid_layout_name: last_grid_layout.clone(),
        slot_crops,
        force: (force_ocr && changed) || phase_became_strategy || entered_draft,
        manual_scan,
        auto_reset,
        draft_phase: phase,
        ocr_lang: ocr_lang.clone(),
    })
}

struct ManagedWindow {
    // Drop `webview` BEFORE `window` so ICoreWebView2Controller::Close() runs while HWND is alive.
    webview: WebView,
    window: Window,
    allow_visual: Arc<AtomicBool>,
}

struct WebViewHost {
    hud: Option<ManagedWindow>,
    stratz: Option<ManagedWindow>,
    d2pt: Option<ManagedWindow>,
    cal: Option<ManagedWindow>,
    hud_heroes_sent: bool,
    last_hud_json: String,
}

impl WebViewHost {
    fn new() -> Self {
        Self {
            hud: None,
            stratz: None,
            d2pt: None,
            cal: None,
            hud_heroes_sent: false,
            last_hud_json: String::new(),
        }
    }

    fn has_any(&self) -> bool {
        self.hud.is_some() || self.stratz.is_some() || self.d2pt.is_some() || self.cal.is_some()
    }

    fn save_hud_position(&self, cfg: &mut AppConfig) {
        if let Some(h) = &self.hud {
            if !h.window.is_minimized() {
                if let Ok(pos) = h.window.outer_position() {
                    if pos.x > -10000 && pos.y > -10000 {
                        cfg.hud_x = Some(pos.x);
                        cfg.hud_y = Some(pos.y);
                    }
                }
            }
        }
    }

    fn ensure_hud(
        &mut self,
        elwt: &EventLoopWindowTarget<UserEvent>,
        cfg: &AppConfig,
        proxy: &EventLoopProxy<UserEvent>,
    ) -> bool {
        if let Some(h) = &self.hud {
            h.window.set_visible(true);
            h.window.set_minimized(false);
            webview_opt::apply_memory_profile(&h.webview, true);
            return false;
        }
        let (screen_w, screen_h) = capture::primary_screen_size();
        let hud_w = cfg.hud_w.max(440);
        let hud_h = cfg.hud_h.max(560);
        let hud_x = cfg
            .hud_x
            .unwrap_or((screen_w as i32) - (hud_w as i32) - 24)
            .clamp(0, (screen_w as i32 - 120).max(0));
        let default_hud_y = ((screen_h as f32 * 0.145).round() as i32).max(260);
        let hud_y = cfg
            .hud_y
            .unwrap_or(default_hud_y)
            .clamp(0, (screen_h as i32 - 120).max(0));

        let Ok(window) = WindowBuilder::new()
            .with_title("R.O.S.H. 选人助手")
            .with_inner_size(LogicalSize::new(hud_w as f64, hud_h as f64))
            .with_min_inner_size(LogicalSize::new(420.0, 560.0))
            .with_position(PhysicalPosition::new(hud_x, hud_y))
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top(true)
            .with_resizable(true)
            .build(elwt)
        else {
            return false;
        };
        capture::exclude_window_from_capture(window.hwnd() as isize);

        let mut web_ctx = WebContext::new(Some(AppConfig::webview_profile_dir()));
        let ipc_proxy = proxy.clone();
        let Ok(webview) = WebViewBuilder::with_web_context(&mut web_ctx)
            .with_additional_browser_args(webview_opt::LOW_MEM_BROWSER_ARGS)
            .with_html(HUD_HTML)
            .with_transparent(true)
            .with_ipc_handler(move |req| {
                let _ = ipc_proxy.send_event(UserEvent::HudIpc(req.body().to_string()));
            })
            .build(&window)
        else {
            return false;
        };
        webview_opt::apply_memory_profile(&webview, true);
        self.hud_heroes_sent = false;
        self.last_hud_json.clear();
        self.hud = Some(ManagedWindow {
            webview,
            window,
            allow_visual: Arc::new(AtomicBool::new(true)),
        });
        true
    }

    fn drop_hud(&mut self, cfg: &mut AppConfig) {
        self.save_hud_position(cfg);
        self.hud = None;
        self.hud_heroes_sent = false;
        self.last_hud_json.clear();
    }

    fn ensure_stratz(
        &mut self,
        elwt: &EventLoopWindowTarget<UserEvent>,
        cfg: &AppConfig,
        proxy: &EventLoopProxy<UserEvent>,
        visible: bool,
    ) -> bool {
        if let Some(s) = &self.stratz {
            let was_allowed = s.allow_visual.swap(visible, Ordering::Relaxed);
            s.window.set_visible(visible);
            webview_opt::apply_memory_profile(&s.webview, visible);
            if visible {
                s.window.set_focus();
                if !was_allowed {
                    // Refresh any images that were blocked while hidden without reloading the SPA
                    let _ = s.webview.evaluate_script(
                        "document.querySelectorAll('img').forEach(function(i){var s=i.getAttribute('src');if(s&&(!i.complete||i.naturalWidth===0)){i.src='';i.src=s;}});",
                    );
                }
            }
            return false;
        }

        let Ok(window) = WindowBuilder::new()
            .with_title("STRATZ R.O.S.H. (超凡 DIVINE)")
            .with_inner_size(LogicalSize::new(1280.0, 760.0))
            .with_min_inner_size(LogicalSize::new(1024.0, 640.0))
            .with_position(LogicalPosition::new(40.0, 40.0))
            .with_visible(visible)
            .build(elwt)
        else {
            return false;
        };

        let mut web_ctx = WebContext::new(Some(AppConfig::webview_profile_dir()));
        let ipc_proxy = proxy.clone();
        let Ok(webview) = WebViewBuilder::with_web_context(&mut web_ctx)
            .with_additional_browser_args(webview_opt::LOW_MEM_BROWSER_ARGS)
            .with_visible(visible)
            .with_url(cfg.stratz_url())
            .with_initialization_script(STRATZ_BRIDGE_JS)
            .with_new_window_req_handler(|_url| true)
            .with_ipc_handler(move |req| {
                let _ = ipc_proxy.send_event(UserEvent::StratzIpc(req.body().to_string()));
            })
            .build(&window)
        else {
            return false;
        };
        let allow_visual = Arc::new(AtomicBool::new(visible));
        webview_opt::attach_resource_blocker(&webview, Arc::clone(&allow_visual));
        webview_opt::apply_memory_profile(&webview, visible);
        if visible {
            window.set_focus();
        }
        self.stratz = Some(ManagedWindow {
            webview,
            window,
            allow_visual,
        });
        true
    }

    fn drop_stratz(&mut self, state: &mut AppState) {
        if self.stratz.take().is_some() {
            state.stratz_ready = false;
            state.stratz_visible = false;
            state.last_sync_sig.clear();
            capture::trim_process_memory();
        }
    }

    fn ensure_d2pt(
        &mut self,
        elwt: &EventLoopWindowTarget<UserEvent>,
        proxy: &EventLoopProxy<UserEvent>,
        url: &str,
        visible: bool,
    ) {
        if let Some(d) = &self.d2pt {
            let was_allowed = d.allow_visual.swap(visible, Ordering::Relaxed);
            d.window.set_visible(visible);
            webview_opt::apply_memory_profile(&d.webview, visible);
            if !url.is_empty() {
                let _ = d.webview.load_url(url);
            } else if visible && !was_allowed {
                let _ = d.webview.evaluate_script(
                    "document.querySelectorAll('img').forEach(function(i){var s=i.getAttribute('src');if(s&&(!i.complete||i.naturalWidth===0)){i.src='';i.src=s;}});",
                );
            }
            if visible {
                d.window.set_focus();
            }
            return;
        }

        let Ok(window) = WindowBuilder::new()
            .with_title("出装参考 (D2PT / STRATZ 指南)")
            .with_inner_size(LogicalSize::new(1280.0, 760.0))
            .with_position(LogicalPosition::new(80.0, 60.0))
            .with_visible(visible)
            .build(elwt)
        else {
            return;
        };

        let mut web_ctx = WebContext::new(Some(AppConfig::webview_profile_dir()));
        let ipc_proxy = proxy.clone();
        let start_url = if url.is_empty() { "about:blank" } else { url };
        let Ok(webview) = WebViewBuilder::with_web_context(&mut web_ctx)
            .with_additional_browser_args(webview_opt::LOW_MEM_BROWSER_ARGS)
            .with_visible(visible)
            .with_url(start_url)
            .with_initialization_script(D2PT_BRIDGE_JS)
            .with_ipc_handler(move |req| {
                let _ = ipc_proxy.send_event(UserEvent::D2ptIpc(req.body().to_string()));
            })
            .build(&window)
        else {
            return;
        };
        let allow_visual = Arc::new(AtomicBool::new(visible));
        webview_opt::attach_resource_blocker(&webview, Arc::clone(&allow_visual));
        webview_opt::apply_memory_profile(&webview, visible);
        if visible {
            window.set_focus();
        }
        self.d2pt = Some(ManagedWindow {
            webview,
            window,
            allow_visual,
        });
    }

    fn drop_d2pt(&mut self) {
        if self.d2pt.take().is_some() {
            capture::trim_process_memory();
        }
    }

    fn ensure_cal(
        &mut self,
        elwt: &EventLoopWindowTarget<UserEvent>,
        proxy: &EventLoopProxy<UserEvent>,
    ) -> bool {
        if let Some(c) = &self.cal {
            c.window.set_visible(true);
            c.window.set_focus();
            return false;
        }
        let Ok(window) = WindowBuilder::new()
            .with_title("框选校准 - R.O.S.H. 选人助手")
            .with_inner_size(LogicalSize::new(1280.0, 780.0))
            .with_visible(true)
            .build(elwt)
        else {
            return false;
        };
        let mut web_ctx = WebContext::new(Some(AppConfig::webview_profile_dir()));
        let ipc_proxy = proxy.clone();
        let Ok(webview) = WebViewBuilder::with_web_context(&mut web_ctx)
            .with_additional_browser_args(webview_opt::LOW_MEM_BROWSER_ARGS)
            .with_html(CAL_HTML)
            .with_ipc_handler(move |req| {
                let _ = ipc_proxy.send_event(UserEvent::CalIpc(req.body().to_string()));
            })
            .build(&window)
        else {
            return false;
        };
        webview_opt::apply_memory_profile(&webview, true);
        window.set_focus();
        self.cal = Some(ManagedWindow {
            webview,
            window,
            allow_visual: Arc::new(AtomicBool::new(true)),
        });
        true
    }

    fn drop_cal(&mut self, state: &mut AppState) {
        let had = self.cal.take().is_some() || state.cal_snapshot.take().is_some();
        if had {
            capture::trim_process_memory();
        }
    }

    /// Destroys ALL WebViews (terminating all `msedgewebview2.exe` child processes -> 0 MB!),
    /// unloads vision/OCR/cache buffers, and trims the Rust process working set.
    fn sleep_all(
        &mut self,
        state: &mut AppState,
        worker_tx: &Sender<WorkerCmd>,
        tray: &Option<TrayHandle>,
    ) {
        let had_any = self.has_any()
            || state.cal_snapshot.is_some()
            || !state.last_slot_crops.is_empty()
            || state.item_db.is_some();
        self.cal = None;
        self.d2pt = None;
        self.stratz = None;
        self.drop_hud(&mut state.config);

        state.hud_hidden = true;
        state.manual_hud_pinned = false;
        state.stratz_ready = false;
        state.stratz_visible = false;
        state.d2pt_visible = false;
        state.last_sync_sig.clear();
        state.pending_stratz_guides.clear();
        state.stratz_rad_recs = Default::default();
        state.stratz_dire_recs = Default::default();
        state.stratz_qual.clear();
        state.last_slot_crops.clear();
        state.cal_snapshot = None;
        state.item_db = None;

        let _ = worker_tx.send(WorkerCmd::ForceSleep);
        if had_any {
            capture::trim_process_memory();
        }
        if let Some(t) = tray {
            t.set_tooltip("R.O.S.H. 选人助手 — 闲时休眠中 (进选人自动激活 · F7 呼出)");
        }
    }
}

struct AppState {
    next_build_request_id: u64,
    active_stratz_request_id: u64,
    config: AppConfig,
    hero_db: HeroDb,
    /// Lazily loaded only when build advice is active; dropped during idle sleep.
    item_db: Option<ItemDb>,
    monitoring: bool,
    hud_hidden: bool,
    manual_hud_pinned: bool,
    current_phase: DraftPhase,
    in_live_match: bool,
    stratz_ready: bool,
    stratz_visible: bool,
    d2pt_visible: bool,
    stratz_logged_in: Option<bool>,
    stratz_needs_verify: bool,
    auto_prompted_login: bool,
    stratz_bracket: String,
    radiant_score: Option<f32>,
    dire_score: Option<f32>,
    stratz_qual: HashMap<u32, [bool; 5]>,
    stratz_rad_recs: [Vec<RecHero>; 5],
    stratz_dire_recs: [Vec<RecHero>; 5],
    ally_side: Side,
    my_hero_locked: bool,
    my_player_slot: Option<(Side, usize)>,
    my_hero_id: Option<u32>,
    detected_rad: [Option<u32>; 5],
    detected_dire: [Option<u32>; 5],
    detected_rad_roles: [Option<Position>; 5],
    detected_dire_roles: [Option<Position>; 5],
    manual_ally_slots: [Option<u32>; 5],
    manual_ally_cleared: [bool; 5],
    manual_enemy_added: Vec<u32>,
    manual_enemy_removed: HashSet<u32>,
    enemy_pinned: HashMap<u32, Position>,
    detected_bans: Vec<u32>,
    manual_ban_added: Vec<u32>,
    manual_ban_removed: HashSet<u32>,
    gsi_active: bool,
    gsi_error: Option<String>,
    grid_layout_name: Option<String>,
    requested_lane_roles: HashSet<u32>,
    last_slot_crops: HashMap<String, RgbaImage>,
    last_sync_sig: String,
    build_advice: Option<FullBuildAdvice>,
    last_auto_build_key: String,
    /// Queue of sparse enemies to enrich with STRATZ Divine+ winning guides: (my_hero_id, pos, enemy_id, is_lane, enemy_pos)
    pending_stratz_guides: Vec<(u32, u8, u32, bool, u8)>,
    ocr_lang: String,
    status_message: String,
    cal_snapshot: Option<RgbaImage>,
}

impl AppState {
    fn new(config: AppConfig) -> Self {
        let hero_db = HeroDb::load_from_cache();
        let tpl_count = hero_db.template_count();
        let ally_side = match config.side_pref {
            SidePref::Radiant => Side::Radiant,
            SidePref::Dire => Side::Dire,
            SidePref::Auto => Side::Radiant,
        };
        Self {
            next_build_request_id: 1,
            active_stratz_request_id: 0,
            stratz_bracket: config.bracket_id.clone(),
            stratz_visible: config.stratz_visible_on_start,
            d2pt_visible: false,
            stratz_logged_in: None,
            stratz_needs_verify: false,
            auto_prompted_login: false,
            config,
            hero_db,
            item_db: None,
            monitoring: true,
            hud_hidden: true,
            manual_hud_pinned: false,
            current_phase: DraftPhase::NotDraft,
            in_live_match: false,
            stratz_ready: false,
            radiant_score: None,
            dire_score: None,
            stratz_qual: HashMap::new(),
            stratz_rad_recs: Default::default(),
            stratz_dire_recs: Default::default(),
            ally_side,
            my_hero_locked: false,
            my_player_slot: None,
            my_hero_id: None,
            detected_rad: [None; 5],
            detected_dire: [None; 5],
            detected_rad_roles: [None; 5],
            detected_dire_roles: [None; 5],
            manual_ally_slots: [None; 5],
            manual_ally_cleared: [false; 5],
            manual_enemy_added: Vec::new(),
            manual_enemy_removed: HashSet::new(),
            enemy_pinned: HashMap::new(),
            detected_bans: Vec::new(),
            manual_ban_added: Vec::new(),
            manual_ban_removed: HashSet::new(),
            gsi_active: false,
            gsi_error: None,
            grid_layout_name: None,
            requested_lane_roles: HashSet::new(),
            last_slot_crops: HashMap::new(),
            last_sync_sig: String::new(),
            build_advice: None,
            last_auto_build_key: String::new(),
            pending_stratz_guides: Vec::new(),
            ocr_lang: "zh-Hans-CN".to_string(),
            status_message: format!("模板 {} · 休眠待机（进选人自动激活）", tpl_count),
            cal_snapshot: None,
        }
    }

    fn ensure_item_db(&mut self) -> &ItemDb {
        self.item_db.get_or_insert_with(ItemDb::load_from_cache)
    }

    fn effective_ally_slots(&self) -> [Option<u32>; 5] {
        let (det_heroes, det_roles) = match self.ally_side {
            Side::Radiant => (&self.detected_rad, &self.detected_rad_roles),
            Side::Dire => (&self.detected_dire, &self.detected_dire_roles),
        };
        let mut out = [None; 5];
        for i in 0..5 {
            if let (Some(hero_id), Some(role_pos)) = (det_heroes[i], det_roles[i]) {
                if !out.contains(&Some(hero_id)) && out[role_pos.index()].is_none() {
                    out[role_pos.index()] = Some(hero_id);
                }
            }
        }

        let my_raw_idx = self
            .my_player_slot
            .filter(|(side, idx)| *side == self.ally_side && *idx < 5)
            .map(|(_, idx)| idx);
        let my_hero_raw_idx = self
            .my_hero_id
            .and_then(|my_id| det_heroes.iter().position(|slot| *slot == Some(my_id)));
        let reserved_position = my_raw_idx
            .and_then(|idx| det_roles[idx])
            .or_else(|| my_hero_raw_idx.and_then(|idx| det_roles[idx]))
            .or_else(|| {
                if my_raw_idx.is_some() || my_hero_raw_idx.is_some() {
                    Position::from_pos_id(self.config.primary_role)
                } else {
                    None
                }
            });
        let reserved_index = reserved_position.map(|p| p.index());

        // When role OCR misses a slot, reserve the configured primary position for the confirmed
        // local hero before filling the remaining unknown slots. Lobby slot order is not lane
        // order, so using `Position::from_index(i)` here can turn a teammate into "my" target.
        if let Some(my_id) = self.my_hero_id {
            if let Some(idx) = det_heroes.iter().position(|x| *x == Some(my_id)) {
                if !out.contains(&Some(my_id)) {
                    let target = det_roles[idx].or(reserved_position).or_else(|| {
                        Position::ALL
                            .iter()
                            .copied()
                            .find(|p| out[p.index()].is_none())
                    });
                    if let Some(pos) = target {
                        if out[pos.index()].is_none() {
                            out[pos.index()] = Some(my_id);
                        }
                    }
                }
            }
        }

        // Preserve every detected ally for count/sync purposes, while keeping role-confirmed
        // slots and the confirmed local hero above any arbitrary lobby-slot fallback.
        for hero_id in det_heroes.iter().flatten().copied() {
            if out.contains(&Some(hero_id)) {
                continue;
            }
            let empty_idx = (0..5)
                .find(|&idx| out[idx].is_none() && Some(idx) != reserved_index)
                .or_else(|| out.iter().position(|x| x.is_none()));
            if let Some(empty_idx) = empty_idx {
                out[empty_idx] = Some(hero_id);
            }
        }
        for p in 0..5 {
            if self.manual_ally_cleared[p] {
                out[p] = None;
            }
            if let Some(h) = self.manual_ally_slots[p] {
                out[p] = Some(h);
            }
        }
        out
    }

    fn confirmed_my_hero_position(&self, hero_id: u32) -> Position {
        for (idx, slot) in self.manual_ally_slots.iter().enumerate() {
            if *slot == Some(hero_id) {
                if let Some(pos) = Position::from_index(idx) {
                    return pos;
                }
            }
        }
        let (heroes, roles) = match self.ally_side {
            Side::Radiant => (&self.detected_rad, &self.detected_rad_roles),
            Side::Dire => (&self.detected_dire, &self.detected_dire_roles),
        };
        if let Some(idx) = heroes.iter().position(|slot| *slot == Some(hero_id)) {
            if let Some(pos) = roles[idx] {
                return pos;
            }
        }
        Position::from_pos_id(self.config.primary_role).unwrap_or(Position::Mid)
    }

    fn effective_enemy_heroes(&self) -> Vec<u32> {
        let det_heroes = match self.ally_side.opposite() {
            Side::Radiant => &self.detected_rad,
            Side::Dire => &self.detected_dire,
        };
        let mut list = Vec::with_capacity(5);
        for h_opt in det_heroes {
            if let Some(h) = h_opt {
                if !self.manual_enemy_removed.contains(h) && !list.contains(h) {
                    list.push(*h);
                }
            }
        }
        for &h in &self.manual_enemy_added {
            if !list.contains(&h) && list.len() < 5 {
                list.push(h);
            }
        }
        list.truncate(5);
        list
    }

    fn solve_enemy_slots(&self) -> [Option<AssignedHero>; 5] {
        let enemies = self.effective_enemy_heroes();
        let prior = RolePriorData {
            pos_rates: self.hero_db.pos_rates.clone(),
            stratz_qualified: self.stratz_qual.clone(),
            lane_probs: self.hero_db.lane_probs.clone(),
            role_tags: self.hero_db.role_tags_map(),
            user_overrides: self.config.role_overrides.clone(),
        };
        solver::infer_enemy_positions(&enemies, &self.enemy_pinned, &prior).slots
    }

    fn effective_banned_heroes(&self) -> Vec<u32> {
        let mut picked: HashSet<u32> = HashSet::with_capacity(10);
        for id in self.effective_ally_slots().into_iter().flatten() {
            picked.insert(id);
        }
        for id in self.effective_enemy_heroes() {
            picked.insert(id);
        }
        let mut out: Vec<u32> = Vec::new();
        for &id in &self.detected_bans {
            if !self.manual_ban_removed.contains(&id) && !picked.contains(&id) && !out.contains(&id)
            {
                out.push(id);
            }
        }
        for &id in &self.manual_ban_added {
            if !picked.contains(&id) && !out.contains(&id) {
                out.push(id);
            }
        }
        out.sort_unstable();
        out
    }

    fn desired_teams(
        &self,
    ) -> (
        [Option<u32>; 5],
        [Option<u32>; 5],
        [Option<AssignedHero>; 5],
    ) {
        let ally = self.effective_ally_slots();
        let enemy_assigned = self.solve_enemy_slots();
        let enemy_ids: [Option<u32>; 5] =
            std::array::from_fn(|i| enemy_assigned[i].as_ref().map(|a| a.hero_id));
        let (rad, dire) = match self.ally_side {
            Side::Radiant => (ally, enemy_ids),
            Side::Dire => (enemy_ids, ally),
        };
        (rad, dire, enemy_assigned)
    }

    fn push_hud_heroes(&self, host: &mut WebViewHost) {
        let Some(hud) = &host.hud else { return };
        let mut heroes_map = HashMap::with_capacity(self.hero_db.heroes.len());
        for (id, h) in &self.hero_db.heroes {
            heroes_map.insert(
                id.to_string(),
                HudHeroInfo {
                    id: *id,
                    display_name: h.display_name().to_string(),
                    localized_name: h.localized_name.clone(),
                    short_name: h.short_name.clone(),
                    stratz_img_url: h.stratz_img_url.clone(),
                    steam_img_url: h.steam_img_url.clone(),
                },
            );
        }
        if let Ok(json) = serde_json::to_string(&heroes_map) {
            let script = format!("window.__hudSetHeroes && window.__hudSetHeroes({});", json);
            let _ = hud.webview.evaluate_script(&script);
            host.hud_heroes_sent = true;
        }
    }

    fn push_hud(&mut self, host: &mut WebViewHost) {
        if host.hud.is_none() {
            return;
        }
        if !host.hud_heroes_sent {
            self.push_hud_heroes(host);
        }

        let (rad, dire, enemy_assigned) = self.desired_teams();
        let ally_ids = match self.ally_side {
            Side::Radiant => rad,
            Side::Dire => dire,
        };
        let ally_slots: [Option<HudAllySlot>; 5] =
            std::array::from_fn(|i| ally_ids[i].map(|hero_id| HudAllySlot { hero_id }));
        let ally_recs = match self.ally_side {
            Side::Radiant => self.stratz_rad_recs.clone(),
            Side::Dire => self.stratz_dire_recs.clone(),
        };

        let mut item_map = HashMap::new();
        if self.build_advice.is_some() {
            let _ = self.ensure_item_db();
        }
        if let (Some(adv), Some(item_db)) = (&self.build_advice, &self.item_db) {
            let mut pairs: Vec<(String, Option<String>)> = Vec::new();
            for t in &adv.matchup_tips {
                pairs.push((t.slug.clone(), None));
            }
            if let Some(d2pt) = &adv.d2pt {
                for sb in &d2pt.starting {
                    for it in &sb.items {
                        pairs.push((it.slug.clone(), Some(it.name.clone())));
                    }
                }
                for pr in &d2pt.progression {
                    pairs.push((pr.slug.clone(), Some(pr.name.clone())));
                }
                for bk in &d2pt.lategame {
                    for it in &bk.items {
                        pairs.push((it.slug.clone(), Some(it.name.clone())));
                    }
                }
                for nt in &d2pt.neutrals {
                    for it in &nt.items {
                        pairs.push((it.slug.clone(), Some(it.name.clone())));
                    }
                }
                for st in &d2pt.stats {
                    pairs.push((st.slug.clone(), Some(st.name.clone())));
                }
            }
            for m in &adv.real_matches {
                for it in &m.timeline {
                    pairs.push((it.slug.clone(), None));
                }
                for it in &m.final_items {
                    pairs.push((it.slug.clone(), None));
                }
            }
            if let Some(plan) = &adv.custom_plan {
                for st in &plan.steps {
                    pairs.push((st.slug.clone(), None));
                }
                for it in &plan.lane_items {
                    pairs.push((it.slug.clone(), None));
                }
                for sv in &plan.vs_surges {
                    pairs.push((sv.slug.clone(), None));
                }
            }
            for (slug, en_hint) in pairs {
                if item_map.contains_key(&slug) {
                    continue;
                }
                if let Some(meta) = item_db.lookup(&slug, en_hint.as_deref()) {
                    let norm = builds::normalize_item_slug(&slug);
                    item_map.insert(slug, meta.clone());
                    item_map.insert(norm, meta.clone());
                }
            }
        }

        let payload = HudStatePayload {
            monitoring: self.monitoring,
            stratz_active: host.stratz.is_some(),
            stratz_ready: self.stratz_ready,
            stratz_visible: self.stratz_visible,
            stratz_logged_in: self.stratz_logged_in,
            stratz_needs_verify: self.stratz_needs_verify,
            bracket: self.stratz_bracket.clone(),
            side_pref: self.config.side_pref,
            ally_side: self.ally_side,
            player_name: self.config.player_name.clone(),
            my_hero_id: self.my_hero_id,
            radiant_score: self.radiant_score,
            dire_score: self.dire_score,
            only_qualified: self.config.only_qualified,
            favorites: self.config.favorite_heroes.clone(),
            banned_heroes: self.effective_banned_heroes(),
            gsi_active: self.gsi_active,
            gsi_error: self.gsi_error.clone(),
            grid_layout_name: self.grid_layout_name.clone(),
            template_count: self.hero_db.template_count() + vpk::vpk_topbar_count(),
            ocr_lang: self.ocr_lang.clone(),
            status_message: self.status_message.clone(),
            heroes: None,
            ally_slots,
            enemy_slots: enemy_assigned,
            ally_recs,
            item_map,
            build_advice: self.build_advice.clone(),
        };

        if let (Some(hud), Ok(json)) = (&host.hud, serde_json::to_string(&payload)) {
            if json != host.last_hud_json {
                let script = format!("window.__hudUpdate && window.__hudUpdate({});", json);
                let _ = hud.webview.evaluate_script(&script);
                host.last_hud_json = json;
            }
        }
    }

    fn sync_stratz_if_changed(&mut self, host: &WebViewHost, force: bool) {
        let Some(stratz) = &host.stratz else { return };
        if !self.stratz_ready || !self.config.auto_sync_stratz {
            return;
        }
        let (rad, dire, _) = self.desired_teams();
        let banned = self.effective_banned_heroes();
        let sig = serde_json::json!({
            "b": self.config.bracket_id,
            "r": rad,
            "d": dire,
            "ban": banned,
        })
        .to_string();
        if !force && sig == self.last_sync_sig {
            return;
        }
        self.last_sync_sig = sig;
        self.active_stratz_request_id = self.active_stratz_request_id.wrapping_add(1).max(1);

        let mut short_names = HashMap::new();
        for id in rad
            .iter()
            .chain(dire.iter())
            .flatten()
            .copied()
            .chain(banned.iter().copied())
        {
            if let Some(h) = self.hero_db.heroes.get(&id) {
                short_names.insert(id.to_string(), h.short_name.clone());
            }
        }
        let cmd = serde_json::json!({
            "bracket": self.config.bracket_id,
            "radiant": rad,
            "dire": dire,
            "banned": banned,
            "shortNames": short_names,
            "requestId": self.active_stratz_request_id,
        });
        let script = format!(
            "window.__roshBridge && window.__roshBridge.syncDraft({});",
            cmd
        );
        let _ = stratz.webview.evaluate_script(&script);
    }

    fn reset_draft(&mut self, worker_tx: &Sender<WorkerCmd>, host: &mut WebViewHost) {
        self.detected_rad = [None; 5];
        self.detected_dire = [None; 5];
        self.detected_rad_roles = [None; 5];
        self.detected_dire_roles = [None; 5];
        self.manual_ally_slots = [None; 5];
        self.manual_ally_cleared = [false; 5];
        self.manual_enemy_added.clear();
        self.manual_enemy_removed.clear();
        self.enemy_pinned.clear();
        self.requested_lane_roles.clear();
        self.detected_bans.clear();
        self.manual_ban_added.clear();
        self.manual_ban_removed.clear();
        self.grid_layout_name = None;
        self.last_sync_sig.clear();
        self.build_advice = None;
        self.last_auto_build_key.clear();
        self.pending_stratz_guides.clear();
        self.my_hero_id = None;
        self.my_hero_locked = false;
        self.my_player_slot = None;
        self.last_slot_crops.clear();
        self.d2pt_visible = false;
        host.drop_d2pt();
        self.status_message = "已重置阵容并保持超凡段位".to_string();
        let _ = worker_tx.send(WorkerCmd::ResetDebouncer);
        if let Some(stratz) = &host.stratz {
            let script = format!(
                "window.__roshBridge && window.__roshBridge.resetDraftKeepBracket({});",
                serde_json::json!(self.config.bracket_id)
            );
            let _ = stratz.webview.evaluate_script(&script);
        }
    }

    fn recompute_matchup_tips(&mut self) {
        if self.build_advice.is_none() {
            return;
        }
        let _ = self.ensure_item_db();
        let hero_db = &self.hero_db;
        let Some(item_db) = self.item_db.as_ref() else {
            return;
        };
        if let Some(adv) = &mut self.build_advice {
            let pos = Position::from_pos_id(adv.position).unwrap_or(Position::Mid);
            adv.matchup_tips =
                builds::build_matchup_tips(&adv.enemy_ids, pos, adv.d2pt.as_ref(), item_db, |id| {
                    hero_db.hero_name(id)
                });
            adv.custom_plan = Some(builds::synthesize_match_plan(
                adv.hero_id,
                pos,
                &adv.ally_ids,
                &adv.enemy_ids,
                &adv.enemy_positions,
                adv.d2pt.as_ref(),
                adv.vs_stats.as_ref(),
                &adv.matchup_tips,
                item_db,
                |id| hero_db.hero_name(id),
            ));
        }
    }

    /// Triggers real-match build advice (D2PT + OpenDota matchup overlap + threat adjustments).
    /// Releases hidden STRATZ WebView BEFORE spawning D2PT so the two heavy SPAs never coexist in RAM!
    fn trigger_builds_if_ready(
        &mut self,
        elwt: &EventLoopWindowTarget<UserEvent>,
        proxy: &EventLoopProxy<UserEvent>,
        host: &mut WebViewHost,
        worker_tx: &Sender<WorkerCmd>,
        manual_pos: Option<Position>,
    ) {
        let ally = self.effective_ally_slots();
        let enemies = self.effective_enemy_heroes();
        let ally_count = ally.iter().filter(|x| x.is_some()).count();

        let target_pos = match manual_pos {
            Some(p) => {
                if ally[p.index()].is_none() {
                    return;
                }
                p
            }
            None => {
                if ally_count < 5 || enemies.len() < 5 {
                    return;
                }
                let Some(my_hero_id) = self.my_hero_id else {
                    self.status_message =
                        "10人已选齐，但未识别你的英雄，请填写我的ID或点击我方英雄选择“设为我”"
                            .to_string();
                    return;
                };
                if !ally.contains(&Some(my_hero_id)) {
                    self.status_message =
                        "已识别玩家ID，但对应英雄不在我方阵容，暂不生成出装".to_string();
                    return;
                }
                self.confirmed_my_hero_position(my_hero_id)
            }
        };

        let hero_id = if manual_pos.is_none() {
            let Some(hero_id) = self.my_hero_id else {
                return;
            };
            hero_id
        } else {
            let Some(hero_id) = ally[target_pos.index()] else {
                return;
            };
            hero_id
        };
        let mut sorted_enemies = enemies.clone();
        sorted_enemies.sort_unstable();
        let key = format!(
            "{}:{}:{}",
            hero_id,
            target_pos.pos_id(),
            sorted_enemies
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        if manual_pos.is_none() && key == self.last_auto_build_key {
            return;
        }
        let request_id = self.next_build_request_id;
        self.next_build_request_id = self.next_build_request_id.wrapping_add(1).max(1);
        self.last_auto_build_key = key;
        self.pending_stratz_guides.clear();

        // Free hidden STRATZ SPA before spawning D2PT scraper once all 10 heroes are picked!
        if ally_count == 5 && enemies.len() == 5 && !self.stratz_visible {
            host.drop_stratz(self);
        }

        let localized = self
            .hero_db
            .heroes
            .get(&hero_id)
            .map(|h| h.localized_name.clone())
            .unwrap_or_default();
        let d2pt_url = format!(
            "{}&rosh_request_id={request_id}",
            builds::d2pt_build_url(&localized, target_pos)
        );

        let ally_ids: Vec<u32> = ally.iter().flatten().copied().collect();
        let enemy_assigned = self.solve_enemy_slots();
        let enemy_positions: Vec<(u32, u8)> = enemy_assigned
            .iter()
            .flatten()
            .map(|a| (a.hero_id, a.position))
            .collect();

        let _ = self.ensure_item_db();
        let item_db = self.item_db.as_ref().unwrap();
        let matchup_tips = builds::build_matchup_tips(&enemies, target_pos, None, item_db, |id| {
            self.hero_db.hero_name(id)
        });
        let custom_plan = builds::synthesize_match_plan(
            hero_id,
            target_pos,
            &ally_ids,
            &enemies,
            &enemy_positions,
            None,
            None,
            &matchup_tips,
            item_db,
            |id| self.hero_db.hero_name(id),
        );

        self.build_advice = Some(FullBuildAdvice {
            request_id,
            hero_id,
            position: target_pos.pos_id(),
            enemy_ids: enemies.clone(),
            ally_ids,
            enemy_positions,
            loading_d2pt: !localized.is_empty(),
            loading_vs: !localized.is_empty() && !enemies.is_empty(),
            loading_matches: true,
            d2pt_url: d2pt_url.clone(),
            d2pt_error: None,
            d2pt: None,
            vs_stats: None,
            custom_plan: Some(custom_plan),
            matchup_tips,
            real_matches: Vec::new(),
            stratz_guide_enemy_id: enemies.first().copied(),
        });
        self.status_message = format!(
            "10人已选齐，正在获取 {} {} 本局出装...",
            self.hero_db.hero_name(hero_id),
            target_pos.label_zh()
        );

        if !localized.is_empty() {
            host.ensure_d2pt(elwt, proxy, &d2pt_url, self.d2pt_visible);
        }
        let _ = worker_tx.send(WorkerCmd::FetchMatchupBuilds {
            request_id,
            hero_id,
            position: target_pos,
            enemy_ids: enemies,
        });
    }

    fn request_missing_lane_roles(&mut self, worker_tx: &Sender<WorkerCmd>) {
        for h in self.effective_enemy_heroes() {
            if !self.hero_db.lane_probs.contains_key(&h) && self.requested_lane_roles.insert(h) {
                let _ = worker_tx.send(WorkerCmd::FetchLaneRole(h));
            }
        }
    }
}

fn push_calibration_state(
    cal_wv: &WebView,
    cfg: &AppConfig,
    img: Option<&RgbaImage>,
    test_results: Option<serde_json::Value>,
    hint: Option<&str>,
) {
    let image_url = img.and_then(|im| capture::encode_jpeg_data_url(im, 1920, 82).ok());
    let rois = serde_json::json!({
        "radiant_portraits": cfg.radiant_portraits,
        "dire_portraits": cfg.dire_portraits,
        "radiant_roles": cfg.radiant_roles,
        "dire_roles": cfg.dire_roles,
    });
    let payload = serde_json::json!({
        "image_url": image_url,
        "rois": rois,
        "test_results": test_results,
        "hint": hint,
    });
    let script = format!("window.__calLoad && window.__calLoad({});", payload);
    let _ = cal_wv.evaluate_script(&script);
}

fn toggle_hud_or_sleep(
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    host: &mut WebViewHost,
    state: &mut AppState,
    worker_tx: &Sender<WorkerCmd>,
    tray: &Option<TrayHandle>,
) {
    let currently_hidden = match &host.hud {
        None => true,
        Some(h) => state.hud_hidden || h.window.is_minimized() || !h.window.is_visible(),
    };
    if currently_hidden {
        state.manual_hud_pinned = true;
        state.hud_hidden = false;
        host.ensure_hud(elwt, &state.config, proxy);
        if let Some(h) = &host.hud {
            h.window.set_focus();
        }
        if let Some(t) = tray {
            t.set_tooltip("R.O.S.H. 选人助手 — 浮窗已展开 (F7 收起休眠)");
        }
        state.push_hud(host);
    } else {
        state.manual_hud_pinned = false;
        if state.current_phase == DraftPhase::NotDraft
            && !state.stratz_visible
            && !state.d2pt_visible
            && host.cal.is_none()
        {
            host.sleep_all(state, worker_tx, tray);
        } else if let Some(h) = &host.hud {
            h.window.set_minimized(true);
            state.hud_hidden = true;
        }
    }
}

fn toggle_stratz_window(
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    host: &mut WebViewHost,
    state: &mut AppState,
) {
    if state.stratz_visible && host.stratz.is_some() {
        state.stratz_visible = false;
        if state.current_phase == DraftPhase::NotDraft {
            host.drop_stratz(state);
        } else {
            host.ensure_stratz(elwt, &state.config, proxy, false);
        }
    } else {
        state.stratz_visible = true;
        host.ensure_stratz(elwt, &state.config, proxy, true);
    }
    state.push_hud(host);
}

fn maybe_auto_sleep(
    host: &mut WebViewHost,
    state: &mut AppState,
    worker_tx: &Sender<WorkerCmd>,
    tray: &Option<TrayHandle>,
) {
    if state.current_phase != DraftPhase::NotDraft {
        return;
    }
    if !state.stratz_visible {
        host.drop_stratz(state);
    }
    let build_still_loading = state
        .build_advice
        .as_ref()
        .map(|a| a.loading_d2pt || a.loading_vs)
        .unwrap_or(false);
    if !state.d2pt_visible && !build_still_loading {
        host.drop_d2pt();
    }
    let keep_pregame_hud = !state.in_live_match && state.build_advice.is_some();
    if !keep_pregame_hud
        && !state.manual_hud_pinned
        && !state.stratz_visible
        && !state.d2pt_visible
        && host.cal.is_none()
    {
        host.sleep_all(state, worker_tx, tray);
    }
}

fn main() {
    capture::init_dpi_awareness();

    let cfg = AppConfig::load();
    let start_active = cfg.stratz_visible_on_start
        || std::env::var("ROSH_START_ACTIVE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    // Global hotkeys (F7 show/hide HUD, F8 pause/resume, F9 show/hide STRATZ, F10 calibrate, F11 scan now)
    let hotkey_mgr = GlobalHotKeyManager::new().ok();
    let hk_f7 = HotKey::new(None, Code::F7);
    let hk_f8 = HotKey::new(None, Code::F8);
    let hk_f9 = HotKey::new(None, Code::F9);
    let hk_f10 = HotKey::new(None, Code::F10);
    let hk_f11 = HotKey::new(None, Code::F11);
    if let Some(mgr) = &hotkey_mgr {
        let _ = mgr.register(hk_f7);
        let _ = mgr.register(hk_f8);
        let _ = mgr.register(hk_f9);
        let _ = mgr.register(hk_f10);
        let _ = mgr.register(hk_f11);
    }
    let hk_proxy = proxy.clone();
    GlobalHotKeyEvent::set_event_handler(Some(move |ev: GlobalHotKeyEvent| {
        if ev.state == HotKeyState::Pressed {
            let _ = hk_proxy.send_event(UserEvent::Hotkey(ev.id));
        }
    }));

    // Lightweight native Win32 system tray icon (<50 KB RAM) so the app stays responsive while sleeping with 0 WebViews.
    let tray_proxy = proxy.clone();
    let tray = tray::spawn_tray(
        "R.O.S.H. 选人助手 — 闲时休眠中 (进选人自动激活 · F7 呼出)",
        move |act| {
            let _ = tray_proxy.send_event(UserEvent::Tray(act));
        },
    );
    if !start_active {
        if let Some(t) = &tray {
            t.show_balloon(
                "R.O.S.H. 选人助手 · 低内存待机",
                "不在选人阶段已休眠（0 WebView 占用）。进入 Dota 2 选人界面自动激活，按 F7 或点击托盘图标可随时呼出。",
            );
        }
    }

    let worker_tx = spawn_vision_worker(cfg.clone(), proxy.clone());
    let mut state = AppState::new(cfg);
    let mut host = WebViewHost::new();

    let f7_id = hk_f7.id();
    let f8_id = hk_f8.id();
    let f9_id = hk_f9.id();
    let f10_id = hk_f10.id();
    let f11_id = hk_f11.id();

    if !start_active {
        capture::trim_process_memory();
    }

    event_loop.run(move |event, elwt, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::NewEvents(tao::event::StartCause::Init) => {
                if start_active {
                    state.manual_hud_pinned = true;
                    state.hud_hidden = false;
                    host.ensure_hud(elwt, &state.config, &proxy);
                    host.ensure_stratz(elwt, &state.config, &proxy, state.stratz_visible);
                    state.push_hud(&mut host);
                }
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if host
                    .stratz
                    .as_ref()
                    .map(|m| m.window.id() == window_id)
                    .unwrap_or(false)
                {
                    state.stratz_visible = false;
                    if state.current_phase == DraftPhase::NotDraft {
                        host.drop_stratz(&mut state);
                    } else {
                        host.ensure_stratz(elwt, &state.config, &proxy, false);
                    }
                    state.push_hud(&mut host);
                    maybe_auto_sleep(&mut host, &mut state, &worker_tx, &tray);
                } else if host
                    .d2pt
                    .as_ref()
                    .map(|m| m.window.id() == window_id)
                    .unwrap_or(false)
                {
                    state.d2pt_visible = false;
                    let still_loading = state
                        .build_advice
                        .as_ref()
                        .map(|a| a.loading_d2pt || a.loading_vs)
                        .unwrap_or(false);
                    if !still_loading {
                        host.drop_d2pt();
                    } else if let Some(d) = &host.d2pt {
                        d.allow_visual.store(false, Ordering::Relaxed);
                        d.window.set_visible(false);
                        webview_opt::apply_memory_profile(&d.webview, false);
                    }
                    maybe_auto_sleep(&mut host, &mut state, &worker_tx, &tray);
                } else if host
                    .cal
                    .as_ref()
                    .map(|m| m.window.id() == window_id)
                    .unwrap_or(false)
                {
                    host.drop_cal(&mut state);
                    maybe_auto_sleep(&mut host, &mut state, &worker_tx, &tray);
                } else if host
                    .hud
                    .as_ref()
                    .map(|m| m.window.id() == window_id)
                    .unwrap_or(false)
                {
                    host.save_hud_position(&mut state.config);
                    let _ = state.config.save();
                    let _ = worker_tx.send(WorkerCmd::Shutdown);
                    host.sleep_all(&mut state, &worker_tx, &tray);
                    *control_flow = ControlFlow::Exit;
                }
            }
            Event::UserEvent(ue) => match ue {
                UserEvent::Tray(action) => match action {
                    TrayAction::ToggleHud => {
                        toggle_hud_or_sleep(elwt, &proxy, &mut host, &mut state, &worker_tx, &tray);
                    }
                    TrayAction::ToggleStratz => {
                        toggle_stratz_window(elwt, &proxy, &mut host, &mut state);
                    }
                    TrayAction::OpenCalibration => {
                        let _ = open_calibration(elwt, &proxy, &mut host, &mut state);
                    }
                    TrayAction::ScanNow => {
                        state.manual_hud_pinned = true;
                        state.hud_hidden = false;
                        host.ensure_hud(elwt, &state.config, &proxy);
                        let _ = worker_tx.send(WorkerCmd::ScanOnce);
                        state.status_message = "正在手动扫描屏幕...".to_string();
                        state.push_hud(&mut host);
                    }
                    TrayAction::ToggleMonitoring => {
                        state.monitoring = !state.monitoring;
                        let _ = worker_tx.send(WorkerCmd::SetMonitoring(state.monitoring));
                        state.status_message = if state.monitoring {
                            "已恢复自动监控".to_string()
                        } else {
                            "已暂停自动监控".to_string()
                        };
                        state.push_hud(&mut host);
                    }
                    TrayAction::SleepNow => {
                        host.sleep_all(&mut state, &worker_tx, &tray);
                    }
                    TrayAction::Exit => {
                        host.save_hud_position(&mut state.config);
                        let _ = state.config.save();
                        let _ = worker_tx.send(WorkerCmd::Shutdown);
                        host.sleep_all(&mut state, &worker_tx, &tray);
                        *control_flow = ControlFlow::Exit;
                    }
                },
                UserEvent::Hotkey(id) => {
                    if id == f7_id {
                        toggle_hud_or_sleep(elwt, &proxy, &mut host, &mut state, &worker_tx, &tray);
                    } else if id == f8_id {
                        state.monitoring = !state.monitoring;
                        let _ = worker_tx.send(WorkerCmd::SetMonitoring(state.monitoring));
                        state.status_message = if state.monitoring {
                            "已恢复自动监控".to_string()
                        } else {
                            "已暂停自动监控".to_string()
                        };
                        state.push_hud(&mut host);
                    } else if id == f9_id {
                        toggle_stratz_window(elwt, &proxy, &mut host, &mut state);
                    } else if id == f10_id {
                        let _ = open_calibration(elwt, &proxy, &mut host, &mut state);
                    } else if id == f11_id {
                        state.manual_hud_pinned = true;
                        state.hud_hidden = false;
                        host.ensure_hud(elwt, &state.config, &proxy);
                        let _ = worker_tx.send(WorkerCmd::ScanOnce);
                        state.status_message = "正在手动扫描屏幕...".to_string();
                        state.push_hud(&mut host);
                    }
                }
                UserEvent::GsiPhaseChanged {
                    phase,
                    in_live_match,
                } => {
                    state.gsi_active = true;
                    state.current_phase = phase;
                    state.in_live_match = in_live_match;
                    if phase != DraftPhase::NotDraft {
                        if phase == DraftPhase::Picking {
                            // A new draft starts with no confirmed local hero. Do not carry the
                            // previous match's identity into the next team's picks.
                            state.my_hero_id = None;
                            state.my_hero_locked = false;
                            state.my_player_slot = None;
                            state.my_player_slot = None;
                            state.detected_rad = [None; 5];
                            state.detected_dire = [None; 5];
                            state.detected_rad_roles = [None; 5];
                            state.detected_dire_roles = [None; 5];
                            state.detected_bans.clear();
                            state.manual_ban_added.clear();
                            state.manual_ban_removed.clear();
                            state.manual_ally_slots = [None; 5];
                            state.manual_ally_cleared = [false; 5];
                            state.manual_enemy_added.clear();
                            state.manual_enemy_removed.clear();
                            state.enemy_pinned.clear();
                            state.requested_lane_roles.clear();
                            state.last_sync_sig.clear();
                            state.pending_stratz_guides.clear();
                            state.last_auto_build_key.clear();
                            state.build_advice = None;
                            host.drop_d2pt();
                        }
                        state.hud_hidden = false;
                        host.ensure_hud(elwt, &state.config, &proxy);
                        // Keep the heavy STRATZ SPA dormant until it is explicitly requested or
                        // the first draft data needs syncing. The HUD and vision worker are enough
                        // to wake the app at the start of picking.
                        if phase == DraftPhase::Picking
                            && state.stratz_visible
                            && host.stratz.is_none()
                        {
                            host.ensure_stratz(elwt, &state.config, &proxy, state.stratz_visible);
                        }
                        if let Some(t) = &tray {
                            t.set_tooltip("R.O.S.H. 选人助手 — 选人阶段运行中");
                        }
                        state.status_message = "已进入选人阶段，自动唤醒助手...".to_string();
                        state.push_hud(&mut host);
                    } else {
                        maybe_auto_sleep(&mut host, &mut state, &worker_tx, &tray);
                        if host.hud.is_some() {
                            state.status_message =
                                "准备阶段 · STRATZ 已释放（开局后自动深度休眠）".to_string();
                            state.push_hud(&mut host);
                        }
                    }
                }
                UserEvent::GsiError(error) => {
                    state.gsi_active = false;
                    state.gsi_error = Some(error.clone());
                    state.status_message = format!("GSI 未连接 · {error}");
                    state.push_hud(&mut host);
                }
                UserEvent::LibraryUpdated {
                    heroes,
                    templates,
                    status,
                    db,
                } => {
                    if let Some(new_db) = db {
                        let existing_zh: Vec<(u32, String)> = state
                            .hero_db
                            .heroes
                            .iter()
                            .filter_map(|(id, h)| h.zh_name.clone().map(|z| (*id, z)))
                            .collect();
                        state.hero_db = new_db;
                        if !existing_zh.is_empty() {
                            state.hero_db.merge_zh_names(&existing_zh);
                        }
                        host.hud_heroes_sent = false;
                    }
                    state.status_message = if status.is_empty() {
                        format!("英雄 {} · 模板 {}", heroes, templates)
                    } else {
                        status
                    };
                    state.push_hud(&mut host);
                }
                UserEvent::ItemsUpdated(new_items) => {
                    state.item_db = Some(new_items);
                    state.recompute_matchup_tips();
                    state.push_hud(&mut host);
                }
                UserEvent::MatchupBuildsLoaded {
                    request_id,
                    hero_id,
                    position,
                    matches,
                    err,
                } => {
                    if let Some(adv) = &mut state.build_advice {
                        if adv.request_id == request_id
                            && adv.hero_id == hero_id
                            && adv.position == position
                        {
                            adv.loading_matches = false;
                            adv.real_matches = matches;
                            if let Some(e) = err {
                                state.status_message = e;
                            }
                        }
                    }
                    state.push_hud(&mut host);
                }
                UserEvent::D2ptIpc(body) => {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) {
                        let msg_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        if msg_type == "d2pt_report" {
                            let request_id = val
                                .get("request_id")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                            let mut trigger_vs_req: Option<serde_json::Value> = None;
                            let is_current = state
                                .build_advice
                                .as_ref()
                                .map(|adv| adv.request_id == request_id)
                                .unwrap_or(false);
                            if is_current {
                                if let Some(adv) = &mut state.build_advice {
                                adv.loading_d2pt = false;
                                if ok {
                                    if let Some(rep_val) = val.get("report") {
                                        if let Ok(rep) =
                                            serde_json::from_value::<D2ptBuildReport>(rep_val.clone())
                                        {
                                            adv.d2pt = Some(rep);
                                            adv.d2pt_error = None;
                                        }
                                    }
                                    if !adv.enemy_ids.is_empty() && adv.vs_stats.is_none() {
                                        let pos_enum = Position::from_pos_id(adv.position)
                                            .unwrap_or(Position::Mid);
                                        let lane_pos: &[u8] = match pos_enum {
                                            Position::Mid => &[2],
                                            Position::Safe | Position::HardSupport => &[3, 4],
                                            Position::Off | Position::SoftSupport => &[1, 5],
                                        };
                                        let mut enemies_json = Vec::new();
                                        for &eid in &adv.enemy_ids {
                                            let en_name = state
                                                .hero_db
                                                .heroes
                                                .get(&eid)
                                                .map(|h| h.localized_name.clone())
                                                .unwrap_or_default();
                                            if en_name.is_empty() {
                                                continue;
                                            }
                                            let epos = adv
                                                .enemy_positions
                                                .iter()
                                                .find(|(id, _)| *id == eid)
                                                .map(|(_, p)| *p)
                                                .unwrap_or(0);
                                            enemies_json.push(serde_json::json!({
                                                "id": eid,
                                                "name": en_name,
                                                "pos": epos,
                                                "is_lane": lane_pos.contains(&epos),
                                            }));
                                        }
                                        if !enemies_json.is_empty() {
                                            adv.loading_vs = true;
                                            trigger_vs_req = Some(serde_json::json!({
                                                "hero_id": adv.hero_id,
                                                "position": adv.position,
                                                "request_id": adv.request_id,
                                                "enemies": enemies_json,
                                            }));
                                        } else {
                                            adv.loading_vs = false;
                                        }
                                    } else {
                                        adv.loading_vs = false;
                                    }
                                } else {
                                    adv.loading_vs = false;
                                    adv.d2pt_error = val
                                        .get("message")
                                        .and_then(|v| v.as_str())
                                        .map(|s| s.to_string());
                                }
                                }
                                state.recompute_matchup_tips();
                                state.status_message = if ok {
                                "已加载常规出装，正在融合 D2PT 对抗实盘...".to_string()
                            } else {
                                "D2PT 未加载，已展示 OpenDota 真实对局参考".to_string()
                            };
                                if let Some(req) = trigger_vs_req {
                                if let Some(d) = &host.d2pt {
                                    let script = format!(
                                        "window.__d2ptBridge && window.__d2ptBridge.startVsScan({});",
                                        req
                                    );
                                    let _ = d.webview.evaluate_script(&script);
                                }
                                } else if !state.d2pt_visible {
                                    host.drop_d2pt();
                                }
                                state.push_hud(&mut host);
                            }
                        } else if msg_type == "d2pt_vs_stats" {
                            let request_id = val
                                .get("request_id")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                            let hid = val.get("hero_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                            let pos = val.get("position").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                            let mut next_stratz_url: Option<String> = None;
                            if let Some(adv) = &mut state.build_advice {
                                if adv.request_id == request_id
                                    && adv.hero_id == hid
                                    && adv.position == pos
                                {
                                    if ok {
                                        if let Ok(vs_rep) =
                                            serde_json::from_value::<D2ptVsStatsReport>(val.clone())
                                        {
                                            let mut sparse: Vec<(u32, bool, u8, u32)> = vs_rep
                                                .per_enemy
                                                .iter()
                                                .filter(|s| {
                                                    !s.is_pair && (s.matches < 5 || !s.wins_only)
                                                })
                                                .map(|s| (s.enemy_id, s.is_lane, s.enemy_pos, s.matches))
                                                .collect();
                                            sparse.sort_by(|a, b| {
                                                b.1.cmp(&a.1)
                                                    .then_with(|| a.2.cmp(&b.2))
                                                    .then_with(|| a.3.cmp(&b.3))
                                            });
                                            state.pending_stratz_guides.clear();
                                            for (eid, is_lane, epos, _) in sparse.into_iter().take(2) {
                                                state
                                                    .pending_stratz_guides
                                                    .push((hid, pos, eid, is_lane, epos));
                                            }
                                            adv.vs_stats = Some(vs_rep);
                                            if let Some((mh, mp, eid, _, _)) =
                                                state.pending_stratz_guides.first().copied()
                                            {
                                                next_stratz_url = Some(format!(
                                                    "https://stratz.com/heroes/{}/guides?positionId=POSITION_{}&againstHeroId={}&rosh_request_id={}",
                                                    mh, mp, eid, adv.request_id
                                                ));
                                                adv.loading_vs = true;
                                            } else {
                                                adv.loading_vs = false;
                                            }
                                        } else {
                                            adv.loading_vs = false;
                                        }
                                    } else {
                                        adv.loading_vs = false;
                                    }
                                }
                            }
                            state.recompute_matchup_tips();
                            state.status_message = if next_stratz_url.is_some() {
                                "已融合 D2PT 胜局，正在补充 STRATZ 超凡+胜局...".to_string()
                            } else if ok {
                                "本局最高胜率出装已就绪（含 D2PT 胜局对抗 · 已释放网页内存）"
                                    .to_string()
                            } else {
                                "本局最高胜率出装已就绪".to_string()
                            };
                            if let Some(url) = next_stratz_url {
                                if let Some(d) = &host.d2pt {
                                    let _ = d.webview.load_url(&url);
                                }
                            } else if !state.d2pt_visible {
                                host.drop_d2pt();
                            }
                            state.push_hud(&mut host);
                        } else if msg_type == "stratz_guide_stats" {
                            let request_id = val
                                .get("request_id")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                            let hid = val.get("hero_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                            let eid = val.get("enemy_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                            let matches =
                                val.get("matches").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                            let popped = if let Some(idx) = state
                                .pending_stratz_guides
                                .iter()
                                .position(|&(mh, _, peid, _, _)| mh == hid && peid == eid)
                            {
                                Some(state.pending_stratz_guides.remove(idx))
                            } else {
                                None
                            };
                            let mut next_url: Option<String> = None;
                            if let Some(adv) = &mut state.build_advice {
                                if adv.request_id == request_id && adv.hero_id == hid {
                                    if ok && matches > 0 {
                                        if let Ok(items) = serde_json::from_value::<Vec<D2ptVsItem>>(
                                            val.get("items")
                                                .cloned()
                                                .unwrap_or(serde_json::Value::Array(Vec::new())),
                                        ) {
                                            let (_, _, _, is_lane, epos) =
                                                popped.unwrap_or((hid, adv.position, eid, false, 0));
                                            let en_name = state
                                                .hero_db
                                                .heroes
                                                .get(&eid)
                                                .map(|h| h.localized_name.clone())
                                                .unwrap_or_default();
                                            let slice = D2ptVsEnemySlice {
                                                enemy_id: eid,
                                                enemy_name: en_name,
                                                is_lane,
                                                is_pair: false,
                                                wins_only: true,
                                                source: "stratz_divine".to_string(),
                                                enemy_pos: epos,
                                                matches,
                                                win_rate: Some(100.0),
                                                items,
                                            };
                                            let vs = adv
                                                .vs_stats
                                                .get_or_insert_with(D2ptVsStatsReport::default);
                                            builds::merge_stratz_guide_slice(vs, slice);
                                        }
                                    }
                                    if let Some((mh, mp, next_eid, _, _)) =
                                        state.pending_stratz_guides.first().copied()
                                    {
                                        if mh == adv.hero_id && mp == adv.position {
                                            next_url = Some(format!(
                                                "https://stratz.com/heroes/{}/guides?positionId=POSITION_{}&againstHeroId={}&rosh_request_id={}",
                                                mh, mp, next_eid, adv.request_id
                                            ));
                                        } else {
                                            state.pending_stratz_guides.clear();
                                            adv.loading_vs = false;
                                        }
                                    } else {
                                        adv.loading_vs = false;
                                    }
                                }
                            }
                            state.recompute_matchup_tips();
                            if let Some(url) = next_url {
                                if let Some(d) = &host.d2pt {
                                    let _ = d.webview.load_url(&url);
                                }
                            } else {
                                state.status_message =
                                    "本局最高胜率出装已就绪（D2PT + STRATZ 超凡+胜局 · 已释放网页内存）"
                                        .to_string();
                                if !state.d2pt_visible {
                                    host.drop_d2pt();
                                }
                                maybe_auto_sleep(&mut host, &mut state, &worker_tx, &tray);
                            }
                            state.push_hud(&mut host);
                        }
                    }
                }
                UserEvent::LaneRolesLoaded { hero_id, probs } => {
                    state.requested_lane_roles.remove(&hero_id);
                    state.hero_db.lane_probs.insert(hero_id, probs);
                    state.sync_stratz_if_changed(&host, false);
                    state.push_hud(&mut host);
                }
                UserEvent::LaneRoleFailed { hero_id, error } => {
                    state.requested_lane_roles.remove(&hero_id);
                    state.status_message = error;
                    state.push_hud(&mut host);
                }
                UserEvent::ScanResult(tick) => {
                    state.ocr_lang = tick.ocr_lang;
                    state.gsi_active = tick.gsi_active;
                    state.gsi_error = tick.gsi_error;
                    state.in_live_match = tick.gsi_in_live_match;
                    state.current_phase = tick.draft_phase;
                    if tick.grid_layout_name.is_some() {
                        state.grid_layout_name = tick.grid_layout_name;
                    }
                    if tick.draft_phase == DraftPhase::NotDraft && !tick.manual_scan {
                        let picked_count = state
                            .effective_ally_slots()
                            .iter()
                            .filter(|x| x.is_some())
                            .count()
                            + state.effective_enemy_heroes().len();
                        if picked_count == 0 {
                            state.status_message = if let Some(err) = &state.gsi_error {
                                format!("GSI 未连接 · {}", err)
                            } else if tick.gsi_active {
                                "GSI 已连接 · 待机中（进入选人自动激活）".to_string()
                            } else {
                                "待机中（进入 Dota 2 选人界面自动激活）".to_string()
                            };
                        }
                        maybe_auto_sleep(&mut host, &mut state, &worker_tx, &tray);
                        state.push_hud(&mut host);
                    } else {
                        state.hud_hidden = false;
                        host.ensure_hud(elwt, &state.config, &proxy);
                        if let Some(t) = &tray {
                            t.set_tooltip("R.O.S.H. 选人助手 — 选人阶段运行中");
                        }
                        if tick.auto_reset {
                            state.manual_ally_slots = [None; 5];
                            state.manual_ally_cleared = [false; 5];
                            state.manual_enemy_added.clear();
                            state.manual_enemy_removed.clear();
                            state.enemy_pinned.clear();
                            state.detected_bans.clear();
                            state.manual_ban_added.clear();
                            state.manual_ban_removed.clear();
                            state.last_sync_sig.clear();
                            state.build_advice = None;
                            state.last_auto_build_key.clear();
                            state.my_hero_id = None;
                            state.my_hero_locked = false;
                            state.d2pt_visible = false;
                            host.drop_d2pt();
                            state.status_message = "检测到新一局选人，已自动重置阵容".to_string();
                        }
                        state.detected_bans = tick.banned_heroes;
                        if let Some(mh) = tick.my_hero_id {
                            if !state.my_hero_locked {
                                state.my_hero_id = Some(mh);
                                if state.config.side_pref == SidePref::Auto {
                                    if tick.radiant_heroes.contains(&Some(mh)) {
                                        state.ally_side = Side::Radiant;
                                    } else if tick.dire_heroes.contains(&Some(mh)) {
                                        state.ally_side = Side::Dire;
                                    }
                                }
                            }
                        }
                        state.detected_rad = tick.radiant_heroes;
                        state.detected_dire = tick.dire_heroes;
                        state.detected_rad_roles = tick.radiant_roles;
                        state.detected_dire_roles = tick.dire_roles;
                        if tick.my_slot.is_some() {
                            state.my_player_slot = tick.my_slot;
                        }
                        for (k, img) in tick.slot_crops {
                            state.last_slot_crops.insert(k, img);
                        }
                        if state.config.side_pref == SidePref::Auto {
                            if let Some(gs) = tick.gsi_side {
                                state.ally_side = gs;
                            } else if tick.rad_role_hits > tick.dire_role_hits
                                && tick.rad_role_hits >= 1
                            {
                                state.ally_side = Side::Radiant;
                            } else if tick.dire_role_hits > tick.rad_role_hits
                                && tick.dire_role_hits >= 1
                            {
                                state.ally_side = Side::Dire;
                            }
                        }

                        let ally_cnt = state
                            .effective_ally_slots()
                            .iter()
                            .filter(|x| x.is_some())
                            .count();
                        let enemy_cnt = state.effective_enemy_heroes().len();
                        let ban_count = state.effective_banned_heroes().len();
                        let all_ten = ally_cnt == 5 && enemy_cnt == 5;
                        let needs_hidden_stratz = state.config.auto_sync_stratz
                            && (ally_cnt > 0 || enemy_cnt > 0 || ban_count > 0);
                        if !all_ten
                            && (tick.draft_phase == DraftPhase::Picking || tick.manual_scan)
                            && (state.stratz_visible || needs_hidden_stratz)
                            && host.stratz.is_none()
                        {
                            host.ensure_stratz(elwt, &state.config, &proxy, state.stratz_visible);
                        }

                        state.request_missing_lane_roles(&worker_tx);
                        state.sync_stratz_if_changed(&host, tick.force);
                        state.trigger_builds_if_ready(elwt, &proxy, &mut host, &worker_tx, None);

                        let picked_count = ally_cnt + enemy_cnt;
                        if all_ten && state.my_hero_id.is_none() {
                            state.status_message =
                                "10人已选齐，但未识别你的英雄，请填写我的ID或点击我方英雄选择“设为我”"
                                    .to_string();
                        } else if picked_count > 0 || ban_count > 0 {
                            let phase_tag = if tick.draft_phase == DraftPhase::Strategy {
                                "决策锁定"
                            } else if tick.gsi_active {
                                "GSI+同步超凡"
                            } else {
                                "同步超凡"
                            };
                            state.status_message = if ban_count > 0 {
                                format!(
                                    "已选 {}/10 · 已禁 {} · {}",
                                    picked_count, ban_count, phase_tag
                                )
                            } else {
                                format!("已识别 {}/10 名英雄 · {}", picked_count, phase_tag)
                            };
                        } else if tick.manual_scan {
                            state.status_message =
                                "未检测到已选英雄（选人界面可按 F10 校准框选）".to_string();
                        }
                        state.push_hud(&mut host);
                    }
                }
                UserEvent::StratzIpc(body) => {
                    handle_stratz_ipc(body, elwt, &proxy, &mut state, &mut host);
                }
                UserEvent::HudIpc(body) => {
                    let should_exit = handle_hud_ipc(
                        body,
                        elwt,
                        &proxy,
                        &mut state,
                        &mut host,
                        &worker_tx,
                        &tray,
                    );
                    if should_exit {
                        let _ = worker_tx.send(WorkerCmd::Shutdown);
                        host.sleep_all(&mut state, &worker_tx, &tray);
                        *control_flow = ControlFlow::Exit;
                    }
                }
                UserEvent::CalIpc(body) => {
                    handle_cal_ipc(body, &mut state, &mut host, &worker_tx, &tray);
                }
            },
            _ => {}
        }
    });
}

fn open_calibration(
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    host: &mut WebViewHost,
    state: &mut AppState,
) -> Result<(), String> {
    let had_hud = host
        .hud
        .as_ref()
        .map(|h| h.window.is_visible())
        .unwrap_or(false);
    if let Some(h) = &host.hud {
        h.window.set_visible(false);
    }
    thread::sleep(Duration::from_millis(80));
    let snap = capture::capture_primary_full()?;
    state.cal_snapshot = Some(snap);
    if had_hud {
        if let Some(h) = &host.hud {
            h.window.set_visible(true);
        }
    }
    host.ensure_cal(elwt, proxy);
    if let Some(c) = &host.cal {
        push_calibration_state(
            &c.webview,
            &state.config,
            state.cal_snapshot.as_ref(),
            None,
            Some("已截取当前主屏幕；也可点击“打开截图文件”加载历史选人截图进行离线校准。"),
        );
    }
    Ok(())
}

fn apply_auth_state(
    val: &serde_json::Value,
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    state: &mut AppState,
    host: &mut WebViewHost,
) {
    let prev = state.stratz_logged_in;
    if let Some(li) = val.get("loggedIn").and_then(|v| v.as_bool()) {
        state.stratz_logged_in = Some(li);
    }
    if let Some(nv) = val.get("needsVerify").and_then(|v| v.as_bool()) {
        state.stratz_needs_verify = nv;
    }
    let mut fetch_err = false;
    if let Some(fe) = val.get("fetchError").and_then(|v| v.as_bool()) {
        fetch_err = fe;
    }
    if state.stratz_logged_in == Some(true) && !state.stratz_needs_verify && prev != Some(true) {
        state.status_message = "STRATZ 登录成功！会话已保存，可按 F9 收起窗口".to_string();
    } else if (state.stratz_logged_in == Some(false) || state.stratz_needs_verify)
        && !state.auto_prompted_login
    {
        state.auto_prompted_login = true;
        state.stratz_visible = true;
        host.ensure_stratz(elwt, &state.config, proxy, true);
        state.status_message = if fetch_err {
            "STRATZ 接口需验证：请点「验证接口」在可见窗口完成后点「刷新 Rosh」".to_string()
        } else if state.stratz_needs_verify {
            "请在 STRATZ 窗口完成验证与登录（状态将持久保存）".to_string()
        } else {
            "请先在 STRATZ 窗口完成登录（登录状态将永久保存）".to_string()
        };
    } else if fetch_err {
        state.status_message =
            "STRATZ 接口被验证拦截：点「验证接口」完成后点「刷新 Rosh」".to_string();
    }
}

fn handle_stratz_ipc(
    body: String,
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    state: &mut AppState,
    host: &mut WebViewHost,
) {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) else {
        return;
    };
    let msg_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match msg_type {
        "stratz_auth" => {
            apply_auth_state(&val, elwt, proxy, state, host);
            state.push_hud(host);
        }
        "stratz_status" => {
            if let Some(m) = val.get("message").and_then(|v| v.as_str()) {
                state.status_message = m.to_string();
                state.push_hud(host);
            }
        }
        "stratz_state" => {
            let request_id = val.get("requestId").and_then(|v| v.as_u64()).unwrap_or(0);
            if request_id != 0 && request_id != state.active_stratz_request_id {
                return;
            }
            apply_auth_state(&val, elwt, proxy, state, host);
            let ready = val.get("ready").and_then(|v| v.as_bool()).unwrap_or(false);
            let was_ready = state.stratz_ready;
            state.stratz_ready = ready;
            if let Some(b) = val.get("bracket").and_then(|v| v.as_str()) {
                state.stratz_bracket = b.to_string();
            }
            if !ready {
                state.push_hud(host);
                return;
            }

            state.radiant_score = val
                .get("radiantScore")
                .and_then(|v| v.as_f64())
                .map(|x| x as f32);
            state.dire_score = val
                .get("direScore")
                .and_then(|v| v.as_f64())
                .map(|x| x as f32);

            if let Some(rad_recs) = val.pointer("/radiant/recs").and_then(|v| v.as_array()) {
                for i in 0..5.min(rad_recs.len()) {
                    if let Ok(list) = serde_json::from_value::<Vec<RecHero>>(rad_recs[i].clone()) {
                        state.stratz_rad_recs[i] = list;
                    }
                }
            }
            if let Some(dire_recs) = val.pointer("/dire/recs").and_then(|v| v.as_array()) {
                for i in 0..5.min(dire_recs.len()) {
                    if let Ok(list) = serde_json::from_value::<Vec<RecHero>>(dire_recs[i].clone()) {
                        state.stratz_dire_recs[i] = list;
                    }
                }
            }

            if let Some(qual_obj) = val.get("qualification").and_then(|v| v.as_object()) {
                for (k, arr) in qual_obj {
                    if let (Ok(hid), Some(a)) = (k.parse::<u32>(), arr.as_array()) {
                        if a.len() == 5 {
                            let flags = [
                                a[0].as_bool().unwrap_or(false),
                                a[1].as_bool().unwrap_or(false),
                                a[2].as_bool().unwrap_or(false),
                                a[3].as_bool().unwrap_or(false),
                                a[4].as_bool().unwrap_or(false),
                            ];
                            state.stratz_qual.insert(hid, flags);
                        }
                    }
                }
            }

            if let Some(names_arr) = val.get("heroNames").and_then(|v| v.as_array()) {
                let mut pairs = Vec::new();
                for item in names_arr {
                    if let Some(a) = item.as_array() {
                        if a.len() >= 2 {
                            if let (Some(hid), Some(nm)) = (a[0].as_u64(), a[1].as_str()) {
                                if nm.chars().any(|c| c > '\u{2E80}') {
                                    pairs.push((hid as u32, nm.to_string()));
                                }
                            }
                        }
                    }
                }
                if !pairs.is_empty() && state.hero_db.merge_zh_names(&pairs) {
                    host.hud_heroes_sent = false;
                }
            }

            if !was_ready {
                state.status_message = format!("STRATZ 已就绪 · {} 段位", state.stratz_bracket);
            }
            if state.stratz_bracket != state.config.bracket_id {
                state.last_sync_sig.clear();
                if let Some(s) = &host.stratz {
                    let script = format!(
                        "window.__roshBridge && window.__roshBridge.ensureBracket({});",
                        serde_json::json!(state.config.bracket_id)
                    );
                    let _ = s.webview.evaluate_script(&script);
                }
            } else {
                state.sync_stratz_if_changed(host, false);
            }
            state.push_hud(host);
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_hud_ipc(
    body: String,
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    state: &mut AppState,
    host: &mut WebViewHost,
    worker_tx: &Sender<WorkerCmd>,
    tray: &Option<TrayHandle>,
) -> bool {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) else {
        return false;
    };
    let msg_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match msg_type {
        "hud_ready" => {
            host.hud_heroes_sent = false;
            host.last_hud_json.clear();
            state.push_hud(host);
        }
        "drag_hud" => {
            if let Some(h) = &host.hud {
                let _ = h.window.drag_window();
            }
        }
        "minimize_hud" => {
            state.manual_hud_pinned = false;
            if state.current_phase == DraftPhase::NotDraft
                && !state.stratz_visible
                && !state.d2pt_visible
                && host.cal.is_none()
            {
                host.sleep_all(state, worker_tx, tray);
            } else if let Some(h) = &host.hud {
                h.window.set_minimized(true);
                state.hud_hidden = true;
            }
        }
        "exit_app" => {
            host.save_hud_position(&mut state.config);
            let _ = state.config.save();
            return true;
        }
        "toggle_monitoring" => {
            state.monitoring = !state.monitoring;
            let _ = worker_tx.send(WorkerCmd::SetMonitoring(state.monitoring));
            state.status_message = if state.monitoring {
                "已恢复自动识别".to_string()
            } else {
                "已暂停自动识别".to_string()
            };
            state.push_hud(host);
        }
        "toggle_stratz_window" => {
            toggle_stratz_window(elwt, proxy, host, state);
        }
        "open_calibration" => {
            if let Err(e) = open_calibration(elwt, proxy, host, state) {
                state.status_message = e;
                state.push_hud(host);
            }
        }
        "scan_now" => {
            let _ = worker_tx.send(WorkerCmd::ScanOnce);
            state.status_message = "已触发立即扫描".to_string();
            state.push_hud(host);
        }
        "open_stratz_login" => {
            state.stratz_visible = true;
            host.ensure_stratz(elwt, &state.config, proxy, true);
            state.push_hud(host);
        }
        "open_stratz_api_verify" => {
            state.stratz_visible = true;
            host.ensure_stratz(elwt, &state.config, proxy, true);
            if let Some(s) = &host.stratz {
                let _ = s.webview.load_url("https://api.stratz.com/graphql");
            }
            state.status_message = "请在可见窗口完成验证，完成后点「刷新 Rosh」".to_string();
            state.push_hud(host);
        }
        "reload_stratz_rosh" => {
            let url = state.config.stratz_url();
            state.stratz_needs_verify = false;
            state.stratz_visible = true;
            let created = host.ensure_stratz(elwt, &state.config, proxy, true);
            if !created {
                if let Some(s) = &host.stratz {
                    let _ = s.webview.load_url(&url);
                }
            }
            state.status_message = "正在刷新 STRATZ 超凡段位分析页...".to_string();
            state.push_hud(host);
        }
        "maximize_stratz_window" => {
            state.stratz_visible = true;
            host.ensure_stratz(elwt, &state.config, proxy, true);
            if let Some(s) = &host.stratz {
                s.window.set_maximized(!s.window.is_maximized());
                s.window.set_focus();
            }
            state.push_hud(host);
        }
        "set_player_name" => {
            let name = val
                .get("player_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if name != state.config.player_name {
                state.config.player_name = name.clone();
                let _ = state.config.save();
                let _ = worker_tx.send(WorkerCmd::UpdateConfig(state.config.clone()));
                let _ = worker_tx.send(WorkerCmd::ResetSelfHero);
                state.my_hero_id = None;
                state.my_hero_locked = false;
                state.my_player_slot = None;
                state.build_advice = None;
                state.last_auto_build_key.clear();
                state.status_message = if name.is_empty() {
                    "已清空玩家ID，等待手动设为我".to_string()
                } else {
                    format!("已保存玩家ID：{}，下一次扫描会按顶部名字识别你", name)
                };
            }
            state.push_hud(host);
        }
        "set_my_hero" => {
            let hid = val.get("hero_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if hid > 0 {
                state.my_hero_id = Some(hid);
                state.my_hero_locked = true;
                state.last_auto_build_key.clear();
                state.trigger_builds_if_ready(elwt, proxy, host, worker_tx, None);
                state.status_message =
                    format!("已将 {} 设为当前使用英雄", state.hero_db.hero_name(hid));
                state.push_hud(host);
            }
        }
        "request_builds" => {
            let pos = val
                .get("position")
                .and_then(|v| v.as_u64())
                .and_then(|v| Position::from_pos_id(v as u8));
            state.trigger_builds_if_ready(elwt, proxy, host, worker_tx, pos);
            state.push_hud(host);
        }
        "open_d2pt_window" => {
            state.pending_stratz_guides.clear();
            state.d2pt_visible = true;
            let url = state
                .build_advice
                .as_ref()
                .map(|a| a.d2pt_url.clone())
                .unwrap_or_default();
            host.ensure_d2pt(elwt, proxy, &url, true);
        }
        "open_stratz_counter_guide" => {
            let hid = val.get("hero_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let pos = val.get("position").and_then(|v| v.as_u64()).unwrap_or(2) as u8;
            let eid = val.get("enemy_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if hid > 0 {
                let request_id = state
                    .build_advice
                    .as_ref()
                    .filter(|a| a.hero_id == hid && a.position == pos)
                    .map(|a| a.request_id)
                    .unwrap_or(0);
                let url = if eid > 0 {
                    format!(
                        "https://stratz.com/heroes/{}/guides?positionId=POSITION_{}&againstHeroId={}&rosh_request_id={}",
                        hid, pos, eid, request_id
                    )
                } else {
                    format!(
                        "https://stratz.com/heroes/{}/guides?positionId=POSITION_{}&rosh_request_id={}",
                        hid, pos, request_id
                    )
                };
                state.d2pt_visible = true;
                host.ensure_d2pt(elwt, proxy, &url, true);
                state.push_hud(host);
            }
        }
        "reset_draft" => {
            state.reset_draft(worker_tx, host);
            state.push_hud(host);
        }
        "refresh_library" => {
            state.status_message = "正在从 OpenDota 更新英雄库与头像...".to_string();
            state.push_hud(host);
            let _ = worker_tx.send(WorkerCmd::RefreshLibrary(false));
        }
        "set_side_pref" => {
            let s = val.get("side").and_then(|v| v.as_str()).unwrap_or("auto");
            state.config.side_pref = match s {
                "radiant" => {
                    state.ally_side = Side::Radiant;
                    SidePref::Radiant
                }
                "dire" => {
                    state.ally_side = Side::Dire;
                    SidePref::Dire
                }
                _ => SidePref::Auto,
            };
            let _ = state.config.save();
            state.sync_stratz_if_changed(host, false);
            state.push_hud(host);
        }
        "set_only_qualified" => {
            let v = val.get("value").and_then(|x| x.as_bool()).unwrap_or(true);
            state.config.only_qualified = v;
            let _ = state.config.save();
            state.push_hud(host);
        }
        "toggle_favorite" => {
            if let Some(hid) = val
                .get("hero_id")
                .and_then(|x| x.as_u64())
                .map(|x| x as u32)
            {
                if let Some(pos) = state.config.favorite_heroes.iter().position(|&x| x == hid) {
                    state.config.favorite_heroes.remove(pos);
                } else {
                    state.config.favorite_heroes.push(hid);
                }
                let _ = state.config.save();
                state.push_hud(host);
            }
        }
        "add_manual_ban" => {
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if hid > 0 {
                state.manual_ban_removed.remove(&hid);
                if !state.manual_ban_added.contains(&hid) {
                    state.manual_ban_added.push(hid);
                }
                state.status_message = format!("已加入禁用列表：{}", state.hero_db.hero_name(hid));
                state.sync_stratz_if_changed(host, false);
                state.push_hud(host);
            }
        }
        "remove_ban" => {
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if hid > 0 {
                state.manual_ban_added.retain(|&x| x != hid);
                state.manual_ban_removed.insert(hid);
                state.status_message = format!("已移出禁用列表：{}", state.hero_db.hero_name(hid));
                state.sync_stratz_if_changed(host, false);
                state.push_hud(host);
            }
        }
        "set_manual_hero" => {
            let side = val.get("side").and_then(|x| x.as_str()).unwrap_or("ally");
            let pos = val.get("position").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if let (Some(p), true) = (Position::from_pos_id(pos), hid > 0) {
                if side == "ally" {
                    // Remove duplicate if already placed in another ally slot
                    for i in 0..5 {
                        if state.manual_ally_slots[i] == Some(hid) {
                            state.manual_ally_slots[i] = None;
                        }
                    }
                    state.manual_ally_cleared[p.index()] = false;
                    state.manual_ally_slots[p.index()] = Some(hid);
                } else {
                    // Enemy manual edit: replace old hero occupying this slot if provided, then pin.
                    let replace_id = val
                        .get("replace_hero_id")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0) as u32;
                    if replace_id > 0 && replace_id != hid {
                        state.manual_enemy_removed.insert(replace_id);
                        state.manual_enemy_added.retain(|&x| x != replace_id);
                        state.enemy_pinned.remove(&replace_id);
                    }
                    state.manual_enemy_removed.remove(&hid);
                    if !state.manual_enemy_added.contains(&hid) {
                        state.manual_enemy_added.push(hid);
                    }
                    state.enemy_pinned.retain(|_, v| *v != p);
                    state.enemy_pinned.insert(hid, p);
                    state.request_missing_lane_roles(worker_tx);
                }
                state.status_message = format!(
                    "已手动设置{}{}为 {}",
                    if side == "ally" { "我方" } else { "敌方" },
                    p.label_zh(),
                    state.hero_db.hero_name(hid)
                );
                state.sync_stratz_if_changed(host, false);
                state.trigger_builds_if_ready(elwt, proxy, host, worker_tx, None);
                state.push_hud(host);
            }
        }
        "clear_manual_slot" => {
            let side = val.get("side").and_then(|x| x.as_str()).unwrap_or("ally");
            let pos = val.get("position").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
            if let Some(p) = Position::from_pos_id(pos) {
                if side == "ally" {
                    state.manual_ally_slots[p.index()] = None;
                    state.manual_ally_cleared[p.index()] = true;
                } else {
                    let current = state.solve_enemy_slots();
                    if let Some(assigned) = &current[p.index()] {
                        let hid = assigned.hero_id;
                        state.manual_enemy_removed.insert(hid);
                        state.manual_enemy_added.retain(|&x| x != hid);
                        state.enemy_pinned.remove(&hid);
                    }
                }
                state.sync_stratz_if_changed(host, false);
                state.push_hud(host);
            }
        }
        "pin_enemy_position" => {
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let pos = val.get("position").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
            if let (Some(p), true) = (Position::from_pos_id(pos), hid > 0) {
                state.enemy_pinned.retain(|_, v| *v != p);
                state.enemy_pinned.insert(hid, p);
                state.status_message = format!(
                    "已锁定敌方 {} 在{}",
                    state.hero_db.hero_name(hid),
                    p.label_zh()
                );
                state.sync_stratz_if_changed(host, false);
                state.push_hud(host);
            }
        }
        "unpin_enemy_position" => {
            if let Some(hid) = val
                .get("hero_id")
                .and_then(|x| x.as_u64())
                .map(|x| x as u32)
            {
                state.enemy_pinned.remove(&hid);
                state.status_message =
                    format!("已取消 {} 锁定，恢复自动推断", state.hero_db.hero_name(hid));
                state.sync_stratz_if_changed(host, false);
                state.push_hud(host);
            }
        }
        "swap_enemy_positions" => {
            let ha = val.get("hero_a").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let hb = val.get("hero_b").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let assigned = state.solve_enemy_slots();
            let pa = assigned
                .iter()
                .flatten()
                .find(|a| a.hero_id == ha)
                .and_then(|a| Position::from_pos_id(a.position));
            let pb = assigned
                .iter()
                .flatten()
                .find(|a| a.hero_id == hb)
                .and_then(|a| Position::from_pos_id(a.position));
            if let (Some(pos_a), Some(pos_b)) = (pa, pb) {
                state.enemy_pinned.insert(ha, pos_b);
                state.enemy_pinned.insert(hb, pos_a);
                state.status_message = format!(
                    "已互换 {} ↔ {}",
                    state.hero_db.hero_name(ha),
                    state.hero_db.hero_name(hb)
                );
                state.sync_stratz_if_changed(host, false);
                state.push_hud(host);
            }
        }
        "remember_custom_template" => {
            let side = val.get("side").and_then(|x| x.as_str()).unwrap_or("ally");
            let pos = val.get("position").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let target_side = if side == "ally" {
                state.ally_side
            } else {
                state.ally_side.opposite()
            };
            let prefix = if target_side == Side::Radiant {
                "rad"
            } else {
                "dire"
            };
            // Find which raw capture slot currently holds this hero_id (fallback to pos-1)
            let det = if target_side == Side::Radiant {
                &state.detected_rad
            } else {
                &state.detected_dire
            };
            let slot_idx = det
                .iter()
                .position(|x| *x == Some(hid))
                .unwrap_or((pos.saturating_sub(1) as usize).min(4));
            let key = format!("{}_{}", prefix, slot_idx);
            if let Some(crop) = state.last_slot_crops.get(&key) {
                match HeroDb::save_custom_template(hid, crop) {
                    Ok(_) => {
                        let _ = worker_tx.send(WorkerCmd::ReloadMatcher);
                        state.status_message =
                            format!("已记住 {} 当前饰品头像", state.hero_db.hero_name(hid));
                    }
                    Err(e) => state.status_message = e,
                }
            } else {
                state.status_message = "暂无该格最新截图，请先按 F11 扫描一次".to_string();
            }
            state.push_hud(host);
        }
        _ => {}
    }
    false
}

fn handle_cal_ipc(
    body: String,
    state: &mut AppState,
    host: &mut WebViewHost,
    worker_tx: &Sender<WorkerCmd>,
    tray: &Option<TrayHandle>,
) {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) else {
        return;
    };
    let msg_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match msg_type {
        "cal_ready" => {
            if let Some(c) = &host.cal {
                push_calibration_state(
                    &c.webview,
                    &state.config,
                    state.cal_snapshot.as_ref(),
                    None,
                    None,
                );
            }
        }
        "cal_close" => {
            host.drop_cal(state);
            maybe_auto_sleep(host, state, worker_tx, tray);
        }
        "cal_reset_default" => {
            state.config.reset_rois_to_default();
            if let Some(c) = &host.cal {
                push_calibration_state(
                    &c.webview,
                    &state.config,
                    state.cal_snapshot.as_ref(),
                    None,
                    Some("已恢复 16:9 默认预设框，确认后请点“保存并生效”。"),
                );
            }
        }
        "cal_recapture" => {
            let had_hud = host
                .hud
                .as_ref()
                .map(|h| h.window.is_visible())
                .unwrap_or(false);
            if let Some(c) = &host.cal {
                c.window.set_visible(false);
            }
            if let Some(h) = &host.hud {
                h.window.set_visible(false);
            }
            thread::sleep(Duration::from_millis(120));
            if let Ok(snap) = capture::capture_primary_full() {
                state.cal_snapshot = Some(snap);
            }
            if had_hud {
                if let Some(h) = &host.hud {
                    h.window.set_visible(true);
                }
            }
            if let Some(c) = &host.cal {
                c.window.set_visible(true);
                c.window.set_focus();
                push_calibration_state(
                    &c.webview,
                    &state.config,
                    state.cal_snapshot.as_ref(),
                    None,
                    Some("已重新截取主屏幕"),
                );
            }
        }
        "cal_open_file" => {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("图片", &["png", "jpg", "jpeg", "bmp", "webp"])
                .pick_file()
            {
                match capture::load_image_file(&path) {
                    Ok(img) => {
                        state.cal_snapshot = Some(img);
                        if let Some(c) = &host.cal {
                            push_calibration_state(
                                &c.webview,
                                &state.config,
                                state.cal_snapshot.as_ref(),
                                None,
                                Some("已加载截图文件，可拖动框选并点击“测试识别”验证！"),
                            );
                        }
                    }
                    Err(e) => {
                        if let Some(c) = &host.cal {
                            push_calibration_state(&c.webview, &state.config, None, None, Some(&e));
                        }
                    }
                }
            }
        }
        "cal_test" => {
            apply_rois_from_json(&val, &mut state.config);
            if let Some(img) = &state.cal_snapshot {
                let matcher = PortraitMatcher::load_all();
                let ocr = RoleOcr::new();
                let mut rad_h = Vec::with_capacity(5);
                let mut dire_h = Vec::with_capacity(5);
                for i in 0..5 {
                    let c = capture::crop_norm(img, state.config.radiant_portraits[i]);
                    rad_h.push(format_match(
                        &matcher.match_slot(
                            &c,
                            state.config.inner_crop_ratio,
                            state.config.match_threshold,
                            state.config.match_margin,
                        ),
                        &state.hero_db,
                    ));
                    let c2 = capture::crop_norm(img, state.config.dire_portraits[i]);
                    dire_h.push(format_match(
                        &matcher.match_slot(
                            &c2,
                            state.config.inner_crop_ratio,
                            state.config.match_threshold,
                            state.config.match_margin,
                        ),
                        &state.hero_db,
                    ));
                }
                let rad_rc: [RgbaImage; 5] =
                    std::array::from_fn(|i| capture::crop_norm(img, state.config.radiant_roles[i]));
                let dire_rc: [RgbaImage; 5] =
                    std::array::from_fn(|i| capture::crop_norm(img, state.config.dire_roles[i]));
                let (rr, r_hits, rt) = ocr.read_team_roles(&rad_rc);
                let (dr, d_hits, dt) = ocr.read_team_roles(&dire_rc);
                let rad_r: Vec<String> = (0..5)
                    .map(|i| {
                        rr[i]
                            .map(|p| p.label_zh().to_string())
                            .unwrap_or_else(|| rt[i].clone())
                    })
                    .collect();
                let dire_r: Vec<String> = (0..5)
                    .map(|i| {
                        dr[i]
                            .map(|p| p.label_zh().to_string())
                            .unwrap_or_else(|| dt[i].clone())
                    })
                    .collect();
                let res = serde_json::json!({
                    "radiant_heroes": rad_h,
                    "dire_heroes": dire_h,
                    "radiant_roles": rad_r,
                    "dire_roles": dire_r,
                });
                let hint = format!(
                    "测试完成 · 天辉识别到 {} 个位置文字 / 夜魇 {} 个（OCR: {}）",
                    r_hits, d_hits, ocr.lang_tag
                );
                if let Some(c) = &host.cal {
                    push_calibration_state(&c.webview, &state.config, None, Some(res), Some(&hint));
                }
            }
        }
        "cal_save" => {
            apply_rois_from_json(&val, &mut state.config);
            let _ = state.config.save();
            let _ = worker_tx.send(WorkerCmd::UpdateConfig(state.config.clone()));
            let _ = worker_tx.send(WorkerCmd::ResetDebouncer);
            state.status_message = "校准框选已保存并生效".to_string();
            host.drop_cal(state);
            state.push_hud(host);
            maybe_auto_sleep(host, state, worker_tx, tray);
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn save_draft_debug_snapshot(
    strip: &RgbaImage,
    grid_img: Option<&RgbaImage>,
    phase: DraftPhase,
    center_raw: &str,
    my_hero: Option<u32>,
    bans: &[u32],
    grid_layout: Option<&str>,
    outcomes: &[MatchOutcome],
    rad_raw_roles: &[String; 5],
    dire_raw_roles: &[String; 5],
    zh_heroes: &[(u32, String)],
) {
    let dir = AppConfig::app_data_dir().join("debug");
    let _ = std::fs::create_dir_all(&dir);
    let _ = strip.save(dir.join("last_draft_topbar.png"));
    if let Some(g) = grid_img {
        let _ = g.save(dir.join("last_picking_grid.png"));
    }

    let name_of = |id: u32| -> String {
        zh_heroes
            .iter()
            .find(|(hid, _)| *hid == id)
            .map(|(_, n)| n.clone())
            .unwrap_or_else(|| format!("#{}", id))
    };

    let mut lines = String::new();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let ban_names: Vec<String> = bans.iter().map(|&id| name_of(id)).collect();
    lines.push_str(&format!(
        "=== ts={} phase={:?} center={:?} my_hero={:?} grid={:?} bans=[{}] strip={}x{} ===\n",
        ts,
        phase,
        center_raw,
        my_hero.map(name_of),
        grid_layout,
        ban_names.join(","),
        strip.width(),
        strip.height()
    ));
    for (idx, out) in outcomes.iter().enumerate() {
        let side = if idx < 5 { "RAD" } else { "DIRE" };
        let slot = idx % 5;
        let desc = match out {
            MatchOutcome::Empty => "EMPTY".to_string(),
            MatchOutcome::Hovered {
                best_score,
                best_id,
            } => format!(
                "HOVER({} {:.3})",
                best_id.map(name_of).unwrap_or_default(),
                best_score
            ),
            MatchOutcome::Unknown {
                best_score,
                best_id,
            } => format!(
                "UNKNOWN({} {:.3})",
                best_id.map(name_of).unwrap_or_default(),
                best_score
            ),
            MatchOutcome::Matched {
                hero_id,
                score,
                margin,
                top,
            } => {
                let sec = top
                    .get(1)
                    .map(|c| format!("{} {:.3}", name_of(c.hero_id), c.score))
                    .unwrap_or_default();
                format!(
                    "MATCH({} {:.3} Δ{:.3} | 2nd: {})",
                    name_of(*hero_id),
                    score,
                    margin,
                    sec
                )
            }
        };
        let role_raw = if idx < 5 {
            &rad_raw_roles[slot]
        } else {
            &dire_raw_roles[slot]
        };
        lines.push_str(&format!(
            "  {}[{}]: {} | role_raw={:?}\n",
            side, slot, desc, role_raw
        ));
    }

    let log_path = dir.join("draft_log.txt");
    let existing = std::fs::read_to_string(&log_path).unwrap_or_default();
    if existing.len() > 200_000 {
        let _ = storage::atomic_write(&log_path, lines.as_bytes());
    } else {
        let combined = format!("{}{}", existing, lines);
        let _ = storage::atomic_write(&log_path, combined.as_bytes());
    }
}

fn format_match(outcome: &MatchOutcome, db: &HeroDb) -> String {
    match outcome {
        MatchOutcome::Empty => "空".to_string(),
        MatchOutcome::Hovered {
            best_score,
            best_id,
        } => {
            if let Some(id) = best_id {
                format!("预选?{} {:.2}", db.hero_name(*id), best_score)
            } else {
                format!("预选 {:.2}", best_score)
            }
        }
        MatchOutcome::Unknown {
            best_score,
            best_id,
        } => {
            if let Some(id) = best_id {
                format!("?{} {:.2}", db.hero_name(*id), best_score)
            } else {
                format!("未知 {:.2}", best_score)
            }
        }
        MatchOutcome::Matched {
            hero_id,
            score,
            margin,
            top,
        } => {
            let runner_up = top
                .get(1)
                .map(|c| format!(" / 次:{:.2}", c.score))
                .unwrap_or_default();
            format!(
                "{} {:.2} (Δ{:.2}{})",
                db.hero_name(*hero_id),
                score,
                margin,
                runner_up
            )
        }
    }
}

fn apply_rois_from_json(val: &serde_json::Value, cfg: &mut AppConfig) {
    let Some(rois) = val.get("rois") else { return };
    if let Some(r) = rois
        .get("radiant_portraits")
        .and_then(|v| serde_json::from_value::<[NormRect; 5]>(v.clone()).ok())
    {
        cfg.radiant_portraits = r;
    }
    if let Some(r) = rois
        .get("dire_portraits")
        .and_then(|v| serde_json::from_value::<[NormRect; 5]>(v.clone()).ok())
    {
        cfg.dire_portraits = r;
    }
    if let Some(r) = rois
        .get("radiant_roles")
        .and_then(|v| serde_json::from_value::<[NormRect; 5]>(v.clone()).ok())
    {
        cfg.radiant_roles = r;
    }
    if let Some(r) = rois
        .get("dire_roles")
        .and_then(|v| serde_json::from_value::<[NormRect; 5]>(v.clone()).ok())
    {
        cfg.dire_roles = r;
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn player_id_matching_is_case_and_punctuation_tolerant() {
        assert!(player_name_matches("Wind", "WIND"));
        assert!(player_name_matches("  Wind_123  ", "wind123"));
        assert!(!player_name_matches("Wisp", "WIND"));
    }

    #[test]
    fn confirmed_local_hero_gets_primary_slot_when_role_ocr_is_missing() {
        let mut state = AppState::new(AppConfig::default());
        state.ally_side = Side::Dire;
        state.detected_dire = [Some(11), Some(22), Some(33), Some(44), Some(55)];
        state.detected_dire_roles = [None; 5];
        state.my_hero_id = Some(44);
        state.config.primary_role = Position::Mid.pos_id();

        let slots = state.effective_ally_slots();
        assert_eq!(slots[Position::Mid.index()], Some(44));
        assert_eq!(slots.iter().filter(|slot| slot.is_some()).count(), 5);
    }

    #[test]
    fn configured_player_slot_stays_empty_until_local_hero_is_detected() {
        let mut state = AppState::new(AppConfig::default());
        state.ally_side = Side::Dire;
        state.detected_dire = [Some(11), Some(22), Some(33), None, Some(55)];
        state.detected_dire_roles = [None; 5];
        state.my_player_slot = Some((Side::Dire, 3));
        state.config.primary_role = Position::Mid.pos_id();

        let slots = state.effective_ally_slots();
        assert_eq!(slots[Position::Mid.index()], None);
        assert_eq!(slots.iter().filter(|slot| slot.is_some()).count(), 4);
    }

    #[test]
    #[ignore = "hits live OpenDota/Valve/Steam CDN and initializes WinRT OCR"]
    fn live_pipeline_smoke_test() {
        let ocr = RoleOcr::new();
        println!("OCR lang_tag = {}", ocr.lang_tag);
        assert!(
            ocr.lang_tag.to_lowercase().contains("zh"),
            "expected zh OCR pack, got {}",
            ocr.lang_tag
        );

        let mut db = HeroDb::load_from_cache();
        let n = db
            .refresh_from_opendota(true)
            .expect("opendota refresh failed");
        let zh_count = db.heroes.values().filter(|h| h.zh_name.is_some()).count();
        println!("Heroes = {}, zh_names = {}", n, zh_count);
        assert!(n >= 120);
        assert!(zh_count >= 120);
        println!(
            "Sample names: AM={}, Riki={}, Sven={}",
            db.hero_name(1),
            db.hero_name(32),
            db.hero_name(18)
        );

        let (ok, failed) =
            db.download_missing_templates(false, |d, t| println!("Downloaded {}/{}", d, t));
        let tpl_count = db.template_count();
        println!(
            "Templates total = {} (newly downloaded = {}, failed = {})",
            tpl_count, ok, failed
        );
        assert!(
            tpl_count >= 120,
            "expected >=120 templates, got {}",
            tpl_count
        );

        let matcher = PortraitMatcher::load_all();
        let sample_ids = [1u32, 2, 5, 17, 18, 26, 32, 44, 74, 137];
        let mut hits = 0usize;
        for &id in &sample_ids {
            let p = AppConfig::templates_dir().join(format!("{}.png", id));
            let img = image::open(&p).expect("open template").to_rgba8();
            // Simulate top-bar slight frame crop + 1.08x brightness shift
            let w = img.width();
            let h = img.height();
            let mut framed =
                image::imageops::crop_imm(&img, w / 20, h / 20, w * 9 / 10, h * 9 / 10).to_image();
            for px in framed.pixels_mut() {
                px[0] = ((px[0] as f32 * 1.08).min(255.0)) as u8;
                px[1] = ((px[1] as f32 * 1.08).min(255.0)) as u8;
                px[2] = ((px[2] as f32 * 1.08).min(255.0)) as u8;
            }
            match matcher.match_slot(&framed, 0.04, 0.48, 0.03) {
                MatchOutcome::Matched {
                    hero_id,
                    score,
                    margin,
                    ..
                } if hero_id == id => {
                    hits += 1;
                    println!(
                        "MATCH {} ({}) -> {:.3} Δ{:.3}",
                        id,
                        db.hero_name(id),
                        score,
                        margin
                    );
                }
                other => println!("MISS {} ({}) -> {:?}", id, db.hero_name(id), other),
            }
        }
        assert_eq!(
            hits,
            sample_ids.len(),
            "expected 10/10 framed+brightened matches"
        );

        // Test live OpenDota laneRoles + solver on AM (1), Storm (17), Axe (2), Lion (26), CM (5)
        let lineup = [1u32, 17, 2, 26, 5];
        for &hid in &lineup {
            let p = db.fetch_lane_role_if_missing(hid);
            println!("laneRoles {} ({}) = {:?}", hid, db.hero_name(hid), p);
        }
        let prior = RolePriorData {
            pos_rates: db.pos_rates.clone(),
            stratz_qualified: HashMap::new(),
            lane_probs: db.lane_probs.clone(),
            role_tags: db.role_tags_map(),
            user_overrides: HashMap::new(),
        };
        let res = solver::infer_enemy_positions(&lineup, &HashMap::new(), &prior);
        for (i, slot) in res.slots.iter().enumerate() {
            let s = slot.as_ref().unwrap();
            println!(
                "Pos {}: {} ({}) conf={:.0}% alts={:?}",
                i + 1,
                db.hero_name(s.hero_id),
                s.hero_id,
                s.confidence * 100.0,
                s.alternatives
            );
        }
        assert_eq!(res.slots.iter().filter(|s| s.is_some()).count(), 5);
    }

    #[test]
    #[ignore = "evaluates the 2 user-uploaded real Dota 2 draft screenshots"]
    fn test_real_user_screenshots() {
        let screenshot = |name: &str| -> Option<std::path::PathBuf> {
            std::env::var_os(name).map(std::path::PathBuf::from)
        };
        let Some(img1_path) = screenshot("ROSH_TEST_SCREENSHOT_IMG1") else {
            eprintln!("set ROSH_TEST_SCREENSHOT_IMG1/IMG2/INGAME/BOT to run this ignored test");
            return;
        };
        let Some(img2_path) = screenshot("ROSH_TEST_SCREENSHOT_IMG2") else {
            eprintln!("set ROSH_TEST_SCREENSHOT_IMG2 to run this ignored test");
            return;
        };
        let Some(ingame_path) = screenshot("ROSH_TEST_SCREENSHOT_INGAME") else {
            eprintln!("set ROSH_TEST_SCREENSHOT_INGAME to run this ignored test");
            return;
        };
        let Some(bot_path) = screenshot("ROSH_TEST_SCREENSHOT_BOT") else {
            eprintln!("set ROSH_TEST_SCREENSHOT_BOT to run this ignored test");
            return;
        };
        let db = HeroDb::load_from_cache();
        let matcher = PortraitMatcher::load_all();
        let ocr = RoleOcr::new();
        println!("Loaded templates, OCR={}", ocr.lang_tag);

        // Exact measured card bounds on img1 (1858x185, topY=30) & img2 (1826x194, topY=31)
        let cases = [
            (
                "img1_0_22",
                img1_path.as_path(),
                30u32,
                [31u32, 180, 329, 477, 626],
                [1110u32, 1258, 1403, 1555, 1704],
                130u32,
                72u32,
                126u32, // role row offset from topY (y=156..178)
            ),
            (
                "img2_0_03",
                img2_path.as_path(),
                31u32,
                [16u32, 165, 314, 463, 612],
                [1095u32, 1242, 1390, 1540, 1689],
                129u32,
                71u32,
                124u32,
            ),
        ];

        for (label, path, top_y, rad_xs, dire_xs, cw, ch, role_off) in cases {
            println!("\n========== {} ==========", label);
            let img = image::open(path).expect("open screenshot").to_rgba8();

            for (side_name, xs) in [("RAD", rad_xs), ("DIRE", dire_xs)] {
                let mut role_crops = Vec::new();
                for (i, &x0) in xs.iter().enumerate() {
                    let full_card =
                        image::imageops::crop_imm(&img, x0, top_y + 6, cw, ch).to_image();
                    // Upper-middle clutter-free portrait (skip top player bar, bottom rank/i/badge, side slant)
                    let ux = x0 + (cw as f32 * 0.14) as u32;
                    let uy = top_y + 6 + (ch as f32 * 0.04) as u32;
                    let uw = (cw as f32 * 0.72) as u32;
                    let uh = (ch as f32 * 0.62) as u32;
                    let upper_card = image::imageops::crop_imm(&img, ux, uy, uw, uh).to_image();

                    // Compute brightness/saturation stats for empty & hover detection
                    let (mean_l, std_l, mean_sat) = img_stats(&upper_card);

                    let m_raw = matcher.match_slot(&full_card, 0.04, 0.44, 0.02);
                    println!(
                        "{}[{}] stats(L={:.2},std={:.2},sat={:.2}) | MATCH={}",
                        side_name,
                        i,
                        mean_l,
                        std_l,
                        mean_sat,
                        format_match(&m_raw, &db)
                    );

                    let ry = (top_y + role_off).min(img.height().saturating_sub(24));
                    let rh = 24u32.min(img.height() - ry);
                    let rc = image::imageops::crop_imm(&img, x0, ry, cw.min(img.width() - x0), rh)
                        .to_image();
                    role_crops.push(rc);
                }
                let arr: [RgbaImage; 5] = role_crops.try_into().unwrap();
                let (roles, hits, raw_texts) = ocr.read_team_roles(&arr);
                println!("  {} OCR hits={}:", side_name, hits);
                for i in 0..5 {
                    println!(
                        "    slot {} => {:?} (raw={:?})",
                        i,
                        roles[i].map(|p| p.label_zh()),
                        raw_texts[i]
                    );
                }
            }
        }

        let mut db2 = HeroDb::load_from_cache();

        // Test TRUE full-screen 16:9 in-game screenshot using default_16x9_draft_rois() directly!
        println!("\n========== TRUE_INGAME_16x9 (default_16x9_draft_rois!) ==========");
        let ingame = image::open(ingame_path)
            .expect("open ingame screenshot")
            .to_rgba8();
        let (rad_p, dire_p, _, _) = config::default_16x9_draft_rois();
        let mut rad_ids = Vec::new();
        let mut dire_ids = Vec::new();
        for i in 0..5 {
            let c = capture::crop_norm(&ingame, rad_p[i]);
            let st = PortraitMatcher::portrait_zone_stats(&c);
            let m = matcher.match_slot(&c, 0.04, 0.45, 0.02);
            println!(
                "INGAME RAD[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
                i,
                st.0,
                st.1,
                st.2,
                format_match(&m, &db2)
            );
            if let MatchOutcome::Matched { hero_id, .. } = m {
                rad_ids.push(hero_id);
            }
        }
        for i in 0..5 {
            let c = capture::crop_norm(&ingame, dire_p[i]);
            let st = PortraitMatcher::portrait_zone_stats(&c);
            let m = matcher.match_slot(&c, 0.04, 0.45, 0.02);
            println!(
                "INGAME DIRE[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
                i,
                st.0,
                st.1,
                st.2,
                format_match(&m, &db2)
            );
            if let MatchOutcome::Matched { hero_id, .. } = m {
                dire_ids.push(hero_id);
            }
        }
        // Run solver on Dire detected heroes
        for &hid in &dire_ids {
            let _ = db2.fetch_lane_role_if_missing(hid);
        }
        let prior_d = RolePriorData {
            pos_rates: db2.pos_rates.clone(),
            stratz_qualified: HashMap::new(),
            lane_probs: db2.lane_probs.clone(),
            role_tags: db2.role_tags_map(),
            user_overrides: HashMap::new(),
        };
        let res_d = solver::infer_enemy_positions(&dire_ids, &HashMap::new(), &prior_d);
        println!("\nINGAME DIRE inferred positions:");
        for (i, slot) in res_d.slots.iter().enumerate() {
            if let Some(s) = slot {
                println!(
                    "  Pos {}: {} ({}) conf={:.0}%",
                    i + 1,
                    db2.hero_name(s.hero_id),
                    s.hero_id,
                    s.confidence * 100.0
                );
            }
        }

        // Test live bot-game screenshot (media_1797785165947_6352f653.jpg)
        println!("\n========== BOT_GAME_SCREENSHOT (default_16x9_draft_rois!) ==========");
        let bot = image::open(bot_path)
            .expect("open bot screenshot")
            .to_rgba8();
        for i in 0..5 {
            let c = capture::crop_norm(&bot, rad_p[i]);
            let st = PortraitMatcher::portrait_zone_stats(&c);
            let m = matcher.match_slot(&c, 0.04, 0.46, 0.03);
            println!(
                "BOT RAD[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
                i,
                st.0,
                st.1,
                st.2,
                format_match(&m, &db2)
            );
        }
        for i in 0..5 {
            let c = capture::crop_norm(&bot, dire_p[i]);
            let st = PortraitMatcher::portrait_zone_stats(&c);
            let m = matcher.match_slot(&c, 0.04, 0.46, 0.03);
            println!(
                "BOT DIRE[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
                i,
                st.0,
                st.1,
                st.2,
                format_match(&m, &db2)
            );
        }
        let center_bot = capture::crop_norm(&bot, NormRect::new(0.43, 0.00, 0.14, 0.11));
        println!("BOT center OCR = {:?}", ocr.read_draft_phase(&center_bot));
        let self_bot = capture::crop_norm(&bot, NormRect::new(0.06, 0.11, 0.25, 0.12));
        println!("BOT self-hero banner OCR = {:?}", ocr.read_role(&self_bot));
        let center_in = capture::crop_norm(&ingame, NormRect::new(0.43, 0.00, 0.14, 0.11));
        println!("INGAME center OCR = {:?}", ocr.read_draft_phase(&center_in));
        let self_in = capture::crop_norm(&ingame, NormRect::new(0.06, 0.11, 0.25, 0.12));
        println!(
            "INGAME self-hero banner OCR = {:?}",
            ocr.read_role(&self_in)
        );

        // Test live enemy position inference on img1 Radiant lineup: Necro(36), Undying(85), Primal Beast(137), Clockwerk(51)
        let enemy = [36u32, 85, 137, 51];
        for &hid in &enemy {
            let p = db2.fetch_lane_role_if_missing(hid);
            println!(
                "img1 enemy laneRoles {} ({}) = {:?}",
                hid,
                db2.hero_name(hid),
                p
            );
        }
        let prior = RolePriorData {
            pos_rates: db2.pos_rates.clone(),
            stratz_qualified: HashMap::new(),
            lane_probs: db2.lane_probs.clone(),
            role_tags: db2.role_tags_map(),
            user_overrides: HashMap::new(),
        };
        let res = solver::infer_enemy_positions(&enemy, &HashMap::new(), &prior);
        println!("\nimg1 inferred enemy Radiant positions (without STRATZ qual yet):");
        for (i, slot) in res.slots.iter().enumerate() {
            if let Some(s) = slot {
                println!(
                    "  Pos {}: {} ({}) conf={:.0}% alts={:?}",
                    i + 1,
                    db2.hero_name(s.hero_id),
                    s.hero_id,
                    s.confidence * 100.0,
                    s.alternatives
                );
            } else {
                println!("  Pos {}: (空位待选)", i + 1);
            }
        }
    }

    #[test]
    #[ignore = "runs Rust enemy solver for 4v4 last-pick Mid and 2v2 early Mid scenarios"]
    fn test_mid_draft_scenarios() {
        let mut db = HeroDb::load_from_cache();
        let scenarios: [(&str, &[u32]); 2] = [
            ("Scenario1_4v4_LastPickMid", &[8, 29, 26, 5]),
            ("Scenario2_2v2_EarlyMid", &[26, 5]),
        ];
        for (name, enemy) in scenarios {
            println!("\n=== {} ===", name);
            for &hid in enemy {
                let p = db.fetch_lane_role_if_missing(hid);
                println!("  laneRoles {} ({}) = {:?}", hid, db.hero_name(hid), p);
            }
            let prior = RolePriorData {
                pos_rates: db.pos_rates.clone(),
                stratz_qualified: HashMap::new(),
                lane_probs: db.lane_probs.clone(),
                role_tags: db.role_tags_map(),
                user_overrides: HashMap::new(),
            };
            let res = solver::infer_enemy_positions(enemy, &HashMap::new(), &prior);
            for (i, slot) in res.slots.iter().enumerate() {
                if let Some(s) = slot {
                    println!(
                        "  Dire Pos {}: {} ({}) conf={:.0}% alts={:?}",
                        i + 1,
                        db.hero_name(s.hero_id),
                        s.hero_id,
                        s.confidence * 100.0,
                        s.alternatives
                    );
                } else {
                    println!("  Dire Pos {}: (空)", i + 1);
                }
            }
        }
    }

    #[test]
    #[ignore = "tests Valve Chinese item catalog and OpenDota 5v5 matchup build query"]
    fn test_post_draft_5v5_build_pipeline() {
        let hero_db = HeroDb::load_from_cache();
        let mut item_db = ItemDb::load_from_cache();
        let count = item_db
            .refresh_from_valve(true)
            .expect("valve itemlist failed");
        println!("Valve Chinese items loaded: {}", count);
        assert!(count >= 150);
        for slug in [
            "diffusal_blade",
            "manta",
            "disperser",
            "black_king_bar",
            "sphere",
            "skadi",
        ] {
            let (zh, _) = item_db.display_by_slug(slug);
            println!("  {} => {}", slug, zh);
        }

        // Scenario 1 completed 10-hero game: Riki Mid (32) vs Jugg(8), Puck(13), Tide(29), Lion(26), CM(5)
        let enemies = [8u32, 13, 29, 26, 5];
        let matches = builds::fetch_opendota_matchup_builds(32, Position::Mid, &enemies, &item_db)
            .expect("opendota matchup query failed");
        println!("OpenDota matched games: {}", matches.len());
        assert!(!matches.is_empty());
        for m in &matches {
            let ov: Vec<String> = m
                .overlap_enemies
                .iter()
                .map(|id| hero_db.hero_name(*id))
                .collect();
            let tl: Vec<String> = m
                .timeline
                .iter()
                .take(7)
                .map(|i| format!("{} {}", i.time_text, i.zh_name))
                .collect();
            println!(
                "  match={} {} KDA={} dur={} overlap={:?} | {}",
                m.match_id,
                if m.won { "胜" } else { "负" },
                m.kda,
                m.duration_text,
                ov,
                tl.join(" -> ")
            );
        }
        let tips = builds::build_matchup_tips(&enemies, Position::Mid, None, &item_db, |id| {
            hero_db.hero_name(id)
        });
        println!("Matchup tips ({}):", tips.len());
        for t in &tips {
            println!("  [{}] {} - {}", t.priority, t.zh_name, t.reason);
        }
    }

    #[test]
    #[ignore = "verifies local VPK Arcana/Persona extraction, GSI install, and 10/10 real match accuracy"]
    fn test_vpk_arcana_and_real_match_10_of_10() {
        let db = HeroDb::load_from_cache();
        let sum =
            vpk::ensure_vpk_portraits_extracted(&db, true).expect("VPK portrait extraction failed");
        println!(
            "VPK extracted from {:?}: topbar={} selection={}",
            sum.dota_dir, sum.topbar_count, sum.selection_count
        );
        assert!(
            sum.topbar_count >= 170,
            "expected >=170 topbar portraits (base + Arcana/Persona)"
        );
        assert!(
            sum.selection_count >= 170,
            "expected >=170 selection portraits"
        );

        // Verify BGRA8888 channel order on Axe alt portrait (hero 2 = Axe -> red > blue!)
        let axe_alt_path = AppConfig::vpk_templates_dir().join("2_alt.png");
        if axe_alt_path.exists() {
            let im = image::open(&axe_alt_path).unwrap().to_rgba8();
            let (mut sr, mut sb) = (0u64, 0u64);
            for p in im.pixels() {
                sr += p[0] as u64;
                sb += p[2] as u64;
            }
            println!(
                "BGRA sanity check (2_alt.png Axe): sum_R={} sum_B={}",
                sr, sb
            );
            assert!(
                sr > sb,
                "Axe alt portrait should have R > B (BGRA->RGBA swap correct)"
            );
        }

        // Verify Juggernaut Arcana, Rubick Arcana, and Pudge Persona exist in vpk_templates
        for fname in ["8_alt1.png", "86_alt.png", "14_persona1.png"] {
            let p = AppConfig::vpk_templates_dir().join(fname);
            assert!(
                p.exists(),
                "expected extracted VPK Arcana/Persona portrait {}",
                fname
            );
        }

        // Install official Dota 2 GSI config
        let (gsi_path, created) =
            gsi::ensure_gsi_config_installed(41937).expect("GSI install failed");
        println!(
            "GSI config installed at {:?} (newly_created={})",
            gsi_path, created
        );

        // Reload matcher with ALL VPK Arcana/Persona portraits!
        let matcher = PortraitMatcher::load_all();
        println!(
            "Total matcher feature vectors loaded: {}",
            matcher.template_vec_count()
        );

        // 1. REAL USER MATCH `last_draft_topbar.png` (3840x313 strip) — MUST HIT 10/10 INCLUDING JUGG ARCANA & RUBICK ARCANA!
        let real_strip_path = AppConfig::app_data_dir()
            .join("debug")
            .join("last_draft_topbar.png");
        let strip = image::open(&real_strip_path)
            .expect("open last_draft_topbar.png")
            .to_rgba8();
        let cfg = AppConfig::default();
        let strip_rect = compute_top_strip(&cfg);
        let mut outcomes: [MatchOutcome; 10] = std::array::from_fn(|_| MatchOutcome::Empty);
        println!("\n=== REAL MATCH last_draft_topbar.png (3840x313) ===");
        for i in 0..5 {
            let c = capture::crop_norm_inside_strip(&strip, cfg.radiant_portraits[i], strip_rect);
            outcomes[i] = matcher.match_slot(
                &c,
                cfg.inner_crop_ratio,
                cfg.match_threshold,
                cfg.match_margin,
            );
            println!("  RAD[{}]  => {}", i, format_match(&outcomes[i], &db));
        }
        for i in 0..5 {
            let c = capture::crop_norm_inside_strip(&strip, cfg.dire_portraits[i], strip_rect);
            outcomes[5 + i] = matcher.match_slot(
                &c,
                cfg.inner_crop_ratio,
                cfg.match_threshold,
                cfg.match_margin,
            );
            println!("  DIRE[{}] => {}", i, format_match(&outcomes[5 + i], &db));
        }
        let (resolved, confs) = PortraitMatcher::resolve_10_slots(
            &outcomes,
            &HashSet::new(),
            cfg.match_threshold,
            cfg.match_margin,
        );
        let expected_rad = [Some(110), Some(73), Some(113), Some(56), Some(53)];
        let expected_dire = [Some(85), Some(45), Some(137), Some(8), Some(86)];
        println!("Resolved 10 slots: {:?}", resolved);
        println!("Confidences: {:?}", confs);
        assert_eq!(&resolved[0..5], &expected_rad, "RAD 5/5 mismatch!");
        assert_eq!(
            &resolved[5..10],
            &expected_dire,
            "DIRE 5/5 (including Jugg Arcana #8 & Rubick Arcana #86) mismatch!"
        );

        // 2. Verify img1 Pudge Persona (DIRE[2]: x=1403, y=36, 130x72) now matches hero #14!
        let Some(img1_path) =
            std::env::var_os("ROSH_TEST_SCREENSHOT_IMG1").map(std::path::PathBuf::from)
        else {
            eprintln!("set ROSH_TEST_SCREENSHOT_IMG1 to run this ignored test");
            return;
        };
        let img1 = image::open(img1_path).expect("open img1").to_rgba8();
        let pudge_crop = image::imageops::crop_imm(&img1, 1403, 36, 130, 72).to_image();
        let pudge_m = matcher.match_slot(&pudge_crop, 0.04, 0.44, 0.02);
        println!(
            "\n=== img1 DIRE[2] Toy Butcher Pudge Persona => {} ===",
            format_match(&pudge_m, &db)
        );
        match pudge_m {
            MatchOutcome::Matched { hero_id, .. } => {
                assert_eq!(hero_id, 14, "Expected Pudge (#14) for Toy Butcher Persona!")
            }
            other => panic!("Expected Matched Pudge (#14), got {:?}", other),
        }

        // 3. Verify Traditional/Simplified self-hero matching ("兽" -> 137 獸)
        let zh_list: Vec<(u32, String)> = db
            .heroes
            .iter()
            .filter_map(|(id, h)| h.zh_name.clone().map(|z| (*id, z)))
            .collect();
        assert_eq!(
            ocr::match_hero_name_in_text("使用英雄 · 兽", &zh_list),
            Some(137)
        );
        assert_eq!(
            ocr::match_hero_name_in_text("使用英雄 · 獸", &zh_list),
            Some(137)
        );

        // 4. Verify HeroGridScanner loads all selection templates & custom user grid configs
        let gs = HeroGridScanner::load(&db);
        assert!(
            gs.has_templates(),
            "HeroGridScanner should load >=80 VPK selection templates"
        );
        println!(
            "HeroGridScanner ready: selection_templates={}",
            vpk::vpk_selection_count()
        );
    }

    fn img_stats(img: &RgbaImage) -> (f32, f32, f32) {
        let n = (img.width() * img.height()) as f32;
        let (mut sl, mut sl2, mut ss) = (0.0f32, 0.0f32, 0.0f32);
        for p in img.pixels() {
            let (r, g, b) = (
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
            );
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let sat = if mx > 0.01 { (mx - mn) / mx } else { 0.0 };
            sl += l;
            sl2 += l * l;
            ss += sat;
        }
        let ml = sl / n;
        let std = (sl2 / n - ml * ml).max(0.0).sqrt();
        (ml, std, ss / n)
    }
}
