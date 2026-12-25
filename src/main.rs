#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod builds;
mod capture;
mod config;
mod diagnostics;
mod draft_lab;
#[allow(dead_code)]
mod enemy_items;
pub use rosh_core::farm_graph;
pub use rosh_core::farm_planner;
pub use rosh_core::farm_state;
mod grid_scanner;
mod gsi;
pub use rosh_core::hero_farm_profile;
mod heroes;
mod ipc_handlers;
pub use rosh_core::lane_forecast;
#[allow(dead_code)]
mod map_data;
mod matcher;
mod meta_snapshot;
#[allow(dead_code)]
mod minimap_nn;
#[allow(dead_code)]
mod minimap_tracker;
mod ocr;
mod preview_lab;
mod solver;
mod storage;
pub use rosh_core::tactical_engine;
mod tactical_overlay;
mod tactical_runtime;
mod tray;
mod vpk;
mod webview_opt;

use builds::{FullBuildAdvice, ItemDb, ItemMeta, RealMatchBuild};
use config::{
    AppConfig, NormRect, Position, Side, SidePref, TacticalConfig, TacticalHudMode,
    UnitQueryPanelMode,
};
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use grid_scanner::{HeroGridScanner, GRID_CAPTURE_RECT};
use gsi::SharedGsi;
use heroes::HeroDb;
use image::RgbaImage;
use ipc_handlers::{handle_cal_ipc, handle_hud_ipc};
use matcher::{MatchOutcome, PortraitMatcher, SlotDebouncer};
use meta_snapshot::{DraftRecHero, MetaSnapshot, SnapshotMetaInfo, SnapshotOrigin};
use ocr::{DraftPhase, RoleOcr};
use serde::{Deserialize, Serialize};
use solver::{AssignedHero, RolePriorData};
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tactical_engine::{RiskLevel, TacticalSnapshotPayload};
use tactical_overlay::{TacticalOverlayAction, TacticalOverlayWindow};
use tactical_runtime::{MatchContextHandoff, TacticalCmd};
use tao::dpi::{LogicalSize, PhysicalPosition};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy, EventLoopWindowTarget};
use tao::platform::windows::WindowExtWindows;
use tao::window::{Window, WindowBuilder};
use tray::{TrayAction, TrayHandle};
use wry::{WebContext, WebView, WebViewBuilder, WebViewBuilderExtWindows};

const HUD_HTML: &str = include_str!("../assets/hud.html");
const CAL_HTML: &str = include_str!("../assets/calibration.html");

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
    bracket: String,
    snapshot_info: SnapshotMetaInfo,
    snapshot_refreshing: bool,
    side_pref: SidePref,
    ally_side: Side,
    primary_role: u8,
    player_name: String,
    my_hero_id: Option<u32>,
    radiant_score: Option<f32>,
    dire_score: Option<f32>,
    radiant_win_prob: f32,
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
    ally_recs: [Vec<DraftRecHero>; 5],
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
    manual_scan: bool,
    auto_reset: bool,
    draft_phase: DraftPhase,
    ocr_lang: String,
}

struct DesiredTeams {
    rad: [Option<u32>; 5],
    dire: [Option<u32>; 5],
    enemy_assigned: [Option<AssignedHero>; 5],
}

#[derive(Debug)]
enum UserEvent {
    HudIpc(String),
    CalIpc(String),
    TacticalAction(TacticalOverlayAction),
    TacticalTick(Box<TacticalSnapshotPayload>),
    ScanResult(ScanTick),
    GsiPhaseChanged {
        phase: DraftPhase,
        in_live_match: bool,
        game_in_progress: bool,
    },
    GsiError(String),
    LibraryUpdated {
        heroes: usize,
        templates: usize,
        status: String,
        db: Option<HeroDb>,
    },
    MetaSnapshotUpdated {
        snapshot: Option<Box<MetaSnapshot>>,
        status: String,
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
    UpdateConfig(Box<AppConfig>),
    SetMonitoring(bool),
    ScanOnce,
    ReloadMatcher,
    ResetDebouncer,
    ResetSelfHero,
    ForceSleep,
    GsiWake,
    RefreshLibrary(bool),
    RefreshMetaSnapshot {
        url: String,
        current_generated_at: u64,
        force: bool,
    },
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

/// Merges authoritative GSI `draft` picks (available in Captains Mode / Lobby / Spectator)
/// into the 10-slot observation array without duplicating any visually detected hero.
fn merge_gsi_draft_picks(
    observed: &mut [Option<u32>; 10],
    confs: &mut [f32; 10],
    rad_picks: &[u32],
    dire_picks: &[u32],
) {
    for (offset, team_picks) in [(0usize, rad_picks), (5usize, dire_picks)] {
        for &hid in team_picks {
            if hid == 0 {
                continue;
            }
            if observed.contains(&Some(hid)) {
                continue;
            }
            if let Some(empty_idx) = (offset..offset + 5).find(|&i| observed[i].is_none()) {
                observed[empty_idx] = Some(hid);
                confs[empty_idx] = 0.99;
            }
        }
    }
}

fn build_ocr_hero_names(db: &HeroDb) -> Vec<(u32, String)> {
    let mut out = Vec::with_capacity(db.heroes.len() * 2);
    for (id, h) in &db.heroes {
        if let Some(z) = &h.zh_name {
            if !z.trim().is_empty() {
                out.push((*id, z.clone()));
            }
        }
        if !h.localized_name.trim().is_empty() {
            out.push((*id, h.localized_name.clone()));
        }
    }
    out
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
) -> (Sender<WorkerCmd>, SharedGsi) {
    let (tx, rx): (Sender<WorkerCmd>, Receiver<WorkerCmd>) = mpsc::channel();
    let gsi_tx = tx.clone();
    let worker_command_tx = tx.clone();

    let worker_db_init = HeroDb::load_from_cache();
    if let Err(err) = gsi::ensure_gsi_config_installed(initial_cfg.gsi_port) {
        diagnostics::warn("安装 Dota 2 GSI 配置失败", &err);
        let _ = proxy.send_event(UserEvent::LibraryUpdated {
            heroes: worker_db_init.heroes.len(),
            templates: worker_db_init.template_count(),
            status: format!("GSI 未配置 · {}", err),
            db: None,
        });
    }
    let npc_to_id: HashMap<String, u32> = worker_db_init
        .heroes
        .values()
        .map(|h| (h.npc_name.clone(), h.id))
        .collect();
    let gsi_proxy = proxy.clone();
    let gsi_error_proxy = proxy.clone();
    let shared_gsi = gsi::spawn_gsi_listener(
        initial_cfg.gsi_port,
        npc_to_id,
        move |phase, in_live_match, game_in_progress| {
            let _ = gsi_tx.send(WorkerCmd::GsiWake);
            let _ = gsi_proxy.send_event(UserEvent::GsiPhaseChanged {
                phase,
                in_live_match,
                game_in_progress,
            });
        },
        move |error| {
            let _ = gsi_error_proxy.send_event(UserEvent::GsiError(error));
        },
    );
    let worker_gsi = Arc::clone(&shared_gsi);

    thread::spawn(move || {
        let mut cfg = initial_cfg;
        let mut monitoring = true;
        // Lazy-loaded heavy vision resources: stay `None` (0 MB) while idle / not in draft!
        let mut matcher: Option<PortraitMatcher> = None;
        let mut grid_scanner: Option<HeroGridScanner> = None;
        let mut ocr: Option<RoleOcr> = None;
        let mut ocr_lang = "zh-Hans-CN".to_string();
        let mut debouncer = SlotDebouncer::default();
        let mut worker_db = worker_db_init;
        let mut worker_items: Option<ItemDb> = None;
        let mut last_scan = Instant::now() - Duration::from_secs(10);
        let mut tick_counter = 0u64;
        let shared_gsi = worker_gsi;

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
        let mut zh_heroes = build_ocr_hero_names(&worker_db);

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
                    WorkerCmd::UpdateConfig(new_cfg) => cfg = *new_cfg,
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
                        if shared_gsi
                            .lock()
                            .ok()
                            .and_then(|g| g.draft_phase())
                            .is_some_and(|p| p != DraftPhase::NotDraft)
                        {
                            gsi_woke = true;
                        }
                    }
                    WorkerCmd::ResetSelfHero => {
                        last_my_hero = None;
                        last_my_slot = None;
                    }
                    WorkerCmd::ForceSleep => {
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
                        unload_worker_heavy_resources(
                            &mut matcher,
                            &mut grid_scanner,
                            &mut ocr,
                            &mut worker_items,
                        );
                    }
                    WorkerCmd::GsiWake => {
                        gsi_woke = true;
                        // Forward accurate live-match / game-in-progress status on GSI wake
                        if let Ok(snap) = shared_gsi.lock() {
                            if let Some(p) = snap.draft_phase() {
                                if snap.is_in_live_match() {
                                    let _ = proxy.send_event(UserEvent::GsiPhaseChanged {
                                        phase: p,
                                        in_live_match: true,
                                        game_in_progress: snap.is_game_in_progress(),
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
                    WorkerCmd::RefreshMetaSnapshot {
                        url,
                        current_generated_at,
                        force,
                    } => {
                        let event_proxy = proxy.clone();
                        thread::spawn(move || {
                            let (snapshot, status) =
                                match MetaSnapshot::fetch_remote(&url, current_generated_at, force)
                                {
                                    Ok(Some(snap)) => {
                                        let msg = format!(
                                            "离线快照已更新：{} · {} · {} 场",
                                            snap.patch, snap.source, snap.sample_matches
                                        );
                                        (Some(Box::new(snap)), msg)
                                    }
                                    Ok(None) => (None, "离线静态快照已是最新版本".to_string()),
                                    Err(err) => {
                                        diagnostics::warn("检查远程离线快照失败", &err);
                                        (None, format!("保留本地快照（远程暂不可用：{err}）"))
                                    }
                                };
                            let _ = event_proxy
                                .send_event(UserEvent::MetaSnapshotUpdated { snapshot, status });
                        });
                    }
                    WorkerCmd::ApplyLibrary(new_db) => {
                        worker_db = new_db;
                        zh_heroes = build_ocr_hero_names(&worker_db);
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
                            if (!ItemDb::is_cache_fresh() || items.by_id.len() < 150)
                                && items.refresh_from_valve(false).is_ok()
                            {
                                let _ =
                                    event_proxy.send_event(UserEvent::ItemsUpdated(items.clone()));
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
    (tx, shared_gsi)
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
            manual_scan: false,
            auto_reset: false,
            draft_phase: phase,
            ocr_lang: ocr_lang.to_string(),
        }
    };

    // 1. If official Dota 2 GSI is live and explicitly says NOT in draft/strategy (main menu,
    //    pre-game, in-game, post-game), stay idle without screen capture, OCR, or template loading.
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

    // 2. Visibility gate:
    //    - When GSI explicitly confirms Hero Selection / Strategy Time, allow scanning whenever
    //      Dota 2's top bar is visibly uncovered on screen (even if focus briefly left Dota 2).
    //    - When NOT yet in a draft and GSI isn't telling us we're in draft, strictly require
    //      Dota 2 itself (not our own HUD) to be the foreground window before touching GDI/OCR.
    let gsi_confirms_draft = matches!(gsi_phase, Some(DraftPhase::Picking | DraftPhase::Strategy));
    let dota_fg = if gsi_confirms_draft {
        capture::is_dota2_topbar_visible()
    } else if *last_phase == DraftPhase::NotDraft && gsi_phase.is_none() {
        capture::is_dota2_foreground_strict()
    } else {
        capture::is_dota2_foreground()
    };
    if !manual_scan && !dota_fg {
        if gsi_confirms_draft && gsi_changed {
            diagnostics::info(
                "选人扫描跳过",
                format!(
                    "GSI={:?} 但 Dota 2 顶部栏当前被其他窗口遮挡或最小化",
                    gsi_phase
                ),
            );
        }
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

    // 3. Phase detection: prefer the GSI `game_state` value, then use a small banner capture and
    //    lazy OCR when GSI is unavailable.
    let strip_rect = compute_top_strip(cfg);
    let (phase, center_raw, strip) = if let Some(gp) = gsi_phase {
        let strip = capture::capture_primary_region(strip_rect).ok()?;
        (gp, format!("GSI:{}", gsi_snap.game_state), strip)
    } else {
        let mon = capture::active_monitor_info();
        let center_rect = config::adapt_16x9_rect_to_aspect(
            NormRect::new(0.43, 0.00, 0.14, 0.11),
            mon.width,
            mon.height,
            config::HudAnchor::Center,
        );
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

    for (i, outcome) in match_outcomes.iter_mut().take(5).enumerate() {
        let crop = capture::crop_norm_inside_strip(&strip, cfg.radiant_portraits[i], strip_rect);
        *outcome = matcher.match_slot(
            &crop,
            cfg.inner_crop_ratio,
            cfg.match_threshold,
            cfg.match_margin,
        );
        raw_crops.push(crop);
    }

    for (i, outcome) in match_outcomes.iter_mut().enumerate().skip(5).take(5) {
        let slot = i - 5;
        let crop = capture::crop_norm_inside_strip(&strip, cfg.dire_portraits[slot], strip_rect);
        *outcome = matcher.match_slot(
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
    if gsi_active {
        merge_gsi_draft_picks(
            &mut observed,
            &mut confs,
            &gsi_snap.draft_rad_picks,
            &gsi_snap.draft_dire_picks,
        );
    }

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
    let mut layout_changed = false;
    let mut grid_debug_img: Option<RgbaImage> = None;
    let mut picked_set: HashSet<u32> = HashSet::with_capacity(10);
    for id in observed
        .iter()
        .chain(debouncer.committed().iter())
        .flatten()
    {
        picked_set.insert(*id);
    }

    let mut merged_bans: Option<Vec<u32>> = None;
    if cfg.auto_detect_bans
        && (phase == DraftPhase::Picking || (manual_scan && phase != DraftPhase::Strategy))
    {
        let grid_scanner = grid_scanner_opt.get_or_insert_with(|| HeroGridScanner::load(worker_db));
        if grid_scanner.has_templates() {
            // Downscale 4K HeroGrid capture in GDI to max 1280x800 (~3.8 MB vs 16 MB!).
            let mon = capture::active_monitor_info();
            let grid_rect = config::adapt_16x9_rect_to_aspect(
                GRID_CAPTURE_RECT,
                mon.width,
                mon.height,
                config::HudAnchor::Center,
            );
            if let Ok(grid_img) = capture::capture_primary_region_scaled(grid_rect, 1280, 800) {
                let unknown_slots: Vec<usize> = match_outcomes
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, o)| matches!(o, MatchOutcome::Unknown { .. }).then_some(idx))
                    .collect();

                let grid_out = grid_scanner.scan_grid_crop(
                    &grid_img,
                    grid_rect,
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

                if grid_out.layout_name != *last_grid_layout {
                    if let Some(ref name) = grid_out.layout_name {
                        diagnostics::info(
                            "英雄网格已锁定",
                            format!(
                                "layout={} red_bans={} total_dimmed={}",
                                name, grid_out.red_banned_count, grid_out.total_gray_or_banned
                            ),
                        );
                    }
                    *last_grid_layout = grid_out.layout_name;
                    layout_changed = true;
                }
                merged_bans = Some(grid_out.banned_heroes);
                if manual_scan || !*saved_grid_debug {
                    grid_debug_img = Some(grid_img);
                    *saved_grid_debug = true;
                }
            }
        }
    } else if phase == DraftPhase::Strategy && grid_scanner_opt.is_some() {
        // Hero grid is no longer visible in Strategy Time — immediately release its memory.
        *grid_scanner_opt = None;
    }

    // Always merge official GSI draft bans (e.g. Captains Mode / Spectator) even if grid capture skipped.
    let mut final_bans = merged_bans.unwrap_or_else(|| last_bans.clone());
    if gsi_active {
        for &b in &gsi_snap.draft_bans {
            if !picked_set.contains(&b) && !final_bans.contains(&b) {
                final_bans.push(b);
            }
        }
    }
    final_bans.sort_unstable();
    final_bans.dedup();
    final_bans.retain(|id| !picked_set.contains(id));
    if final_bans != *last_bans {
        diagnostics::info(
            "禁选列表更新",
            format!(
                "count={} layout={:?} ids={:?}",
                final_bans.len(),
                last_grid_layout,
                final_bans
            ),
        );
        *last_bans = final_bans;
        bans_changed = true;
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
            let mon = capture::active_monitor_info();
            let banner_rect = config::adapt_16x9_rect_to_aspect(
                NormRect::new(0.05, 0.10, 0.28, 0.14),
                mon.width,
                mon.height,
                config::HudAnchor::Center,
            );
            if let Ok(left_crop) = capture::capture_primary_region(banner_rect) {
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

        if (r_hits >= 2 || r_hits > *last_rad_hits)
            && (r_roles != *last_rad_roles || r_hits != *last_rad_hits)
        {
            *last_rad_roles = r_roles;
            *last_rad_hits = r_hits;
            roles_changed = true;
        }
        if (d_hits >= 2 || d_hits > *last_dire_hits)
            && (d_roles != *last_dire_roles || d_hits != *last_dire_hits)
        {
            *last_dire_roles = d_roles;
            *last_dire_hits = d_hits;
            roles_changed = true;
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
        && !layout_changed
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
}

struct WebViewHost {
    hud: Option<ManagedWindow>,
    cal: Option<ManagedWindow>,
    tactical: Option<TacticalOverlayWindow>,
    hud_heroes_sent: bool,
    last_hud_json: String,
}

impl WebViewHost {
    fn new() -> Self {
        Self {
            hud: None,
            cal: None,
            tactical: None,
            hud_heroes_sent: false,
            last_hud_json: String::new(),
        }
    }

    fn has_any(&self) -> bool {
        self.hud.is_some() || self.cal.is_some() || self.tactical.is_some()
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
        let mon = capture::active_monitor_info();
        let hud_w = cfg.hud_w.max(440);
        let hud_h = cfg.hud_h.max(560);
        let default_hud_x = mon.x + (mon.width as i32) - (hud_w as i32) - 24;
        let default_hud_y = mon.y + ((mon.height as f32 * 0.145).round() as i32).max(260);
        let hud_x = cfg.hud_x.unwrap_or(default_hud_x);
        let hud_y = cfg.hud_y.unwrap_or(default_hud_y);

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
        capture::exclude_window_from_capture(window.hwnd());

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
        self.hud = Some(ManagedWindow { webview, window });
        true
    }

    fn drop_hud(&mut self, cfg: &mut AppConfig) {
        self.save_hud_position(cfg);
        self.hud = None;
        self.hud_heroes_sent = false;
        self.last_hud_json.clear();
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
        self.cal = Some(ManagedWindow { webview, window });
        true
    }

    fn drop_cal(&mut self, state: &mut AppState) {
        let had = self.cal.take().is_some() || state.cal_snapshot.take().is_some();
        if had {
            capture::trim_process_memory();
        }
    }

    /// Creates or shows the pure native Win32 per-pixel alpha tactical overlay + top-edge strip.
    /// Zero WebView2 processes, zero white-box/flash, exact 1:1 minimap alignment, WDA_EXCLUDEFROMCAPTURE.
    fn ensure_tactical_overlay(
        &mut self,
        cfg: &AppConfig,
        proxy: &EventLoopProxy<UserEvent>,
        click_through: bool,
    ) -> bool {
        if let Some(t) = &mut self.tactical {
            t.set_click_through(click_through);
            t.set_visible(true);
            return false;
        }
        let act_proxy = proxy.clone();
        match TacticalOverlayWindow::create(cfg, click_through, move |action| {
            let _ = act_proxy.send_event(UserEvent::TacticalAction(action));
        }) {
            Ok(win) => {
                self.tactical = Some(win);
                true
            }
            Err(err) => {
                diagnostics::warn("创建局内原生透明叠加层失败", err);
                false
            }
        }
    }

    fn set_tactical_click_through(&mut self, click_through: bool) {
        if let Some(t) = &mut self.tactical {
            t.set_click_through(click_through);
        }
    }

    fn drop_tactical_overlay(&mut self) {
        if self.tactical.take().is_some() {
            capture::trim_process_memory();
        }
    }

    /// Drops Draft-mode HUD & vision buffers before entering lightweight LiveTacticalMode.
    fn drop_draft_for_live_match(&mut self, state: &mut AppState, worker_tx: &Sender<WorkerCmd>) {
        self.drop_hud(&mut state.config);
        state.hud_hidden = true;
        state.manual_hud_pinned = false;
        state.last_slot_crops.clear();
        state.item_db = None;
        let _ = worker_tx.send(WorkerCmd::ForceSleep);
        capture::trim_process_memory();
    }

    /// Destroys ALL local UI WebViews (0 `msedgewebview2.exe` processes while idle!),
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
        self.tactical = None;
        self.drop_hud(&mut state.config);

        state.hud_hidden = true;
        state.manual_hud_pinned = false;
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
    config: AppConfig,
    hero_db: HeroDb,
    meta_snapshot: MetaSnapshot,
    snapshot_origin: SnapshotOrigin,
    snapshot_refreshing: bool,
    /// Lazily loaded only when build advice is active; dropped during idle sleep.
    item_db: Option<ItemDb>,
    monitoring: bool,
    hud_hidden: bool,
    manual_hud_pinned: bool,
    current_phase: DraftPhase,
    in_live_match: bool,
    game_in_progress: bool,
    tactical_session_active: bool,
    tactical_mode: TacticalHudMode,
    tactical_click_through: bool,
    last_tactical_snapshot: Option<TacticalSnapshotPayload>,
    radiant_score: Option<f32>,
    dire_score: Option<f32>,
    radiant_win_prob: f32,
    resolved_bracket: String,
    snapshot_qual: HashMap<u32, [bool; 5]>,
    ally_recs: [Vec<DraftRecHero>; 5],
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
    build_advice: Option<FullBuildAdvice>,
    last_auto_build_key: String,
    ocr_lang: String,
    status_message: String,
    cal_snapshot: Option<RgbaImage>,
}

impl AppState {
    fn new(config: AppConfig) -> Self {
        let mut hero_db = HeroDb::load_from_cache();
        let (meta_snapshot, snapshot_origin) = MetaSnapshot::load_best();
        let snap_rates = meta_snapshot.pos_rates_map(&config.bracket_id);
        if snap_rates.len() >= 80 {
            hero_db.pos_rates = snap_rates;
        }
        let snapshot_qual = meta_snapshot.qualification_map(&config.bracket_id);
        let tpl_count = hero_db.template_count();
        let ally_side = match config.side_pref {
            SidePref::Radiant => Side::Radiant,
            SidePref::Dire => Side::Dire,
            SidePref::Auto => Side::Radiant,
        };
        let mut state = Self {
            next_build_request_id: 1,
            config,
            hero_db,
            meta_snapshot,
            snapshot_origin,
            snapshot_refreshing: false,
            item_db: None,
            monitoring: true,
            hud_hidden: true,
            manual_hud_pinned: false,
            current_phase: DraftPhase::NotDraft,
            in_live_match: false,
            game_in_progress: false,
            tactical_session_active: false,
            tactical_mode: TacticalHudMode::Farm,
            tactical_click_through: true,
            last_tactical_snapshot: None,
            radiant_score: Some(0.0),
            dire_score: Some(0.0),
            radiant_win_prob: 0.5,
            resolved_bracket: "DIVINE".to_string(),
            snapshot_qual,
            ally_recs: Default::default(),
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
            build_advice: None,
            last_auto_build_key: String::new(),
            ocr_lang: "zh-Hans-CN".to_string(),
            status_message: format!(
                "离线快照 {} 就绪 · 模板 {}（0 爬虫 WebView）",
                config::TARGET_DOTA_PATCH,
                tpl_count
            ),
            cal_snapshot: None,
        };
        state.recompute_draft_from_snapshot();
        state
    }

    fn apply_snapshot_bracket_priors(&mut self) {
        let snap_rates = self.meta_snapshot.pos_rates_map(&self.config.bracket_id);
        if snap_rates.len() >= 80 {
            self.hero_db.pos_rates = snap_rates;
        }
        self.snapshot_qual = self
            .meta_snapshot
            .qualification_map(&self.config.bracket_id);
    }

    fn trigger_snapshot_refresh(&mut self, worker_tx: &Sender<WorkerCmd>, force: bool) {
        if self.snapshot_refreshing {
            return;
        }
        if !force && (!self.config.auto_update_snapshot || !self.meta_snapshot.is_stale()) {
            return;
        }
        self.snapshot_refreshing = true;
        if force {
            self.status_message = "正在检查最新 7.42a 静态数据快照...".to_string();
        }
        let _ = worker_tx.send(WorkerCmd::RefreshMetaSnapshot {
            url: self.config.snapshot_url.clone(),
            current_generated_at: self.meta_snapshot.generated_at,
            force,
        });
    }

    fn recompute_draft_from_snapshot(&mut self) {
        let DesiredTeams { rad, dire, .. } = self.desired_teams();
        let banned = self.effective_banned_heroes();
        let eval = self.meta_snapshot.evaluate_draft(
            &self.config.bracket_id,
            rad,
            dire,
            &banned,
            self.ally_side,
            &self.hero_db,
        );
        self.radiant_score = Some(eval.radiant_score);
        self.dire_score = Some(eval.dire_score);
        self.radiant_win_prob = eval.radiant_win_prob;
        self.resolved_bracket = eval.bracket;
        self.ally_recs = eval.ally_recs;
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
        for (p, (cleared, manual)) in self
            .manual_ally_cleared
            .iter()
            .zip(self.manual_ally_slots.iter())
            .enumerate()
        {
            if *cleared {
                out[p] = None;
            }
            if let Some(h) = manual {
                out[p] = Some(*h);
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
        for h in det_heroes.iter().flatten() {
            if !self.manual_enemy_removed.contains(h) && !list.contains(h) {
                list.push(*h);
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
            stratz_qualified: self.snapshot_qual.clone(),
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

    fn desired_teams(&self) -> DesiredTeams {
        let ally = self.effective_ally_slots();
        let enemy_assigned = self.solve_enemy_slots();
        let enemy_ids: [Option<u32>; 5] =
            std::array::from_fn(|i| enemy_assigned[i].as_ref().map(|a| a.hero_id));
        let (rad, dire) = match self.ally_side {
            Side::Radiant => (ally, enemy_ids),
            Side::Dire => (enemy_ids, ally),
        };
        DesiredTeams {
            rad,
            dire,
            enemy_assigned,
        }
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

        let DesiredTeams {
            rad,
            dire,
            enemy_assigned,
        } = self.desired_teams();
        let ally_ids = match self.ally_side {
            Side::Radiant => rad,
            Side::Dire => dire,
        };
        let ally_slots: [Option<HudAllySlot>; 5] =
            std::array::from_fn(|i| ally_ids[i].map(|hero_id| HudAllySlot { hero_id }));
        let ally_recs = self.ally_recs.clone();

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
            bracket: self.resolved_bracket.clone(),
            snapshot_info: self
                .meta_snapshot
                .info(self.snapshot_origin, &self.resolved_bracket),
            snapshot_refreshing: self.snapshot_refreshing,
            side_pref: self.config.side_pref,
            ally_side: self.ally_side,
            primary_role: self.config.primary_role,
            player_name: self.config.player_name.clone(),
            my_hero_id: self.my_hero_id,
            radiant_score: self.radiant_score,
            dire_score: self.dire_score,
            radiant_win_prob: self.radiant_win_prob,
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

    fn reset_draft(&mut self, worker_tx: &Sender<WorkerCmd>) {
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
        self.build_advice = None;
        self.last_auto_build_key.clear();
        self.my_hero_id = None;
        self.my_hero_locked = false;
        self.my_player_slot = None;
        self.last_slot_crops.clear();
        self.recompute_draft_from_snapshot();
        self.status_message = format!("已重置阵容 · {} 离线矩阵已就绪", self.config.bracket_id);
        let _ = worker_tx.send(WorkerCmd::ResetDebouncer);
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
                builds::MatchPlanInputs {
                    my_hero_id: adv.hero_id,
                    position: pos,
                    ally_ids: &adv.ally_ids,
                    enemy_ids: &adv.enemy_ids,
                    enemy_positions: &adv.enemy_positions,
                    d2pt: adv.d2pt.as_ref(),
                    vs_stats: adv.vs_stats.as_ref(),
                    tips: &adv.matchup_tips,
                },
                item_db,
                |id| hero_db.hero_name(id),
            ));
        }
    }

    /// Synthesizes match-specific build advice instantaneously (< 1 ms) from the local `7.42a`
    /// static meta snapshot (zero WebView scraping!), plus optional async OpenDota match timelines.
    fn trigger_builds_if_ready(
        &mut self,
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
            "{}:{}:{}:{}",
            hero_id,
            target_pos.pos_id(),
            self.config.bracket_id,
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

        let localized = self
            .hero_db
            .heroes
            .get(&hero_id)
            .map(|h| h.localized_name.clone())
            .unwrap_or_default();
        let d2pt_url = if !localized.is_empty() {
            builds::d2pt_build_url(&localized, target_pos)
        } else {
            String::new()
        };

        let ally_ids: Vec<u32> = ally.iter().flatten().copied().collect();
        let enemy_assigned = self.solve_enemy_slots();
        let enemy_positions: Vec<(u32, u8)> = enemy_assigned
            .iter()
            .flatten()
            .map(|a| (a.hero_id, a.position))
            .collect();

        let _ = self.ensure_item_db();
        let item_db = self.item_db.as_ref().unwrap();
        let report = self.meta_snapshot.build_report_for(
            hero_id,
            target_pos,
            &self.config.bracket_id,
            &self.hero_db,
            item_db,
        );
        let vs_stats = self.meta_snapshot.vs_stats_for(
            hero_id,
            target_pos,
            &enemies,
            &enemy_positions,
            &self.hero_db,
        );
        let matchup_tips =
            builds::build_matchup_tips(&enemies, target_pos, report.as_ref(), item_db, |id| {
                self.hero_db.hero_name(id)
            });
        let custom_plan = builds::synthesize_match_plan(
            builds::MatchPlanInputs {
                my_hero_id: hero_id,
                position: target_pos,
                ally_ids: &ally_ids,
                enemy_ids: &enemies,
                enemy_positions: &enemy_positions,
                d2pt: report.as_ref(),
                vs_stats: vs_stats.as_ref(),
                tips: &matchup_tips,
            },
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
            loading_matches: true,
            d2pt_url,
            d2pt: report,
            vs_stats,
            custom_plan: Some(custom_plan),
            matchup_tips,
            real_matches: Vec::new(),
            stratz_guide_enemy_id: enemies.first().copied(),
        });
        self.status_message = format!(
            "已离线秒算 {} {} 7.42a 出装与分位数（0 WebView 爬虫）",
            self.hero_db.hero_name(hero_id),
            target_pos.label_zh()
        );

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
        "minimap_rect": cfg.tactical.minimap_rect,
        "ingame_radiant_topbar": cfg.tactical.ingame_radiant_topbar,
        "ingame_dire_topbar": cfg.tactical.ingame_dire_topbar,
        "side_query_portrait": cfg.tactical.side_query_portrait,
        "side_query_items": cfg.tactical.side_query_items,
        "bottom_query_portrait": cfg.tactical.bottom_query_portrait,
        "bottom_query_items": cfg.tactical.bottom_query_items,
        "bottom_query_backpack": cfg.tactical.bottom_query_backpack,
        "bottom_query_neutral": cfg.tactical.bottom_query_neutral,
    });
    let monitors: Vec<serde_json::Value> = capture::enumerate_monitors()
        .into_iter()
        .map(|m| {
            let label = m.label();
            serde_json::json!({
                "index": m.index,
                "label": label,
                "width": m.width,
                "height": m.height,
                "is_primary": m.is_primary,
            })
        })
        .collect();
    let tactical_opts = serde_json::json!({
        "enabled_in_match": cfg.tactical.enabled_in_match,
        "minimap_on_right": cfg.tactical.minimap_on_right,
        "minimap_simple_bg": cfg.tactical.minimap_simple_bg,
        "minimap_detector_backend": cfg.tactical.minimap_detector_backend,
        "minimap_visual_mode": cfg.tactical.minimap_visual_mode,
        "unit_query_mode": cfg.tactical.unit_query_mode,
        "map_overlay_opacity": cfg.tactical.map_overlay_opacity,
        "capture_monitor_index": cfg.capture_monitor_index,
    });
    let payload = serde_json::json!({
        "image_url": image_url,
        "rois": rois,
        "tactical_opts": tactical_opts,
        "monitors": monitors,
        "test_results": test_results,
        "hint": hint,
    });
    let script = format!("window.__calLoad && window.__calLoad({});", payload);
    let _ = cal_wv.evaluate_script(&script);
}

impl AppState {
    fn sync_side_from_gsi(&mut self, shared_gsi: &SharedGsi) {
        if self.config.side_pref == SidePref::Auto {
            if let Ok(g) = shared_gsi.lock() {
                if let Some(team) = g.team {
                    self.ally_side = team;
                }
                if let Some(mh) = g.my_hero_id {
                    if !self.my_hero_locked {
                        self.my_hero_id = Some(mh);
                    }
                }
            }
        }
    }

    fn build_match_handoff(&self) -> MatchContextHandoff {
        let desired = self.desired_teams();
        let ally_slots = match self.ally_side {
            Side::Radiant => desired.rad,
            Side::Dire => desired.dire,
        };
        let mut ally_roster = Vec::new();
        for (idx, opt_id) in ally_slots.into_iter().enumerate() {
            if let (Some(hid), Some(pos)) = (opt_id, Position::from_pos_id((idx + 1) as u8)) {
                ally_roster.push((hid, pos));
            }
        }
        let mut enemy_roster = Vec::new();
        for slot in desired.enemy_assigned.into_iter().flatten() {
            if Some(slot.hero_id) == self.my_hero_id {
                continue;
            }
            if let Some(pos) = Position::from_pos_id(slot.position) {
                enemy_roster.push((slot.hero_id, pos));
            }
        }
        let d2pt_timings = self.meta_snapshot.enemy_timing_priors(&enemy_roster);
        MatchContextHandoff {
            ally_side: self.ally_side,
            ally_roster,
            enemy_roster,
            d2pt_timings,
        }
    }

    fn push_tactical_overlay(&self, host: &mut WebViewHost) {
        let Some(t) = &mut host.tactical else {
            return;
        };
        let mut snap = if let Some(ref existing) = self.last_tactical_snapshot {
            existing.clone()
        } else {
            TacticalSnapshotPayload {
                patch: config::TARGET_DOTA_PATCH.to_string(),
                clock_time: 0,
                daytime: true,
                mode: self.tactical_mode,
                click_through: self.tactical_click_through,
                ally_side: self.ally_side,
                self_uv: None,
                smoke_risk: RiskLevel::Safe,
                global_alerts: Vec::new(),
                zones: Vec::new(),
                top_safe_farm: Vec::new(),
                top_danger_zones: Vec::new(),
                hunt_targets: Vec::new(),
                enemies: Vec::new(),
                summary_line: "7.42a 叠加就绪 · F6 切换 · Ctrl+F6 解锁".to_string(),
                farm_route: None,
                simulated_enemy_waves: Vec::new(),
                self_danger_level: RiskLevel::Safe,
                self_danger_score: 0.0,
                evacuating: false,
                evacuation_safe_zones: Vec::new(),
                risk_field_32: Vec::new(),
                threat_tracks: Vec::new(),
                hunt_counter_gank_zones: Vec::new(),
            }
        };
        snap.mode = self.tactical_mode;
        snap.click_through = self.tactical_click_through;
        t.render_snapshot(&snap, self.config.tactical.map_overlay_opacity, false);
    }
}

fn cycle_tactical_mode(
    _elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    host: &mut WebViewHost,
    state: &mut AppState,
    tactical_tx: &Sender<TacticalCmd>,
    tray: &Option<TrayHandle>,
) {
    state.tactical_mode = match state.tactical_mode {
        TacticalHudMode::Farm => TacticalHudMode::Hunt,
        TacticalHudMode::Hunt => TacticalHudMode::Hidden,
        TacticalHudMode::Hidden => TacticalHudMode::Farm,
    };
    let _ = tactical_tx.send(TacticalCmd::SetMode(state.tactical_mode));
    if state.tactical_mode == TacticalHudMode::Hidden {
        host.drop_tactical_overlay();
        if let Some(t) = tray {
            t.set_tooltip("R.O.S.H. 助手 — 战术叠加已隐藏 (F6 恢复)");
        }
    } else {
        if !state.tactical_session_active && state.game_in_progress {
            let handoff = state.build_match_handoff();
            let _ = tactical_tx.send(TacticalCmd::StartMatch(handoff));
            state.tactical_session_active = true;
        }
        host.ensure_tactical_overlay(&state.config, proxy, state.tactical_click_through);
        state.push_tactical_overlay(host);
        if let Some(t) = tray {
            let label = match state.tactical_mode {
                TacticalHudMode::Farm => "发育模式",
                TacticalHudMode::Hunt => "进攻模式",
                TacticalHudMode::Hidden => "已隐藏",
            };
            t.set_tooltip(format!(
                "R.O.S.H. 局内战术 — {label} (F6 切换 · Ctrl+F6 解锁)"
            ));
        }
    }
}

fn toggle_tactical_click_through(
    host: &mut WebViewHost,
    state: &mut AppState,
    tactical_tx: &Sender<TacticalCmd>,
) {
    state.tactical_click_through = !state.tactical_click_through;
    let _ = tactical_tx.send(TacticalCmd::SetClickThrough(state.tactical_click_through));
    host.set_tactical_click_through(state.tactical_click_through);
    state.push_tactical_overlay(host);
}

fn enter_live_tactical_mode(
    _elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    host: &mut WebViewHost,
    state: &mut AppState,
    worker_tx: &Sender<WorkerCmd>,
    tactical_tx: &Sender<TacticalCmd>,
    tray: &Option<TrayHandle>,
) {
    if !state.config.tactical.enabled_in_match {
        maybe_auto_sleep(host, state, worker_tx, tray);
        return;
    }
    host.drop_draft_for_live_match(state, worker_tx);
    if !state.tactical_session_active {
        state.tactical_mode = TacticalHudMode::Farm;
        state.tactical_click_through = state.config.tactical.overlay_click_through;
        state.last_tactical_snapshot = None;
        let handoff = state.build_match_handoff();
        let _ = tactical_tx.send(TacticalCmd::SetMode(state.tactical_mode));
        let _ = tactical_tx.send(TacticalCmd::SetClickThrough(state.tactical_click_through));
        let _ = tactical_tx.send(TacticalCmd::StartMatch(handoff));
        state.tactical_session_active = true;
    }
    if state.tactical_mode != TacticalHudMode::Hidden {
        host.ensure_tactical_overlay(&state.config, proxy, state.tactical_click_through);
        state.push_tactical_overlay(host);
    }
    if let Some(t) = tray {
        t.set_tooltip("R.O.S.H. 局内战术 — 发育模式 (F6 切换 · Ctrl+F6 解锁)");
    }
}

fn leave_live_tactical_mode(
    host: &mut WebViewHost,
    state: &mut AppState,
    tactical_tx: &Sender<TacticalCmd>,
) {
    if state.tactical_session_active || host.tactical.is_some() {
        state.tactical_session_active = false;
        state.last_tactical_snapshot = None;
        let _ = tactical_tx.send(TacticalCmd::StopMatch);
        host.drop_tactical_overlay();
    }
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
        if state.current_phase == DraftPhase::NotDraft && host.cal.is_none() {
            host.sleep_all(state, worker_tx, tray);
        } else if let Some(h) = &host.hud {
            h.window.set_minimized(true);
            state.hud_hidden = true;
        }
    }
}

fn open_external_https_url(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    let allowed = trimmed.starts_with("https://dota2protracker.com/")
        || trimmed.starts_with("https://stratz.com/");
    if !allowed {
        return Err("外部链接不在允许的 HTTPS 域名列表中".to_string());
    }
    use std::os::windows::ffi::OsStrExt;
    use windows::core::{w, PCWSTR};
    use windows::Win32::UI::Shell::ShellExecuteW;
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    let wide: Vec<u16> = std::ffi::OsStr::new(trimmed)
        .encode_wide()
        .chain(Some(0))
        .collect();
    unsafe {
        let res = ShellExecuteW(
            None,
            w!("open"),
            PCWSTR(wide.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            SW_SHOWNORMAL,
        );
        if (res.0 as isize) <= 32 {
            return Err("无法调用系统默认浏览器打开参考页".to_string());
        }
    }
    Ok(())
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
    let keep_pregame_hud = !state.in_live_match && state.build_advice.is_some();
    if !keep_pregame_hud
        && !state.game_in_progress
        && !state.tactical_session_active
        && !state.manual_hud_pinned
        && host.cal.is_none()
    {
        host.sleep_all(state, worker_tx, tray);
    }
}

fn main() {
    let cli_args: Vec<String> = std::env::args().collect();
    if cli_args.get(1).map(String::as_str) == Some("--preview-lab") {
        let code = match preview_lab::run(&cli_args[2..]) {
            Ok(()) => 0,
            Err(err) => {
                eprintln!("preview-lab error: {err}");
                1
            }
        };
        std::process::exit(code);
    }
    if cli_args.get(1).map(String::as_str) == Some("--draft-lab") {
        let code = match draft_lab::run(&cli_args[2..]) {
            Ok(()) => 0,
            Err(err) => {
                eprintln!("draft-lab error: {err}");
                1
            }
        };
        std::process::exit(code);
    }

    capture::init_dpi_awareness();
    diagnostics::info("启动基线", format!("Dota 2 {}", config::TARGET_DOTA_PATCH));

    let cfg = AppConfig::load();
    capture::set_capture_monitor_index(cfg.capture_monitor_index);
    let start_active = std::env::var("ROSH_START_ACTIVE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    // Global hotkeys (F6 tactical Farm/Hunt/Hide, Ctrl+F6 unlock/lock click-through,
    // F7 show/hide draft HUD, F8 pause/resume, F9 refresh offline snapshot, F10 calibrate, F11 scan now)
    let hotkey_mgr = GlobalHotKeyManager::new().ok();
    let hk_f6 = HotKey::new(None, Code::F6);
    let hk_ctrl_f6 = HotKey::new(Some(Modifiers::CONTROL), Code::F6);
    let hk_f7 = HotKey::new(None, Code::F7);
    let hk_f8 = HotKey::new(None, Code::F8);
    let hk_f9 = HotKey::new(None, Code::F9);
    let hk_f10 = HotKey::new(None, Code::F10);
    let hk_f11 = HotKey::new(None, Code::F11);
    if let Some(mgr) = &hotkey_mgr {
        let _ = mgr.register(hk_f6);
        let _ = mgr.register(hk_ctrl_f6);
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
        "R.O.S.H. 选人助手 — 闲时休眠中 (进选人自动激活 · F7 呼出 · F6 战术叠加)",
        move |act| {
            let _ = tray_proxy.send_event(UserEvent::Tray(act));
        },
    );
    if !start_active {
        if let Some(t) = &tray {
            t.show_balloon(
                "R.O.S.H. 选人助手 · 低内存待机",
                "不在选人/对局阶段已休眠（0 WebView 占用）。进选人自动激活，进局自动切换小地图战术叠加（F6 切换模式）。",
            );
        }
    }

    let (worker_tx, shared_gsi) = spawn_vision_worker(cfg.clone(), proxy.clone());
    let ui_gsi = Arc::clone(&shared_gsi);
    let mut state = AppState::new(cfg.clone());
    state.tactical_click_through = state.config.tactical.overlay_click_through;
    let tactical_proxy = proxy.clone();
    let tactical_tx = tactical_runtime::spawn_tactical_worker(
        cfg,
        shared_gsi,
        state.hero_db.clone(),
        move |snap| {
            let _ = tactical_proxy.send_event(UserEvent::TacticalTick(Box::new(snap)));
        },
    );
    let mut host = WebViewHost::new();

    let f6_id = hk_f6.id();
    let ctrl_f6_id = hk_ctrl_f6.id();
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
                state.trigger_snapshot_refresh(&worker_tx, false);
                if start_active {
                    state.manual_hud_pinned = true;
                    state.hud_hidden = false;
                    host.ensure_hud(elwt, &state.config, &proxy);
                    state.push_hud(&mut host);
                }
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if host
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
                    let _ = tactical_tx.send(TacticalCmd::Shutdown);
                    host.sleep_all(&mut state, &worker_tx, &tray);
                    *control_flow = ControlFlow::Exit;
                }
            }
            Event::UserEvent(ue) => match ue {
                UserEvent::Tray(action) => match action {
                    TrayAction::ToggleHud => {
                        toggle_hud_or_sleep(elwt, &proxy, &mut host, &mut state, &worker_tx, &tray);
                    }
                    TrayAction::RefreshSnapshot => {
                        state.trigger_snapshot_refresh(&worker_tx, true);
                        state.push_hud(&mut host);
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
                        leave_live_tactical_mode(&mut host, &mut state, &tactical_tx);
                        host.sleep_all(&mut state, &worker_tx, &tray);
                    }
                    TrayAction::CycleTacticalMode => {
                        state.sync_side_from_gsi(&ui_gsi);
                        cycle_tactical_mode(
                            elwt,
                            &proxy,
                            &mut host,
                            &mut state,
                            &tactical_tx,
                            &tray,
                        );
                    }
                    TrayAction::Exit => {
                        host.save_hud_position(&mut state.config);
                        let _ = state.config.save();
                        let _ = worker_tx.send(WorkerCmd::Shutdown);
                        let _ = tactical_tx.send(TacticalCmd::Shutdown);
                        host.sleep_all(&mut state, &worker_tx, &tray);
                        *control_flow = ControlFlow::Exit;
                    }
                },
                UserEvent::Hotkey(id) => {
                    if id == f6_id {
                        state.sync_side_from_gsi(&ui_gsi);
                        cycle_tactical_mode(
                            elwt,
                            &proxy,
                            &mut host,
                            &mut state,
                            &tactical_tx,
                            &tray,
                        );
                    } else if id == ctrl_f6_id {
                        toggle_tactical_click_through(&mut host, &mut state, &tactical_tx);
                    } else if id == f7_id {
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
                        state.trigger_snapshot_refresh(&worker_tx, true);
                        state.push_hud(&mut host);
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
                    game_in_progress,
                } => {
                    let prev_phase = state.current_phase;
                    if prev_phase != phase || state.game_in_progress != game_in_progress {
                        diagnostics::info(
                            "GSI 阶段切换",
                            format!(
                                "{:?} -> {:?} · in_live={} in_progress={} monitoring={}",
                                prev_phase, phase, in_live_match, game_in_progress, state.monitoring
                            ),
                        );
                    }
                    state.gsi_active = true;
                    state.current_phase = phase;
                    state.in_live_match = in_live_match;
                    state.game_in_progress = game_in_progress;
                    if phase != DraftPhase::NotDraft {
                        leave_live_tactical_mode(&mut host, &mut state, &tactical_tx);
                        let entered_picking =
                            phase == DraftPhase::Picking && prev_phase != DraftPhase::Picking;
                        if entered_picking {
                            // Only reset when genuinely entering a new Picking phase, and reset
                            // the worker's SlotDebouncer in lockstep so already-locked picks can
                            // never be wiped in UI while staying stale in the worker.
                            state.my_hero_id = None;
                            state.my_hero_locked = false;
                            state.my_player_slot = None;
                            state.detected_rad = [None; 5];
                            state.detected_dire = [None; 5];
                            state.detected_rad_roles = [None; 5];
                            state.detected_dire_roles = [None; 5];
                            state.detected_bans.clear();
                            state.manual_ban_added.clear();
                            state.manual_ban_removed.clear();
                            state.grid_layout_name = None;
                            state.manual_ally_slots = [None; 5];
                            state.manual_ally_cleared = [false; 5];
                            state.manual_enemy_added.clear();
                            state.manual_enemy_removed.clear();
                            state.enemy_pinned.clear();
                            state.requested_lane_roles.clear();
                            state.last_auto_build_key.clear();
                            state.build_advice = None;
                            let _ = worker_tx.send(WorkerCmd::ResetDebouncer);
                            state.recompute_draft_from_snapshot();
                        }
                        state.hud_hidden = false;
                        host.ensure_hud(elwt, &state.config, &proxy);
                        if let Some(t) = &tray {
                            t.set_tooltip("R.O.S.H. 选人助手 — 选人阶段运行中 (0 爬虫 WebView)");
                        }
                        state.status_message = if !state.monitoring {
                            "已进入选人，但自动识别已暂停（按 F8 或点右上角「暂停」恢复）"
                                .to_string()
                        } else if entered_picking {
                            "已进入选人阶段，正在自动识别双方选人...".to_string()
                        } else if phase == DraftPhase::Strategy {
                            "决策时间 · 锁定阵容并计算最优出装".to_string()
                        } else {
                            state.status_message.clone()
                        };
                        state.push_hud(&mut host);
                    } else if game_in_progress {
                        state.sync_side_from_gsi(&ui_gsi);
                        enter_live_tactical_mode(
                            elwt,
                            &proxy,
                            &mut host,
                            &mut state,
                            &worker_tx,
                            &tactical_tx,
                            &tray,
                        );
                    } else {
                        leave_live_tactical_mode(&mut host, &mut state, &tactical_tx);
                        maybe_auto_sleep(&mut host, &mut state, &worker_tx, &tray);
                        if host.hud.is_some() {
                            state.status_message =
                                "准备阶段 · 开局后自动切换局内战术叠加".to_string();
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
                        let _ = tactical_tx.send(TacticalCmd::UpdateHeroDb(state.hero_db.clone()));
                        state.apply_snapshot_bracket_priors();
                        state.recompute_draft_from_snapshot();
                        host.hud_heroes_sent = false;
                    }
                    state.status_message = if status.is_empty() {
                        format!("英雄 {} · 模板 {}", heroes, templates)
                    } else {
                        status
                    };
                    state.push_hud(&mut host);
                }
                UserEvent::MetaSnapshotUpdated { snapshot, status } => {
                    state.snapshot_refreshing = false;
                    if let Some(new_snap) = snapshot {
                        state.meta_snapshot = *new_snap;
                        state.snapshot_origin = SnapshotOrigin::Remote;
                        state.apply_snapshot_bracket_priors();
                        state.recompute_draft_from_snapshot();
                        state.last_auto_build_key.clear();
                        state.trigger_builds_if_ready(&worker_tx, None);
                    }
                    state.status_message = status;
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
                                diagnostics::warn("拉取 OpenDota 对局流水失败", e);
                            }
                        }
                    }
                    state.push_hud(&mut host);
                }
                UserEvent::LaneRolesLoaded { hero_id, probs } => {
                    state.requested_lane_roles.remove(&hero_id);
                    state.hero_db.lane_probs.insert(hero_id, probs);
                    state.recompute_draft_from_snapshot();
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
                            state.grid_layout_name = None;
                            state.build_advice = None;
                            state.last_auto_build_key.clear();
                            state.my_hero_id = None;
                            state.my_hero_locked = false;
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

                        state.request_missing_lane_roles(&worker_tx);
                        state.recompute_draft_from_snapshot();
                        state.trigger_builds_if_ready(&worker_tx, None);

                        let picked_count = ally_cnt + enemy_cnt;
                        if all_ten && state.my_hero_id.is_none() {
                            state.status_message =
                                "10人已选齐，但未识别你的英雄，请填写我的ID或点击我方英雄选择“设为我”"
                                    .to_string();
                        } else if picked_count > 0 || ban_count > 0 {
                            let phase_tag = if tick.draft_phase == DraftPhase::Strategy {
                                "决策锁定"
                            } else if tick.gsi_active {
                                "GSI+离线秒算"
                            } else {
                                "离线秒算"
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
                        let _ = tactical_tx.send(TacticalCmd::Shutdown);
                        host.sleep_all(&mut state, &worker_tx, &tray);
                        *control_flow = ControlFlow::Exit;
                    }
                }
                UserEvent::CalIpc(body) => {
                    handle_cal_ipc(
                        body,
                        elwt,
                        &proxy,
                        &mut state,
                        &mut host,
                        &worker_tx,
                        &tactical_tx,
                        &tray,
                    );
                }
                UserEvent::TacticalAction(action) => match action {
                    TacticalOverlayAction::CycleMode => {
                        cycle_tactical_mode(
                            elwt,
                            &proxy,
                            &mut host,
                            &mut state,
                            &tactical_tx,
                            &tray,
                        );
                    }
                    TacticalOverlayAction::ManualToggleItem { hero_id, slug } => {
                        let _ = tactical_tx.send(TacticalCmd::ManualToggleItem { hero_id, slug });
                    }
                    TacticalOverlayAction::RedrawNeeded => {
                        if let Some(t) = &mut host.tactical {
                            t.invalidate();
                        }
                        state.push_tactical_overlay(&mut host);
                    }
                },
                UserEvent::TacticalTick(snap) => {
                    state.last_tactical_snapshot = Some(*snap);
                    if state.tactical_mode != TacticalHudMode::Hidden && host.tactical.is_some() {
                        state.push_tactical_overlay(&mut host);
                    }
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
    if let Some(rois) = val.get("rois") {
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
        if let Some(r) = rois
            .get("minimap_rect")
            .and_then(|v| serde_json::from_value::<NormRect>(v.clone()).ok())
        {
            cfg.tactical.minimap_rect = r.clamp();
        }
        if let Some(r) = rois
            .get("ingame_radiant_topbar")
            .and_then(|v| serde_json::from_value::<[NormRect; 5]>(v.clone()).ok())
        {
            cfg.tactical.ingame_radiant_topbar = r;
        }
        if let Some(r) = rois
            .get("ingame_dire_topbar")
            .and_then(|v| serde_json::from_value::<[NormRect; 5]>(v.clone()).ok())
        {
            cfg.tactical.ingame_dire_topbar = r;
        }
        if let Some(r) = rois
            .get("side_query_portrait")
            .and_then(|v| serde_json::from_value::<NormRect>(v.clone()).ok())
        {
            cfg.tactical.side_query_portrait = r.clamp();
        }
        if let Some(r) = rois
            .get("side_query_items")
            .and_then(|v| serde_json::from_value::<[NormRect; 6]>(v.clone()).ok())
        {
            cfg.tactical.side_query_items = r;
        }
        if let Some(r) = rois
            .get("bottom_query_portrait")
            .and_then(|v| serde_json::from_value::<NormRect>(v.clone()).ok())
        {
            cfg.tactical.bottom_query_portrait = r.clamp();
        }
        if let Some(r) = rois
            .get("bottom_query_items")
            .and_then(|v| serde_json::from_value::<[NormRect; 6]>(v.clone()).ok())
        {
            cfg.tactical.bottom_query_items = r;
        }
        if let Some(r) = rois
            .get("bottom_query_backpack")
            .and_then(|v| serde_json::from_value::<[NormRect; 3]>(v.clone()).ok())
        {
            cfg.tactical.bottom_query_backpack = r;
        }
        if let Some(r) = rois
            .get("bottom_query_neutral")
            .and_then(|v| serde_json::from_value::<NormRect>(v.clone()).ok())
        {
            cfg.tactical.bottom_query_neutral = r.clamp();
        }
    }
    if let Some(opts) = val.get("tactical_opts") {
        if let Some(v) = opts.get("enabled_in_match").and_then(|v| v.as_bool()) {
            cfg.tactical.enabled_in_match = v;
        }
        if let Some(v) = opts.get("minimap_on_right").and_then(|v| v.as_bool()) {
            cfg.tactical.minimap_on_right = v;
        }
        if let Some(v) = opts.get("minimap_simple_bg").and_then(|v| v.as_bool()) {
            cfg.tactical.minimap_simple_bg = v;
        }
        if let Some(v) = opts
            .get("minimap_detector_backend")
            .and_then(|v| serde_json::from_value::<config::MinimapDetectorBackend>(v.clone()).ok())
        {
            cfg.tactical.minimap_detector_backend = v;
        }
        if let Some(v) = opts
            .get("minimap_visual_mode")
            .and_then(|v| serde_json::from_value::<config::MinimapVisualMode>(v.clone()).ok())
        {
            cfg.tactical.minimap_visual_mode = v;
        }
        if let Some(v) = opts
            .get("unit_query_mode")
            .and_then(|v| serde_json::from_value::<UnitQueryPanelMode>(v.clone()).ok())
        {
            cfg.tactical.unit_query_mode = v;
        }
        if let Some(v) = opts.get("map_overlay_opacity").and_then(|v| v.as_f64()) {
            cfg.tactical.map_overlay_opacity = (v as f32).clamp(0.2, 1.0);
        }
        if let Some(mon_val) = opts.get("capture_monitor_index") {
            if mon_val.is_null() {
                cfg.capture_monitor_index = None;
            } else if let Some(idx) = mon_val.as_u64() {
                cfg.capture_monitor_index = Some(idx as usize);
            }
            capture::set_capture_monitor_index(cfg.capture_monitor_index);
        }
    }
}

#[cfg(test)]
mod integration_tests;
