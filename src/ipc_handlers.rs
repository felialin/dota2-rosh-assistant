use super::*;

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum IpcKind {
    StratzAuth,
    StratzStatus,
    StratzState,
    HudReady,
    DragHud,
    MinimizeHud,
    ExitApp,
    ToggleMonitoring,
    ToggleStratzWindow,
    OpenCalibration,
    ScanNow,
    OpenStratzLogin,
    OpenStratzApiVerify,
    ReloadStratzRosh,
    MaximizeStratzWindow,
    SetPlayerName,
    SetMyHero,
    RequestBuilds,
    OpenD2ptWindow,
    OpenStratzCounterGuide,
    ResetDraft,
    RefreshLibrary,
    SetSidePref,
    SetOnlyQualified,
    ToggleFavorite,
    AddManualBan,
    RemoveBan,
    SetManualHero,
    ClearManualSlot,
    PinEnemyPosition,
    UnpinEnemyPosition,
    SwapEnemyPositions,
    RememberCustomTemplate,
    CalReady,
    CalClose,
    CalResetDefault,
    CalRecapture,
    CalOpenFile,
    CalTest,
    CalSave,
    D2ptReport,
    D2ptVsStats,
    StratzGuideStats,
    #[serde(other)]
    Unknown,
}

fn parse_ipc_body(body: &str) -> Option<(IpcKind, serde_json::Value)> {
    let value = serde_json::from_str::<serde_json::Value>(body).ok()?;
    let kind = serde_json::from_value(value.get("type")?.clone()).ok()?;
    Some((kind, value))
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

pub(crate) fn handle_stratz_ipc(
    body: String,
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    state: &mut AppState,
    host: &mut WebViewHost,
) {
    let Some((msg_type, val)) = parse_ipc_body(&body) else {
        return;
    };
    match msg_type {
        IpcKind::StratzAuth => {
            apply_auth_state(&val, elwt, proxy, state, host);
            state.push_hud(host);
        }
        IpcKind::StratzStatus => {
            if let Some(m) = val.get("message").and_then(|v| v.as_str()) {
                state.status_message = m.to_string();
                state.push_hud(host);
            }
        }
        IpcKind::StratzState => {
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
                for (i, raw) in rad_recs.iter().take(5).enumerate() {
                    if let Ok(list) = serde_json::from_value::<Vec<RecHero>>(raw.clone()) {
                        state.stratz_rad_recs[i] = list;
                    }
                }
            }
            if let Some(dire_recs) = val.pointer("/dire/recs").and_then(|v| v.as_array()) {
                for (i, raw) in dire_recs.iter().take(5).enumerate() {
                    if let Ok(list) = serde_json::from_value::<Vec<RecHero>>(raw.clone()) {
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
pub(crate) fn handle_hud_ipc(
    body: String,
    elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    state: &mut AppState,
    host: &mut WebViewHost,
    worker_tx: &Sender<WorkerCmd>,
    tray: &Option<TrayHandle>,
) -> bool {
    let Some((msg_type, val)) = parse_ipc_body(&body) else {
        return false;
    };
    match msg_type {
        IpcKind::HudReady => {
            host.hud_heroes_sent = false;
            host.last_hud_json.clear();
            state.push_hud(host);
        }
        IpcKind::DragHud => {
            if let Some(h) = &host.hud {
                let _ = h.window.drag_window();
            }
        }
        IpcKind::MinimizeHud => {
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
        IpcKind::ExitApp => {
            host.save_hud_position(&mut state.config);
            let _ = state.config.save();
            return true;
        }
        IpcKind::ToggleMonitoring => {
            state.monitoring = !state.monitoring;
            let _ = worker_tx.send(WorkerCmd::SetMonitoring(state.monitoring));
            state.status_message = if state.monitoring {
                "已恢复自动识别".to_string()
            } else {
                "已暂停自动识别".to_string()
            };
            state.push_hud(host);
        }
        IpcKind::ToggleStratzWindow => {
            toggle_stratz_window(elwt, proxy, host, state);
        }
        IpcKind::OpenCalibration => {
            if let Err(e) = open_calibration(elwt, proxy, host, state) {
                state.status_message = e;
                state.push_hud(host);
            }
        }
        IpcKind::ScanNow => {
            let _ = worker_tx.send(WorkerCmd::ScanOnce);
            state.status_message = "已触发立即扫描".to_string();
            state.push_hud(host);
        }
        IpcKind::OpenStratzLogin => {
            state.stratz_visible = true;
            host.ensure_stratz(elwt, &state.config, proxy, true);
            state.push_hud(host);
        }
        IpcKind::OpenStratzApiVerify => {
            state.stratz_visible = true;
            host.ensure_stratz(elwt, &state.config, proxy, true);
            if let Some(s) = &host.stratz {
                let _ = s.webview.load_url("https://api.stratz.com/graphql");
            }
            state.status_message = "请在可见窗口完成验证，完成后点「刷新 Rosh」".to_string();
            state.push_hud(host);
        }
        IpcKind::ReloadStratzRosh => {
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
        IpcKind::MaximizeStratzWindow => {
            state.stratz_visible = true;
            host.ensure_stratz(elwt, &state.config, proxy, true);
            if let Some(s) = &host.stratz {
                s.window.set_maximized(!s.window.is_maximized());
                s.window.set_focus();
            }
            state.push_hud(host);
        }
        IpcKind::SetPlayerName => {
            let name = val
                .get("player_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if name != state.config.player_name {
                state.config.player_name = name.clone();
                let _ = state.config.save();
                let _ = worker_tx.send(WorkerCmd::UpdateConfig(Box::new(state.config.clone())));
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
        IpcKind::SetMyHero => {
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
        IpcKind::RequestBuilds => {
            let pos = val
                .get("position")
                .and_then(|v| v.as_u64())
                .and_then(|v| Position::from_pos_id(v as u8));
            state.trigger_builds_if_ready(elwt, proxy, host, worker_tx, pos);
            state.push_hud(host);
        }
        IpcKind::OpenD2ptWindow => {
            state.pending_stratz_guides.clear();
            state.d2pt_visible = true;
            let url = state
                .build_advice
                .as_ref()
                .map(|a| a.d2pt_url.clone())
                .unwrap_or_default();
            host.ensure_d2pt(elwt, proxy, &url, true);
        }
        IpcKind::OpenStratzCounterGuide => {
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
        IpcKind::ResetDraft => {
            state.reset_draft(worker_tx, host);
            state.push_hud(host);
        }
        IpcKind::RefreshLibrary => {
            state.status_message = "正在从 OpenDota 更新英雄库与头像...".to_string();
            state.push_hud(host);
            let _ = worker_tx.send(WorkerCmd::RefreshLibrary(false));
        }
        IpcKind::SetSidePref => {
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
        IpcKind::SetOnlyQualified => {
            let v = val.get("value").and_then(|x| x.as_bool()).unwrap_or(true);
            state.config.only_qualified = v;
            let _ = state.config.save();
            state.push_hud(host);
        }
        IpcKind::ToggleFavorite => {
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
        IpcKind::AddManualBan => {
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
        IpcKind::RemoveBan => {
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if hid > 0 {
                state.manual_ban_added.retain(|&x| x != hid);
                state.manual_ban_removed.insert(hid);
                state.status_message = format!("已移出禁用列表：{}", state.hero_db.hero_name(hid));
                state.sync_stratz_if_changed(host, false);
                state.push_hud(host);
            }
        }
        IpcKind::SetManualHero => {
            let side = val.get("side").and_then(|x| x.as_str()).unwrap_or("ally");
            let pos = val.get("position").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if let (Some(p), true) = (Position::from_pos_id(pos), hid > 0) {
                if side == "ally" {
                    // Remove duplicate if already placed in another ally slot
                    for slot in &mut state.manual_ally_slots {
                        if *slot == Some(hid) {
                            *slot = None;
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
        IpcKind::ClearManualSlot => {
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
        IpcKind::PinEnemyPosition => {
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
        IpcKind::UnpinEnemyPosition => {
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
        IpcKind::SwapEnemyPositions => {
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
        IpcKind::RememberCustomTemplate => {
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_cal_ipc(
    body: String,
    _elwt: &EventLoopWindowTarget<UserEvent>,
    proxy: &EventLoopProxy<UserEvent>,
    state: &mut AppState,
    host: &mut WebViewHost,
    worker_tx: &Sender<WorkerCmd>,
    tactical_tx: &Sender<TacticalCmd>,
    tray: &Option<TrayHandle>,
) {
    let Some((msg_type, val)) = parse_ipc_body(&body) else {
        return;
    };
    match msg_type {
        IpcKind::CalReady => {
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
        IpcKind::CalClose => {
            host.drop_cal(state);
            maybe_auto_sleep(host, state, worker_tx, tray);
        }
        IpcKind::CalResetDefault => {
            state.config.reset_rois_to_default();
            state.config.tactical = TacticalConfig::default();
            if let Some(c) = &host.cal {
                push_calibration_state(
                    &c.webview,
                    &state.config,
                    state.cal_snapshot.as_ref(),
                    None,
                    Some("已恢复 16:9 选人与局内默认预设框，确认后请点“保存并生效”。"),
                );
            }
        }
        IpcKind::CalRecapture => {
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
        IpcKind::CalOpenFile => {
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
        IpcKind::CalTest => {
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
        IpcKind::CalSave => {
            apply_rois_from_json(&val, &mut state.config);
            let _ = state.config.save();
            let _ = worker_tx.send(WorkerCmd::UpdateConfig(Box::new(state.config.clone())));
            let _ = worker_tx.send(WorkerCmd::ResetDebouncer);
            let _ = tactical_tx.send(TacticalCmd::UpdateConfig(Box::new(state.config.clone())));
            if host.tactical.is_some() {
                host.drop_tactical_overlay();
                if state.tactical_mode != TacticalHudMode::Hidden {
                    host.ensure_tactical_overlay(
                        &state.config,
                        proxy,
                        state.tactical_click_through,
                    );
                    state.push_tactical_overlay(host);
                }
            }
            state.status_message = "校准框选（含局内战术 ROI）已保存并生效".to_string();
            host.drop_cal(state);
            state.push_hud(host);
            maybe_auto_sleep(host, state, worker_tx, tray);
        }
        _ => {}
    }
}

pub(crate) fn handle_d2pt_ipc(
    body: String,
    state: &mut AppState,
    host: &mut WebViewHost,
    worker_tx: &Sender<WorkerCmd>,
    tray: &Option<TrayHandle>,
) {
    if let Some((msg_type, val)) = parse_ipc_body(&body) {
        if msg_type == IpcKind::D2ptReport {
            let request_id = val.get("request_id").and_then(|v| v.as_u64()).unwrap_or(0);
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
                            let pos_enum =
                                Position::from_pos_id(adv.position).unwrap_or(Position::Mid);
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
                state.push_hud(host);
            }
        } else if msg_type == IpcKind::D2ptVsStats {
            let request_id = val.get("request_id").and_then(|v| v.as_u64()).unwrap_or(0);
            let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            let hid = val.get("hero_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let pos = val.get("position").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
            let mut next_stratz_url: Option<String> = None;
            if let Some(adv) = &mut state.build_advice {
                if adv.request_id == request_id && adv.hero_id == hid && adv.position == pos {
                    if ok {
                        if let Ok(vs_rep) = serde_json::from_value::<D2ptVsStatsReport>(val.clone())
                        {
                            let mut sparse: Vec<(u32, bool, u8, u32)> = vs_rep
                                .per_enemy
                                .iter()
                                .filter(|s| !s.is_pair && (s.matches < 5 || !s.wins_only))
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
                "本局最高胜率出装已就绪（含 D2PT 胜局对抗 · 已释放网页内存）".to_string()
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
            state.push_hud(host);
        } else if msg_type == IpcKind::StratzGuideStats {
            let request_id = val.get("request_id").and_then(|v| v.as_u64()).unwrap_or(0);
            let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            let hid = val.get("hero_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let eid = val.get("enemy_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let matches = val.get("matches").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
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
                            let vs = adv.vs_stats.get_or_insert_with(D2ptVsStatsReport::default);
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
                maybe_auto_sleep(host, state, worker_tx, tray);
            }
            state.push_hud(host);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_ipc_body, IpcKind};

    #[test]
    fn parses_known_and_unknown_ipc_kinds() {
        let known = parse_ipc_body(r#"{"type":"hud_ready"}"#);
        assert_eq!(known.map(|(kind, _)| kind), Some(IpcKind::HudReady));

        let unknown = parse_ipc_body(r#"{"type":"future_message"}"#);
        assert_eq!(unknown.map(|(kind, _)| kind), Some(IpcKind::Unknown));
        assert!(parse_ipc_body(r#"{"message":"missing type"}"#).is_none());
    }
}
