use super::*;

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum IpcKind {
    HudReady,
    DragHud,
    MinimizeHud,
    ExitApp,
    ToggleMonitoring,
    RefreshMetaSnapshot,
    SetBracket,
    OpenCalibration,
    ScanNow,
    SetPlayerName,
    SetMyHero,
    RequestBuilds,
    OpenD2ptWindow,
    OpenStratzCounterGuide,
    ResetDraft,
    RefreshLibrary,
    SetSidePref,
    SetPrimaryRole,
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
    CalAutoAspect,
    CalRecapture,
    CalOpenFile,
    CalTest,
    CalTestTactical,
    CalSave,
    #[serde(other)]
    Unknown,
}

fn parse_ipc_body(body: &str) -> Option<(IpcKind, serde_json::Value)> {
    let value = serde_json::from_str::<serde_json::Value>(body).ok()?;
    let kind = serde_json::from_value(value.get("type")?.clone()).ok()?;
    Some((kind, value))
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
            state.recompute_draft_from_snapshot();
            state.push_hud(host);
        }
        IpcKind::DragHud => {
            if let Some(h) = &host.hud {
                let _ = h.window.drag_window();
            }
        }
        IpcKind::MinimizeHud => {
            state.manual_hud_pinned = false;
            if state.current_phase == DraftPhase::NotDraft && host.cal.is_none() {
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
        IpcKind::RefreshMetaSnapshot => {
            state.trigger_snapshot_refresh(worker_tx, true);
            state.push_hud(host);
        }
        IpcKind::SetBracket => {
            let b = val
                .get("bracket")
                .and_then(|v| v.as_str())
                .unwrap_or("DIVINE")
                .trim()
                .to_ascii_uppercase();
            if !b.is_empty() && b != state.config.bracket_id {
                state.config.bracket_id = b.clone();
                let _ = state.config.save();
                state.apply_snapshot_bracket_priors();
                state.recompute_draft_from_snapshot();
                state.status_message = format!("已切换离线分段矩阵：{} (<1ms)", b);
                state.push_hud(host);
            }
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
                state.trigger_builds_if_ready(worker_tx, None);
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
            state.trigger_builds_if_ready(worker_tx, pos);
            state.push_hud(host);
        }
        IpcKind::OpenD2ptWindow => {
            if let Some(url) = state
                .build_advice
                .as_ref()
                .map(|a| a.d2pt_url.clone())
                .filter(|u| !u.is_empty())
            {
                if let Err(err) = open_external_https_url(&url) {
                    state.status_message = err;
                    state.push_hud(host);
                }
            }
        }
        IpcKind::OpenStratzCounterGuide => {
            let hid = val.get("hero_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let pos = val.get("position").and_then(|v| v.as_u64()).unwrap_or(2) as u8;
            let eid = val.get("enemy_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            if hid > 0 {
                let url = if eid > 0 {
                    format!(
                        "https://stratz.com/heroes/{}/guides?positionId=POSITION_{}&againstHeroId={}",
                        hid, pos, eid
                    )
                } else {
                    format!(
                        "https://stratz.com/heroes/{}/guides?positionId=POSITION_{}",
                        hid, pos
                    )
                };
                if let Err(err) = open_external_https_url(&url) {
                    state.status_message = err;
                    state.push_hud(host);
                }
            }
        }
        IpcKind::ResetDraft => {
            state.reset_draft(worker_tx);
            state.push_hud(host);
        }
        IpcKind::RefreshLibrary => {
            state.status_message = "正在更新英雄库、头像模板与离线快照...".to_string();
            state.trigger_snapshot_refresh(worker_tx, true);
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
            state.recompute_draft_from_snapshot();
            state.push_hud(host);
        }
        IpcKind::SetPrimaryRole => {
            if let Some(pos_id) = val.get("position").and_then(|v| v.as_u64()) {
                if let Some(pos) = Position::from_pos_id(pos_id as u8) {
                    if state.config.primary_role != pos.pos_id() {
                        state.config.primary_role = pos.pos_id();
                        let _ = state.config.save();
                        let _ =
                            worker_tx.send(WorkerCmd::UpdateConfig(Box::new(state.config.clone())));
                    }
                    state.push_hud(host);
                }
            }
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
                state.recompute_draft_from_snapshot();
                state.push_hud(host);
            }
        }
        IpcKind::RemoveBan => {
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if hid > 0 {
                state.manual_ban_added.retain(|&x| x != hid);
                state.manual_ban_removed.insert(hid);
                state.status_message = format!("已移出禁用列表：{}", state.hero_db.hero_name(hid));
                state.recompute_draft_from_snapshot();
                state.push_hud(host);
            }
        }
        IpcKind::SetManualHero => {
            let side = val.get("side").and_then(|x| x.as_str()).unwrap_or("ally");
            let pos = val.get("position").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
            let hid = val.get("hero_id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if let (Some(p), true) = (Position::from_pos_id(pos), hid > 0) {
                if side == "ally" {
                    for slot in &mut state.manual_ally_slots {
                        if *slot == Some(hid) {
                            *slot = None;
                        }
                    }
                    state.manual_ally_cleared[p.index()] = false;
                    state.manual_ally_slots[p.index()] = Some(hid);
                } else {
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
                state.recompute_draft_from_snapshot();
                state.trigger_builds_if_ready(worker_tx, None);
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
                state.recompute_draft_from_snapshot();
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
                state.recompute_draft_from_snapshot();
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
                state.recompute_draft_from_snapshot();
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
                state.recompute_draft_from_snapshot();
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
        IpcKind::CalAutoAspect => {
            apply_rois_from_json(&val, &mut state.config);
            let (w, h) = state
                .cal_snapshot
                .as_ref()
                .map(|im| im.dimensions())
                .unwrap_or_else(|| {
                    let m = capture::active_monitor_info();
                    (m.width, m.height)
                });
            state.config.reset_rois_for_resolution(w, h);
            let aspect = w as f32 / h.max(1) as f32;
            let hint = format!(
                "已按当前分辨率 {}×{} (比例 {:.2}:1) 自动适配全部选人与局内框，确认后点“保存并生效”。",
                w, h, aspect
            );
            if let Some(c) = &host.cal {
                push_calibration_state(
                    &c.webview,
                    &state.config,
                    state.cal_snapshot.as_ref(),
                    None,
                    Some(&hint),
                );
            }
        }
        IpcKind::CalRecapture => {
            apply_rois_from_json(&val, &mut state.config);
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
        IpcKind::CalTestTactical => {
            apply_rois_from_json(&val, &mut state.config);
            if let Some(img) = &state.cal_snapshot {
                let matcher = PortraitMatcher::load_all();
                let mut ingame_rad_res = Vec::with_capacity(5);
                let mut ingame_dire_res = Vec::with_capacity(5);
                let mut rad_ids: Vec<u32> = Vec::new();
                let mut dire_ids: Vec<u32> = Vec::new();

                for i in 0..5 {
                    let cr =
                        capture::crop_norm(img, state.config.tactical.ingame_radiant_topbar[i]);
                    let mr = matcher.match_ingame_topbar_slot(
                        &cr,
                        state.config.inner_crop_ratio,
                        state.config.match_threshold,
                        state.config.match_margin,
                    );
                    if let MatchOutcome::Matched { hero_id, .. } = mr {
                        if !rad_ids.contains(&hero_id) {
                            rad_ids.push(hero_id);
                        }
                    }
                    ingame_rad_res.push(format_match(&mr, &state.hero_db));

                    let cd = capture::crop_norm(img, state.config.tactical.ingame_dire_topbar[i]);
                    let md = matcher.match_ingame_topbar_slot(
                        &cd,
                        state.config.inner_crop_ratio,
                        state.config.match_threshold,
                        state.config.match_margin,
                    );
                    if let MatchOutcome::Matched { hero_id, .. } = md {
                        if !dire_ids.contains(&hero_id) {
                            dire_ids.push(hero_id);
                        }
                    }
                    ingame_dire_res.push(format_match(&md, &state.hero_db));
                }

                // Minimap detection preview (uses configured ONNX/ZNCC backend + visual mode)
                let mm_raw = capture::crop_norm(img, state.config.tactical.minimap_rect);
                let mm_img = image::imageops::resize(
                    &mm_raw,
                    288,
                    288,
                    image::imageops::FilterType::Triangle,
                );
                let bg_name = if state.config.tactical.minimap_simple_bg {
                    "map_overview_minimal_7.42a.png"
                } else {
                    "map_overview_7.42a.png"
                };
                let bg_path = AppConfig::cache_dir().join(bg_name);
                let backdrop = image::open(&bg_path).ok().map(|im| im.to_rgba8());
                let backend_tag = match state.config.tactical.minimap_detector_backend {
                    config::MinimapDetectorBackend::NeuralOnnx => "ONNX",
                    config::MinimapDetectorBackend::LegacyZncc => "ZNCC",
                };
                let minimap_summary = if let Ok(geom) =
                    map_data::load_or_extract_map_geometry(false)
                {
                    if !dire_ids.is_empty() {
                        let mut tracker = minimap_tracker::MinimapTracker::new(
                            Side::Radiant,
                            &dire_ids,
                            state.config.tactical.minimap_visual_mode,
                            state.config.tactical.minimap_icon_px,
                            &geom,
                            bg_path.exists().then_some(bg_path.as_path()),
                        );
                        tracker
                            .set_detector_backend(state.config.tactical.minimap_detector_backend);
                        if !rad_ids.is_empty() {
                            tracker.set_ally_hero_ids(&rad_ids);
                        }
                        let frame = tracker.process_minimap_frame(&mm_img, &geom, 600);
                        let names: Vec<String> = frame
                            .detections
                            .iter()
                            .filter_map(|d| d.hero_id.map(|id| state.hero_db.hero_name(id)))
                            .collect();
                        if !names.is_empty() {
                            format!("{backend_tag}: 识别 {} ({})", names.len(), names.join("/"))
                        } else if !frame.anonymous_enemy_clusters.is_empty() {
                            format!(
                                "{backend_tag}: {} 个敌方目标点",
                                frame.anonymous_enemy_clusters.len()
                            )
                        } else {
                            format!("{backend_tag}: 未检出敌方图标")
                        }
                    } else if let Ok(nn) = minimap_nn::NeuralMinimapEngine::global() {
                        let peaks = nn
                            .detect_peaks(&mm_img, backdrop.as_ref(), 0.06, 12)
                            .unwrap_or_default();
                        format!("{backend_tag}: 检测到 {} 个小地图图标峰", peaks.len())
                    } else {
                        format!("{backend_tag}: 顶栏未检出英雄")
                    }
                } else if let Ok(nn) = minimap_nn::NeuralMinimapEngine::global() {
                    let peaks = nn
                        .detect_peaks(&mm_img, backdrop.as_ref(), 0.06, 12)
                        .unwrap_or_default();
                    format!(
                        "{backend_tag}: 检测到 {} 个图标峰（缺地图缓存）",
                        peaks.len()
                    )
                } else {
                    "小地图引擎未就绪".to_string()
                };

                // Unit query panel portrait & item slot test
                let mut candidate_ids: Vec<u32> =
                    rad_ids.iter().chain(dire_ids.iter()).copied().collect();
                if candidate_ids.is_empty() {
                    candidate_ids = state.hero_db.heroes.keys().copied().collect();
                }
                let inspector = enemy_items::EnemyItemInspector::load_for_enemies(
                    state.config.tactical.unit_query_mode,
                    &candidate_ids,
                );
                let item_db = ItemDb::load_from_cache();
                let fmt_item = |r: NormRect| -> String {
                    let crop = capture::crop_norm(img, r);
                    match inspector.match_item_slot(&crop) {
                        Some((slug, sc)) => {
                            let (zh_name, _) = item_db.display_by_slug(&slug);
                            format!("{} {:.2}", zh_name, sc)
                        }
                        None => "空".to_string(),
                    }
                };
                let (port_rect, item_rects, bp_rects, neut_rect) =
                    match state.config.tactical.unit_query_mode {
                        UnitQueryPanelMode::SideQueryPanel => (
                            state.config.tactical.side_query_portrait,
                            state.config.tactical.side_query_items.to_vec(),
                            Vec::new(),
                            None,
                        ),
                        UnitQueryPanelMode::BottomConsole => (
                            state.config.tactical.bottom_query_portrait,
                            state.config.tactical.bottom_query_items.to_vec(),
                            state.config.tactical.bottom_query_backpack.to_vec(),
                            Some(state.config.tactical.bottom_query_neutral),
                        ),
                    };
                let q_port_crop = capture::crop_norm(img, port_rect);
                let q_port_res = match inspector.detect_inspected_enemy(&q_port_crop) {
                    Some((hid, sc)) => format!("{} {:.2}", state.hero_db.hero_name(hid), sc),
                    None => "未检出".to_string(),
                };
                let q_items_res: Vec<String> = item_rects.into_iter().map(fmt_item).collect();
                let q_bp_res: Vec<String> = bp_rects.into_iter().map(fmt_item).collect();
                let q_neut_res = neut_rect.map(fmt_item).unwrap_or_default();
                let item_hits = q_items_res
                    .iter()
                    .chain(q_bp_res.iter())
                    .filter(|s| s.as_str() != "空")
                    .count()
                    + usize::from(!q_neut_res.is_empty() && q_neut_res != "空");

                let res = serde_json::json!({
                    "ingame_rad_heroes": ingame_rad_res,
                    "ingame_dire_heroes": ingame_dire_res,
                    "minimap_result": minimap_summary,
                    "query_portrait": q_port_res,
                    "query_items": q_items_res,
                    "query_backpack": q_bp_res,
                    "query_neutral": q_neut_res,
                });
                let hint = format!(
                    "局内测试完成 · 顶栏识别 天辉 {}/5 夜魇 {}/5 · {} · 查询栏装备命中 {} 格",
                    rad_ids.len(),
                    dire_ids.len(),
                    minimap_summary,
                    item_hits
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

#[cfg(test)]
mod tests {
    use super::{parse_ipc_body, IpcKind};

    #[test]
    fn parses_known_and_unknown_ipc_kinds() {
        let known = parse_ipc_body(r#"{"type":"hud_ready"}"#);
        assert_eq!(known.map(|(kind, _)| kind), Some(IpcKind::HudReady));

        let bracket = parse_ipc_body(r#"{"type":"set_bracket","bracket":"ANCIENT"}"#);
        assert_eq!(bracket.map(|(kind, _)| kind), Some(IpcKind::SetBracket));

        let snap = parse_ipc_body(r#"{"type":"refresh_meta_snapshot"}"#);
        assert_eq!(
            snap.map(|(kind, _)| kind),
            Some(IpcKind::RefreshMetaSnapshot)
        );

        assert_eq!(
            parse_ipc_body(r#"{"type":"cal_test_tactical"}"#).map(|(k, _)| k),
            Some(IpcKind::CalTestTactical)
        );
        assert_eq!(
            parse_ipc_body(r#"{"type":"cal_auto_aspect"}"#).map(|(k, _)| k),
            Some(IpcKind::CalAutoAspect)
        );
        assert_eq!(
            parse_ipc_body(r#"{"type":"set_primary_role","position":3}"#).map(|(k, _)| k),
            Some(IpcKind::SetPrimaryRole)
        );

        let unknown = parse_ipc_body(r#"{"type":"future_message"}"#);
        assert_eq!(unknown.map(|(kind, _)| kind), Some(IpcKind::Unknown));
        assert!(parse_ipc_body(r#"{"message":"missing type"}"#).is_none());
    }
}
