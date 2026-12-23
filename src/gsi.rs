//! Valve Dota 2 Game State Integration (GSI) listener and config installer.
//! Dota 2 sends local JSON snapshots containing game state, team, own hero, and draft data
//! when the current game mode provides it.

use crate::config::Side;
use crate::ocr::DraftPhase;
use crate::storage;
use crate::vpk;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default)]
pub struct SelfLiveHeroState {
    /// Valve GSI's local hero ID, used to load the exact 7.42a base movement speed.
    pub hero_id: Option<u32>,
    pub level: u8,
    pub xpos: f32,
    pub ypos: f32,
    pub has_pos: bool,
    pub alive: bool,
    pub respawn_seconds: u16,
    pub health_percent: u8,
    pub mana_percent: u8,
    pub last_hits: u32,
    pub denies: u32,
    pub gpm: u32,
    pub xpm: u32,
    pub has_bkb: bool,
    pub has_dispel: bool,
    pub has_escape_item: bool,
    pub aghanims_scepter: bool,
    pub aghanims_shard: bool,
    pub tp_ready: bool,
    pub tp_cooldown: u16,
    pub ultimate_ready: bool,
    pub inventory_slugs: Vec<String>,
    /// Active learned ability levels (`ability_name -> level`), used for farming speed modeling.
    pub ability_levels: HashMap<String, u8>,
}

#[derive(Debug, Clone, Default)]
pub struct LiveMapClockState {
    pub clock_time: i32,
    pub paused: bool,
    pub daytime: bool,
    pub nightstalker_night: bool,
    pub roshan_state: String,
    pub radiant_ward_purchase_cd: u16,
    pub dire_ward_purchase_cd: u16,
    /// `building_entity_name -> (health, max_health)`. In live player mode Valve populates
    /// friendly buildings; in replay/spectator mode both teams are populated.
    pub building_hp: HashMap<String, (u32, u32)>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct SpectatorHeroTruth {
    pub hero_id: u32,
    pub side: Option<Side>,
    /// Visual team slot index `0..5` derived from Valve GSI `player0..player9`.
    pub slot_index: Option<u8>,
    pub xpos: f32,
    pub ypos: f32,
    pub alive: bool,
    pub level: u8,
    pub item_slugs: Vec<String>,
    /// True when Valve GSI marks this hero as the currently selected/focused unit in spectator mode.
    pub selected_unit: bool,
    /// Full live-hero state parsed from spectator GSI so the farming route planner can preview
    /// routes for the focused hero during Watch Live / Replay sessions without touching live play.
    pub live_state: SelfLiveHeroState,
}

/// Populated exclusively when Valve GSI sends spectator/replay payloads (`hero.team2`/`team3`).
/// Used by the offline Replay Ground-Truth Benchmark and optional spectator farming-route preview;
/// always empty in live player matches.
#[derive(Debug, Clone, Default)]
pub struct SpectatorGroundTruth {
    pub is_spectator_payload: bool,
    pub heroes: HashMap<u32, SpectatorHeroTruth>,
}

impl SpectatorGroundTruth {
    /// Returns the public hero IDs belonging to `side`, ordered by their visual top-bar slot.
    /// Does not expose any fog-of-war coordinates.
    pub fn team_hero_ids(&self, side: Side) -> Vec<u32> {
        if !self.is_spectator_payload {
            return Vec::new();
        }
        let mut members: Vec<(u8, u32)> = self
            .heroes
            .values()
            .filter(|h| h.side == Some(side) && h.hero_id > 0)
            .map(|h| (h.slot_index.unwrap_or(u8::MAX), h.hero_id))
            .collect();
        members.sort_by_key(|&(slot, hid)| (slot, hid));
        let mut out = Vec::with_capacity(5);
        for (_, hid) in members {
            if !out.contains(&hid) && out.len() < 5 {
                out.push(hid);
            }
        }
        out
    }

    /// Maps visual top-bar slots `0..5` to their public hero IDs on `side`.
    pub fn team_slot_ids(&self, side: Side) -> [Option<u32>; 5] {
        let mut slots = [None; 5];
        if !self.is_spectator_payload {
            return slots;
        }
        let mut overflow = Vec::new();
        let mut members: Vec<(Option<u8>, u32)> = self
            .heroes
            .values()
            .filter(|h| h.side == Some(side) && h.hero_id > 0)
            .map(|h| (h.slot_index, h.hero_id))
            .collect();
        members.sort_by_key(|&(slot, hid)| (slot.unwrap_or(u8::MAX), hid));
        for (slot_opt, hid) in members {
            if let Some(idx) = slot_opt.map(|s| s as usize).filter(|&i| i < 5) {
                if slots[idx].is_none() {
                    slots[idx] = Some(hid);
                    continue;
                }
            }
            overflow.push(hid);
        }
        for hid in overflow {
            if let Some(empty) = slots.iter_mut().find(|s| s.is_none()) {
                *empty = Some(hid);
            }
        }
        slots
    }

    /// Selects a hero to preview in Watch Live / Replay mode:
    /// 1. Explicit `selected_unit == true` hero (clicked or Player Perspective in Dota 2).
    /// 2. Alive hero nearest the minimap camera viewport box (with hysteresis on `prev_hero_id`).
    /// 3. Previously focused alive hero, or highest-farm alive core on `preferred_side`.
    pub fn resolve_preview_hero(
        &self,
        camera_world: Option<[f32; 2]>,
        preferred_side: Side,
        prev_hero_id: Option<u32>,
    ) -> Option<(u32, Side, SelfLiveHeroState)> {
        if !self.is_spectator_payload || self.heroes.is_empty() {
            return None;
        }
        let to_tuple = |h: &SpectatorHeroTruth| -> Option<(u32, Side, SelfLiveHeroState)> {
            let side = h.side?;
            if !h.live_state.has_pos {
                return None;
            }
            Some((h.hero_id, side, h.live_state.clone()))
        };

        // 1. Explicit spectator selection / Player Perspective
        let mut selected: Vec<&SpectatorHeroTruth> = self
            .heroes
            .values()
            .filter(|h| h.selected_unit && h.live_state.has_pos && h.side.is_some())
            .collect();
        selected.sort_by_key(|h| h.hero_id);
        if let Some(sel) = selected.first() {
            return to_tuple(sel);
        }

        // 2. Minimap camera viewport proximity (with hysteresis to avoid jitter when heroes cross)
        let dist2 = |a: [f32; 2], b: [f32; 2]| -> f32 {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            dx * dx + dy * dy
        };
        if let Some(cam) = camera_world {
            if let Some(prev_id) = prev_hero_id {
                if let Some(prev_h) = self.heroes.get(&prev_id) {
                    if prev_h.alive
                        && prev_h.live_state.has_pos
                        && dist2([prev_h.xpos, prev_h.ypos], cam) <= 2400.0 * 2400.0
                    {
                        if let Some(res) = to_tuple(prev_h) {
                            return Some(res);
                        }
                    }
                }
            }
            let closest = self
                .heroes
                .values()
                .filter(|h| h.alive && h.live_state.has_pos && h.side.is_some())
                .map(|h| (h, dist2([h.xpos, h.ypos], cam)))
                .filter(|(_, d2)| *d2 <= 2800.0 * 2800.0)
                .min_by(|a, b| {
                    a.1.total_cmp(&b.1)
                        .then_with(|| a.0.hero_id.cmp(&b.0.hero_id))
                });
            if let Some((h, _)) = closest {
                return to_tuple(h);
            }
        }

        // 3. Keep previous alive hero if camera panned away briefly
        if let Some(prev_id) = prev_hero_id {
            if let Some(prev_h) = self.heroes.get(&prev_id) {
                if prev_h.alive && prev_h.live_state.has_pos {
                    if let Some(res) = to_tuple(prev_h) {
                        return Some(res);
                    }
                }
            }
        }

        // 4. Highest-farm alive hero on preferred_side (or either team)
        let farm_rank = |h: &SpectatorHeroTruth| -> u32 {
            h.live_state
                .last_hits
                .saturating_mul(2)
                .saturating_add(h.live_state.gpm / 10)
                .saturating_add((h.level as u32).saturating_mul(8))
        };
        let pick_best = |side_filter: Option<Side>| -> Option<&SpectatorHeroTruth> {
            self.heroes
                .values()
                .filter(|h| {
                    h.alive
                        && h.live_state.has_pos
                        && h.side.is_some()
                        && side_filter.map(|sf| h.side == Some(sf)).unwrap_or(true)
                })
                .max_by(|a, b| {
                    farm_rank(a)
                        .cmp(&farm_rank(b))
                        .then_with(|| b.hero_id.cmp(&a.hero_id))
                })
        };
        pick_best(Some(preferred_side))
            .or_else(|| pick_best(None))
            .and_then(to_tuple)
    }
}

#[derive(Debug, Clone, Default)]
pub struct GsiSnapshot {
    pub last_seen: Option<Instant>,
    pub game_state: String,
    pub match_id: String,
    pub team: Option<Side>,
    pub player_name: Option<String>,
    pub my_hero_id: Option<u32>,
    pub my_hero_npc: Option<String>,
    /// Populated by Valve in Captains Mode / Spectator / Custom Lobby
    pub draft_rad_picks: Vec<u32>,
    pub draft_dire_picks: Vec<u32>,
    pub draft_bans: Vec<u32>,
    /// Live-match global map clock, daytime, and buildings telemetry
    pub map_clock: LiveMapClockState,
    /// Live-match local player hero coordinates, survival, defensive items, TP & ultimate state
    pub self_hero: SelfLiveHeroState,
    /// Replay/spectator multi-team ground truth (empty in live player matches)
    pub spectator_truth: SpectatorGroundTruth,
    /// Set when the local listener could not bind, so the HUD can explain why GSI is inactive.
    pub listener_error: Option<String>,
}

impl GsiSnapshot {
    pub fn is_fresh(&self) -> bool {
        self.listener_error.is_none()
            && self
                .last_seen
                .map(|t| t.elapsed() < Duration::from_secs(12))
                .unwrap_or(false)
    }

    pub fn draft_phase(&self) -> Option<DraftPhase> {
        if !self.is_fresh() {
            return None;
        }
        match self.game_state.as_str() {
            "DOTA_GAMERULES_STATE_HERO_SELECTION" => Some(DraftPhase::Picking),
            "DOTA_GAMERULES_STATE_STRATEGY_TIME" | "DOTA_GAMERULES_STATE_TEAM_SHOWCASE" => {
                Some(DraftPhase::Strategy)
            }
            // Fresh GSI heartbeat with empty game_state (main menu / lobby) or in-game/post-game
            // explicitly means we are NOT in hero selection!
            _ => Some(DraftPhase::NotDraft),
        }
    }

    pub fn is_in_live_match(&self) -> bool {
        self.is_fresh()
            && matches!(
                self.game_state.as_str(),
                "DOTA_GAMERULES_STATE_GAME_IN_PROGRESS" | "DOTA_GAMERULES_STATE_POST_GAME"
            )
    }

    pub fn is_game_in_progress(&self) -> bool {
        self.is_fresh() && self.game_state == "DOTA_GAMERULES_STATE_GAME_IN_PROGRESS"
    }
}

pub type SharedGsi = Arc<Mutex<GsiSnapshot>>;

/// Installs `gamestate_integration_rosh.cfg` into Dota 2's official `cfg/gamestate_integration` folder.
/// Returns `Ok((path, newly_installed))` if Dota 2 was located.
pub fn ensure_gsi_config_installed(port: u16) -> Result<(PathBuf, bool), String> {
    let dota_dir = vpk::find_dota_dir().ok_or_else(|| "未找到 Dota 2 目录".to_string())?;
    let gsi_dir = dota_dir.join("cfg").join("gamestate_integration");
    fs::create_dir_all(&gsi_dir).map_err(|e| format!("创建 GSI 目录失败: {e}"))?;
    let cfg_path = gsi_dir.join("gamestate_integration_rosh.cfg");
    let content = format!(
        r#""Dota2 Rosh Assistant GSI"
{{
    "uri"           "http://127.0.0.1:{port}/"
    "timeout"       "5.0"
    "buffer"        "0.1"
    "throttle"      "0.2"
    "heartbeat"     "10.0"
    "data"
    {{
        "provider"  "1"
        "map"       "1"
        "player"    "1"
        "hero"      "1"
        "abilities" "1"
        "items"     "1"
        "buildings" "1"
        "draft"     "1"
    }}
}}
"#
    );

    if let Ok(existing) = fs::read_to_string(&cfg_path) {
        if existing.trim() == content.trim() {
            return Ok((cfg_path, false));
        }
    }
    storage::atomic_write(&cfg_path, content.as_bytes())
        .map_err(|e| format!("写入 GSI 配置失败: {e}"))?;
    Ok((cfg_path, true))
}

/// Starts the background localhost HTTP listener for Dota 2 GSI JSON POSTs.
/// Calls `on_phase_change` whenever Dota 2 reports a phase transition so an idle worker wakes immediately.
pub fn spawn_gsi_listener<F>(
    port: u16,
    npc_to_id: HashMap<String, u32>,
    on_phase_change: F,
    on_error: impl Fn(String) + Send + 'static,
) -> SharedGsi
where
    F: Fn(DraftPhase, bool, bool) + Send + 'static,
{
    let shared: SharedGsi = Arc::new(Mutex::new(GsiSnapshot::default()));
    let state_ref = Arc::clone(&shared);

    thread::spawn(move || {
        let addr = format!("127.0.0.1:{}", port);
        let listener = match TcpListener::bind(&addr) {
            Ok(listener) => listener,
            Err(err) => {
                if let Ok(mut snap) = state_ref.lock() {
                    snap.listener_error = Some(format!("无法监听 GSI 端口 {port}: {err}"));
                    snap.last_seen = Some(Instant::now());
                }
                on_error(format!("无法监听 GSI 端口 {port}: {err}"));
                return;
            }
        };
        let mut last_notified: Option<DraftPhase> = None;
        let mut last_game_state = String::new();
        let mut last_match_id = String::new();
        for stream in listener.incoming().flatten() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
            let mut stream = stream;
            if let Some(body) = read_http_post_body(&mut stream) {
                if let Ok(val) = serde_json::from_str::<Value>(&body) {
                    let phase_event = if let Ok(mut snap) = state_ref.lock() {
                        apply_gsi_json(&mut snap, &val, &npc_to_id);
                        let p = snap.draft_phase();
                        let gs_changed = snap.game_state != last_game_state;
                        if gs_changed {
                            last_game_state = snap.game_state.clone();
                        }
                        let match_changed =
                            !snap.match_id.is_empty() && snap.match_id != last_match_id;
                        if match_changed {
                            last_match_id = snap.match_id.clone();
                        }
                        if p != last_notified || gs_changed || match_changed {
                            last_notified = p;
                            p.map(|ph| (ph, snap.is_in_live_match(), snap.is_game_in_progress()))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((p, in_live, in_progress)) = phase_event {
                        on_phase_change(p, in_live, in_progress);
                    }
                }
            }
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK");
        }
    });

    shared
}

fn read_http_post_body(stream: &mut std::net::TcpStream) -> Option<String> {
    const MAX_BODY_BYTES: usize = 512 * 1024;
    const MAX_HEADER_BYTES: usize = 32 * 1024;
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 2048];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;

    loop {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > MAX_BODY_BYTES + MAX_HEADER_BYTES {
            return None;
        }
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                if pos > MAX_HEADER_BYTES {
                    return None;
                }
                header_end = Some(pos + 4);
                let headers = String::from_utf8_lossy(&buf[..pos]);
                for line in headers.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse::<usize>().unwrap_or(0);
                            if content_len > MAX_BODY_BYTES {
                                return None;
                            }
                        }
                    }
                }
            }
        }
        if let Some(he) = header_end {
            if buf.len() >= he + content_len {
                break;
            }
        }
        if buf.len() > MAX_BODY_BYTES + MAX_HEADER_BYTES {
            break;
        }
    }

    let he = header_end?;
    if buf.len() < he {
        return None;
    }
    let body_end = if content_len > 0 {
        (he + content_len).min(buf.len())
    } else {
        buf.len()
    };
    Some(String::from_utf8_lossy(&buf[he..body_end]).to_string())
}

pub fn apply_gsi_json(snap: &mut GsiSnapshot, val: &Value, npc_to_id: &HashMap<String, u32>) {
    snap.last_seen = Some(Instant::now());

    if let Some(map) = val.get("map") {
        if let Some(gs) = map.get("game_state").and_then(|v| v.as_str()) {
            snap.game_state = gs.to_string();
        }
        let incoming_match_id = map
            .get("matchid")
            .and_then(|mid| {
                mid.as_str()
                    .map(|x| x.to_string())
                    .or_else(|| mid.as_u64().map(|n| n.to_string()))
            })
            .filter(|s| !s.is_empty() && s != "0");
        if let Some(mid) = incoming_match_id {
            if !snap.match_id.is_empty() && snap.match_id != mid {
                // Never carry a hero or draft from the previous match into a new one.
                snap.team = None;
                snap.player_name = None;
                snap.my_hero_id = None;
                snap.my_hero_npc = None;
                snap.draft_rad_picks.clear();
                snap.draft_dire_picks.clear();
                snap.draft_bans.clear();
                snap.map_clock = LiveMapClockState::default();
                snap.self_hero = SelfLiveHeroState::default();
                snap.spectator_truth = SpectatorGroundTruth::default();
            }
            snap.match_id = mid;
        }
        if let Some(ct) = map.get("clock_time").and_then(|v| v.as_i64()) {
            snap.map_clock.clock_time = ct as i32;
        }
        if let Some(paused) = map.get("paused").and_then(|v| v.as_bool()) {
            snap.map_clock.paused = paused;
        }
        if let Some(dt) = map.get("daytime").and_then(|v| v.as_bool()) {
            snap.map_clock.daytime = dt;
        }
        if let Some(ns) = map.get("nightstalker_night").and_then(|v| v.as_bool()) {
            snap.map_clock.nightstalker_night = ns;
        }
        if let Some(rs) = map.get("roshan_state").and_then(|v| v.as_str()) {
            snap.map_clock.roshan_state = rs.to_string();
        }
        if let Some(cd) = map
            .get("radiant_ward_purchase_cooldown")
            .and_then(|v| v.as_u64())
        {
            snap.map_clock.radiant_ward_purchase_cd = cd.min(u16::MAX as u64) as u16;
        }
        if let Some(cd) = map
            .get("dire_ward_purchase_cooldown")
            .and_then(|v| v.as_u64())
        {
            snap.map_clock.dire_ward_purchase_cd = cd.min(u16::MAX as u64) as u16;
        }
    } else {
        // Main menu / disconnected heartbeat has no `map` block
        snap.game_state.clear();
        snap.team = None;
        snap.player_name = None;
        snap.my_hero_id = None;
        snap.my_hero_npc = None;
        snap.draft_rad_picks.clear();
        snap.draft_dire_picks.clear();
        snap.draft_bans.clear();
        snap.map_clock = LiveMapClockState::default();
        snap.self_hero = SelfLiveHeroState::default();
        snap.spectator_truth = SpectatorGroundTruth::default();
        return;
    }

    if let Some(player) = val.get("player") {
        if let Some(tn) = player.get("team_name").and_then(|v| v.as_str()) {
            snap.team = match tn.to_lowercase().as_str() {
                "radiant" => Some(Side::Radiant),
                "dire" => Some(Side::Dire),
                _ => snap.team,
            };
        }
        if let Some(nm) = player.get("name").and_then(|v| v.as_str()) {
            if !nm.trim().is_empty() {
                snap.player_name = Some(nm.to_string());
            }
        }
        if let Some(lh) = player.get("last_hits").and_then(|v| v.as_u64()) {
            snap.self_hero.last_hits = lh.min(u32::MAX as u64) as u32;
        }
        if let Some(dn) = player.get("denies").and_then(|v| v.as_u64()) {
            snap.self_hero.denies = dn.min(u32::MAX as u64) as u32;
        }
        if let Some(gpm) = player.get("gpm").and_then(|v| v.as_u64()) {
            snap.self_hero.gpm = gpm.min(u32::MAX as u64) as u32;
        }
        if let Some(xpm) = player.get("xpm").and_then(|v| v.as_u64()) {
            snap.self_hero.xpm = xpm.min(u32::MAX as u64) as u32;
        }
    }

    if let Some(hero) = val.get("hero") {
        // Detect spectator/replay multi-team payload (`hero.team2` / `hero.team3`)
        if hero.get("team2").is_some() || hero.get("team3").is_some() {
            parse_spectator_ground_truth(snap, val, npc_to_id);
        } else {
            snap.spectator_truth.is_spectator_payload = false;
            snap.spectator_truth.heroes.clear();
            let mut hid = hero
                .get("id")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32)
                .filter(|&n| n > 0);
            snap.my_hero_npc = None;
            if let Some(nm) = hero.get("name").and_then(|v| v.as_str()) {
                if !nm.is_empty() {
                    snap.my_hero_npc = Some(nm.to_string());
                    if hid.is_none() {
                        hid = npc_to_id.get(nm).copied();
                    }
                }
            }
            snap.my_hero_id = hid;
            snap.self_hero.hero_id = hid;
            parse_self_live_hero(
                &mut snap.self_hero,
                hero,
                val.get("items"),
                val.get("abilities"),
            );
        }
    } else {
        // GSI omits the hero block while the local player has no selected hero.
        // Clear the previous value instead of treating it as the current player.
        snap.my_hero_id = None;
        snap.my_hero_npc = None;
        snap.self_hero = SelfLiveHeroState::default();
        snap.spectator_truth = SpectatorGroundTruth::default();
    }

    // Parse optional `buildings` block (friendly towers in live player mode; all towers in replay)
    if let Some(buildings) = val.get("buildings").and_then(|v| v.as_object()) {
        snap.map_clock.building_hp.clear();
        for team_key in ["radiant", "dire"] {
            if let Some(team_obj) = buildings.get(team_key).and_then(|v| v.as_object()) {
                for (bname, bval) in team_obj {
                    let hp = bval.get("health").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    let max_hp =
                        bval.get("max_health").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    snap.map_clock
                        .building_hp
                        .insert(bname.clone(), (hp, max_hp));
                }
            }
        }
    }

    // Parse optional `draft` block (sent in Captains Mode / Spectator / Lobby)
    if let Some(draft_value) = val.get("draft") {
        let mut rad = Vec::new();
        let mut dire = Vec::new();
        let mut bans = Vec::new();
        if let Some(draft) = draft_value.as_object() {
            for (team_key, target_picks) in [("team2", &mut rad), ("team3", &mut dire)] {
                if let Some(obj) = draft.get(team_key).and_then(|v| v.as_object()) {
                    for i in 0..10 {
                        let pick_id = obj
                            .get(&format!("pick{}_id", i))
                            .and_then(|v| v.as_u64())
                            .map(|n| n as u32)
                            .filter(|&n| n > 0)
                            .or_else(|| {
                                obj.get(&format!("pick{}_class", i))
                                    .and_then(|v| v.as_str())
                                    .and_then(|c| {
                                        npc_to_id
                                            .get(&format!("npc_dota_hero_{}", c))
                                            .or_else(|| npc_to_id.get(c))
                                            .copied()
                                    })
                            });
                        if let Some(id) = pick_id {
                            if !target_picks.contains(&id) {
                                target_picks.push(id);
                            }
                        }
                        let ban_id = obj
                            .get(&format!("ban{}_id", i))
                            .and_then(|v| v.as_u64())
                            .map(|n| n as u32)
                            .filter(|&n| n > 0)
                            .or_else(|| {
                                obj.get(&format!("ban{}_class", i))
                                    .and_then(|v| v.as_str())
                                    .and_then(|c| {
                                        npc_to_id
                                            .get(&format!("npc_dota_hero_{}", c))
                                            .or_else(|| npc_to_id.get(c))
                                            .copied()
                                    })
                            });
                        if let Some(id) = ban_id {
                            if !bans.contains(&id) {
                                bans.push(id);
                            }
                        }
                    }
                }
            }
        }
        // The draft object is authoritative. An empty object means the current payload no
        // longer contains draft data and must clear the previous snapshot.
        snap.draft_rad_picks = rad;
        snap.draft_dire_picks = dire;
        snap.draft_bans = bans;
    }
}

fn parse_self_live_hero(
    out: &mut SelfLiveHeroState,
    hero: &Value,
    items: Option<&Value>,
    abilities: Option<&Value>,
) {
    out.level = hero
        .get("level")
        .and_then(|v| v.as_u64())
        .map(|n| n.min(30) as u8)
        .unwrap_or(out.level);
    if let (Some(x), Some(y)) = (
        hero.get("xpos").and_then(|v| v.as_f64()),
        hero.get("ypos").and_then(|v| v.as_f64()),
    ) {
        out.xpos = x as f32;
        out.ypos = y as f32;
        out.has_pos = true;
    }
    if let Some(alive) = hero.get("alive").and_then(|v| v.as_bool()) {
        out.alive = alive;
    }
    out.respawn_seconds = hero
        .get("respawn_seconds")
        .and_then(|v| v.as_u64())
        .map(|n| n.min(u16::MAX as u64) as u16)
        .unwrap_or(0);
    if let Some(hp) = hero.get("health_percent").and_then(|v| v.as_u64()) {
        out.health_percent = hp.min(100) as u8;
    }
    if let Some(mp) = hero.get("mana_percent").and_then(|v| v.as_u64()) {
        out.mana_percent = mp.min(100) as u8;
    }
    if let Some(scepter) = hero.get("aghanims_scepter").and_then(|v| v.as_bool()) {
        out.aghanims_scepter = scepter;
    }
    if let Some(shard) = hero.get("aghanims_shard").and_then(|v| v.as_bool()) {
        out.aghanims_shard = shard;
    }

    if let Some(items_obj) = items.and_then(|v| v.as_object()) {
        let mut slugs = Vec::new();
        let mut has_bkb = false;
        let mut has_dispel = false;
        let mut has_escape = false;
        let mut tp_ready = false;
        let mut tp_cd = 0u16;

        for (slot_key, item_val) in items_obj {
            let Some(name) = item_val.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            if name == "empty" || name.is_empty() {
                continue;
            }
            let slug = name.strip_prefix("item_").unwrap_or(name).to_string();
            let is_active_slot =
                slot_key.starts_with("slot") || slot_key == "teleport0" || slot_key == "neutral0";
            if slot_key == "teleport0" || slug == "tpscroll" || slug.starts_with("travel_boots") {
                let cd = item_val
                    .get("cooldown")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
                    .min(u16::MAX as u64) as u16;
                let can_cast = item_val
                    .get("can_cast")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(cd == 0);
                if can_cast && cd == 0 {
                    tp_ready = true;
                    tp_cd = 0;
                } else if !tp_ready {
                    tp_cd = cd;
                }
            }
            if is_active_slot {
                match slug.as_str() {
                    "black_king_bar" => {
                        has_bkb = true;
                        has_dispel = true;
                    }
                    "manta" | "cyclone" | "wind_waker" | "lotus_orb" | "satanic" | "disperser"
                    | "guardian_greaves" => {
                        has_dispel = true;
                    }
                    "blink" | "overwhelming_blink" | "swift_blink" | "arcane_blink"
                    | "force_staff" | "hurricane_pike" | "glimmer_cape" | "invis_sword"
                    | "silver_edge" | "ghost" | "ethereal_blade" | "aeon_disk" => {
                        has_escape = true;
                    }
                    _ => {}
                }
                slugs.push(slug);
            }
        }
        out.inventory_slugs = slugs;
        out.has_bkb = has_bkb;
        out.has_dispel = has_dispel;
        out.has_escape_item = has_escape;
        out.tp_ready = tp_ready;
        out.tp_cooldown = tp_cd;
    }

    if let Some(ab_obj) = abilities.and_then(|v| v.as_object()) {
        let mut ult_ready = false;
        let mut ab_levels = HashMap::new();
        for ab_val in ab_obj.values() {
            let lvl = ab_val.get("level").and_then(|v| v.as_u64()).unwrap_or(0);
            if lvl > 0 {
                if let Some(name) = ab_val.get("name").and_then(|v| v.as_str()) {
                    if !name.is_empty() {
                        ab_levels.insert(name.to_string(), lvl.min(u8::MAX as u64) as u8);
                    }
                }
            }
            let is_ult = ab_val
                .get("ultimate")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if is_ult {
                let cd = ab_val.get("cooldown").and_then(|v| v.as_u64()).unwrap_or(0);
                let can_cast = ab_val
                    .get("can_cast")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(cd == 0);
                if lvl > 0 && cd == 0 && can_cast {
                    ult_ready = true;
                }
            }
        }
        out.ultimate_ready = ult_ready;
        out.ability_levels = ab_levels;
    }
}

fn parse_spectator_ground_truth(
    snap: &mut GsiSnapshot,
    val: &Value,
    npc_to_id: &HashMap<String, u32>,
) {
    snap.my_hero_id = None;
    snap.my_hero_npc = None;
    snap.self_hero = SelfLiveHeroState::default();
    snap.spectator_truth.is_spectator_payload = true;
    snap.spectator_truth.heroes.clear();
    let Some(hero_root) = val.get("hero").and_then(|v| v.as_object()) else {
        return;
    };
    let player_root = val.get("player").and_then(|v| v.as_object());
    let items_root = val.get("items").and_then(|v| v.as_object());
    let abilities_root = val.get("abilities").and_then(|v| v.as_object());

    for (team_key, side) in [("team2", Side::Radiant), ("team3", Side::Dire)] {
        let Some(team_heroes) = hero_root.get(team_key).and_then(|v| v.as_object()) else {
            continue;
        };
        let team_players = player_root
            .and_then(|m| m.get(team_key))
            .and_then(|v| v.as_object());
        let team_items = items_root
            .and_then(|m| m.get(team_key))
            .and_then(|v| v.as_object());
        let team_abilities = abilities_root
            .and_then(|m| m.get(team_key))
            .and_then(|v| v.as_object());

        for (player_key, hval) in team_heroes {
            let mut hid = hval
                .get("id")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32)
                .filter(|&n| n > 0);
            if hid.is_none() {
                if let Some(nm) = hval.get("name").and_then(|v| v.as_str()) {
                    hid = npc_to_id.get(nm).copied();
                }
            }
            let Some(hero_id) = hid else {
                continue;
            };
            let mut live_state = SelfLiveHeroState {
                hero_id: Some(hero_id),
                alive: true,
                level: 1,
                ..Default::default()
            };
            let p_items_val = team_items.and_then(|ti| ti.get(player_key));
            let p_abilities_val = team_abilities.and_then(|ta| ta.get(player_key));
            parse_self_live_hero(&mut live_state, hval, p_items_val, p_abilities_val);
            if let Some(pval) = team_players.and_then(|tp| tp.get(player_key)) {
                if let Some(lh) = pval.get("last_hits").and_then(|v| v.as_u64()) {
                    live_state.last_hits = lh.min(u32::MAX as u64) as u32;
                }
                if let Some(dn) = pval.get("denies").and_then(|v| v.as_u64()) {
                    live_state.denies = dn.min(u32::MAX as u64) as u32;
                }
                if let Some(gpm) = pval.get("gpm").and_then(|v| v.as_u64()) {
                    live_state.gpm = gpm.min(u32::MAX as u64) as u32;
                }
                if let Some(xpm) = pval.get("xpm").and_then(|v| v.as_u64()) {
                    live_state.xpm = xpm.min(u32::MAX as u64) as u32;
                }
            }

            let selected_unit = hval
                .get("selected_unit")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let xpos = live_state.xpos;
            let ypos = live_state.ypos;
            let alive = live_state.alive;
            let level = live_state.level;

            let mut item_slugs = Vec::new();
            if let Some(p_items) = p_items_val.and_then(|v| v.as_object()) {
                for iv in p_items.values() {
                    if let Some(nm) = iv.get("name").and_then(|v| v.as_str()) {
                        if nm != "empty" && !nm.is_empty() {
                            item_slugs.push(nm.strip_prefix("item_").unwrap_or(nm).to_string());
                        }
                    }
                }
            }

            let slot_index = player_key
                .strip_prefix("player")
                .and_then(|s| s.parse::<u8>().ok())
                .map(|raw_idx| match side {
                    Side::Radiant => raw_idx,
                    Side::Dire => {
                        if raw_idx >= 5 {
                            raw_idx - 5
                        } else {
                            raw_idx
                        }
                    }
                })
                .filter(|&i| i < 5);

            snap.spectator_truth.heroes.insert(
                hero_id,
                SpectatorHeroTruth {
                    hero_id,
                    side: Some(side),
                    slot_index,
                    xpos,
                    ypos,
                    alive,
                    level,
                    item_slugs,
                    selected_unit,
                    live_state,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_gsi_payload() {
        let mut snap = GsiSnapshot::default();
        let mut map = HashMap::new();
        map.insert("npc_dota_hero_primal_beast".to_string(), 137);
        let raw: Value = serde_json::json!({
            "map": { "game_state": "DOTA_GAMERULES_STATE_STRATEGY_TIME", "matchid": "910000001" },
            "player": { "name": "Wind", "team_name": "dire" },
            "hero": { "id": 137, "name": "npc_dota_hero_primal_beast" }
        });
        apply_gsi_json(&mut snap, &raw, &map);
        assert_eq!(snap.draft_phase(), Some(DraftPhase::Strategy));
        assert_eq!(snap.team, Some(Side::Dire));
        assert_eq!(snap.my_hero_id, Some(137));
        assert_eq!(snap.player_name.as_deref(), Some("Wind"));
    }

    #[test]
    fn clears_stale_hero_when_payload_has_no_hero_or_new_match() {
        let mut snap = GsiSnapshot::default();
        let mut map = HashMap::new();
        map.insert("npc_dota_hero_primal_beast".to_string(), 137);

        let first: Value = serde_json::json!({
            "map": { "game_state": "DOTA_GAMERULES_STATE_HERO_SELECTION", "matchid": "100" },
            "player": { "name": "Wind", "team_name": "dire" },
            "hero": { "id": 137, "name": "npc_dota_hero_primal_beast" }
        });
        apply_gsi_json(&mut snap, &first, &map);
        assert_eq!(snap.my_hero_id, Some(137));

        let missing_hero: Value = serde_json::json!({
            "map": { "game_state": "DOTA_GAMERULES_STATE_HERO_SELECTION", "matchid": "100" },
            "player": { "name": "Wind", "team_name": "dire" }
        });
        apply_gsi_json(&mut snap, &missing_hero, &map);
        assert_eq!(snap.my_hero_id, None);

        let next_match: Value = serde_json::json!({
            "map": { "game_state": "DOTA_GAMERULES_STATE_HERO_SELECTION", "matchid": "101" },
            "player": { "name": "Wind", "team_name": "dire" }
        });
        apply_gsi_json(&mut snap, &next_match, &map);
        assert_eq!(snap.my_hero_id, None);
        assert!(snap.draft_rad_picks.is_empty());
        assert!(snap.draft_dire_picks.is_empty());
        assert!(snap.draft_bans.is_empty());
    }

    #[test]
    fn empty_draft_object_clears_previous_picks_and_bans() {
        let mut snap = GsiSnapshot {
            last_seen: Some(Instant::now()),
            game_state: "DOTA_GAMERULES_STATE_HERO_SELECTION".to_string(),
            match_id: "100".to_string(),
            draft_rad_picks: vec![1, 2],
            draft_dire_picks: vec![3],
            draft_bans: vec![4],
            ..Default::default()
        };
        let map = HashMap::new();
        let raw: Value = serde_json::json!({
            "map": { "game_state": "DOTA_GAMERULES_STATE_HERO_SELECTION", "matchid": "100" },
            "draft": {}
        });
        apply_gsi_json(&mut snap, &raw, &map);
        assert!(snap.draft_rad_picks.is_empty());
        assert!(snap.draft_dire_picks.is_empty());
        assert!(snap.draft_bans.is_empty());
    }

    #[test]
    fn parses_live_player_telemetry_items_abilities_and_buildings() {
        let mut snap = GsiSnapshot::default();
        let map = HashMap::new();
        let raw: Value = serde_json::json!({
            "map": {
                "game_state": "DOTA_GAMERULES_STATE_GAME_IN_PROGRESS",
                "matchid": "920000001",
                "clock_time": 1140,
                "paused": true,
                "daytime": false
            },
            "player": {
                "name": "Wind",
                "team_name": "radiant",
                "last_hits": 214,
                "denies": 14,
                "gpm": 725,
                "xpm": 810
            },
            "hero": {
                "id": 1,
                "name": "npc_dota_hero_antimage",
                "level": 15,
                "xpos": -3200,
                "ypos": -1800,
                "alive": true,
                "health_percent": 82,
                "mana_percent": 65,
                "aghanims_scepter": false,
                "aghanims_shard": true
            },
            "items": {
                "slot0": { "name": "item_bfury" },
                "slot1": { "name": "item_manta" },
                "slot2": { "name": "item_black_king_bar" },
                "teleport0": { "name": "item_tpscroll", "can_cast": true, "cooldown": 0 }
            },
            "abilities": {
                "ability1": { "name": "antimage_blink", "level": 4, "ultimate": false, "can_cast": true, "cooldown": 0 },
                "ability3": { "name": "antimage_mana_void", "level": 2, "ultimate": true, "can_cast": true, "cooldown": 0 }
            },
            "buildings": {
                "radiant": {
                    "dota_goodguys_tower1_bot": { "health": 1200, "max_health": 1800 }
                }
            }
        });
        apply_gsi_json(&mut snap, &raw, &map);
        assert!(snap.is_in_live_match());
        assert_eq!(snap.map_clock.clock_time, 1140);
        assert!(snap.map_clock.paused);
        assert!(!snap.map_clock.daytime);
        assert_eq!(snap.self_hero.level, 15);
        assert_eq!(snap.self_hero.last_hits, 214);
        assert_eq!(snap.self_hero.denies, 14);
        assert_eq!(snap.self_hero.gpm, 725);
        assert_eq!(snap.self_hero.xpm, 810);
        assert!(snap.self_hero.aghanims_shard);
        assert!(!snap.self_hero.aghanims_scepter);
        assert_eq!(
            snap.self_hero.ability_levels.get("antimage_blink"),
            Some(&4)
        );
        assert!(snap.self_hero.has_pos);
        assert!((snap.self_hero.xpos + 3200.0).abs() < 1e-3);
        assert!(snap.self_hero.has_bkb);
        assert!(snap.self_hero.has_dispel);
        assert!(snap.self_hero.tp_ready);
        assert!(snap.self_hero.ultimate_ready);
        assert_eq!(
            snap.map_clock.building_hp.get("dota_goodguys_tower1_bot"),
            Some(&(1200, 1800))
        );
    }

    #[test]
    fn parses_spectator_replay_ground_truth_payload() {
        let mut snap = GsiSnapshot::default();
        let mut map = HashMap::new();
        map.insert("npc_dota_hero_axe".to_string(), 2);
        let raw: Value = serde_json::json!({
            "map": {
                "game_state": "DOTA_GAMERULES_STATE_GAME_IN_PROGRESS",
                "matchid": "920000002",
                "clock_time": 720,
                "daytime": true
            },
            "hero": {
                "team3": {
                    "player5": {
                        "id": 2,
                        "name": "npc_dota_hero_axe",
                        "xpos": 1200,
                        "ypos": -450,
                        "alive": true,
                        "level": 10
                    }
                }
            },
            "items": {
                "team3": {
                    "player5": {
                        "slot0": { "name": "item_blink" },
                        "slot1": { "name": "item_blade_mail" }
                    }
                }
            }
        });
        apply_gsi_json(&mut snap, &raw, &map);
        assert!(snap.spectator_truth.is_spectator_payload);
        let axe = snap.spectator_truth.heroes.get(&2).expect("axe truth");
        assert_eq!(axe.side, Some(Side::Dire));
        assert!((axe.xpos - 1200.0).abs() < 1e-3);
        assert!(axe.item_slugs.contains(&"blink".to_string()));
        assert!(axe.live_state.has_pos);
        assert!(axe
            .live_state
            .inventory_slugs
            .contains(&"blink".to_string()));

        let preview = snap
            .spectator_truth
            .resolve_preview_hero(None, Side::Radiant, None)
            .expect("spectator preview hero");
        assert_eq!(preview.0, 2);
        assert_eq!(preview.1, Side::Dire);
    }

    #[test]
    fn spectator_preview_prefers_selected_unit_then_camera_proximity() {
        let mut snap = GsiSnapshot::default();
        let map = HashMap::new();
        let raw: Value = serde_json::json!({
            "map": {
                "game_state": "DOTA_GAMERULES_STATE_GAME_IN_PROGRESS",
                "matchid": "920000003",
                "clock_time": 900,
                "daytime": true
            },
            "player": {
                "team2": {
                    "player0": { "last_hits": 180, "gpm": 650 },
                    "player1": { "last_hits": 40, "gpm": 320 }
                },
                "team3": {
                    "player5": { "last_hits": 160, "gpm": 610 }
                }
            },
            "hero": {
                "team2": {
                    "player0": { "id": 1, "name": "npc_dota_hero_antimage", "xpos": -1500, "ypos": -3400, "alive": true, "level": 14, "selected_unit": false },
                    "player1": { "id": 5, "name": "npc_dota_hero_crystal_maiden", "xpos": -4000, "ypos": -4000, "alive": true, "level": 9, "selected_unit": true }
                },
                "team3": {
                    "player5": { "id": 48, "name": "npc_dota_hero_luna", "xpos": 1200, "ypos": 3500, "alive": true, "level": 14, "selected_unit": false }
                }
            }
        });
        apply_gsi_json(&mut snap, &raw, &map);
        let picked = snap
            .spectator_truth
            .resolve_preview_hero(Some([-1500.0, -3400.0]), Side::Radiant, None)
            .expect("selected unit wins");
        assert_eq!(picked.0, 5);
        assert_eq!(picked.1, Side::Radiant);
        assert_eq!(picked.2.last_hits, 40);

        // Without selected_unit, camera box near Dire Luna picks Luna
        snap.spectator_truth
            .heroes
            .get_mut(&5)
            .unwrap()
            .selected_unit = false;
        let by_cam = snap
            .spectator_truth
            .resolve_preview_hero(Some([1300.0, 3400.0]), Side::Radiant, None)
            .expect("camera proximity");
        assert_eq!(by_cam.0, 48);
        assert_eq!(by_cam.1, Side::Dire);

        // Public team roster and visual slot mapping follow player0..4 / player5..9 order
        assert_eq!(
            snap.spectator_truth.team_hero_ids(Side::Radiant),
            vec![1, 5]
        );
        assert_eq!(snap.spectator_truth.team_hero_ids(Side::Dire), vec![48]);
        assert_eq!(
            snap.spectator_truth.team_slot_ids(Side::Radiant),
            [Some(1), Some(5), None, None, None]
        );
        assert_eq!(
            snap.spectator_truth.team_slot_ids(Side::Dire),
            [Some(48), None, None, None, None]
        );
    }
}
