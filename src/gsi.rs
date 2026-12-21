//! Official Valve Dota 2 Game State Integration (GSI) listener & auto-config installer.
//! 100% official & VAC-safe: Dota 2 itself POSTs local JSON snapshots of game_state, team,
//! own hero, and (when in CM/spectator/lobby) full draft picks & bans.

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
    F: Fn(DraftPhase) + Send + 'static,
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
                        if p != last_notified || gs_changed {
                            last_notified = p;
                            p
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(p) = phase_event {
                        on_phase_change(p);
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
            }
            snap.match_id = mid;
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
    }

    if let Some(hero) = val.get("hero") {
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
    } else {
        // GSI omits the hero block while the local player has no selected hero.
        // Clear the previous value instead of treating it as the current player.
        snap.my_hero_id = None;
        snap.my_hero_npc = None;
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
}
