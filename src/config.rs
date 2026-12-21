use crate::diagnostics;
use crate::storage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Position {
    Safe = 1,
    Mid = 2,
    Off = 3,
    SoftSupport = 4,
    HardSupport = 5,
}

impl Position {
    pub const ALL: [Position; 5] = [
        Position::Safe,
        Position::Mid,
        Position::Off,
        Position::SoftSupport,
        Position::HardSupport,
    ];

    pub fn pos_id(self) -> u8 {
        self as u8
    }

    pub fn index(self) -> usize {
        (self as usize) - 1
    }

    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Position::Safe),
            1 => Some(Position::Mid),
            2 => Some(Position::Off),
            3 => Some(Position::SoftSupport),
            4 => Some(Position::HardSupport),
            _ => None,
        }
    }

    pub fn from_pos_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Position::Safe),
            2 => Some(Position::Mid),
            3 => Some(Position::Off),
            4 => Some(Position::SoftSupport),
            5 => Some(Position::HardSupport),
            _ => None,
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Position::Safe => "优势路",
            Position::Mid => "中路",
            Position::Off => "劣势路",
            Position::SoftSupport => "辅助",
            Position::HardSupport => "纯辅助",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Radiant,
    Dire,
}

impl Side {
    pub fn opposite(self) -> Self {
        match self {
            Side::Radiant => Side::Dire,
            Side::Dire => Side::Radiant,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SidePref {
    #[default]
    Auto,
    Radiant,
    Dire,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl NormRect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn clamp(self) -> Self {
        let w = self.w.clamp(0.005, 1.0);
        let h = self.h.clamp(0.005, 1.0);
        let x = self.x.clamp(0.0, 1.0 - w);
        let y = self.y.clamp(0.0, 1.0 - h);
        Self { x, y, w, h }
    }

    pub fn to_pixels(self, img_w: u32, img_h: u32) -> (u32, u32, u32, u32) {
        let r = self.clamp();
        let x = (r.x * img_w as f32).round() as u32;
        let y = (r.y * img_h as f32).round() as u32;
        let w = ((r.w * img_w as f32).round() as u32)
            .max(1)
            .min(img_w.saturating_sub(x));
        let h = ((r.h * img_h as f32).round() as u32)
            .max(1)
            .min(img_h.saturating_sub(y));
        (x, y, w, h)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// STRATZ bracketIds query value. Default: DIVINE (超凡)
    pub bracket_id: String,
    /// Primary recommended role (1..=5). Default: 2 (中路)
    pub primary_role: u8,
    /// Secondary recommended role (1..=5). Default: 1 (优势路)
    pub secondary_role: u8,
    /// Player side preference
    pub side_pref: SidePref,
    /// Player name/ID shown above the hero portrait, used to identify the user's slot.
    pub player_name: String,
    /// Background screen capture interval in ms
    pub scan_interval_ms: u64,
    /// Minimum ZNCC similarity score [0..1] to recognize a hero portrait
    pub match_threshold: f32,
    /// Minimum score gap over 2nd best match (relaxed if top score is high)
    pub match_margin: f32,
    /// Consecutive identical detections required before committing a slot
    pub debounce_frames: u8,
    /// Outer margin cropped away from each portrait slot before matching
    pub inner_crop_ratio: f32,
    /// Whether HUD defaults to showing only STRATZ-qualified heroes
    pub only_qualified: bool,
    /// Automatically sync detected draft into embedded STRATZ page
    pub auto_sync_stratz: bool,
    /// Automatically scan Dota 2 Hero Grid for banned/grayed-out heroes during Picking
    pub auto_detect_bans: bool,
    /// Local port for official Valve Dota 2 Game State Integration (GSI)
    pub gsi_port: u16,
    /// Show STRATZ window on startup
    pub stratz_visible_on_start: bool,
    /// Favorite hero IDs highlighted in recommendations
    pub favorite_heroes: Vec<u32>,
    /// Optional user-defined role overrides per heroId (e.g. [2, 1])
    pub role_overrides: HashMap<u32, Vec<u8>>,
    /// Normalized ROIs for Radiant (left) 5 hero portraits on 16:9 draft top bar
    pub radiant_portraits: [NormRect; 5],
    /// Normalized ROIs for Dire (right) 5 hero portraits on 16:9 draft top bar
    pub dire_portraits: [NormRect; 5],
    /// Normalized ROIs for Radiant 5 ranked-role text labels directly under portraits
    pub radiant_roles: [NormRect; 5],
    /// Normalized ROIs for Dire 5 ranked-role text labels directly under portraits
    pub dire_roles: [NormRect; 5],
    /// Optional saved HUD window position and size
    pub hud_x: Option<i32>,
    pub hud_y: Option<i32>,
    pub hud_w: u32,
    pub hud_h: u32,
    pub hud_opacity: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        let (radiant_portraits, dire_portraits, radiant_roles, dire_roles) =
            default_16x9_draft_rois();
        Self {
            bracket_id: "DIVINE".to_string(),
            primary_role: Position::Mid.pos_id(),
            secondary_role: Position::Safe.pos_id(),
            side_pref: SidePref::Auto,
            player_name: "WIND".to_string(),
            scan_interval_ms: 450,
            match_threshold: 0.46,
            match_margin: 0.03,
            debounce_frames: 2,
            inner_crop_ratio: 0.07,
            only_qualified: true,
            auto_sync_stratz: true,
            auto_detect_bans: true,
            gsi_port: 41937,
            stratz_visible_on_start: false,
            favorite_heroes: Vec::new(),
            role_overrides: HashMap::new(),
            radiant_portraits,
            dire_portraits,
            radiant_roles,
            dire_roles,
            hud_x: None,
            hud_y: None,
            hud_w: 452,
            hud_h: 680,
            hud_opacity: 0.94,
        }
    }
}

/// Standard 16:9 Dota 2 Hero Selection (Draft) top-bar normalized slot presets,
/// measured directly from a real full-screen 16:9 in-game Dota 2 screenshot (2000x1125)
/// plus Ranked Roles role-label offset ratios.
/// Note: player slot order is lobby-assigned (NOT always Pos 1..5); ally positions
/// are read from the role label strip directly beneath player names via Windows OCR.
pub fn default_16x9_draft_rois() -> ([NormRect; 5], [NormRect; 5], [NormRect; 5], [NormRect; 5]) {
    // Exact full-screen 16:9 measurements (matches 1920x1080, 2560x1440, 3840x2160):
    // - Player color bar: y=0.000..0.0044 (skipped cleanly by starting port_y=0.0044!)
    // - Radiant (left 5): x starts 0.1110, card w=0.0580, stride=0.0646
    // - Dire (right 5):   x starts 0.5730, card w=0.0580, stride=0.0646
    // - Portrait card:    y=0.0044..0.0649 (h=0.0605, exact full hero face)
    // - Role label row:   y=0.0940..0.1190 (below player name in Ranked Roles)
    let slot_w = 0.0580;
    let slot_step = 0.0646;
    let port_y = 0.0044;
    let port_h = 0.0605;
    let role_y = 0.0940;
    let role_h = 0.0250;

    let rad_start_x = 0.1110;
    let dire_start_x = 0.5730;

    let mut rad_p = [NormRect::new(0.0, 0.0, slot_w, port_h); 5];
    let mut dir_p = [NormRect::new(0.0, 0.0, slot_w, port_h); 5];
    let mut rad_r = [NormRect::new(0.0, 0.0, slot_w, role_h); 5];
    let mut dir_r = [NormRect::new(0.0, 0.0, slot_w, role_h); 5];

    for i in 0..5 {
        let rx = rad_start_x + i as f32 * slot_step;
        let dx = dire_start_x + i as f32 * slot_step;
        rad_p[i] = NormRect::new(rx, port_y, slot_w, port_h);
        dir_p[i] = NormRect::new(dx, port_y, slot_w, port_h);
        rad_r[i] = NormRect::new(rx, role_y, slot_w, role_h);
        dir_r[i] = NormRect::new(dx, role_y, slot_w, role_h);
    }

    (rad_p, dir_p, rad_r, dir_r)
}

impl AppConfig {
    pub fn app_data_dir() -> PathBuf {
        if let Some(proj) =
            directories::ProjectDirs::from("local", "dota2rosh", "dota2-rosh-assistant")
        {
            let dir = proj.data_local_dir().to_path_buf();
            let _ = fs::create_dir_all(&dir);
            return dir;
        }
        let fallback = PathBuf::from("data");
        let _ = fs::create_dir_all(&fallback);
        fallback
    }

    pub fn config_path() -> PathBuf {
        Self::app_data_dir().join("config.json")
    }

    pub fn templates_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("templates");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    pub fn vpk_templates_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("vpk_templates");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    pub fn selection_templates_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("selection_templates");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    pub fn custom_templates_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("custom_templates");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    pub fn cache_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("cache");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    pub fn webview_profile_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("webview_profile");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        match fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<AppConfig>(&text) {
                Ok(cfg) => return cfg,
                Err(err) => {
                    diagnostics::warn("配置文件解析失败", err);
                    let backup = path.with_file_name("config.json.bak");
                    if let Ok(backup_text) = fs::read_to_string(&backup) {
                        if let Ok(cfg) = serde_json::from_str::<AppConfig>(&backup_text) {
                            let _ = storage::atomic_write(&path, backup_text.as_bytes());
                            diagnostics::info("配置文件已从备份恢复", backup.display());
                            return cfg;
                        }
                    }
                }
            },
            Err(err) => {
                if err.kind() != std::io::ErrorKind::NotFound {
                    diagnostics::warn("读取配置文件失败", err);
                }
            }
        }
        let cfg = Self::default();
        let _ = cfg.save();
        cfg
    }

    pub fn save(&self) -> Result<(), String> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        storage::atomic_write_with_backup(&path, json.as_bytes()).map_err(|e| e.to_string())
    }

    pub fn stratz_url(&self) -> String {
        let bracket = if self.bracket_id.trim().is_empty() {
            "DIVINE"
        } else {
            self.bracket_id.trim()
        };
        format!("https://stratz.com/rosh/analysis?bracketIds={}", bracket)
    }

    pub fn reset_rois_to_default(&mut self) {
        let (rp, dp, rr, dr) = default_16x9_draft_rois();
        self.radiant_portraits = rp;
        self.dire_portraits = dp;
        self.radiant_roles = rr;
        self.dire_roles = dr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_config_gets_default_player_name() {
        let cfg: AppConfig = serde_json::from_str(
            r#"{
                "bracket_id": "DIVINE",
                "primary_role": 2,
                "secondary_role": 1,
                "side_pref": "auto"
            }"#,
        )
        .expect("legacy config should remain readable");
        assert_eq!(cfg.player_name, "WIND");
    }
}
