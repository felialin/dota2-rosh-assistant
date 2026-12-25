use crate::diagnostics;
use crate::storage;
pub use rosh_core::types::{Position, Side, TacticalHudMode, TARGET_DOTA_PATCH};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UnitQueryPanelMode {
    /// Default (zero control disruption): uncheck "Unit query overrides hero control console"
    /// (`dota_hud_new_query_panel 0`), showing 6 main items in a non-intrusive side panel.
    #[default]
    SideQueryPanel,
    /// Optional compatibility mode (`dota_hud_new_query_panel 1`): bottom console override
    /// displaying 6 main items + 3 backpack slots + neutral slot.
    BottomConsole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MinimapVisualMode {
    /// Recommended: enable "Always show hero icons on minimap" (`dota_minimap_always_draw_hero_icons 1`).
    #[default]
    HeroIcons,
    /// Fallback: directional arrows with distinct 10-slot player colors.
    ColoredArrows,
    /// Degraded fallback: directional arrows with simplified red/green colors (count-only).
    SimpleRedGreenArrows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MinimapDetectorBackend {
    /// Pure-Rust `tract-onnx` Option A neural detector + zero-shot Siamese Re-ID (default).
    #[default]
    NeuralOnnx,
    /// Legacy hand-crafted alpha-masked ZNCC template matcher (kept for A/B benchmarking & fallback).
    LegacyZncc,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TacticalConfig {
    /// Enable lightweight live-match tactical overlay when GSI enters `GAME_IN_PROGRESS`.
    pub enabled_in_match: bool,
    /// False = bottom-left minimap (default); true = bottom-right minimap.
    pub minimap_on_right: bool,
    pub minimap_visual_mode: MinimapVisualMode,
    /// Minimap hero icon recognition backend (`neural_onnx` default vs `legacy_zncc`).
    pub minimap_detector_backend: MinimapDetectorBackend,
    /// True = simple minimap background (`dota_minimap_simple_background 1`).
    pub minimap_simple_bg: bool,
    /// Optional calibrated minimap hero icon diameter in pixels (at capture scale).
    pub minimap_icon_px: Option<f32>,
    pub unit_query_mode: UnitQueryPanelMode,
    /// Click-through overlay by default (`WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`).
    pub overlay_click_through: bool,
    /// Visual opacity multiplier for the minimap-coincident vector overlay (0.2..=1.0).
    pub map_overlay_opacity: f32,
    /// Normalized ROI for the in-game minimap (16:9 bottom-left default; 1:1 overlay target).
    pub minimap_rect: NormRect,
    /// Normalized ROIs for in-game top-bar hero portraits (distinct from draft top-bar).
    pub ingame_radiant_topbar: [NormRect; 5],
    pub ingame_dire_topbar: [NormRect; 5],
    /// Side query panel ROIs (`dota_hud_new_query_panel 0`, right edge of screen).
    pub side_query_portrait: NormRect,
    pub side_query_items: [NormRect; 6],
    /// Bottom console override ROIs (`dota_hud_new_query_panel 1`).
    pub bottom_query_portrait: NormRect,
    pub bottom_query_items: [NormRect; 6],
    pub bottom_query_backpack: [NormRect; 3],
    pub bottom_query_neutral: NormRect,
}

impl Default for TacticalConfig {
    fn default() -> Self {
        let (ingame_radiant_topbar, ingame_dire_topbar) = default_16x9_ingame_topbar_rois();
        let (side_query_portrait, side_query_items) = default_16x9_side_query_rois();
        let (
            bottom_query_portrait,
            bottom_query_items,
            bottom_query_backpack,
            bottom_query_neutral,
        ) = default_16x9_bottom_query_rois();
        Self {
            enabled_in_match: true,
            minimap_on_right: false,
            minimap_visual_mode: MinimapVisualMode::HeroIcons,
            minimap_detector_backend: MinimapDetectorBackend::NeuralOnnx,
            minimap_simple_bg: true,
            minimap_icon_px: None,
            unit_query_mode: UnitQueryPanelMode::SideQueryPanel,
            overlay_click_through: true,
            map_overlay_opacity: 0.75,
            minimap_rect: default_16x9_minimap_rect(false),
            ingame_radiant_topbar,
            ingame_dire_topbar,
            side_query_portrait,
            side_query_items,
            bottom_query_portrait,
            bottom_query_items,
            bottom_query_backpack,
            bottom_query_neutral,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudAnchor {
    Left,
    Center,
    Right,
}

/// Adapts a normalized 16:9 Dota 2 Panorama HUD rectangle to arbitrary display aspect ratios
/// (16:9, 16:10, 21:9, 32:9). Dota 2 Panorama scales HUD elements uniformly by `screen_h / 1080`,
/// so vertical ratios stay invariant while horizontal offsets scale by `(16/9) / (W/H)` relative
/// to each element's anchor edge (left, center, or right).
pub fn adapt_16x9_rect_to_aspect(
    r: NormRect,
    screen_w: u32,
    screen_h: u32,
    anchor: HudAnchor,
) -> NormRect {
    let aspect = (screen_w.max(1) as f32) / (screen_h.max(1) as f32);
    let k = ((16.0 / 9.0) / aspect).clamp(0.42, 1.35);
    let w = r.w * k;
    let x = match anchor {
        HudAnchor::Left => r.x * k,
        HudAnchor::Center => 0.5 + (r.x - 0.5) * k,
        HudAnchor::Right => {
            let right_margin = (1.0 - (r.x + r.w)) * k;
            1.0 - right_margin - w
        }
    };
    NormRect::new(x, r.y, w, r.h).clamp()
}

pub fn default_minimap_rect_for_resolution(
    screen_w: u32,
    screen_h: u32,
    on_right: bool,
) -> NormRect {
    let base = default_16x9_minimap_rect(on_right);
    let anchor = if on_right {
        HudAnchor::Right
    } else {
        HudAnchor::Left
    };
    adapt_16x9_rect_to_aspect(base, screen_w, screen_h, anchor)
}

pub fn default_ingame_topbar_rois_for_resolution(
    screen_w: u32,
    screen_h: u32,
) -> ([NormRect; 5], [NormRect; 5]) {
    let (rad, dire) = default_16x9_ingame_topbar_rois();
    (
        rad.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
        dire.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
    )
}

pub fn default_side_query_rois_for_resolution(
    screen_w: u32,
    screen_h: u32,
) -> (NormRect, [NormRect; 6]) {
    let (port, items) = default_16x9_side_query_rois();
    (
        adapt_16x9_rect_to_aspect(port, screen_w, screen_h, HudAnchor::Right),
        items.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Right)),
    )
}

pub fn default_bottom_query_rois_for_resolution(
    screen_w: u32,
    screen_h: u32,
) -> (NormRect, [NormRect; 6], [NormRect; 3], NormRect) {
    let (port, items, bp, neut) = default_16x9_bottom_query_rois();
    (
        adapt_16x9_rect_to_aspect(port, screen_w, screen_h, HudAnchor::Center),
        items.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
        bp.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
        adapt_16x9_rect_to_aspect(neut, screen_w, screen_h, HudAnchor::Center),
    )
}

pub fn default_draft_rois_for_resolution(
    screen_w: u32,
    screen_h: u32,
) -> ([NormRect; 5], [NormRect; 5], [NormRect; 5], [NormRect; 5]) {
    let (rp, dp, rr, dr) = default_16x9_draft_rois();
    (
        rp.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
        dp.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
        rr.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
        dr.map(|r| adapt_16x9_rect_to_aspect(r, screen_w, screen_h, HudAnchor::Center)),
    )
}

impl TacticalConfig {
    pub fn reset_rois_for_resolution(&mut self, screen_w: u32, screen_h: u32) {
        self.minimap_rect =
            default_minimap_rect_for_resolution(screen_w, screen_h, self.minimap_on_right);
        let (ir, id) = default_ingame_topbar_rois_for_resolution(screen_w, screen_h);
        self.ingame_radiant_topbar = ir;
        self.ingame_dire_topbar = id;
        let (sp, si) = default_side_query_rois_for_resolution(screen_w, screen_h);
        self.side_query_portrait = sp;
        self.side_query_items = si;
        let (bp, bi, bb, bn) = default_bottom_query_rois_for_resolution(screen_w, screen_h);
        self.bottom_query_portrait = bp;
        self.bottom_query_items = bi;
        self.bottom_query_backpack = bb;
        self.bottom_query_neutral = bn;
    }
}

/// Default 16:9 Dota 2 Reborn minimap normalized rectangle (standard 244x244 @ 1080p).
/// Adjustable in F10 Calibration for "Extra Large Minimap" (280x280) or custom scaling.
pub fn default_16x9_minimap_rect(on_right: bool) -> NormRect {
    let w = 244.0 / 1920.0;
    let h = 244.0 / 1080.0;
    let x = if on_right { 1.0 - w } else { 0.0 };
    let y = 1.0 - h;
    NormRect::new(x, y, w, h)
}

/// Default 16:9 Dota 2 `7.42a` in-game top-bar hero portrait slots.
/// Derived from Valve `dota_hud_top_bar.vcss_c` (`width:66px`, `margin:-4px` -> `step:62px`)
/// and pixel-verified on live 16:9 4K Dota 2 `7.42a` (`y=10..78px`, right below the 10px top
/// player color strip and above the green HP bar).
pub fn default_16x9_ingame_topbar_rois() -> ([NormRect; 5], [NormRect; 5]) {
    let slot_w = 62.0 / 1920.0;
    let slot_step = 62.0 / 1920.0;
    let y = 5.0 / 1080.0;
    let h = 34.0 / 1080.0;
    let rad_start_x = 0.2850;
    let dire_start_x = 0.5535;

    let mut rad = [NormRect::new(0.0, y, slot_w, h); 5];
    let mut dire = [NormRect::new(0.0, y, slot_w, h); 5];
    for i in 0..5 {
        rad[i] = NormRect::new(rad_start_x + i as f32 * slot_step, y, slot_w, h);
        dire[i] = NormRect::new(dire_start_x + i as f32 * slot_step, y, slot_w, h);
    }
    (rad, dire)
}

/// Tournament / Pro-spectator 16:9 Dota 2 `7.42a` in-game top-bar hero portrait slots.
/// In Valve `dota_hud_top_bar.vcss_c`, `.TournamentGame .TopBarTeamInfo` (`width:66px`,
/// `margin:-4px` -> `62px`, exactly 1 hero slot) becomes visible beside the center score,
/// shifting Radiant slots outward left by `1 * slot_step` and Dire slots outward right by `1 * slot_step`.
pub fn default_16x9_tournament_ingame_topbar_rois() -> ([NormRect; 5], [NormRect; 5]) {
    let (mut rad, mut dire) = default_16x9_ingame_topbar_rois();
    let team_info_shift = 62.0 / 1920.0;
    for r in &mut rad {
        r.x = (r.x - team_info_shift).max(0.0);
    }
    for r in &mut dire {
        r.x = (r.x + team_info_shift).min(1.0 - r.w);
    }
    (rad, dire)
}

/// Default 16:9 Side Unit Query Panel ROIs (`dota_hud_new_query_panel 0`, right edge).
/// Derived from Valve `dota_hud_query_unit.vcss_c` (`#QueryUnit margin-top: 600px`,
/// `#PortraitContainer` on the right edge, `DOTAInventory` 3x2 grid immediately to its left).
pub fn default_16x9_side_query_rois() -> (NormRect, [NormRect; 6]) {
    let portrait = NormRect::new(0.9385, 0.5960, 0.044, 0.072);
    let item_w = 0.025;
    let item_h = 0.034;
    let start_x = 0.8645;
    let start_y = 0.6385;
    let dx = 0.0260;
    let dy = 0.0345;
    let items = [
        NormRect::new(start_x, start_y, item_w, item_h),
        NormRect::new(start_x + dx, start_y, item_w, item_h),
        NormRect::new(start_x + 2.0 * dx, start_y, item_w, item_h),
        NormRect::new(start_x, start_y + dy, item_w, item_h),
        NormRect::new(start_x + dx, start_y + dy, item_w, item_h),
        NormRect::new(start_x + 2.0 * dx, start_y + dy, item_w, item_h),
    ];
    (portrait, items)
}

/// Default 16:9 Bottom Console Override ROIs (`dota_hud_new_query_panel 1`),
/// live-verified against 4K Dota 2 `7.42a` HUD slot dividers.
pub fn default_16x9_bottom_query_rois() -> (NormRect, [NormRect; 6], [NormRect; 3], NormRect) {
    let portrait = NormRect::new(0.273, 0.864, 0.056, 0.130);
    let item_w = 0.0318;
    let item_h = 0.0389;
    let start_x = 0.5922;
    let start_y = 0.8704;
    let dx = 0.0344;
    let dy = 0.0444;
    let items = [
        NormRect::new(start_x, start_y, item_w, item_h),
        NormRect::new(start_x + dx, start_y, item_w, item_h),
        NormRect::new(start_x + 2.0 * dx, start_y, item_w, item_h),
        NormRect::new(start_x, start_y + dy, item_w, item_h),
        NormRect::new(start_x + dx, start_y + dy, item_w, item_h),
        NormRect::new(start_x + 2.0 * dx, start_y + dy, item_w, item_h),
    ];
    let bp_y = 0.9593;
    let bp_h = 0.0287;
    let backpack = [
        NormRect::new(start_x, bp_y, item_w, bp_h),
        NormRect::new(start_x + dx, bp_y, item_w, bp_h),
        NormRect::new(start_x + 2.0 * dx, bp_y, item_w, bp_h),
    ];
    let neutral = NormRect::new(0.6975, 0.9030, 0.024, 0.042);
    (portrait, items, backpack, neutral)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Meta snapshot bracket selector (`DIVINE` | `ANCIENT` | `ALL`). Default: `DIVINE` (超凡)
    pub bracket_id: String,
    /// HTTPS URL for daily static meta snapshot updates (strictly validated for `TARGET_DOTA_PATCH`).
    pub snapshot_url: String,
    /// Automatically check and download fresher daily static snapshots in background.
    pub auto_update_snapshot: bool,
    /// Primary recommended role (1..=5). Default: 2 (中路)
    pub primary_role: u8,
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
    /// Whether HUD defaults to showing only role-qualified heroes
    pub only_qualified: bool,
    /// Automatically scan Dota 2 Hero Grid for banned/grayed-out heroes during Picking
    pub auto_detect_bans: bool,
    /// Local port for official Valve Dota 2 Game State Integration (GSI)
    pub gsi_port: u16,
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
    /// Optional explicit capture/overlay monitor index (`None` = auto follow Dota 2 window / primary).
    pub capture_monitor_index: Option<usize>,
    /// In-game tactical safe/danger zone & enemy intel settings
    pub tactical: TacticalConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        let (radiant_portraits, dire_portraits, radiant_roles, dire_roles) =
            default_16x9_draft_rois();
        Self {
            bracket_id: "DIVINE".to_string(),
            snapshot_url: crate::meta_snapshot::DEFAULT_SNAPSHOT_URL.to_string(),
            auto_update_snapshot: true,
            primary_role: Position::Mid.pos_id(),
            side_pref: SidePref::Auto,
            player_name: String::new(),
            scan_interval_ms: 450,
            match_threshold: 0.46,
            match_margin: 0.03,
            debounce_frames: 2,
            inner_crop_ratio: 0.07,
            only_qualified: true,
            auto_detect_bans: true,
            gsi_port: 41937,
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
            capture_monitor_index: None,
            tactical: TacticalConfig::default(),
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

    pub fn minimap_icons_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("minimap_icons");
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[allow(dead_code)]
    pub fn item_icons_dir() -> PathBuf {
        let dir = Self::app_data_dir().join("item_icons");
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

    pub fn reset_rois_to_default(&mut self) {
        self.reset_rois_for_resolution(1920, 1080);
    }

    pub fn reset_rois_for_resolution(&mut self, screen_w: u32, screen_h: u32) {
        let (rp, dp, rr, dr) = default_draft_rois_for_resolution(screen_w, screen_h);
        self.radiant_portraits = rp;
        self.dire_portraits = dp;
        self.radiant_roles = rr;
        self.dire_roles = dr;
        self.tactical.reset_rois_for_resolution(screen_w, screen_h);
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
                "side_pref": "auto",
                "auto_sync_stratz": true,
                "stratz_visible_on_start": false,
                "tactical": {
                    "strip_dock_above_minimap": true
                }
            }"#,
        )
        .expect("legacy config should remain readable");
        assert!(cfg.player_name.is_empty());
        assert!(cfg.auto_update_snapshot);
        assert!(cfg.snapshot_url.starts_with("https://"));
        assert_eq!(TARGET_DOTA_PATCH, "7.42a");
        assert!(!cfg.tactical.minimap_on_right);
        assert_eq!(
            cfg.tactical.unit_query_mode,
            UnitQueryPanelMode::SideQueryPanel
        );
        assert_eq!(
            cfg.tactical.minimap_visual_mode,
            MinimapVisualMode::HeroIcons
        );
        assert!(cfg.tactical.overlay_click_through);
    }

    #[test]
    fn target_dota_patch_is_pinned_to_7_42a() {
        assert_eq!(TARGET_DOTA_PATCH, "7.42a");
    }

    #[test]
    fn aspect_ratio_adaptation_preserves_16x9_and_scales_21x9_and_16x10() {
        // 16:9 must match exact baseline
        let mm_16x9 = default_minimap_rect_for_resolution(1920, 1080, false);
        let base_mm = default_16x9_minimap_rect(false);
        assert!((mm_16x9.w - base_mm.w).abs() < 1e-5);
        assert!((mm_16x9.h - base_mm.h).abs() < 1e-5);

        // 21:9 (3440x1440): minimap stays square in pixels and flush to left/right edge
        let mm_ul_l = default_minimap_rect_for_resolution(3440, 1440, false);
        let (_, _, mw_l, mh_l) = mm_ul_l.to_pixels(3440, 1440);
        assert!((mw_l as i32 - mh_l as i32).abs() <= 2);
        assert!(mm_ul_l.x.abs() < 1e-5);

        let mm_ul_r = default_minimap_rect_for_resolution(3440, 1440, true);
        let (mx_r, _, mw_r, mh_r) = mm_ul_r.to_pixels(3440, 1440);
        assert!((mw_r as i32 - mh_r as i32).abs() <= 2);
        assert!((mx_r + mw_r) >= 3438);

        // 21:9 centered draft portraits remain symmetric around x=0.5
        let (rp, dp, _, _) = default_draft_rois_for_resolution(3440, 1440);
        assert!(rp[0].x > default_16x9_draft_rois().0[0].x);
        assert!(
            dp[4].x + dp[4].w < default_16x9_draft_rois().1[4].x + default_16x9_draft_rois().1[4].w
        );

        // 16:10 (2560x1600): valid clamped bounds and square minimap
        let mm_16x10 = default_minimap_rect_for_resolution(2560, 1600, false);
        let (_, _, mw10, mh10) = mm_16x10.to_pixels(2560, 1600);
        assert!((mw10 as i32 - mh10 as i32).abs() <= 2);
    }
}
