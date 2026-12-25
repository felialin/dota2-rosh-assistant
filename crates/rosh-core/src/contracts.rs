//! Pure Layer-1 shared DTOs, enums, and risk thresholds for `rosh-core`.
//!
//! Breaking these data contracts out of `tactical_engine`, `farm_planner`, `hero_farm_profile`,
//! `threat_tracker`, and `lane_forecast` eliminates the 7-module production dependency cycle in
//! `rosh-core` while keeping every module's original public path re-exported for compatibility.

use crate::map_data::TacticalZoneId;
use crate::types::{Side, TacticalHudMode};
use serde::{Deserialize, Serialize};

// ============================================================================
// Risk Thresholds (Single Source of Truth)
// ============================================================================

/// Single-source-of-truth tactical zone risk thresholds shared across `TacticalEngine`,
/// `FarmRoutePlanner`, and `TacticalOverlayWindow` so red danger rings and farming routes
/// never contradict each other on the minimap.
pub const ZONE_RISK_CAUTION_MIN: f32 = 0.38;
pub const ZONE_RISK_DANGER_MIN: f32 = 0.56;
pub const ZONE_RISK_CRITICAL_MIN: f32 = 0.72;
/// Minimum `danger_score` for drawing even a soft amber caution indicator on the minimap.
pub const OVERLAY_CAUTION_DISPLAY_MIN: f32 = 0.42;

// ============================================================================
// Shared Enums
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobalReachKind {
    GlobalTeleport,
    GlobalCharge,
    GlobalNukeVision,
    LongRangeZip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    #[default]
    Safe,
    Caution,
    Danger,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZoneThreatSource {
    #[default]
    None,
    Visible,
    Adjacent,
    FogAmbush,
    SmokeFog,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreatTrackKind {
    #[default]
    FogAmbush,
    SmokeFog,
}

/// Macro farming role style inferred from hero prior + live `0:00..4:00` lane presence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FarmRoleStyle {
    /// Pos 2 Mid: protect mid waves, contest 2:00/4:00 Water Runes & 6:00+ Power Runes,
    /// and weave nearby mid-jungle / triangle camps between 30s waves.
    MidTempo,
    /// Pos 1 Safelane Carry: maximize safe wave + main/outer/triangle/flooded loops,
    /// stack pulls, Twin Gate & TP-to-safe-wave cross-map rotations.
    #[default]
    SafeCarry,
    /// Pos 3 Offlane/Side Core: balance offlane outer camps, flooded camps, triangle, and shoving.
    OfflaneCore,
}

impl FarmRoleStyle {
    pub fn zh_short(self) -> &'static str {
        match self {
            Self::MidTempo => "中单",
            Self::SafeCarry => "一号位",
            Self::OfflaneCore => "三号位",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FarmStepKind {
    LaneWave,
    NeutralCamp,
    AncientCamp,
    StackCamp,
    Objective,
}

// ============================================================================
// Decision & Threat Snapshot DTOs
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HuntCounterGankZone {
    pub zone_id: TacticalZoneId,
    pub anchor_uv: [f32; 2],
    pub risk_level: RiskLevel,
    pub expected_backup: f32,
    pub label_short: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalAlert {
    pub id: String,
    pub severity: RiskLevel,
    pub title: String,
    pub detail: String,
    pub clock_time: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZoneDecisionState {
    pub zone_id: TacticalZoneId,
    pub zh_name: String,
    pub center_uv: [f32; 2],
    pub radius_uv: f32,
    pub danger_score: f32,
    pub farm_yield_score: f32,
    pub farm_rec_score: f32,
    pub risk_level: RiskLevel,
    pub expected_enemies: f32,
    pub top_threat_hero: Option<u32>,
    pub has_ally_tower: bool,
    pub has_ally_vision: bool,
    pub reason_short: String,
    #[serde(default)]
    pub threat_source: ZoneThreatSource,
    /// Dynamic threat centroid UV (shifted toward actual sightings / choke directions).
    #[serde(default)]
    pub anchor_uv: Option<[f32; 2]>,
    /// Concise 2-4 char minimap tag distinguishing fog ambush vs smoke vs visible fight.
    #[serde(default)]
    pub map_tag_short: String,
    /// Entry-corridor vision barrier `[0..1]` from likely enemy approaches (0 during smoke).
    #[serde(default)]
    pub barrier_vision: f32,
    /// Nearby allied heroes/cores offering counter-initiation buffer in/around this zone.
    #[serde(default)]
    pub ally_backup_count: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HuntTargetRec {
    pub hero_id: u32,
    pub hero_name: String,
    pub assigned_pos: u8,
    /// True when the hero is currently visible on the minimap (never render a bogus `XX%`
    /// fog-prediction percentage when the player can literally see them!).
    #[serde(default)]
    pub visible_now: bool,
    /// Seconds missing in fog (`0` when visible right now).
    #[serde(default)]
    pub missing_secs: u32,
    pub primary_zone: TacticalZoneId,
    pub primary_zone_name: String,
    pub primary_uv: [f32; 2],
    pub primary_prob: f32,
    pub secondary_zone: Option<(TacticalZoneId, String, f32)>,
    pub isolation_score: f32,
    pub counter_gank_risk: RiskLevel,
    pub gank_window_score: f32,
    /// Estimated walk time from the current hero position to the primary zone. This keeps Hunt
    /// mode focused on targets that can actually be reached before their fog prediction expires.
    #[serde(default)]
    pub approach_secs: f32,
    pub defensive_items: Vec<String>,
    pub reason_short: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemyItemBadge {
    pub slug: String,
    pub zh_short: String,
    /// `"confirmed"` | `"omen"` | `"prior"`
    pub state: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemyCardSummary {
    pub hero_id: u32,
    pub hero_name: String,
    pub assigned_pos: u8,
    pub alive: bool,
    pub visible_now: bool,
    #[serde(default)]
    pub ever_seen: bool,
    pub missing_secs: u32,
    pub last_seen_uv: Option<[f32; 2]>,
    /// Last reliable minimap arrow / exit heading in Dota 2 world coords (`+x` East, `+y` North).
    #[serde(default)]
    pub last_facing_world: Option<[f32; 2]>,
    #[serde(default)]
    pub last_facing_confidence: f32,
    pub predicted_zone: TacticalZoneId,
    pub predicted_uv: [f32; 2],
    pub predicted_prob: f32,
    pub needs_inspect: bool,
    pub inspect_hint: Option<String>,
    pub item_badges: Vec<EnemyItemBadge>,
}

/// Persistent, One-Euro-filtered fog/smoke threat alert rendered as a dashed ring on the minimap.
/// Visible enemies never produce a `ThreatTrack` (they drive only the continuous risk cloud).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreatTrack {
    pub track_id: u32,
    pub uv: [f32; 2],
    pub radius_uv: f32,
    pub score: f32,
    pub risk_level: RiskLevel,
    pub kind: ThreatTrackKind,
    pub zone_id: TacticalZoneId,
    pub label: String,
    /// Smooth fade-in / fade-out opacity `[0.0..=1.0]`.
    pub opacity: f32,
    /// True once the track has persisted continuously for >= `THREAT_CONFIRM_SECS` (1.2s).
    pub confirmed: bool,
    pub age_secs: f32,
    pub missing_ttl_secs: f32,
}

// ============================================================================
// Farming Route & Simulated Wave DTOs
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FarmRouteStep {
    pub step_index: u8,
    pub kind: FarmStepKind,
    /// Stable node key (`"camp:5"`, `"camp_next:5"`, `"lane:2:630"`, `"obj:lotus:0"`).
    pub node_key: String,
    pub label_zh: String,
    pub world_pos: [f32; 2],
    pub uv: [f32; 2],
    pub zone_id: TacticalZoneId,
    pub eta_secs: f32,
    pub clear_secs: f32,
    /// True when this step occurs after the next `:00` neutral respawn boundary (rendered dashed).
    pub is_next_minute: bool,
    pub via_twin_gate: bool,
    pub twin_gate_uvs: Option<([f32; 2], [f32; 2])>,
    /// True when this step recommends teleporting (TP Scroll / BoT) to a safe cross-map wave.
    #[serde(default)]
    pub via_tp: bool,
    /// Allied tower / outpost minimap UV for drawing the TP leg.
    #[serde(default)]
    pub tp_tower_uv: Option<[f32; 2]>,
    /// Simplified `7.42a` GridNav turning waypoints (0..=4 intermediate overview UVs) for walking
    /// legs so the overlay curves around cliffs/ramps/trees instead of cutting straight through walls.
    #[serde(default)]
    pub waypoints_uv: Vec<[f32; 2]>,
    pub expected_gold: f32,
    pub expected_xp: f32,
    pub risk_score: f32,
    /// Present when this step is a `:52..:55` stack pull recommendation.
    pub stack_second: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FarmRoutePlan {
    pub patch: String,
    pub minute_bucket: i32,
    pub secs_left_in_minute: u8,
    pub planned_at_clock: i32,
    pub total_expected_gold: u32,
    pub total_expected_xp: u32,
    pub steps: Vec<FarmRouteStep>,
    pub summary_short: String,
    pub replan_reason: String,
    /// Auto-detected farming role archetype (`MidTempo` / `SafeCarry` / `OfflaneCore`).
    #[serde(default)]
    pub role_style: FarmRoleStyle,
}

/// Deterministic `7.42a` enemy creep wave marching down from enemy highground along the exact
/// extracted `path_corner` spline at `325 u/s` (pure clock + spline physics, zero fog peeking).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulatedEnemyWave {
    /// 0 = top, 1 = mid, 2 = bot
    pub lane: u8,
    /// Stable wave spawn timestamp (`0, 30, 60, ...`).
    pub wave_spawn_clock: i32,
    /// Current progress along the `7.42a` spline (`0.0` = Radiant base, `1.0` = Dire base).
    pub progress_rad_to_dire: f32,
    /// Predicted clash/stop progress where this wave meets allied creeps or surviving tower.
    pub stop_progress_rad_to_dire: f32,
    pub world_pos: [f32; 2],
    pub uv: [f32; 2],
    /// Predicted clash/stop point UV on the minimap.
    pub meet_uv: [f32; 2],
    /// Curved `7.42a` march trajectory from current `uv` down to `meet_uv` (empty if clashing).
    pub march_path_uvs: Vec<[f32; 2]>,
    /// Seconds until this wave reaches `meet_uv` (`0.0` if already clashing).
    pub eta_to_meet_secs: f32,
    /// True if this wave has already reached the active clash front or allied tower.
    pub is_clashing: bool,
    /// True if this wave carries a Flagbearer creep.
    pub is_flagbearer: bool,
    /// True if this wave is simulated marching in fog from deterministic clock + spline physics.
    pub is_simulated_fog: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TacticalSnapshotPayload {
    pub patch: String,
    pub clock_time: i32,
    pub daytime: bool,
    pub mode: TacticalHudMode,
    pub click_through: bool,
    pub ally_side: Side,
    pub self_uv: Option<[f32; 2]>,
    pub smoke_risk: RiskLevel,
    pub global_alerts: Vec<GlobalAlert>,
    pub zones: Vec<ZoneDecisionState>,
    pub top_safe_farm: Vec<TacticalZoneId>,
    pub top_danger_zones: Vec<TacticalZoneId>,
    pub hunt_targets: Vec<HuntTargetRec>,
    pub enemies: Vec<EnemyCardSummary>,
    pub summary_line: String,
    /// Optional 1-minute rolling `7.42a` farming route (populated in `TacticalHudMode::Farm`).
    #[serde(default)]
    pub farm_route: Option<FarmRoutePlan>,
    /// Deterministic `7.42a` already-spawned enemy creep waves marching down from enemy highground
    /// along lane splines (rendered on minimap in Farm mode and fed into route planning).
    #[serde(default)]
    pub simulated_enemy_waves: Vec<SimulatedEnemyWave>,
    /// Egocentric immediate danger level for the local player's current position & escape state.
    #[serde(default)]
    pub self_danger_level: RiskLevel,
    #[serde(default)]
    pub self_danger_score: f32,
    /// True when the local player is currently in high immediate danger / smoke ambush and should
    /// fall back toward `evacuation_safe_zones`.
    #[serde(default)]
    pub evacuating: bool,
    /// Reachable nearby safe pockets highlighted on the minimap during evacuation / smoke alerts.
    #[serde(default)]
    pub evacuation_safe_zones: Vec<TacticalZoneId>,
    /// Quantized `[0..255]` continuous 32x32 overview-UV threat risk field (empty when map is safe).
    #[serde(default)]
    pub risk_field_32: Vec<u8>,
    /// Persistent, One-Euro-filtered fog/smoke threat tracks (decoupled from visible enemies).
    #[serde(default)]
    pub threat_tracks: Vec<ThreatTrack>,
    /// Counter-gank / enemy backup warning zones around top Hunt targets (rendered in Hunt mode).
    #[serde(default)]
    pub hunt_counter_gank_zones: Vec<HuntCounterGankZone>,
}
