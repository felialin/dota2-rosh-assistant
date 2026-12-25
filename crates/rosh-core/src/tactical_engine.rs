//! 18-zone Discrete HMM enemy position diffusion engine, SmokeDetector, FarmScorer (using
//! 7.42a Home Jungle / Flooded camp evolution & lane wave bounty scaling), HuntScorer, and
//! Replay Ground-Truth Benchmark evaluator.

use crate::enemy_items::{
    ConsumableDeltaAlert, EnemyItemStore, InspectPromptReason, ItemIntelStatus, KeyItemCategory,
    KeyItemSpec,
};
use crate::fog_model::{
    estimate_enemy_move_speed, extract_zone_danger_features, side_outpost_world, EnemyFogQuery,
    EnemyTrajectoryMemory, FogFeatureContext, FogGbdtModel, ZONE_DANGER_FEATURE_DIM,
};
use crate::lane_forecast::LaneSplineSampler;
use crate::hero_farm_profile::HeroFarmProfile;
use crate::map_data::{lane_wave_expected_gold_742a, MapGeometry742a, TacticalZoneId};
use crate::threat_tracker::PersistentThreatTracker;
pub use crate::threat_tracker::{ThreatTrack, ThreatTrackKind};
use crate::types::{
    HeroNameResolver, LiveMapClockState, Position, SelfLiveHeroState, Side, SpectatorGroundTruth,
    TacticalHudMode, TARGET_DOTA_PATCH,
};
use crate::vision::{MinimapFrameResult, TrackedEnemyMotion};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Continuous-time exponential smoothing factor `alpha = 1 - exp(-dt / tau)`.
#[inline]
fn exp_alpha(dt: f32, tau: f32) -> f32 {
    if tau <= 1e-4 {
        1.0
    } else {
        (1.0 - (-dt.max(0.0) / tau).exp()).clamp(0.0, 1.0)
    }
}

/// Smooth logistic sigmoid in `(0, 1)` used to eliminate step discontinuities.
#[inline]
fn smooth_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

const EMBEDDED_PRIORS_JSON: &str = include_str!("../../../assets/tactical_priors_7.42a.json");

// ============================================================================
// 7.42a Tactical Priors Schema
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobalReachKind {
    GlobalTeleport,
    GlobalCharge,
    GlobalNukeVision,
    LongRangeZip,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroTacticalPrior {
    pub hero_id: u32,
    pub base_catch_score: f32,
    pub base_burst_score: f32,
    pub solo_kill_level_spike: u8,
    #[serde(default)]
    pub innate_invis: bool,
    #[serde(default)]
    pub global_reach: Option<GlobalReachKind>,
    /// -1.0 = pure ganker/roamer, +1.0 = pure farming carry
    pub farm_vs_gank_bias: f32,
    #[serde(default)]
    pub signature_items: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TacticalPriorsCatalog {
    pub patch: String,
    pub key_items: Vec<KeyItemSpec>,
    pub heroes: Vec<HeroTacticalPrior>,
}

impl TacticalPriorsCatalog {
    pub fn load_embedded() -> Result<Self, String> {
        let parsed: Self = serde_json::from_str(EMBEDDED_PRIORS_JSON)
            .map_err(|e| format!("解析 tactical_priors_7.42a.json 失败: {e}"))?;
        parsed.validate_patch()?;
        Ok(parsed)
    }

    pub fn validate_patch(&self) -> Result<(), String> {
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "战术先验库版本不匹配: 要求 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        Ok(())
    }

    /// Resolves hero tactical profile, synthesizing a clean role-based default for heroes
    /// without an explicit override row so every hero works out of the box.
    pub fn profile_for(&self, hero_id: u32, pos: Position) -> HeroTacticalPrior {
        if let Some(found) = self.heroes.iter().find(|h| h.hero_id == hero_id) {
            return found.clone();
        }
        match pos {
            Position::Safe => HeroTacticalPrior {
                hero_id,
                base_catch_score: 0.65,
                base_burst_score: 1.00,
                solo_kill_level_spike: 12,
                innate_invis: false,
                global_reach: None,
                farm_vs_gank_bias: 0.75,
                signature_items: vec!["manta".to_string(), "black_king_bar".to_string()],
            },
            Position::Mid => HeroTacticalPrior {
                hero_id,
                base_catch_score: 0.95,
                base_burst_score: 1.15,
                solo_kill_level_spike: 6,
                innate_invis: false,
                global_reach: None,
                farm_vs_gank_bias: -0.15,
                signature_items: vec!["blink".to_string(), "black_king_bar".to_string()],
            },
            Position::Off => HeroTacticalPrior {
                hero_id,
                base_catch_score: 1.15,
                base_burst_score: 0.90,
                solo_kill_level_spike: 6,
                innate_invis: false,
                global_reach: None,
                farm_vs_gank_bias: -0.40,
                signature_items: vec!["blink".to_string(), "black_king_bar".to_string()],
            },
            Position::SoftSupport => HeroTacticalPrior {
                hero_id,
                base_catch_score: 1.10,
                base_burst_score: 0.75,
                solo_kill_level_spike: 6,
                innate_invis: false,
                global_reach: None,
                farm_vs_gank_bias: -0.65,
                signature_items: vec!["blink".to_string(), "force_staff".to_string()],
            },
            Position::HardSupport => HeroTacticalPrior {
                hero_id,
                base_catch_score: 0.90,
                base_burst_score: 0.60,
                solo_kill_level_spike: 6,
                innate_invis: false,
                global_reach: None,
                farm_vs_gank_bias: -0.55,
                signature_items: vec!["glimmer_cape".to_string(), "force_staff".to_string()],
            },
        }
    }
}

// ============================================================================
// Decision Outputs & Frontend Overlay Snapshot Payload
// ============================================================================

/// Single-source-of-truth tactical zone risk thresholds shared across `TacticalEngine`,
/// `FarmRoutePlanner`, and `TacticalOverlayWindow` so red danger rings and farming routes
/// never contradict each other on the minimap.
pub const ZONE_RISK_CAUTION_MIN: f32 = 0.38;
pub const ZONE_RISK_DANGER_MIN: f32 = 0.56;
pub const ZONE_RISK_CRITICAL_MIN: f32 = 0.72;
/// Minimum `danger_score` for drawing even a soft amber caution indicator on the minimap.
pub const OVERLAY_CAUTION_DISPLAY_MIN: f32 = 0.42;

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
    pub farm_route: Option<crate::farm_planner::FarmRoutePlan>,
    /// Deterministic `7.42a` already-spawned enemy creep waves marching down from enemy highground
    /// along lane splines (rendered on minimap in Farm mode and fed into route planning).
    #[serde(default)]
    pub simulated_enemy_waves: Vec<crate::lane_forecast::SimulatedEnemyWave>,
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

// ============================================================================
// Core TacticalEngine (54-State 3-Intent Switching HMM + Farm & Hunt Scorers)
// ============================================================================

const INTENT_COUNT: usize = 3;
const INTENT_FARM: usize = 0;
const INTENT_GANK: usize = 1;
const INTENT_SHADOW: usize = 2;

struct EnemyDiffusionSlot {
    hero_id: u32,
    assigned_pos: Position,
    profile: HeroTacticalPrior,
    base_move_speed: f32,
    /// Factorized joint belief `P(zone, intent)` across 18 zones × {Farm, Gank, Shadow}.
    joint_probs: [[f32; INTENT_COUNT]; TacticalZoneId::COUNT],
    /// Marginal `P(zone) = sum_i joint_probs[zone][i]`, kept in lockstep for fast queries.
    zone_probs: [f32; TacticalZoneId::COUNT],
    seeded_mid_match_prior: bool,
    was_alive: bool,
    just_respawned: bool,
    trajectory: EnemyTrajectoryMemory,
    /// Last Stage-1 calibrated logits when running `CalibratedGbdt` (for Stage-2 joint refinement).
    stage1_logits: Option<[f32; TacticalZoneId::COUNT]>,
    /// Pre-sighting fog marginal preserved across low-confidence single-frame CV blips so
    /// stateless `CalibratedGbdt` blends soft observations instead of 100% collapsing on frame T+1.
    soft_prior_probs: Option<[f32; TacticalZoneId::COUNT]>,
    /// Cumulative Bayesian credibility weight `[0.0..=1.0]` of the most recent sighting streak.
    soft_obs_weight: f32,
}

impl EnemyDiffusionSlot {
    fn sync_marginals(&mut self) {
        let mut total = 0.0f32;
        for z in 0..TacticalZoneId::COUNT {
            let m = self.joint_probs[z][0] + self.joint_probs[z][1] + self.joint_probs[z][2];
            self.zone_probs[z] = m;
            total += m;
        }
        if total > 1e-6 {
            for z in 0..TacticalZoneId::COUNT {
                for v in &mut self.joint_probs[z] {
                    *v /= total;
                }
                self.zone_probs[z] /= total;
            }
        } else {
            let u_z = 1.0 / TacticalZoneId::COUNT as f32;
            let base_i = role_base_intent_prior(self.assigned_pos, self.profile.farm_vs_gank_bias);
            for z in 0..TacticalZoneId::COUNT {
                self.zone_probs[z] = u_z;
                for (dst, &prior) in self.joint_probs[z].iter_mut().zip(base_i.iter()) {
                    *dst = u_z * prior;
                }
            }
        }
    }

    fn intent_shares(&self) -> [f32; INTENT_COUNT] {
        let mut s = [0.0f32; INTENT_COUNT];
        for row in &self.joint_probs {
            for k in 0..INTENT_COUNT {
                s[k] += row[k];
            }
        }
        let tot: f32 = s.iter().sum();
        if tot > 1e-6 {
            for v in &mut s {
                *v /= tot;
            }
        }
        s
    }

    fn dominant_intent(&self) -> (usize, f32) {
        let s = self.intent_shares();
        let mut best_i = INTENT_FARM;
        let mut best_p = s[0];
        for (i, &p) in s.iter().enumerate().skip(1) {
            if p > best_p {
                best_p = p;
                best_i = i;
            }
        }
        (best_i, best_p)
    }

    /// Lethality-weighted zone threat mass for fogged enemies: Gank and Shadow carry higher
    /// ambush threat than passive Farm.
    fn fog_weighted_zone_mass(&self, zi: usize) -> f32 {
        let r = self.joint_probs[zi];
        0.65 * r[INTENT_FARM] + 1.32 * r[INTENT_GANK] + 1.15 * r[INTENT_SHADOW]
    }
}

struct IntentFrameContext {
    clock: i32,
    daytime: bool,
    enemy_side: Side,
    enemy_base: TacticalZoneId,
    missing_enemies: usize,
    missing_playmakers: usize,
    smoke_risk: RiskLevel,
    ally_core_exposure: [f32; TacticalZoneId::COUNT],
    shadow_anchor: [f32; TacticalZoneId::COUNT],
    has_visible_enemy_core_outside_base: bool,
    farm_zone_attr: [f32; TacticalZoneId::COUNT],
    enemy_tower_in_zone: [bool; TacticalZoneId::COUNT],
    /// Exact world positions of all alive enemy towers + enemy base (valid normal TP scroll targets).
    alive_enemy_tower_worlds: Vec<[f32; 2]>,
    /// Active enemy-side / lane creep front world positions (extra TP anchors for confirmed BoT).
    bot_creep_worlds: Vec<[f32; 2]>,
    /// True when the minimap shows full-map bright vision (e.g., Spectator "Both Teams" mode),
    /// where negative-information fog decay must be suppressed.
    spectator_full_vision: bool,
    allies_besieging_enemy_base: bool,
}

/// Fuses the frozen pre-disappearance minimap arrow facing vector with multi-frame displacement
/// velocity into a single Dota 2 world unit heading `([hx, hy], confidence)`.
///
/// Prioritizes the fresh minimap arrow when a hero only flashed briefly on a ward (no valid
/// displacement velocity) or turned sharply (`> ~56°`) right before stepping into fog.
pub fn resolve_exit_heading(motion: Option<&TrackedEnemyMotion>) -> Option<([f32; 2], f32)> {
    let m = motion?;
    let arrow = m.last_facing_world.and_then(|[ax, ay]| {
        let n = (ax * ax + ay * ay).sqrt();
        if n > 1e-4 && m.last_facing_confidence >= 0.30 {
            Some(([ax / n, ay / n], m.last_facing_confidence.clamp(0.30, 1.0)))
        } else {
            None
        }
    });
    let [vx, vy] = m.velocity_world_per_sec;
    let vmag = (vx * vx + vy * vy).sqrt();
    let vel = if vmag >= 110.0 {
        let vc = ((vmag - 90.0) / 240.0).clamp(0.35, 0.92);
        Some(([vx / vmag, vy / vmag], vc))
    } else {
        None
    };

    match (arrow, vel) {
        (Some((ah, ac)), Some((vh, vc))) => {
            let dot = ah[0] * vh[0] + ah[1] * vh[1];
            let (wa, wv, conf) = if dot < 0.55 {
                // Sharp turn right before entering fog: displacement EMA lags behind arrow tip.
                (0.82, 0.18, ac.max(0.55))
            } else {
                (0.55, 0.45, (ac.max(vc) + 0.12).min(1.0))
            };
            let bx = ah[0] * wa + vh[0] * wv;
            let by = ah[1] * wa + vh[1] * wv;
            let bn = (bx * bx + by * by).sqrt();
            if bn > 1e-4 {
                Some(([bx / bn, by / bn], conf))
            } else {
                Some((ah, ac))
            }
        }
        (Some(a), None) => Some(a),
        (None, Some(v)) => Some(v),
        (None, None) => None,
    }
}

#[inline]
fn walk_secs_pt_to_zone_edge(
    pt: [f32; 2],
    z: &crate::map_data::TacticalZone,
    max_speed: f32,
) -> f32 {
    let dx = pt[0] - z.center_world[0];
    let dy = pt[1] - z.center_world[1];
    let dist = (dx * dx + dy * dy).sqrt();
    let edge_dist = (dist - z.radius_world * 0.70).max(0.0);
    edge_dist / max_speed.max(280.0)
}

pub fn build_zone_walk_only_distance_matrix(
    geom: &MapGeometry742a,
) -> [[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT] {
    let n = TacticalZoneId::COUNT;
    let mut d = [[999_999.0f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT];
    for (i, row) in d.iter_mut().enumerate() {
        row[i] = 0.0;
        for e in &geom.zones[i].edges {
            if e.via_twin_gate {
                continue;
            }
            let j = e.to.index();
            if e.walk_distance < row[j] {
                row[j] = e.walk_distance;
            }
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let via = d[i][k] + d[k][j];
                if via < d[i][j] {
                    d[i][j] = via;
                }
            }
        }
    }
    d
}

/// Computes per-zone physical reachability gates `[0.0 ..= 1.0]` for a missing hero last seen at
/// `(last_world, last_zone)` after `missing_secs`.
///
/// Considers ALL legitimate Dota 2 7.42a travel modes:
/// 1. Direct walking / mobility items (`max_speed`, using both exact `last_world` Euclidean
///    distance to zone boundary and non-Twin-Gate walk-graph distance),
/// 2. Twin Gate (`walk(last_world -> gate_in) + 3.0s channel + walk(gate_out -> zone_edge)`),
/// 3. TP Scroll (`3.0s channel + walk(nearest alive enemy tower/base -> zone_edge)`),
/// 4. Confirmed Boots of Travel (`3.0s + walk(lane creep front -> zone_edge)`),
/// 5. Global mobility heroes (`GlobalTeleport` / `GlobalCharge`).
///
/// Any zone strictly outside the physical reachability cone (`eff_elapsed < t_min`) gets gate
/// `0.0`, eliminating discrete Markov-chain instantaneous teleport leakage across the map.
#[allow(clippy::too_many_arguments)]
pub fn compute_reachability_gates(
    geom: &MapGeometry742a,
    walk_dist_units: &[[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT],
    last_world: [f32; 2],
    last_zone: TacticalZoneId,
    missing_secs: f32,
    eff_ms: f32,
    has_mobility_item: bool,
    has_travel_boots: bool,
    global_reach: Option<GlobalReachKind>,
    north_gate: [f32; 2],
    south_gate: [f32; 2],
    alive_enemy_tower_worlds: &[[f32; 2]],
    enemy_outpost_world: Option<[f32; 2]>,
    bot_creep_worlds: &[[f32; 2]],
    ally_base: TacticalZoneId,
) -> [f32; TacticalZoneId::COUNT] {
    let speed_slack = if matches!(global_reach, Some(GlobalReachKind::GlobalCharge)) {
        2.55
    } else if has_mobility_item || matches!(global_reach, Some(GlobalReachKind::LongRangeZip)) {
        1.38
    } else {
        1.20
    };
    let max_speed = (eff_ms * speed_slack).clamp(360.0, 920.0);
    // +1.8s grace absorbs the ~1.7s occlusion-grace / 3 Hz capture latency cleanly without
    // permitting impossible cross-map teleports.
    let eff_elapsed = missing_secs + 1.8;

    let d_to_north =
        ((last_world[0] - north_gate[0]).powi(2) + (last_world[1] - north_gate[1]).powi(2)).sqrt();
    let d_to_south =
        ((last_world[0] - south_gate[0]).powi(2) + (last_world[1] - south_gate[1]).powi(2)).sqrt();
    let t_north_gate_exit = d_to_north / max_speed + 3.0;
    let t_south_gate_exit = d_to_south / max_speed + 3.0;
    let start_r = geom.zones[last_zone.index()].radius_world;

    let mut gates = [0.0f32; TacticalZoneId::COUNT];
    for z in &geom.zones {
        let zi = z.id.index();
        if z.id == last_zone {
            gates[zi] = 1.0;
            continue;
        }
        // 1) Direct walk / mobility burst:
        //    - Direct 1-hop non-Twin-Gate neighbors use min(Euclidean, graph edge) so a hero
        //      standing near a zone border crosses smoothly.
        //    - Multi-hop zones must satisfy BOTH Euclidean and walk-graph distance so cliffs,
        //      rivers, and non-adjacent zones cannot leak impossible 1-second teleports.
        let is_direct_walk_neighbor = geom.zones[last_zone.index()]
            .edges
            .iter()
            .any(|e| !e.via_twin_gate && e.to == z.id);
        let t_euclid = walk_secs_pt_to_zone_edge(last_world, z, max_speed);
        let g_dist = walk_dist_units[last_zone.index()][zi];
        let mut t_min = if g_dist < 500_000.0 {
            let edge_g = (g_dist - 0.45 * start_r - 0.45 * z.radius_world).max(0.0);
            if is_direct_walk_neighbor {
                t_euclid.min(edge_g / max_speed)
            } else {
                t_euclid.max(edge_g / max_speed)
            }
        } else if !geom.zones[last_zone.index()].edges.is_empty() {
            f32::INFINITY
        } else {
            t_euclid
        };

        // 2) Twin Gate (North <-> South) using exact 7.42a gate coordinates
        let t_via_n_to_s = t_north_gate_exit + walk_secs_pt_to_zone_edge(south_gate, z, max_speed);
        let t_via_s_to_n = t_south_gate_exit + walk_secs_pt_to_zone_edge(north_gate, z, max_speed);
        t_min = t_min.min(t_via_n_to_s).min(t_via_s_to_n);

        // 3) Normal TP Scroll: 3.0s channel to any alive enemy tower/base + walk to zone edge
        //    Only unlocked once real missing time could plausibly complete a 3.0s TP channel.
        if missing_secs >= 3.0 {
            for &tw in alive_enemy_tower_worlds {
                let t_tp = 3.0 + walk_secs_pt_to_zone_edge(tw, z, max_speed);
                if t_tp < t_min {
                    t_min = t_tp;
                }
            }
            // 4) Confirmed Boots of Travel: may also TP onto lane creep fronts
            if has_travel_boots {
                for &cw in bot_creep_worlds {
                    let t_bot = 3.0 + walk_secs_pt_to_zone_edge(cw, z, max_speed);
                    if t_bot < t_min {
                        t_min = t_bot;
                    }
                }
            }
        }
        // 3b) Permanent 7.42a enemy Triangle Outpost TP (6.0s channel + walk to zone edge)
        if missing_secs >= 5.0 {
            if let Some(op) = enemy_outpost_world {
                let t_op = 6.0 + walk_secs_pt_to_zone_edge(op, z, max_speed);
                if t_op < t_min {
                    t_min = t_op;
                }
            }
        }

        // 5) Global Teleport heroes (Nature's Prophet, Spectre, Dawnbreaker, Underlord, Io)
        if matches!(global_reach, Some(GlobalReachKind::GlobalTeleport))
            && z.id != ally_base
            && missing_secs >= 2.5
        {
            t_min = t_min.min(3.5);
        }

        gates[zi] = if eff_elapsed < t_min {
            0.0
        } else if eff_elapsed < t_min + 2.5 {
            ((eff_elapsed - t_min) / 2.5).clamp(0.05, 1.0)
        } else {
            1.0
        };
    }
    gates
}

fn normalize3(mut p: [f32; INTENT_COUNT]) -> [f32; INTENT_COUNT] {
    let s: f32 = p.iter().sum();
    if s > 1e-6 {
        for v in &mut p {
            *v /= s;
        }
        p
    } else {
        [1.0 / 3.0; INTENT_COUNT]
    }
}

fn role_base_intent_prior(pos: Position, farm_vs_gank_bias: f32) -> [f32; INTENT_COUNT] {
    let mut p = match pos {
        Position::Safe => [0.76, 0.13, 0.11],
        Position::Mid | Position::Off => [0.54, 0.28, 0.18],
        Position::SoftSupport | Position::HardSupport => [0.28, 0.32, 0.40],
    };
    let b = farm_vs_gank_bias.clamp(-1.0, 1.0);
    p[INTENT_FARM] *= (1.0 + 0.22 * b).clamp(0.70, 1.30);
    p[INTENT_GANK] *= (1.0 - 0.22 * b).clamp(0.70, 1.30);
    normalize3(p)
}

fn initial_intent_on_sighting(
    pos: Position,
    farm_vs_gank_bias: f32,
    zone: TacticalZoneId,
    enemy_side: Side,
) -> [f32; INTENT_COUNT] {
    let mut p = role_base_intent_prior(pos, farm_vs_gank_bias);
    let is_enemy_jungle = zone.owner_side() == Some(enemy_side)
        && (zone.is_main_jungle()
            || matches!(
                zone,
                TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle
            ));
    let is_river = zone.is_contested_river() || zone.is_flooded_river();
    if is_enemy_jungle {
        p[INTENT_FARM] *= 1.45;
    } else if zone.owner_side() == Some(enemy_side.opposite()) {
        p[INTENT_GANK] *= 1.55;
        p[INTENT_FARM] *= 0.65;
    } else if is_river {
        p[INTENT_GANK] *= 1.20;
        p[INTENT_SHADOW] *= 1.15;
    }
    normalize3(p)
}

fn build_zone_shortest_time_matrix(
    geom: &MapGeometry742a,
) -> [[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT] {
    let n = TacticalZoneId::COUNT;
    let mut d = [[999.0f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT];
    for (i, row) in d.iter_mut().enumerate() {
        row[i] = 0.0;
        for e in &geom.zones[i].edges {
            let cost = if e.via_twin_gate {
                e.twin_gate_channel_sec + 1.5
            } else {
                (e.walk_distance / 350.0).max(2.0)
            };
            let j = e.to.index();
            if cost < row[j] {
                row[j] = cost;
            }
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let via = d[i][k] + d[k][j];
                if via < d[i][j] {
                    d[i][j] = via;
                }
            }
        }
    }
    d
}

/// Selects the spatiotemporal fog-of-war prediction backend inside `TacticalEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FogPredictorBackend {
    /// Production default: `7.42a` `.dem`-trained goal-driven calibrated GBDT + physical
    /// reachability mask + live ally negative-vision attenuation.
    CalibratedGbdt,
    /// Legacy hand-tuned 54-state Switching HMM (retained solely as an offline A/B baseline).
    LegacyHmm54,
}

pub struct TacticalEngine {
    pub ally_side: Side,
    pub priors: TacticalPriorsCatalog,
    backend: FogPredictorBackend,
    fog_model: Option<FogGbdtModel>,
    enemies: Vec<EnemyDiffusionSlot>,
    zone_dist_secs: [[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT],
    zone_walk_dist_units: [[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT],
    lane_samplers: [LaneSplineSampler; 3],
    enemy_outpost_world: Option<[f32; 2]>,
    north_gate_world: [f32; 2],
    south_gate_world: [f32; 2],
    last_tick_clock: Option<i32>,
    /// EMA-smoothed danger & farm scores for jitter-free zone recommendations.
    smoothed_danger: [f32; TacticalZoneId::COUNT],
    smoothed_farm_rec: [f32; TacticalZoneId::COUNT],
    has_smoothed: bool,
    prev_safe_zones: Vec<TacticalZoneId>,
    prev_danger_zones: Vec<TacticalZoneId>,
    prev_evac_zones: Vec<TacticalZoneId>,
    /// Debounced global smoke risk state (stops 1-frame CV occlusion from flashing the map red).
    active_smoke_risk: RiskLevel,
    smoke_elevated_secs: f32,
    smoke_clear_secs: f32,
    /// Per-zone active dwell timer & locked short label for jitter-free danger rings.
    danger_hold_secs: [f32; TacticalZoneId::COUNT],
    danger_locked_tag: [Option<String>; TacticalZoneId::COUNT],
    /// Schmitt-trigger state machine for egocentric `evacuating` alarm.
    evac_active: bool,
    evac_enter_secs: f32,
    evac_exit_secs: f32,
    /// Per-zone dwell timer for stable evacuation safe-pocket suggestions.
    evac_zone_hold_secs: [f32; TacticalZoneId::COUNT],
    /// EMA-smoothed dynamic threat anchor UVs per zone (P2 smooth tracking).
    smoothed_anchor_uv: [Option<[f32; 2]>; TacticalZoneId::COUNT],
    /// Temporally low-pass-filtered continuous 32x32 risk field (`[0.0..=1.0]`, visible + fog).
    smoothed_risk_field_32: [f32; 32 * 32],
    has_risk_field_smoothed: bool,
    /// Temporally low-pass-filtered fog-only 32x32 risk field driving persistent `ThreatTrack`s.
    smoothed_fog_risk_field_32: [f32; 32 * 32],
    has_fog_risk_field_smoothed: bool,
    /// Persistent Hungarian + One-Euro threat tracker for jitter-free fog/smoke dashed rings.
    threat_tracker: PersistentThreatTracker,
    /// Exact canonical 14-dim zone danger features from the latest `evaluate_tick` (also used by
    /// offline `rosh-replay-audit export-zone-danger` for bit-for-bit zero train-serve skew).
    last_zone_danger_features: [[f32; ZONE_DANGER_FEATURE_DIM]; TacticalZoneId::COUNT],
    /// Per-hero previous Hunt primary zone for `+0.12` probability hysteresis (stops 1s ping-pong).
    prev_hunt_zones: HashMap<u32, TacticalZoneId>,
    /// Previous top Hunt target hero IDs for `+0.18` ranking retention stability.
    prev_hunt_order: Vec<u32>,
    /// Per-hero EMA-smoothed `gank_window_score` so single-tick isolation flickers don't swap targets.
    smoothed_hunt_scores: HashMap<u32, f32>,
    /// Per-hero smoothed Hunt reticle UV so circles glide smoothly instead of snapping 40px to centroids.
    smoothed_hunt_uv: HashMap<u32, [f32; 2]>,
}

impl TacticalEngine {
    pub fn new(
        ally_side: Side,
        enemy_roster: &[(u32, Position)],
        geom: &MapGeometry742a,
        priors: TacticalPriorsCatalog,
    ) -> Self {
        Self::new_with_backend(
            ally_side,
            enemy_roster,
            geom,
            priors,
            FogPredictorBackend::CalibratedGbdt,
            FogGbdtModel::load_embedded().ok(),
        )
    }

    /// Constructs a `TacticalEngine` using the legacy 54-state HMM (for offline replay comparison).
    pub fn new_legacy_hmm(
        ally_side: Side,
        enemy_roster: &[(u32, Position)],
        geom: &MapGeometry742a,
        priors: TacticalPriorsCatalog,
    ) -> Self {
        Self::new_with_backend(
            ally_side,
            enemy_roster,
            geom,
            priors,
            FogPredictorBackend::LegacyHmm54,
            None,
        )
    }

    pub fn new_with_backend(
        ally_side: Side,
        enemy_roster: &[(u32, Position)],
        geom: &MapGeometry742a,
        priors: TacticalPriorsCatalog,
        backend: FogPredictorBackend,
        fog_model: Option<FogGbdtModel>,
    ) -> Self {
        let enemy_base = match ally_side.opposite() {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let mut init_probs = [0.0f32; TacticalZoneId::COUNT];
        init_probs[enemy_base.index()] = 1.0;

        let enemies = enemy_roster
            .iter()
            .map(|&(hero_id, assigned_pos)| {
                let profile = priors.profile_for(hero_id, assigned_pos);
                let base_move_speed = geom
                    .hero_move_speeds
                    .get(&hero_id)
                    .copied()
                    .unwrap_or(305.0);
                let mut joint_probs = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
                joint_probs[enemy_base.index()] =
                    role_base_intent_prior(assigned_pos, profile.farm_vs_gank_bias);
                EnemyDiffusionSlot {
                    hero_id,
                    assigned_pos,
                    profile,
                    base_move_speed,
                    joint_probs,
                    zone_probs: init_probs,
                    seeded_mid_match_prior: false,
                    was_alive: true,
                    just_respawned: false,
                    trajectory: EnemyTrajectoryMemory::default(),
                    stage1_logits: None,
                    soft_prior_probs: None,
                    soft_obs_weight: 1.0,
                }
            })
            .collect();

        let north_gate_world = geom
            .objectives
            .iter()
            .find(|o| o.kind == "twin_gate" && o.world_y > 0.0)
            .map(|o| [o.world_x, o.world_y])
            .unwrap_or(geom.zones[TacticalZoneId::DireSafeOuter.index()].center_world);
        let south_gate_world = geom
            .objectives
            .iter()
            .find(|o| o.kind == "twin_gate" && o.world_y < 0.0)
            .map(|o| [o.world_x, o.world_y])
            .unwrap_or(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);

        Self {
            ally_side,
            priors,
            backend,
            fog_model,
            enemies,
            zone_dist_secs: build_zone_shortest_time_matrix(geom),
            zone_walk_dist_units: build_zone_walk_only_distance_matrix(geom),
            lane_samplers: [
                LaneSplineSampler::from_points(&geom.lane_splines[0]),
                LaneSplineSampler::from_points(&geom.lane_splines[1]),
                LaneSplineSampler::from_points(&geom.lane_splines[2]),
            ],
            enemy_outpost_world: side_outpost_world(geom, ally_side.opposite()),
            north_gate_world,
            south_gate_world,
            last_tick_clock: None,
            smoothed_danger: [0.0; TacticalZoneId::COUNT],
            smoothed_farm_rec: [0.0; TacticalZoneId::COUNT],
            has_smoothed: false,
            prev_safe_zones: Vec::new(),
            prev_danger_zones: Vec::new(),
            prev_evac_zones: Vec::new(),
            active_smoke_risk: RiskLevel::Safe,
            smoke_elevated_secs: 0.0,
            smoke_clear_secs: 0.0,
            danger_hold_secs: [0.0; TacticalZoneId::COUNT],
            danger_locked_tag: std::array::from_fn(|_| None),
            evac_active: false,
            evac_enter_secs: 0.0,
            evac_exit_secs: 0.0,
            evac_zone_hold_secs: [0.0; TacticalZoneId::COUNT],
            smoothed_anchor_uv: [None; TacticalZoneId::COUNT],
            smoothed_risk_field_32: [0.0; 32 * 32],
            has_risk_field_smoothed: false,
            smoothed_fog_risk_field_32: [0.0; 32 * 32],
            has_fog_risk_field_smoothed: false,
            threat_tracker: PersistentThreatTracker::new(),
            last_zone_danger_features: [[0.0; ZONE_DANGER_FEATURE_DIM]; TacticalZoneId::COUNT],
            prev_hunt_zones: HashMap::new(),
            prev_hunt_order: Vec::new(),
            smoothed_hunt_scores: HashMap::new(),
            smoothed_hunt_uv: HashMap::new(),
        }
    }

    pub fn enemy_zone_probs(&self, hero_id: u32) -> Option<&[f32; TacticalZoneId::COUNT]> {
        self.enemies
            .iter()
            .find(|e| e.hero_id == hero_id)
            .map(|e| &e.zone_probs)
    }

    /// Returns the exact canonical 14-dim zone danger features computed during the latest tick
    /// (enables 100% zero-skew offline training export directly from `TacticalEngine`).
    pub fn last_zone_danger_features(
        &self,
    ) -> &[[f32; ZONE_DANGER_FEATURE_DIM]; TacticalZoneId::COUNT] {
        &self.last_zone_danger_features
    }

    #[cfg(test)]
    pub fn enemy_intent_shares(&self, hero_id: u32) -> Option<[f32; INTENT_COUNT]> {
        self.enemies
            .iter()
            .find(|e| e.hero_id == hero_id)
            .map(|e| e.intent_shares())
    }

    /// Advances the 18-zone probability diffusion model and generates the complete
    /// Farm / Hunt tactical snapshot for the overlay HUD.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_tick(
        &mut self,
        geom: &MapGeometry742a,
        map_clock: &LiveMapClockState,
        self_hero: &SelfLiveHeroState,
        minimap_frame: &MinimapFrameResult,
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        item_store: &EnemyItemStore,
        hero_db: &dyn HeroNameResolver,
        mode: TacticalHudMode,
        click_through: bool,
    ) -> TacticalSnapshotPayload {
        self.evaluate_tick_with_dt(
            geom,
            map_clock,
            self_hero,
            minimap_frame,
            tracked_enemies,
            item_store,
            hero_db,
            mode,
            click_through,
            None,
        )
    }

    /// Advances the spatiotemporal model with an optional sub-second wall-clock `dt_override_secs`
    /// so high-frequency live `force_emit` updates use exact continuous-time exponential decay.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_tick_with_dt(
        &mut self,
        geom: &MapGeometry742a,
        map_clock: &LiveMapClockState,
        self_hero: &SelfLiveHeroState,
        minimap_frame: &MinimapFrameResult,
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        item_store: &EnemyItemStore,
        hero_db: &dyn HeroNameResolver,
        mode: TacticalHudMode,
        click_through: bool,
        dt_override_secs: Option<f32>,
    ) -> TacticalSnapshotPayload {
        let clock = map_clock.clock_time;
        let dt = match dt_override_secs {
            Some(d) => d.clamp(0.01, 4.0),
            None => self
                .last_tick_clock
                .map(|prev| (clock - prev).max(0) as f32)
                .unwrap_or(1.0)
                .clamp(0.05, 4.0),
        };
        self.last_tick_clock = Some(clock);

        let enemy_side = self.ally_side.opposite();
        let enemy_base = match enemy_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };

        // Precompute zone-level tower alive masks (combine GSI friendly buildings + minimap outer towers)
        let mut ally_tower_in_zone = [false; TacticalZoneId::COUNT];
        let mut enemy_tower_in_zone = [false; TacticalZoneId::COUNT];
        let mut alive_ally_tower_uvs: Vec<[f32; 2]> = Vec::with_capacity(11);
        let mut alive_enemy_tower_worlds: Vec<[f32; 2]> = Vec::with_capacity(14);
        alive_enemy_tower_worlds.push(geom.zones[enemy_base.index()].center_world);
        for t in &geom.towers {
            let alive = if let Some(&(hp, _)) = map_clock.building_hp.get(&t.entity_name) {
                hp > 0
            } else if t.tier <= 2 {
                minimap_frame
                    .outer_tower_alive
                    .get(&t.entity_name)
                    .copied()
                    .unwrap_or(true)
            } else {
                true
            };
            if alive {
                if t.side == self.ally_side {
                    ally_tower_in_zone[t.zone_id.index()] = true;
                    alive_ally_tower_uvs.push(t.uv);
                } else {
                    enemy_tower_in_zone[t.zone_id.index()] = true;
                    alive_enemy_tower_worlds.push([t.world_x, t.world_y]);
                }
            }
        }

        // Precompute 32x32 ally vision coverage per zone
        let mut vision_cov = [0.0f32; TacticalZoneId::COUNT];
        for z in TacticalZoneId::ALL {
            vision_cov[z.index()] = minimap_frame.vision_grid.zone_coverage(geom, z);
        }

        let self_uv = if self_hero.has_pos {
            Some(geom.overview.world_to_uv(self_hero.xpos, self_hero.ypos))
        } else {
            None
        };

        // Precompute Enemy Accounting before smoke/danger evaluation:
        // combine confirmed live minimap sightings with crowded teamfight hotspot headcount
        // (`zone_crowded_enemy_floor`) so a 5-man Bot push with overlapping icons never trips
        // a bogus "3+ missing smoke" alarm or paints empty Top Triangle red!
        let mut vis_count_in_zone = [0u8; TacticalZoneId::COUNT];
        let mut alive_total = 0usize;
        let mut alive_visible_count = 0usize;
        for slot in &self.enemies {
            let tm = tracked_enemies.get(&slot.hero_id);
            let alive = tm.map(|m| m.alive).unwrap_or(true);
            if !alive {
                continue;
            }
            alive_total += 1;
            if let Some(m) = tm {
                if m.visible_now {
                    // Only credible sightings (high confidence, multi-frame streak, or replay/legacy
                    // ground truth with `observation_confidence == 0.0`) clear `unaccounted_enemies`
                    // so a single low-confidence CV blip never cancels active smoke/fog warnings.
                    let credible_vis = m.observation_confidence <= 0.0
                        || m.observation_confidence >= 0.65
                        || m.visible_streak_frames >= 2;
                    if credible_vis {
                        alive_visible_count += 1;
                        if let Some(vz) = m.last_seen_zone {
                            vis_count_in_zone[vz.index()] =
                                vis_count_in_zone[vz.index()].saturating_add(1);
                        }
                    }
                }
            }
        }
        let mut crowded_extra_in_zone = [0u8; TacticalZoneId::COUNT];
        let mut crowded_extra_total = 0usize;
        for zi in 0..TacticalZoneId::COUNT {
            let extra =
                minimap_frame.zone_crowded_enemy_floor[zi].saturating_sub(vis_count_in_zone[zi]);
            crowded_extra_in_zone[zi] = extra;
            crowded_extra_total += extra as usize;
        }
        let effective_accounted = (alive_visible_count + crowded_extra_total).min(alive_total);
        let unaccounted_enemies = alive_total.saturating_sub(effective_accounted);

        // 1. Smoke / Group-up Global Alert Detector with temporal debounce (prevents 1-frame
        // minimap CV occlusion from flashing the entire map red while reacting immediately to
        // confirmed consumable smoke deltas or initial startup state).
        let (raw_smoke_risk, mut global_alerts, confirmed_smoke_delta) = self
            .detect_smoke_and_alerts(
                clock,
                tracked_enemies,
                item_store,
                hero_db,
                unaccounted_enemies,
            );
        let risk_ord = |r: RiskLevel| -> u8 {
            match r {
                RiskLevel::Safe => 0,
                RiskLevel::Caution => 1,
                RiskLevel::Danger => 2,
                RiskLevel::Critical => 3,
            }
        };
        let smoke_risk = if !self.has_smoothed || confirmed_smoke_delta {
            self.active_smoke_risk = raw_smoke_risk;
            self.smoke_elevated_secs = 0.0;
            self.smoke_clear_secs = 0.0;
            raw_smoke_risk
        } else if unaccounted_enemies == 0 && risk_ord(raw_smoke_risk) == 0 {
            // All alive enemies cleanly accounted for -> clear immediately.
            self.active_smoke_risk = RiskLevel::Safe;
            self.smoke_elevated_secs = 0.0;
            self.smoke_clear_secs = 0.0;
            RiskLevel::Safe
        } else if risk_ord(raw_smoke_risk) > risk_ord(self.active_smoke_risk) {
            self.smoke_clear_secs = 0.0;
            self.smoke_elevated_secs += dt;
            if self.smoke_elevated_secs >= 2.0 {
                self.active_smoke_risk = raw_smoke_risk;
                self.smoke_elevated_secs = 0.0;
            }
            self.active_smoke_risk
        } else if risk_ord(raw_smoke_risk) < risk_ord(self.active_smoke_risk) {
            self.smoke_elevated_secs = 0.0;
            self.smoke_clear_secs += dt;
            if self.smoke_clear_secs >= 3.0 {
                self.active_smoke_risk = raw_smoke_risk;
                self.smoke_clear_secs = 0.0;
            }
            self.active_smoke_risk
        } else {
            self.smoke_elevated_secs = 0.0;
            self.smoke_clear_secs = 0.0;
            self.active_smoke_risk
        };
        // Suppress transient fog-smoke banner while missing-headcount debounce is still warming up.
        if risk_ord(smoke_risk) < risk_ord(RiskLevel::Danger) {
            global_alerts.retain(|a| a.id != "fog_smoke_group");
        }

        // 2. Build player-observable 3-intent context (exposed ally 1/2/3 cores + visible enemy
        // core shadow anchors + enemy farm attractiveness; strictly zero fog-of-war leakage!)
        let intent_ctx = self.build_intent_context(
            clock,
            map_clock.daytime,
            enemy_side,
            enemy_base,
            &ally_tower_in_zone,
            &enemy_tower_in_zone,
            &alive_enemy_tower_worlds,
            &vision_cov,
            self_hero,
            minimap_frame,
            tracked_enemies,
            geom,
            smoke_risk,
        );

        // Build canonical 68-dim goal-driven spatiotemporal feature context (exact train-serve parity)
        let enemy_roster_pairs: Vec<(u32, Position)> = self
            .enemies
            .iter()
            .map(|e| (e.hero_id, e.assigned_pos))
            .collect();
        let mut extra_ally_cores = Vec::with_capacity(1);
        if self_hero.alive && self_hero.has_pos {
            let low_hp = self_hero.health_percent > 0 && self_hero.health_percent < 55;
            extra_ally_cores.push(([self_hero.xpos, self_hero.ypos], low_hp));
        }
        let (fog_ctx, _) = FogFeatureContext::build(
            geom,
            &self.zone_walk_dist_units,
            &self.lane_samplers,
            self.ally_side,
            map_clock,
            minimap_frame,
            tracked_enemies,
            &enemy_roster_pairs,
            &extra_ally_cores,
        );

        // 3. Advance goal-driven calibrated spatiotemporal model (or legacy 54-state HMM baseline)
        for idx in 0..self.enemies.len() {
            let hid = self.enemies[idx].hero_id;
            self.enemies[idx]
                .trajectory
                .update(dt, tracked_enemies.get(&hid));
            self.enemies[idx].stage1_logits = None;
            self.step_single_enemy(
                idx,
                dt,
                &vision_cov,
                tracked_enemies,
                item_store,
                geom,
                &intent_ctx,
                &fog_ctx,
            );
        }

        // 3b. Optional Stage-2 multi-enemy joint convergence refinement (GBDT backend only)
        if self.backend == FogPredictorBackend::CalibratedGbdt {
            if let Some(model) = self.fog_model.as_ref().filter(|m| m.has_stage2()) {
                let n_e = self.enemies.len();
                let mut s1_probs = vec![[0.0f32; TacticalZoneId::COUNT]; n_e];
                let mut is_missing = vec![false; n_e];
                for i in 0..n_e {
                    s1_probs[i] = self.enemies[i].zone_probs;
                    is_missing[i] = self.enemies[i].stage1_logits.is_some();
                }
                for i in 0..n_e {
                    let Some(l1) = self.enemies[i].stage1_logits else {
                        continue;
                    };
                    let mut other_sum = [0.0f32; TacticalZoneId::COUNT];
                    let mut other_pm = [0.0f32; TacticalZoneId::COUNT];
                    let mut other_carry = [0.0f32; TacticalZoneId::COUNT];
                    for j in 0..n_e {
                        if j == i || !is_missing[j] {
                            continue;
                        }
                        let j_is_carry = self.enemies[j].assigned_pos == Position::Safe;
                        for zi in 0..TacticalZoneId::COUNT {
                            let pj = s1_probs[j][zi];
                            other_sum[zi] += pj;
                            if j_is_carry {
                                other_carry[zi] += pj;
                            } else {
                                other_pm[zi] += pj;
                            }
                        }
                    }
                    let hid = self.enemies[i].hero_id;
                    let m = tracked_enemies.get(&hid);
                    let q = EnemyFogQuery {
                        hero_id: hid,
                        assigned_pos: self.enemies[i].assigned_pos,
                        farm_vs_gank_bias: self.enemies[i].profile.farm_vs_gank_bias,
                        base_move_speed: self.enemies[i].base_move_speed,
                        eff_move_speed: estimate_enemy_move_speed(
                            self.enemies[i].base_move_speed,
                            clock,
                        ),
                        global_reach: self.enemies[i].profile.global_reach,
                        missing_secs: m.map(|x| x.missing_secs).unwrap_or(5.0),
                        just_respawned: self.enemies[i].just_respawned,
                        last_seen_zone: m.and_then(|x| x.last_seen_zone),
                        last_seen_world: m.and_then(|x| x.last_seen_world),
                        exit_heading: None,
                        prev_seen_zone: None,
                        prev_seen_world: None,
                        recent_zone_affinity: [0.0; TacticalZoneId::COUNT],
                        exit_speed: 0.0,
                        visible_streak_secs: 0.0,
                    };
                    let refined = model.refine_stage2_distribution(
                        geom,
                        &fog_ctx,
                        &q,
                        &s1_probs[i],
                        &l1,
                        &other_sum,
                        &other_pm,
                        &other_carry,
                    );
                    for (zi, &new_m) in refined.iter().enumerate() {
                        let old_m = self.enemies[i].zone_probs[zi];
                        if old_m > 1e-7 {
                            let scale = new_m / old_m;
                            for slot_p in &mut self.enemies[i].joint_probs[zi] {
                                *slot_p *= scale;
                            }
                        } else if new_m > 1e-7 {
                            let base_i = role_base_intent_prior(
                                self.enemies[i].assigned_pos,
                                self.enemies[i].profile.farm_vs_gank_bias,
                            );
                            for (dst, &bi) in self.enemies[i].joint_probs[zi]
                                .iter_mut()
                                .zip(base_i.iter())
                            {
                                *dst = new_m * bi;
                            }
                        }
                    }
                    self.enemies[i].sync_marginals();
                }
            }
        }

        // 3. Per-hero dynamic threat score against the local player (using GSI self_hero)
        let mut hero_threats: HashMap<u32, f32> = HashMap::new();
        let mut global_reach_bias = 0.0f32;
        for slot in &self.enemies {
            let alive = tracked_enemies
                .get(&slot.hero_id)
                .map(|m| m.alive)
                .unwrap_or(true);
            if !alive {
                hero_threats.insert(slot.hero_id, 0.0);
                continue;
            }
            let threat = self.compute_hero_threat(slot, item_store, self_hero, clock);
            hero_threats.insert(slot.hero_id, threat);

            // Global threat heroes maintain a baseline danger floor (attenuated when currently
            // visibly busy elsewhere on the map; never sufficient by itself to draw red rings).
            if let Some(gr) = slot.profile.global_reach {
                let vis_now = tracked_enemies
                    .get(&slot.hero_id)
                    .map(|m| m.visible_now)
                    .unwrap_or(false);
                let base_floor = match gr {
                    GlobalReachKind::GlobalTeleport | GlobalReachKind::GlobalCharge => 0.20,
                    GlobalReachKind::GlobalNukeVision => 0.08,
                    GlobalReachKind::LongRangeZip => 0.06,
                };
                let vis_scale = if vis_now { 0.45 } else { 1.0 };
                global_reach_bias += base_floor * vis_scale * (threat / 1.8).clamp(0.4, 1.5);
            }
        }
        global_reach_bias = global_reach_bias.min(0.36);

        // 4. FarmScorer: Danger(z), 7.42a Yield(z, clock), Top 2 Safe & Top 2 Danger Zones
        let ally_safelane_t1_name = match self.ally_side {
            Side::Radiant => "dota_goodguys_tower1_bot",
            Side::Dire => "dota_badguys_tower1_top",
        };
        let ally_safelane_t1_alive =
            if let Some(&(hp, _)) = map_clock.building_hp.get(ally_safelane_t1_name) {
                hp > 0
            } else {
                minimap_frame
                    .outer_tower_alive
                    .get(ally_safelane_t1_name)
                    .copied()
                    .unwrap_or(true)
            };

        let smoke_zone_bias = if unaccounted_enemies == 0 {
            0.0
        } else {
            match smoke_risk {
                RiskLevel::Critical => 0.30,
                RiskLevel::Danger => 0.18,
                RiskLevel::Caution => 0.10,
                RiskLevel::Safe => 0.0,
            }
        };

        let mut raw_yields = [0.0f32; TacticalZoneId::COUNT];
        let mut max_raw_yield = 1.0f32;
        for z in &geom.zones {
            let mut y_gold = 0.0f32;
            for &cidx in &z.camp_indices {
                if let Some(camp) = geom.camps.get(cidx) {
                    let (g, x) = camp.expected_bounty_at(clock, camp.avg_creep_count);
                    y_gold += g + 0.30 * x;
                }
            }
            // Add 7.42a lane creep wave value if a lane front is in this zone
            for cf in &minimap_frame.creep_fronts {
                if cf.zone_id == Some(z.id) {
                    y_gold += lane_wave_expected_gold_742a(clock) * 1.15;
                }
            }
            raw_yields[z.id.index()] = y_gold;
            if y_gold > max_raw_yield {
                max_raw_yield = y_gold;
            }
        }

        let mut zone_states = Vec::with_capacity(TacticalZoneId::COUNT);
        let mut direct_threat_zone = [false; TacticalZoneId::COUNT];
        let mut neighbor_threat_zone = [false; TacticalZoneId::COUNT];
        let mut observed_expected_enemies = [0.0f32; TacticalZoneId::COUNT];
        let mut observed_local_danger = [0.0f32; TacticalZoneId::COUNT];
        for slot in &self.enemies {
            if let Some(m) = tracked_enemies.get(&slot.hero_id) {
                // Keep the direct-sighting marker actionable for only a short window. The HMM
                // still carries the probability mass after this point, while a stale boolean
                // marker would hard-block farming in a zone for 35 seconds after rotation.
                let credible_obs = m.observation_confidence <= 0.0
                    || m.observation_confidence >= 0.60
                    || m.visible_streak_frames >= 2;
                if m.alive
                    && credible_obs
                    && (m.visible_now || (m.last_seen_clock.is_some() && m.missing_secs <= 8.0))
                {
                    if let Some(obs_z) = m.last_seen_zone {
                        direct_threat_zone[obs_z.index()] = true;
                        for edge in &geom.zones[obs_z.index()].edges {
                            // Never mark the opposite corner of the map as an instant "adjacent"
                            // threat zone across Twin Gate when an enemy shows on their own lane!
                            if !edge.via_twin_gate {
                                neighbor_threat_zone[edge.to.index()] = true;
                            }
                        }
                    }
                }
            }
        }
        // Any zone with a crowded teamfight hotspot is also a direct threat zone
        for (zi, &extra) in crowded_extra_in_zone.iter().enumerate() {
            if extra > 0 {
                direct_threat_zone[zi] = true;
            }
        }

        // Precompute per-zone expected enemy counts for calibrated Zone-Level GBDTs (including
        // crowded teamfight extra enemies so runtime features match offline zero-skew export).
        let mut zone_expected_all = [0.0f32; TacticalZoneId::COUNT];
        let mut zone_playmaker_exp = [0.0f32; TacticalZoneId::COUNT];
        let mut zone_not_present = [1.0f32; TacticalZoneId::COUNT];
        let mut zone_max_single_p = [0.0f32; TacticalZoneId::COUNT];
        for slot in &self.enemies {
            let tm = tracked_enemies.get(&slot.hero_id);
            let is_alive = tm.map(|m| m.alive).unwrap_or(true);
            if !is_alive {
                continue;
            }
            let is_vis = tm.map(|m| m.visible_now).unwrap_or(false);
            if !is_vis && unaccounted_enemies == 0 {
                continue;
            }
            let is_pm = slot.assigned_pos != Position::Safe;
            for zi in 0..TacticalZoneId::COUNT {
                let p = slot.zone_probs[zi].clamp(0.0, 1.0);
                zone_expected_all[zi] += p;
                if is_pm {
                    zone_playmaker_exp[zi] += p;
                }
                zone_not_present[zi] *= 1.0 - p;
                if p > zone_max_single_p[zi] {
                    zone_max_single_p[zi] = p;
                }
            }
        }
        for zi in 0..TacticalZoneId::COUNT {
            let extra = crowded_extra_in_zone[zi];
            if extra > 0 {
                let ef = extra as f32;
                zone_expected_all[zi] = (zone_expected_all[zi] + 0.85 * ef).min(5.0);
                zone_playmaker_exp[zi] = (zone_playmaker_exp[zi] + 0.65 * ef).min(4.0);
                zone_not_present[zi] *= 0.10f32.powi(extra as i32);
                zone_max_single_p[zi] = zone_max_single_p[zi].max(0.85);
            }
        }

        // Precompute nearby allied backup headcount per zone (excluding local player self so
        // you never count yourself as your own counter-initiation shield!).
        let self_world = if self_hero.alive && self_hero.has_pos {
            Some([self_hero.xpos, self_hero.ypos])
        } else {
            None
        };
        let mut distinct_other_allies: Vec<[f32; 2]> = Vec::with_capacity(4);
        for &(hid, aw) in &minimap_frame.ally_core_positions {
            if self_hero.hero_id == Some(hid) {
                continue;
            }
            if let Some(sw) = self_world {
                let d_self = ((aw[0] - sw[0]).powi(2) + (aw[1] - sw[1]).powi(2)).sqrt();
                if d_self <= 650.0 {
                    continue;
                }
            }
            let dup = distinct_other_allies
                .iter()
                .any(|p| ((p[0] - aw[0]).powi(2) + (p[1] - aw[1]).powi(2)).sqrt() <= 350.0);
            if !dup {
                distinct_other_allies.push(aw);
            }
        }
        let mut ally_backup_in_zone = [0u8; TacticalZoneId::COUNT];
        for z in &geom.zones {
            let zi = z.id.index();
            let mut cnt = 0u8;
            for &aw in &distinct_other_allies {
                let d = ((aw[0] - z.center_world[0]).powi(2)
                    + (aw[1] - z.center_world[1]).powi(2))
                .sqrt();
                if d <= (z.radius_world + 600.0).max(2500.0) {
                    cnt = cnt.saturating_add(1);
                }
            }
            ally_backup_in_zone[zi] = cnt;
        }
        let ally_backup_near_self: u8 = self_world
            .map(|sw| {
                distinct_other_allies
                    .iter()
                    .filter(|p| ((p[0] - sw[0]).powi(2) + (p[1] - sw[1]).powi(2)).sqrt() <= 2400.0)
                    .count()
                    .min(4) as u8
            })
            .unwrap_or(0);

        // Precompute threat approach corridor mask for entry-point vision barrier (`VisionGrid32`)
        let mut threat_corridors = [false; TacticalZoneId::COUNT];
        for zi in 0..TacticalZoneId::COUNT {
            let zid = TacticalZoneId::ALL[zi];
            if zid.owner_side() != Some(self.ally_side)
                || direct_threat_zone[zi]
                || zone_expected_all[zi] >= 0.35
            {
                threat_corridors[zi] = true;
            }
        }

        for z in &geom.zones {
            let zi = z.id.index();
            let mut expected_enemies = 0.0f32;
            let mut raw_danger = 0.0f32;
            let mut top_threat_hero: Option<(u32, f32)> = None;
            // Dynamic threat anchor accumulator (stabilized weakly toward zone center)
            let mut ax_sum = z.center_world[0] * 0.30;
            let mut ay_sum = z.center_world[1] * 0.30;
            let mut aw_sum = 0.30f32;

            for slot in &self.enemies {
                let tm = tracked_enemies.get(&slot.hero_id);
                let is_alive = tm.map(|m| m.alive).unwrap_or(true);
                if !is_alive {
                    continue;
                }
                let is_vis = tm.map(|m| m.visible_now).unwrap_or(false);
                // When ALL alive enemies are visibly accounted for (including stacked teamfight
                // clusters), fog-only residuals from occluded teammates must NOT inject phantom
                // danger into far-away lanes/triangles!
                if !is_vis && unaccounted_enemies == 0 {
                    continue;
                }
                let ever_seen = tm.and_then(|m| m.last_seen_clock).is_some() || is_vis;
                let miss_s = tm.map(|m| m.missing_secs).unwrap_or(0.0);
                let p_here = slot.zone_probs[zi];
                expected_enemies += p_here;
                let eff_here = if is_vis {
                    p_here
                } else {
                    slot.fog_weighted_zone_mass(zi)
                };
                let mut eff_neighbor = 0.0f32;
                for edge in &z.edges {
                    if edge.via_twin_gate && (is_vis || miss_s < 6.0) {
                        continue;
                    }
                    let w = if edge.via_twin_gate { 0.14 } else { 0.35 };
                    let ej = edge.to.index();
                    let nb_mass = if is_vis {
                        slot.zone_probs[ej]
                    } else {
                        slot.fog_weighted_zone_mass(ej)
                    };
                    eff_neighbor += w * nb_mass;
                }
                let t = hero_threats.get(&slot.hero_id).copied().unwrap_or(0.0);
                let mut contrib = (eff_here + eff_neighbor) * t;
                // Blind mid-match prior (`!ever_seen`) must never manufacture red danger rings
                // in unspotted triangles before that hero has actually been observed on minimap.
                if !ever_seen {
                    contrib *= 0.20;
                } else {
                    // When 3+ enemies are visibly accounted for elsewhere (e.g. Bot push) and only
                    // 1 enemy is unaccounted for >25s, damp diffuse long-missing background bleed.
                    if !is_vis
                        && unaccounted_enemies == 1
                        && effective_accounted >= 3
                        && miss_s >= 25.0
                    {
                        contrib *= 0.65;
                    }
                    observed_expected_enemies[zi] += p_here;
                    observed_local_danger[zi] += contrib;
                }
                raw_danger += contrib;
                // Only attribute a zone's danger label to an observed hero with genuine reachable
                // presence here (never blame an unseen seed or distant ~0% spillover).
                let credible_for_zone = ever_seen
                    && if is_vis {
                        p_here >= 0.25 || direct_threat_zone[zi]
                    } else {
                        p_here >= 0.14 || (p_here >= 0.08 && eff_neighbor >= 0.14)
                    };
                if credible_for_zone
                    && contrib > 0.24
                    && top_threat_hero
                        .map(|(_, best)| contrib > best)
                        .unwrap_or(true)
                {
                    top_threat_hero = Some((slot.hero_id, contrib));
                }
                // Accumulate dynamic threat anchor inside zone `zi` from actual sightings,
                // exit-heading projections, or approach choke points (instead of static centroid).
                if ever_seen && t > 0.10 {
                    if let Some(lw) = tm.and_then(|m| m.last_seen_world) {
                        let last_z = tm.and_then(|m| m.last_seen_zone);
                        if is_vis && last_z == Some(z.id) {
                            let w_pt = 1.60 * t;
                            ax_sum += lw[0] * w_pt;
                            ay_sum += lw[1] * w_pt;
                            aw_sum += w_pt;
                        } else if !is_vis && p_here >= 0.12 {
                            if last_z == Some(z.id) && miss_s <= 18.0 {
                                let mut px = lw[0];
                                let mut py = lw[1];
                                if let Some((hvec, hconf)) = resolve_exit_heading(tm) {
                                    let step = miss_s.min(8.0) * 180.0 * hconf;
                                    px += hvec[0] * step;
                                    py += hvec[1] * step;
                                }
                                let dx = px - z.center_world[0];
                                let dy = py - z.center_world[1];
                                let dist = (dx * dx + dy * dy).sqrt();
                                let max_r = z.radius_world * 0.85;
                                if dist > max_r && dist > 1.0 {
                                    px = z.center_world[0] + dx * (max_r / dist);
                                    py = z.center_world[1] + dy * (max_r / dist);
                                }
                                let w_pt = 1.10 * p_here * t;
                                ax_sum += px * w_pt;
                                ay_sum += py * w_pt;
                                aw_sum += w_pt;
                            } else if let Some(lz) = last_z {
                                if z.edges.iter().any(|e| !e.via_twin_gate && e.to == lz) {
                                    let choke_x = z.center_world[0] * 0.65 + lw[0] * 0.35;
                                    let choke_y = z.center_world[1] * 0.65 + lw[1] * 0.35;
                                    let w_pt = 0.85 * p_here * t;
                                    ax_sum += choke_x * w_pt;
                                    ay_sum += choke_y * w_pt;
                                    aw_sum += w_pt;
                                }
                            }
                        }
                    }
                }
            }

            // Add crowded teamfight extra enemies directly to the fight zone (e.g. stacked Bot)
            if crowded_extra_in_zone[zi] > 0 {
                let extra = crowded_extra_in_zone[zi] as f32;
                expected_enemies += 0.85 * extra;
                observed_expected_enemies[zi] += 0.85 * extra;
                raw_danger += 0.95 * extra;
                observed_local_danger[zi] += 0.95 * extra;
            }

            // Anonymous red clusters fallback (SimpleRedGreenArrows mode)
            for uv in &minimap_frame.anonymous_enemy_clusters {
                let w = geom.overview.uv_to_world(uv[0], uv[1]);
                if geom.locate_zone(w[0], w[1]) == z.id {
                    expected_enemies += 0.9;
                    observed_expected_enemies[zi] += 0.9;
                    raw_danger += 1.25;
                    observed_local_danger[zi] += 1.25;
                    direct_threat_zone[zi] = true;
                    ax_sum += w[0] * 1.40;
                    ay_sum += w[1] * 1.40;
                    aw_sum += 1.40;
                }
            }

            // Apply global reach floor + smoke/territory bias, strictly scaled by how many
            // alive enemies are genuinely unaccounted for (`unaccounted_enemies`).
            // When all 5 enemies are accounted for on Bot Lane (`unaccounted_enemies == 0`),
            // far-away zones like Top Triangle stay strictly Safe!
            let is_ally_base = z.id
                == match self.ally_side {
                    Side::Radiant => TacticalZoneId::RadiantBase,
                    Side::Dire => TacticalZoneId::DireBase,
                };
            let is_enemy_base = z.id == enemy_base;
            let is_contested_river = z.id.is_contested_river();
            let has_ally_tower = ally_tower_in_zone[zi];
            let has_ally_vision = vision_cov[zi] >= 0.42;
            let smoke_active = matches!(smoke_risk, RiskLevel::Danger | RiskLevel::Critical);
            let raw_barrier =
                minimap_frame
                    .vision_grid
                    .zone_corridor_barrier(geom, z.id, &threat_corridors);
            // Under Smoke of Deceit, Observer Ward entry barriers cannot stop smoked enemies.
            let barrier_vision = match smoke_risk {
                RiskLevel::Critical => 0.0,
                RiskLevel::Danger => raw_barrier * 0.20,
                RiskLevel::Caution => raw_barrier * 0.65,
                RiskLevel::Safe => raw_barrier,
            };
            let ally_backup = ally_backup_in_zone[zi];

            if !is_ally_base {
                raw_danger += global_reach_bias * if has_ally_vision { 0.50 } else { 0.85 };
                // Observer wards do NOT reveal Smoke of Deceit! When smoke is suspected/confirmed,
                // only standing allied towers or nearby allies break smoke at 1025 range.
                if smoke_active {
                    let smoke_break_scale = if has_ally_tower || ally_backup >= 1 {
                        0.45
                    } else {
                        1.0
                    };
                    raw_danger += smoke_zone_bias * smoke_break_scale;
                } else if !has_ally_vision && barrier_vision < 0.50 {
                    raw_danger += smoke_zone_bias;
                }
                if unaccounted_enemies > 0 {
                    if z.id.owner_side() == Some(enemy_side) {
                        let base_terr = match unaccounted_enemies {
                            1 => 0.14,
                            2 => 0.26,
                            _ => 0.42,
                        };
                        raw_danger += base_terr
                            * if (has_ally_vision || barrier_vision >= 0.55) && !smoke_active {
                                0.65
                            } else {
                                1.0
                            };
                    } else if z.id.owner_side().is_none() {
                        let scale = (unaccounted_enemies.min(3) as f32) / 3.0;
                        raw_danger +=
                            if (has_ally_vision || barrier_vision >= 0.55) && !smoke_active {
                                0.06 * scale
                            } else {
                                0.16 * scale
                            };
                    }
                    if unaccounted_enemies >= 3
                        && (!has_ally_vision || smoke_active)
                        && barrier_vision < 0.50
                        && !has_ally_tower
                    {
                        raw_danger += 0.08 * (unaccounted_enemies - 2) as f32;
                    }
                }
            }
            if is_enemy_base {
                raw_danger += 1.6;
            }
            if has_ally_tower {
                raw_danger -= 0.30;
            }
            if has_ally_vision {
                // Under Smoke of Deceit, ward coverage cannot guarantee an enemy-free zone.
                let vision_discount = match smoke_risk {
                    RiskLevel::Critical => 0.0,
                    RiskLevel::Danger => 0.06,
                    RiskLevel::Caution => 0.14,
                    RiskLevel::Safe => 0.22,
                };
                raw_danger -= vision_discount;
                raw_danger -= 0.06 * barrier_vision;
            } else if barrier_vision >= 0.30 {
                // Choke/entry-corridor ward barrier protects jungle even when center is dark.
                raw_danger -= 0.20 * barrier_vision;
            }
            // Ally counter-initiation buffer: nearby allies lower pickoff danger unless heavily
            // outnumbered by a full enemy group/teamfight.
            if ally_backup >= 1
                && crowded_extra_in_zone[zi] < 2
                && expected_enemies <= (ally_backup as f32) + 1.2
            {
                raw_danger -= 0.16 * (ally_backup as f32).min(2.0);
            }
            // Classic Dota 2 dead-lane penalty (only meaningful when at least 1 enemy is missing)
            if unaccounted_enemies >= 1
                && z.is_dead_lane_for == Some(self.ally_side)
                && !ally_safelane_t1_alive
                && (!has_ally_vision || smoke_active)
                && barrier_vision < 0.50
            {
                raw_danger += 0.28;
            }

            let any_p = (1.0 - zone_not_present[zi]).clamp(0.0, 1.0);
            let vis_here = (vis_count_in_zone[zi] + crowded_extra_in_zone[zi]) as f32;
            let z_feats = extract_zone_danger_features(
                geom,
                &fog_ctx,
                zi,
                &zone_expected_all,
                any_p,
                zone_playmaker_exp[zi],
                vis_here,
                zone_max_single_p[zi],
                vision_cov[zi],
            );
            self.last_zone_danger_features[zi] = z_feats;

            let mut raw_danger_score = (1.0 - (-0.36 * raw_danger.max(0.0)).exp()).clamp(0.0, 1.0);
            // Blend calibrated Zone-Level Pre-Gank GBDT + Victim-Unbiased Counterfactual Ambush
            // GBDT when present & enemy threat exists here.
            if self.backend == FogPredictorBackend::CalibratedGbdt
                && !is_ally_base
                && (unaccounted_enemies > 0 || direct_threat_zone[zi] || neighbor_threat_zone[zi])
            {
                if let Some(model) = self.fog_model.as_ref() {
                    let pg_opt = model.predict_zone_pre_gank_prob(&z_feats);
                    let amb_opt = model.predict_zone_ambush_prob(&z_feats);
                    match (pg_opt, amb_opt) {
                        (Some(pg_prob), Some(amb_prob)) => {
                            raw_danger_score = (0.56 * raw_danger_score
                                + 0.26 * pg_prob.clamp(0.0, 1.0)
                                + 0.18 * amb_prob.clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                        }
                        (Some(pg_prob), None) => {
                            raw_danger_score =
                                (0.62 * raw_danger_score + 0.38 * pg_prob.clamp(0.0, 1.0))
                                    .clamp(0.0, 1.0);
                        }
                        (None, Some(amb_prob)) => {
                            raw_danger_score =
                                (0.70 * raw_danger_score + 0.30 * amb_prob.clamp(0.0, 1.0))
                                    .clamp(0.0, 1.0);
                        }
                        (None, None) => {}
                    }
                }
            }
            let farm_yield_score = (raw_yields[zi] / max_raw_yield).clamp(0.0, 1.0);

            // Never recommend Base / Roshan / MidRiver corridors or actively enemy-occupied zones
            // as "safe farming zones". Prefer protected ally-side zones behind standing towers
            // and penalize zones 1 hop from a currently-spotted enemy.
            let raw_farm_rec = if raw_danger_score >= 0.72
                || direct_threat_zone[zi]
                || is_enemy_base
                || is_ally_base
                || is_contested_river
                || farm_yield_score < 0.22
            {
                0.0
            } else {
                let ally_home_bonus = if z.id.owner_side() == Some(self.ally_side) {
                    0.10
                } else {
                    0.0
                };
                let tower_safety_bonus = if has_ally_tower { 0.08 } else { 0.0 };
                let adj_threat_penalty = if neighbor_threat_zone[zi] { 0.14 } else { 0.0 };
                ((1.0 - raw_danger_score).powf(1.2) * (0.35 + 0.65 * farm_yield_score)
                    + ally_home_bonus
                    + tower_safety_bonus
                    - adj_threat_penalty)
                    .clamp(0.0, 1.0)
            };

            // Continuous-time asymmetric exponential smoothing `alpha = 1 - exp(-dt / tau)`:
            // - Rising threat uses `tau = 2.3s` (`alpha(1s) ~= 0.35`), reacting promptly while
            //   staying immune to high-frequency sub-second `force_emit` bursts.
            // - Decaying threat uses `tau = 5.0s` (`alpha(1s) ~= 0.18`), preventing 1-frame CV dips
            //   from strobing danger indicators on and off.
            let danger_score = if self.has_smoothed {
                let prev = self.smoothed_danger[zi];
                let tau = if raw_danger_score > prev { 2.3 } else { 5.0 };
                let alpha = exp_alpha(dt, tau);
                alpha * raw_danger_score + (1.0 - alpha) * prev
            } else {
                raw_danger_score
            };
            let farm_rec_score = if raw_farm_rec == 0.0 {
                0.0
            } else if self.has_smoothed {
                let alpha = exp_alpha(dt, 2.8);
                alpha * raw_farm_rec + (1.0 - alpha) * self.smoothed_farm_rec[zi]
            } else {
                raw_farm_rec
            };
            self.smoothed_danger[zi] = danger_score;
            self.smoothed_farm_rec[zi] = farm_rec_score;

            let risk_level = if danger_score >= ZONE_RISK_CRITICAL_MIN {
                RiskLevel::Critical
            } else if danger_score >= ZONE_RISK_DANGER_MIN {
                RiskLevel::Danger
            } else if danger_score >= ZONE_RISK_CAUTION_MIN {
                RiskLevel::Caution
            } else {
                RiskLevel::Safe
            };

            let vis_total_z = vis_count_in_zone[zi].saturating_add(crowded_extra_in_zone[zi]);
            let threat_source = if direct_threat_zone[zi] {
                ZoneThreatSource::Visible
            } else if unaccounted_enemies >= 1
                && smoke_active
                && observed_expected_enemies[zi] >= 0.36
            {
                ZoneThreatSource::SmokeFog
            } else if unaccounted_enemies >= 1 && observed_expected_enemies[zi] >= 0.42 {
                ZoneThreatSource::FogAmbush
            } else if neighbor_threat_zone[zi] && observed_local_danger[zi] >= 0.50 {
                ZoneThreatSource::Adjacent
            } else {
                ZoneThreatSource::None
            };

            let short_threat_hero = top_threat_hero.and_then(|(th_id, _)| {
                let nm = hero_db.hero_name(th_id);
                if nm.starts_with('H') && nm[1..].chars().all(|c| c.is_ascii_digit()) {
                    None
                } else {
                    Some(nm.chars().take(2).collect::<String>())
                }
            });
            let map_tag_short = match threat_source {
                ZoneThreatSource::SmokeFog => {
                    if danger_score >= ZONE_RISK_DANGER_MIN || smoke_risk == RiskLevel::Critical {
                        "雾危".to_string()
                    } else {
                        "防雾".to_string()
                    }
                }
                ZoneThreatSource::FogAmbush => {
                    if observed_expected_enemies[zi] >= 1.45 {
                        "疑2+".to_string()
                    } else if let Some(ref sn) = short_threat_hero {
                        format!("{sn}?")
                    } else if danger_score >= ZONE_RISK_DANGER_MIN {
                        "疑抓".to_string()
                    } else {
                        "疑敌".to_string()
                    }
                }
                ZoneThreatSource::Adjacent => {
                    if danger_score >= ZONE_RISK_DANGER_MIN {
                        "逼近".to_string()
                    } else {
                        "留意".to_string()
                    }
                }
                ZoneThreatSource::Visible => {
                    if vis_total_z >= 3 {
                        format!("{vis_total_z}人团")
                    } else if vis_total_z == 2 {
                        "双敌".to_string()
                    } else if let Some(ref sn) = short_threat_hero {
                        format!("{sn}!")
                    } else if danger_score >= ZONE_RISK_CRITICAL_MIN {
                        "高危".to_string()
                    } else {
                        "敌".to_string()
                    }
                }
                ZoneThreatSource::None => {
                    if danger_score >= ZONE_RISK_DANGER_MIN {
                        "危".to_string()
                    } else {
                        "留意".to_string()
                    }
                }
            };

            let reason_short = if let Some((th_id, _)) = top_threat_hero {
                let hname = hero_db.hero_name(th_id);
                let tm = tracked_enemies.get(&th_id);
                let is_vis = tm.map(|m| m.visible_now).unwrap_or(false);
                let ever_seen = tm.and_then(|m| m.last_seen_clock).is_some() || is_vis;
                let miss = tm.map(|m| m.missing_secs.round() as u32).unwrap_or(0);
                let spike = self.top_confirmed_item_tag(th_id, item_store);
                if is_vis {
                    if let Some(tag) = spike {
                        format!("{hname}[{tag}]在此")
                    } else {
                        format!("{hname}露头")
                    }
                } else if ever_seen && miss > 0 {
                    let intent_tag =
                        self.enemies
                            .iter()
                            .find(|e| e.hero_id == th_id)
                            .and_then(|slot| {
                                let (dom_i, dom_p) = slot.dominant_intent();
                                if dom_p >= 0.48 {
                                    match dom_i {
                                        INTENT_GANK => Some("疑抓"),
                                        INTENT_SHADOW => Some("疑蹲"),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            });
                    match (spike, intent_tag) {
                        (Some(tag), Some(it)) => format!("{hname}[{tag}]{it}{miss}s"),
                        (Some(tag), None) => format!("{hname}[{tag}]失{miss}s"),
                        (None, Some(it)) => format!("{hname}{it}{miss}s"),
                        (None, None) => format!("{hname}失{miss}s"),
                    }
                } else if z.id.owner_side() == Some(enemy_side) {
                    "敌方腹地".to_string()
                } else {
                    "迷雾高危".to_string()
                }
            } else if has_ally_tower && (has_ally_vision || barrier_vision >= 0.50) {
                "有塔有眼".to_string()
            } else if has_ally_vision {
                "视野安全".to_string()
            } else if barrier_vision >= 0.50 {
                "入口有眼".to_string()
            } else if ally_backup >= 1 && danger_score < ZONE_RISK_CAUTION_MIN {
                "队友护航".to_string()
            } else if farm_yield_score >= 0.55 {
                "野线肥沃".to_string()
            } else {
                "常规区域".to_string()
            };

            let anchor_uv = if (danger_score >= 0.30 || threat_source != ZoneThreatSource::None)
                && aw_sum > 0.35
            {
                let mut wx = ax_sum / aw_sum;
                let mut wy = ay_sum / aw_sum;
                let dx = wx - z.center_world[0];
                let dy = wy - z.center_world[1];
                let dist = (dx * dx + dy * dy).sqrt();
                let max_r = z.radius_world * 0.85;
                if dist > max_r && dist > 1.0 {
                    wx = z.center_world[0] + dx * (max_r / dist);
                    wy = z.center_world[1] + dy * (max_r / dist);
                }
                let raw_uv = geom.overview.world_to_uv(wx, wy);
                let smoothed = if let Some(prev) = self.smoothed_anchor_uv[zi] {
                    let du = raw_uv[0] - prev[0];
                    let dv = raw_uv[1] - prev[1];
                    let d_uv = (du * du + dv * dv).sqrt();
                    // Always interpolate smoothly (never skip interpolation on >0.20 jumps);
                    // use faster time constant + velocity clamp on large shifts.
                    let tau = if d_uv > 0.20 { 2.0 } else { 3.8 };
                    let a = exp_alpha(dt, tau);
                    let mut step_u = du * a;
                    let mut step_v = dv * a;
                    let step_len = (step_u * step_u + step_v * step_v).sqrt();
                    let max_step = 0.08 * dt.max(0.15);
                    if step_len > max_step && step_len > 1e-6 {
                        let scale = max_step / step_len;
                        step_u *= scale;
                        step_v *= scale;
                    }
                    [prev[0] + step_u, prev[1] + step_v]
                } else {
                    raw_uv
                };
                self.smoothed_anchor_uv[zi] = Some(smoothed);
                if danger_score >= OVERLAY_CAUTION_DISPLAY_MIN
                    || threat_source != ZoneThreatSource::None
                {
                    Some(smoothed)
                } else {
                    None
                }
            } else if let Some(prev) = self.smoothed_anchor_uv[zi] {
                // When anchor weight drops (`aw_sum <= 0.35`), drift slowly back toward
                // `z.center_uv` instead of instantaneously snapping back to zone center.
                let a_return = exp_alpha(dt, 4.5);
                let drifted = [
                    prev[0] + (z.center_uv[0] - prev[0]) * a_return,
                    prev[1] + (z.center_uv[1] - prev[1]) * a_return,
                ];
                let rem_dist = ((drifted[0] - z.center_uv[0]).powi(2)
                    + (drifted[1] - z.center_uv[1]).powi(2))
                .sqrt();
                if danger_score < 0.22 && rem_dist < 0.008 {
                    self.smoothed_anchor_uv[zi] = None;
                    None
                } else {
                    self.smoothed_anchor_uv[zi] = Some(drifted);
                    if danger_score >= OVERLAY_CAUTION_DISPLAY_MIN
                        || threat_source != ZoneThreatSource::None
                    {
                        Some(drifted)
                    } else {
                        None
                    }
                }
            } else {
                None
            };

            zone_states.push(ZoneDecisionState {
                zone_id: z.id,
                zh_name: z.zh_name.clone(),
                center_uv: z.center_uv,
                radius_uv: (z.radius_world / geom.overview.world_span().max(1.0)).clamp(0.04, 0.14),
                danger_score,
                farm_yield_score,
                farm_rec_score,
                risk_level,
                expected_enemies,
                top_threat_hero: top_threat_hero.map(|x| x.0),
                has_ally_tower,
                has_ally_vision,
                reason_short,
                threat_source,
                anchor_uv,
                map_tag_short,
                barrier_vision,
                ally_backup_count: ally_backup,
            });
        }

        let was_smoothed = self.has_smoothed;
        self.has_smoothed = true;

        // Top 2 Safe Farm Zones (barrier-vision, ally-backup, proximity & strong hysteresis)
        let mut safe_candidates: Vec<(&ZoneDecisionState, f32)> = zone_states
            .iter()
            .filter(|z| {
                !direct_threat_zone[z.zone_id.index()]
                    && z.farm_rec_score > 0.25
                    && z.danger_score < 0.44
                    && z.farm_yield_score >= 0.22
            })
            .map(|z| {
                let zi = z.zone_id.index();
                let hyst = if self.prev_safe_zones.contains(&z.zone_id) {
                    0.10
                } else {
                    0.0
                };
                let barrier_bonus = 0.08 * z.barrier_vision;
                let backup_bonus = 0.05 * (z.ally_backup_count as f32).min(2.0);
                let prox_bonus = self_world
                    .map(|sw| {
                        let cw = geom.zones[zi].center_world;
                        let d = ((sw[0] - cw[0]).powi(2) + (sw[1] - cw[1]).powi(2)).sqrt();
                        0.08 * (-d / 5500.0).exp()
                    })
                    .unwrap_or(0.0);
                (z, z.farm_rec_score + barrier_bonus + backup_bonus + prox_bonus + hyst)
            })
            .collect();
        safe_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_safe_farm: Vec<TacticalZoneId> = safe_candidates
            .iter()
            .take(2)
            .map(|(z, _)| z.zone_id)
            .collect();
        self.prev_safe_zones = top_safe_farm.clone();

        // Top 2 Actionable Danger Zones (Fog-First + Proximity-Aware + Schmitt Dual Threshold +
        // 3.5s Minimum Dwell Time):
        // - Active danger rings stay eligible down to `0.42` (Schmitt exit) and get strong `+0.15`
        //   (`+0.24` during `< 3.5s` dwell) retention so labels/rings never ping-pong every second.
        // - Immediate drop when all 5 alive enemies are accounted for elsewhere (`unaccounted == 0
        //   && !direct_threat`) so stale warnings never linger after enemies show across the map.
        let ally_base = match self.ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let self_zone = self_world.map(|w| geom.locate_zone(w[0], w[1]));
        for zi in 0..TacticalZoneId::COUNT {
            if self.prev_danger_zones.contains(&TacticalZoneId::ALL[zi]) {
                self.danger_hold_secs[zi] = (self.danger_hold_secs[zi] + dt).min(12.0);
            } else {
                // Decay dwell timer gradually instead of hard-zeroing on a 1-frame Top-2 drop
                self.danger_hold_secs[zi] = (self.danger_hold_secs[zi] - 0.5 * dt).max(0.0);
                if self.danger_hold_secs[zi] <= 0.01 {
                    self.danger_locked_tag[zi] = None;
                }
            }
        }
        let mut danger_candidates: Vec<(&ZoneDecisionState, f32)> = zone_states
            .iter()
            .filter(|z| {
                if z.zone_id == enemy_base || z.zone_id == ally_base {
                    return false;
                }
                let zi = z.zone_id.index();
                let was_active = self.prev_danger_zones.contains(&z.zone_id);
                let is_enemy_home = z.zone_id.owner_side() == Some(enemy_side);
                let dist_to_self = self_world
                    .map(|sw| {
                        let cw = geom.zones[zi].center_world;
                        ((sw[0] - cw[0]).powi(2) + (sw[1] - cw[1]).powi(2)).sqrt()
                    })
                    .unwrap_or(99_999.0);
                let invade_thresh = if was_active { 4650.0 } else { 4150.0 };
                let near_self_invade = dist_to_self <= invade_thresh;
                if was_active
                    && (unaccounted_enemies > 0 || direct_threat_zone[zi])
                    && (!is_enemy_home || near_self_invade || direct_threat_zone[zi])
                    && z.danger_score >= OVERLAY_CAUTION_DISPLAY_MIN
                {
                    return true;
                }
                match z.threat_source {
                    ZoneThreatSource::Visible => z.danger_score >= 0.45,
                    ZoneThreatSource::SmokeFog => {
                        unaccounted_enemies >= 1
                            && (!is_enemy_home || near_self_invade)
                            && observed_expected_enemies[zi] >= 0.36
                            && z.danger_score >= 0.47
                    }
                    ZoneThreatSource::FogAmbush => {
                        unaccounted_enemies >= 1
                            && (!is_enemy_home || near_self_invade)
                            && observed_expected_enemies[zi] >= 0.45
                            && z.danger_score >= 0.49
                    }
                    ZoneThreatSource::Adjacent => {
                        (!is_enemy_home || near_self_invade)
                            && observed_local_danger[zi] >= 0.55
                            && z.danger_score >= 0.48
                    }
                    ZoneThreatSource::None => false,
                }
            })
            .map(|z| {
                let zi = z.zone_id.index();
                let vis_total_z = vis_count_in_zone[zi].saturating_add(crowded_extra_in_zone[zi]);
                let dist_to_self = self_world
                    .map(|sw| {
                        let cw = geom.zones[zi].center_world;
                        ((sw[0] - cw[0]).powi(2) + (sw[1] - cw[1]).powi(2)).sqrt()
                    })
                    .unwrap_or(4000.0);
                let hold = self.danger_hold_secs[zi];
                let hyst = if self.prev_danger_zones.contains(&z.zone_id) {
                    let dwell_w = smooth_sigmoid((3.5 - hold) / 0.6);
                    0.15 + 0.09 * dwell_w
                } else if hold > 0.0 {
                    0.12 * (hold / 3.5).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let source_boost = match z.threat_source {
                    ZoneThreatSource::SmokeFog => 0.24,
                    ZoneThreatSource::FogAmbush => 0.18,
                    ZoneThreatSource::Adjacent => 0.08,
                    ZoneThreatSource::Visible => {
                        if vis_total_z >= 2 {
                            0.10
                        } else {
                            // Smooth Sigmoid transition across 4200 / 5200 units (zero step jumps)
                            let near_w = smooth_sigmoid((4200.0 - dist_to_self) / 450.0);
                            let far_w = smooth_sigmoid((dist_to_self - 5200.0) / 450.0)
                                * smooth_sigmoid((0.68 - z.danger_score) / 0.06);
                            0.10 * near_w - 0.24 * far_w
                        }
                    }
                    ZoneThreatSource::None => -0.10,
                };
                // Smooth Gaussian proximity weighting (eliminates hard 3600-unit step jump)
                let prox_boost = 0.22 * (-0.5 * (dist_to_self / 2500.0).powi(2)).exp();
                (z, z.danger_score + source_boost + prox_boost + hyst)
            })
            .collect();
        danger_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut top_danger_zones: Vec<TacticalZoneId> = danger_candidates
            .iter()
            .take(2)
            .map(|(z, _)| z.zone_id)
            .collect();
        // Protect FogAmbush/SmokeFog visibility: never allow 2 visible-only zones to crowd out a
        // high-confidence fog ambush zone (`danger_score >= 0.50`).
        if top_danger_zones.len() == 2
            && top_danger_zones
                .iter()
                .all(|zid| zone_states[zid.index()].threat_source == ZoneThreatSource::Visible)
        {
            if let Some((fog_z, _)) = danger_candidates.iter().skip(2).find(|(z, _)| {
                matches!(
                    z.threat_source,
                    ZoneThreatSource::FogAmbush | ZoneThreatSource::SmokeFog
                ) && z.danger_score >= 0.50
            }) {
                top_danger_zones[1] = fog_z.zone_id;
            }
        }
        // Stabilize `map_tag_short` for held danger rings during the 3.5s dwell window unless
        // threat escalates to a direct Visible sighting or Critical smoke alarm.
        for &zid in &top_danger_zones {
            let zi = zid.index();
            let escalated = matches!(zone_states[zi].threat_source, ZoneThreatSource::Visible)
                || (matches!(zone_states[zi].threat_source, ZoneThreatSource::SmokeFog)
                    && smoke_risk == RiskLevel::Critical);
            if self.prev_danger_zones.contains(&zid) && self.danger_hold_secs[zi] < 3.5 && !escalated
            {
                if let Some(ref locked) = self.danger_locked_tag[zi] {
                    zone_states[zi].map_tag_short = locked.clone();
                }
            } else {
                self.danger_locked_tag[zi] = Some(zone_states[zi].map_tag_short.clone());
            }
        }
        self.prev_danger_zones = top_danger_zones.clone();

        // 4b. Egocentric Immediate Self-Danger & Schmitt-Triggered Evacuation Safe Pockets
        let (self_danger_score, self_danger_level, evacuating) =
            if let (Some(sw), Some(sz)) = (self_world, self_zone) {
                let szi = sz.index();
                let mut sd = zone_states[szi].danger_score;
                // Account for nearby critical neighbor when standing close to the zone boundary
                let mut border_nb_d = 0.0f32;
                for edge in &geom.zones[szi].edges {
                    if edge.via_twin_gate {
                        continue;
                    }
                    let nb_i = edge.to.index();
                    let nb_c = geom.zones[nb_i].center_world;
                    let d_nb = ((sw[0] - nb_c[0]).powi(2) + (sw[1] - nb_c[1]).powi(2)).sqrt();
                    if d_nb <= 2350.0 {
                        border_nb_d = border_nb_d.max(zone_states[nb_i].danger_score);
                    }
                }
                if border_nb_d > sd {
                    sd = 0.75 * sd + 0.25 * border_nb_d;
                }
                if self_hero.health_percent > 0 && self_hero.health_percent < 50 {
                    sd += 0.12;
                }
                if !self_hero.has_bkb && !self_hero.has_escape_item && !self_hero.tp_ready {
                    sd += 0.08;
                }
                if zone_states[szi].has_ally_tower {
                    sd -= 0.10;
                }
                if ally_backup_near_self >= 1 {
                    sd -= 0.10 * (ally_backup_near_self as f32).min(2.0);
                }
                if smoke_risk == RiskLevel::Critical
                    && sz != ally_base
                    && !zone_states[szi].has_ally_tower
                    && ally_backup_near_self == 0
                {
                    sd = sd.max(0.60);
                }
                sd = sd.clamp(0.0, 1.0);
                let lvl = if sd >= ZONE_RISK_CRITICAL_MIN {
                    RiskLevel::Critical
                } else if sd >= ZONE_RISK_DANGER_MIN {
                    RiskLevel::Danger
                } else if sd >= ZONE_RISK_CAUTION_MIN {
                    RiskLevel::Caution
                } else {
                    RiskLevel::Safe
                };
                let smoke_unprotected = smoke_risk == RiskLevel::Critical
                    && !zone_states[szi].has_ally_tower
                    && ally_backup_near_self == 0;
                let evac = if sz == ally_base {
                    self.evac_active = false;
                    self.evac_enter_secs = 0.0;
                    self.evac_exit_secs = 0.0;
                    false
                } else if !was_smoothed {
                    let init_evac = sd >= ZONE_RISK_DANGER_MIN || smoke_unprotected;
                    self.evac_active = init_evac;
                    self.evac_enter_secs = 0.0;
                    self.evac_exit_secs = 0.0;
                    init_evac
                } else if !self.evac_active {
                    self.evac_exit_secs = 0.0;
                    if sd >= ZONE_RISK_CRITICAL_MIN {
                        // Lethal immediate danger bypasses enter delay
                        self.evac_active = true;
                        self.evac_enter_secs = 0.0;
                    } else if sd >= 0.60 || smoke_unprotected {
                        self.evac_enter_secs += dt;
                        if self.evac_enter_secs >= 1.5 {
                            self.evac_active = true;
                            self.evac_enter_secs = 0.0;
                        }
                    } else {
                        self.evac_enter_secs = (self.evac_enter_secs - dt).max(0.0);
                    }
                    self.evac_active
                } else {
                    self.evac_enter_secs = 0.0;
                    if sd <= 0.46 && !smoke_unprotected {
                        self.evac_exit_secs += dt;
                        if self.evac_exit_secs >= 2.5 {
                            self.evac_active = false;
                            self.evac_exit_secs = 0.0;
                        }
                    } else {
                        self.evac_exit_secs = 0.0;
                    }
                    self.evac_active
                };
                (sd, lvl, evac)
            } else {
                self.evac_active = false;
                self.evac_enter_secs = 0.0;
                self.evac_exit_secs = 0.0;
                (0.0, RiskLevel::Safe, false)
            };

        for zi in 0..TacticalZoneId::COUNT {
            if self.prev_evac_zones.contains(&TacticalZoneId::ALL[zi]) {
                self.evac_zone_hold_secs[zi] += dt;
            } else {
                self.evac_zone_hold_secs[zi] = 0.0;
            }
        }
        let evacuation_safe_zones: Vec<TacticalZoneId> = if let (Some(sw), Some(sz)) =
            (self_world, self_zone)
        {
            if evacuating
                || matches!(smoke_risk, RiskLevel::Danger | RiskLevel::Critical)
                || matches!(
                    self_danger_level,
                    RiskLevel::Caution | RiskLevel::Danger | RiskLevel::Critical
                )
            {
                let mut evac_cands: Vec<(TacticalZoneId, f32)> = zone_states
                    .iter()
                    .filter(|z| {
                        let zi = z.zone_id.index();
                        let was_evac = self.prev_evac_zones.contains(&z.zone_id);
                        let max_d = if was_evac { 0.48 } else { 0.42 };
                        z.zone_id != enemy_base
                            && z.zone_id != sz
                            && !direct_threat_zone[zi]
                            && z.danger_score < max_d
                            && z.zone_id.owner_side() != Some(enemy_side)
                    })
                    .filter_map(|z| {
                        let zi = z.zone_id.index();
                        let dst = geom.zones[zi].center_world;
                        let walk_dist =
                            ((dst[0] - sw[0]).powi(2) + (dst[1] - sw[1]).powi(2)).sqrt();
                        // Check midpoint corridor danger so we never route an evacuation THROUGH
                        // a red danger zone!
                        let mut max_path_d = z.danger_score;
                        for t in [0.25f32, 0.50, 0.75] {
                            let px = sw[0] + (dst[0] - sw[0]) * t;
                            let py = sw[1] + (dst[1] - sw[1]) * t;
                            let pz = geom.locate_zone(px, py);
                            if pz != sz {
                                max_path_d = max_path_d.max(zone_states[pz.index()].danger_score);
                            }
                        }
                        let can_tp_escape = self_hero.tp_ready && z.has_ally_tower;
                        if max_path_d >= ZONE_RISK_DANGER_MIN && !can_tp_escape {
                            return None;
                        }
                        let path_pen = if max_path_d >= ZONE_RISK_DANGER_MIN {
                            0.10 // TP bypasses walking corridor
                        } else {
                            0.35 * max_path_d
                        };
                        let reach_score = (0.26 * (-walk_dist / 4500.0).exp()).max(if can_tp_escape {
                            0.18
                        } else {
                            0.0
                        });
                        let tower_b = if z.has_ally_tower { 0.14 } else { 0.0 };
                        let barrier_b = 0.10 * z.barrier_vision;
                        let backup_b = 0.08 * (z.ally_backup_count as f32).min(2.0);
                        let yield_b = 0.14 * z.farm_yield_score;
                        let base_pen = if z.zone_id == ally_base { -0.22 } else { 0.0 };
                        let hyst = if self.prev_evac_zones.contains(&z.zone_id) {
                            if self.evac_zone_hold_secs[zi] < 3.5 {
                                0.22
                            } else {
                                0.14
                            }
                        } else {
                            0.0
                        };
                        let sc = (1.0 - z.danger_score) * 0.55
                            + reach_score
                            + tower_b
                            + barrier_b
                            + backup_b
                            + yield_b
                            + base_pen
                            + hyst
                            - path_pen;
                        Some((z.zone_id, sc))
                    })
                    .collect();
                evac_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                let picked: Vec<TacticalZoneId> =
                    evac_cands.into_iter().take(2).map(|(z, _)| z).collect();
                self.prev_evac_zones = picked.clone();
                picked
            } else {
                self.prev_evac_zones.clear();
                Vec::new()
            }
        } else {
            self.prev_evac_zones.clear();
            Vec::new()
        };

        // 5. HuntScorer: Rank alive enemy gank targets with isolation, counter-gank risk & defensive badges
        let hunt_targets = self.score_hunt_targets(
            geom,
            &enemy_tower_in_zone,
            self_hero,
            tracked_enemies,
            item_store,
            hero_db,
        );

        // 5b. Coordinate-Driven Continuous 32x32 Risk Field (continuous-time low-pass filter)
        let raw_risk_field_32 = build_continuous_risk_field_32(
            geom,
            &zone_states,
            &top_danger_zones,
            &direct_threat_zone,
            &self.enemies,
            tracked_enemies,
            &hero_threats,
            clock,
            &alive_ally_tower_uvs,
            &minimap_frame.vision_grid,
            ally_base,
            enemy_base,
            smoke_risk,
            true,
        );
        let rf_rise_a = exp_alpha(dt, 2.4);
        let rf_decay_a = exp_alpha(dt, 4.5);
        let mut risk_field_32 = vec![0u8; 32 * 32];
        let mut max_rf_q = 0u8;
        for i in 0..(32 * 32) {
            let raw_v = raw_risk_field_32[i];
            let sm = if self.has_risk_field_smoothed {
                let prev = self.smoothed_risk_field_32[i];
                let alpha = if raw_v > prev { rf_rise_a } else { rf_decay_a };
                let v = alpha * raw_v + (1.0 - alpha) * prev;
                if v < 0.03 { 0.0 } else { v }
            } else {
                raw_v
            };
            self.smoothed_risk_field_32[i] = sm;
            if sm >= 0.36 {
                let q = (sm * 255.0).round().clamp(0.0, 255.0) as u8;
                risk_field_32[i] = q;
                if q > max_rf_q {
                    max_rf_q = q;
                }
            }
        }
        self.has_risk_field_smoothed = true;
        if max_rf_q < 102 {
            risk_field_32.clear();
        }

        // 5c. Fog-Only 32x32 Risk Field -> Persistent Hungarian + One-Euro `ThreatTrack`s
        // Visible enemies drive ONLY `risk_field_32` cloud above, never competing for dashed rings.
        let raw_fog_risk_field_32 = build_continuous_risk_field_32(
            geom,
            &zone_states,
            &top_danger_zones,
            &direct_threat_zone,
            &self.enemies,
            tracked_enemies,
            &hero_threats,
            clock,
            &alive_ally_tower_uvs,
            &minimap_frame.vision_grid,
            ally_base,
            enemy_base,
            smoke_risk,
            false,
        );
        for (dst, &raw_v) in self
            .smoothed_fog_risk_field_32
            .iter_mut()
            .zip(raw_fog_risk_field_32.iter())
        {
            let sm = if self.has_fog_risk_field_smoothed {
                let prev = *dst;
                let alpha = if raw_v > prev { rf_rise_a } else { rf_decay_a };
                let v = alpha * raw_v + (1.0 - alpha) * prev;
                if v < 0.03 { 0.0 } else { v }
            } else {
                raw_v
            };
            *dst = sm;
        }
        self.has_fog_risk_field_smoothed = true;
        let threat_tracks = self.threat_tracker.update(
            &self.smoothed_fog_risk_field_32,
            geom,
            &zone_states,
            ally_base,
            enemy_base,
            smoke_risk,
            confirmed_smoke_delta,
            unaccounted_enemies,
            dt,
        );
        let hunt_counter_gank_zones = self.compute_hunt_counter_gank_zones(
            geom,
            &hunt_targets,
            &zone_states,
            &enemy_tower_in_zone,
            tracked_enemies,
            enemy_base,
        );

        // 6. Compact 5-enemy summary cards
        let enemies = self.build_enemy_cards(geom, tracked_enemies, item_store, hero_db);

        // 7. Ultra-compact 1-line summary for the strip above minimap (aligned with ThreatTracks)
        let primary_fog_track = threat_tracks
            .iter()
            .filter(|tr| tr.confirmed && tr.opacity > 0.15)
            .max_by(|a, b| a.score.total_cmp(&b.score));
        let summary_line = match mode {
            TacticalHudMode::Farm => {
                if evacuating {
                    let evac_str = evacuation_safe_zones
                        .first()
                        .map(|z| z.zh_name())
                        .unwrap_or("高地/塔后");
                    if let Some(tr) = primary_fog_track {
                        format!(
                            "⚠撤退→{evac_str} · 危:{}({})",
                            tr.zone_id.zh_name(),
                            tr.label
                        )
                    } else if let Some(&dz) = top_danger_zones.first() {
                        format!(
                            "⚠撤退→{evac_str} · 危:{}({})",
                            dz.zh_name(),
                            zone_states[dz.index()].map_tag_short
                        )
                    } else {
                        format!("⚠当前高危 · 撤退→{evac_str}")
                    }
                } else {
                    let safe_str = if top_safe_farm.is_empty() {
                        "暂无安全肥区".to_string()
                    } else {
                        top_safe_farm
                            .iter()
                            .map(|z| z.zh_name())
                            .collect::<Vec<_>>()
                            .join("/")
                    };
                    if let Some(tr) = primary_fog_track {
                        format!("安全:{safe_str} · 禁:{}({})", tr.zone_id.zh_name(), tr.label)
                    } else if let Some(&dz) = top_danger_zones.iter().find(|&&zid| {
                        zone_states[zid.index()].threat_source == ZoneThreatSource::Visible
                    }) {
                        let r = &zone_states[dz.index()].reason_short;
                        format!("安全:{safe_str} · 禁:{}({r})", dz.zh_name())
                    } else {
                        format!("安全发育:{safe_str}")
                    }
                }
            }
            TacticalHudMode::Hunt => {
                if let Some(t) = hunt_targets.first() {
                    if t.visible_now || t.missing_secs < 3 {
                        format!(
                            "抓{}:{}(视野内/约{}s) · {}",
                            t.hero_name,
                            t.primary_zone_name,
                            t.approach_secs.ceil() as u32,
                            t.reason_short
                        )
                    } else {
                        let pct = (t.primary_prob * 100.0).round() as u32;
                        format!(
                            "抓{}:{}({pct}%/约{}s) · {}",
                            t.hero_name,
                            t.primary_zone_name,
                            t.approach_secs.ceil() as u32,
                            t.reason_short
                        )
                    }
                } else {
                    "敌方全员在迷雾中 · 先控视野再找机会".to_string()
                }
            }
            TacticalHudMode::Hidden => String::new(),
        };

        TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: clock,
            daytime: map_clock.daytime,
            mode,
            click_through,
            ally_side: self.ally_side,
            self_uv,
            smoke_risk,
            global_alerts,
            zones: zone_states,
            top_safe_farm,
            top_danger_zones,
            hunt_targets,
            enemies,
            summary_line,
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
            self_danger_level,
            self_danger_score,
            evacuating,
            evacuation_safe_zones,
            risk_field_32,
            threat_tracks,
            hunt_counter_gank_zones,
        }
    }

    /// Identifies up to 2 highest-threat enemy backup / counter-gank zones around the top Hunt
    /// targets so Hunt mode visually shows *where* enemy reinforcements are likely to arrive from.
    fn compute_hunt_counter_gank_zones(
        &self,
        geom: &MapGeometry742a,
        hunt_targets: &[HuntTargetRec],
        zone_states: &[ZoneDecisionState],
        enemy_tower_in_zone: &[bool; TacticalZoneId::COUNT],
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        enemy_base: TacticalZoneId,
    ) -> Vec<HuntCounterGankZone> {
        if hunt_targets.is_empty() {
            return Vec::new();
        }
        let mut best_by_zone: [Option<(f32, f32, bool, bool)>; TacticalZoneId::COUNT] =
            [None; TacticalZoneId::COUNT];

        for target in hunt_targets.iter().take(2) {
            let pz = target.primary_zone;
            let pzi = pz.index();
            let mut candidate_zones = Vec::with_capacity(8);
            candidate_zones.push((pz, true));
            for e in &geom.zones[pzi].edges {
                if !e.via_twin_gate || target.missing_secs >= 6 {
                    candidate_zones.push((e.to, false));
                }
            }
            for (cz, is_same_zone) in candidate_zones {
                if cz == enemy_base {
                    continue;
                }
                let czi = cz.index();
                let mut other_backup = 0.0f32;
                for other in &self.enemies {
                    if other.hero_id == target.hero_id {
                        continue;
                    }
                    let om = tracked_enemies.get(&other.hero_id);
                    if !om.map(|m| m.alive).unwrap_or(true) {
                        continue;
                    }
                    let other_vis = om.map(|m| m.visible_now).unwrap_or(false);
                    let mass = if other_vis {
                        other.zone_probs[czi]
                    } else {
                        let r = other.joint_probs[czi];
                        0.75 * r[INTENT_FARM] + 1.15 * r[INTENT_GANK] + 1.40 * r[INTENT_SHADOW]
                    };
                    other_backup += mass;
                }
                let has_tp_tower = enemy_tower_in_zone[czi];
                let score = other_backup
                    + if has_tp_tower && other_backup >= 0.15 {
                        0.42
                    } else {
                        0.0
                    };
                let qualifies = score >= 0.48
                    || (has_tp_tower
                        && !matches!(target.counter_gank_risk, RiskLevel::Safe)
                        && other_backup >= 0.20);
                if !qualifies {
                    continue;
                }
                let replace = best_by_zone[czi]
                    .map(|(prev_sc, _, _, _)| score > prev_sc)
                    .unwrap_or(true);
                if replace {
                    best_by_zone[czi] = Some((score, other_backup, is_same_zone, has_tp_tower));
                }
            }
        }

        let mut ranked: Vec<(TacticalZoneId, f32, f32, bool, bool)> = best_by_zone
            .iter()
            .enumerate()
            .filter_map(|(zi, opt)| {
                opt.map(|(sc, bk, same, tw)| (TacticalZoneId::ALL[zi], sc, bk, same, tw))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked
            .into_iter()
            .take(2)
            .map(|(zid, score, other_backup, is_same_zone, has_tp_tower)| {
                let zs = &zone_states[zid.index()];
                let anchor_uv = zs.anchor_uv.unwrap_or(zs.center_uv);
                let risk_level = if score >= 1.35 {
                    RiskLevel::Critical
                } else if score >= 0.85 {
                    RiskLevel::Danger
                } else {
                    RiskLevel::Caution
                };
                let label_short = if is_same_zone {
                    if other_backup >= 1.25 {
                        "多人反蹲".to_string()
                    } else {
                        "反蹲".to_string()
                    }
                } else if has_tp_tower && other_backup < 0.70 {
                    "TP援".to_string()
                } else if other_backup >= 1.25 {
                    "疑2援".to_string()
                } else {
                    "反蹲援".to_string()
                };
                HuntCounterGankZone {
                    zone_id: zid,
                    anchor_uv,
                    risk_level,
                    expected_backup: other_backup,
                    label_short,
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn build_intent_context(
        &self,
        clock: i32,
        daytime: bool,
        enemy_side: Side,
        enemy_base: TacticalZoneId,
        ally_tower_in_zone: &[bool; TacticalZoneId::COUNT],
        enemy_tower_in_zone: &[bool; TacticalZoneId::COUNT],
        alive_enemy_tower_worlds: &[[f32; 2]],
        vision_cov: &[f32; TacticalZoneId::COUNT],
        self_hero: &SelfLiveHeroState,
        minimap_frame: &MinimapFrameResult,
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        geom: &MapGeometry742a,
        smoke_risk: RiskLevel,
    ) -> IntentFrameContext {
        let ally_base = match self.ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };

        let mut missing_enemies = 0usize;
        let mut missing_playmakers = 0usize;
        let mut visible_enemy_positions: Vec<[f32; 2]> = Vec::new();
        let mut shadow_anchor = [0.0f32; TacticalZoneId::COUNT];
        let mut has_visible_enemy_core_outside_base = false;

        for slot in &self.enemies {
            let Some(m) = tracked_enemies.get(&slot.hero_id) else {
                continue;
            };
            if !m.alive {
                continue;
            }
            if !m.visible_now && m.missing_secs >= 5.0 {
                missing_enemies += 1;
                if slot.assigned_pos != Position::Safe {
                    missing_playmakers += 1;
                }
            } else if m.visible_now {
                if let Some(w) = m.last_seen_world {
                    visible_enemy_positions.push(w);
                }
                if let Some(vz) = m.last_seen_zone {
                    let is_enemy_core = matches!(
                        slot.assigned_pos,
                        Position::Safe | Position::Mid | Position::Off
                    );
                    if vz != enemy_base && is_enemy_core {
                        has_visible_enemy_core_outside_base = true;
                        let depth_mult = if vz.owner_side() == Some(self.ally_side) {
                            1.35
                        } else if vz.owner_side().is_none() {
                            1.15
                        } else {
                            0.85
                        };
                        let core_mult = if slot.assigned_pos == Position::Safe {
                            1.25
                        } else {
                            1.0
                        };
                        let base_w = depth_mult * core_mult;
                        shadow_anchor[vz.index()] += base_w;
                        for edge in &geom.zones[vz.index()].edges {
                            let behind_mult = if edge.to.owner_side() == Some(enemy_side) {
                                0.85
                            } else if edge.to.owner_side().is_none() {
                                0.70
                            } else {
                                0.45
                            };
                            shadow_anchor[edge.to.index()] += base_w * behind_mult;
                        }
                    }
                }
            }
        }

        // Collect all observable Ally Pos 1/2/3 core positions (minimap green-core tracker + GSI self).
        let mut ally_cores: Vec<(Option<u32>, [f32; 2], bool)> = minimap_frame
            .ally_core_positions
            .iter()
            .map(|&(hid, w)| {
                let is_self_low_hp = self_hero.hero_id == Some(hid)
                    && self_hero.alive
                    && self_hero.health_percent > 0
                    && self_hero.health_percent < 55;
                (Some(hid), w, is_self_low_hp)
            })
            .collect();
        if self_hero.alive && self_hero.has_pos {
            let sw = [self_hero.xpos, self_hero.ypos];
            let already = ally_cores.iter().any(|(hid, w, _)| {
                (*hid == self_hero.hero_id && self_hero.hero_id.is_some())
                    || ((w[0] - sw[0]).powi(2) + (w[1] - sw[1]).powi(2)).sqrt() <= 900.0
            });
            if !already {
                let low_hp = self_hero.health_percent > 0 && self_hero.health_percent < 55;
                ally_cores.push((self_hero.hero_id, sw, low_hp));
            }
        }

        let mut enemy_base_siege_zones = Vec::with_capacity(6);
        enemy_base_siege_zones.push(enemy_base);
        for e in &geom.zones[enemy_base.index()].edges {
            enemy_base_siege_zones.push(e.to);
        }
        let mut allies_besieging_enemy_base = false;
        let mut ally_core_exposure = [0.0f32; TacticalZoneId::COUNT];

        for (ci, &(_, cw, low_hp)) in ally_cores.iter().enumerate() {
            let az = geom.locate_zone(cw[0], cw[1]);
            if enemy_base_siege_zones.contains(&az) {
                allies_besieging_enemy_base = true;
            }
            if az == ally_base {
                continue;
            }
            let is_outer = az.is_outer_lane();
            let mut exp: f32 = if az.owner_side() == Some(enemy_side) {
                1.05
            } else if az.owner_side().is_none() {
                0.55
            } else if is_outer {
                0.40
            } else {
                0.08
            };
            if enemy_tower_in_zone[az.index()] {
                exp += 0.25;
            }
            if ally_tower_in_zone[az.index()] && az.owner_side() == Some(self.ally_side) {
                exp *= 0.65;
            }
            if visible_enemy_positions
                .iter()
                .any(|ep| ((cw[0] - ep[0]).powi(2) + (cw[1] - ep[1]).powi(2)).sqrt() <= 1800.0)
            {
                exp += 0.40;
            }
            if low_hp {
                exp += 0.25;
            }
            let nearby_other_cores = ally_cores
                .iter()
                .enumerate()
                .filter(|&(oi, &(_, ow, _))| {
                    oi != ci && ((cw[0] - ow[0]).powi(2) + (cw[1] - ow[1]).powi(2)).sqrt() <= 1800.0
                })
                .count();
            if nearby_other_cores == 0 && ally_cores.len() >= 2 {
                exp *= 1.25;
            } else if nearby_other_cores >= 2 {
                exp *= 0.65;
            }
            ally_core_exposure[az.index()] += exp.clamp(0.0, 1.5);
        }

        let mut farm_zone_attr = [0.12f32; TacticalZoneId::COUNT];
        for z in &geom.zones {
            let zi = z.id.index();
            let mut w = 0.12f32;
            if z.id == enemy_base {
                w = 0.08;
            } else if z.id.owner_side() == Some(enemy_side) {
                w += 0.90 + 0.35 * (z.camp_indices.len() as f32).min(5.0);
                if z.id.is_main_jungle()
                    || matches!(
                        z.id,
                        TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle
                    )
                {
                    w += 0.45;
                }
            } else if z.id.owner_side().is_none() {
                w += 0.25 + 0.15 * (z.camp_indices.len() as f32).min(3.0);
            }
            farm_zone_attr[zi] = w;
        }
        let mut bot_creep_worlds: Vec<[f32; 2]> = Vec::with_capacity(3);
        for cf in &minimap_frame.creep_fronts {
            if let Some(w) = cf.world_pos {
                bot_creep_worlds.push(w);
            }
            if let Some(cz) = cf.zone_id {
                if cz.owner_side() == Some(enemy_side) && cz != enemy_base {
                    farm_zone_attr[cz.index()] *= 1.30;
                }
            }
        }
        let mean_vis_cov = vision_cov.iter().sum::<f32>() / TacticalZoneId::COUNT as f32;
        let spectator_full_vision = mean_vis_cov >= 0.78;

        IntentFrameContext {
            clock,
            daytime,
            enemy_side,
            enemy_base,
            missing_enemies,
            missing_playmakers,
            smoke_risk,
            ally_core_exposure,
            shadow_anchor,
            has_visible_enemy_core_outside_base,
            farm_zone_attr,
            enemy_tower_in_zone: *enemy_tower_in_zone,
            alive_enemy_tower_worlds: alive_enemy_tower_worlds.to_vec(),
            bot_creep_worlds,
            spectator_full_vision,
            allies_besieging_enemy_base,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_single_enemy(
        &mut self,
        idx: usize,
        dt: f32,
        vision_cov: &[f32; TacticalZoneId::COUNT],
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        item_store: &EnemyItemStore,
        geom: &MapGeometry742a,
        ctx: &IntentFrameContext,
        fog_ctx: &FogFeatureContext,
    ) {
        let hero_id = self.enemies[idx].hero_id;
        let assigned_pos = self.enemies[idx].assigned_pos;
        let bias = self.enemies[idx].profile.farm_vs_gank_bias;
        let motion = tracked_enemies.get(&hero_id);
        let enemy_base = ctx.enemy_base;
        let enemy_side = ctx.enemy_side;

        // Case A: Dead hero -> locked in enemy base
        let is_alive = motion.map(|m| m.alive).unwrap_or(true);
        if !is_alive {
            self.enemies[idx].was_alive = false;
            self.enemies[idx].just_respawned = false;
            self.enemies[idx].soft_prior_probs = None;
            self.enemies[idx].soft_obs_weight = 1.0;
            self.enemies[idx].joint_probs = [[0.0; INTENT_COUNT]; TacticalZoneId::COUNT];
            self.enemies[idx].joint_probs[enemy_base.index()] = [1.0, 0.0, 0.0];
            self.enemies[idx].sync_marginals();
            return;
        }
        if !self.enemies[idx].was_alive {
            self.enemies[idx].was_alive = true;
            self.enemies[idx].just_respawned = true;
            self.enemies[idx].soft_prior_probs = None;
            self.enemies[idx].soft_obs_weight = 1.0;
            self.enemies[idx].joint_probs = [[0.0; INTENT_COUNT]; TacticalZoneId::COUNT];
            self.enemies[idx].joint_probs[enemy_base.index()] =
                role_base_intent_prior(assigned_pos, bias);
            self.enemies[idx].sync_marginals();
            return;
        }

        // Case B: Visible right now. Anchor tightly at the observed zone and NEVER smear mass
        // across Twin Gate edges while the hero is standing visibly on the map.
        if let Some(m) = motion {
            if m.visible_now {
                if let Some(obs_z) = m.last_seen_zone {
                    self.enemies[idx].seeded_mid_match_prior = true;
                    self.enemies[idx].just_respawned = false;
                    let init_i = initial_intent_on_sighting(assigned_pos, bias, obs_z, enemy_side);
                    let mut obs_jp = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
                    let raw_conf = if m.observation_confidence <= 0.0 {
                        0.90
                    } else {
                        m.observation_confidence.clamp(0.25, 1.0)
                    };
                    let confidence = raw_conf.clamp(0.55, 1.0);
                    let center_mass = (0.86 + 0.12 * confidence).clamp(0.88, 0.98);
                    for k in 0..INTENT_COUNT {
                        obs_jp[obs_z.index()][k] = center_mass * init_i[k];
                    }
                    let walk_edges: Vec<_> = geom.zones[obs_z.index()]
                        .edges
                        .iter()
                        .filter(|e| !e.via_twin_gate)
                        .collect();
                    if !walk_edges.is_empty() {
                        let exit_h = resolve_exit_heading(Some(m));
                        let origin = m
                            .last_seen_world
                            .unwrap_or(geom.zones[obs_z.index()].center_world);
                        let mut weights = Vec::with_capacity(walk_edges.len());
                        let mut w_sum = 0.0f32;
                        for e in &walk_edges {
                            let mut w = 1.0f32;
                            if let Some((hvec, hconf)) = exit_h {
                                let tc = geom.zones[e.to.index()].center_world;
                                let dx = tc[0] - origin[0];
                                let dy = tc[1] - origin[1];
                                let d = (dx * dx + dy * dy).sqrt().max(1.0);
                                let cos_sim = (dx * hvec[0] + dy * hvec[1]) / d;
                                w *= (0.90 * hconf * cos_sim).exp().clamp(0.35, 2.5);
                            }
                            weights.push((e.to.index(), w));
                            w_sum += w;
                        }
                        let rem = 1.0 - center_mass;
                        for (to_idx, w) in weights {
                            let share = rem * (w / w_sum.max(1e-5));
                            for k in 0..INTENT_COUNT {
                                obs_jp[to_idx][k] += share * init_i[k];
                            }
                        }
                    } else {
                        obs_jp[obs_z.index()] = init_i;
                    }
                    // Bayesian soft observation weight: high-confidence sightings (`>= 0.85`,
                    // including exact replay observations) or confirmed multi-frame sightings
                    // anchor sharply (`w = 1.0`), whereas low/mid-confidence single-frame CV
                    // detections preserve the pre-sighting fog marginal (`soft_prior_probs`) so
                    // BOTH HMM and stateless `CalibratedGbdt` blend smoothly instead of 100%
                    // collapsing on a noisy blip.
                    let soft_w = if raw_conf >= 0.85
                        || (raw_conf >= 0.68 && m.visible_streak_frames >= 2)
                    {
                        1.0
                    } else {
                        let t = ((raw_conf - 0.35) / (0.85 - 0.35)).clamp(0.0, 1.0);
                        let base_w = (t * t * (3.0 - 2.0 * t)).clamp(0.18, 0.95);
                        if m.visible_streak_frames >= 2 {
                            (base_w + 0.22).min(0.98)
                        } else {
                            base_w
                        }
                    };
                    if soft_w >= 0.999 {
                        self.enemies[idx].soft_prior_probs = None;
                        self.enemies[idx].soft_obs_weight = 1.0;
                        self.enemies[idx].joint_probs = obs_jp;
                    } else {
                        let first_soft_frame = self.enemies[idx].soft_prior_probs.is_none();
                        if first_soft_frame {
                            self.enemies[idx].soft_prior_probs = Some(self.enemies[idx].zone_probs);
                            self.enemies[idx].soft_obs_weight = soft_w;
                        } else {
                            let prev_w = self.enemies[idx].soft_obs_weight;
                            self.enemies[idx].soft_obs_weight =
                                (1.0 - (1.0 - prev_w) * (1.0 - soft_w)).clamp(soft_w, 0.98);
                        }
                        let prior = self.enemies[idx].joint_probs;
                        let mut blended = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
                        for z in 0..TacticalZoneId::COUNT {
                            for k in 0..INTENT_COUNT {
                                blended[z][k] = (1.0 - soft_w) * prior[z][k] + soft_w * obs_jp[z][k];
                            }
                        }
                        self.enemies[idx].joint_probs = blended;
                    }
                    self.enemies[idx].sync_marginals();
                    return;
                }
            }
        }

        // Case B2: Mid-match start before first sighting -> seed role-appropriate enemy-side fog prior
        let ever_seen = motion.and_then(|m| m.last_seen_clock).is_some();
        if !ever_seen && ctx.clock >= 90 && !self.enemies[idx].seeded_mid_match_prior {
            self.enemies[idx].seeded_mid_match_prior = true;
            let (e_tri, e_main, e_safe, e_off) = match enemy_side {
                Side::Radiant => (
                    TacticalZoneId::RadiantTriangle,
                    TacticalZoneId::RadiantMainJungle,
                    TacticalZoneId::RadiantSafeOuter,
                    TacticalZoneId::RadiantOffOuter,
                ),
                Side::Dire => (
                    TacticalZoneId::DireTriangle,
                    TacticalZoneId::DireMainJungle,
                    TacticalZoneId::DireSafeOuter,
                    TacticalZoneId::DireOffOuter,
                ),
            };
            let mut p = [0.0f32; TacticalZoneId::COUNT];
            match assigned_pos {
                Position::Safe => {
                    p[e_tri.index()] = 0.34;
                    p[e_main.index()] = 0.32;
                    p[e_safe.index()] = 0.22;
                    p[e_off.index()] = 0.12;
                }
                Position::Mid | Position::Off => {
                    p[e_main.index()] = 0.25;
                    p[e_tri.index()] = 0.22;
                    p[e_off.index()] = 0.23;
                    p[TacticalZoneId::MidRiver.index()] = 0.18;
                    p[e_safe.index()] = 0.12;
                }
                Position::SoftSupport | Position::HardSupport => {
                    p[e_main.index()] = 0.28;
                    p[e_tri.index()] = 0.22;
                    p[e_safe.index()] = 0.20;
                    p[e_off.index()] = 0.16;
                    p[TacticalZoneId::MidRiver.index()] = 0.14;
                }
            }
            let base_i = role_base_intent_prior(assigned_pos, bias);
            let mut jp = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
            for z in 0..TacticalZoneId::COUNT {
                let mult = if vision_cov[z] >= 0.55 { 0.10 } else { 1.0 };
                for k in 0..INTENT_COUNT {
                    jp[z][k] = p[z] * mult * base_i[k];
                }
            }
            self.enemies[idx].joint_probs = jp;
            self.enemies[idx].sync_marginals();
        }

        // Case C: In Fog of War -> Replay-calibrated 54-state (18 zones × {Farm, Gank, Shadow})
        // Switching HMM + physical reachability cone + minimap arrow heading + intent-aware TP
        // + 7.42a objectives + smooth Bayesian negative vision decay.
        let missing_secs = motion.map(|m| m.missing_secs).unwrap_or(5.0);
        if missing_secs > 18.0 {
            self.enemies[idx].just_respawned = false;
        }
        let leaving_fountain = self.enemies[idx].just_respawned && !ctx.allies_besieging_enemy_base;
        let exit_heading = resolve_exit_heading(motion);
        let last_zone = motion.and_then(|m| m.last_seen_zone);
        let last_world = motion.and_then(|m| m.last_seen_world);

        let mut eff_ms = estimate_enemy_move_speed(self.enemies[idx].base_move_speed, ctx.clock);
        let mut has_confirmed_catch_item = false;
        let mut has_confirmed_mobility = false;
        let mut has_confirmed_travel_boots = false;
        let mut has_confirmed_invis = self.enemies[idx].profile.innate_invis;
        if let Some(intel) = item_store.enemies.get(&hero_id) {
            for (slug, st) in &intel.key_items {
                if matches!(st, ItemIntelStatus::Confirmed { .. }) {
                    if slug.contains("blink")
                        || slug == "orchid"
                        || slug == "invis_sword"
                        || slug == "silver_edge"
                    {
                        has_confirmed_catch_item = true;
                    }
                    if slug.contains("blink") || slug == "force_staff" || slug == "hurricane_pike" {
                        has_confirmed_mobility = true;
                    }
                    if slug == "invis_sword" || slug == "silver_edge" {
                        has_confirmed_invis = true;
                        has_confirmed_mobility = true;
                        eff_ms += 35.0;
                    }
                    if slug == "travel_boots" || slug == "travel_boots_2" {
                        has_confirmed_travel_boots = true;
                        eff_ms += 45.0;
                    }
                }
            }
        }

        let ally_base = match self.ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let reach_gate = if let (Some(lw), Some(lz)) = (last_world, last_zone) {
            compute_reachability_gates(
                geom,
                &self.zone_walk_dist_units,
                lw,
                lz,
                missing_secs,
                eff_ms,
                has_confirmed_mobility,
                has_confirmed_travel_boots,
                self.enemies[idx].profile.global_reach,
                self.north_gate_world,
                self.south_gate_world,
                &ctx.alive_enemy_tower_worlds,
                self.enemy_outpost_world,
                &ctx.bot_creep_worlds,
                ally_base,
            )
        } else {
            [1.0f32; TacticalZoneId::COUNT]
        };

        let n = TacticalZoneId::COUNT;
        let mut gank_pot = [0.0f32; TacticalZoneId::COUNT];
        let mut shadow_reach = [0.0f32; TacticalZoneId::COUNT];
        for zi in 0..n {
            let mut gv = ctx.ally_core_exposure[zi] * 1.6;
            for az in 0..n {
                let e_val = ctx.ally_core_exposure[az];
                if e_val > 0.10 {
                    let d = self.zone_dist_secs[zi][az].max(2.0);
                    gv += e_val * (-d / 16.0).exp();
                }
            }
            gank_pot[zi] = gv;

            let mut sv = ctx.shadow_anchor[zi];
            for sz in 0..n {
                let s_val = ctx.shadow_anchor[sz];
                if s_val > 0.10 && self.zone_dist_secs[zi][sz] <= 20.0 {
                    sv = sv.max(s_val * (-self.zone_dist_secs[zi][sz] / 14.0).exp());
                }
            }
            shadow_reach[zi] = sv;
        }

        let laning_phase = ctx.clock < 420;
        let mid_late = if laning_phase { 0.35 } else { 1.0 };
        let lane_stay_bonus = if laning_phase { 1.45 } else { 1.0 };
        let smoke_gank_boost = match ctx.smoke_risk {
            RiskLevel::Critical => 1.55,
            RiskLevel::Danger => 1.30,
            RiskLevel::Caution => 1.12,
            RiskLevel::Safe => 1.0,
        };
        let catch_gank_boost = if has_confirmed_catch_item { 1.25 } else { 1.0 };

        // Goal-driven calibrated spatiotemporal GBDT inference (production default)
        if self.backend == FogPredictorBackend::CalibratedGbdt {
            if let Some(model) = self.fog_model.as_ref() {
                let mut eff_vis = *vision_cov;
                if has_confirmed_invis {
                    for v in &mut eff_vis {
                        *v *= 0.35;
                    }
                }
                let recent_zone_affinity =
                    self.enemies[idx].trajectory.normalized_zone_affinity(geom);
                let query = EnemyFogQuery {
                    hero_id,
                    assigned_pos,
                    farm_vs_gank_bias: bias,
                    base_move_speed: self.enemies[idx].base_move_speed,
                    eff_move_speed: eff_ms,
                    global_reach: self.enemies[idx].profile.global_reach,
                    missing_secs,
                    just_respawned: leaving_fountain,
                    last_seen_zone: last_zone,
                    last_seen_world: last_world,
                    exit_heading,
                    prev_seen_zone: self.enemies[idx].trajectory.prev_seen_zone,
                    prev_seen_world: self.enemies[idx].trajectory.prev_seen_world,
                    recent_zone_affinity,
                    exit_speed: self.enemies[idx].trajectory.last_exit_speed,
                    visible_streak_secs: self.enemies[idx].trajectory.last_visible_streak_secs,
                };
                let (mut gbdt_probs, gbdt_logits) = model.predict_zone_distribution_with_logits(
                    geom,
                    fog_ctx,
                    &query,
                    &reach_gate,
                    &eff_vis,
                    ctx.spectator_full_vision,
                );
                // If the preceding sighting was a low-confidence unconfirmed CV blip, carry the
                // Bayesian soft observation weight into the stateless GBDT posterior so a 1-frame
                // false blip never 100% collapses the pre-blip fog belief on frame T+1.
                if let Some(pre_prior) = self.enemies[idx].soft_prior_probs {
                    let base_w = self.enemies[idx].soft_obs_weight.clamp(0.18, 0.98);
                    let relax = 1.0 - (-missing_secs.max(0.0) / 18.0).exp();
                    let eff_w = (base_w + (1.0 - base_w) * relax).clamp(0.18, 1.0);
                    let mut sum = 0.0f32;
                    for zi in 0..n {
                        let mut prior_z = pre_prior[zi];
                        if !ctx.spectator_full_vision && eff_vis[zi] >= 0.45 {
                            prior_z *= 0.20;
                        }
                        let p = eff_w * gbdt_probs[zi] + (1.0 - eff_w) * prior_z;
                        gbdt_probs[zi] = p;
                        sum += p;
                    }
                    if sum > 1e-6 {
                        for p in &mut gbdt_probs {
                            *p /= sum;
                        }
                    }
                    if eff_w >= 0.98 {
                        self.enemies[idx].soft_prior_probs = None;
                        self.enemies[idx].soft_obs_weight = 1.0;
                    }
                    // Keep Stage-2 from overriding the soft-blended posterior.
                    self.enemies[idx].stage1_logits = None;
                } else {
                    self.enemies[idx].stage1_logits = Some(gbdt_logits);
                }
                // Preserve exact calibrated GBDT marginal probabilities while computing
                // zone-conditioned tactical intent shares (Farm / Gank / Shadow) for HUD labels
                // and counter-gank risk scoring.
                let mut joint = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
                for zi in 0..n {
                    let pz = gbdt_probs[zi];
                    if pz <= 1e-7 {
                        continue;
                    }
                    let mut target_i = role_base_intent_prior(assigned_pos, bias);
                    let local_gank = gank_pot[zi];
                    if local_gank > 0.35 || smoke_gank_boost > 1.20 {
                        let coop_boost = match ctx.missing_enemies {
                            0 | 1 => 0.75,
                            2 => 1.15,
                            _ => 1.45,
                        };
                        let playmaker_boost = if ctx.missing_playmakers >= 1 {
                            1.15
                        } else {
                            0.80
                        };
                        let eff_local = (local_gank - 0.25).clamp(0.0, 1.5);
                        target_i[INTENT_GANK] *= (1.0
                            + 1.15 * mid_late * eff_local * coop_boost * playmaker_boost)
                            * smoke_gank_boost
                            * catch_gank_boost;
                    } else {
                        target_i[INTENT_GANK] *= 0.45;
                    }
                    if ctx.has_visible_enemy_core_outside_base && shadow_reach[zi] > 0.25 {
                        let role_shadow_scale = match assigned_pos {
                            Position::SoftSupport | Position::HardSupport => 1.85,
                            Position::Mid | Position::Off => 1.10,
                            Position::Safe => 0.45,
                        };
                        target_i[INTENT_SHADOW] *=
                            1.0 + 1.10 * shadow_reach[zi].min(1.5) * role_shadow_scale;
                    } else {
                        target_i[INTENT_SHADOW] *= 0.35;
                    }
                    if laning_phase
                        || (ctx.missing_enemies <= 1
                            && !matches!(
                                assigned_pos,
                                Position::SoftSupport | Position::HardSupport
                            ))
                    {
                        target_i[INTENT_FARM] *= 1.45;
                    }
                    target_i = normalize3(target_i);
                    for k in 0..INTENT_COUNT {
                        joint[zi][k] = pz * target_i[k];
                    }
                }
                self.enemies[idx].joint_probs = joint;
                self.enemies[idx].sync_marginals();
                return;
            }
        }

        let mut remaining = dt.max(0.0);
        let mut joint = self.enemies[idx].joint_probs;
        while remaining > 1e-4 {
            let step = remaining.min(1.0);

            // 1) Zone-localized context-modulated 3-intent switching
            let switch_rate = (step / 26.0).clamp(0.0, 0.12);
            let mut after_switch = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
            for zi in 0..n {
                let row = joint[zi];
                let row_sum = row[0] + row[1] + row[2];
                if row_sum <= 1e-7 {
                    continue;
                }
                let mut target_i = role_base_intent_prior(assigned_pos, bias);
                let local_gank = gank_pot[zi];
                if local_gank > 0.45 || smoke_gank_boost > 1.20 {
                    let coop_boost = match ctx.missing_enemies {
                        0 | 1 => 0.75,
                        2 => 1.15,
                        _ => 1.45,
                    };
                    let playmaker_boost = if ctx.missing_playmakers >= 1 {
                        1.15
                    } else {
                        0.80
                    };
                    let eff_local = (local_gank - 0.35).clamp(0.15, 1.4);
                    target_i[INTENT_GANK] *= (1.0
                        + 0.55 * mid_late * eff_local * coop_boost * playmaker_boost)
                        * smoke_gank_boost
                        * catch_gank_boost;
                } else {
                    target_i[INTENT_GANK] *= 0.50;
                }

                if ctx.has_visible_enemy_core_outside_base && shadow_reach[zi] > 0.25 {
                    let role_shadow_scale = match assigned_pos {
                        Position::SoftSupport | Position::HardSupport => 1.65,
                        Position::Mid | Position::Off => 1.05,
                        Position::Safe => 0.45,
                    };
                    target_i[INTENT_SHADOW] *=
                        1.0 + 0.80 * shadow_reach[zi].min(1.5) * role_shadow_scale;
                } else {
                    target_i[INTENT_SHADOW] *= 0.35;
                }

                if laning_phase
                    || (ctx.missing_enemies <= 1
                        && !matches!(assigned_pos, Position::SoftSupport | Position::HardSupport))
                {
                    target_i[INTENT_FARM] *= 1.45;
                }
                target_i = normalize3(target_i);

                for k in 0..INTENT_COUNT {
                    after_switch[zi][k] =
                        row[k] * (1.0 - switch_rate) + row_sum * switch_rate * target_i[k];
                }
            }

            // 2) Intent-conditioned spatial transitions
            let mut next = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
            for z in &geom.zones {
                let zi = z.id.index();
                if z.edges.is_empty() {
                    for k in 0..INTENT_COUNT {
                        next[zi][k] += after_switch[zi][k];
                    }
                    continue;
                }
                let mut shortest_travel = f32::INFINITY;
                for e in &z.edges {
                    let t_sec = if e.via_twin_gate {
                        e.twin_gate_channel_sec + 1.5
                    } else {
                        (e.walk_distance / eff_ms.max(250.0)).max(2.0)
                    };
                    shortest_travel = shortest_travel.min(t_sec);
                }

                let is_outer_or_river = z.id.is_outer_lane()
                    || z.id.is_contested_river()
                    || z.id.is_flooded_river();

                for intent in 0..INTENT_COUNT {
                    let mass = after_switch[zi][intent];
                    if mass <= 1e-7 {
                        continue;
                    }
                    let stay_mult = if z.id == enemy_base {
                        if leaving_fountain {
                            1.15
                        } else {
                            4.6
                        }
                    } else {
                        let base = match intent {
                            INTENT_FARM => {
                                if z.id.owner_side() == Some(enemy_side) {
                                    5.2 + 0.35 * (z.camp_indices.len() as f32).min(4.0)
                                } else if is_outer_or_river {
                                    3.6
                                } else {
                                    2.4
                                }
                            }
                            INTENT_GANK => {
                                if ctx.ally_core_exposure[zi] >= 0.45 {
                                    4.2
                                } else {
                                    2.3
                                }
                            }
                            INTENT_SHADOW => {
                                if ctx.shadow_anchor[zi] >= 0.40 {
                                    6.0
                                } else {
                                    2.8
                                }
                            }
                            _ => 3.0,
                        };
                        base * lane_stay_bonus
                    };
                    let eff_travel = if z.id == enemy_base && leaving_fountain {
                        (shortest_travel * stay_mult).max(5.0)
                    } else {
                        (shortest_travel * stay_mult).max(11.0)
                    };
                    let leave = (step / eff_travel).clamp(0.0, 0.25);
                    next[zi][intent] += mass * (1.0 - leave);

                    let mut w_sum = 0.0f32;
                    let mut edge_w = Vec::with_capacity(z.edges.len());
                    for e in &z.edges {
                        let ej = e.to.index();
                        // Never push probability across an edge into a physically unreachable zone!
                        if reach_gate[ej] <= 0.0 {
                            continue;
                        }
                        let travel = if e.via_twin_gate {
                            e.twin_gate_channel_sec + 1.5
                        } else {
                            (e.walk_distance / eff_ms.max(250.0)).max(2.0)
                        };
                        let mut w = (1.0 / travel) * reach_gate[ej];

                        // Fused minimap arrow facing + velocity strongly steers the first 12s
                        // after disappearance (strongest in 0..6s, smooth exponential decay).
                        if missing_secs <= 12.0 && !e.via_twin_gate {
                            if let Some((hvec, hconf)) = exit_heading {
                                let origin = if Some(z.id) == last_zone {
                                    last_world.unwrap_or(z.center_world)
                                } else {
                                    z.center_world
                                };
                                let target_c = geom.zones[ej].center_world;
                                let dx = target_c[0] - origin[0];
                                let dy = target_c[1] - origin[1];
                                let dist = (dx * dx + dy * dy).sqrt().max(1.0);
                                let cos_sim = (dx * hvec[0] + dy * hvec[1]) / dist;
                                let time_factor =
                                    (1.0 - (missing_secs / 12.0)).clamp(0.0, 1.0).powf(0.75);
                                let strength = 1.15 * hconf * time_factor;
                                w *= (strength * cos_sim).exp().clamp(0.28, 3.20);
                            }
                        }

                        if e.to == enemy_base && z.id != enemy_base {
                            w *= 0.25;
                        }

                        let dir_gain = match intent {
                            INTENT_FARM => ctx.farm_zone_attr[ej],
                            INTENT_GANK => {
                                let delta = (gank_pot[ej] - gank_pot[zi]).max(-0.4);
                                (0.25 + gank_pot[ej] + 1.8 * delta.max(0.0)).max(0.06)
                            }
                            INTENT_SHADOW => {
                                let sh = ctx.shadow_anchor[ej];
                                let own_bias = if e.to.owner_side() == Some(enemy_side) {
                                    0.30
                                } else {
                                    0.14
                                };
                                (own_bias + 2.8 * sh).max(0.06)
                            }
                            _ => 1.0,
                        };
                        w *= dir_gain;
                        edge_w.push((ej, w));
                        w_sum += w;
                    }
                    if w_sum > 1e-6 {
                        for (to_idx, w) in edge_w {
                            next[to_idx][intent] += mass * leave * (w / w_sum);
                        }
                    } else {
                        next[zi][intent] += mass * leave;
                    }
                }
            }

            joint = next;
            remaining -= step;
        }

        // 3) Intent-aware enemy tower TP support injection once missing >= 4s (strictly gated
        //    to physically reachable alive enemy tower zones).
        if missing_secs >= 4.0 && dt > 0.0 {
            let tp_zones: Vec<usize> = (0..n)
                .filter(|&i| ctx.enemy_tower_in_zone[i] && reach_gate[i] > 0.0)
                .collect();
            if !tp_zones.is_empty() {
                let mut farm_tw = vec![0.0f32; tp_zones.len()];
                let mut gank_tw = vec![0.0f32; tp_zones.len()];
                let mut shadow_tw = vec![0.0f32; tp_zones.len()];
                for (ti, &tz) in tp_zones.iter().enumerate() {
                    farm_tw[ti] = ctx.farm_zone_attr[tz].max(0.1);
                    let mut gw = 0.15f32;
                    for az in 0..n {
                        let e_val = ctx.ally_core_exposure[az];
                        if e_val > 0.05 {
                            let d = self.zone_dist_secs[tz][az].max(3.0);
                            gw += e_val * (14.0 / d).min(2.5);
                        }
                    }
                    gank_tw[ti] = gw;
                    let mut sw = 0.15f32;
                    for sz in 0..n {
                        let s_val = ctx.shadow_anchor[sz];
                        if s_val > 0.05 {
                            let d = self.zone_dist_secs[tz][sz].max(3.0);
                            sw += s_val * (14.0 / d).min(2.5);
                        }
                    }
                    shadow_tw[ti] = sw;
                }
                let norm_vec = |v: &mut [f32]| {
                    let s: f32 = v.iter().sum();
                    if s > 1e-6 {
                        for x in v.iter_mut() {
                            *x /= s;
                        }
                    }
                };
                norm_vec(&mut farm_tw);
                norm_vec(&mut gank_tw);
                norm_vec(&mut shadow_tw);

                let ramp = ((missing_secs - 3.0) / 10.0).clamp(0.0, 1.0);
                let alphas = [
                    (0.010 * ramp * dt.min(1.5)).clamp(0.0, 0.05),
                    (0.022 * ramp * dt.min(1.5)).clamp(0.0, 0.09),
                    (0.020 * ramp * dt.min(1.5)).clamp(0.0, 0.08),
                ];
                let mut intent_totals = [0.0f32; INTENT_COUNT];
                for row in &joint {
                    for k in 0..INTENT_COUNT {
                        intent_totals[k] += row[k];
                    }
                }
                for row in &mut joint {
                    for k in 0..INTENT_COUNT {
                        row[k] *= 1.0 - alphas[k];
                    }
                }
                for (ti, &tz) in tp_zones.iter().enumerate() {
                    joint[tz][INTENT_FARM] +=
                        intent_totals[INTENT_FARM] * alphas[INTENT_FARM] * farm_tw[ti];
                    joint[tz][INTENT_GANK] +=
                        intent_totals[INTENT_GANK] * alphas[INTENT_GANK] * gank_tw[ti];
                    joint[tz][INTENT_SHADOW] +=
                        intent_totals[INTENT_SHADOW] * alphas[INTENT_SHADOW] * shadow_tw[ti];
                }
            }
        }

        // 4) Mild 7.42a objective-clock pull (Lotus 3m, Power Rune 2m, Wisdom 7m, Roshan 20m+)
        if ctx.clock > 60 {
            let mut obj = [1.0f32; TacticalZoneId::COUNT];
            if (ctx.clock % 180) >= 155 || (ctx.clock % 180) <= 15 {
                obj[TacticalZoneId::RadiantTormentor.index()] *= 1.0 + 0.04 * dt.min(1.5);
                obj[TacticalZoneId::DireTormentor.index()] *= 1.0 + 0.04 * dt.min(1.5);
            }
            if ctx.clock >= 340 && ((ctx.clock % 120) >= 105 || (ctx.clock % 120) <= 12) {
                obj[TacticalZoneId::TopRiverRoshan.index()] *= 1.0 + 0.04 * dt.min(1.5);
                obj[TacticalZoneId::BotRiverRoshan.index()] *= 1.0 + 0.04 * dt.min(1.5);
                obj[TacticalZoneId::MidRiver.index()] *= 1.0 + 0.04 * dt.min(1.5);
            }
            if ctx.clock >= 390 && ((ctx.clock % 420) >= 390 || (ctx.clock % 420) <= 20) {
                obj[TacticalZoneId::RadiantOffOuter.index()] *= 1.0 + 0.06 * dt.min(1.5);
                obj[TacticalZoneId::DireOffOuter.index()] *= 1.0 + 0.06 * dt.min(1.5);
            }
            if ctx.clock >= 1170 {
                let active_rosh = if ctx.daytime {
                    TacticalZoneId::BotRiverRoshan
                } else {
                    TacticalZoneId::TopRiverRoshan
                };
                obj[active_rosh.index()] *= 1.0 + 0.04 * dt.min(1.5);
            }
            for (row, &factor) in joint.iter_mut().zip(obj.iter()) {
                if (factor - 1.0).abs() > 1e-6 {
                    for p in row.iter_mut() {
                        *p *= factor;
                    }
                }
            }
        }

        // 5) Smooth negative-information Bayesian vision decay (auto-suppressed when full-map
        //    spectator vision is active; scales continuously by unlit fraction instead of a hard
        //    cliff at 0.55 so heroes hiding in 35% dark trees are never kicked across the map).
        if !ctx.spectator_full_vision {
            for (row, &cov) in joint.iter_mut().zip(vision_cov.iter()) {
                if cov >= 0.60 {
                    let unlit_frac = ((1.0 - cov) / 0.40).clamp(0.0, 1.0);
                    let floor = if has_confirmed_invis {
                        0.65
                    } else if cov >= 0.92 {
                        0.12
                    } else {
                        0.18
                    };
                    let vis_decay = floor + (1.0 - floor) * unlit_frac;
                    for p in row.iter_mut() {
                        *p *= vis_decay;
                    }
                }
            }
        }

        // 6) Final physical reachability-cone enforcement: guarantees zero probability mass in
        //    any unreachable zone even after TP/objective/vision updates. If a track was newly
        //    re-anchored (e.g. double-click camera jump) and had no mass inside the cone yet,
        //    re-seed cleanly at `last_zone` rather than falling back to a 18-zone uniform spread.
        let mut reachable_total = 0.0f32;
        for (row, &gate) in joint.iter_mut().zip(reach_gate.iter()) {
            for p in row.iter_mut() {
                *p *= gate;
                reachable_total += *p;
            }
        }
        if reachable_total <= 1e-5 {
            if let Some(lz) = last_zone {
                joint = [[0.0f32; INTENT_COUNT]; TacticalZoneId::COUNT];
                joint[lz.index()] = role_base_intent_prior(assigned_pos, bias);
            }
        }

        self.enemies[idx].joint_probs = joint;
        self.enemies[idx].sync_marginals();
    }

    fn compute_hero_threat(
        &self,
        slot: &EnemyDiffusionSlot,
        item_store: &EnemyItemStore,
        self_hero: &SelfLiveHeroState,
        clock: i32,
    ) -> f32 {
        let mut threat = slot.profile.base_catch_score + 0.70 * slot.profile.base_burst_score;
        // Early-game level scaling before typical level 6 spike
        if clock < 300 && slot.profile.solo_kill_level_spike >= 6 {
            threat *= 0.65;
        }
        if let Some(intel) = item_store.enemies.get(&slot.hero_id) {
            for (slug, st) in &intel.key_items {
                let Some(spec) = item_store.catalog.get(slug) else {
                    continue;
                };
                let mut mult = spec.catch_threat_mult;
                if mult <= 1.0 {
                    continue;
                }
                // Apply GSI local-player defensive counter mitigation!
                if (spec.countered_by_self_dispel && self_hero.has_dispel)
                    || (spec.countered_by_self_bkb && self_hero.has_bkb)
                {
                    mult = 1.0 + (mult - 1.0) * 0.20;
                }
                let eff_mult = match st {
                    ItemIntelStatus::Confirmed { .. } => mult,
                    ItemIntelStatus::ComponentOmen { .. } => 1.0 + (mult - 1.0) * 0.40,
                    ItemIntelStatus::TimingPrior { prior_prob, .. } => {
                        1.0 + (mult - 1.0) * (*prior_prob * 0.55)
                    }
                    ItemIntelStatus::ConfirmedAbsent { .. } => 1.0,
                };
                threat *= eff_mult;
            }
        }

        // Local player vulnerability & defensive readiness factor from GSI
        if self_hero.alive {
            if self_hero.health_percent > 0 && self_hero.health_percent < 55 {
                threat *= 1.25;
            }
            if self_hero.has_bkb {
                threat *= 0.80;
            } else if !self_hero.has_escape_item {
                threat *= 1.10;
            }
        }
        threat.clamp(0.25, 5.0)
    }

    fn detect_smoke_and_alerts(
        &self,
        clock: i32,
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        item_store: &EnemyItemStore,
        hero_db: &dyn HeroNameResolver,
        unaccounted_enemies: usize,
    ) -> (RiskLevel, Vec<GlobalAlert>, bool) {
        let mut alerts = Vec::new();
        let mut risk = RiskLevel::Safe;

        // 1. Direct consumable delta alerts (Smoke / Obs Ward used since previous inspection)
        let mut recent_smoke_delta = false;
        for da in &item_store.recent_delta_alerts {
            match da {
                ConsumableDeltaAlert::SmokeUsedSuspected {
                    hero_id,
                    delta_secs,
                    clock_time,
                } => {
                    recent_smoke_delta = true;
                    risk = RiskLevel::Critical;
                    alerts.push(GlobalAlert {
                        id: format!("smoke_delta_{hero_id}_{clock_time}"),
                        severity: RiskLevel::Critical,
                        title: "敌方刚消耗诡计之雾".to_string(),
                        detail: format!(
                            "{} 距上次点查 {}s 内雾已消失，高度警惕开雾抓人",
                            hero_db.hero_name(*hero_id),
                            delta_secs
                        ),
                        clock_time: *clock_time,
                    });
                }
                ConsumableDeltaAlert::WardPlacedSuspected {
                    hero_id,
                    delta_secs,
                    clock_time,
                } => {
                    alerts.push(GlobalAlert {
                        id: format!("ward_delta_{hero_id}_{clock_time}"),
                        severity: RiskLevel::Caution,
                        title: "敌方刚做过假眼视野".to_string(),
                        detail: format!(
                            "{} 在 {}s 内消耗假眼，留意其最近活动区反眼",
                            hero_db.hero_name(*hero_id),
                            delta_secs
                        ),
                        clock_time: *clock_time,
                    });
                }
            }
        }

        // 2. Multi-hero fog disappearance smoke detector (after 7:00)
        if clock >= 420 {
            let mut missing_names = Vec::new();
            let mut missing_init_or_sup = 0usize;
            let mut max_miss = 0.0f32;
            for slot in &self.enemies {
                if let Some(m) = tracked_enemies.get(&slot.hero_id) {
                    if m.alive && !m.visible_now && m.missing_secs >= 12.0 {
                        missing_names.push(hero_db.hero_name(slot.hero_id));
                        if m.missing_secs > max_miss {
                            max_miss = m.missing_secs;
                        }
                        if matches!(
                            slot.assigned_pos,
                            Position::Mid
                                | Position::Off
                                | Position::SoftSupport
                                | Position::HardSupport
                        ) {
                            missing_init_or_sup += 1;
                        }
                    }
                }
            }
            if missing_names.len() >= 3 && missing_init_or_sup >= 1 && unaccounted_enemies >= 3 {
                let sev = if missing_names.len() >= 4 || recent_smoke_delta {
                    RiskLevel::Critical
                } else {
                    RiskLevel::Danger
                };
                if sev == RiskLevel::Critical || risk == RiskLevel::Safe {
                    risk = sev;
                }
                alerts.push(GlobalAlert {
                    id: "fog_smoke_group".to_string(),
                    severity: sev,
                    title: if sev == RiskLevel::Critical {
                        "极高概率开雾抱团 / 打盾".to_string()
                    } else {
                        "疑似开雾抱团".to_string()
                    },
                    detail: format!(
                        "{} 等{}人同时消失 {}s+",
                        missing_names
                            .iter()
                            .take(3)
                            .cloned()
                            .collect::<Vec<_>>()
                            .join("+"),
                        missing_names.len(),
                        max_miss.round() as u32
                    ),
                    clock_time: clock,
                });
            }
        }

        (risk, alerts, recent_smoke_delta)
    }

    fn score_hunt_targets(
        &mut self,
        geom: &MapGeometry742a,
        enemy_tower_in_zone: &[bool; TacticalZoneId::COUNT],
        self_hero: &SelfLiveHeroState,
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        item_store: &EnemyItemStore,
        hero_db: &dyn HeroNameResolver,
    ) -> Vec<HuntTargetRec> {
        let enemy_base = match self.ally_side.opposite() {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let approach_speed =
            HeroFarmProfile::build(self_hero.hero_id, geom, self_hero, &VecDeque::new())
                .effective_move_speed;
        let mut recs = Vec::new();
        for slot in &self.enemies {
            let motion = tracked_enemies.get(&slot.hero_id);
            let alive = motion.map(|m| m.alive).unwrap_or(true);
            if !alive {
                self.prev_hunt_zones.remove(&slot.hero_id);
                self.smoothed_hunt_scores.remove(&slot.hero_id);
                self.smoothed_hunt_uv.remove(&slot.hero_id);
                continue;
            }
            // Only recommend hunting targets with credible recent sighting intel (never guess unseen heroes!).
            let has_credible_intel = motion
                .map(|m| m.visible_now || (m.last_seen_clock.is_some() && m.missing_secs <= 20.0))
                .unwrap_or(false);
            if !has_credible_intel {
                continue;
            }
            let prev_zone = self.prev_hunt_zones.get(&slot.hero_id).copied();
            let is_visible_now = motion.map(|m| m.visible_now).unwrap_or(false);
            let missing_secs_f = if is_visible_now {
                0.0
            } else {
                motion.map(|m| m.missing_secs).unwrap_or(0.0)
            };

            let mut ranked_zones: Vec<(TacticalZoneId, f32, f32)> = TacticalZoneId::ALL
                .iter()
                .map(|&z| {
                    let raw_p = slot.zone_probs[z.index()];
                    // `+0.12` persistent probability hysteresis on the hero's locked Hunt zone
                    // (as long as it remains reachable with >=22% probability) prevents
                    // cross-map ping-pong between competing fog zones.
                    let hyst = if !is_visible_now && prev_zone == Some(z) && raw_p >= 0.22 {
                        0.12
                    } else {
                        0.0
                    };
                    (z, raw_p, raw_p + hyst)
                })
                .collect();
            ranked_zones.sort_by(|a, b| b.2.total_cmp(&a.2));

            let (primary_zone, primary_prob, raw_primary_uv) = if is_visible_now {
                if let Some(obs_z) = motion.and_then(|m| m.last_seen_zone) {
                    let p = slot.zone_probs[obs_z.index()].max(0.85);
                    let uv = motion
                        .and_then(|m| m.last_seen_uv)
                        .unwrap_or(geom.zones[obs_z.index()].center_uv);
                    (obs_z, p, uv)
                } else {
                    let (z, p, _) = ranked_zones[0];
                    (z, p, geom.zones[z.index()].center_uv)
                }
            } else {
                let (z, p, _) = ranked_zones[0];
                // Keep recently vanished targets anchored near `last_seen_uv` (gently drifting
                // toward `center_uv` over ~14s) so a brief 2s occlusion never tele-snaps the
                // reticle 40px away to a nearby zone centroid!
                let z_center = geom.zones[z.index()].center_uv;
                let uv = if motion.and_then(|m| m.last_seen_zone) == Some(z) {
                    if let Some(l_uv) = motion.and_then(|m| m.last_seen_uv) {
                        let blend = (missing_secs_f / 14.0).clamp(0.0, 0.55);
                        [
                            l_uv[0] * (1.0 - blend) + z_center[0] * blend,
                            l_uv[1] * (1.0 - blend) + z_center[1] * blend,
                        ]
                    } else {
                        z_center
                    }
                } else {
                    z_center
                };
                (z, p, uv)
            };

            // Never suggest ganking inside the enemy's own base/fountain.
            // For fog predictions, require strong entry confidence (>= 0.40, or >= 0.30 to keep
            // an already-locked zone) so weak diffuse 28%..36% guesses never bounce randomly!
            let min_prob_thresh = if is_visible_now {
                0.28
            } else if prev_zone == Some(primary_zone) {
                0.30
            } else {
                0.40
            };
            if primary_zone == enemy_base || primary_prob < min_prob_thresh {
                continue;
            }
            self.prev_hunt_zones.insert(slot.hero_id, primary_zone);

            // Smooth small UV jitter while still snapping immediately on genuine long moves
            let primary_uv = if let Some(&prev_uv) = self.smoothed_hunt_uv.get(&slot.hero_id) {
                let du = raw_primary_uv[0] - prev_uv[0];
                let dv = raw_primary_uv[1] - prev_uv[1];
                let step_uv = (du * du + dv * dv).sqrt();
                if step_uv <= 0.14 {
                    [
                        prev_uv[0] * 0.45 + raw_primary_uv[0] * 0.55,
                        prev_uv[1] * 0.45 + raw_primary_uv[1] * 0.55,
                    ]
                } else {
                    raw_primary_uv
                }
            } else {
                raw_primary_uv
            };
            self.smoothed_hunt_uv.insert(slot.hero_id, primary_uv);
            // Decay the attack recommendation as the last sighting ages. The HMM probability is
            // still used for safe/danger zones, while Hunt mode should prefer targets that can
            // realistically still be reached at the predicted location.
            let sighting_freshness = motion
                .map(|m| {
                    if m.visible_now {
                        1.0
                    } else {
                        (-m.missing_secs / 18.0).exp().clamp(0.20, 1.0)
                    }
                })
                .unwrap_or(0.20);
            let secondary = ranked_zones
                .iter()
                .find(|&&(z, p, _)| z != primary_zone && p >= 0.14)
                .map(|&(z, p, _)| (z, z.zh_name().to_string(), p));

            let approach_secs = if self_hero.has_pos {
                estimate_zone_approach_secs(
                    geom,
                    [self_hero.xpos, self_hero.ypos],
                    primary_zone,
                    approach_speed,
                )
            } else {
                30.0
            };
            // A target that takes a long rotation to reach is usually gone by arrival. Keep a
            // floor so a strategically important target remains visible without outranking a
            // nearby, fresh and isolated kill window.
            let reachability = (-approach_secs / 18.0).exp().clamp(0.22, 1.0);

            // Counter-gank risk: expected other enemies in primary zone + 1-hop neighbors + enemy TP tower
            let p_idx = primary_zone.index();
            let mut r_cg = if enemy_tower_in_zone[p_idx] {
                0.65
            } else {
                0.0
            };
            for other in &self.enemies {
                if other.hero_id == slot.hero_id {
                    continue;
                }
                let om = tracked_enemies.get(&other.hero_id);
                if !om.map(|m| m.alive).unwrap_or(true) {
                    continue;
                }
                let other_vis = om.map(|m| m.visible_now).unwrap_or(false);
                // Shadow-intent fogged supports/offlaners near a visible enemy core signal a
                // counter-gank bait trap much more strongly than a passive farmer.
                let shadow_weight = |zi: usize| -> f32 {
                    if other_vis {
                        other.zone_probs[zi]
                    } else {
                        let r = other.joint_probs[zi];
                        0.80 * r[INTENT_FARM] + 1.15 * r[INTENT_GANK] + 1.40 * r[INTENT_SHADOW]
                    }
                };
                r_cg += shadow_weight(p_idx);
                for edge in &geom.zones[p_idx].edges {
                    r_cg += 0.55 * shadow_weight(edge.to.index());
                }
            }
            let isolation_score = (-0.75 * r_cg).exp().clamp(0.0, 1.0);
            let counter_gank_risk = if r_cg >= 2.0 {
                RiskLevel::Critical
            } else if r_cg >= 1.25 {
                RiskLevel::Danger
            } else if r_cg >= 0.65 {
                RiskLevel::Caution
            } else {
                RiskLevel::Safe
            };

            let mut defensive_items = Vec::new();
            let mut def_count = 0.0f32;
            if let Some(intel) = item_store.enemies.get(&slot.hero_id) {
                for (slug, st) in &intel.key_items {
                    let Some(spec) = item_store.catalog.get(slug) else {
                        continue;
                    };
                    if spec.category != KeyItemCategory::DefensiveSave {
                        continue;
                    }
                    match st {
                        ItemIntelStatus::Confirmed { .. } => {
                            defensive_items.push(format!("{}✓", spec.zh_short));
                            def_count += 1.0;
                        }
                        ItemIntelStatus::ComponentOmen { .. } => {
                            defensive_items.push(format!("{}⏳", spec.zh_short));
                            def_count += 0.4;
                        }
                        ItemIntelStatus::TimingPrior { prior_prob, .. } if *prior_prob >= 0.50 => {
                            defensive_items.push(format!("{}?", spec.zh_short));
                            def_count += 0.5;
                        }
                        _ => {}
                    }
                }
            }
            defensive_items.sort();

            let role_weight = match slot.assigned_pos {
                Position::Safe => 1.35,
                Position::Mid => 1.25,
                Position::Off => 1.00,
                Position::SoftSupport => 0.72,
                Position::HardSupport => 0.68,
            };
            let prob_factor = if primary_prob < 0.25 {
                primary_prob * 0.6
            } else {
                primary_prob
            };
            let raw_gank_score = (role_weight
                * prob_factor
                * sighting_freshness
                * reachability
                * isolation_score
                * (1.0 - 0.16 * def_count).max(0.35))
            .clamp(0.0, 1.5);
            let gank_window_score =
                if let Some(&prev_sc) = self.smoothed_hunt_scores.get(&slot.hero_id) {
                    0.35 * raw_gank_score + 0.65 * prev_sc
                } else {
                    raw_gank_score
                };
            self.smoothed_hunt_scores
                .insert(slot.hero_id, gank_window_score);

            let reason_short = match counter_gank_risk {
                RiskLevel::Safe => {
                    if defensive_items.is_empty() {
                        "高孤立·无防装".to_string()
                    } else {
                        format!("高孤立·防:{}", defensive_items.join("/"))
                    }
                }
                RiskLevel::Caution => "可抓·留意TP支援".to_string(),
                RiskLevel::Danger | RiskLevel::Critical => "谨防反蹲/抱团".to_string(),
            };

            recs.push(HuntTargetRec {
                hero_id: slot.hero_id,
                hero_name: hero_db.hero_name(slot.hero_id),
                assigned_pos: slot.assigned_pos.pos_id(),
                visible_now: is_visible_now,
                missing_secs: missing_secs_f.round() as u32,
                primary_zone,
                primary_zone_name: primary_zone.zh_name().to_string(),
                primary_uv,
                primary_prob,
                secondary_zone: secondary,
                isolation_score,
                counter_gank_risk,
                gank_window_score,
                approach_secs,
                defensive_items,
                reason_short,
            });
        }
        recs.sort_by(|a, b| {
            let ha = if self.prev_hunt_order.contains(&a.hero_id) {
                0.18
            } else {
                0.0
            };
            let hb = if self.prev_hunt_order.contains(&b.hero_id) {
                0.18
            } else {
                0.0
            };
            (b.gank_window_score + hb).total_cmp(&(a.gank_window_score + ha))
        });
        recs.truncate(3);
        self.prev_hunt_order = recs.iter().take(2).map(|r| r.hero_id).collect();
        recs
    }

    fn build_enemy_cards(
        &self,
        geom: &MapGeometry742a,
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        item_store: &EnemyItemStore,
        hero_db: &dyn HeroNameResolver,
    ) -> Vec<EnemyCardSummary> {
        self.enemies
            .iter()
            .map(|slot| {
                let m = tracked_enemies.get(&slot.hero_id);
                let alive = m.map(|x| x.alive).unwrap_or(true);
                let visible_now = m.map(|x| x.visible_now).unwrap_or(false);
                let ever_seen = m.and_then(|x| x.last_seen_clock).is_some() || visible_now;
                let missing_secs = if ever_seen {
                    m.map(|x| x.missing_secs.round() as u32).unwrap_or(0)
                } else {
                    0
                };
                let last_seen_uv = m.and_then(|x| x.last_seen_uv);

                let (best_z, best_p) = TacticalZoneId::ALL
                    .iter()
                    .map(|&z| (z, slot.zone_probs[z.index()]))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((TacticalZoneId::MidRiver, 0.0));

                let mut item_badges = Vec::new();
                let mut needs_inspect = false;
                let mut inspect_hint = None;

                if let Some(intel) = item_store.enemies.get(&slot.hero_id) {
                    if let Some(reason) = &intel.needs_inspect {
                        needs_inspect = true;
                        inspect_hint = Some(match reason {
                            InspectPromptReason::EnteredKeyItemWindow { item_slug } => {
                                let short = item_store
                                    .catalog
                                    .get(item_slug)
                                    .map(|s| s.zh_short.as_str())
                                    .unwrap_or(item_slug.as_str());
                                format!("查{short}")
                            }
                            InspectPromptReason::StaleIntelReappeared { .. } => "待查".to_string(),
                            InspectPromptReason::SupportHadSmoke => "查雾".to_string(),
                        });
                    }
                    for (slug, st) in &intel.key_items {
                        let Some(spec) = item_store.catalog.get(slug) else {
                            continue;
                        };
                        match st {
                            ItemIntelStatus::Confirmed { .. } => {
                                item_badges.push(EnemyItemBadge {
                                    slug: slug.clone(),
                                    zh_short: spec.zh_short.clone(),
                                    state: "confirmed".to_string(),
                                });
                            }
                            ItemIntelStatus::ComponentOmen { .. } => {
                                item_badges.push(EnemyItemBadge {
                                    slug: slug.clone(),
                                    zh_short: spec.zh_short.clone(),
                                    state: "omen".to_string(),
                                });
                            }
                            ItemIntelStatus::TimingPrior { prior_prob, .. }
                                if *prior_prob >= 0.45 =>
                            {
                                item_badges.push(EnemyItemBadge {
                                    slug: slug.clone(),
                                    zh_short: spec.zh_short.clone(),
                                    state: "prior".to_string(),
                                });
                            }
                            _ => {}
                        }
                    }
                    item_badges.sort_by_key(|b| match b.state.as_str() {
                        "confirmed" => 0,
                        "omen" => 1,
                        _ => 2,
                    });
                    item_badges.truncate(4);
                }

                let (last_facing_world, last_facing_confidence) = match resolve_exit_heading(m) {
                    Some((hvec, hc)) => (Some(hvec), hc),
                    None => (None, 0.0),
                };

                EnemyCardSummary {
                    hero_id: slot.hero_id,
                    hero_name: hero_db.hero_name(slot.hero_id),
                    assigned_pos: slot.assigned_pos.pos_id(),
                    alive,
                    visible_now,
                    ever_seen,
                    missing_secs,
                    last_seen_uv,
                    last_facing_world,
                    last_facing_confidence,
                    predicted_zone: best_z,
                    predicted_uv: geom.zones[best_z.index()].center_uv,
                    predicted_prob: best_p,
                    needs_inspect,
                    inspect_hint,
                    item_badges,
                }
            })
            .collect()
    }

    fn top_confirmed_item_tag(&self, hero_id: u32, item_store: &EnemyItemStore) -> Option<String> {
        let intel = item_store.enemies.get(&hero_id)?;
        let mut best: Option<(f32, String)> = None;
        for (slug, st) in &intel.key_items {
            if matches!(st, ItemIntelStatus::Confirmed { .. }) {
                if let Some(spec) = item_store.catalog.get(slug) {
                    if spec.catch_threat_mult > 1.25
                        && best
                            .as_ref()
                            .map(|b| spec.catch_threat_mult > b.0)
                            .unwrap_or(true)
                    {
                        best = Some((spec.catch_threat_mult, format!("{}✓", spec.zh_short)));
                    }
                }
            }
        }
        best.map(|x| x.1)
    }
}

/// Builds a smooth, coordinate-driven, terrain-carved 32x32 continuous overview-UV threat field
/// (`[0.0..=1.0]` per cell) combining:
/// 1. Exact world-coordinate kernels for visible enemies (smooth pixel-by-pixel tracking, zero
///    zone-centroid snapping).
/// 2. Heading-projected expanding kernels for freshly missing enemies (`<= 16s`).
/// 3. Actionable micro-zone fog/smoke convergence kernels at dynamic `anchor_uv`.
#[allow(clippy::too_many_arguments)]
fn build_continuous_risk_field_32(
    geom: &MapGeometry742a,
    zone_states: &[ZoneDecisionState],
    top_danger_zones: &[TacticalZoneId],
    direct_threat_zone: &[bool; TacticalZoneId::COUNT],
    enemies: &[EnemyDiffusionSlot],
    tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
    hero_threats: &HashMap<u32, f32>,
    clock: i32,
    alive_ally_tower_uvs: &[[f32; 2]],
    vision_grid: &crate::vision::VisionGrid32,
    ally_base: TacticalZoneId,
    enemy_base: TacticalZoneId,
    smoke_risk: RiskLevel,
    include_visible: bool,
) -> [f32; 32 * 32] {
    let mut kernels: Vec<([f32; 2], f32, f32, bool)> = Vec::with_capacity(12);
    let smoke_active = matches!(smoke_risk, RiskLevel::Danger | RiskLevel::Critical);
    let enemy_base_uv = geom.zones[enemy_base.index()].center_uv;

    // Layer 1 & 2: Exact coordinate-driven visible (optional) & freshly-missing enemy kernels
    for slot in enemies {
        let Some(m) = tracked_enemies.get(&slot.hero_id) else {
            continue;
        };
        if !m.alive {
            continue;
        }
        let threat_w = (hero_threats.get(&slot.hero_id).copied().unwrap_or(1.0) / 1.8)
            .clamp(0.55, 1.35);
        if m.visible_now {
            if !include_visible {
                continue;
            }
            let uv = m
                .last_seen_uv
                .or_else(|| {
                    m.last_seen_world
                        .map(|w| geom.overview.world_to_uv(w[0], w[1]))
                });
            if let Some(uv) = uv {
                let d_eb = ((uv[0] - enemy_base_uv[0]).powi(2)
                    + (uv[1] - enemy_base_uv[1]).powi(2))
                .sqrt();
                if d_eb > 0.08 {
                    let vis_cred = if m.observation_confidence <= 0.0
                        || m.observation_confidence >= 0.72
                        || m.visible_streak_frames >= 2
                    {
                        1.0
                    } else {
                        (m.observation_confidence / 0.72).clamp(0.45, 1.0)
                    };
                    let inten = (0.58 * threat_w * vis_cred).clamp(0.32, 0.86);
                    kernels.push((uv, 0.040, inten, true));
                }
            }
        } else if m.last_seen_clock.is_some() && m.missing_secs <= 16.0 {
            if let Some(lw) = m.last_seen_world {
                let mut proj_w = lw;
                if let Some((hvec, hconf)) = resolve_exit_heading(Some(m)) {
                    if hconf >= 0.35 {
                        let eff_ms = estimate_enemy_move_speed(slot.base_move_speed, clock);
                        let step_d = (m.missing_secs * eff_ms * 0.45 * hconf).min(1800.0);
                        proj_w = [lw[0] + hvec[0] * step_d, lw[1] + hvec[1] * step_d];
                    }
                }
                let uv = geom.overview.world_to_uv(proj_w[0], proj_w[1]);
                let d_eb = ((uv[0] - enemy_base_uv[0]).powi(2)
                    + (uv[1] - enemy_base_uv[1]).powi(2))
                .sqrt();
                if d_eb > 0.08 {
                    let sigma = (0.044 + 0.0018 * m.missing_secs).clamp(0.044, 0.072);
                    let decay = (1.0 - m.missing_secs / 24.0).clamp(0.42, 1.0);
                    let smoke_mul = if smoke_active { 1.18 } else { 1.0 };
                    let inten = (0.52 * threat_w * decay * smoke_mul).clamp(0.38, 0.82);
                    kernels.push((uv, sigma, inten, false));
                }
            }
        }
    }

    // Layer 3: Actionable micro-zone fog/smoke convergence kernels
    let mut zone_kernels: Vec<([f32; 2], f32, f32, bool)> = Vec::with_capacity(6);
    for z in zone_states {
        if z.zone_id == ally_base || z.zone_id == enemy_base {
            continue;
        }
        let is_fog_source = matches!(
            z.threat_source,
            ZoneThreatSource::FogAmbush | ZoneThreatSource::SmokeFog
        );
        if !include_visible && !is_fog_source {
            continue;
        }
        let in_top = top_danger_zones.contains(&z.zone_id);
        let actionable = if include_visible {
            in_top || (is_fog_source && z.danger_score >= ZONE_RISK_DANGER_MIN)
        } else {
            is_fog_source && z.danger_score >= OVERLAY_CAUTION_DISPLAY_MIN
        };
        if !actionable || z.danger_score < OVERLAY_CAUTION_DISPLAY_MIN {
            continue;
        }
        let uv = z.anchor_uv.unwrap_or(z.center_uv);
        let sigma = (z.radius_uv * 0.62).clamp(0.038, 0.068);
        let intensity = if matches!(z.threat_source, ZoneThreatSource::SmokeFog)
            && smoke_risk == RiskLevel::Critical
        {
            z.danger_score.max(0.76)
        } else {
            z.danger_score
        };
        let is_direct = include_visible && direct_threat_zone[z.zone_id.index()];
        zone_kernels.push((uv, sigma, intensity, is_direct));
    }
    zone_kernels.sort_by(|a, b| b.2.total_cmp(&a.2));
    zone_kernels.truncate(if include_visible { 4 } else { 6 });
    kernels.extend(zone_kernels);

    let mut grid = [0.0f32; 32 * 32];
    if kernels.is_empty() {
        return grid;
    }

    let ally_base_uv = geom.zones[ally_base.index()].center_uv;
    for gy in 0..32usize {
        let v = (gy as f32 + 0.5) / 32.0;
        for gx in 0..32usize {
            let u = (gx as f32 + 0.5) / 32.0;
            // Never paint threat cloud inside own fountain/highground core
            let db_u = u - ally_base_uv[0];
            let db_v = v - ally_base_uv[1];
            if db_u * db_u + db_v * db_v <= 0.072 * 0.072 {
                continue;
            }
            let mut surv = 1.0f32;
            let mut has_direct_here = false;
            for &(kuv, sig, inten, is_dir) in &kernels {
                let du = u - kuv[0];
                let dv = v - kuv[1];
                let d2 = du * du + dv * dv;
                let cut = sig * 2.35;
                if d2 > cut * cut {
                    continue;
                }
                let contrib = inten * (-0.5 * d2 / (sig * sig)).exp();
                surv *= 1.0 - contrib.clamp(0.0, 0.98);
                if is_dir && d2 <= sig * sig {
                    has_direct_here = true;
                }
            }
            let mut risk = (1.0 - surv).clamp(0.0, 1.0);
            if risk < 0.25 {
                continue;
            }
            if !has_direct_here {
                if !smoke_active && vision_grid.is_uv_visible(u, v) {
                    risk *= 0.56;
                }
                for &tuv in alive_ally_tower_uvs {
                    let tu = u - tuv[0];
                    let tv = v - tuv[1];
                    if tu * tu + tv * tv <= 0.052 * 0.052 {
                        risk *= 0.62;
                        break;
                    }
                }
            }
            grid[gy * 32 + gx] = risk;
        }
    }
    grid
}

fn estimate_zone_approach_secs(
    geom: &MapGeometry742a,
    from_world: [f32; 2],
    target_zone: TacticalZoneId,
    move_speed: f32,
) -> f32 {
    let start = geom.locate_zone(from_world[0], from_world[1]);
    let speed = move_speed.max(250.0);
    let mut dist = [f32::INFINITY; TacticalZoneId::COUNT];
    let mut visited = [false; TacticalZoneId::COUNT];
    dist[start.index()] = {
        let c = geom.zones[start.index()].center_world;
        let dx = from_world[0] - c[0];
        let dy = from_world[1] - c[1];
        (dx * dx + dy * dy).sqrt() / speed
    };

    for _ in 0..TacticalZoneId::COUNT {
        let mut best_idx = None;
        let mut best_dist = f32::INFINITY;
        for idx in 0..TacticalZoneId::COUNT {
            if !visited[idx] && dist[idx] < best_dist {
                best_idx = Some(idx);
                best_dist = dist[idx];
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        if idx == target_zone.index() {
            return best_dist;
        }
        visited[idx] = true;
        for edge in &geom.zones[idx].edges {
            let edge_secs = edge.walk_distance.max(0.0) / speed
                + if edge.via_twin_gate {
                    edge.twin_gate_channel_sec + 1.5
                } else {
                    0.0
                };
            let next = edge.to.index();
            if best_dist + edge_secs < dist[next] {
                dist[next] = best_dist + edge_secs;
            }
        }
    }

    // Fall back to straight-line travel only for a malformed/disconnected graph. Map source
    // validation rejects incomplete lanes and towers, so this should remain a degraded case.
    let target = geom.zones[target_zone.index()].center_world;
    let dx = from_world[0] - target[0];
    let dy = from_world[1] - target[1];
    (dx * dx + dy * dy).sqrt() / speed
}

// ============================================================================
// Offline Replay Ground-Truth Benchmark Evaluator
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplayBenchMetrics {
    pub fog_10s_samples: usize,
    pub fog_10s_top2_hits: usize,
    pub fog_20s_samples: usize,
    pub fog_20s_top2_hits: usize,
    pub fog_30s_samples: usize,
    pub fog_30s_top2_hits: usize,
    pub gank_deaths_observed: usize,
    pub pre_gank_10s_danger_hits: usize,
    pub total_zone_ticks: usize,
    pub red_zone_ticks: usize,
}

impl ReplayBenchMetrics {
    pub fn fog_top2_rate(&self, bucket: u8) -> f32 {
        let (hits, total) = match bucket {
            10 => (self.fog_10s_top2_hits, self.fog_10s_samples),
            20 => (self.fog_20s_top2_hits, self.fog_20s_samples),
            _ => (self.fog_30s_top2_hits, self.fog_30s_samples),
        };
        if total == 0 {
            0.0
        } else {
            hits as f32 / total as f32
        }
    }

    pub fn pre_gank_recall(&self) -> f32 {
        if self.gank_deaths_observed == 0 {
            0.0
        } else {
            self.pre_gank_10s_danger_hits as f32 / self.gank_deaths_observed as f32
        }
    }

    pub fn red_zone_ratio(&self) -> f32 {
        if self.total_zone_ticks == 0 {
            0.0
        } else {
            self.red_zone_ticks as f32 / self.total_zone_ticks as f32
        }
    }
}

/// Evaluates fog trajectory accuracy and pre-gank danger recall against replay Spectator GSI truth.
pub struct ReplayBenchEvaluator {
    my_hero_id: u32,
    was_self_alive: bool,
    recent_self_zone_risks: VecDeque<(i32, TacticalZoneId, RiskLevel)>,
    pub metrics: ReplayBenchMetrics,
}

impl ReplayBenchEvaluator {
    pub fn new(my_hero_id: u32) -> Self {
        Self {
            my_hero_id,
            was_self_alive: true,
            recent_self_zone_risks: VecDeque::with_capacity(32),
            metrics: ReplayBenchMetrics::default(),
        }
    }

    pub fn record_frame(
        &mut self,
        snap: &TacticalSnapshotPayload,
        engine: &TacticalEngine,
        truth: &SpectatorGroundTruth,
        geom: &MapGeometry742a,
    ) {
        if !truth.is_spectator_payload {
            return;
        }
        let clock = snap.clock_time;

        // Track red-zone ratio across non-base zones
        for z in &snap.zones {
            if !matches!(
                z.zone_id,
                TacticalZoneId::RadiantBase | TacticalZoneId::DireBase
            ) {
                self.metrics.total_zone_ticks += 1;
                if matches!(z.risk_level, RiskLevel::Danger | RiskLevel::Critical) {
                    self.metrics.red_zone_ticks += 1;
                }
            }
        }

        // Evaluate fog Top-2 hit rate per missing enemy hero
        for card in &snap.enemies {
            if !card.alive || card.visible_now {
                continue;
            }
            let Some(th) = truth.heroes.get(&card.hero_id) else {
                continue;
            };
            if !th.alive {
                continue;
            }
            let Some(probs) = engine.enemy_zone_probs(card.hero_id) else {
                continue;
            };
            let true_zone = geom.locate_zone(th.xpos, th.ypos);
            let mut ranked: Vec<(TacticalZoneId, f32)> = TacticalZoneId::ALL
                .iter()
                .map(|&z| (z, probs[z.index()]))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let hit_top2 = ranked.iter().take(2).any(|&(z, _)| z == true_zone);

            if (8..15).contains(&card.missing_secs) {
                self.metrics.fog_10s_samples += 1;
                if hit_top2 {
                    self.metrics.fog_10s_top2_hits += 1;
                }
            } else if (15..25).contains(&card.missing_secs) {
                self.metrics.fog_20s_samples += 1;
                if hit_top2 {
                    self.metrics.fog_20s_top2_hits += 1;
                }
            } else if (25..=40).contains(&card.missing_secs) {
                self.metrics.fog_30s_samples += 1;
                if hit_top2 {
                    self.metrics.fog_30s_top2_hits += 1;
                }
            }
        }

        // Evaluate pre-gank 10-second danger recall when local hero dies
        if let Some(self_truth) = truth.heroes.get(&self.my_hero_id) {
            let my_zone = geom.locate_zone(self_truth.xpos, self_truth.ypos);
            let my_risk = snap.zones[my_zone.index()].risk_level;
            self.recent_self_zone_risks
                .push_back((clock, my_zone, my_risk));
            while let Some(&(t, _, _)) = self.recent_self_zone_risks.front() {
                if clock - t > 12 {
                    self.recent_self_zone_risks.pop_front();
                } else {
                    break;
                }
            }
            if self.was_self_alive && !self_truth.alive {
                self.metrics.gank_deaths_observed += 1;
                let warned = self.recent_self_zone_risks.iter().any(|&(t, z, r)| {
                    clock - t <= 10
                        && z == my_zone
                        && matches!(r, RiskLevel::Danger | RiskLevel::Critical)
                });
                if warned {
                    self.metrics.pre_gank_10s_danger_hits += 1;
                }
            }
            self.was_self_alive = self_truth.alive;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::map_data::{
        CampOrigin, CampTier, MapOverviewBounds, NeutralCampAnchor, TacticalZone, TowerAnchor,
        ZoneEdge,
    };
    use crate::types::{FallbackHeroNames, SpectatorHeroTruth};
    use crate::vision::{CreepFrontState, VisionGrid32};

    pub(crate) fn test_geom() -> MapGeometry742a {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -9472.0,
            pos_y: 9472.0,
            scale: 18.5,
            overview_res: 1024.0,
        };
        // Authentic 7.42a VPK 29-micro-zone centers & radii (derived from local maps/dota.vpk)
        let authentic_742a_layout = |id: TacticalZoneId| -> ([f32; 2], f32) {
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
        };
        let mut zones: Vec<TacticalZone> = TacticalZoneId::ALL
            .iter()
            .map(|&id| {
                let ([u, v], radius_world) = authentic_742a_layout(id);
                let cw = overview.uv_to_world(u, v);
                TacticalZone {
                    id,
                    zh_name: id.zh_name().to_string(),
                    owner_side: id.owner_side(),
                    center_world: cw,
                    center_uv: [u, v],
                    radius_world,
                    tower_names: Vec::new(),
                    camp_indices: Vec::new(),
                    is_dead_lane_for: match id {
                        TacticalZoneId::RadiantSafeOuter => Some(Side::Radiant),
                        TacticalZoneId::DireSafeOuter => Some(Side::Dire),
                        _ => None,
                    },
                    edges: Vec::new(),
                }
            })
            .collect();

        // Connect adjacent 29-zone corridors cleanly
        let pairs = [
            (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantMidLane),
            (
                TacticalZoneId::RadiantBase,
                TacticalZoneId::RadiantMainJungle,
            ),
            (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantSafeBack),
            (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantTriangle),
            (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantOffLane),
            (TacticalZoneId::RadiantMidLane, TacticalZoneId::MidRiver),
            (TacticalZoneId::RadiantMidLane, TacticalZoneId::RadiantMainJungle),
            (TacticalZoneId::RadiantMidLane, TacticalZoneId::RadiantTriangle),
            (TacticalZoneId::RadiantMidLane, TacticalZoneId::TopPowerRune),
            (TacticalZoneId::RadiantMidLane, TacticalZoneId::BotPowerRune),
            (
                TacticalZoneId::RadiantMainJungle,
                TacticalZoneId::RadiantMainFront,
            ),
            (
                TacticalZoneId::RadiantMainJungle,
                TacticalZoneId::RadiantSafeBack,
            ),
            (TacticalZoneId::RadiantMainJungle, TacticalZoneId::BotPowerRune),
            (
                TacticalZoneId::RadiantMainFront,
                TacticalZoneId::RadiantSafeOuter,
            ),
            (TacticalZoneId::RadiantMainFront, TacticalZoneId::BotRiverRoshan),
            (TacticalZoneId::RadiantMainFront, TacticalZoneId::RiverFloodedBot),
            (
                TacticalZoneId::RadiantSafeBack,
                TacticalZoneId::RadiantSafeOuter,
            ),
            (TacticalZoneId::RadiantTriangle, TacticalZoneId::RadiantOffLane),
            (TacticalZoneId::RadiantTriangle, TacticalZoneId::TopPowerRune),
            (TacticalZoneId::RadiantTriangle, TacticalZoneId::TopRiverRoshan),
            (TacticalZoneId::RadiantOffLane, TacticalZoneId::RadiantOffOuter),
            (TacticalZoneId::RadiantOffLane, TacticalZoneId::TopLaneMidpoint),
            (TacticalZoneId::RadiantSafeOuter, TacticalZoneId::BotLaneMidpoint),
            (TacticalZoneId::RadiantSafeOuter, TacticalZoneId::RadiantTormentor),
            (TacticalZoneId::DireBase, TacticalZoneId::DireMidLane),
            (TacticalZoneId::DireBase, TacticalZoneId::DireMainJungle),
            (TacticalZoneId::DireBase, TacticalZoneId::DireSafeBack),
            (TacticalZoneId::DireBase, TacticalZoneId::DireTriangle),
            (TacticalZoneId::DireBase, TacticalZoneId::DireOffLane),
            (TacticalZoneId::DireMidLane, TacticalZoneId::MidRiver),
            (TacticalZoneId::DireMidLane, TacticalZoneId::DireMainJungle),
            (TacticalZoneId::DireMidLane, TacticalZoneId::DireTriangle),
            (TacticalZoneId::DireMidLane, TacticalZoneId::TopPowerRune),
            (TacticalZoneId::DireMidLane, TacticalZoneId::BotPowerRune),
            (TacticalZoneId::DireMainJungle, TacticalZoneId::DireMainFront),
            (TacticalZoneId::DireMainJungle, TacticalZoneId::DireSafeBack),
            (TacticalZoneId::DireMainJungle, TacticalZoneId::TopPowerRune),
            (TacticalZoneId::DireMainFront, TacticalZoneId::DireSafeOuter),
            (TacticalZoneId::DireMainFront, TacticalZoneId::TopRiverRoshan),
            (TacticalZoneId::DireMainFront, TacticalZoneId::RiverFloodedMid),
            (TacticalZoneId::DireSafeBack, TacticalZoneId::DireSafeOuter),
            (TacticalZoneId::DireTriangle, TacticalZoneId::DireOffLane),
            (TacticalZoneId::DireTriangle, TacticalZoneId::BotPowerRune),
            (TacticalZoneId::DireTriangle, TacticalZoneId::BotRiverRoshan),
            (TacticalZoneId::DireOffLane, TacticalZoneId::DireOffOuter),
            (TacticalZoneId::DireOffLane, TacticalZoneId::BotLaneMidpoint),
            (TacticalZoneId::DireSafeOuter, TacticalZoneId::TopLaneMidpoint),
            (TacticalZoneId::DireSafeOuter, TacticalZoneId::DireTormentor),
            (TacticalZoneId::TopRiverRoshan, TacticalZoneId::TopPowerRune),
            (TacticalZoneId::TopPowerRune, TacticalZoneId::MidRiver),
            (TacticalZoneId::MidRiver, TacticalZoneId::BotPowerRune),
            (TacticalZoneId::BotPowerRune, TacticalZoneId::BotRiverRoshan),
            (TacticalZoneId::TopRiverRoshan, TacticalZoneId::RiverFloodedMid),
            (TacticalZoneId::BotRiverRoshan, TacticalZoneId::RiverFloodedBot),
        ];
        for (a, b) in pairs {
            zones[a.index()].edges.push(ZoneEdge {
                to: b,
                walk_distance: 2200.0,
                via_twin_gate: false,
                twin_gate_channel_sec: 0.0,
            });
            zones[b.index()].edges.push(ZoneEdge {
                to: a,
                walk_distance: 2200.0,
                via_twin_gate: false,
                twin_gate_channel_sec: 0.0,
            });
        }

        let camps = vec![
            NeutralCampAnchor {
                entity_name: "rad_tri_anc".to_string(),
                world_x: zones[TacticalZoneId::RadiantTriangle.index()].center_world[0],
                world_y: zones[TacticalZoneId::RadiantTriangle.index()].center_world[1],
                uv: zones[TacticalZoneId::RadiantTriangle.index()].center_uv,
                base_tier: CampTier::Ancient,
                origin: CampOrigin::Ancient,
                zone_id: TacticalZoneId::RadiantTriangle,
                base_expected_gold: 175.0,
                base_expected_xp: 280.0,
                avg_creep_count: 3.0,
                pull_second: 53,
            },
            NeutralCampAnchor {
                entity_name: "rad_safe_camp".to_string(),
                world_x: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[0],
                world_y: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[1],
                uv: zones[TacticalZoneId::RadiantSafeOuter.index()].center_uv,
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantSafeOuter,
                base_expected_gold: 108.0,
                base_expected_xp: 165.0,
                avg_creep_count: 2.3,
                pull_second: 54,
            },
        ];
        zones[TacticalZoneId::RadiantTriangle.index()]
            .camp_indices
            .push(0);
        zones[TacticalZoneId::RadiantSafeOuter.index()]
            .camp_indices
            .push(1);

        let towers = vec![TowerAnchor {
            entity_name: "dota_goodguys_tower1_bot".to_string(),
            side: Side::Radiant,
            lane: 2,
            tier: 1,
            world_x: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[0],
            world_y: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[1],
            uv: zones[TacticalZoneId::RadiantSafeOuter.index()].center_uv,
            zone_id: TacticalZoneId::RadiantSafeOuter,
        }];
        zones[TacticalZoneId::RadiantSafeOuter.index()]
            .tower_names
            .push("dota_goodguys_tower1_bot".to_string());

        MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: crate::map_data::MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers,
            camps,
            objectives: Vec::new(),
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::from([(2, 315.0), (17, 285.0), (26, 290.0), (94, 275.0)]),
            grid_nav: None,
        }
    }

    fn empty_minimap_frame() -> MinimapFrameResult {
        MinimapFrameResult {
            detections: Vec::new(),
            anonymous_enemy_clusters: Vec::new(),
            ally_core_positions: Vec::new(),
            outer_tower_alive: HashMap::new(),
            creep_fronts: [
                CreepFrontState {
                    lane: 0,
                    ..Default::default()
                },
                CreepFrontState {
                    lane: 1,
                    ..Default::default()
                },
                CreepFrontState {
                    lane: 2,
                    ..Default::default()
                },
            ],
            vision_grid: VisionGrid32::default(),
            camera_box_uv: None,
            camp_icon_probes: Vec::new(),
            zone_crowded_enemy_floor: [0; TacticalZoneId::COUNT],
        }
    }

    #[test]
    fn embedded_742a_priors_load_and_validate_patch() {
        let priors = TacticalPriorsCatalog::load_embedded().expect("load 7.42a priors");
        assert_eq!(priors.patch, "7.42a");
        assert!(priors.key_items.len() >= 50);
        assert!(
            priors.heroes.len() >= 128,
            "all 128 Dota 2 7.42a heroes must have explicit tactical priors, found {}",
            priors.heroes.len()
        );
        let unique_ids: std::collections::HashSet<u32> =
            priors.heroes.iter().map(|h| h.hero_id).collect();
        assert_eq!(
            unique_ids.len(),
            priors.heroes.len(),
            "duplicate hero_id in tactical_priors_7.42a.json"
        );
        let valid_items: std::collections::HashSet<&str> =
            priors.key_items.iter().map(|k| k.slug.as_str()).collect();
        for h in &priors.heroes {
            assert!(
                (0.3..=1.6).contains(&h.base_catch_score),
                "out-of-range catch score for hero {}",
                h.hero_id
            );
            assert!(
                (0.3..=1.6).contains(&h.base_burst_score),
                "out-of-range burst score for hero {}",
                h.hero_id
            );
            assert!(
                (-1.0..=1.0).contains(&h.farm_vs_gank_bias),
                "out-of-range farm_vs_gank_bias for hero {}",
                h.hero_id
            );
            for slug in &h.signature_items {
                assert!(
                    valid_items.contains(slug.as_str()),
                    "unknown signature item '{}' on hero {}",
                    slug,
                    h.hero_id
                );
            }
        }
    }

    #[test]
    fn confirmed_blink_raises_danger_and_self_bkb_mitigates_orchid_threat() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let mut item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (94, Position::Safe),        // Medusa
            (17, Position::Mid),         // Storm
            (2, Position::Off),          // Axe
            (26, Position::SoftSupport), // Lion
            (5, Position::HardSupport),  // CM
        ];
        for &(hid, pos) in &roster {
            let prof = priors.profile_for(hid, pos);
            item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
        }

        let mut engine_vuln = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
        let mut engine_bkb = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let hero_db = FallbackHeroNames;
        let mm = empty_minimap_frame();
        let clock = LiveMapClockState {
            clock_time: 900,
            daytime: true,
            ..Default::default()
        };

        // Storm visible in MidRiver with confirmed Orchid
        item_store.apply_inspection_snapshot(17, &["orchid".to_string()], 890);
        let mut tracked = HashMap::new();
        let mut storm = TrackedEnemyMotion::new(17);
        storm.visible_now = true;
        storm.last_seen_uv = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_uv);
        storm.last_seen_world = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_world);
        storm.last_seen_zone = Some(TacticalZoneId::MidRiver);
        storm.last_seen_clock = Some(900);
        tracked.insert(17, storm);

        let vulnerable_self = SelfLiveHeroState {
            alive: true,
            health_percent: 70,
            has_bkb: false,
            has_dispel: false,
            has_escape_item: false,
            ..Default::default()
        };
        let bkb_self = SelfLiveHeroState {
            alive: true,
            health_percent: 95,
            has_bkb: true,
            has_dispel: true,
            has_escape_item: true,
            ..Default::default()
        };

        let snap_vuln = engine_vuln.evaluate_tick(
            &geom,
            &clock,
            &vulnerable_self,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let snap_bkb = engine_bkb.evaluate_tick(
            &geom,
            &clock,
            &bkb_self,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        let d_vuln = snap_vuln.zones[TacticalZoneId::MidRiver.index()].danger_score;
        let d_bkb = snap_bkb.zones[TacticalZoneId::MidRiver.index()].danger_score;
        assert!(
            d_vuln > d_bkb + 0.08,
            "Self BKB+dispel should meaningfully reduce Orchid danger: vuln={d_vuln:.3} vs bkb={d_bkb:.3}"
        );
        // Verify temporal EMA smoothing interpolates smoothly across consecutive ticks
        let snap_bkb_after_vuln = engine_vuln.evaluate_tick(
            &geom,
            &clock,
            &bkb_self,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let d_smooth = snap_bkb_after_vuln.zones[TacticalZoneId::MidRiver.index()].danger_score;
        assert!(
            d_smooth < d_vuln && d_smooth > d_bkb,
            "EMA smoothing should interpolate smoothly between ticks: vuln={d_vuln:.3}, smooth={d_smooth:.3}, bkb={d_bkb:.3}"
        );
    }

    #[test]
    fn hunt_mode_ranks_isolated_carry_above_grouped_enemies_and_triggers_smoke_alert() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let mut item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (94, Position::Safe),        // Medusa isolated in DireTriangle
            (17, Position::Mid),         // Storm missing 18s
            (2, Position::Off),          // Axe missing 18s
            (26, Position::SoftSupport), // Lion missing 18s
            (5, Position::HardSupport),  // CM dead
        ];
        for &(hid, pos) in &roster {
            let prof = priors.profile_for(hid, pos);
            item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
        }
        item_store.apply_inspection_snapshot(94, &["manta".to_string()], 1000);

        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let hero_db = FallbackHeroNames;
        let mm = empty_minimap_frame();
        let clock = LiveMapClockState {
            clock_time: 1020,
            daytime: true,
            ..Default::default()
        };
        let self_hero = SelfLiveHeroState {
            alive: true,
            health_percent: 100,
            ..Default::default()
        };

        let mut tracked = HashMap::new();
        // Medusa spotted alone in DireTriangle
        let mut medusa = TrackedEnemyMotion::new(94);
        medusa.visible_now = true;
        medusa.last_seen_uv = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_uv);
        medusa.last_seen_world =
            Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
        medusa.last_seen_zone = Some(TacticalZoneId::DireTriangle);
        medusa.last_seen_clock = Some(1020);
        tracked.insert(94, medusa);

        // Storm + Axe + Lion all missing for 18s -> triggers Smoke alert!
        for hid in [17u32, 2, 26] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.visible_now = false;
            m.last_seen_uv = Some(geom.zones[TacticalZoneId::TopLaneMidpoint.index()].center_uv);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::TopLaneMidpoint.index()].center_world);
            m.last_seen_zone = Some(TacticalZoneId::TopLaneMidpoint);
            m.last_seen_clock = Some(1002);
            m.missing_secs = 18.0;
            tracked.insert(hid, m);
        }
        let mut cm = TrackedEnemyMotion::new(5);
        cm.alive = false;
        tracked.insert(5, cm);

        let snap = engine.evaluate_tick(
            &geom,
            &clock,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        );

        assert!(matches!(
            snap.smoke_risk,
            RiskLevel::Danger | RiskLevel::Critical
        ));
        assert!(!snap.global_alerts.is_empty());
        let top_hunt = snap.hunt_targets.first().expect("should have hunt target");
        assert_eq!(top_hunt.hero_id, 94);
        assert_eq!(top_hunt.primary_zone, TacticalZoneId::DireTriangle);
        assert!(top_hunt.defensive_items.iter().any(|s| s.contains("分身✓")));

        // Verify ReplayBenchEvaluator tracks pre-gank recall cleanly
        let mut bench = ReplayBenchEvaluator::new(1);
        let mut truth = SpectatorGroundTruth {
            is_spectator_payload: true,
            heroes: HashMap::new(),
        };
        let d_pos = geom.zones[TacticalZoneId::DireTriangle.index()].center_world;
        truth.heroes.insert(
            1,
            SpectatorHeroTruth {
                hero_id: 1,
                side: Some(Side::Radiant),
                xpos: d_pos[0],
                ypos: d_pos[1],
                alive: true,
                level: 14,
                item_slugs: vec![],
                ..Default::default()
            },
        );
        bench.record_frame(&snap, &engine, &truth, &geom);
        assert!(bench.metrics.total_zone_ticks > 0);
    }

    #[test]
    fn intent3_gank_converges_on_exposed_ally_core_from_minimap() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (94, Position::Safe),
            (17, Position::Mid),
            (2, Position::Off),
            (26, Position::SoftSupport),
            (5, Position::HardSupport),
        ];
        let hero_db = FallbackHeroNames;
        let mut engine_exposed = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
        let mut engine_calm = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);

        // Local player is safe in RadiantBase; an allied Pos 1 core is isolated in BotLaneMidpoint!
        let self_hero = SelfLiveHeroState {
            hero_id: Some(10),
            alive: true,
            has_pos: true,
            xpos: geom.zones[TacticalZoneId::RadiantBase.index()].center_world[0],
            ypos: geom.zones[TacticalZoneId::RadiantBase.index()].center_world[1],
            health_percent: 100,
            ..Default::default()
        };
        let mut mm_exposed = empty_minimap_frame();
        mm_exposed.ally_core_positions.push((
            1,
            geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world,
        ));
        let mm_calm = empty_minimap_frame();

        // Storm + Axe + Lion last seen in DireOffLane (1 hop from BotLaneMidpoint), then fogged 14s
        let mut tracked_vis = HashMap::new();
        for hid in [17u32, 2, 26] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::DireOffLane);
            m.last_seen_world = Some(geom.zones[TacticalZoneId::DireOffLane.index()].center_world);
            m.last_seen_clock = Some(900);
            tracked_vis.insert(hid, m);
        }
        let c0 = LiveMapClockState {
            clock_time: 900,
            daytime: true,
            ..Default::default()
        };
        engine_exposed.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm_exposed,
            &tracked_vis,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        engine_calm.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm_calm,
            &tracked_vis,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        let mut tracked_fog = tracked_vis;
        let mut last_snap_exp = None;
        let mut last_snap_calm = None;
        for step in 1..=14 {
            for m in tracked_fog.values_mut() {
                m.visible_now = false;
                m.missing_secs = step as f32;
            }
            let c = LiveMapClockState {
                clock_time: 900 + step,
                daytime: true,
                ..Default::default()
            };
            last_snap_exp = Some(engine_exposed.evaluate_tick(
                &geom,
                &c,
                &self_hero,
                &mm_exposed,
                &tracked_fog,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            ));
            last_snap_calm = Some(engine_calm.evaluate_tick(
                &geom,
                &c,
                &self_hero,
                &mm_calm,
                &tracked_fog,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            ));
        }

        let bot_danger_exp = last_snap_exp
            .unwrap()
            .zones
            .iter()
            .find(|z| z.zone_id == TacticalZoneId::BotLaneMidpoint)
            .unwrap()
            .danger_score;
        let bot_danger_calm = last_snap_calm
            .unwrap()
            .zones
            .iter()
            .find(|z| z.zone_id == TacticalZoneId::BotLaneMidpoint)
            .unwrap()
            .danger_score;
        let gank_exp = engine_exposed.enemy_intent_shares(17).unwrap()[INTENT_GANK];
        let gank_calm = engine_calm.enemy_intent_shares(17).unwrap()[INTENT_GANK];
        assert!(
            bot_danger_exp > bot_danger_calm + 0.03 && gank_exp > gank_calm + 0.04,
            "exposed ally core on minimap should increase Gank intent & target-zone danger: danger={bot_danger_exp:.3} vs {bot_danger_calm:.3}, gank={gank_exp:.3} vs {gank_calm:.3}"
        );
    }

    #[test]
    fn calibrated_gbdt_negative_vision_suppresses_warded_zone_presence() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(17, Position::Mid)];
        let hero_db = FallbackHeroNames;
        let mut engine_dark = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
        let mut engine_warded = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let self_hero = SelfLiveHeroState::default();

        let mm_dark = empty_minimap_frame();
        let mut mm_warded = empty_minimap_frame();
        let mid_c = geom.zones[TacticalZoneId::MidRiver.index()].center_world;
        mm_warded
            .vision_grid
            .mark_world_circle(&geom.overview, mid_c[0], mid_c[1], 2400.0);

        let mut tracked = HashMap::new();
        let mut storm = TrackedEnemyMotion::new(17);
        storm.visible_now = true;
        storm.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
        storm.last_seen_world =
            Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_world);
        storm.last_seen_clock = Some(700);
        tracked.insert(17, storm);

        let c0 = LiveMapClockState {
            clock_time: 700,
            daytime: true,
            ..Default::default()
        };
        engine_dark.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm_dark,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        engine_warded.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm_warded,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        let m = tracked.get_mut(&17).unwrap();
        m.visible_now = false;
        m.missing_secs = 12.0;
        let c1 = LiveMapClockState {
            clock_time: 712,
            daytime: true,
            ..Default::default()
        };
        engine_dark.evaluate_tick(
            &geom,
            &c1,
            &self_hero,
            &mm_dark,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        engine_warded.evaluate_tick(
            &geom,
            &c1,
            &self_hero,
            &mm_warded,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        let p_dark = engine_dark.enemy_zone_probs(17).unwrap()[TacticalZoneId::MidRiver.index()];
        let p_warded =
            engine_warded.enemy_zone_probs(17).unwrap()[TacticalZoneId::MidRiver.index()];
        assert!(
            p_warded < p_dark * 0.70,
            "ally negative vision in MidRiver must substantially reduce predicted presence: warded={p_warded:.3} vs dark={p_dark:.3}"
        );
    }

    #[test]
    fn intent3_shadow_support_tracks_visible_enemy_core_and_raises_counter_gank_risk() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (94, Position::Safe),        // Medusa pushing RadiantSafeOuter visibly
            (26, Position::SoftSupport), // Lion disappeared 1 hop behind in BotLaneMidpoint
            (5, Position::HardSupport),  // CM also disappeared nearby in BotLaneMidpoint
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();
        let self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[0],
            ypos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[1],
            health_percent: 100,
            ..Default::default()
        };

        let mut tracked = HashMap::new();
        let mut medusa = TrackedEnemyMotion::new(94);
        medusa.visible_now = true;
        medusa.last_seen_zone = Some(TacticalZoneId::RadiantSafeOuter);
        medusa.last_seen_world =
            Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);
        medusa.last_seen_clock = Some(1000);
        tracked.insert(94, medusa);

        for hid in [26u32, 5] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::BotLaneMidpoint);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world);
            m.last_seen_clock = Some(1000);
            tracked.insert(hid, m);
        }
        let c0 = LiveMapClockState {
            clock_time: 1000,
            daytime: true,
            ..Default::default()
        };
        engine.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        );

        let mut last_snap = None;
        for step in 1..=14 {
            for hid in [26u32, 5] {
                let m = tracked.get_mut(&hid).unwrap();
                m.visible_now = false;
                m.missing_secs = step as f32;
            }
            tracked.get_mut(&94).unwrap().last_seen_clock = Some(1000 + step);
            let c = LiveMapClockState {
                clock_time: 1000 + step,
                daytime: true,
                ..Default::default()
            };
            last_snap = Some(engine.evaluate_tick(
                &geom,
                &c,
                &self_hero,
                &mm,
                &tracked,
                &item_store,
                &hero_db,
                TacticalHudMode::Hunt,
                true,
            ));
        }
        let lion_shadow = engine.enemy_intent_shares(26).unwrap()[INTENT_SHADOW];
        let probs_26 = engine.enemy_zone_probs(26).unwrap();
        let lion_local = probs_26[TacticalZoneId::BotLaneMidpoint.index()]
            + probs_26[TacticalZoneId::RadiantSafeOuter.index()]
            + probs_26[TacticalZoneId::RiverFloodedBot.index()]
            + probs_26[TacticalZoneId::DireOffLane.index()];
        assert!(
            lion_shadow >= 0.45 && lion_local >= 0.65,
            "missing support behind visible pushing carry should hold high Shadow intent: shadow={lion_shadow:.3}, local={lion_local:.3}"
        );
        let snap = last_snap.unwrap();
        let med_rec = snap
            .hunt_targets
            .iter()
            .find(|r| r.hero_id == 94)
            .expect("medusa hunt rec");
        assert!(
            matches!(
                med_rec.counter_gank_risk,
                RiskLevel::Danger | RiskLevel::Critical
            ),
            "shadowing supports behind pushing carry should raise counter-gank risk: {:?}",
            med_rec.counter_gank_risk
        );
    }

    #[test]
    fn reachability_cone_blocks_impossible_cross_map_leak_for_dire_top_lich() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (31, Position::HardSupport), // Lich (normal ms, no global TP)
            (94, Position::Safe),
            (17, Position::Mid),
            (2, Position::Off),
            (26, Position::SoftSupport),
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[0],
            ypos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[1],
            health_percent: 60,
            ..Default::default()
        };

        // Light up Dire top (`DireSafeOuter` & `DireBase`) while leaving RadiantMainJungle dark
        let mut mm = empty_minimap_frame();
        for gy in 0..10 {
            for gx in 12..32 {
                mm.vision_grid.visible[gy * 32 + gx] = true;
            }
        }
        // Dire outer towers destroyed (mid-late game near Dire high ground)
        let mut tracked = HashMap::new();
        let mut lich = TrackedEnemyMotion::new(31);
        lich.visible_now = true;
        lich.last_seen_zone = Some(TacticalZoneId::DireSafeOuter);
        // Near Dire top high ground (east side of DireSafeOuter)
        lich.last_seen_world = Some([2200.0, 5000.0]);
        lich.last_seen_uv = Some(geom.overview.world_to_uv(2200.0, 5000.0));
        lich.last_seen_clock = Some(1500);
        tracked.insert(31, lich);

        // Keep other 4 enemies dead so ONLY Lich is active
        for hid in [94u32, 17, 2, 26] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = false;
            tracked.insert(hid, m);
        }

        let c0 = LiveMapClockState {
            clock_time: 1500,
            daytime: true,
            ..Default::default()
        };
        engine.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        // Even while visible at DireSafeOuter, Twin Gate must NEVER smear Lich onto RadiantSafeOuter!
        let p_rad_safe_vis =
            engine.enemy_zone_probs(31).unwrap()[TacticalZoneId::RadiantSafeOuter.index()];
        assert_eq!(
            p_rad_safe_vis, 0.0,
            "visible Lich at Dire top must have 0.0 mass at RadiantSafeOuter"
        );

        // Lich vanishes for 1..10 seconds near Dire top high ground
        for step in 1..=10 {
            let m = tracked.get_mut(&31).unwrap();
            m.visible_now = false;
            m.missing_secs = step as f32;
            let c = LiveMapClockState {
                clock_time: 1500 + step,
                daytime: true,
                ..Default::default()
            };
            let snap = engine.evaluate_tick(
                &geom,
                &c,
                &self_hero,
                &mm,
                &tracked,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            );
            let probs = engine.enemy_zone_probs(31).unwrap();
            assert_eq!(
                probs[TacticalZoneId::RadiantMainJungle.index()],
                0.0,
                "at missing={step}s Lich from Dire top high ground cannot physically reach RadiantMainJungle"
            );
            assert_eq!(
                probs[TacticalZoneId::RadiantSafeOuter.index()],
                0.0,
                "at missing={step}s Lich from Dire top high ground cannot physically reach RadiantSafeOuter via Twin Gate"
            );
            assert_ne!(
                snap.zones[TacticalZoneId::RadiantMainJungle.index()].top_threat_hero,
                Some(31),
                "RadiantMainJungle danger label must never blame unreachable Lich at {step}s"
            );
        }
    }

    #[test]
    fn spectator_full_vision_preserves_local_belief_without_dark_corner_collapse() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(31, Position::HardSupport)];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let self_hero = SelfLiveHeroState::default();

        // Simulate Spectator "Both Teams" full-map vision (almost every cell lit except bottom corner)
        let mut mm = empty_minimap_frame();
        for idx in 0..mm.vision_grid.visible.len() {
            mm.vision_grid.visible[idx] = true;
        }
        for gy in 24..32 {
            for gx in 0..10 {
                mm.vision_grid.visible[gy * 32 + gx] = false;
            }
        }

        let mut tracked = HashMap::new();
        let mut lich = TrackedEnemyMotion::new(31);
        lich.visible_now = true;
        lich.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
        lich.last_seen_world =
            Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_world);
        lich.last_seen_clock = Some(800);
        tracked.insert(31, lich);

        let c0 = LiveMapClockState {
            clock_time: 800,
            daytime: true,
            ..Default::default()
        };
        engine.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        for step in 1..=6 {
            let m = tracked.get_mut(&31).unwrap();
            m.visible_now = false;
            m.missing_secs = step as f32;
            let c = LiveMapClockState {
                clock_time: 800 + step,
                daytime: true,
                ..Default::default()
            };
            engine.evaluate_tick(
                &geom,
                &c,
                &self_hero,
                &mm,
                &tracked,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            );
        }
        let probs = engine.enemy_zone_probs(31).unwrap();
        let local_dire = probs[TacticalZoneId::DireMainJungle.index()]
            + probs[TacticalZoneId::DireMainFront.index()]
            + probs[TacticalZoneId::DireSafeBack.index()]
            + probs[TacticalZoneId::DireSafeOuter.index()]
            + probs[TacticalZoneId::DireMidLane.index()]
            + probs[TacticalZoneId::DireBase.index()]
            + probs[TacticalZoneId::TopPowerRune.index()]
            + probs[TacticalZoneId::TopLaneMidpoint.index()]
            + probs[TacticalZoneId::MidRiver.index()];
        assert!(
            local_dire > 0.85,
            "full-map spectator vision must not collapse probability into a dark distant corner: local_dire={local_dire:.3}"
        );
    }

    #[test]
    fn minimap_arrow_heading_steers_fog_diffusion_without_displacement_velocity() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(31, Position::HardSupport)];
        let hero_db = FallbackHeroNames;
        let mut engine_west = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
        let mut engine_south = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();
        let self_hero = SelfLiveHeroState::default();

        // Start in DireMainJungle with ZERO displacement velocity (brief 1-frame ward flash!),
        // differing ONLY in the minimap arrow facing direction:
        // - West/NW toward DireMainFront vs South toward DireMidLane (both 1-hop neighbors).
        let origin = geom.zones[TacticalZoneId::DireMainJungle.index()].center_world;
        let to_front = geom.zones[TacticalZoneId::DireMainFront.index()].center_world;
        let to_mid = geom.zones[TacticalZoneId::DireMidLane.index()].center_world;
        let norm2 = |a: [f32; 2], b: [f32; 2]| {
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let d = (dx * dx + dy * dy).sqrt().max(1.0);
            [dx / d, dy / d]
        };

        let make_track = |heading: [f32; 2]| {
            let mut m = TrackedEnemyMotion::new(31);
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
            m.last_seen_world = Some(origin);
            m.last_seen_clock = Some(700);
            m.velocity_world_per_sec = [0.0, 0.0];
            m.last_facing_world = Some(heading);
            m.last_facing_confidence = 0.88;
            let mut map = HashMap::new();
            map.insert(31, m);
            map
        };

        let mut t_west = make_track(norm2(origin, to_front));
        let mut t_south = make_track(norm2(origin, to_mid));
        let c0 = LiveMapClockState {
            clock_time: 700,
            daytime: true,
            ..Default::default()
        };
        engine_west.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm,
            &t_west,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        engine_south.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm,
            &t_south,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        for step in 1..=8 {
            for t in [&mut t_west, &mut t_south] {
                let m = t.get_mut(&31).unwrap();
                m.visible_now = false;
                m.missing_secs = step as f32;
            }
            let c = LiveMapClockState {
                clock_time: 700 + step,
                daytime: true,
                ..Default::default()
            };
            engine_west.evaluate_tick(
                &geom,
                &c,
                &self_hero,
                &mm,
                &t_west,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            );
            engine_south.evaluate_tick(
                &geom,
                &c,
                &self_hero,
                &mm,
                &t_south,
                &item_store,
                &hero_db,
                TacticalHudMode::Farm,
                true,
            );
        }

        let pw = engine_west.enemy_zone_probs(31).unwrap();
        let ps = engine_south.enemy_zone_probs(31).unwrap();
        assert!(
            pw[TacticalZoneId::DireMainFront.index()]
                > ps[TacticalZoneId::DireMainFront.index()] + 0.03
                && pw[TacticalZoneId::DireMainFront.index()]
                    > ps[TacticalZoneId::DireMainFront.index()] * 1.5,
            "arrow pointing to DireMainFront should steer mass there (>1.5x and +0.03): {:.3} vs {:.3}",
            pw[TacticalZoneId::DireMainFront.index()],
            ps[TacticalZoneId::DireMainFront.index()]
        );
        assert!(
            ps[TacticalZoneId::DireMidLane.index()] > pw[TacticalZoneId::DireMidLane.index()] + 0.03,
            "arrow pointing to DireMidLane should steer mass there: {:.3} vs {:.3}",
            ps[TacticalZoneId::DireMidLane.index()],
            pw[TacticalZoneId::DireMidLane.index()]
        );
    }

    #[test]
    fn all_five_enemies_bot_keeps_top_triangle_safe_and_never_marks_it_danger() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        // Include a global hero (Spirit Breaker = 71) + 4 other enemies ALL visibly on Bot Lane!
        let roster = vec![
            (18, Position::Safe),        // Sven
            (17, Position::Mid),         // Storm
            (71, Position::Off),         // Spirit Breaker (GlobalCharge)
            (26, Position::SoftSupport), // Lion
            (31, Position::HardSupport), // Lich
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame(); // Top Triangle is completely dark & unwarded!
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[0],
            ypos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[1],
            health_percent: 100,
            ..Default::default()
        };

        let mut tracked = HashMap::new();
        for &(hid, _) in &roster {
            let mut m = TrackedEnemyMotion::new(hid);
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::BotLaneMidpoint);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world);
            m.last_seen_uv = Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_uv);
            m.last_seen_clock = Some(1200);
            tracked.insert(hid, m);
        }

        let clock = LiveMapClockState {
            clock_time: 1200,
            daytime: true,
            ..Default::default()
        };
        let snap = engine.evaluate_tick(
            &geom,
            &clock,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let top_tri = &snap.zones[TacticalZoneId::RadiantTriangle.index()];
        assert_eq!(
            top_tri.risk_level,
            RiskLevel::Safe,
            "Radiant Top Triangle must be Safe when all 5 enemies are on Bot Lane: danger={:.3}",
            top_tri.danger_score
        );
        assert!(
            !snap.top_danger_zones.contains(&TacticalZoneId::RadiantTriangle),
            "Radiant Top Triangle must NEVER be in top_danger_zones when all 5 enemies are Bot: {:?}",
            snap.top_danger_zones
        );
        assert!(
            snap.top_danger_zones
                .contains(&TacticalZoneId::BotLaneMidpoint),
            "BotLaneMidpoint where all 5 enemies are fighting must be a danger zone: {:?}",
            snap.top_danger_zones
        );
    }

    #[test]
    fn stacked_bot_teamfight_cluster_suppresses_false_smoke_and_unseen_triangle_danger() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (18, Position::Safe),
            (17, Position::Mid),
            (2, Position::Off),
            (26, Position::SoftSupport),
            (31, Position::HardSupport),
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[0],
            ypos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[1],
            health_percent: 100,
            ..Default::default()
        };

        // Only 2 enemy faces recognized on Bot Lane (3 teammates overlapped underneath),
        // while `zone_crowded_enemy_floor` reports >=4 enemies stacked at BotLaneMidpoint!
        let mut mm = empty_minimap_frame();
        mm.zone_crowded_enemy_floor[TacticalZoneId::BotLaneMidpoint.index()] = 4;

        let mut tracked = HashMap::new();
        for hid in [18u32, 17] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::BotLaneMidpoint);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world);
            m.last_seen_clock = Some(1000);
            tracked.insert(hid, m);
        }
        // Remaining 3 heroes are occluded (never seen yet or stale missing 20s)
        let mut m_unseen = TrackedEnemyMotion::new(2);
        m_unseen.visible_now = false;
        tracked.insert(2, m_unseen);
        for hid in [26u32, 31] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.visible_now = false;
            m.last_seen_zone = Some(TacticalZoneId::DireTriangle);
            m.last_seen_world = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
            m.last_seen_clock = Some(980);
            m.missing_secs = 20.0;
            tracked.insert(hid, m);
        }

        let clock = LiveMapClockState {
            clock_time: 1000,
            daytime: true,
            ..Default::default()
        };
        let snap = engine.evaluate_tick(
            &geom,
            &clock,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert_eq!(
            snap.smoke_risk,
            RiskLevel::Safe,
            "4-man crowded Bot fight must suppress bogus 3-missing smoke alert"
        );
        assert!(
            !snap
                .top_danger_zones
                .contains(&TacticalZoneId::RadiantTriangle),
            "Top Triangle must NEVER be marked danger during a crowded Bot fight: {:?}",
            snap.top_danger_zones
        );
    }

    #[test]
    fn hunt_mode_primary_zone_hysteresis_prevents_one_second_ping_pong() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(18, Position::Safe)]; // Sven
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: 0.0,
            ypos: 0.0,
            health_percent: 100,
            ..Default::default()
        };

        let mut tracked = HashMap::new();
        let mut sven = TrackedEnemyMotion::new(18);
        sven.visible_now = false;
        sven.last_seen_zone = Some(TacticalZoneId::RadiantSafeOuter);
        sven.last_seen_world =
            Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);
        sven.last_seen_clock = Some(900);
        sven.missing_secs = 8.0;
        tracked.insert(18, sven);

        let enemy_tower_in_zone = [false; TacticalZoneId::COUNT];
        // Tick 1: Sven slightly higher in bottom-right (`RadiantSafeOuter` 42% vs top-left `DireSafeOuter` 40%)
        engine.enemies[0].zone_probs = [0.0; TacticalZoneId::COUNT];
        engine.enemies[0].zone_probs[TacticalZoneId::RadiantSafeOuter.index()] = 0.42;
        engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.40;
        let r1 = engine.score_hunt_targets(
            &geom,
            &enemy_tower_in_zone,
            &self_hero,
            &tracked,
            &item_store,
            &hero_db,
        );
        assert_eq!(r1[0].primary_zone, TacticalZoneId::RadiantSafeOuter);

        // Tick 2: Small 3% fluctuation (`DireSafeOuter` 42% vs `RadiantSafeOuter` 39%) -> MUST hold!
        engine.enemies[0].zone_probs[TacticalZoneId::RadiantSafeOuter.index()] = 0.39;
        engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.42;
        let r2 = engine.score_hunt_targets(
            &geom,
            &enemy_tower_in_zone,
            &self_hero,
            &tracked,
            &item_store,
            &hero_db,
        );
        assert_eq!(
            r2[0].primary_zone,
            TacticalZoneId::RadiantSafeOuter,
            "small probability fluctuation must not ping-pong Hunt reticle across map"
        );

        // Tick 3: Clear lead (> +12% margin: `DireSafeOuter` 52% vs `RadiantSafeOuter` 32%) -> switches cleanly!
        engine.enemies[0].zone_probs[TacticalZoneId::RadiantSafeOuter.index()] = 0.32;
        engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.52;
        let r3 = engine.score_hunt_targets(
            &geom,
            &enemy_tower_in_zone,
            &self_hero,
            &tracked,
            &item_store,
            &hero_db,
        );
        assert_eq!(r3[0].primary_zone, TacticalZoneId::DireSafeOuter);
    }

    #[test]
    fn visible_hunt_target_omits_percentage_and_recent_fog_stays_near_last_seen_uv() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(18, Position::Safe)]; // Sven
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: 0.0,
            ypos: 0.0,
            health_percent: 100,
            ..Default::default()
        };

        // Sven visible on edge of DireTriangle (offset from zone center_uv!)
        let center_uv = geom.zones[TacticalZoneId::DireTriangle.index()].center_uv;
        let edge_uv = [
            (center_uv[0] + 0.06).min(0.95),
            (center_uv[1] - 0.06).max(0.05),
        ];
        let edge_world = geom.overview.uv_to_world(edge_uv[0], edge_uv[1]);

        let mut tracked = HashMap::new();
        let mut sven = TrackedEnemyMotion::new(18);
        sven.visible_now = true;
        sven.last_seen_zone = Some(TacticalZoneId::DireTriangle);
        sven.last_seen_world = Some(edge_world);
        sven.last_seen_uv = Some(edge_uv);
        sven.last_seen_clock = Some(900);
        tracked.insert(18, sven);

        let c0 = LiveMapClockState {
            clock_time: 900,
            daytime: true,
            ..Default::default()
        };
        let snap_vis = engine.evaluate_tick(
            &geom,
            &c0,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        );
        assert!(snap_vis.hunt_targets[0].visible_now);
        assert!(
            snap_vis.summary_line.contains("视野内") && !snap_vis.summary_line.contains('%'),
            "visible Hunt target must NOT show bogus XX% prediction: {}",
            snap_vis.summary_line
        );

        // Brief 2s fog flicker: primary_uv MUST stay anchored near edge_uv (not snap 40px to center_uv)
        let m = tracked.get_mut(&18).unwrap();
        m.visible_now = false;
        m.missing_secs = 2.0;
        let c1 = LiveMapClockState {
            clock_time: 902,
            daytime: true,
            ..Default::default()
        };
        let snap_fog = engine.evaluate_tick(
            &geom,
            &c1,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        );
        let fog_uv = snap_fog.hunt_targets[0].primary_uv;
        let d_edge = ((fog_uv[0] - edge_uv[0]).powi(2) + (fog_uv[1] - edge_uv[1]).powi(2)).sqrt();
        let d_center =
            ((fog_uv[0] - center_uv[0]).powi(2) + (fog_uv[1] - center_uv[1]).powi(2)).sqrt();
        assert!(
            d_edge < d_center,
            "recently vanished target must stay near last_seen_uv rather than snapping to center_uv: d_edge={d_edge:.4} vs d_center={d_center:.4}"
        );
    }

    #[test]
    fn diffuse_low_confidence_fog_hero_does_not_spawn_bouncing_hunt_reticle() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(18, Position::Safe)];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let self_hero = SelfLiveHeroState::default();

        let mut tracked = HashMap::new();
        let mut sven = TrackedEnemyMotion::new(18);
        sven.visible_now = false;
        sven.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
        sven.last_seen_clock = Some(900);
        sven.missing_secs = 14.0;
        tracked.insert(18, sven);

        // Spread belief thinly across 3 zones (~34% / 33% / 33%) -> too diffuse for a Hunt circle!
        engine.enemies[0].zone_probs = [0.0; TacticalZoneId::COUNT];
        engine.enemies[0].zone_probs[TacticalZoneId::DireMainJungle.index()] = 0.34;
        engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.33;
        engine.enemies[0].zone_probs[TacticalZoneId::MidRiver.index()] = 0.33;

        let recs = engine.score_hunt_targets(
            &geom,
            &[false; TacticalZoneId::COUNT],
            &self_hero,
            &tracked,
            &item_store,
            &hero_db,
        );
        assert!(
            recs.is_empty(),
            "diffuse <=34% fog belief must not spawn a bouncing Hunt reticle: {:?}",
            recs
        );
    }

    #[test]
    fn smoke_invalidates_observer_ward_safety_and_triggers_evacuation_safe_zones() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let roster = vec![
            (18, Position::Safe),
            (17, Position::Mid),
            (2, Position::Off),
            (26, Position::SoftSupport),
            (31, Position::HardSupport),
        ];
        let hero_db = FallbackHeroNames;

        // Place self in RadiantMainJungle with an Observer Ward lighting the entire zone,
        // NO standing tower, and NO allied backup nearby.
        let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: r_main[0],
            ypos: r_main[1],
            health_percent: 65,
            tp_ready: true,
            ..Default::default()
        };
        let mut mm = empty_minimap_frame();
        mm.vision_grid
            .mark_world_circle(&geom.overview, r_main[0], r_main[1], 2400.0);

        // 4 enemies missing for 15s (triggers Critical smoke risk after 7:00)
        let mut tracked_smoke = HashMap::new();
        for (i, &(hid, _)) in roster.iter().enumerate() {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            if i == 0 {
                m.visible_now = true;
                m.last_seen_zone = Some(TacticalZoneId::DireSafeOuter);
                m.last_seen_world =
                    Some(geom.zones[TacticalZoneId::DireSafeOuter.index()].center_world);
                m.last_seen_clock = Some(900);
            } else {
                m.visible_now = false;
                m.last_seen_zone = Some(TacticalZoneId::MidRiver);
                m.last_seen_world = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_world);
                m.last_seen_clock = Some(885);
                m.missing_secs = 15.0;
            }
            tracked_smoke.insert(hid, m);
        }
        let clock = LiveMapClockState {
            clock_time: 900,
            daytime: true,
            ..Default::default()
        };

        let item_store = EnemyItemStore::new(&priors.key_items);
        let mut eng_smoke = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
        let snap_smoke = eng_smoke.evaluate_tick(
            &geom,
            &clock,
            &self_hero,
            &mm,
            &tracked_smoke,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert_eq!(snap_smoke.smoke_risk, RiskLevel::Critical);
        let r_main_z = &snap_smoke.zones[TacticalZoneId::RadiantMainJungle.index()];
        assert!(
            r_main_z.has_ally_vision,
            "warded zone should still report has_ally_vision"
        );
        assert_eq!(
            r_main_z.barrier_vision, 0.0,
            "Critical smoke must zero out observer-ward entry barrier"
        );
        assert!(
            snap_smoke.evacuating,
            "unprotected carry outside base under Critical smoke must trigger evacuation: self_d={:.3}",
            snap_smoke.self_danger_score
        );
        assert!(
            !snap_smoke.evacuation_safe_zones.is_empty(),
            "evacuation mode must provide reachable safe pockets"
        );
    }

    #[test]
    fn fog_ambush_near_self_is_not_crowded_out_by_distant_visible_enemies() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (18, Position::Safe),        // visible far away on DireSafeOuter
            (31, Position::HardSupport), // visible far away on TopLaneMidpoint
            (2, Position::Off),          // missing in fog near RadiantMainJungle
            (17, Position::Mid),         // missing in fog near RadiantMainJungle
            (26, Position::SoftSupport), // missing in fog near RadiantMainJungle
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();

        // Local player farming RadiantMainJungle
        let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: r_main[0],
            ypos: r_main[1],
            health_percent: 80,
            ..Default::default()
        };

        let mut tracked = HashMap::new();
        for &(hid, vis_z_opt) in &[
            (18u32, Some(TacticalZoneId::DireSafeOuter)),
            (31, Some(TacticalZoneId::TopLaneMidpoint)),
            (2, None),
            (17, None),
            (26, None),
        ] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            if let Some(vz) = vis_z_opt {
                m.visible_now = true;
                m.last_seen_zone = Some(vz);
                m.last_seen_world = Some(geom.zones[vz.index()].center_world);
                m.last_seen_clock = Some(1100);
            } else {
                m.visible_now = false;
                m.last_seen_zone = Some(TacticalZoneId::RadiantMainJungle);
                m.last_seen_world = Some(r_main);
                m.last_seen_clock = Some(1089);
                m.missing_secs = 11.0;
            }
            tracked.insert(hid, m);
        }

        let clock = LiveMapClockState {
            clock_time: 1100,
            daytime: true,
            ..Default::default()
        };
        let snap = engine.evaluate_tick(
            &geom,
            &clock,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert!(
            snap.top_danger_zones
                .contains(&TacticalZoneId::RadiantMainJungle),
            "fog ambush near local player must NOT be crowded out by distant visible enemies: {:?}",
            snap.top_danger_zones
        );
        let z_state = &snap.zones[TacticalZoneId::RadiantMainJungle.index()];
        assert!(
            matches!(
                z_state.threat_source,
                ZoneThreatSource::FogAmbush | ZoneThreatSource::SmokeFog
            ),
            "expected FogAmbush/SmokeFog threat_source, got {:?}",
            z_state.threat_source
        );
    }

    #[test]
    fn ally_backup_reduces_zone_danger_and_records_backup_count() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(2, Position::Off), (26, Position::SoftSupport)];
        let hero_db = FallbackHeroNames;

        let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: r_main[0],
            ypos: r_main[1],
            health_percent: 90,
            ..Default::default()
        };
        let mut tracked = HashMap::new();
        for &(hid, _) in &roster {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            m.visible_now = false;
            m.last_seen_zone = Some(TacticalZoneId::MidRiver);
            m.last_seen_world = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_world);
            m.last_seen_clock = Some(900);
            m.missing_secs = 8.0;
            tracked.insert(hid, m);
        }
        let clock = LiveMapClockState {
            clock_time: 908,
            daytime: true,
            ..Default::default()
        };

        let mm_alone = empty_minimap_frame();
        let mut mm_backed = empty_minimap_frame();
        // 2 distinct allied cores standing near RadiantMainJungle
        mm_backed
            .ally_core_positions
            .push((10, [r_main[0] + 800.0, r_main[1] + 200.0]));
        mm_backed
            .ally_core_positions
            .push((11, [r_main[0] - 750.0, r_main[1] - 300.0]));

        let mut eng_alone = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
        let mut eng_backed = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let snap_alone = eng_alone.evaluate_tick(
            &geom,
            &clock,
            &self_hero,
            &mm_alone,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let snap_backed = eng_backed.evaluate_tick(
            &geom,
            &clock,
            &self_hero,
            &mm_backed,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let z_alone = &snap_alone.zones[TacticalZoneId::RadiantMainJungle.index()];
        let z_backed = &snap_backed.zones[TacticalZoneId::RadiantMainJungle.index()];
        assert_eq!(z_backed.ally_backup_count, 2);
        assert!(
            z_backed.danger_score < z_alone.danger_score,
            "ally backup should reduce pickoff danger: backed={:.3} vs alone={:.3}",
            z_backed.danger_score,
            z_alone.danger_score
        );
    }

    #[test]
    fn dynamic_anchor_uv_shifts_toward_sighting_and_builds_risk_field_32() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(2, Position::Off), (17, Position::Mid), (26, Position::SoftSupport)];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();

        let mid_c = geom.zones[TacticalZoneId::MidRiver.index()].center_world;
        let off_pt = [mid_c[0] + 1100.0, mid_c[1] + 900.0];
        let off_uv = geom.overview.world_to_uv(off_pt[0], off_pt[1]);
        let center_uv = geom.zones[TacticalZoneId::MidRiver.index()].center_uv;

        let mut tracked = HashMap::new();
        for &(hid, _) in &roster {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::MidRiver);
            m.last_seen_world = Some(off_pt);
            m.last_seen_uv = Some(off_uv);
            m.last_seen_clock = Some(1000);
            tracked.insert(hid, m);
        }
        let clock = LiveMapClockState {
            clock_time: 1000,
            daytime: true,
            ..Default::default()
        };
        let snap = engine.evaluate_tick(
            &geom,
            &clock,
            &SelfLiveHeroState::default(),
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let mid_z = &snap.zones[TacticalZoneId::MidRiver.index()];
        let anchor = mid_z
            .anchor_uv
            .expect("active danger zone must emit dynamic anchor_uv");
        let d_off = ((anchor[0] - off_uv[0]).powi(2) + (anchor[1] - off_uv[1]).powi(2)).sqrt();
        let d_center =
            ((anchor[0] - center_uv[0]).powi(2) + (anchor[1] - center_uv[1]).powi(2)).sqrt();
        assert!(
            d_off < d_center,
            "dynamic anchor_uv must shift toward actual sighting: d_off={d_off:.4} vs d_center={d_center:.4}"
        );
        assert_eq!(
            snap.risk_field_32.len(),
            32 * 32,
            "active danger frame must emit 32x32 continuous risk field"
        );
        assert!(
            snap.risk_field_32.iter().any(|&q| q >= 120),
            "risk_field_32 must contain elevated cells around the threat anchor"
        );
        // Radiant base cell must stay carved to 0
        let rb_uv = geom.zones[TacticalZoneId::RadiantBase.index()].center_uv;
        let gx = ((rb_uv[0] * 32.0) as usize).min(31);
        let gy = ((rb_uv[1] * 32.0) as usize).min(31);
        assert_eq!(
            snap.risk_field_32[gy * 32 + gx],
            0,
            "Radiant base core must never be painted by threat risk field"
        );
    }

    #[test]
    fn hunt_mode_populates_counter_gank_zones_for_shadowed_target() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (18, Position::Safe),        // target visible in DireTriangle
            (26, Position::SoftSupport), // backup lurking in DireMainJungle
            (31, Position::HardSupport), // backup lurking in DireMainJungle
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();

        let mut tracked = HashMap::new();
        let mut sven = TrackedEnemyMotion::new(18);
        sven.alive = true;
        sven.visible_now = true;
        sven.last_seen_zone = Some(TacticalZoneId::DireTriangle);
        sven.last_seen_world = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
        sven.last_seen_uv = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_uv);
        sven.last_seen_clock = Some(1000);
        tracked.insert(18, sven);

        for hid in [26u32, 31] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::BotPowerRune);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::BotPowerRune.index()].center_world);
            m.last_seen_uv = Some(geom.zones[TacticalZoneId::BotPowerRune.index()].center_uv);
            m.last_seen_clock = Some(1000);
            tracked.insert(hid, m);
        }

        let clock = LiveMapClockState {
            clock_time: 1000,
            daytime: true,
            ..Default::default()
        };
        let snap = engine.evaluate_tick(
            &geom,
            &clock,
            &SelfLiveHeroState {
                hero_id: Some(1),
                alive: true,
                has_pos: true,
                xpos: 0.0,
                ypos: 0.0,
                health_percent: 100,
                ..Default::default()
            },
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        );
        assert!(!snap.hunt_targets.is_empty());
        assert!(
            snap.hunt_counter_gank_zones
                .iter()
                .any(|cg| cg.zone_id == TacticalZoneId::BotPowerRune),
            "expected BotPowerRune backup counter-gank zone in Hunt mode, got {:?}",
            snap.hunt_counter_gank_zones
        );
    }

    #[test]
    fn smoke_risk_debounces_single_tick_occlusion_glitch() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (18, Position::Safe),
            (17, Position::Mid),
            (2, Position::Off),
            (26, Position::SoftSupport),
            (31, Position::HardSupport),
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();
        let self_hero = SelfLiveHeroState::default();

        // Tick 0 (t=900): All 5 enemies visible -> Safe smoke_risk
        let mut tracked_vis = HashMap::new();
        for &(hid, _) in &roster {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_world);
            m.last_seen_uv = Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_uv);
            m.last_seen_clock = Some(900);
            tracked_vis.insert(hid, m);
        }
        let s0 = engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 900,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked_vis,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert_eq!(s0.smoke_risk, RiskLevel::Safe);

        // Tick 1 (t=901, dt=1.0s < 2.0s debounce): 1-frame occlusion drops 4 enemies missing >= 14s
        let mut tracked_glitch = tracked_vis.clone();
        for hid in [17u32, 2, 26, 31] {
            let m = tracked_glitch.get_mut(&hid).unwrap();
            m.visible_now = false;
            m.missing_secs = 14.0;
        }
        let s1 = engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 901,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked_glitch,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert_eq!(
            s1.smoke_risk,
            RiskLevel::Safe,
            "1-second transient occlusion must NOT immediately flash smoke_risk to Critical"
        );

        // Tick 2 (t=902, total sustained 2.0s): genuine sustained missing now escalates cleanly
        let s2 = engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 902,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked_glitch,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert_eq!(
            s2.smoke_risk,
            RiskLevel::Critical,
            "sustained >= 2.0s 4-man fog disappearance must escalate to Critical"
        );
    }

    #[test]
    fn coordinate_driven_risk_field_tracks_visible_enemy_at_exact_uv() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(2, Position::Off), (17, Position::Mid)];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();

        let exact_uv = [0.62, 0.38];
        let exact_w = geom.overview.uv_to_world(exact_uv[0], exact_uv[1]);
        let exact_z = geom.locate_zone(exact_w[0], exact_w[1]);
        let mut tracked = HashMap::new();
        for &(hid, _) in &roster {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            m.visible_now = true;
            m.last_seen_zone = Some(exact_z);
            m.last_seen_world = Some(exact_w);
            m.last_seen_uv = Some(exact_uv);
            m.last_seen_clock = Some(1000);
            tracked.insert(hid, m);
        }
        let snap = engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 1000,
                daytime: true,
                ..Default::default()
            },
            &SelfLiveHeroState::default(),
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert_eq!(snap.risk_field_32.len(), 32 * 32);
        let gx = ((exact_uv[0] * 32.0) as usize).min(31);
        let gy = ((exact_uv[1] * 32.0) as usize).min(31);
        assert!(
            snap.risk_field_32[gy * 32 + gx] >= 130,
            "coordinate-driven risk_field_32 must peak directly at enemy exact UV: got {}",
            snap.risk_field_32[gy * 32 + gx]
        );
    }

    #[test]
    fn danger_zone_dwell_and_evac_schmitt_trigger_prevent_one_second_flicker() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (18, Position::Safe),
            (17, Position::Mid),
            (2, Position::Off),
            (26, Position::SoftSupport),
            (31, Position::HardSupport),
        ];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();

        // Player safely farming RadiantMainJungle while 3 enemies are visibly fighting in MidRiver
        let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: r_main[0],
            ypos: r_main[1],
            health_percent: 85,
            tp_ready: true,
            ..Default::default()
        };

        let mut tracked = HashMap::new();
        for &(hid, vz) in &[
            (18u32, TacticalZoneId::DireSafeOuter),
            (31, TacticalZoneId::DireMainJungle),
            (17, TacticalZoneId::MidRiver),
            (2, TacticalZoneId::MidRiver),
            (26, TacticalZoneId::MidRiver),
        ] {
            let mut m = TrackedEnemyMotion::new(hid);
            m.alive = true;
            m.visible_now = true;
            m.last_seen_zone = Some(vz);
            m.last_seen_world = Some(geom.zones[vz.index()].center_world);
            m.last_seen_uv = Some(geom.zones[vz.index()].center_uv);
            m.last_seen_clock = Some(1000);
            tracked.insert(hid, m);
        }

        // Tick 0: MidRiver enters top_danger_zones cleanly; player is safe (not evacuating)
        let s0 = engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 1000,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert!(s0.top_danger_zones.contains(&TacticalZoneId::MidRiver));
        assert!(!s0.evacuating);

        // Tick 1 (1s later): 3 enemies briefly enter fog for 1s at MidRiver -> dwell holds MidRiver
        // in top_danger_zones without dropping or swapping to distant zones
        for hid in [17u32, 2, 26] {
            let m = tracked.get_mut(&hid).unwrap();
            m.visible_now = false;
            m.missing_secs = 1.0;
        }
        let s1 = engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 1001,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        assert!(
            s1.top_danger_zones.contains(&TacticalZoneId::MidRiver),
            "3.5s dwell must keep MidRiver locked during brief 1s fog dip: {:?}",
            s1.top_danger_zones
        );
        assert!(
            !s1.evacuating,
            "single-tick slight danger bump must not immediately trip evacuating"
        );
    }

    #[test]
    fn calibrated_gbdt_soft_observation_prevents_low_conf_blip_from_collapsing_fog() {
        let geom = test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![(2, Position::Off)];
        let hero_db = FallbackHeroNames;
        let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
        let mm = empty_minimap_frame();
        let self_hero = SelfLiveHeroState::default();

        // Tick 0 (t=900): High-confidence sighting in DireTriangle
        let mut tracked = HashMap::new();
        let mut axe = TrackedEnemyMotion::new(2);
        axe.alive = true;
        axe.visible_now = true;
        axe.observation_confidence = 0.95;
        axe.visible_streak_frames = 3;
        axe.last_seen_zone = Some(TacticalZoneId::DireTriangle);
        axe.last_seen_world = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
        axe.last_seen_uv = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_uv);
        axe.last_seen_clock = Some(900);
        tracked.insert(2, axe);
        engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 900,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        // Tick 1 (t=905): Enters fog around DireTriangle
        {
            let m = tracked.get_mut(&2).unwrap();
            m.visible_now = false;
            m.missing_secs = 5.0;
        }
        engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 905,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let prior_dire_tri = engine.enemy_zone_probs(2).unwrap()[TacticalZoneId::DireTriangle.index()];
        assert!(prior_dire_tri > 0.25);

        // Tick 2 (t=906): Single-frame low-confidence false blip on opposite corner (RadiantSafeOuter)
        {
            let m = tracked.get_mut(&2).unwrap();
            m.visible_now = true;
            m.observation_confidence = 0.45;
            m.visible_streak_frames = 1;
            m.last_seen_zone = Some(TacticalZoneId::RadiantSafeOuter);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);
            m.last_seen_uv = Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_uv);
            m.last_seen_clock = Some(906);
            m.missing_secs = 0.0;
        }
        engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 906,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let p_blip_t = engine.enemy_zone_probs(2).unwrap()[TacticalZoneId::RadiantSafeOuter.index()];
        assert!(
            p_blip_t < 0.55,
            "single low-conf frame must not 100% collapse belief onto blip: p={p_blip_t:.3}"
        );

        // Tick 3 (t=907): Blip vanishes back into fog -> CalibratedGbdt MUST retain pre-blip prior mass
        {
            let m = tracked.get_mut(&2).unwrap();
            m.visible_now = false;
            m.missing_secs = 1.0;
        }
        engine.evaluate_tick(
            &geom,
            &LiveMapClockState {
                clock_time: 907,
                daytime: true,
                ..Default::default()
            },
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let p_after = engine.enemy_zone_probs(2).unwrap();
        assert!(
            p_after[TacticalZoneId::DireTriangle.index()] > 0.15,
            "CalibratedGbdt must retain pre-blip fog mass on frame T+1 after low-conf blip vanishes: dire_tri={:.3}, blip={:.3}",
            p_after[TacticalZoneId::DireTriangle.index()],
            p_after[TacticalZoneId::RadiantSafeOuter.index()]
        );
        assert!(
            p_after[TacticalZoneId::RadiantSafeOuter.index()] < 0.70,
            "CalibratedGbdt must not 100% collapse onto vanished low-conf blip: {:.3}",
            p_after[TacticalZoneId::RadiantSafeOuter.index()]
        );
    }
}
