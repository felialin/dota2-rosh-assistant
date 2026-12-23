//! Goal-driven conditional spatiotemporal enemy-location & calibrated danger model (Pure Rust).
//!
//! Replaces hand-tuned 54-state HMM transition weights with a zero-dependency GBDT tree ensemble
//! trained on `7.42a` `.dem` replays using match-level splits and post-hoc probability calibration
//! (Temperature Scaling + Platt danger calibration).
//!
//! Both offline replay feature export (`rosh-replay-audit`) and live runtime inference
//! (`rosh-core::TacticalEngine`) call the exact same `extract_zone_features()` function so
//! train-serve feature skew is structurally impossible.

use crate::map_data::{MapGeometry742a, TacticalZoneId};
use crate::types::{Position, Side, TARGET_DOTA_PATCH};
use serde::{Deserialize, Serialize};

const EMBEDDED_FOG_GBDT_JSON: &str = include_str!("../../../assets/fog_gbdt_7.42a.json");

pub const FOG_FEATURE_DIM: usize = 44;

pub const FOG_FEATURE_NAMES: [&str; FOG_FEATURE_DIM] = [
    "is_last_seen_zone",
    "missing_secs_norm",
    "is_last_seen_x_missing",
    "walk_time_to_z_norm",
    "excess_time_margin",
    "reach_gate_z",
    "graph_hops_is_1",
    "heading_cos_x_conf",
    "via_twin_gate_neighbor",
    "role_is_carry",
    "role_is_support",
    "farm_vs_gank_bias",
    "just_respawned",
    "game_clock_norm",
    "is_laning_phase",
    "z_is_enemy_side",
    "z_is_ally_side",
    "z_is_enemy_base",
    "z_is_ally_base",
    "z_farm_attr_norm",
    "z_lane_wave_pressure",
    "z_enemy_tower_alive",
    "z_enemy_tower_under_threat",
    "z_rune_urgency",
    "z_lotus_wisdom_urgency",
    "z_roshan_urgency",
    "z_ally_tower_alive",
    "z_ally_core_exposure",
    "z_adj_ally_core_exposure",
    "z_shadow_enemy_core",
    "z_ally_vision_cov",
    "missing_enemies_norm",
    "role_is_mid",
    "role_is_offlane",
    "z_is_triangle",
    "z_is_main_jungle",
    "z_is_river_or_mid",
    "z_is_outer_lane",
    "z_diag_depth",
    "last_seen_diag_depth",
    "retreat_toward_enemy_base",
    "z_wing_pos",
    "wing_delta_norm",
    "tp_shortcut_signal",
];

// ============================================================================
// Pure-Rust Compact GBDT Ensemble Schema (Zero External ML Runtime Dependencies)
// ============================================================================

/// Flattened binary decision tree node (matches LightGBM `tree_structure` export).
/// Leaf nodes have `feature < 0`, returning `value`.
/// Internal nodes branch left if `features[feature] <= threshold`, else right.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtNode {
    /// Feature index `0..FOG_FEATURE_DIM`, or `-1` for a leaf node.
    pub f: i16,
    /// Split threshold (for internal nodes) or leaf score contribution (for leaf nodes).
    pub v: f32,
    /// Left child index (unused for leaves).
    #[serde(default)]
    pub l: u16,
    /// Right child index (unused for leaves).
    #[serde(default)]
    pub r: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtTree {
    pub nodes: Vec<GbdtNode>,
}

impl GbdtTree {
    #[inline]
    pub fn eval(&self, feats: &[f32; FOG_FEATURE_DIM]) -> f32 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut idx = 0usize;
        // Bounded loop prevents malformed JSON cycles from hanging runtime
        for _ in 0..32 {
            let node = &self.nodes[idx];
            if node.f < 0 {
                return node.v;
            }
            let fi = node.f as usize;
            let x = if fi < FOG_FEATURE_DIM { feats[fi] } else { 0.0 };
            idx = if x <= node.v {
                node.l as usize
            } else {
                node.r as usize
            };
            if idx >= self.nodes.len() {
                return 0.0;
            }
        }
        0.0
    }
}

/// Post-hoc Platt/logistic calibration parameters mapping raw zone threat to calibrated
/// probability of an imminent enemy presence / pre-gank threat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DangerCalibration {
    /// Slope multiplying expected enemy threat mass.
    pub slope: f32,
    /// Intercept shift in logit space.
    pub intercept: f32,
    /// Additional logit boost when enemy is missing with high gank exposure.
    #[serde(default)]
    pub exposure_weight: f32,
}

impl Default for DangerCalibration {
    fn default() -> Self {
        Self {
            slope: 1.85,
            intercept: -1.45,
            exposure_weight: 0.35,
        }
    }
}

/// Complete serialized conditional spatiotemporal GBDT model artifact (`< 500 KB` JSON).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FogGbdtModel {
    pub patch: String,
    pub model_version: String,
    pub feature_names: Vec<String>,
    pub base_score: f32,
    /// Post-hoc Temperature Scaling parameter fitted strictly on validation matches (`T > 0`).
    pub temperature: f32,
    /// Optional temperature schedule per missing-time bucket `[<=15s, 15..25s, >25s]`.
    #[serde(default)]
    pub bucket_temperatures: Option<[f32; 3]>,
    /// Log-likelihood attenuation applied for ally negative-vision coverage (`vision_cov[z]`).
    #[serde(default = "default_neg_vision_strength")]
    pub neg_vision_strength: f32,
    pub danger_calibration: DangerCalibration,
    pub trees: Vec<GbdtTree>,
}

fn default_neg_vision_strength() -> f32 {
    1.8
}

impl FogGbdtModel {
    pub fn validate(&self) -> Result<(), String> {
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "迷雾时空模型补丁版本不匹配: 要求 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        if self.feature_names.len() != FOG_FEATURE_DIM {
            return Err(format!(
                "迷雾时空模型特征维度不匹配: 期望 {}, 实际 {}",
                FOG_FEATURE_DIM,
                self.feature_names.len()
            ));
        }
        for (i, (&expected, actual)) in FOG_FEATURE_NAMES
            .iter()
            .zip(self.feature_names.iter())
            .enumerate()
        {
            if expected != actual {
                return Err(format!(
                    "迷雾时空模型第 {i} 维特征名不匹配: 期望 {expected}, 实际 {actual}"
                ));
            }
        }
        if !self.temperature.is_finite() || self.temperature <= 0.05 {
            return Err(format!("无效温度校准参数: {}", self.temperature));
        }
        if self.trees.is_empty() {
            return Err("迷雾时空模型树列表为空".to_string());
        }
        Ok(())
    }

    pub fn load_embedded() -> Result<Self, String> {
        Self::from_json_str(EMBEDDED_FOG_GBDT_JSON)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let model: Self = serde_json::from_str(text)
            .map_err(|e| format!("解析 fog_gbdt_7.42a.json 失败: {e}"))?;
        model.validate()?;
        Ok(model)
    }

    #[inline]
    pub fn score_raw(&self, feats: &[f32; FOG_FEATURE_DIM]) -> f32 {
        let mut sum = self.base_score;
        for tree in &self.trees {
            sum += tree.eval(feats);
        }
        sum
    }

    /// Predicts a calibrated 18-zone probability distribution for one missing enemy hero,
    /// combining learned goal-driven GBDT logits, Temperature Scaling, physical reachability
    /// masking, and live ally negative-vision attenuation.
    pub fn predict_zone_distribution(
        &self,
        geom: &MapGeometry742a,
        ctx: &FogFeatureContext,
        query: &EnemyFogQuery,
        reach_gate: &[f32; TacticalZoneId::COUNT],
        vision_cov: &[f32; TacticalZoneId::COUNT],
        spectator_full_vision: bool,
    ) -> [f32; TacticalZoneId::COUNT] {
        let temp = self
            .bucket_temperatures
            .map(|bt| {
                if query.missing_secs < 15.0 {
                    bt[0]
                } else if query.missing_secs < 25.0 {
                    bt[1]
                } else {
                    bt[2]
                }
            })
            .unwrap_or(self.temperature)
            .max(0.10);

        let mut logits = [f32::NEG_INFINITY; TacticalZoneId::COUNT];
        let mut max_logit = f32::NEG_INFINITY;
        for zi in 0..TacticalZoneId::COUNT {
            let gate = reach_gate[zi];
            if gate <= 1e-4 {
                continue;
            }
            let eff_vis = if spectator_full_vision {
                0.0
            } else {
                vision_cov[zi]
            };
            let feats = extract_zone_features(geom, ctx, query, zi, gate, eff_vis);
            let mut logit = self.score_raw(&feats) / temp;
            // Smooth physical reachability boundary log-gate
            if gate < 0.999 {
                logit += gate.max(1e-3).ln() * 0.55;
            }
            // Live Bayesian negative-information vision attenuation (suppressed in full-vision spectator)
            if !spectator_full_vision && eff_vis > 0.20 && self.neg_vision_strength > 1e-4 {
                let eff_cov = ((eff_vis - 0.20) / 0.80).clamp(0.0, 1.0);
                logit -= self.neg_vision_strength * eff_cov;
            }
            logits[zi] = logit;
            if logit > max_logit {
                max_logit = logit;
            }
        }

        let mut probs = [0.0f32; TacticalZoneId::COUNT];
        if !max_logit.is_finite() {
            // Fallback if every zone was gated (should never happen because last_seen_zone has gate=1.0)
            let fallback_z = query.last_seen_zone.unwrap_or(ctx.enemy_base).index();
            probs[fallback_z] = 1.0;
            return probs;
        }

        let mut sum = 0.0f32;
        for zi in 0..TacticalZoneId::COUNT {
            if logits[zi].is_finite() {
                let p = (logits[zi] - max_logit).clamp(-30.0, 0.0).exp();
                probs[zi] = p;
                sum += p;
            }
        }
        if sum > 1e-9 {
            for p in &mut probs {
                *p /= sum;
            }
        } else {
            let fallback_z = query.last_seen_zone.unwrap_or(ctx.enemy_base).index();
            probs[fallback_z] = 1.0;
        }
        probs
    }
}

// ============================================================================
// Shared Frame Context & Exact 32-Feature Extractor (Train == Serve)
// ============================================================================

/// Frame-level map & tactical context shared across all missing enemies on a single tick.
#[derive(Debug, Clone)]
pub struct FogFeatureContext {
    pub clock: i32,
    pub daytime: bool,
    pub ally_side: Side,
    pub enemy_side: Side,
    pub ally_base: TacticalZoneId,
    pub enemy_base: TacticalZoneId,
    pub roshan_alive: bool,
    pub missing_enemies: usize,
    pub ally_tower_in_zone: [bool; TacticalZoneId::COUNT],
    pub enemy_tower_in_zone: [bool; TacticalZoneId::COUNT],
    pub farm_zone_attr: [f32; TacticalZoneId::COUNT],
    pub lane_wave_pressure: [f32; TacticalZoneId::COUNT],
    pub ally_core_exposure: [f32; TacticalZoneId::COUNT],
    pub adj_ally_core_exposure: [f32; TacticalZoneId::COUNT],
    pub shadow_anchor: [f32; TacticalZoneId::COUNT],
    pub zone_walk_dist_units: [[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT],
}

/// Per-enemy query state for scoring all 18 candidate zones.
#[derive(Debug, Clone)]
pub struct EnemyFogQuery {
    pub assigned_pos: Position,
    pub farm_vs_gank_bias: f32,
    pub eff_move_speed: f32,
    pub missing_secs: f32,
    pub just_respawned: bool,
    pub last_seen_zone: Option<TacticalZoneId>,
    pub last_seen_world: Option<[f32; 2]>,
    pub exit_heading: Option<([f32; 2], f32)>,
}

/// Computes `7.42a` timed-objective urgency `[0..1]` for candidate zone `z`.
pub fn compute_objective_urgencies_742a(
    clock: i32,
    daytime: bool,
    roshan_alive: bool,
    z: TacticalZoneId,
) -> (f32, f32, f32) {
    // 1. River Runes: Water Runes at 2:00 / 4:00; Power Runes every 2:00 from 6:00+
    let rune_urgency = if matches!(
        z,
        TacticalZoneId::TopRiverRoshan | TacticalZoneId::MidRiver | TacticalZoneId::BotRiverRoshan
    ) {
        let water_dist = ((clock - 120).abs()).min((clock - 240).abs());
        if (95..=260).contains(&clock) && water_dist <= 25 {
            (1.0 - water_dist as f32 / 25.0).clamp(0.0, 1.0)
        } else if clock >= 335 {
            let phase = clock.rem_euclid(120);
            let dist = if phase >= 95 {
                120 - phase
            } else if phase <= 15 {
                phase
            } else {
                99
            };
            if dist <= 25 {
                (1.0 - dist as f32 / 25.0).clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };

    // 2. Lotus Pools (every 3:00 -> 180s near Safe/Off outer sidelanes) & Wisdom Shrines (every 7:00 -> 420s)
    let lotus_wisdom_urgency = if clock >= 150 {
        let mut u = 0.0f32;
        if matches!(
            z,
            TacticalZoneId::TopLaneMidpoint
                | TacticalZoneId::BotLaneMidpoint
                | TacticalZoneId::RadiantSafeOuter
                | TacticalZoneId::DireSafeOuter
                | TacticalZoneId::RadiantTormentor
                | TacticalZoneId::DireTormentor
        ) {
            let phase = clock.rem_euclid(180);
            let dist = if phase >= 155 {
                180 - phase
            } else if phase <= 15 {
                phase
            } else {
                99
            };
            if dist <= 25 {
                u = u.max((1.0 - dist as f32 / 25.0).clamp(0.0, 1.0) * 0.85);
            }
        }
        if clock >= 390
            && matches!(
                z,
                TacticalZoneId::RadiantOffOuter | TacticalZoneId::DireOffOuter
            )
        {
            let phase = clock.rem_euclid(420);
            let dist = if phase >= 390 {
                420 - phase
            } else if phase <= 20 {
                phase
            } else {
                99
            };
            if dist <= 30 {
                u = u.max((1.0 - dist as f32 / 30.0).clamp(0.0, 1.0));
            }
        }
        u
    } else {
        0.0
    };

    // 3. Active day/night Roshan pit (7.42a: Bottom pit during day, Top pit during night)
    let roshan_urgency = if roshan_alive && clock >= 1080 {
        let active_pit = if daytime {
            TacticalZoneId::BotRiverRoshan
        } else {
            TacticalZoneId::TopRiverRoshan
        };
        if z == active_pit {
            ((clock - 1080) as f32 / 600.0).clamp(0.35, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    (rune_urgency, lotus_wisdom_urgency, roshan_urgency)
}

/// Extracts the exact 32-dim goal-driven feature vector for `(enemy query, candidate zone zi)`.
/// Used identically during offline `.dem` training export and live `rosh-core` inference.
pub fn extract_zone_features(
    geom: &MapGeometry742a,
    ctx: &FogFeatureContext,
    query: &EnemyFogQuery,
    zi: usize,
    reach_gate_z: f32,
    vision_cov_z: f32,
) -> [f32; FOG_FEATURE_DIM] {
    let z = &geom.zones[zi];
    let last_z = query.last_seen_zone.unwrap_or(ctx.enemy_base);
    let last_zi = last_z.index();
    let is_last_seen = if zi == last_zi { 1.0 } else { 0.0 };
    let missing_norm = (query.missing_secs.clamp(0.0, 60.0)) / 30.0;

    let mut graph_hops_is_1 = 0.0f32;
    let mut via_twin_gate_neighbor = 0.0f32;
    for edge in &geom.zones[last_zi].edges {
        if edge.to.index() == zi {
            if edge.via_twin_gate {
                via_twin_gate_neighbor = 1.0;
            } else {
                graph_hops_is_1 = 1.0;
            }
        }
    }

    let speed = query.eff_move_speed.clamp(260.0, 550.0);
    let walk_secs = if zi == last_zi {
        0.0
    } else if let Some(lw) = query.last_seen_world {
        let dx = z.center_world[0] - lw[0];
        let dy = z.center_world[1] - lw[1];
        let direct_d = (dx * dx + dy * dy).sqrt();
        let graph_d = ctx.zone_walk_dist_units[last_zi][zi];
        let eff_d = if graph_d < 500_000.0 {
            if graph_hops_is_1 > 0.5 {
                direct_d.min(graph_d)
            } else {
                direct_d.max(graph_d * 0.72)
            }
        } else {
            direct_d
        };
        (eff_d / speed).min(45.0)
    } else {
        (ctx.zone_walk_dist_units[last_zi][zi] / speed).min(45.0)
    };
    let walk_time_norm = walk_secs / 20.0;
    let excess_margin = ((query.missing_secs - walk_secs) / 15.0).clamp(-2.0, 3.0);

    let heading_cos_x_conf = if zi == last_zi || query.missing_secs > 18.0 {
        0.0
    } else if let Some((hvec, hconf)) = query.exit_heading {
        let origin = query
            .last_seen_world
            .unwrap_or(geom.zones[last_zi].center_world);
        let dx = z.center_world[0] - origin[0];
        let dy = z.center_world[1] - origin[1];
        let d = (dx * dx + dy * dy).sqrt();
        if d > 150.0 {
            let cos_sim = (dx * hvec[0] + dy * hvec[1]) / d;
            let time_decay = (1.0 - query.missing_secs / 18.0).clamp(0.0, 1.0);
            cos_sim * hconf.clamp(0.0, 1.0) * time_decay
        } else {
            0.0
        }
    } else {
        0.0
    };

    let role_is_carry = if query.assigned_pos == Position::Safe {
        1.0
    } else {
        0.0
    };
    let role_is_support = if matches!(
        query.assigned_pos,
        Position::SoftSupport | Position::HardSupport
    ) {
        1.0
    } else {
        0.0
    };
    let just_respawned = if query.just_respawned { 1.0 } else { 0.0 };
    let game_clock_norm = (ctx.clock.clamp(0, 3600) as f32) / 1800.0;
    let is_laning_phase = if ctx.clock < 480 { 1.0 } else { 0.0 };

    let z_is_enemy_side = if z.id.owner_side() == Some(ctx.enemy_side) {
        1.0
    } else {
        0.0
    };
    let z_is_ally_side = if z.id.owner_side() == Some(ctx.ally_side) {
        1.0
    } else {
        0.0
    };
    let z_is_enemy_base = if z.id == ctx.enemy_base { 1.0 } else { 0.0 };
    let z_is_ally_base = if z.id == ctx.ally_base { 1.0 } else { 0.0 };
    let z_farm_attr_norm = (ctx.farm_zone_attr[zi] / 3.0).clamp(0.0, 1.5);

    let z_lane_wave_pressure = ctx.lane_wave_pressure[zi].clamp(0.0, 2.0);
    let z_enemy_tower_alive = if ctx.enemy_tower_in_zone[zi] {
        1.0
    } else {
        0.0
    };
    let z_enemy_tower_under_threat = if ctx.enemy_tower_in_zone[zi]
        && (ctx.ally_core_exposure[zi] > 0.25 || z_lane_wave_pressure > 0.5)
    {
        1.0
    } else {
        0.0
    };
    let (z_rune_urgency, z_lotus_wisdom_urgency, z_roshan_urgency) =
        compute_objective_urgencies_742a(ctx.clock, ctx.daytime, ctx.roshan_alive, z.id);
    let z_ally_tower_alive = if ctx.ally_tower_in_zone[zi] { 1.0 } else { 0.0 };

    let z_ally_core_exposure = ctx.ally_core_exposure[zi].clamp(0.0, 2.0);
    let z_adj_ally_core_exposure = ctx.adj_ally_core_exposure[zi].clamp(0.0, 2.0);
    let z_shadow_enemy_core = ctx.shadow_anchor[zi].clamp(0.0, 2.5);
    let z_ally_vision_cov = vision_cov_z.clamp(0.0, 1.0);
    let missing_enemies_norm = (ctx.missing_enemies.min(5) as f32) / 5.0;

    // 12 side-invariant spatial, role, terrain-archetype & TP-shortcut features (zero train-serve skew)
    let role_is_mid = if query.assigned_pos == Position::Mid {
        1.0
    } else {
        0.0
    };
    let role_is_offlane = if query.assigned_pos == Position::Off {
        1.0
    } else {
        0.0
    };
    let z_is_triangle = if matches!(
        z.id,
        TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle
    ) {
        1.0
    } else {
        0.0
    };
    let z_is_main_jungle = if matches!(
        z.id,
        TacticalZoneId::RadiantMainJungle | TacticalZoneId::DireMainJungle
    ) {
        1.0
    } else {
        0.0
    };
    let z_is_river_or_mid = if matches!(
        z.id,
        TacticalZoneId::TopRiverRoshan | TacticalZoneId::MidRiver | TacticalZoneId::BotRiverRoshan
    ) {
        1.0
    } else {
        0.0
    };
    let z_is_outer_lane = if matches!(
        z.id,
        TacticalZoneId::RadiantSafeOuter
            | TacticalZoneId::RadiantOffOuter
            | TacticalZoneId::DireSafeOuter
            | TacticalZoneId::DireOffOuter
            | TacticalZoneId::TopLaneMidpoint
            | TacticalZoneId::BotLaneMidpoint
    ) {
        1.0
    } else {
        0.0
    };

    // Side-invariant map axes:
    // - diag_depth: -1.0 = enemy base, +1.0 = ally base
    // - wing_pos:   -1.0 = enemy safelane wing, +1.0 = enemy offlane wing
    let axis_sign = if ctx.enemy_side == Side::Radiant {
        1.0f32
    } else {
        -1.0f32
    };
    let origin = query
        .last_seen_world
        .unwrap_or(geom.zones[last_zi].center_world);
    let z_diag_depth =
        (axis_sign * (z.center_world[0] + z.center_world[1]) / 14_000.0).clamp(-1.0, 1.0);
    let last_seen_diag_depth = (axis_sign * (origin[0] + origin[1]) / 14_000.0).clamp(-1.0, 1.0);
    let retreat_toward_enemy_base = (last_seen_diag_depth - z_diag_depth).clamp(-2.0, 2.0);
    let z_wing_pos =
        (axis_sign * (z.center_world[1] - z.center_world[0]) / 14_000.0).clamp(-1.0, 1.0);
    let last_seen_wing_pos = (axis_sign * (origin[1] - origin[0]) / 14_000.0).clamp(-1.0, 1.0);
    let wing_delta_norm = (z_wing_pos - last_seen_wing_pos).abs().clamp(0.0, 2.0);
    let tp_shortcut_signal = if zi != last_zi
        && reach_gate_z > 0.5
        && walk_secs > query.missing_secs + 3.0
        && z_enemy_tower_alive > 0.5
    {
        1.0
    } else {
        0.0
    };

    [
        is_last_seen,
        missing_norm,
        is_last_seen * missing_norm,
        walk_time_norm,
        excess_margin,
        reach_gate_z.clamp(0.0, 1.0),
        graph_hops_is_1,
        heading_cos_x_conf,
        via_twin_gate_neighbor,
        role_is_carry,
        role_is_support,
        query.farm_vs_gank_bias.clamp(-1.0, 1.0),
        just_respawned,
        game_clock_norm,
        is_laning_phase,
        z_is_enemy_side,
        z_is_ally_side,
        z_is_enemy_base,
        z_is_ally_base,
        z_farm_attr_norm,
        z_lane_wave_pressure,
        z_enemy_tower_alive,
        z_enemy_tower_under_threat,
        z_rune_urgency,
        z_lotus_wisdom_urgency,
        z_roshan_urgency,
        z_ally_tower_alive,
        z_ally_core_exposure,
        z_adj_ally_core_exposure,
        z_shadow_enemy_core,
        z_ally_vision_cov,
        missing_enemies_norm,
        role_is_mid,
        role_is_offlane,
        z_is_triangle,
        z_is_main_jungle,
        z_is_river_or_mid,
        z_is_outer_lane,
        z_diag_depth,
        last_seen_diag_depth,
        retreat_toward_enemy_base,
        z_wing_pos,
        wing_delta_norm,
        tp_shortcut_signal,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbdt_tree_eval_handles_branches_and_leaves() {
        let tree = GbdtTree {
            nodes: vec![
                GbdtNode {
                    f: 0,
                    v: 0.5,
                    l: 1,
                    r: 2,
                },
                GbdtNode {
                    f: -1,
                    v: -0.4,
                    l: 0,
                    r: 0,
                },
                GbdtNode {
                    f: -1,
                    v: 1.25,
                    l: 0,
                    r: 0,
                },
            ],
        };
        let mut f = [0.0f32; FOG_FEATURE_DIM];
        assert!((tree.eval(&f) - (-0.4)).abs() < 1e-6);
        f[0] = 1.0;
        assert!((tree.eval(&f) - 1.25).abs() < 1e-6);
    }

    #[test]
    fn model_validation_rejects_non_742a_patch() {
        let model = FogGbdtModel {
            patch: "7.41".to_string(),
            model_version: "test".to_string(),
            feature_names: FOG_FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
            base_score: 0.0,
            temperature: 1.0,
            bucket_temperatures: None,
            neg_vision_strength: 1.5,
            danger_calibration: DangerCalibration::default(),
            trees: vec![GbdtTree {
                nodes: vec![GbdtNode {
                    f: -1,
                    v: 0.0,
                    l: 0,
                    r: 0,
                }],
            }],
        };
        assert!(model.validate().is_err());
    }

    #[test]
    fn embedded_742a_fog_gbdt_loads_and_validates() {
        let model = FogGbdtModel::load_embedded().expect("embedded 7.42a fog GBDT must load");
        assert_eq!(model.patch, TARGET_DOTA_PATCH);
        assert!(model.trees.len() >= 50);
    }
}
