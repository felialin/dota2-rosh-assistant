//! Goal-driven conditional spatiotemporal enemy-location & calibrated danger model (Pure Rust).
//!
//! Replaces hand-tuned 54-state HMM transition weights with a zero-dependency GBDT tree ensemble
//! trained on `7.42a` `.dem` replays using match-level splits, residual physical priors,
//! multi-enemy Stage-2 convergence refinement, and calibrated zone-level pre-gank danger scoring.
//!
//! Both offline replay feature export (`rosh-replay-audit`) and live runtime inference
//! (`rosh-core::TacticalEngine`) call the EXACT SAME `FogFeatureContext::build()`,
//! `EnemyTrajectoryMemory::update()`, and `extract_all_zone_features()` functions so
//! train-serve feature skew is structurally impossible.

use crate::contracts::GlobalReachKind;
use crate::lane_forecast::LaneSplineSampler;
use crate::map_data::{MapGeometry742a, TacticalZoneId};
use crate::types::{LiveMapClockState, Position, Side, TARGET_DOTA_PATCH};
use crate::vision::{MinimapFrameResult, TrackedEnemyMotion};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const EMBEDDED_FOG_GBDT_JSON: &str = include_str!("../../../assets/fog_gbdt_7.42a.json");

pub const FOG_FEATURE_DIM: usize = 68;
pub const STAGE2_FEATURE_DIM: usize = 14;
pub const ZONE_DANGER_FEATURE_DIM: usize = 14;
pub const ZONE_AMBUSH_FEATURE_DIM: usize = 12;

pub const FOG_FEATURE_NAMES: [&str; FOG_FEATURE_DIM] = [
    // --- Core 0..44 (preserved order for strict 44-dim vs 68-dim ablation parity) ---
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
    // --- Group A: Group-Relative / Listwise Context across 18 candidate zones (44..50) ---
    "reachable_zone_count_norm",
    "walk_time_vs_min_alt",
    "farm_attr_vs_max_reach",
    "wave_pressure_vs_max_reach",
    "exposure_vs_max_reach",
    "vision_cov_vs_mean_reach",
    // --- Group B: Causal Short-Term Trajectory Memory & Exit Dynamics (50..55) ---
    "is_prev_seen_zone",
    "prev_to_last_cos",
    "recent_zone_affinity",
    "exit_speed_norm",
    "visible_streak_norm",
    // --- Group C: Causal Multi-Enemy Joint Context (55..59) ---
    "z_visible_enemy_cores",
    "z_visible_enemy_supports",
    "z_visible_enemy_fight_heat",
    "co_missing_near_last_seen",
    // --- Group D: Continuous TP Geometry, 7.42a Minute Cycle, Objectives & Control (59..68) ---
    "tp_total_time_norm",
    "tp_time_saved_norm",
    "minute_phase_sin",
    "minute_phase_cos",
    "z_tormentor_urgency",
    "z_wisdom_urgency",
    "z_future_wave_pressure",
    "hero_mobility_tier",
    "map_tower_balance",
];

pub const STAGE2_FEATURE_NAMES: [&str; STAGE2_FEATURE_DIM] = [
    "stage1_logit_rel",
    "stage1_prob",
    "other_missing_prob_sum",
    "other_missing_playmaker_sum",
    "other_missing_carry_prob",
    "other_missing_adj_sum",
    "other_missing_prob_vs_max",
    "missing_secs_norm",
    "role_is_carry",
    "role_is_support",
    "z_ally_core_exposure",
    "z_is_enemy_side",
    "z_farm_attr_norm",
    "missing_enemies_norm",
];

pub const ZONE_DANGER_FEATURE_NAMES: [&str; ZONE_DANGER_FEATURE_DIM] = [
    "expected_enemies",
    "any_enemy_prob",
    "playmaker_expected",
    "visible_enemies_here",
    "adj_expected_enemies",
    "max_single_enemy_prob",
    "ally_core_exposure",
    "adj_ally_core_exposure",
    "ally_vision_cov",
    "ally_tower_alive",
    "enemy_tower_alive",
    "z_is_enemy_side",
    "missing_enemies_norm",
    "game_clock_norm",
];

/// Victim-unbiased counterfactual enemy-ambush feature subset (structurally excludes
/// `ally_core_exposure` and `adj_ally_core_exposure` so dark enemy ambush zones without an ally
/// currently standing inside are never under-scored).
pub const ZONE_AMBUSH_FEATURE_NAMES: [&str; ZONE_AMBUSH_FEATURE_DIM] = [
    "expected_enemies",
    "any_enemy_prob",
    "playmaker_expected",
    "visible_enemies_here",
    "adj_expected_enemies",
    "max_single_enemy_prob",
    "ally_vision_cov",
    "ally_tower_alive",
    "enemy_tower_alive",
    "z_is_enemy_side",
    "missing_enemies_norm",
    "game_clock_norm",
];

/// Estimates realistic `7.42a` enemy movement speed from base hero speed and game clock
/// (accounting for boots at ~6m and mid/late mobility/MS progression at ~20m).
#[inline]
pub fn estimate_enemy_move_speed(base_ms: f32, clock: i32) -> f32 {
    base_ms
        + if clock >= 1200 {
            65.0
        } else if clock >= 360 {
            45.0
        } else {
            0.0
        }
}

/// Returns the permanent `7.42a` Triangle Outpost world coordinates belonging to `side`.
pub fn side_outpost_world(geom: &MapGeometry742a, side: Side) -> Option<[f32; 2]> {
    geom.objectives
        .iter()
        .find(|o| o.kind == "outpost" && o.zone_id.owner_side() == Some(side))
        .map(|o| [o.world_x, o.world_y])
}

#[inline]
fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

// ============================================================================
// Pure-Rust Compact GBDT Ensemble Schema (Zero External ML Runtime Dependencies)
// ============================================================================

/// Flattened binary decision tree node (matches LightGBM `tree_structure` export).
/// Leaf nodes have `feature < 0`, returning `value`.
/// Internal nodes branch left if `features[feature] <= threshold`, else right.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtNode {
    /// Feature index `0..dim`, or `-1` for a leaf node.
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
    pub fn eval(&self, feats: &[f32]) -> f32 {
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
            let x = feats.get(fi).copied().unwrap_or(0.0);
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

/// Complete serialized conditional spatiotemporal GBDT model artifact (`< 900 KB` JSON).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FogGbdtModel {
    pub patch: String,
    pub model_version: String,
    #[serde(default)]
    pub zone_count: Option<usize>,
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
    /// Weight on smooth physical reachability log-prior `ln(reach_gate)` (baked into training `init_score`).
    #[serde(default = "default_reach_gate_log_weight")]
    pub reach_gate_log_weight: f32,
    /// Primary (or Short-horizon) Stage-1 GBDT trees.
    pub trees: Vec<GbdtTree>,
    /// Optional Long-horizon (`missing_secs >= 15s`) specialist trees blended smoothly across
    /// `split_blend_range` (e.g. `[12.0, 18.0]`). When empty, `trees` scores all missing times.
    #[serde(default)]
    pub long_trees: Vec<GbdtTree>,
    #[serde(default)]
    pub split_blend_range: Option<[f32; 2]>,
    /// Optional Stage-2 multi-enemy joint convergence residual trees (`STAGE2_FEATURE_DIM = 14`).
    #[serde(default)]
    pub stage2_trees: Vec<GbdtTree>,
    #[serde(default = "default_one")]
    pub stage2_temperature: f32,
    /// Calibrated Zone-Level Pre-Gank Danger GBDT (`ZONE_DANGER_FEATURE_DIM = 14`, zero train-serve skew).
    #[serde(default)]
    pub zone_danger_trees: Vec<GbdtTree>,
    #[serde(default)]
    pub zone_danger_base_score: f32,
    #[serde(default = "default_one")]
    pub zone_danger_temp: f32,
    #[serde(default)]
    pub zone_danger_bias: f32,
    /// Victim-unbiased counterfactual enemy-ambush GBDT (`ZONE_AMBUSH_FEATURE_DIM = 12`).
    #[serde(default)]
    pub zone_ambush_trees: Vec<GbdtTree>,
    #[serde(default)]
    pub zone_ambush_base_score: f32,
    #[serde(default = "default_one")]
    pub zone_ambush_temp: f32,
    #[serde(default)]
    pub zone_ambush_bias: f32,
}

fn default_neg_vision_strength() -> f32 {
    1.8
}

fn default_reach_gate_log_weight() -> f32 {
    0.55
}

fn default_one() -> f32 {
    1.0
}

impl FogGbdtModel {
    pub fn validate(&self) -> Result<(), String> {
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "迷雾时空模型补丁版本不匹配: 要求 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        if let Some(zc) = self.zone_count {
            if zc != TacticalZoneId::COUNT {
                return Err(format!(
                    "迷雾时空模型分区数不匹配: 要求 {}, 实际 {}",
                    TacticalZoneId::COUNT,
                    zc
                ));
            }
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
    pub fn score_raw_for_missing(&self, feats: &[f32; FOG_FEATURE_DIM], missing_secs: f32) -> f32 {
        if self.long_trees.is_empty() {
            let mut sum = self.base_score;
            for tree in &self.trees {
                sum += tree.eval(feats);
            }
            return sum;
        }
        let [lo, hi] = self.split_blend_range.unwrap_or([12.0, 18.0]);
        if missing_secs <= lo {
            let mut sum = self.base_score;
            for tree in &self.trees {
                sum += tree.eval(feats);
            }
            sum
        } else if missing_secs >= hi {
            let mut sum = self.base_score;
            for tree in &self.long_trees {
                sum += tree.eval(feats);
            }
            sum
        } else {
            let alpha = ((missing_secs - lo) / (hi - lo).max(0.5)).clamp(0.0, 1.0);
            let mut s_short = self.base_score;
            for tree in &self.trees {
                s_short += tree.eval(feats);
            }
            let mut s_long = self.base_score;
            for tree in &self.long_trees {
                s_long += tree.eval(feats);
            }
            (1.0 - alpha) * s_short + alpha * s_long
        }
    }

    #[inline]
    pub fn has_stage2(&self) -> bool {
        !self.stage2_trees.is_empty()
    }

    #[inline]
    pub fn has_zone_danger(&self) -> bool {
        !self.zone_danger_trees.is_empty()
    }

    #[inline]
    pub fn has_zone_ambush(&self) -> bool {
        !self.zone_ambush_trees.is_empty()
    }

    /// Evaluates calibrated Zone-Level Pre-Gank probability `[0..1]` for one zone.
    pub fn predict_zone_pre_gank_prob(
        &self,
        z_feats: &[f32; ZONE_DANGER_FEATURE_DIM],
    ) -> Option<f32> {
        if self.zone_danger_trees.is_empty() {
            return None;
        }
        let mut raw = self.zone_danger_base_score;
        for tree in &self.zone_danger_trees {
            raw += tree.eval(z_feats);
        }
        let t = self.zone_danger_temp.max(0.10);
        let logit = (raw / t + self.zone_danger_bias).clamp(-15.0, 15.0);
        Some(1.0 / (1.0 + (-logit).exp()))
    }

    /// Evaluates victim-unbiased counterfactual enemy-ambush probability `[0..1]` for one zone
    /// (structurally blind to `ally_core_exposure` so empty dark ambush zones still fire cleanly).
    pub fn predict_zone_ambush_prob(
        &self,
        z_feats: &[f32; ZONE_DANGER_FEATURE_DIM],
    ) -> Option<f32> {
        if self.zone_ambush_trees.is_empty() {
            return None;
        }
        let a_feats = extract_zone_ambush_features(z_feats);
        let mut raw = self.zone_ambush_base_score;
        for tree in &self.zone_ambush_trees {
            raw += tree.eval(&a_feats);
        }
        let t = self.zone_ambush_temp.max(0.10);
        let logit = (raw / t + self.zone_ambush_bias).clamp(-15.0, 15.0);
        Some(1.0 / (1.0 + (-logit).exp()))
    }

    /// Predicts Stage-1 calibrated 18-zone probabilities AND calibrated logits for one missing
    /// enemy hero, combining learned goal-driven GBDT logits, residual reachability prior,
    /// Temperature Scaling, and live ally negative-vision attenuation.
    pub fn predict_zone_distribution_with_logits(
        &self,
        geom: &MapGeometry742a,
        ctx: &FogFeatureContext,
        query: &EnemyFogQuery,
        reach_gate: &[f32; TacticalZoneId::COUNT],
        vision_cov: &[f32; TacticalZoneId::COUNT],
        spectator_full_vision: bool,
    ) -> ([f32; TacticalZoneId::COUNT], [f32; TacticalZoneId::COUNT]) {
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

        let eff_vis_arr = if spectator_full_vision {
            [0.0f32; TacticalZoneId::COUNT]
        } else {
            *vision_cov
        };
        let all_feats = extract_all_zone_features(geom, ctx, query, reach_gate, &eff_vis_arr);

        let mut logits = [f32::NEG_INFINITY; TacticalZoneId::COUNT];
        let mut max_logit = f32::NEG_INFINITY;
        for zi in 0..TacticalZoneId::COUNT {
            let gate = reach_gate[zi];
            if gate <= 1e-4 {
                continue;
            }
            let raw = self.score_raw_for_missing(&all_feats[zi], query.missing_secs);
            let prior = if gate < 0.999 {
                gate.max(1e-3).ln() * self.reach_gate_log_weight
            } else {
                0.0
            };
            let mut logit = (raw + prior) / temp;
            let eff_vis = eff_vis_arr[zi];
            if !spectator_full_vision && eff_vis > 0.20 && self.neg_vision_strength > 1e-4 {
                let eff_cov = ((eff_vis - 0.20) / 0.80).clamp(0.0, 1.0);
                logit -= self.neg_vision_strength * eff_cov;
            }
            logits[zi] = logit;
            if logit > max_logit {
                max_logit = logit;
            }
        }

        let probs = softmax_reachable(
            &logits,
            max_logit,
            query.last_seen_zone.unwrap_or(ctx.enemy_base).index(),
        );
        (probs, logits)
    }

    pub fn predict_zone_distribution(
        &self,
        geom: &MapGeometry742a,
        ctx: &FogFeatureContext,
        query: &EnemyFogQuery,
        reach_gate: &[f32; TacticalZoneId::COUNT],
        vision_cov: &[f32; TacticalZoneId::COUNT],
        spectator_full_vision: bool,
    ) -> [f32; TacticalZoneId::COUNT] {
        self.predict_zone_distribution_with_logits(
            geom,
            ctx,
            query,
            reach_gate,
            vision_cov,
            spectator_full_vision,
        )
        .0
    }

    /// Applies Stage-2 multi-enemy joint convergence residual trees on top of Stage-1 calibrated
    /// logits for one missing enemy hero, given the other missing enemies' Stage-1 distributions.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_stage2_distribution(
        &self,
        geom: &MapGeometry742a,
        ctx: &FogFeatureContext,
        query: &EnemyFogQuery,
        stage1_probs: &[f32; TacticalZoneId::COUNT],
        stage1_logits: &[f32; TacticalZoneId::COUNT],
        other_missing_prob_sum: &[f32; TacticalZoneId::COUNT],
        other_missing_playmaker_sum: &[f32; TacticalZoneId::COUNT],
        other_missing_carry_prob: &[f32; TacticalZoneId::COUNT],
    ) -> [f32; TacticalZoneId::COUNT] {
        if self.stage2_trees.is_empty() {
            return *stage1_probs;
        }
        let mut max_l1 = f32::NEG_INFINITY;
        let mut max_other = 0.0f32;
        for zi in 0..TacticalZoneId::COUNT {
            if stage1_logits[zi].is_finite() {
                if stage1_logits[zi] > max_l1 {
                    max_l1 = stage1_logits[zi];
                }
                if other_missing_prob_sum[zi] > max_other {
                    max_other = other_missing_prob_sum[zi];
                }
            }
        }
        if !max_l1.is_finite() {
            return *stage1_probs;
        }
        let missing_norm = (query.missing_secs.clamp(0.0, 60.0)) / 30.0;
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
        let missing_enemies_norm = (ctx.missing_enemies.min(5) as f32) / 5.0;
        let s2_temp = self.stage2_temperature.max(0.10);

        let mut logits = [f32::NEG_INFINITY; TacticalZoneId::COUNT];
        let mut max_logit = f32::NEG_INFINITY;
        for zi in 0..TacticalZoneId::COUNT {
            if !stage1_logits[zi].is_finite() {
                continue;
            }
            let z = &geom.zones[zi];
            let mut adj_other = 0.0f32;
            for e in &z.edges {
                if !e.via_twin_gate {
                    adj_other = adj_other.max(other_missing_prob_sum[e.to.index()]);
                }
            }
            let s2_feats: [f32; STAGE2_FEATURE_DIM] = [
                (stage1_logits[zi] - max_l1).clamp(-12.0, 0.0),
                stage1_probs[zi],
                other_missing_prob_sum[zi].clamp(0.0, 4.0),
                other_missing_playmaker_sum[zi].clamp(0.0, 4.0),
                other_missing_carry_prob[zi].clamp(0.0, 1.0),
                adj_other.clamp(0.0, 4.0),
                (other_missing_prob_sum[zi] - max_other).clamp(-4.0, 0.0),
                missing_norm,
                role_is_carry,
                role_is_support,
                ctx.ally_core_exposure[zi].clamp(0.0, 2.0),
                if z.id.owner_side() == Some(ctx.enemy_side) {
                    1.0
                } else {
                    0.0
                },
                (ctx.farm_zone_attr[zi] / 3.0).clamp(0.0, 1.5),
                missing_enemies_norm,
            ];
            let mut delta = 0.0f32;
            for tree in &self.stage2_trees {
                delta += tree.eval(&s2_feats);
            }
            let logit = (stage1_logits[zi] + delta) / s2_temp;
            logits[zi] = logit;
            if logit > max_logit {
                max_logit = logit;
            }
        }
        softmax_reachable(
            &logits,
            max_logit,
            query.last_seen_zone.unwrap_or(ctx.enemy_base).index(),
        )
    }
}

fn softmax_reachable(
    logits: &[f32; TacticalZoneId::COUNT],
    max_logit: f32,
    fallback_z: usize,
) -> [f32; TacticalZoneId::COUNT] {
    let mut probs = [0.0f32; TacticalZoneId::COUNT];
    if !max_logit.is_finite() {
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
        probs[fallback_z] = 1.0;
    }
    probs
}

// ============================================================================
// Causal Short-Term Enemy Trajectory Memory (Zero Fog Leakage, Tick-Rate Invariant)
// ============================================================================

/// Maintains strictly causal, player-observable short-term trajectory memory for one enemy hero.
/// Updated identically on every tick in both `TacticalEngine` and `rosh-replay-audit`.
#[derive(Debug, Clone)]
pub struct EnemyTrajectoryMemory {
    /// Current (most recently observed) visible zone and world position.
    cur_visible_zone: Option<TacticalZoneId>,
    cur_visible_world: Option<[f32; 2]>,
    /// Previous distinct observed zone prior to `cur_visible_zone`.
    pub prev_seen_zone: Option<TacticalZoneId>,
    /// World position recorded right before leaving `prev_seen_zone`.
    pub prev_seen_world: Option<[f32; 2]>,
    /// Exponentially decayed recent visible dwell seconds per zone (half-life ~90s).
    zone_dwell: [f32; TacticalZoneId::COUNT],
    /// Continuous visible duration (seconds) right before the current fog episode.
    pub last_visible_streak_secs: f32,
    /// Scalar movement speed (world units/sec) frozen right before entering fog.
    pub last_exit_speed: f32,
    was_visible: bool,
    was_alive: bool,
}

impl Default for EnemyTrajectoryMemory {
    fn default() -> Self {
        Self {
            cur_visible_zone: None,
            cur_visible_world: None,
            prev_seen_zone: None,
            prev_seen_world: None,
            zone_dwell: [0.0; TacticalZoneId::COUNT],
            last_visible_streak_secs: 0.0,
            last_exit_speed: 0.0,
            was_visible: false,
            was_alive: true,
        }
    }
}

impl EnemyTrajectoryMemory {
    pub fn update(&mut self, dt: f32, motion: Option<&TrackedEnemyMotion>) {
        let dt_c = dt.clamp(0.0, 5.0);
        // Smooth exponential decay (~90s half-life: exp(-ln(2) * dt / 90) ~= exp(-dt / 130))
        let decay = (-dt_c / 130.0).exp();
        for d in &mut self.zone_dwell {
            *d *= decay;
        }
        let Some(m) = motion else {
            return;
        };
        if !m.alive {
            self.was_alive = false;
            self.was_visible = false;
            self.last_visible_streak_secs = 0.0;
            self.last_exit_speed = 0.0;
            return;
        }
        if !self.was_alive && m.alive {
            // Public respawn event: hero re-enters from fountain; clear pre-death transition vector
            self.was_alive = true;
            self.was_visible = false;
            self.cur_visible_zone = None;
            self.cur_visible_world = None;
            self.prev_seen_zone = None;
            self.prev_seen_world = None;
            self.last_visible_streak_secs = 0.0;
            self.last_exit_speed = 0.0;
            return;
        }
        if m.visible_now {
            if let Some(obs_z) = m.last_seen_zone {
                self.zone_dwell[obs_z.index()] += dt_c;
                if let Some(cur_z) = self.cur_visible_zone {
                    if cur_z != obs_z {
                        self.prev_seen_zone = Some(cur_z);
                        self.prev_seen_world = self.cur_visible_world;
                    }
                }
                self.cur_visible_zone = Some(obs_z);
                if m.last_seen_world.is_some() {
                    self.cur_visible_world = m.last_seen_world;
                }
            }
            if self.was_visible {
                self.last_visible_streak_secs = (self.last_visible_streak_secs + dt_c).min(60.0);
            } else {
                self.last_visible_streak_secs = dt_c.max(0.5);
            }
            let [vx, vy] = m.velocity_world_per_sec;
            self.last_exit_speed = (vx * vx + vy * vy).sqrt().clamp(0.0, 900.0);
            self.was_visible = true;
        } else {
            self.was_visible = false;
        }
    }

    /// Returns normalized recent-2-minute visible zone affinity (`[0..1]` per zone, plus 0.30x
    /// 1-hop neighbor smoothing).
    pub fn normalized_zone_affinity(&self, geom: &MapGeometry742a) -> [f32; TacticalZoneId::COUNT] {
        let total: f32 = self.zone_dwell.iter().sum();
        if total <= 1.0 {
            return [0.0; TacticalZoneId::COUNT];
        }
        let mut base = [0.0f32; TacticalZoneId::COUNT];
        for (dst, &dw) in base.iter_mut().zip(self.zone_dwell.iter()) {
            *dst = (dw / total).clamp(0.0, 1.0);
        }
        let mut out = base;
        for z in &geom.zones {
            let zi = z.id.index();
            let mut max_nb = 0.0f32;
            for e in &z.edges {
                if !e.via_twin_gate {
                    max_nb = max_nb.max(base[e.to.index()]);
                }
            }
            out[zi] = (base[zi] + 0.30 * max_nb).clamp(0.0, 1.2);
        }
        out
    }
}

// ============================================================================
// Shared Frame Context & Exact 68-Feature Extractor (Train == Serve)
// ============================================================================

/// Summary of one missing enemy's public last-seen departure (for co-missing smoke/duo detection).
#[derive(Debug, Clone, Copy)]
pub struct MissingDepartureInfo {
    pub hero_id: u32,
    pub last_seen_zone: TacticalZoneId,
    pub missing_secs: f32,
}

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
    pub future_wave_pressure: [f32; TacticalZoneId::COUNT],
    pub ally_core_exposure: [f32; TacticalZoneId::COUNT],
    pub adj_ally_core_exposure: [f32; TacticalZoneId::COUNT],
    pub shadow_anchor: [f32; TacticalZoneId::COUNT],
    pub visible_enemy_cores: [f32; TacticalZoneId::COUNT],
    pub visible_enemy_supports: [f32; TacticalZoneId::COUNT],
    pub visible_enemy_fight_heat: [f32; TacticalZoneId::COUNT],
    pub missing_departures: Vec<MissingDepartureInfo>,
    pub alive_enemy_tower_worlds: Vec<[f32; 2]>,
    pub enemy_outpost_world: Option<[f32; 2]>,
    pub enemy_outer_towers_alive: u8,
    pub ally_outer_towers_alive: u8,
    pub zone_walk_dist_units: [[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT],
}

impl FogFeatureContext {
    /// Canonical causal frame context builder called identically by BOTH `TacticalEngine`
    /// (live runtime) and `rosh-replay-audit` (offline `.dem` feature export).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        geom: &MapGeometry742a,
        walk_dist_units: &[[f32; TacticalZoneId::COUNT]; TacticalZoneId::COUNT],
        lane_samplers: &[LaneSplineSampler; 3],
        ally_side: Side,
        map_clock: &LiveMapClockState,
        mm: &MinimapFrameResult,
        tracked_enemies: &HashMap<u32, TrackedEnemyMotion>,
        enemy_roster: &[(u32, Position)],
        extra_ally_cores: &[([f32; 2], bool)],
    ) -> (Self, Vec<[f32; 2]>) {
        let clock = map_clock.clock_time;
        let enemy_side = ally_side.opposite();
        let ally_base = match ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let enemy_base = match enemy_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };

        let mut ally_tower_in_zone = [false; TacticalZoneId::COUNT];
        let mut enemy_tower_in_zone = [false; TacticalZoneId::COUNT];
        let mut alive_enemy_tower_worlds = Vec::with_capacity(14);
        alive_enemy_tower_worlds.push(geom.zones[enemy_base.index()].center_world);
        let mut enemy_outer_towers_alive = 0u8;
        let mut ally_outer_towers_alive = 0u8;
        for t in &geom.towers {
            let alive = if let Some(&(hp, _)) = map_clock.building_hp.get(&t.entity_name) {
                hp > 0
            } else if t.tier <= 2 {
                mm.outer_tower_alive
                    .get(&t.entity_name)
                    .copied()
                    .unwrap_or(true)
            } else {
                true
            };
            if alive {
                if t.side == ally_side {
                    ally_tower_in_zone[t.zone_id.index()] = true;
                    if t.tier <= 2 {
                        ally_outer_towers_alive = ally_outer_towers_alive.saturating_add(1);
                    }
                } else {
                    enemy_tower_in_zone[t.zone_id.index()] = true;
                    alive_enemy_tower_worlds.push([t.world_x, t.world_y]);
                    if t.tier <= 2 {
                        enemy_outer_towers_alive = enemy_outer_towers_alive.saturating_add(1);
                    }
                }
            }
        }
        let enemy_outpost_world = side_outpost_world(geom, enemy_side);

        let mut missing_enemies = 0usize;
        let mut visible_enemy_positions = Vec::new();
        let mut shadow_anchor = [0.0f32; TacticalZoneId::COUNT];
        let mut visible_enemy_cores = [0.0f32; TacticalZoneId::COUNT];
        let mut visible_enemy_supports = [0.0f32; TacticalZoneId::COUNT];
        let mut visible_total_in_zone = [0.0f32; TacticalZoneId::COUNT];
        let mut missing_departures = Vec::with_capacity(5);

        for &(hid, pos) in enemy_roster {
            let Some(m) = tracked_enemies.get(&hid) else {
                continue;
            };
            if !m.alive {
                continue;
            }
            if !m.visible_now && m.missing_secs >= 4.0 {
                missing_enemies += 1;
                if let Some(lz) = m.last_seen_zone {
                    missing_departures.push(MissingDepartureInfo {
                        hero_id: hid,
                        last_seen_zone: lz,
                        missing_secs: m.missing_secs,
                    });
                }
            } else if m.visible_now {
                if let Some(w) = m.last_seen_world {
                    visible_enemy_positions.push(w);
                }
                if let Some(vz) = m.last_seen_zone {
                    let vzi = vz.index();
                    visible_total_in_zone[vzi] += 1.0;
                    let is_core = matches!(pos, Position::Safe | Position::Mid | Position::Off);
                    if is_core {
                        visible_enemy_cores[vzi] += 1.0;
                    } else {
                        visible_enemy_supports[vzi] += 1.0;
                    }
                    if vz != enemy_base && is_core {
                        let depth_mult = if vz.owner_side() == Some(ally_side) {
                            1.35
                        } else if vz.owner_side().is_none() {
                            1.15
                        } else {
                            0.85
                        };
                        let core_mult = if pos == Position::Safe { 1.25 } else { 1.0 };
                        let base_w = depth_mult * core_mult;
                        shadow_anchor[vzi] += base_w;
                        for e in &geom.zones[vzi].edges {
                            let behind = if e.to.owner_side() == Some(enemy_side) {
                                0.85
                            } else if e.to.owner_side().is_none() {
                                0.70
                            } else {
                                0.45
                            };
                            shadow_anchor[e.to.index()] += base_w * behind;
                        }
                    }
                }
            }
        }

        // Propagated visible enemy cluster / active fight heat (strong late-game magnet!)
        let mut visible_enemy_fight_heat = [0.0f32; TacticalZoneId::COUNT];
        for z in &geom.zones {
            let zi = z.id.index();
            let vc = visible_total_in_zone[zi];
            if vc <= 0.0 || z.id == enemy_base {
                continue;
            }
            let territory_mult = if z.id.owner_side() == Some(ally_side) {
                1.25
            } else if z.id.owner_side().is_none() {
                1.0
            } else {
                0.65
            };
            let cluster_bonus = if vc >= 2.0 { 1.35 } else { 0.70 };
            let local_heat = (vc * 0.45 * territory_mult * cluster_bonus).clamp(0.0, 2.0);
            visible_enemy_fight_heat[zi] += local_heat;
            for e in &z.edges {
                if !e.via_twin_gate {
                    visible_enemy_fight_heat[e.to.index()] += local_heat * 0.45;
                }
            }
        }

        // Ally core exposure (merging minimap ally cores + optional self hero without duplicates)
        let mut ally_cores: Vec<([f32; 2], bool)> = mm
            .ally_core_positions
            .iter()
            .map(|&(_, w)| (w, false))
            .collect();
        for &(ew, low_hp) in extra_ally_cores {
            if let Some(existing) = ally_cores.iter_mut().find(|(w, _)| dist2d(*w, ew) <= 900.0) {
                existing.1 |= low_hp;
            } else {
                ally_cores.push((ew, low_hp));
            }
        }

        let mut ally_core_exposure = [0.0f32; TacticalZoneId::COUNT];
        for (ci, &(cw, low_hp)) in ally_cores.iter().enumerate() {
            let az = geom.locate_zone(cw[0], cw[1]);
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
            if ally_tower_in_zone[az.index()] && az.owner_side() == Some(ally_side) {
                exp *= 0.65;
            }
            if visible_enemy_positions
                .iter()
                .any(|ep| dist2d(cw, *ep) <= 1800.0)
            {
                exp += 0.40;
            }
            if low_hp {
                exp += 0.25;
            }
            let nearby_other = ally_cores
                .iter()
                .enumerate()
                .filter(|&(oi, &(ow, _))| oi != ci && dist2d(cw, ow) <= 1800.0)
                .count();
            if nearby_other == 0 && ally_cores.len() >= 2 {
                exp *= 1.25;
            } else if nearby_other >= 2 {
                exp *= 0.65;
            }
            ally_core_exposure[az.index()] += exp.clamp(0.0, 1.5);
        }

        let mut adj_ally_core_exposure = [0.0f32; TacticalZoneId::COUNT];
        for z in &geom.zones {
            let zi = z.id.index();
            let mut best = ally_core_exposure[zi];
            for e in &z.edges {
                if !e.via_twin_gate {
                    best = best.max(ally_core_exposure[e.to.index()]);
                }
            }
            adj_ally_core_exposure[zi] = best;
        }

        // Dynamic 7.42a farm attractiveness (scales with 7.42a Flooded camp evolution & 7:30 bounty)
        let mut farm_zone_attr = [0.12f32; TacticalZoneId::COUNT];
        for z in &geom.zones {
            let zi = z.id.index();
            let mut w = 0.12f32;
            if z.id == enemy_base {
                w = 0.08;
            } else {
                let mut zone_gold = 0.0f32;
                for &cidx in &z.camp_indices {
                    if let Some(camp) = geom.camps.get(cidx) {
                        let (g, _) = camp.expected_bounty_at(clock, camp.avg_creep_count);
                        zone_gold += g;
                    }
                }
                let camp_norm = (zone_gold / 240.0).clamp(0.0, 2.2);
                if z.id.owner_side() == Some(enemy_side) {
                    w += 0.85 + 0.85 * camp_norm;
                    if z.id.is_main_jungle()
                        || matches!(
                            z.id,
                            TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle
                        )
                    {
                        w += 0.45;
                    }
                } else if z.id.owner_side().is_none() {
                    w += 0.25 + 0.45 * camp_norm;
                } else {
                    w += 0.10 * camp_norm;
                }
            }
            farm_zone_attr[zi] = w;
        }

        // Current lane wave pressure + 15s forward-projected enemy tower/zone wave arrival pressure
        let mut lane_wave_pressure = [0.0f32; TacticalZoneId::COUNT];
        let mut future_wave_pressure = [0.0f32; TacticalZoneId::COUNT];
        let mut creep_worlds = Vec::with_capacity(3);
        let push_dir_to_enemy = if enemy_side == Side::Dire {
            1.0f32
        } else {
            -1.0f32
        };

        for cf in &mm.creep_fronts {
            if let Some(w) = cf.world_pos {
                creep_worlds.push(w);
            }
            if let Some(cz) = cf.zone_id {
                let base_p = if cf.is_clashing { 1.15 } else { 0.70 };
                let side_mult = if cz.owner_side() == Some(enemy_side) {
                    1.35
                } else if cz.owner_side().is_none() {
                    1.0
                } else {
                    0.75
                };
                lane_wave_pressure[cz.index()] += base_p * side_mult;
                for e in &geom.zones[cz.index()].edges {
                    if !e.via_twin_gate {
                        lane_wave_pressure[e.to.index()] += 0.30 * base_p;
                    }
                }
                if cz.owner_side() == Some(enemy_side) && cz != enemy_base {
                    farm_zone_attr[cz.index()] *= 1.30;
                }
            }
            // Project 15s forward along exact 7.42a lane spline when wave is pushing toward enemy
            let li = (cf.lane as usize).min(2);
            if let Some(cur_p) = cf.progress_rad_to_dire {
                let sampler = &lane_samplers[li];
                if sampler.is_valid() {
                    let step_p = (15.0 * 325.0) / sampler.total_len().max(4000.0);
                    let ally_pushing = !cf.is_clashing
                        && ((enemy_side == Side::Dire && cf.rad_front_progress.is_some())
                            || (enemy_side == Side::Radiant && cf.dire_front_progress.is_some()));
                    let proj_p = if ally_pushing {
                        (cur_p + push_dir_to_enemy * step_p).clamp(0.05, 0.95)
                    } else {
                        (cur_p + push_dir_to_enemy * step_p * 0.45).clamp(0.05, 0.95)
                    };
                    let proj_w = sampler.sample_progress(proj_p);
                    let proj_z = geom.locate_zone(proj_w[0], proj_w[1]);
                    let mut fp = if ally_pushing { 1.15 } else { 0.60 };
                    if enemy_tower_in_zone[proj_z.index()] {
                        fp *= 1.40;
                    }
                    if proj_z.owner_side() == Some(enemy_side) {
                        fp *= 1.20;
                    }
                    future_wave_pressure[proj_z.index()] += fp;
                }
            }
        }

        let ctx = Self {
            clock,
            daytime: map_clock.daytime,
            ally_side,
            enemy_side,
            ally_base,
            enemy_base,
            roshan_alive: map_clock.roshan_state == "alive" || map_clock.roshan_state.is_empty(),
            missing_enemies,
            ally_tower_in_zone,
            enemy_tower_in_zone,
            farm_zone_attr,
            lane_wave_pressure,
            future_wave_pressure,
            ally_core_exposure,
            adj_ally_core_exposure,
            shadow_anchor,
            visible_enemy_cores,
            visible_enemy_supports,
            visible_enemy_fight_heat,
            missing_departures,
            alive_enemy_tower_worlds,
            enemy_outpost_world,
            enemy_outer_towers_alive,
            ally_outer_towers_alive,
            zone_walk_dist_units: *walk_dist_units,
        };
        (ctx, creep_worlds)
    }
}

/// Per-enemy query state for scoring all 18 candidate zones.
#[derive(Debug, Clone)]
pub struct EnemyFogQuery {
    pub hero_id: u32,
    pub assigned_pos: Position,
    pub farm_vs_gank_bias: f32,
    pub base_move_speed: f32,
    pub eff_move_speed: f32,
    pub global_reach: Option<GlobalReachKind>,
    pub missing_secs: f32,
    pub just_respawned: bool,
    pub last_seen_zone: Option<TacticalZoneId>,
    pub last_seen_world: Option<[f32; 2]>,
    pub exit_heading: Option<([f32; 2], f32)>,
    pub prev_seen_zone: Option<TacticalZoneId>,
    pub prev_seen_world: Option<[f32; 2]>,
    pub recent_zone_affinity: [f32; TacticalZoneId::COUNT],
    pub exit_speed: f32,
    pub visible_streak_secs: f32,
}

/// Computes `7.42a` timed-objective urgency `[0..1]` for candidate zone `z`:
/// `(rune_urgency, lotus_wisdom_combined, roshan_urgency, tormentor_urgency, wisdom_only_urgency)`.
pub fn compute_objective_urgencies_742a(
    clock: i32,
    daytime: bool,
    roshan_alive: bool,
    z: TacticalZoneId,
) -> (f32, f32, f32, f32, f32) {
    // 1. River Runes: Water Runes at 2:00 / 4:00; Power Runes every 2:00 from 6:00+
    let rune_urgency = if matches!(
        z,
        TacticalZoneId::TopPowerRune | TacticalZoneId::MidRiver | TacticalZoneId::BotPowerRune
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

    // 2. Lotus Pools (every 3:00 -> 180s near Safe/Off outer sidelanes)
    let mut lotus_u = 0.0f32;
    if clock >= 150
        && matches!(
            z,
            TacticalZoneId::TopLaneMidpoint
                | TacticalZoneId::BotLaneMidpoint
                | TacticalZoneId::RadiantSafeOuter
                | TacticalZoneId::DireSafeOuter
                | TacticalZoneId::RadiantTormentor
                | TacticalZoneId::DireTormentor
        )
    {
        let phase = clock.rem_euclid(180);
        let dist = if phase >= 155 {
            180 - phase
        } else if phase <= 15 {
            phase
        } else {
            99
        };
        if dist <= 25 {
            lotus_u = (1.0 - dist as f32 / 25.0).clamp(0.0, 1.0) * 0.85;
        }
    }

    // 3. Wisdom Shrines (every 7:00 -> 420s at Radiant/Dire OffOuter)
    let mut wisdom_u = 0.0f32;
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
            wisdom_u = (1.0 - dist as f32 / 30.0).clamp(0.0, 1.0);
        }
    }
    let lotus_wisdom_urgency = lotus_u.max(wisdom_u);

    // 4. Active day/night Roshan pit (7.42a: Bottom pit during day, Top pit during night)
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

    // 5. Active day/night Tormentor (7.42a: spawns opposite Roshan at 15:00/20:00+, respawns 10m)
    let tormentor_urgency = if clock >= 870 {
        let active_torm = if daytime {
            TacticalZoneId::DireTormentor
        } else {
            TacticalZoneId::RadiantTormentor
        };
        if z == active_torm {
            let first_spawn_dist = ((clock - 900).abs()).min((clock - 1200).abs());
            if first_spawn_dist <= 90 {
                (1.0 - first_spawn_dist as f32 / 90.0).clamp(0.35, 1.0)
            } else {
                0.35
            }
        } else {
            0.0
        }
    } else {
        0.0
    };

    (
        rune_urgency,
        lotus_wisdom_urgency,
        roshan_urgency,
        tormentor_urgency,
        wisdom_u,
    )
}

/// Extracts exact 68-dim feature vectors for ALL 18 candidate zones in one pass (including
/// Group-Relative / Listwise features `44..50` across all reachable zones).
/// Used identically during offline `.dem` training export and live `rosh-core` inference.
pub fn extract_all_zone_features(
    geom: &MapGeometry742a,
    ctx: &FogFeatureContext,
    query: &EnemyFogQuery,
    reach_gate: &[f32; TacticalZoneId::COUNT],
    vision_cov: &[f32; TacticalZoneId::COUNT],
) -> [[f32; FOG_FEATURE_DIM]; TacticalZoneId::COUNT] {
    let last_z = query.last_seen_zone.unwrap_or(ctx.enemy_base);
    let last_zi = last_z.index();
    let missing_norm = (query.missing_secs.clamp(0.0, 60.0)) / 30.0;
    let speed = query.eff_move_speed.clamp(260.0, 580.0);

    let role_is_carry = if query.assigned_pos == Position::Safe {
        1.0
    } else {
        0.0
    };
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
    let missing_enemies_norm = (ctx.missing_enemies.min(5) as f32) / 5.0;

    let axis_sign = if ctx.enemy_side == Side::Radiant {
        1.0f32
    } else {
        -1.0f32
    };
    let origin = query
        .last_seen_world
        .unwrap_or(geom.zones[last_zi].center_world);
    let last_seen_diag_depth = (axis_sign * (origin[0] + origin[1]) / 14_000.0).clamp(-1.0, 1.0);
    let last_seen_wing_pos = (axis_sign * (origin[1] - origin[0]) / 14_000.0).clamp(-1.0, 1.0);

    // Precompute macro transition vector (prev_seen_world -> last_seen_world)
    let macro_dir = query.prev_seen_world.and_then(|pw| {
        let dx = origin[0] - pw[0];
        let dy = origin[1] - pw[1];
        let d = (dx * dx + dy * dy).sqrt();
        if d >= 600.0 {
            Some([dx / d, dy / d])
        } else {
            None
        }
    });
    let exit_speed_norm = (query.exit_speed / 450.0).clamp(0.0, 1.5);
    let visible_streak_norm = (query.visible_streak_secs / 15.0).clamp(0.0, 1.0);

    // Precompute co-missing enemies departing within +-10s and <= 1 walk hop of last_seen_zone
    let mut co_missing_cnt = 0.0f32;
    for dep in &ctx.missing_departures {
        if dep.hero_id == query.hero_id {
            continue;
        }
        if (dep.missing_secs - query.missing_secs).abs() > 10.0 {
            continue;
        }
        let near = dep.last_seen_zone == last_z
            || geom.zones[last_zi]
                .edges
                .iter()
                .any(|e| !e.via_twin_gate && e.to == dep.last_seen_zone);
        if near {
            co_missing_cnt += 1.0;
        }
    }
    let co_missing_near_last_seen = (co_missing_cnt / 4.0).clamp(0.0, 1.0);

    let min_phase_rad = 2.0 * std::f32::consts::PI * ((ctx.clock.rem_euclid(60) as f32) / 60.0);
    let minute_phase_sin = min_phase_rad.sin();
    let minute_phase_cos = min_phase_rad.cos();

    let hero_mobility_tier = match query.global_reach {
        Some(GlobalReachKind::GlobalTeleport) | Some(GlobalReachKind::GlobalCharge) => 1.0,
        Some(GlobalReachKind::LongRangeZip) => 0.6,
        _ if query.base_move_speed >= 315.0 => 0.3,
        _ => 0.0,
    };
    let map_tower_balance =
        ((ctx.enemy_outer_towers_alive as f32 - ctx.ally_outer_towers_alive as f32) / 6.0)
            .clamp(-1.0, 1.0);

    let mut out = [[0.0f32; FOG_FEATURE_DIM]; TacticalZoneId::COUNT];

    // Group-level accumulators for Group-Relative features (44..50)
    let mut reachable_cnt = 0.0f32;
    let mut min_alt_walk_norm = f32::INFINITY;
    let mut max_reach_farm = 0.0f32;
    let mut max_reach_wave = 0.0f32;
    let mut max_reach_exp = 0.0f32;
    let mut sum_reach_vis = 0.0f32;

    for zi in 0..TacticalZoneId::COUNT {
        let z = &geom.zones[zi];
        let gate = reach_gate[zi].clamp(0.0, 1.0);
        let is_last_seen = if zi == last_zi { 1.0 } else { 0.0 };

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

        let walk_secs = if zi == last_zi {
            0.0
        } else if let Some(lw) = query.last_seen_world {
            let direct_d = dist2d(z.center_world, lw);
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
        let (
            z_rune_urgency,
            z_lotus_wisdom_urgency,
            z_roshan_urgency,
            z_tormentor_urgency,
            z_wisdom_urgency,
        ) = compute_objective_urgencies_742a(ctx.clock, ctx.daytime, ctx.roshan_alive, z.id);
        let z_ally_tower_alive = if ctx.ally_tower_in_zone[zi] { 1.0 } else { 0.0 };
        let z_ally_core_exposure = ctx.ally_core_exposure[zi].clamp(0.0, 2.0);
        let z_adj_ally_core_exposure = ctx.adj_ally_core_exposure[zi].clamp(0.0, 2.0);
        let z_shadow_enemy_core = ctx.shadow_anchor[zi].clamp(0.0, 2.5);
        let z_ally_vision_cov = vision_cov[zi].clamp(0.0, 1.0);

        let z_is_triangle = if matches!(
            z.id,
            TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle
        ) {
            1.0
        } else {
            0.0
        };
        let z_is_main_jungle = if z.id.is_main_jungle() { 1.0 } else { 0.0 };
        let z_is_river_or_mid = if z.id.is_river_or_mid() { 1.0 } else { 0.0 };
        let z_is_outer_lane = if z.id.is_outer_lane() { 1.0 } else { 0.0 };

        let z_diag_depth =
            (axis_sign * (z.center_world[0] + z.center_world[1]) / 14_000.0).clamp(-1.0, 1.0);
        let retreat_toward_enemy_base = (last_seen_diag_depth - z_diag_depth).clamp(-2.0, 2.0);
        let z_wing_pos =
            (axis_sign * (z.center_world[1] - z.center_world[0]) / 14_000.0).clamp(-1.0, 1.0);
        let wing_delta_norm = (z_wing_pos - last_seen_wing_pos).abs().clamp(0.0, 2.0);
        let tp_shortcut_signal = if zi != last_zi
            && gate > 0.5
            && walk_secs > query.missing_secs + 3.0
            && z_enemy_tower_alive > 0.5
        {
            1.0
        } else {
            0.0
        };

        // Group B: Trajectory memory
        let is_prev_seen_zone = if zi != last_zi && query.prev_seen_zone == Some(z.id) {
            1.0
        } else {
            0.0
        };
        let prev_to_last_cos = if zi == last_zi {
            0.0
        } else if let Some(mdir) = macro_dir {
            let dx = z.center_world[0] - origin[0];
            let dy = z.center_world[1] - origin[1];
            let d = (dx * dx + dy * dy).sqrt();
            if d > 150.0 {
                let c = (dx * mdir[0] + dy * mdir[1]) / d;
                let decay = (1.0 - query.missing_secs / 40.0).clamp(0.15, 1.0);
                c * decay
            } else {
                0.0
            }
        } else {
            0.0
        };
        let recent_zone_affinity = query.recent_zone_affinity[zi].clamp(0.0, 1.2);

        // Group C: Multi-enemy joint context
        let z_visible_enemy_cores = (ctx.visible_enemy_cores[zi] / 3.0).clamp(0.0, 1.0);
        let z_visible_enemy_supports = (ctx.visible_enemy_supports[zi] / 2.0).clamp(0.0, 1.0);
        let z_visible_enemy_fight_heat = ctx.visible_enemy_fight_heat[zi].clamp(0.0, 2.0);

        // Group D: Continuous TP geometry (alive enemy towers + enemy Triangle Outpost)
        let mut min_tp_secs = 45.0f32;
        for &tw in &ctx.alive_enemy_tower_worlds {
            let edge_d = (dist2d(tw, z.center_world) - 0.50 * z.radius_world).max(0.0);
            let t_tp = 3.0 + edge_d / speed;
            if t_tp < min_tp_secs {
                min_tp_secs = t_tp;
            }
        }
        if let Some(op) = ctx.enemy_outpost_world {
            let edge_d = (dist2d(op, z.center_world) - 0.50 * z.radius_world).max(0.0);
            let t_op = 6.0 + edge_d / speed;
            if t_op < min_tp_secs {
                min_tp_secs = t_op;
            }
        }
        let tp_total_time_norm = (min_tp_secs / 20.0).clamp(0.0, 2.5);
        let tp_time_saved_norm = if zi == last_zi {
            0.0
        } else {
            ((walk_secs - min_tp_secs).max(0.0) / 15.0).clamp(0.0, 2.0)
        };
        let z_future_wave_pressure = ctx.future_wave_pressure[zi].clamp(0.0, 2.5);

        if gate > 1e-4 {
            reachable_cnt += 1.0;
            if zi != last_zi && walk_time_norm < min_alt_walk_norm {
                min_alt_walk_norm = walk_time_norm;
            }
            if z_farm_attr_norm > max_reach_farm {
                max_reach_farm = z_farm_attr_norm;
            }
            if z_lane_wave_pressure > max_reach_wave {
                max_reach_wave = z_lane_wave_pressure;
            }
            if z_ally_core_exposure > max_reach_exp {
                max_reach_exp = z_ally_core_exposure;
            }
            sum_reach_vis += z_ally_vision_cov;
        }

        out[zi] = [
            is_last_seen,
            missing_norm,
            is_last_seen * missing_norm,
            walk_time_norm,
            excess_margin,
            gate,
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
            // Group A placeholders (filled immediately below)
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            // Group B
            is_prev_seen_zone,
            prev_to_last_cos,
            recent_zone_affinity,
            exit_speed_norm,
            visible_streak_norm,
            // Group C
            z_visible_enemy_cores,
            z_visible_enemy_supports,
            z_visible_enemy_fight_heat,
            co_missing_near_last_seen,
            // Group D
            tp_total_time_norm,
            tp_time_saved_norm,
            minute_phase_sin,
            minute_phase_cos,
            z_tormentor_urgency,
            z_wisdom_urgency,
            z_future_wave_pressure,
            hero_mobility_tier,
            map_tower_balance,
        ];
    }

    // Second ultra-cheap pass over 18 zones to populate Group-Relative / Listwise features (44..50)
    let reach_cnt_norm = (reachable_cnt / TacticalZoneId::COUNT as f32).clamp(0.0, 1.0);
    let mean_reach_vis = if reachable_cnt > 0.5 {
        sum_reach_vis / reachable_cnt
    } else {
        0.0
    };
    let min_alt_w = if min_alt_walk_norm.is_finite() {
        min_alt_walk_norm
    } else {
        0.0
    };
    for (zi, row) in out.iter_mut().enumerate() {
        let walk_vs_min = if zi == last_zi {
            0.0
        } else {
            (row[3] - min_alt_w).clamp(-0.5, 2.5)
        };
        row[44] = reach_cnt_norm;
        row[45] = walk_vs_min;
        row[46] = (row[19] - max_reach_farm).clamp(-2.0, 0.5);
        row[47] = (row[20] - max_reach_wave).clamp(-2.0, 0.5);
        row[48] = (row[27] - max_reach_exp).clamp(-2.0, 0.5);
        row[49] = (row[30] - mean_reach_vis).clamp(-1.0, 1.0);
    }

    out
}

/// Builds the 14-dim Zone-Level Pre-Gank Danger feature vector for candidate zone `zi`.
#[allow(clippy::too_many_arguments)]
pub fn extract_zone_danger_features(
    geom: &MapGeometry742a,
    ctx: &FogFeatureContext,
    zi: usize,
    expected_enemies_per_zone: &[f32; TacticalZoneId::COUNT],
    any_enemy_prob_z: f32,
    playmaker_expected_z: f32,
    visible_enemies_here: f32,
    max_single_enemy_prob_z: f32,
    vision_cov_z: f32,
) -> [f32; ZONE_DANGER_FEATURE_DIM] {
    let z = &geom.zones[zi];
    let mut adj_exp = 0.0f32;
    for e in &z.edges {
        if !e.via_twin_gate {
            adj_exp += expected_enemies_per_zone[e.to.index()];
        }
    }
    [
        expected_enemies_per_zone[zi].clamp(0.0, 5.0),
        any_enemy_prob_z.clamp(0.0, 1.0),
        playmaker_expected_z.clamp(0.0, 4.0),
        (visible_enemies_here / 3.0).clamp(0.0, 1.5),
        (adj_exp / 3.0).clamp(0.0, 2.0),
        max_single_enemy_prob_z.clamp(0.0, 1.0),
        ctx.ally_core_exposure[zi].clamp(0.0, 2.0),
        ctx.adj_ally_core_exposure[zi].clamp(0.0, 2.0),
        vision_cov_z.clamp(0.0, 1.0),
        if ctx.ally_tower_in_zone[zi] { 1.0 } else { 0.0 },
        if ctx.enemy_tower_in_zone[zi] {
            1.0
        } else {
            0.0
        },
        if z.id.owner_side() == Some(ctx.enemy_side) {
            1.0
        } else {
            0.0
        },
        (ctx.missing_enemies.min(5) as f32) / 5.0,
        (ctx.clock.clamp(0, 3600) as f32) / 1800.0,
    ]
}

/// Projects the canonical 14-dim zone danger vector onto the 12-dim victim-unbiased ambush
/// feature subset (dropping `ally_core_exposure` and `adj_ally_core_exposure` at indices 6..=7).
#[inline]
pub fn extract_zone_ambush_features(
    z_feats: &[f32; ZONE_DANGER_FEATURE_DIM],
) -> [f32; ZONE_AMBUSH_FEATURE_DIM] {
    [
        z_feats[0],
        z_feats[1],
        z_feats[2],
        z_feats[3],
        z_feats[4],
        z_feats[5],
        z_feats[8],
        z_feats[9],
        z_feats[10],
        z_feats[11],
        z_feats[12],
        z_feats[13],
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
            zone_count: Some(TacticalZoneId::COUNT),
            feature_names: FOG_FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
            base_score: 0.0,
            temperature: 1.0,
            bucket_temperatures: None,
            neg_vision_strength: 1.5,
            reach_gate_log_weight: 0.55,
            trees: vec![GbdtTree {
                nodes: vec![GbdtNode {
                    f: -1,
                    v: 0.0,
                    l: 0,
                    r: 0,
                }],
            }],
            long_trees: Vec::new(),
            split_blend_range: None,
            stage2_trees: Vec::new(),
            stage2_temperature: 1.0,
            zone_danger_trees: Vec::new(),
            zone_danger_base_score: 0.0,
            zone_danger_temp: 1.0,
            zone_danger_bias: 0.0,
            zone_ambush_trees: Vec::new(),
            zone_ambush_base_score: 0.0,
            zone_ambush_temp: 1.0,
            zone_ambush_bias: 0.0,
        };
        assert!(model.validate().is_err());
    }

    #[test]
    fn model_validation_rejects_bad_feature_dim_or_names() {
        let base_model = || FogGbdtModel {
            patch: TARGET_DOTA_PATCH.to_string(),
            model_version: "test-features".to_string(),
            zone_count: Some(TacticalZoneId::COUNT),
            feature_names: FOG_FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
            base_score: 0.0,
            temperature: 1.0,
            bucket_temperatures: None,
            neg_vision_strength: 1.5,
            reach_gate_log_weight: 0.55,
            trees: vec![GbdtTree {
                nodes: vec![GbdtNode {
                    f: -1,
                    v: 0.0,
                    l: 0,
                    r: 0,
                }],
            }],
            long_trees: Vec::new(),
            split_blend_range: None,
            stage2_trees: Vec::new(),
            stage2_temperature: 1.0,
            zone_danger_trees: Vec::new(),
            zone_danger_base_score: 0.0,
            zone_danger_temp: 1.0,
            zone_danger_bias: 0.0,
            zone_ambush_trees: Vec::new(),
            zone_ambush_base_score: 0.0,
            zone_ambush_temp: 1.0,
            zone_ambush_bias: 0.0,
        };

        let mut wrong_dim = base_model();
        wrong_dim.feature_names.pop();
        let err_dim = wrong_dim.validate().expect_err("must reject 67-dim model");
        assert!(err_dim.contains("68") && err_dim.contains("67"));

        let mut swapped = base_model();
        swapped.feature_names.swap(0, 1);
        let err_name = swapped
            .validate()
            .expect_err("must reject swapped feature names");
        assert!(err_name.contains("第 0 维"));
    }

    #[test]
    fn embedded_742a_fog_gbdt_loads_and_validates() {
        let model = FogGbdtModel::load_embedded().expect("embedded 7.42a fog GBDT must load");
        assert_eq!(model.patch, TARGET_DOTA_PATCH);
        assert!(model.trees.len() >= 50);
        assert!(
            model.has_zone_danger(),
            "embedded 7.42a model must include zero-skew Pre-Gank zone_danger_trees"
        );
        assert!(
            model.has_zone_ambush(),
            "embedded 7.42a model must include victim-unbiased zone_ambush_trees"
        );
        // Victim-unbiased ambush head MUST be strictly invariant to ally_core_exposure (indices 6..=7)
        let mut f_empty = [0.0f32; ZONE_DANGER_FEATURE_DIM];
        f_empty[0] = 1.8; // expected_enemies
        f_empty[1] = 0.85; // any_enemy_prob
        f_empty[2] = 1.4; // playmaker_expected
        f_empty[4] = 0.6; // adj_expected_enemies
        f_empty[5] = 0.65; // max_single_enemy_prob
        f_empty[12] = 0.6; // missing_enemies_norm
        f_empty[13] = 0.7; // game_clock_norm
        let mut f_exposed = f_empty;
        f_exposed[6] = 1.5; // ally_core_exposure
        f_exposed[7] = 1.2; // adj_ally_core_exposure
        let p_empty = model.predict_zone_ambush_prob(&f_empty).unwrap();
        let p_exposed = model.predict_zone_ambush_prob(&f_exposed).unwrap();
        assert!(
            (p_empty - p_exposed).abs() < 1e-6,
            "zone_ambush head must be structurally invariant to ally_core_exposure: empty={p_empty} vs exposed={p_exposed}"
        );
        assert!(
            p_empty > 0.50,
            "empty zone with 1.8 converging enemies must still score high ambush probability: {p_empty:.3}"
        );
    }

    #[test]
    fn trajectory_memory_tracks_zone_transitions_affinity_and_respawn_reset() {
        let mut mem = EnemyTrajectoryMemory::default();
        let mut m = TrackedEnemyMotion::new(18);
        m.alive = true;
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::DireTriangle);
        m.last_seen_world = Some([3000.0, -500.0]);
        m.velocity_world_per_sec = [300.0, 0.0];

        mem.update(2.0, Some(&m));
        assert_eq!(mem.prev_seen_zone, None);
        assert!((mem.last_visible_streak_secs - 2.0).abs() < 1e-4);
        assert!((mem.last_exit_speed - 300.0).abs() < 1e-4);

        // Transition to a new visible zone -> records previous zone and world anchor
        m.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
        m.last_seen_world = Some([1000.0, 4000.0]);
        m.velocity_world_per_sec = [0.0, 400.0];
        mem.update(3.0, Some(&m));
        assert_eq!(mem.prev_seen_zone, Some(TacticalZoneId::DireTriangle));
        assert_eq!(mem.prev_seen_world, Some([3000.0, -500.0]));
        assert!((mem.last_visible_streak_secs - 5.0).abs() < 1e-4);
        assert!((mem.last_exit_speed - 400.0).abs() < 1e-4);

        // Entering fog freezes last_visible_streak_secs and last_exit_speed
        m.visible_now = false;
        mem.update(4.0, Some(&m));
        assert!((mem.last_visible_streak_secs - 5.0).abs() < 1e-4);
        assert!((mem.last_exit_speed - 400.0).abs() < 1e-4);

        // Death and respawn clears transition vector and streak cleanly
        m.alive = false;
        mem.update(1.0, Some(&m));
        m.alive = true;
        mem.update(1.0, Some(&m));
        assert_eq!(mem.prev_seen_zone, None);
        assert_eq!(mem.prev_seen_world, None);
        assert_eq!(mem.last_visible_streak_secs, 0.0);
    }

    #[test]
    fn short_long_specialist_blends_smoothly_across_window() {
        let leaf_tree = |val: f32| GbdtTree {
            nodes: vec![GbdtNode {
                f: -1,
                v: val,
                l: 0,
                r: 0,
            }],
        };
        let model = FogGbdtModel {
            patch: TARGET_DOTA_PATCH.to_string(),
            model_version: "test-blend".to_string(),
            zone_count: Some(TacticalZoneId::COUNT),
            feature_names: FOG_FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
            base_score: 0.0,
            temperature: 1.0,
            bucket_temperatures: None,
            neg_vision_strength: 0.0,
            reach_gate_log_weight: 0.55,
            trees: vec![leaf_tree(1.0)],
            long_trees: vec![leaf_tree(3.0)],
            split_blend_range: Some([12.0, 18.0]),
            stage2_trees: Vec::new(),
            stage2_temperature: 1.0,
            zone_danger_trees: Vec::new(),
            zone_danger_base_score: 0.0,
            zone_danger_temp: 1.0,
            zone_danger_bias: 0.0,
            zone_ambush_trees: Vec::new(),
            zone_ambush_base_score: 0.0,
            zone_ambush_temp: 1.0,
            zone_ambush_bias: 0.0,
        };
        let f = [0.0f32; FOG_FEATURE_DIM];
        assert!((model.score_raw_for_missing(&f, 10.0) - 1.0).abs() < 1e-5);
        assert!((model.score_raw_for_missing(&f, 15.0) - 2.0).abs() < 1e-5);
        assert!((model.score_raw_for_missing(&f, 20.0) - 3.0).abs() < 1e-5);
    }
}
