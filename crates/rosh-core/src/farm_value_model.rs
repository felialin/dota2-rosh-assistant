//! Pure-Rust Dota 2 `7.42a` Pos 1 / Pos 2 farming terminal value GBDT (`V_theta(s)`)
//! and calibrated physical planner weight configuration.
//!
//! Strictly decoupled from desktop runtime & external ML libraries:
//! - Reuses `crate::fog_model::{GbdtNode, GbdtTree}` node layout (`{f, v, l, r}`), flattened into
//!   a single contiguous arena per model for sub-microsecond cache-local evaluation.
//! - Enforces `"patch" == TARGET_DOTA_PATCH` (`"7.42a"`), `feature_dim == 58`, and exact
//!   `feature_names` alignment at load time, rejecting missing or legacy patch artifacts.
//! - Isolates `OfflaneCore` and `illusion_multi_hero_ids` (`[12, 61, 82, 89, 109, 113]`:
//!   Phantom Lancer, Broodmother, Meepo, Naga Siren, Terrorblade, Arc Warden) back to the
//!   heuristic `end_position_potential`, preventing single-body underestimation of multi-lane
//!   illusion/clone economies.
//! - Both live desktop inference (`FarmRoutePlanner`) and offline replay export
//!   (`rosh-replay-audit export-farm-experts`) execute the exact same `FarmValueTickCache` and
//!   `extract_features()` routine, structurally eliminating train-serve skew.

use crate::farm_graph::dist2d;
use crate::farm_state::CampStateTracker;
use crate::fog_model::{GbdtNode, GbdtTree};
use crate::hero_farm_profile::{FarmRoleStyle, HeroFarmProfile};
use crate::lane_forecast::{LaneSplineSampler, LaneWaveWindow};
use crate::map_data::{CampTier, MapGeometry742a, TacticalZoneId};
use crate::types::{SelfLiveHeroState, Side, TARGET_DOTA_PATCH};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

const EMBEDDED_POS1_JSON: &str = include_str!("../../../assets/farm_value_pos1_7.42a.json");
const EMBEDDED_POS2_JSON: &str = include_str!("../../../assets/farm_value_pos2_7.42a.json");
const EMBEDDED_WEIGHTS_JSON: &str = include_str!("../../../assets/farm_planner_weights_7.42a.json");

pub const FARM_VALUE_FEATURE_DIM: usize = 58;

/// Canonical 7.42a illusion / multi-unit hero IDs isolated from single-body terminal value models:
/// PL (12), Broodmother (61), Meepo (82), Naga Siren (89), Terrorblade (109), Arc Warden (113).
pub const ILLUSION_MULTI_HERO_IDS: [u32; 6] = [12, 61, 82, 89, 109, 113];

/// Exact 58-dim feature names matching `tools/farm_model/common.py::FARM_VALUE_FEATURE_NAMES`.
pub const FARM_VALUE_FEATURE_NAMES: [&str; FARM_VALUE_FEATURE_DIM] = [
    // --- Clock & 7.42a cycle (0..5) ---
    "clock_norm",
    "secs_to_spawn_norm",
    "minute_phase_sin",
    "minute_phase_cos",
    "power_rune_urgency",
    // --- Causal hero state & 7.42a archetype priors (5..17) ---
    "hero_level_norm",
    "hero_level_vs_clock",
    "hero_hp_frac",
    "hero_base_ms_norm",
    "hero_arch_mult",
    "hero_can_cross_terrain",
    "hero_is_ancient_stack",
    "hero_is_terrain_mobility",
    "hero_is_tempo_mid",
    "hero_lh_per_min_norm",
    "hero_nw_per_min_norm",
    "hero_past60_gold_norm",
    // --- Side-symmetric map coordinates (17..23) ---
    "sym_x",
    "sym_y",
    "diag_depth",
    "wing_pos",
    "dist_own_base_norm",
    "dist_enemy_base_norm",
    // --- 7.42a local neutral camp availability & value potential (23..37) ---
    "avail_camp_gold_1200",
    "avail_camp_gold_1800",
    "avail_camp_gold_3000",
    "avail_camp_count_2400",
    "avail_large_ancient_gold_2400",
    "next_min_camp_gold_2400",
    "camp_gold_x_respawn_urgency",
    "dist_nearest_avail_camp_norm",
    "dist_nearest_ancient_norm",
    "avail_ancient_in_2200",
    "avail_flooded_gold_2400",
    "ally_side_camp_gold_2400",
    "enemy_side_camp_gold_2400",
    "ally_jungle_cleared_frac",
    // --- 7.42a lane wave & map objective geometry (37..46) ---
    "dist_nearest_lane_norm",
    "dist_safe_lane_norm",
    "dist_mid_lane_norm",
    "dist_off_lane_norm",
    "dist_nearest_enemy_wave_norm",
    "enemy_wave_creeps_2000",
    "enemy_wave_creeps_3200",
    "dist_nearest_twin_gate_norm",
    "dist_nearest_power_rune_norm",
    // --- Tactical zone semantics, map control, ally competition & threat (46..58) ---
    "zone_is_ally_side",
    "zone_is_enemy_side",
    "zone_is_triangle",
    "zone_is_main_jungle",
    "zone_is_river_or_mid",
    "zone_is_outer_lane",
    "ally_towers_alive_norm",
    "enemy_towers_alive_norm",
    "nearest_ally_tower_dist_norm",
    "ally_nearby_competition",
    "local_enemy_pressure",
    "heuristic_end_potential_norm",
];

// Exact copies of `tools/fog_model/pro_experts_roster.json` hero archetype buckets &
// `crates/rosh-core/src/hero_farm_profile.rs` innate mobility / farm archetype multipliers.
#[inline]
pub fn is_innate_mobility_hero(hero_id: u32) -> bool {
    matches!(
        hero_id,
        1 | 9
            | 10
            | 12
            | 13
            | 16
            | 17
            | 39
            | 41
            | 44
            | 53
            | 61
            | 63
            | 65
            | 67
            | 93
            | 98
            | 105
            | 106
            | 110
            | 114
            | 120
            | 123
            | 126
            | 128
            | 135
            | 136
            | 145
    )
}

#[inline]
pub fn is_ancient_stack_hero(hero_id: u32) -> bool {
    matches!(hero_id, 11 | 18 | 46 | 48 | 72 | 73 | 94)
}

#[inline]
pub fn is_terrain_mobility_hero(hero_id: u32) -> bool {
    matches!(
        hero_id,
        1 | 10 | 13 | 17 | 39 | 41 | 44 | 53 | 63 | 93 | 106 | 114 | 126 | 145
    )
}

#[inline]
pub fn is_tempo_mid_hero(hero_id: u32) -> bool {
    matches!(
        hero_id,
        15 | 19 | 23 | 25 | 47 | 52 | 59 | 74 | 76 | 120 | 128
    )
}

#[inline]
pub fn hero_farm_arch_mult(hero_id: u32) -> f32 {
    match hero_id {
        18 | 46 | 48 | 72 | 73 | 82 | 89 | 94 | 109 => 1.38,
        2 | 11 | 12 | 15 | 16 | 17 | 19 | 23 | 25 | 33 | 34 | 35 | 36 | 39 | 42 | 43 | 49 | 52
        | 53 | 55 | 61 | 64 | 65 | 77 | 80 | 90 | 92 | 97 | 98 | 99 | 106 | 113 | 114 | 120
        | 126 | 128 | 137 | 138 | 145 | 150 | 155 => 1.20,
        1 | 6 | 8 | 10 | 41 | 44 | 54 | 56 | 59 | 63 | 67 | 70 | 81 | 93 | 95 | 102 => 0.94,
        _ => 1.00,
    }
}

/// Compact serialized `7.42a` GBDT terminal value model for one farming role (`pos1` or `pos2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FarmValueModel {
    pub schema_version: u32,
    pub patch: String,
    #[serde(default)]
    pub model_kind: String,
    pub model_version: String,
    pub role: String,
    #[serde(default)]
    pub illusion_multi_isolated: bool,
    #[serde(default)]
    pub illusion_multi_hero_ids: Vec<u32>,
    pub feature_dim: usize,
    pub feature_names: Vec<String>,
    pub base_score: f32,
    #[serde(default = "default_output_clip")]
    pub output_clip_range: [f32; 2],
    pub trees: Vec<GbdtTree>,
    /// Contiguous flattened arena (`GbdtNode` slice per tree) built on load for cache-local speed.
    #[serde(skip)]
    flat_nodes: Vec<GbdtNode>,
    #[serde(skip)]
    tree_ranges: Vec<(u32, u32)>,
}

fn default_output_clip() -> [f32; 2] {
    [0.0, 1400.0]
}

impl FarmValueModel {
    pub fn validate(&self, expected_role: &str) -> Result<(), String> {
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "打钱终值模型 ({expected_role}) 补丁版本不匹配: 要求 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        if self.role != expected_role {
            return Err(format!(
                "打钱终值模型角色不匹配: 要求 {expected_role}, 实际 {}",
                self.role
            ));
        }
        if self.feature_dim != FARM_VALUE_FEATURE_DIM
            || self.feature_names.len() != FARM_VALUE_FEATURE_DIM
        {
            return Err(format!(
                "打钱终值模型 ({expected_role}) 特征维度不匹配: 期望 {}, 实际 dim={} names={}",
                FARM_VALUE_FEATURE_DIM,
                self.feature_dim,
                self.feature_names.len()
            ));
        }
        for (i, (&expected, actual)) in FARM_VALUE_FEATURE_NAMES
            .iter()
            .zip(self.feature_names.iter())
            .enumerate()
        {
            if expected != actual {
                return Err(format!(
                    "打钱终值模型 ({expected_role}) 第 {i} 维特征名不匹配: 期望 {expected}, 实际 {actual}"
                ));
            }
        }
        if self.trees.is_empty() {
            return Err(format!("打钱终值模型 ({expected_role}) 树列表为空"));
        }
        for (ti, tree) in self.trees.iter().enumerate() {
            if tree.nodes.is_empty() {
                return Err(format!("打钱终值模型 ({expected_role}) 第 {ti} 棵树为空"));
            }
            let nlen = tree.nodes.len();
            for (ni, node) in tree.nodes.iter().enumerate() {
                if !node.v.is_finite() {
                    return Err(format!(
                        "打钱终值模型 ({expected_role}) 树 {ti} 节点 {ni} 阈值/叶值非法"
                    ));
                }
                if node.f >= 0 {
                    if (node.f as usize) >= FARM_VALUE_FEATURE_DIM {
                        return Err(format!(
                            "打钱终值模型 ({expected_role}) 树 {ti} 节点 {ni} 特征下标越界: {}",
                            node.f
                        ));
                    }
                    if (node.l as usize) >= nlen || (node.r as usize) >= nlen {
                        return Err(format!(
                            "打钱终值模型 ({expected_role}) 树 {ti} 节点 {ni} 子节点下标越界"
                        ));
                    }
                }
            }
        }
        if !self.base_score.is_finite()
            || !self.output_clip_range[0].is_finite()
            || !self.output_clip_range[1].is_finite()
            || self.output_clip_range[1] <= self.output_clip_range[0]
        {
            return Err(format!(
                "打钱终值模型 ({expected_role}) base_score 或输出截断区间无效"
            ));
        }
        Ok(())
    }

    pub fn from_json_str(text: &str, expected_role: &str) -> Result<Self, String> {
        let mut model: Self = serde_json::from_str(text)
            .map_err(|e| format!("解析 farm_value_{expected_role}_7.42a.json 失败: {e}"))?;
        model.validate(expected_role)?;
        model.build_flat_arena();
        Ok(model)
    }

    fn build_flat_arena(&mut self) {
        let total_nodes: usize = self.trees.iter().map(|t| t.nodes.len()).sum();
        let mut flat = Vec::with_capacity(total_nodes);
        let mut ranges = Vec::with_capacity(self.trees.len());
        for t in &self.trees {
            let start = flat.len() as u32;
            flat.extend_from_slice(&t.nodes);
            let len = t.nodes.len() as u32;
            ranges.push((start, len));
        }
        self.flat_nodes = flat;
        self.tree_ranges = ranges;
    }

    /// Evaluates raw unclipped gold sum (matching Python `eval_flattened_trees` bit-for-bit).
    #[inline]
    pub fn predict_unclipped(&self, feats: &[f32; FARM_VALUE_FEATURE_DIM]) -> f32 {
        if self.flat_nodes.is_empty() {
            let mut sum = self.base_score;
            for t in &self.trees {
                sum += t.eval(feats);
            }
            return sum;
        }
        let mut sum = self.base_score as f64;
        let nodes_all = self.flat_nodes.as_slice();
        for &(start, len) in &self.tree_ranges {
            if len == 0 {
                continue;
            }
            let tree = &nodes_all[start as usize..(start + len) as usize];
            let mut idx = 0usize;
            for _ in 0..32 {
                // SAFETY/bounds: checked via `idx < tree.len()` guard below; avoids panic on corrupt JSON
                let node = &tree[idx];
                if node.f < 0 {
                    sum += node.v as f64;
                    break;
                }
                let fi = node.f as usize;
                let x = feats[fi];
                idx = if x <= node.v {
                    node.l as usize
                } else {
                    node.r as usize
                };
                if idx >= tree.len() {
                    break;
                }
            }
        }
        sum as f32
    }

    #[inline]
    pub fn predict(&self, feats: &[f32; FARM_VALUE_FEATURE_DIM]) -> f32 {
        self.predict_unclipped(feats)
            .clamp(self.output_clip_range[0], self.output_clip_range[1])
    }
}

/// Pair of validated `7.42a` role-separated terminal value models (`pos1` + `pos2`).
#[derive(Debug, Clone)]
pub struct FarmValueModels {
    pub pos1: FarmValueModel,
    pub pos2: FarmValueModel,
    pub illusion_multi_hero_ids: Vec<u32>,
}

impl FarmValueModels {
    pub fn load_embedded() -> Result<Self, String> {
        let pos1 = FarmValueModel::from_json_str(EMBEDDED_POS1_JSON, "pos1")?;
        let pos2 = FarmValueModel::from_json_str(EMBEDDED_POS2_JSON, "pos2")?;
        let mut ids = ILLUSION_MULTI_HERO_IDS.to_vec();
        for &hid in pos1
            .illusion_multi_hero_ids
            .iter()
            .chain(pos2.illusion_multi_hero_ids.iter())
        {
            if !ids.contains(&hid) {
                ids.push(hid);
            }
        }
        ids.sort_unstable();
        Ok(Self {
            pos1,
            pos2,
            illusion_multi_hero_ids: ids,
        })
    }

    pub fn global() -> &'static Self {
        static MODELS: OnceLock<FarmValueModels> = OnceLock::new();
        MODELS.get_or_init(|| {
            Self::load_embedded().expect("embedded 7.42a farm value models must be valid")
        })
    }

    #[inline]
    pub fn is_illusion_multi(&self, hero_id: Option<u32>) -> bool {
        hero_id
            .map(|id| self.illusion_multi_hero_ids.contains(&id))
            .unwrap_or(false)
    }

    /// Routes terminal value inference strictly by `FarmRoleStyle` and isolates `illusion_multi`:
    /// - `SafeCarry` (single-body) -> Pos 1 model
    /// - `MidTempo` (single-body) -> Pos 2 model
    /// - `OfflaneCore` or any `illusion_multi_hero_ids` -> `None` (fallback to heuristic)
    #[inline]
    pub fn predict_for_role(
        &self,
        role: FarmRoleStyle,
        hero_id: Option<u32>,
        feats: &[f32; FARM_VALUE_FEATURE_DIM],
    ) -> Option<f32> {
        if self.is_illusion_multi(hero_id) {
            return None;
        }
        match role {
            FarmRoleStyle::SafeCarry => Some(self.pos1.predict(feats)),
            FarmRoleStyle::MidTempo => Some(self.pos2.predict(feats)),
            FarmRoleStyle::OfflaneCore => None,
        }
    }
}

/// Compact `7.42a` physical planner weights calibrated by Stage C3 Learning-to-Rank.
/// Contains only 9 physically interpretable parameters (zero magic-number overfitting).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannerWeights {
    pub alpha_c2_pos1: f32,
    pub alpha_c2_pos2: f32,
    pub lane_wave_bonus_pos1: f32,
    pub lane_wave_bonus_pos2: f32,
    pub camp_gold_mult_pos1: f32,
    pub camp_gold_mult_pos2: f32,
    pub mid_rune_mult: f32,
    pub danger_aversion_mult: f32,
    pub time_discount_tau_secs: f32,
}

impl Default for PlannerWeights {
    fn default() -> Self {
        Self::baseline_b()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlannerWeightsFile {
    #[serde(default = "default_schema_v1")]
    schema_version: u32,
    patch: String,
    #[serde(default)]
    calibration_stage: String,
    alpha_c2_pos1: f32,
    alpha_c2_pos2: f32,
    lane_wave_bonus_pos1: f32,
    lane_wave_bonus_pos2: f32,
    camp_gold_mult_pos1: f32,
    camp_gold_mult_pos2: f32,
    mid_rune_mult: f32,
    danger_aversion_mult: f32,
    time_discount_tau_secs: f32,
}

fn default_schema_v1() -> u32 {
    1
}

impl PlannerWeights {
    /// Uncalibrated Project B physical baseline (`alpha_c2 = 0`, neutral multipliers).
    pub const fn baseline_b() -> Self {
        Self {
            alpha_c2_pos1: 0.0,
            alpha_c2_pos2: 0.0,
            lane_wave_bonus_pos1: 0.0,
            lane_wave_bonus_pos2: 0.0,
            camp_gold_mult_pos1: 1.0,
            camp_gold_mult_pos2: 1.0,
            mid_rune_mult: 1.0,
            danger_aversion_mult: 1.0,
            time_discount_tau_secs: 45.0,
        }
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let raw: PlannerWeightsFile = serde_json::from_str(text)
            .map_err(|e| format!("解析 farm_planner_weights_7.42a.json 失败: {e}"))?;
        if raw.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "规划器物理权重补丁版本不匹配: 要求 {}, 实际 {}",
                TARGET_DOTA_PATCH, raw.patch
            ));
        }
        let w = Self {
            alpha_c2_pos1: raw.alpha_c2_pos1,
            alpha_c2_pos2: raw.alpha_c2_pos2,
            lane_wave_bonus_pos1: raw.lane_wave_bonus_pos1,
            lane_wave_bonus_pos2: raw.lane_wave_bonus_pos2,
            camp_gold_mult_pos1: raw.camp_gold_mult_pos1,
            camp_gold_mult_pos2: raw.camp_gold_mult_pos2,
            mid_rune_mult: raw.mid_rune_mult,
            danger_aversion_mult: raw.danger_aversion_mult,
            time_discount_tau_secs: raw.time_discount_tau_secs,
        };
        w.validate()?;
        Ok(w)
    }

    pub fn validate(&self) -> Result<(), String> {
        let all = [
            self.alpha_c2_pos1,
            self.alpha_c2_pos2,
            self.lane_wave_bonus_pos1,
            self.lane_wave_bonus_pos2,
            self.camp_gold_mult_pos1,
            self.camp_gold_mult_pos2,
            self.mid_rune_mult,
            self.danger_aversion_mult,
            self.time_discount_tau_secs,
        ];
        if all.iter().any(|v| !v.is_finite()) {
            return Err("规划器物理权重包含 NaN/Inf".to_string());
        }
        if !(0.0..=1.5).contains(&self.alpha_c2_pos1) || !(0.0..=1.5).contains(&self.alpha_c2_pos2)
        {
            return Err("alpha_c2 必须位于 [0.0, 1.5]".to_string());
        }
        if !(-40.0..=80.0).contains(&self.lane_wave_bonus_pos1)
            || !(-40.0..=80.0).contains(&self.lane_wave_bonus_pos2)
        {
            return Err("lane_wave_bonus 必须位于 [-40.0, 80.0]".to_string());
        }
        if !(0.65..=1.45).contains(&self.camp_gold_mult_pos1)
            || !(0.65..=1.45).contains(&self.camp_gold_mult_pos2)
        {
            return Err("camp_gold_mult 必须位于 [0.65, 1.45]".to_string());
        }
        if !(0.50..=2.00).contains(&self.mid_rune_mult) {
            return Err("mid_rune_mult 必须位于 [0.50, 2.00]".to_string());
        }
        if !(0.75..=2.00).contains(&self.danger_aversion_mult) {
            return Err("danger_aversion_mult 必须位于 [0.75, 2.00]".to_string());
        }
        if !(20.0..=90.0).contains(&self.time_discount_tau_secs) {
            return Err("time_discount_tau_secs 必须位于 [20.0, 90.0]".to_string());
        }
        Ok(())
    }

    pub fn load_embedded() -> Result<Self, String> {
        Self::from_json_str(EMBEDDED_WEIGHTS_JSON)
    }

    #[inline]
    pub fn alpha_c2_for(self, role: FarmRoleStyle) -> f32 {
        match role {
            FarmRoleStyle::SafeCarry => self.alpha_c2_pos1,
            FarmRoleStyle::MidTempo => self.alpha_c2_pos2,
            FarmRoleStyle::OfflaneCore => 0.0,
        }
    }

    #[inline]
    pub fn lane_wave_bonus_for(self, role: FarmRoleStyle) -> f32 {
        match role {
            FarmRoleStyle::SafeCarry => self.lane_wave_bonus_pos1,
            FarmRoleStyle::MidTempo => self.lane_wave_bonus_pos2,
            FarmRoleStyle::OfflaneCore => 0.0,
        }
    }

    #[inline]
    pub fn camp_gold_mult_for(self, role: FarmRoleStyle) -> f32 {
        match role {
            FarmRoleStyle::SafeCarry => self.camp_gold_mult_pos1,
            FarmRoleStyle::MidTempo => self.camp_gold_mult_pos2,
            FarmRoleStyle::OfflaneCore => 1.0,
        }
    }
}

// ============================================================================
// Zero-Skew Canonical 58-Dim Feature Extractor (Live == Replay Export)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct PackedCamp {
    x: f32,
    y: f32,
    gold: f32,
    tier: CampTier,
    base_tier: CampTier,
    is_flooded: bool,
    is_ally_owner: bool,
    is_enemy_owner: bool,
    zone_idx: u8,
}

#[derive(Debug, Clone, Copy)]
struct PackedWave {
    x: f32,
    y: f32,
    earliest_sec: f32,
    latest_sec: f32,
    creeps: f32,
}

/// Precomputed per-tick immutable context allowing zero-allocation `[f32; 58]` feature extraction
/// across all candidate terminal sites in `< 0.5 us` per site.
pub struct FarmValueTickCache<'a> {
    ally_side: Side,
    side_sign: f32,
    base_clock: i32,
    own_base: [f32; 2],
    enemy_base: [f32; 2],
    safe_lane_idx: usize,
    off_lane_idx: usize,
    lane_samplers: &'a [LaneSplineSampler; 3],
    twin_gates: [[f32; 2]; 2],
    twin_gate_count: usize,
    power_runes: [[f32; 2]; 2],
    power_rune_count: usize,
    camps: Vec<PackedCamp>,
    camp_alive_this_min: u64,
    ally_camps_total: u16,
    waves: Vec<PackedWave>,
    ally_towers_alive: u8,
    enemy_towers_alive: u8,
    ally_tower_positions: Vec<[f32; 2]>,
    ally_core_positions: &'a [[f32; 2]],
    zone_danger: [f32; TacticalZoneId::COUNT],
    max_allowed_danger: f32,
    hero_level_norm: f32,
    hero_level_raw: f32,
    hero_hp_frac: f32,
    hero_base_ms_norm: f32,
    hero_arch_mult: f32,
    hero_can_cross: f32,
    hero_is_anc: f32,
    hero_is_mob: f32,
    hero_is_tmid: f32,
    hero_lh_per_min_norm: f32,
    hero_nw_per_min_norm: f32,
    hero_past60_gold_norm: f32,
    geom_zones: &'a [crate::map_data::TacticalZone],
}

#[inline]
pub fn expected_lane_wave_creeps_742a(clock_secs: i32) -> f32 {
    let extra_melee = if clock_secs >= 2700 {
        3.0
    } else if clock_secs >= 1800 {
        2.0
    } else if clock_secs >= 900 {
        1.0
    } else {
        0.0
    };
    let flag = if clock_secs >= 120 { 0.5 } else { 0.0 };
    4.0 + extra_melee + flag
}

#[inline]
fn heur_tier_weight(tier: CampTier) -> f32 {
    match tier {
        CampTier::Ancient => 10.0,
        CampTier::Large => 6.0,
        CampTier::Medium => 4.5,
        CampTier::Small => 3.0,
    }
}

impl<'a> FarmValueTickCache<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        geom: &'a MapGeometry742a,
        lane_samplers: &'a [LaneSplineSampler; 3],
        ally_side: Side,
        base_clock: i32,
        self_hero: &SelfLiveHeroState,
        profile: &HeroFarmProfile,
        camp_tracker: &CampStateTracker,
        lane_waves: &[LaneWaveWindow],
        zone_danger: [f32; TacticalZoneId::COUNT],
        tower_alive: &HashMap<String, bool>,
        ally_core_positions: &'a [[f32; 2]],
        past60_lh: u32,
        max_allowed_danger: f32,
    ) -> Self {
        let enemy_side = ally_side.opposite();
        let (own_base_z, enemy_base_z, side_sign, safe_lane_idx, off_lane_idx) = match ally_side {
            Side::Radiant => (
                TacticalZoneId::RadiantBase,
                TacticalZoneId::DireBase,
                1.0f32,
                2usize,
                0usize,
            ),
            Side::Dire => (
                TacticalZoneId::DireBase,
                TacticalZoneId::RadiantBase,
                -1.0f32,
                0usize,
                2usize,
            ),
        };
        let own_base = geom.zones[own_base_z.index()].center_world;
        let enemy_base = geom.zones[enemy_base_z.index()].center_world;

        let mut twin_gates = [[0.0f32; 2]; 2];
        let mut twin_gate_count = 0usize;
        let mut power_runes = [[0.0f32; 2]; 2];
        let mut power_rune_count = 0usize;
        for o in &geom.objectives {
            if o.kind == "twin_gate" && twin_gate_count < 2 {
                twin_gates[twin_gate_count] = [o.world_x, o.world_y];
                twin_gate_count += 1;
            } else if o.kind == "power_rune" && power_rune_count < 2 {
                power_runes[power_rune_count] = [o.world_x, o.world_y];
                power_rune_count += 1;
            }
        }

        let mut camps = Vec::with_capacity(geom.camps.len());
        let mut camp_alive_this_min = 0u64;
        let mut ally_camps_total = 0u16;
        for (ci, c) in geom.camps.iter().enumerate() {
            let owner = c.zone_id.owner_side();
            let is_ally_owner = owner == Some(ally_side);
            let is_enemy_owner = owner == Some(enemy_side);
            if is_ally_owner {
                ally_camps_total += 1;
            }
            if ci < 64 && camp_tracker.is_available_now(ci) {
                camp_alive_this_min |= 1u64 << ci;
            }
            camps.push(PackedCamp {
                x: c.world_x,
                y: c.world_y,
                gold: c.expected_bounty_at(base_clock, c.avg_creep_count).0,
                tier: c.effective_tier(base_clock),
                base_tier: c.base_tier,
                is_flooded: matches!(c.origin, crate::map_data::CampOrigin::Flooded { .. }),
                is_ally_owner,
                is_enemy_owner,
                zone_idx: c.zone_id.index() as u8,
            });
        }

        let wave_creeps = expected_lane_wave_creeps_742a(base_clock);
        let mut waves = Vec::with_capacity(lane_waves.len());
        for w in lane_waves {
            waves.push(PackedWave {
                x: w.world_pos[0],
                y: w.world_pos[1],
                earliest_sec: w.earliest_arrive_sec,
                latest_sec: w.latest_arrive_sec,
                creeps: wave_creeps,
            });
        }

        let mut ally_towers_alive = 0u8;
        let mut enemy_towers_alive = 0u8;
        let mut ally_tower_positions = Vec::with_capacity(11);
        for t in &geom.towers {
            let alive = tower_alive.get(&t.entity_name).copied().unwrap_or(true);
            if !alive {
                continue;
            }
            if t.side == ally_side {
                ally_towers_alive = ally_towers_alive.saturating_add(1);
                ally_tower_positions.push([t.world_x, t.world_y]);
            } else {
                enemy_towers_alive = enemy_towers_alive.saturating_add(1);
            }
        }

        let hid = self_hero.hero_id.unwrap_or(0);
        let base_ms = self_hero
            .hero_id
            .and_then(|id| geom.hero_move_speeds.get(&id).copied())
            .unwrap_or(305.0);
        let lvl = self_hero.level.max(1) as f32;
        let hp_frac = if self_hero.health_percent == 0 {
            1.0
        } else {
            (self_hero.health_percent as f32 / 100.0).clamp(0.0, 1.0)
        };
        let mins_now = (base_clock.max(0) as f32 / 60.0).max(1.0);
        let hero_lh_per_min_norm = ((self_hero.last_hits as f32 / mins_now) / 12.0).clamp(0.0, 2.0);
        let eff_gpm = if self_hero.gpm > 0 {
            self_hero.gpm as f32
        } else {
            profile.estimated_gpm
        };
        let hero_nw_per_min_norm = (eff_gpm / 700.0).clamp(0.0, 2.0);
        let hero_past60_gold_norm = if self_hero.last_hits > 0 || past60_lh > 0 {
            ((past60_lh as f32 * 45.0) / 600.0).clamp(0.0, 2.5)
        } else {
            ((eff_gpm * 0.75) / 600.0).clamp(0.0, 2.5)
        };

        Self {
            ally_side,
            side_sign,
            base_clock,
            own_base,
            enemy_base,
            safe_lane_idx,
            off_lane_idx,
            lane_samplers,
            twin_gates,
            twin_gate_count,
            power_runes,
            power_rune_count,
            camps,
            camp_alive_this_min,
            ally_camps_total,
            waves,
            ally_towers_alive,
            enemy_towers_alive,
            ally_tower_positions,
            ally_core_positions,
            zone_danger,
            max_allowed_danger,
            hero_level_norm: (lvl / 25.0).min(1.0),
            hero_level_raw: lvl,
            hero_hp_frac: hp_frac,
            hero_base_ms_norm: ((base_ms - 270.0) / 80.0).clamp(0.0, 1.5),
            hero_arch_mult: hero_farm_arch_mult(hid),
            hero_can_cross: if is_innate_mobility_hero(hid) {
                1.0
            } else {
                0.0
            },
            hero_is_anc: if is_ancient_stack_hero(hid) { 1.0 } else { 0.0 },
            hero_is_mob: if is_terrain_mobility_hero(hid) {
                1.0
            } else {
                0.0
            },
            hero_is_tmid: if is_tempo_mid_hero(hid) { 1.0 } else { 0.0 },
            hero_lh_per_min_norm,
            hero_nw_per_min_norm,
            hero_past60_gold_norm,
            geom_zones: &geom.zones,
        }
    }

    /// Computes exact 58-dim canonical zero-skew feature vector at `(pos, end_clock)`.
    /// Used identically by offline replay export (`rel_sec = 0`, `used_* = 0`) and live TD-OPTW
    /// endpoint evaluation (`used_camps_this_min` / `used_camps_next_min` masked as cleared).
    #[inline]
    pub fn extract_features(
        &self,
        pos: [f32; 2],
        end_clock: i32,
        used_camps_this_min: u64,
        used_camps_next_min: u64,
    ) -> [f32; FARM_VALUE_FEATURE_DIM] {
        let clk = end_clock.max(0);
        let rel_sec = (clk - self.base_clock).max(0) as f32;
        let same_minute = (clk / 60) == (self.base_clock / 60);
        let sec_of_min = (clk % 60) as f32;
        let secs_to_spawn = (60.0 - sec_of_min) / 60.0;
        let phase = core::f32::consts::TAU * (sec_of_min / 60.0);
        let (m_sin, m_cos) = phase.sin_cos();
        let mod_120 = clk % 120;
        let rune_urg = if clk >= 340 && !(11..=99).contains(&mod_120) {
            1.0
        } else {
            0.0
        };
        let mins_end = (clk as f32 / 60.0).max(1.0);
        let lvl_vs_clock = ((self.hero_level_raw - (1.0 + 0.58 * mins_end)) / 5.0).clamp(-2.0, 2.0);

        let sx = pos[0];
        let sy = pos[1];
        let sym_x = (self.side_sign * sx) / 8500.0;
        let sym_y = (self.side_sign * sy) / 8500.0;
        let diag_depth = 0.5 * (sym_x + sym_y);
        let wing_pos = 0.5 * (sym_x - sym_y);
        let d_own_base = (dist2d(pos, self.own_base) / 14000.0).min(1.5);
        let d_en_base = (dist2d(pos, self.enemy_base) / 14000.0).min(1.5);

        // Locate nearest zone (zero-alloc scan over 29 zone centers in L1 cache)
        let mut z_idx = TacticalZoneId::MidRiver.index();
        let mut best_zd2 = f32::MAX;
        for (zi, z) in self.geom_zones.iter().enumerate() {
            let dx = sx - z.center_world[0];
            let dy = sy - z.center_world[1];
            let d2 = dx * dx + dy * dy;
            if d2 < best_zd2 {
                best_zd2 = d2;
                z_idx = zi;
            }
        }
        let z_id = TacticalZoneId::from_index(z_idx).unwrap_or(TacticalZoneId::MidRiver);
        let z_owner = z_id.owner_side();

        // Effective camp availability mask at `end_clock`
        let alive_mask = if same_minute {
            self.camp_alive_this_min & !used_camps_this_min
        } else {
            !used_camps_next_min
        };

        let mut avail_g_1200 = 0.0f32;
        let mut avail_g_1800 = 0.0f32;
        let mut avail_g_3000 = 0.0f32;
        let mut avail_cnt_2400 = 0.0f32;
        let mut avail_la_2400 = 0.0f32;
        let mut next_min_g_2400 = 0.0f32;
        let mut d_min_alive_camp = 9999.0f32;
        let mut d_min_ancient = 9999.0f32;
        let mut avail_anc_2200 = 0.0f32;
        let mut avail_flood_2400 = 0.0f32;
        let mut ally_camp_2400 = 0.0f32;
        let mut enemy_camp_2400 = 0.0f32;
        let mut ally_camps_cleared = 0u16;
        let mut heur_pot = 0.0f32;

        for (ci, c) in self.camps.iter().enumerate() {
            let dc = ((c.x - sx).powi(2) + (c.y - sy).powi(2)).sqrt();
            let is_alive = ci < 64 && (alive_mask & (1u64 << ci)) != 0;
            if c.is_ally_owner {
                if !is_alive {
                    ally_camps_cleared += 1;
                }
                if dc <= 2400.0 {
                    let zd = self.zone_danger[c.zone_idx as usize];
                    if zd < self.max_allowed_danger {
                        heur_pot +=
                            (1.0 - dc / 2400.0) * heur_tier_weight(c.base_tier) * (1.0 - zd);
                    }
                }
            }
            if c.tier == CampTier::Ancient {
                if dc < d_min_ancient {
                    d_min_ancient = dc;
                }
                if is_alive && dc <= 2200.0 {
                    avail_anc_2200 = 1.0;
                }
            }
            if dc <= 2400.0 {
                next_min_g_2400 += (1.0 - dc / 2400.0) * c.gold;
            }
            if is_alive {
                if dc < d_min_alive_camp {
                    d_min_alive_camp = dc;
                }
                if dc <= 1200.0 {
                    avail_g_1200 += c.gold;
                }
                if dc <= 1800.0 {
                    avail_g_1800 += c.gold;
                }
                if dc <= 3000.0 {
                    avail_g_3000 += c.gold;
                }
                if dc <= 2400.0 {
                    avail_cnt_2400 += 1.0;
                    if matches!(c.tier, CampTier::Large | CampTier::Ancient) {
                        avail_la_2400 += c.gold;
                    }
                    if c.is_flooded {
                        avail_flood_2400 += c.gold;
                    }
                    if c.is_ally_owner {
                        ally_camp_2400 += c.gold;
                    } else if c.is_enemy_owner {
                        enemy_camp_2400 += c.gold;
                    }
                }
            }
        }
        let ally_cleared_frac = ally_camps_cleared as f32 / self.ally_camps_total.max(1) as f32;
        let next_min_g_2400_norm = next_min_g_2400 / 400.0;
        let camp_respawn_urg = next_min_g_2400_norm * (1.0 - secs_to_spawn);
        let heur_pot_norm = (heur_pot.min(18.0)) / 18.0;

        // Lane spline distances
        let d_l0 = self.lane_samplers[0].project_world(pos).1;
        let d_l1 = self.lane_samplers[1].project_world(pos).1;
        let d_l2 = self.lane_samplers[2].project_world(pos).1;
        let d_lanes = [d_l0, d_l1, d_l2];
        let d_nearest_lane = (d_l0.min(d_l1).min(d_l2) / 3000.0).min(1.5);
        let d_safe_lane = (d_lanes[self.safe_lane_idx] / 6000.0).min(1.5);
        let d_mid_lane = (d_l1 / 6000.0).min(1.5);
        let d_off_lane = (d_lanes[self.off_lane_idx] / 6000.0).min(1.5);

        // Zero-skew lane wave proximity & creep density directly from LaneWaveForecaster output
        let mut d_min_wave = 9999.0f32;
        let mut wave_creeps_2000 = 0.0f32;
        let mut wave_creeps_3200 = 0.0f32;
        for w in &self.waves {
            if w.earliest_sec <= rel_sec + 12.0 && w.latest_sec + 6.0 >= rel_sec {
                let dw = ((w.x - sx).powi(2) + (w.y - sy).powi(2)).sqrt();
                if dw < d_min_wave {
                    d_min_wave = dw;
                }
                if dw <= 2000.0 {
                    wave_creeps_2000 += w.creeps;
                }
                if dw <= 3200.0 {
                    wave_creeps_3200 += w.creeps;
                }
            }
        }

        let mut d_twin_gate = 9999.0f32;
        for i in 0..self.twin_gate_count {
            let d = dist2d(pos, self.twin_gates[i]);
            if d < d_twin_gate {
                d_twin_gate = d;
            }
        }
        let mut d_power_rune = 9999.0f32;
        for i in 0..self.power_rune_count {
            let d = dist2d(pos, self.power_runes[i]);
            if d < d_power_rune {
                d_power_rune = d;
            }
        }

        let z_is_ally = if z_owner == Some(self.ally_side) {
            1.0
        } else {
            0.0
        };
        let z_is_enemy = if z_owner == Some(self.ally_side.opposite()) {
            1.0
        } else {
            0.0
        };
        let z_is_tri = if matches!(
            z_id,
            TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle
        ) {
            1.0
        } else {
            0.0
        };
        let z_is_mj = if z_id.is_main_jungle() { 1.0 } else { 0.0 };
        let z_is_rm = if z_id.is_river_or_mid() { 1.0 } else { 0.0 };
        let z_is_ol = if z_id.is_outer_lane() { 1.0 } else { 0.0 };

        let mut d_nearest_ally_tw = 9999.0f32;
        for &tp in &self.ally_tower_positions {
            let d = dist2d(pos, tp);
            if d < d_nearest_ally_tw {
                d_nearest_ally_tw = d;
            }
        }

        let mut ally_comp = 0.0f32;
        for &ap in self.ally_core_positions {
            let da = dist2d(pos, ap);
            if da <= 2400.0 {
                ally_comp += 1.0 - (da / 2400.0);
            }
        }
        ally_comp = ally_comp.min(3.0);

        let local_enemy_pressure = self.zone_danger[z_idx].clamp(0.0, 1.0);

        [
            (clk as f32 / 1800.0).min(1.5),
            secs_to_spawn,
            m_sin,
            m_cos,
            rune_urg,
            self.hero_level_norm,
            lvl_vs_clock,
            self.hero_hp_frac,
            self.hero_base_ms_norm,
            self.hero_arch_mult,
            self.hero_can_cross,
            self.hero_is_anc,
            self.hero_is_mob,
            self.hero_is_tmid,
            self.hero_lh_per_min_norm,
            self.hero_nw_per_min_norm,
            self.hero_past60_gold_norm,
            sym_x,
            sym_y,
            diag_depth,
            wing_pos,
            d_own_base,
            d_en_base,
            avail_g_1200 / 250.0,
            avail_g_1800 / 400.0,
            avail_g_3000 / 700.0,
            avail_cnt_2400 / 6.0,
            avail_la_2400 / 400.0,
            next_min_g_2400_norm,
            camp_respawn_urg,
            (d_min_alive_camp / 3500.0).min(1.5),
            (d_min_ancient / 5000.0).min(1.5),
            avail_anc_2200,
            avail_flood_2400 / 300.0,
            ally_camp_2400 / 500.0,
            enemy_camp_2400 / 500.0,
            ally_cleared_frac,
            d_nearest_lane,
            d_safe_lane,
            d_mid_lane,
            d_off_lane,
            (d_min_wave / 4500.0).min(1.5),
            (wave_creeps_2000 / 6.0).min(2.0),
            (wave_creeps_3200 / 8.0).min(2.0),
            (d_twin_gate / 6000.0).min(1.5),
            (d_power_rune / 5000.0).min(1.5),
            z_is_ally,
            z_is_enemy,
            z_is_tri,
            z_is_mj,
            z_is_rm,
            z_is_ol,
            (self.ally_towers_alive as f32 / 11.0).min(1.2),
            (self.enemy_towers_alive as f32 / 11.0).min(1.2),
            (d_nearest_ally_tw / 5000.0).min(1.5),
            ally_comp,
            local_enemy_pressure,
            heur_pot_norm,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn embedded_models_and_weights_validate_742a() {
        let models = FarmValueModels::global();
        assert_eq!(models.pos1.patch, TARGET_DOTA_PATCH);
        assert_eq!(models.pos2.patch, TARGET_DOTA_PATCH);
        assert_eq!(models.pos1.feature_dim, FARM_VALUE_FEATURE_DIM);
        assert_eq!(models.pos2.feature_dim, FARM_VALUE_FEATURE_DIM);
        assert!(!models.pos1.trees.is_empty());
        assert!(!models.pos2.trees.is_empty());
        for hid in ILLUSION_MULTI_HERO_IDS {
            assert!(models.is_illusion_multi(Some(hid)));
        }
        let w = PlannerWeights::load_embedded().expect("embedded weights valid");
        w.validate().expect("bounds valid");
    }

    #[test]
    fn rejects_legacy_patches_and_schema_mismatches() {
        let bad_patch = EMBEDDED_POS1_JSON.replacen("\"7.42a\"", "\"7.41\"", 1);
        assert!(FarmValueModel::from_json_str(&bad_patch, "pos1").is_err());

        let missing_patch = EMBEDDED_POS1_JSON.replacen("\"patch\":\"7.42a\",", "", 1);
        assert!(FarmValueModel::from_json_str(&missing_patch, "pos1").is_err());

        let wrong_role = EMBEDDED_POS1_JSON.replacen("\"role\":\"pos1\"", "\"role\":\"pos2\"", 1);
        assert!(FarmValueModel::from_json_str(&wrong_role, "pos1").is_err());

        let wrong_dim = EMBEDDED_POS1_JSON.replacen("\"feature_dim\":58", "\"feature_dim\":57", 1);
        assert!(FarmValueModel::from_json_str(&wrong_dim, "pos1").is_err());

        let bad_w = EMBEDDED_WEIGHTS_JSON.replacen("\"7.42a\"", "\"7.40\"", 1);
        assert!(PlannerWeights::from_json_str(&bad_w).is_err());

        let bad_w_bound = EMBEDDED_WEIGHTS_JSON
            .replace("\"alpha_c2_pos1\": 0.30", "\"alpha_c2_pos1\": 9.9")
            .replace("\"alpha_c2_pos1\": 0.0", "\"alpha_c2_pos1\": 9.9");
        assert!(PlannerWeights::from_json_str(&bad_w_bound).is_err());
    }

    #[test]
    fn rust_inference_matches_python_lightgbm_within_0_01_gold() {
        #[derive(Deserialize)]
        struct ParityRow {
            features: Vec<f32>,
            lgb_pred: f32,
            flat_pred: f32,
        }
        #[derive(Deserialize)]
        struct ParityRoles {
            pos1: Vec<ParityRow>,
            pos2: Vec<ParityRow>,
        }
        #[derive(Deserialize)]
        struct ParityFixture {
            patch: String,
            roles: ParityRoles,
        }
        let raw =
            include_str!("../../../tools/farm_model/artifacts/parity_vectors_zeroskew_7.42a.json");
        let fx: ParityFixture = serde_json::from_str(raw).expect("parse parity fixture");
        assert_eq!(fx.patch, TARGET_DOTA_PATCH);
        let models = FarmValueModels::global();

        let mut max_pos1_diff = 0.0f32;
        for row in &fx.roles.pos1 {
            let feats: [f32; FARM_VALUE_FEATURE_DIM] = row
                .features
                .as_slice()
                .try_into()
                .expect("58-dim pos1 feature row");
            let rust_pred = models.pos1.predict(&feats);
            let diff_lgb = (rust_pred - row.lgb_pred).abs();
            let diff_flat = (rust_pred - row.flat_pred).abs();
            max_pos1_diff = max_pos1_diff.max(diff_lgb).max(diff_flat);
        }
        assert!(
            max_pos1_diff < 0.01,
            "Pos1 Rust-vs-Python parity exceeded 0.01g: {max_pos1_diff:.6}g"
        );

        let mut max_pos2_diff = 0.0f32;
        for row in &fx.roles.pos2 {
            let feats: [f32; FARM_VALUE_FEATURE_DIM] = row
                .features
                .as_slice()
                .try_into()
                .expect("58-dim pos2 feature row");
            let rust_pred = models.pos2.predict(&feats);
            let diff_lgb = (rust_pred - row.lgb_pred).abs();
            let diff_flat = (rust_pred - row.flat_pred).abs();
            max_pos2_diff = max_pos2_diff.max(diff_lgb).max(diff_flat);
        }
        assert!(
            max_pos2_diff < 0.01,
            "Pos2 Rust-vs-Python parity exceeded 0.01g: {max_pos2_diff:.6}g"
        );
    }

    #[test]
    fn routes_by_role_and_isolates_illusion_multi_heroes() {
        let models = FarmValueModels::global();
        let sample = [0.5f32; FARM_VALUE_FEATURE_DIM];
        // SafeCarry single-body (e.g. Juggernaut 8) -> pos1
        let p1 = models
            .predict_for_role(FarmRoleStyle::SafeCarry, Some(8), &sample)
            .expect("pos1 prediction");
        assert!((p1 - models.pos1.predict(&sample)).abs() < 1e-5);
        // MidTempo single-body (e.g. Storm Spirit 17) -> pos2
        let p2 = models
            .predict_for_role(FarmRoleStyle::MidTempo, Some(17), &sample)
            .expect("pos2 prediction");
        assert!((p2 - models.pos2.predict(&sample)).abs() < 1e-5);
        // OfflaneCore -> None (keeps heuristic)
        assert!(models
            .predict_for_role(FarmRoleStyle::OfflaneCore, Some(2), &sample)
            .is_none());
        // All 6 illusion/multi-unit heroes -> None (isolated)
        for hid in ILLUSION_MULTI_HERO_IDS {
            assert!(models
                .predict_for_role(FarmRoleStyle::SafeCarry, Some(hid), &sample)
                .is_none());
            assert!(models
                .predict_for_role(FarmRoleStyle::MidTempo, Some(hid), &sample)
                .is_none());
        }
    }

    #[test]
    fn arena_inference_matches_tree_eval_and_stays_under_50us_for_25_sites() {
        let models = FarmValueModels::global();
        let mut feats = [0.25f32; FARM_VALUE_FEATURE_DIM];
        feats[0] = 0.6;
        feats[5] = 0.56;
        feats[14] = 0.72;
        feats[15] = 0.85;
        let arena_p1 = models.pos1.predict_unclipped(&feats);
        let mut ref_p1 = models.pos1.base_score as f64;
        for t in &models.pos1.trees {
            ref_p1 += t.eval(&feats) as f64;
        }
        assert!((arena_p1 as f64 - ref_p1).abs() < 1e-3);

        let arena_p2 = models.pos2.predict_unclipped(&feats);
        let mut ref_p2 = models.pos2.base_score as f64;
        for t in &models.pos2.trees {
            ref_p2 += t.eval(&feats) as f64;
        }
        assert!((arena_p2 as f64 - ref_p2).abs() < 1e-3);

        // Warmup + measure 25-site batch latency (release strictly < 50 us; debug builds allowed higher)
        for _ in 0..50 {
            let mut acc = 0.0f32;
            for s in 0..25 {
                let mut f = feats;
                f[17] = (s as f32 - 12.0) * 0.06;
                acc += models.pos1.predict(&f);
            }
            std::hint::black_box(acc);
        }
        let iters = 200;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut acc = 0.0f32;
            for s in 0..25 {
                let mut f = feats;
                f[17] = (s as f32 - 12.0) * 0.06;
                acc += models.pos1.predict(&f);
            }
            std::hint::black_box(acc);
        }
        let per_25_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        #[cfg(not(debug_assertions))]
        assert!(
            per_25_us < 50.0,
            "25-site Pos1 GBDT inference too slow: {per_25_us:.2} us (budget < 50 us)"
        );
        #[cfg(debug_assertions)]
        let _ = per_25_us;
    }
}
