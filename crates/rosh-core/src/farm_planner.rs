//! 65s TD-OPTW `7.42a` farming route planner (Unified Expected Net Gold + Strict `2 + 1` MPC Output).
//!
//! Solves a full cross-minute **Time-Dependent Orienteering Problem with Time Windows (TD-OPTW)**
//! over a rolling `65s` budget (`4–6` steps bridging `:52..:55` stack pulls and `:00` neutral
//! respawns / lane waves / timed objectives) using dominance-pruned Beam Search (`W = 28`),
//! while projecting strictly `<= 2` immediate solid steps + `<= 1` dashed next-minute anchor onto
//! `FarmRoutePlan` for clean, zero-clutter minimap guidance.
//!
//! Single-dimension expected net gold objective (Stage B1):
//! `U = (1 - p_die) * (Gold + w_xp * XP) - p_die * (DeathGoldLoss + t_respawn * GPM/60) - TpOppCost`
//!
//! Directly consumes:
//! - `MapGeometry742a` + `FarmNavGraph` (real `7.42a` `dota.gnv + dota.trm` APSP travel,
//!   corridor risk, walking polyline waypoints, Home Jungle & Flooded evolution, Twin Gates,
//!   Lotus Pools, Wisdom Shrines, Bounty/Power Runes).
//! - `CampStateTracker` (live camp availability + self-clear observations).
//! - `LaneWaveForecaster` (fused minimap clash fronts + deterministic 30s wave arrivals).
//! - `HeroFarmProfile` (`7.42a` move speed, clear speed, survival risk, death economics).
//! - `TacticalEngine` calibrated spatiotemporal `danger_score` and `smoke_risk`.

use crate::farm_graph::{camp_short_label, dist2d, FarmNavGraph, TpEstimate};
use crate::farm_state::{CampStateTracker, CampStatus};
use crate::farm_value_model::{FarmValueModels, FarmValueTickCache, PlannerWeights};
use crate::hero_farm_profile::{FarmRoleStyle, HeroFarmProfile};
use crate::lane_forecast::{lane_zh_name, LaneSplineSampler, LaneWaveWindow};
use crate::map_data::{CampTier, MapGeometry742a, TacticalZoneId};
use crate::tactical_engine::{
    RiskLevel, ZoneDecisionState, ZONE_RISK_CRITICAL_MIN, ZONE_RISK_DANGER_MIN,
};
use crate::types::{SelfLiveHeroState, Side, TARGET_DOTA_PATCH};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

/// Maximum immediate short-horizon steps (Step 1: 0–15s, Step 2: 15–30s).
pub const MAX_IMMEDIATE_STEPS: usize = 2;
/// Maximum macro next-minute anchor steps (rendered dashed on minimap).
pub const MAX_ANCHOR_STEPS: usize = 1;
pub const MAX_ROUTE_STEPS: usize = MAX_IMMEDIATE_STEPS + MAX_ANCHOR_STEPS;
/// Internal TD-OPTW rolling planning horizon (seconds), spanning across `:00` neutral respawn.
const PLANNING_HORIZON_SECS: f32 = 65.0;
/// Maximum internal search depth (4–6 steps across the rolling 65s cross-`:00` budget).
const MAX_PLAN_DEPTH: usize = 6;
/// Beam width for dominance-pruned TD-OPTW search (sub-0.15ms average solve latency).
const BEAM_WIDTH: usize = 24;
/// Continuous time-preference / uncertainty discount constant `exp(-t_mid / tau)` (seconds).
/// Evaluated at the center-of-mass harvest time `t_mid = start_sec + 0.5 * clear_secs`, so
/// pure dead-time walking shifts harvest timestamps twice as strongly as active creep clearing.
const TIME_DISCOUNT_TAU_SECS: f32 = 45.0;
const MIN_REPLAN_COOLDOWN_SECS: i32 = 2;
/// Stable-yet-responsive heading/deviation hold duration (~1.7s, tuned to avoid flicker while
/// smoothly adapting to player movement intent within 1.5–2.0s).
const HEADING_REPLAN_HOLD_SECS: f32 = 1.7;
/// Hold duration before adopting a strictly higher-value alternative route (~1.8s hysteresis).
const BETTER_PLAN_HOLD_SECS: f32 = 1.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FarmStepKind {
    LaneWave,
    NeutralCamp,
    AncientCamp,
    StackCamp,
    Objective,
}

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

/// Core foot-side start radius (~4-5s walk): if safe, farmable resources exist inside this
/// radius, Step 1 anchors here first instead of skipping past foot-side farm to chase far nodes.
const CORE_LOCAL_STEP1_RADIUS: f32 = 1800.0;
const NEAR_LOCAL_STEP1_RADIUS: f32 = 2800.0;
const MAX_FALLBACK_WALK_RADIUS: f32 = 3800.0;

#[derive(Debug, Clone)]
struct CandidateNode {
    kind: FarmStepKind,
    node_key: String,
    label_zh: String,
    world_pos: [f32; 2],
    uv: [f32; 2],
    zone_id: TacticalZoneId,
    site_idx: u8,
    camp_idx: Option<usize>,
    camp_tier: Option<CampTier>,
    /// Existing live stack count for neutral camps (`0` = cleared, `1` = fresh, `2+` = stacked).
    existing_stacks: u8,
    /// Compact wave bit index (`0..32`) shared across clash / intercept / TP variants of the same wave.
    wave_bit: Option<u8>,
    /// Lane index (`0=top, 1=mid, 2=bot`) when `kind == LaneWave`.
    wave_lane: Option<u8>,
    /// Compact timed-objective bit index (`0..32`) to prevent visiting the same objective twice.
    obj_bit: Option<u8>,
    /// Seconds from `now` when this wave starts being consumed by allied creeps/tower.
    wave_contact_sec: Option<f32>,
    /// True when this wave is crashing under a surviving allied tower (faster consumption decay).
    wave_under_tower: bool,
    earliest_sec: f32,
    latest_sec: f32,
    clear_secs: f32,
    expected_gold: f32,
    expected_xp: f32,
    /// Extra gold-equivalent HP-regen / fountain cost when clearing hard camps at low HP (`0.0` at normal HP).
    sustain_cost_gold: f32,
    risk_score: f32,
    is_enemy_territory: bool,
    is_next_minute: bool,
    is_stack_action: bool,
    pull_second: Option<u8>,
    tp_estimate: Option<TpEstimate>,
}

/// Compact `Copy` record for one step inside the 65s TD-OPTW beam search (zero heap allocations).
#[derive(Debug, Clone, Copy, Default)]
struct StepRecord {
    cand_idx: u8,
    start_sec: f32,
    clear_secs: f32,
    expected_gold: f32,
    expected_xp: f32,
    risk_score: f32,
    via_twin_gate: bool,
    gate_uvs: Option<([f32; 2], [f32; 2])>,
    via_tp: bool,
    tp_tower_uv: Option<[f32; 2]>,
    is_next_minute: bool,
    is_stack_action: bool,
    /// Nonzero (`>= 2`) when this post-`:00` camp clears a newly stacked multi-stack (`"2层..."`).
    stacked_clear_count: u8,
}

/// Zero-allocation `Copy` label state for 65s dominance-pruned TD-OPTW Beam Search.
#[derive(Debug, Clone, Copy)]
struct BeamState {
    site_idx: u8,
    step_count: u8,
    steps: [StepRecord; MAX_PLAN_DEPTH],
    elapsed: f32,
    /// Accumulated discounted physical expected net gold (`期望净金币`).
    score: f32,
    used_camps_this_min: u64,
    used_camps_next_min: u64,
    stacked_camps_mask: u64,
    blocked_respawn_mask: u64,
    /// Camp cleared right before `:00` with tight margin (`< 5.5s`) and its `:00` respawn probability.
    tight_clear_camp: u8,
    tight_clear_respawn_prob: f32,
    used_waves_mask: u32,
    used_obj_mask: u32,
    last_lane_visit_sec: [f32; 3],
    tp_used: bool,
    starts_with_locked: bool,
}

#[derive(Debug, Clone, Copy)]
struct CachedSiteEdge {
    travel_secs: f32,
    path_risk: f32,
    leg_dist: f32,
    via_twin_gate: bool,
    gate_uvs: Option<([f32; 2], [f32; 2])>,
}

/// Compact Step-1 candidate feature record exposed for Stage C3 Learning-to-Rank calibration.
/// Shares the exact physical objective terms evaluated inside `solve_td_optw_route`.
#[derive(Debug, Clone, Serialize)]
pub struct LtrCandidateSample {
    pub node_key: String,
    pub kind: FarmStepKind,
    pub zone_idx: u8,
    pub world_pos: [f32; 2],
    pub camp_idx: Option<usize>,
    pub wave_lane: Option<u8>,
    pub base_gross_surv: f32,
    pub death_cost_p: f32,
    pub tp_and_sustain_cost: f32,
    pub lane_term: f32,
    pub camp_term: f32,
    pub rune_term: f32,
    pub v_delta_c2: f32,
    pub v_raw_c2: f32,
    pub heur_end_pot: f32,
    pub t_mid_secs: f32,
    pub end_elapsed_secs: f32,
    pub travel_secs: f32,
    pub wait_secs: f32,
    pub clear_secs: f32,
    pub p_die: f32,
    pub risk_score: f32,
    pub is_lane_wave: bool,
    pub is_tower_threat: bool,
    pub is_camp: bool,
    pub is_ancient: bool,
    pub is_stack: bool,
    pub is_rune: bool,
    pub is_obj: bool,
    pub via_tp: bool,
    pub via_twin_gate: bool,
    pub is_next_minute: bool,
    pub is_enemy_territory: bool,
}

pub struct FarmRoutePlanner {
    nav: FarmNavGraph,
    lane_samplers: [LaneSplineSampler; 3],
    active_plan: Option<FarmRoutePlan>,
    last_replan_clock: i32,
    last_tick_clock: Option<i32>,
    last_self_pos: Option<[f32; 2]>,
    /// Last position where Step 1's GridNav waypoints were computed (avoids redundant A* on locked ticks).
    last_step1_wp_pos: Option<[f32; 2]>,
    /// Smoothed hero movement velocity in world units/sec (drives heading-intent replanning).
    self_vel: [f32; 2],
    /// Closest distance ever reached to the current Step 1 (detects walking away from locked route).
    step1_key: Option<String>,
    step1_min_dist: f32,
    /// Clock when the hero first entered close range (`<= 520u`) of the current Step 1 wave.
    step1_reached_clock: Option<i32>,
    off_route_secs: f32,
    /// Sustained duration the hero is walking toward a different target / away from Step 1.
    heading_diverge_secs: f32,
    /// Sustained duration a fresh candidate route clearly outperforms continuing the locked route.
    better_plan_secs: f32,
    better_plan_step1_key: Option<String>,
    /// Observed early-game (`0:00..=4:00`) lane presence `[top, mid, bot]` in seconds.
    early_lane_secs: [f32; 3],
    detected_role_style: FarmRoleStyle,
    /// Rolling 60s `(clock_secs, last_hits)` history for zero-skew `hero_past60_gold_norm`.
    lh_history: VecDeque<(i32, u32)>,
    /// Optional embedded `7.42a` Pos 1 / Pos 2 GBDT terminal value models (`None` disables C2 for ablation).
    value_models: Option<&'static FarmValueModels>,
    /// Validated `7.42a` physical planner weights (calibrated by Stage C3 Learning-to-Rank).
    weights: PlannerWeights,
    /// Last measured wall-clock time (microseconds) spent in C2 GBDT terminal value extraction + inference.
    last_gbdt_infer_us: f32,
}

impl FarmRoutePlanner {
    pub fn new(geom: &MapGeometry742a) -> Self {
        Self {
            nav: FarmNavGraph::from_geometry(geom),
            lane_samplers: [
                LaneSplineSampler::from_points(&geom.lane_splines[0]),
                LaneSplineSampler::from_points(&geom.lane_splines[1]),
                LaneSplineSampler::from_points(&geom.lane_splines[2]),
            ],
            active_plan: None,
            last_replan_clock: -999,
            last_tick_clock: None,
            last_self_pos: None,
            last_step1_wp_pos: None,
            self_vel: [0.0, 0.0],
            step1_key: None,
            step1_min_dist: f32::MAX,
            step1_reached_clock: None,
            off_route_secs: 0.0,
            heading_diverge_secs: 0.0,
            better_plan_secs: 0.0,
            better_plan_step1_key: None,
            early_lane_secs: [0.0; 3],
            detected_role_style: FarmRoleStyle::SafeCarry,
            lh_history: VecDeque::with_capacity(64),
            value_models: Some(FarmValueModels::global()),
            weights: PlannerWeights::load_embedded().unwrap_or_else(|_| PlannerWeights::baseline_b()),
            last_gbdt_infer_us: 0.0,
        }
    }

    /// Toggles Stage C2 GBDT terminal value scoring (used for offline C2 ablation benchmarks).
    pub fn set_use_value_models(&mut self, enabled: bool) {
        self.value_models = if enabled {
            Some(FarmValueModels::global())
        } else {
            None
        };
    }

    /// Replaces physical planner weights (must already be validated against `7.42a`).
    pub fn set_weights(&mut self, weights: PlannerWeights) {
        self.weights = weights;
    }

    pub fn weights(&self) -> PlannerWeights {
        self.weights
    }

    /// Wall-clock microseconds spent in C2 GBDT terminal value extraction + tree inference on the
    /// most recent `solve_td_optw_route` call (`0.0` when disabled, `OfflaneCore`, or `illusion_multi`).
    pub fn last_gbdt_infer_us(&self) -> f32 {
        self.last_gbdt_infer_us
    }

    /// Returns causal last-hit gain over the trailing 60s window ending at `clock_time`.
    pub fn past60_last_hits(&self, clock_time: i32) -> u32 {
        let Some(&(latest_c, latest_lh)) = self.lh_history.back() else {
            return 0;
        };
        let cutoff = clock_time - 60;
        if latest_c < cutoff {
            return 0;
        }
        let base_lh = self
            .lh_history
            .iter()
            .find(|&&(c, _)| c >= cutoff)
            .map(|&(_, lh)| lh)
            .unwrap_or(latest_lh);
        latest_lh.saturating_sub(base_lh)
    }

    fn record_last_hits(&mut self, clock_time: i32, last_hits: u32) {
        if let Some(&(prev_c, prev_lh)) = self.lh_history.back() {
            if clock_time < prev_c || last_hits < prev_lh {
                self.lh_history.clear();
            } else if clock_time == prev_c {
                if let Some(back) = self.lh_history.back_mut() {
                    back.1 = last_hits;
                }
                return;
            }
        }
        self.lh_history.push_back((clock_time, last_hits));
        let cutoff = clock_time - 70;
        while self.lh_history.len() > 2 && self.lh_history.front().is_some_and(|&(c, _)| c < cutoff)
        {
            self.lh_history.pop_front();
        }
    }

    /// Clears locked route state (used when switching focused hero in spectator preview).
    pub fn reset(&mut self) {
        self.active_plan = None;
        self.last_replan_clock = -999;
        self.last_tick_clock = None;
        self.last_self_pos = None;
        self.last_step1_wp_pos = None;
        self.self_vel = [0.0, 0.0];
        self.step1_key = None;
        self.step1_min_dist = f32::MAX;
        self.step1_reached_clock = None;
        self.off_route_secs = 0.0;
        self.heading_diverge_secs = 0.0;
        self.better_plan_secs = 0.0;
        self.better_plan_step1_key = None;
        self.early_lane_secs = [0.0; 3];
        self.detected_role_style = FarmRoleStyle::SafeCarry;
        self.lh_history.clear();
        self.last_gbdt_infer_us = 0.0;
    }

    #[cfg(test)]
    pub fn detected_role_style(&self) -> FarmRoleStyle {
        self.detected_role_style
    }

    /// Infers `MidTempo` vs `SafeCarry` vs `OfflaneCore` by combining hero role priors (`pos_rates`
    /// for Pos 1..5) with live `0:00..=4:00` lane proximity observations.
    pub fn update_role_style(
        &mut self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        self_pos: [f32; 2],
        hero_pos_rates: Option<&[f32; 5]>,
        dt: f32,
    ) -> FarmRoleStyle {
        let ally_base = match ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        if (0..=240).contains(&clock_time)
            && dt > 0.0
            && dist2d(self_pos, geom.zones[ally_base.index()].center_world) > 2500.0
        {
            let mut best_lane: Option<(usize, f32)> = None;
            for (lane, sampler) in self.lane_samplers.iter().enumerate() {
                if !sampler.is_valid() {
                    continue;
                }
                let (_, d) = sampler.project_world(self_pos);
                if d <= 1450.0 && best_lane.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best_lane = Some((lane, d));
                }
            }
            if let Some((lane, _)) = best_lane {
                self.early_lane_secs[lane] += dt;
            }
        }

        let (safe_idx, mid_idx, off_idx) = match ally_side {
            Side::Radiant => (2usize, 1usize, 0usize),
            Side::Dire => (0usize, 1usize, 2usize),
        };
        let obs_total = self.early_lane_secs.iter().sum::<f32>();
        let (prior_safe, prior_mid, prior_off) = if let Some(rates) = hero_pos_rates {
            let s = (rates[0] + rates[1] + rates[2]).max(1e-3);
            (rates[0] / s, rates[1] / s, rates[2] / s)
        } else {
            (0.45, 0.35, 0.20)
        };
        let obs_weight = (obs_total / 30.0).clamp(0.0, 0.85);
        let (obs_safe, obs_mid, obs_off) = if obs_total > 1e-3 {
            (
                self.early_lane_secs[safe_idx] / obs_total,
                self.early_lane_secs[mid_idx] / obs_total,
                self.early_lane_secs[off_idx] / obs_total,
            )
        } else {
            (prior_safe, prior_mid, prior_off)
        };
        let sc_safe = (1.0 - obs_weight) * prior_safe + obs_weight * obs_safe;
        let sc_mid = (1.0 - obs_weight) * prior_mid + obs_weight * obs_mid;
        let sc_off = (1.0 - obs_weight) * prior_off + obs_weight * obs_off;

        self.detected_role_style = if sc_mid >= sc_safe && sc_mid >= sc_off {
            FarmRoleStyle::MidTempo
        } else if sc_off > sc_safe && sc_off >= 0.42 {
            FarmRoleStyle::OfflaneCore
        } else {
            FarmRoleStyle::SafeCarry
        };
        self.detected_role_style
    }

    /// Backwards-compatible entry point (uses empty tower/ally-core/role-prior context).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        paused: bool,
        self_hero: &SelfLiveHeroState,
        profile: &HeroFarmProfile,
        camp_tracker: &CampStateTracker,
        newly_cleared_camps: &[usize],
        lane_waves: &[LaneWaveWindow],
        zone_states: &[ZoneDecisionState],
        smoke_risk: RiskLevel,
    ) -> Option<FarmRoutePlan> {
        let empty_towers = HashMap::new();
        self.update_with_context(
            geom,
            ally_side,
            clock_time,
            paused,
            self_hero,
            profile,
            camp_tracker,
            newly_cleared_camps,
            lane_waves,
            zone_states,
            smoke_risk,
            &empty_towers,
            &[],
            None,
        )
    }

    /// Updates the rolling `7.42a` farming route using continuous position/heading MPC hysteresis
    /// (~1.7–1.8s stability hold), automatic Mid vs Carry role inference, TP-to-safe-wave routing,
    /// and allied Pos 1/2/3 core wave-competition filtering (ignoring Pos 4/5 supports).
    #[allow(clippy::too_many_arguments)]
    pub fn update_with_context(
        &mut self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        paused: bool,
        self_hero: &SelfLiveHeroState,
        profile: &HeroFarmProfile,
        camp_tracker: &CampStateTracker,
        newly_cleared_camps: &[usize],
        lane_waves: &[LaneWaveWindow],
        zone_states: &[ZoneDecisionState],
        smoke_risk: RiskLevel,
        tower_alive: &HashMap<String, bool>,
        ally_core_positions: &[[f32; 2]],
        hero_pos_rates: Option<&[f32; 5]>,
    ) -> Option<FarmRoutePlan> {
        if paused && self.active_plan.is_some() {
            return self.active_plan.clone();
        }
        if !self_hero.alive || !self_hero.has_pos || clock_time < 0 {
            self.active_plan = None;
            self.step1_key = None;
            self.step1_min_dist = f32::MAX;
            self.off_route_secs = 0.0;
            self.heading_diverge_secs = 0.0;
            self.better_plan_secs = 0.0;
            self.better_plan_step1_key = None;
            return None;
        }

        let self_pos = [self_hero.xpos, self_hero.ypos];
        self.record_last_hits(clock_time, self_hero.last_hits);
        let dt = self
            .last_tick_clock
            .map(|prev| (clock_time - prev).max(0) as f32)
            .unwrap_or(0.5)
            .clamp(0.0, 5.0);
        let eff_dt = dt.max(0.5);
        self.last_tick_clock = Some(clock_time);

        let sudden_tp = if let Some(prev) = self.last_self_pos {
            let moved = dist2d(prev, self_pos);
            if moved > 2400.0 {
                self.self_vel = [0.0, 0.0];
                true
            } else {
                let vx = (self_pos[0] - prev[0]) / eff_dt;
                let vy = (self_pos[1] - prev[1]) / eff_dt;
                self.self_vel = [
                    0.45 * self.self_vel[0] + 0.55 * vx,
                    0.45 * self.self_vel[1] + 0.55 * vy,
                ];
                false
            }
        } else {
            false
        };
        self.last_self_pos = Some(self_pos);

        let role_style = if hero_pos_rates.is_some() || (0..=240).contains(&clock_time) {
            self.update_role_style(geom, ally_side, clock_time, self_pos, hero_pos_rates, dt)
        } else {
            self.detected_role_style
        };
        let eff_profile = profile.clone().with_role_style(role_style);

        let minute_bucket = clock_time / 60;
        let secs_into_min = (clock_time % 60) as u8;
        let secs_left_in_minute = 60u8.saturating_sub(secs_into_min).max(1);

        // 1. Prune already-completed steps and validate safety / TP / ally-core competition
        let mut popped_completed = false;
        let mut teammate_cleared_planned = false;
        let mut danger_breached = false;
        let mut critical_danger_breached = false;
        let mut tp_invalidated = false;
        let mut idle_gap_detected = false;
        let mut stack_window_opportunity = false;
        let mut preferred_step1_key: Option<String> = None;

        if let Some(plan) = self.active_plan.as_mut() {
            plan.secs_left_in_minute = secs_left_in_minute;
            plan.role_style = role_style;
            while let Some(front) = plan.steps.first() {
                // Fast wave clear exit: if hero entered <= 520u of an active wave and already
                // moved > 880u away after >= 2s, treat it as cleared/passed instead of lagging.
                let fast_wave_left = front.kind == FarmStepKind::LaneWave
                    && !front.via_tp
                    && self.step1_key.as_deref() == Some(front.node_key.as_str())
                    && self
                        .step1_reached_clock
                        .map(|t0| (clock_time - t0) >= 2)
                        .unwrap_or(false)
                    && dist2d(self_pos, front.world_pos) > 880.0;
                let done = fast_wave_left
                    || is_step_completed(front, self_pos, camp_tracker, lane_waves, clock_time);
                if done {
                    plan.steps.remove(0);
                    popped_completed = true;
                    self.step1_reached_clock = None;
                } else {
                    break;
                }
            }
            if popped_completed {
                preferred_step1_key = plan.steps.first().map(|s| s.node_key.clone());
            }

            if let Some(first) = plan.steps.first() {
                if first.via_tp {
                    let contested = ally_core_positions
                        .iter()
                        .any(|&ap| dist2d(ap, first.world_pos) <= 1650.0);
                    if !self_hero.tp_ready || contested || smoke_risk == RiskLevel::Critical {
                        tp_invalidated = true;
                    }
                }
            }

            let path_limit = match smoke_risk {
                RiskLevel::Critical => 0.48,
                RiskLevel::Danger => 0.54,
                _ => ZONE_RISK_DANGER_MIN + 0.04,
            };
            let mut path_pos = self_pos;
            for step in &plan.steps {
                if !step.is_next_minute {
                    if let Some(cidx) = parse_camp_key_idx(&step.node_key) {
                        if newly_cleared_camps.contains(&cidx)
                            || camp_tracker.status(cidx) == CampStatus::Cleared
                        {
                            teammate_cleared_planned = true;
                        }
                    }
                }
                if let Some(zs) = zone_states.get(step.zone_id.index()) {
                    if zs.danger_score >= path_limit {
                        danger_breached = true;
                        if zs.danger_score >= ZONE_RISK_CRITICAL_MIN
                            || smoke_risk == RiskLevel::Critical
                        {
                            critical_danger_breached = true;
                        }
                    }
                }
                if !step.via_tp {
                    let leg = self
                        .nav
                        .estimate_travel(path_pos, step.world_pos, &eff_profile);
                    let leg_risk =
                        estimate_path_risk(path_pos, step.world_pos, leg, geom, &|zone| {
                            zone_states
                                .get(zone.index())
                                .map(|state| state.danger_score)
                                .unwrap_or(0.25)
                        });
                    if leg_risk >= path_limit {
                        danger_breached = true;
                        if leg_risk >= ZONE_RISK_CRITICAL_MIN
                            || smoke_risk == RiskLevel::Critical
                        {
                            critical_danger_breached = true;
                        }
                    }
                }
                path_pos = step.world_pos;
            }

            if let Some(first) = plan.steps.first() {
                let d_first = dist2d(self_pos, first.world_pos);
                if self.step1_key.as_deref() != Some(first.node_key.as_str()) {
                    self.step1_key = Some(first.node_key.clone());
                    self.step1_min_dist = d_first;
                    self.step1_reached_clock = if d_first <= 520.0 {
                        Some(clock_time)
                    } else {
                        None
                    };
                    self.off_route_secs = 0.0;
                    self.heading_diverge_secs = 0.0;
                } else {
                    if d_first <= 520.0 && self.step1_reached_clock.is_none() {
                        self.step1_reached_clock = Some(clock_time);
                    }
                    if d_first < self.step1_min_dist {
                        self.step1_min_dist = d_first;
                        self.off_route_secs = (self.off_route_secs - eff_dt).max(0.0);
                    } else if !first.via_twin_gate
                        && !first.via_tp
                        && (d_first > self.step1_min_dist + 750.0 || d_first > 4200.0)
                    {
                        self.off_route_secs += eff_dt;
                    } else {
                        self.off_route_secs = (self.off_route_secs - eff_dt * 0.5).max(0.0);
                    }
                }

                // Detect ahead-of-schedule idle vacuum: Step 1 is a future-timed wait (> 4.5s
                // standing idle) while an immediately farmable safe camp/wave exists within 2000u.
                if first.kind != FarmStepKind::StackCamp && !first.via_tp {
                    let tr1 = self
                        .nav
                        .estimate_travel(self_pos, first.world_pos, &eff_profile);
                    let min_wait_now = if first.is_next_minute {
                        (secs_left_in_minute as f32 - tr1.travel_secs).max(0.0)
                    } else if let Some(lane_suffix) = first.node_key.strip_prefix("lane:") {
                        lane_waves
                            .iter()
                            .find(|w| format!("{}:{}", w.lane, w.wave_spawn_clock) == lane_suffix)
                            .map(|w| (w.earliest_arrive_sec - tr1.travel_secs).max(0.0))
                            .unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    if min_wait_now > 4.5 {
                        let has_immediate_filler = geom.camps.iter().enumerate().any(|(ci, c)| {
                            camp_tracker.is_available_now(ci)
                                && c.zone_id.owner_side() != Some(ally_side.opposite())
                                && dist2d(self_pos, [c.world_x, c.world_y]) <= 2000.0
                                && zone_states
                                    .get(c.zone_id.index())
                                    .map(|z| z.danger_score < 0.52)
                                    .unwrap_or(true)
                                && (c.effective_tier(clock_time) != CampTier::Ancient
                                    || eff_profile.can_farm_ancients)
                        }) || lane_waves.iter().any(|w| {
                            !w.is_upcoming
                                && w.earliest_arrive_sec <= 2.0
                                && w.zone_id.owner_side() != Some(ally_side.opposite())
                                && dist2d(self_pos, w.world_pos) <= 2000.0
                                && format!("lane:{}:{}", w.lane, w.wave_spawn_clock)
                                    != first.node_key
                                && zone_states
                                    .get(w.zone_id.index())
                                    .map(|z| z.danger_score < 0.52)
                                    .unwrap_or(true)
                        });
                        if has_immediate_filler {
                            idle_gap_detected = true;
                        }
                    }
                }
            }

            // `:46..:55` Priority Ancient/Large Stack window check: never let an earlier locked
            // plan silently miss stacking a nearby alive Ancient or Large camp before `:00`.
            if (46..=55).contains(&secs_into_min)
                && clock_time >= 100
                && !plan.steps.iter().any(|s| s.kind == FarmStepKind::StackCamp)
            {
                let near_stackable_high_camp = geom.camps.iter().enumerate().any(|(ci, c)| {
                    if !camp_tracker.is_available_now(ci) {
                        return false;
                    }
                    let tier = c.effective_tier(clock_time);
                    matches!(tier, CampTier::Ancient | CampTier::Large)
                        && (tier != CampTier::Ancient || eff_profile.can_farm_ancients)
                        && c.zone_id.owner_side() != Some(ally_side.opposite())
                        && dist2d(self_pos, [c.world_x, c.world_y]) <= 2300.0
                        && zone_states
                            .get(c.zone_id.index())
                            .map(|z| z.danger_score < 0.50)
                            .unwrap_or(true)
                });
                if near_stackable_high_camp {
                    stack_window_opportunity = true;
                }
            }
        }

        // 2. Check hard immediate replan triggers first
        let since_replan = clock_time - self.last_replan_clock;
        let hard_reason: Option<&'static str> = match self.active_plan.as_ref() {
            None => Some("初始化路线"),
            Some(plan) => {
                if plan.steps.is_empty() {
                    Some("续接下一轮")
                } else if popped_completed {
                    Some("完成接续")
                } else if minute_bucket > plan.minute_bucket {
                    Some("整分刷野更新")
                } else if sudden_tp {
                    Some("传送换路重算")
                } else if tp_invalidated {
                    Some("TP条件变化")
                } else if (critical_danger_breached && since_replan >= 1)
                    || (danger_breached && since_replan >= 2)
                {
                    Some("避险改道")
                } else if teammate_cleared_planned && since_replan >= 1 {
                    Some("野点已空重算")
                } else if idle_gap_detected && since_replan >= 1 {
                    Some("补空档刷野")
                } else if self.off_route_secs >= HEADING_REPLAN_HOLD_SECS
                    && since_replan >= MIN_REPLAN_COOLDOWN_SECS
                {
                    Some("偏离路线重算")
                } else {
                    None
                }
            }
        };

        // 3. 65s TD-OPTW solve (internal 4–6 steps across `:00`, projected strictly to <=2+1 steps).
        //    Also tracks the exact 65s continuation utility of keeping the current locked Step 1 so
        //    MPC hysteresis compares apples-to-apples on the single expected net gold scale.
        let locked_step1_key: Option<String> = self
            .active_plan
            .as_ref()
            .and_then(|p| p.steps.first())
            .map(|s| s.node_key.clone());
        let (mut candidate_plan, candidate_score, locked_continuation_score, gbdt_us) =
            self.solve_td_optw_route(
                geom,
                ally_side,
                clock_time,
                self_pos,
                self_hero,
                &eff_profile,
                camp_tracker,
                lane_waves,
                zone_states,
                smoke_risk,
                tower_alive,
                ally_core_positions,
                preferred_step1_key.as_deref(),
                locked_step1_key.as_deref(),
                hard_reason.unwrap_or("动态位置优化"),
            );
        self.last_gbdt_infer_us = gbdt_us;

        let mut adopt_reason = hard_reason;
        if adopt_reason.is_none()
            && stack_window_opportunity
            && since_replan >= 2
            && candidate_plan
                .steps
                .iter()
                .any(|s| s.kind == FarmStepKind::StackCamp)
        {
            adopt_reason = Some("屯野窗口提示");
        }
        if adopt_reason.is_none() {
            if let (Some(locked), Some(cand_first)) =
                (self.active_plan.as_ref(), candidate_plan.steps.first())
            {
                if let Some(locked_first) = locked.steps.first() {
                    let speed = (self.self_vel[0].powi(2) + self.self_vel[1].powi(2)).sqrt();
                    let d_locked = dist2d(self_pos, locked_first.world_pos);
                    let d_cand = dist2d(self_pos, cand_first.world_pos);

                    // A. Heading-intent alignment: if player walks steadily away from locked Step 1
                    //    or directly toward a different Step 1 for ~1.7s, adapt cleanly to their path.
                    let heading_diverging = !locked_first.via_tp
                        && !locked_first.via_twin_gate
                        && speed >= 145.0
                        && d_locked > 680.0
                        && {
                            let vx = self.self_vel[0] / speed;
                            let vy = self.self_vel[1] / speed;
                            let dot_locked = ((locked_first.world_pos[0] - self_pos[0]) * vx
                                + (locked_first.world_pos[1] - self_pos[1]) * vy)
                                / d_locked.max(1.0);
                            let dot_cand = if d_cand > 120.0 {
                                ((cand_first.world_pos[0] - self_pos[0]) * vx
                                    + (cand_first.world_pos[1] - self_pos[1]) * vy)
                                    / d_cand
                            } else {
                                1.0
                            };
                            let diff_target = cand_first.node_key != locked_first.node_key;
                            dot_locked < 0.15
                                || (diff_target
                                    && dot_cand > dot_locked + 0.45
                                    && d_cand + 350.0 < d_locked)
                        };
                    if heading_diverging {
                        self.heading_diverge_secs += eff_dt;
                    } else {
                        self.heading_diverge_secs =
                            (self.heading_diverge_secs - eff_dt * 0.75).max(0.0);
                    }

                    // B. Opportunistic upgrade hysteresis on exact 65s expected net gold (`U`):
                    //    adopt a strictly better 65s trajectory after ~1.8s hold.
                    let meaningful_upgrade = cand_first.node_key != locked_first.node_key
                        && match locked_continuation_score {
                            Some(locked_score) => {
                                candidate_score > locked_score + 95.0
                                    && candidate_score > locked_score.max(0.0) * 1.15
                            }
                            None => candidate_score > 80.0,
                        };
                    if meaningful_upgrade {
                        if self.better_plan_step1_key.as_deref()
                            == Some(cand_first.node_key.as_str())
                        {
                            self.better_plan_secs += eff_dt;
                        } else {
                            self.better_plan_step1_key = Some(cand_first.node_key.clone());
                            self.better_plan_secs = eff_dt;
                        }
                    } else {
                        self.better_plan_secs = 0.0;
                        self.better_plan_step1_key = None;
                    }

                    if since_replan >= MIN_REPLAN_COOLDOWN_SECS {
                        let locked_imm = locked.steps.iter().filter(|s| !s.is_next_minute).count();
                        let cand_imm = candidate_plan
                            .steps
                            .iter()
                            .filter(|s| !s.is_next_minute)
                            .count();
                        if self.heading_diverge_secs >= HEADING_REPLAN_HOLD_SECS
                            && cand_first.node_key != locked_first.node_key
                        {
                            adopt_reason = Some("跟随走位重算");
                        } else if self.better_plan_secs >= BETTER_PLAN_HOLD_SECS {
                            adopt_reason = Some(if cand_first.via_tp {
                                if cand_first.kind == FarmStepKind::AncientCamp {
                                    "TP三角区刷远古"
                                } else {
                                    "TP收安全大波线"
                                }
                            } else {
                                "更优路线切换"
                            });
                        } else if locked_imm <= 1
                            && cand_imm >= 2
                            && cand_first.node_key == locked_first.node_key
                        {
                            adopt_reason = Some("滚动延伸路线");
                        }
                    }
                }
            }
        }

        if let Some(reason) = adopt_reason {
            let previous_plan = self
                .active_plan
                .as_ref()
                .filter(|plan| !plan.steps.is_empty())
                .cloned();
            candidate_plan.replan_reason = reason.to_string();
            self.last_replan_clock = clock_time;
            self.off_route_secs = 0.0;
            self.heading_diverge_secs = 0.0;
            self.better_plan_secs = 0.0;
            self.better_plan_step1_key = None;

            if candidate_plan.steps.is_empty() {
                if let Some(mut old_plan) = previous_plan {
                    old_plan.planned_at_clock = clock_time;
                    old_plan.secs_left_in_minute = secs_left_in_minute;
                    let base_reason = reason.strip_suffix("·暂无安全新路线").unwrap_or(reason);
                    old_plan.replan_reason = format!("{base_reason}·暂无安全新路线");
                    let base_summary = old_plan
                        .summary_short
                        .strip_prefix("风险上升·暂沿旧线·")
                        .unwrap_or(&old_plan.summary_short);
                    old_plan.summary_short = format!("风险上升·暂沿旧线·{base_summary}");
                    self.step1_key = old_plan.steps.first().map(|s| s.node_key.clone());
                    self.step1_min_dist = old_plan
                        .steps
                        .first()
                        .map(|s| dist2d(self_pos, s.world_pos))
                        .unwrap_or(f32::MAX);
                    self.active_plan = Some(old_plan);
                    return self.active_plan.clone();
                }
            }
            // Populate B3 GridNav walking waypoints ONLY for the newly adopted <= 2 immediate walking steps
            self.populate_walk_waypoints(&mut candidate_plan.steps, self_pos, &eff_profile);
            self.last_step1_wp_pos = Some(self_pos);
            self.step1_key = candidate_plan.steps.first().map(|s| s.node_key.clone());
            self.step1_min_dist = candidate_plan
                .steps
                .first()
                .map(|s| dist2d(self_pos, s.world_pos))
                .unwrap_or(f32::MAX);
            self.active_plan = Some(candidate_plan);
        } else if let Some(plan) = self.active_plan.as_mut() {
            // Smoothly refresh ETAs, numbering, risk scores, Step-1 waypoints (when moved >= 260u),
            // and summary without changing step order
            let mut cur_pos = self_pos;
            let mut cur_t = 0.0f32;
            let mut sum_gold = 0.0f32;
            let mut sum_xp = 0.0f32;
            let refresh_step1_wp = self
                .last_step1_wp_pos
                .map(|p| dist2d(p, self_pos) >= 480.0)
                .unwrap_or(true);
            for (i, step) in plan.steps.iter_mut().enumerate() {
                step.step_index = (i + 1) as u8;
                if step.via_tp {
                    if let Some(tp) = self.nav.estimate_tp_to_point(
                        geom,
                        ally_side,
                        cur_pos,
                        step.world_pos,
                        &eff_profile,
                        tower_alive,
                        self_hero.tp_ready,
                    ) {
                        cur_t += tp.total_secs;
                        step.tp_tower_uv = Some(tp.tower_uv);
                        step.waypoints_uv.clear();
                    } else {
                        let tr = self
                            .nav
                            .estimate_travel(cur_pos, step.world_pos, &eff_profile);
                        cur_t += tr.travel_secs;
                        step.via_tp = false;
                        step.tp_tower_uv = None;
                        if i < MAX_IMMEDIATE_STEPS && !step.is_next_minute && !tr.via_twin_gate {
                            step.waypoints_uv = self.nav.compute_walk_waypoints_uv(
                                cur_pos,
                                step.world_pos,
                                &eff_profile,
                            );
                        }
                    }
                } else {
                    let tr = self
                        .nav
                        .estimate_travel(cur_pos, step.world_pos, &eff_profile);
                    cur_t += tr.travel_secs;
                    step.via_twin_gate = tr.via_twin_gate;
                    step.twin_gate_uvs = tr.gate_uvs;
                    if step.via_twin_gate || step.is_next_minute || i >= MAX_IMMEDIATE_STEPS {
                        step.waypoints_uv.clear();
                    } else if i == 0 && refresh_step1_wp {
                        step.waypoints_uv = self.nav.compute_walk_waypoints_uv(
                            cur_pos,
                            step.world_pos,
                            &eff_profile,
                        );
                    }
                }
                step.eta_secs = cur_t;
                if let Some(zs) = zone_states.get(step.zone_id.index()) {
                    step.risk_score = zs.danger_score;
                }
                cur_t += step.clear_secs;
                cur_pos = step.world_pos;
                sum_gold += step.expected_gold;
                sum_xp += step.expected_xp;
            }
            if refresh_step1_wp {
                self.last_step1_wp_pos = Some(self_pos);
            }
            plan.total_expected_gold = sum_gold.round() as u32;
            plan.total_expected_xp = sum_xp.round() as u32;
            plan.summary_short = format_route_summary(
                plan.secs_left_in_minute,
                plan.total_expected_gold,
                &plan.steps,
            );
        }

        self.active_plan.clone()
    }

    /// Populates B3 `7.42a` GridNav walking polyline waypoints for up to the first 2 immediate
    /// walking steps (never for TP, Twin Gate, or dashed next-minute anchor legs).
    fn populate_walk_waypoints(
        &self,
        steps: &mut [FarmRouteStep],
        self_pos: [f32; 2],
        profile: &HeroFarmProfile,
    ) {
        let mut prev_pos = self_pos;
        for (idx, step) in steps.iter_mut().enumerate() {
            if idx < MAX_IMMEDIATE_STEPS
                && !step.is_next_minute
                && !step.via_tp
                && !step.via_twin_gate
            {
                step.waypoints_uv =
                    self.nav
                        .compute_walk_waypoints_uv(prev_pos, step.world_pos, profile);
            } else {
                step.waypoints_uv.clear();
            }
            prev_pos = step.world_pos;
        }
    }

    /// 65s TD-OPTW Solver (Stage B1 + B2):
    /// - Single physical expected net gold objective:
    ///   `U = [(1 - p_die) * (Gold + w_xp * XP) - p_die * (DeathGoldLoss + t_respawn * GPM/60) - TpOppCost - SustainCost_hp] * exp(-t_finish / tau)`
    /// - Dominance-pruned Beam Search (`W = 28`, up to 6 steps across 65s & `:00` respawn)
    /// - Returns `(projected <= 2+1 plan, optimal 65s score, optional locked Step-1 65s continuation score)`.
    #[allow(clippy::too_many_arguments)]
    fn solve_td_optw_route(
        &self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        self_pos: [f32; 2],
        self_hero: &SelfLiveHeroState,
        profile: &HeroFarmProfile,
        camp_tracker: &CampStateTracker,
        lane_waves: &[LaneWaveWindow],
        zone_states: &[ZoneDecisionState],
        smoke_risk: RiskLevel,
        tower_alive: &HashMap<String, bool>,
        ally_core_positions: &[[f32; 2]],
        preferred_step1_key: Option<&str>,
        locked_step1_key: Option<&str>,
        replan_reason: &str,
    ) -> (FarmRoutePlan, f32, Option<f32>, f32) {
        let tp_ready = self_hero.tp_ready;
        let w_cfg = self.weights;
        let tau = w_cfg.time_discount_tau_secs.max(20.0);
        let alpha_c2 = w_cfg.alpha_c2_for(profile.role_style);
        let lane_bonus = w_cfg.lane_wave_bonus_for(profile.role_style);
        let camp_mult = w_cfg.camp_gold_mult_for(profile.role_style);
        let rune_mult = if profile.role_style == FarmRoleStyle::MidTempo {
            w_cfg.mid_rune_mult
        } else {
            1.0
        };
        let danger_mult = w_cfg.danger_aversion_mult;
        let minute_bucket = clock_time / 60;
        let secs_into_min = (clock_time % 60) as f32;
        let secs_to_respawn = (60.0 - secs_into_min).max(1.0);
        let horizon_secs = PLANNING_HORIZON_SECS;
        let enemy_side = ally_side.opposite();
        let enemy_base = match enemy_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let ally_base = match ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let in_ally_base = dist2d(self_pos, geom.zones[ally_base.index()].center_world) <= 3600.0;
        let early_laning = clock_time < 420;
        let max_allowed_danger = match smoke_risk {
            RiskLevel::Critical => 0.44,
            RiskLevel::Danger => 0.50,
            _ => ZONE_RISK_DANGER_MIN,
        };
        let max_corridor_danger = (max_allowed_danger + 0.06).min(ZONE_RISK_CRITICAL_MIN - 0.04);

        let danger_of = |z: TacticalZoneId| -> f32 {
            zone_states
                .get(z.index())
                .map(|s| s.danger_score)
                .unwrap_or(0.25)
        };

        // Strict enemy-territory safety gate: never trek across the map into enemy jungle before
        // 10:00 or during smoke; nearby low-risk invasions after 10:00 are priced via higher p_die.
        let enemy_side_allowed = |zone_id: TacticalZoneId, pos: [f32; 2], zd: f32| -> bool {
            if zone_id.owner_side() != Some(enemy_side) {
                return true;
            }
            clock_time >= 600
                && smoke_risk == RiskLevel::Safe
                && zd < 0.36
                && dist2d(self_pos, pos) <= 3100.0
        };

        let mut candidates: Vec<CandidateNode> = Vec::with_capacity(64);
        let mut wave_id_map: Vec<(u8, i32)> = Vec::with_capacity(16);
        let mut assign_wave_bit = |lane: u8, spawn_clk: i32| -> Option<u8> {
            if let Some(pos) = wave_id_map
                .iter()
                .position(|&(l, c)| l == lane && c == spawn_clk)
            {
                return Some(pos as u8);
            }
            if wave_id_map.len() < 32 {
                let idx = wave_id_map.len() as u8;
                wave_id_map.push((lane, spawn_clk));
                Some(idx)
            } else {
                None
            }
        };

        // --------------------------------------------------------------------
        // A. Current-minute available 7.42a neutral camps & Large/Ancient stack pulls
        // --------------------------------------------------------------------
        for (idx, camp) in geom.camps.iter().enumerate() {
            if !camp_tracker.is_available_now(idx) || camp.zone_id == enemy_base {
                continue;
            }
            let z_danger = danger_of(camp.zone_id);
            if z_danger >= max_allowed_danger {
                continue;
            }
            let camp_pos = [camp.world_x, camp.world_y];
            if !enemy_side_allowed(camp.zone_id, camp_pos, z_danger) {
                continue;
            }
            let tier = camp.effective_tier(clock_time);
            if tier == CampTier::Ancient && !profile.can_farm_ancients {
                continue;
            }
            let (raw_g, raw_x) = camp.expected_bounty_at(clock_time, camp.avg_creep_count);
            let conf_mult = if camp_tracker.status(idx) == CampStatus::Unknown {
                0.78
            } else {
                1.0
            };
            let stack_cnt = camp_tracker.stack_count(idx);
            let stack_bounty_mult = camp_tracker.stack_bounty_mult(idx);
            let stack_clear_mult = camp_tracker.stack_clear_mult(idx);
            // Physical creep share when an allied Pos 1/2/3 core is already farming this camp
            let ally_share = if ally_core_positions
                .iter()
                .any(|&ap| dist2d(ap, camp_pos) <= 950.0)
            {
                0.45
            } else {
                1.0
            };
            let midas_gold = if profile.has_midas && tier == CampTier::Large {
                32.0
            } else {
                0.0
            };
            let gold = raw_g * conf_mult * stack_bounty_mult * ally_share + midas_gold;
            let xp = raw_x * conf_mult * stack_bounty_mult * ally_share;
            let clear_secs = profile.clear_secs_for_camp(tier) * stack_clear_mult;
            let kind = if tier == CampTier::Ancient {
                FarmStepKind::AncientCamp
            } else {
                FarmStepKind::NeutralCamp
            };
            let base_lbl = camp_short_label(camp.zone_id, tier, camp.origin);
            let label_zh = if stack_cnt >= 2 {
                format!("{stack_cnt}层{base_lbl}")
            } else {
                base_lbl.clone()
            };
            let is_enemy_terr = camp.zone_id.owner_side() == Some(enemy_side);

            candidates.push(CandidateNode {
                kind,
                node_key: format!("camp:{idx}"),
                label_zh,
                world_pos: camp_pos,
                uv: camp.uv,
                zone_id: camp.zone_id,
                site_idx: 0,
                camp_idx: Some(idx),
                camp_tier: Some(tier),
                existing_stacks: stack_cnt.max(1),
                wave_bit: None,
                wave_lane: None,
                obj_bit: None,
                wave_contact_sec: None,
                wave_under_tower: false,
                earliest_sec: 0.0,
                latest_sec: (secs_to_respawn - 0.5).max(0.5),
                clear_secs,
                expected_gold: gold,
                expected_xp: xp,
                sustain_cost_gold: profile.camp_sustainability_penalty(tier),
                risk_score: z_danger,
                is_enemy_territory: is_enemy_terr,
                is_next_minute: false,
                is_stack_action: false,
                pull_second: Some(camp.pull_second),
                tp_estimate: None,
            });

            // Explicit `:pull_second` Stack-Pull node for Large & Ancient camps reachable inside
            // the 65s TD-OPTW horizon (payoff comes cleanly from the `:00` 2-stack clear, zero fake bonus).
            if clock_time >= 100
                && secs_to_respawn <= 48.0
                && secs_to_respawn + 6.0 <= horizon_secs
                && matches!(tier, CampTier::Ancient | CampTier::Large)
                && !is_enemy_terr
                && dist2d(self_pos, camp_pos) <= 4600.0
            {
                let pull_from_now = camp.pull_second as f32 - secs_into_min;
                if (-1.5..=44.0).contains(&pull_from_now) {
                    candidates.push(CandidateNode {
                        kind: FarmStepKind::StackCamp,
                        node_key: format!("stack:{idx}"),
                        label_zh: format!("屯{base_lbl}(:{})", camp.pull_second),
                        world_pos: camp_pos,
                        uv: camp.uv,
                        zone_id: camp.zone_id,
                        site_idx: 0,
                        camp_idx: Some(idx),
                        camp_tier: Some(tier),
                        existing_stacks: stack_cnt.max(1),
                        wave_bit: None,
                        wave_lane: None,
                        obj_bit: None,
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: (pull_from_now - 1.5).max(0.0),
                        latest_sec: (pull_from_now + 1.5).max(0.5),
                        clear_secs: 3.0,
                        expected_gold: 0.0,
                        expected_xp: 0.0,
                        sustain_cost_gold: 0.0,
                        risk_score: z_danger,
                        is_enemy_territory: false,
                        is_next_minute: false,
                        is_stack_action: true,
                        pull_second: Some(camp.pull_second),
                        tp_estimate: None,
                    });
                }
            }
        }

        // --------------------------------------------------------------------
        // B. Next-minute freshly respawned / stacked camps (always bridged inside 65s budget)
        // --------------------------------------------------------------------
        if secs_to_respawn + 2.0 < horizon_secs && clock_time >= 20 {
            let next_clock = (minute_bucket + 1) * 60 + 2;
            let mut next_camps: Vec<(usize, f32)> = geom
                .camps
                .iter()
                .enumerate()
                .filter_map(|(idx, c)| {
                    if c.zone_id == enemy_base {
                        return None;
                    }
                    let zd = danger_of(c.zone_id);
                    if zd >= max_allowed_danger {
                        return None;
                    }
                    let cpos = [c.world_x, c.world_y];
                    if !enemy_side_allowed(c.zone_id, cpos, zd) {
                        return None;
                    }
                    let d = dist2d(self_pos, cpos);
                    if d > 6800.0 {
                        return None;
                    }
                    Some((idx, d + zd * 4000.0))
                })
                .collect();
            next_camps.sort_by(|a, b| a.1.total_cmp(&b.1));
            let next_camp_limit = if secs_to_respawn <= 30.0 { 14 } else { 11 };
            for (idx, _) in next_camps.into_iter().take(next_camp_limit) {
                let camp = &geom.camps[idx];
                let tier = camp.effective_tier(next_clock);
                if tier == CampTier::Ancient && !profile.can_farm_ancients {
                    continue;
                }
                let (gold, xp) = camp.expected_bounty_at(next_clock, camp.avg_creep_count);
                let z_danger = danger_of(camp.zone_id);
                let cpos = [camp.world_x, camp.world_y];
                let kind = if tier == CampTier::Ancient {
                    FarmStepKind::AncientCamp
                } else {
                    FarmStepKind::NeutralCamp
                };
                let existing = if camp_tracker.is_available_now(idx) {
                    camp_tracker.stack_count(idx).max(1)
                } else {
                    0
                };
                candidates.push(CandidateNode {
                    kind,
                    node_key: format!("camp_next:{idx}"),
                    label_zh: camp_short_label(camp.zone_id, tier, camp.origin),
                    world_pos: cpos,
                    uv: camp.uv,
                    zone_id: camp.zone_id,
                    site_idx: 0,
                    camp_idx: Some(idx),
                    camp_tier: Some(tier),
                    existing_stacks: existing,
                    wave_bit: None,
                    wave_lane: None,
                    obj_bit: None,
                    wave_contact_sec: None,
                    wave_under_tower: false,
                    earliest_sec: secs_to_respawn + 0.5,
                    latest_sec: horizon_secs - 1.0,
                    clear_secs: profile.clear_secs_for_camp(tier),
                    expected_gold: gold,
                    expected_xp: xp,
                    sustain_cost_gold: profile.camp_sustainability_penalty(tier),
                    risk_score: z_danger,
                    is_enemy_territory: camp.zone_id.owner_side() == Some(enemy_side),
                    is_next_minute: true,
                    is_stack_action: false,
                    pull_second: None,
                    tp_estimate: None,
                });
            }
        }

        // --------------------------------------------------------------------
        // C. Fused 7.42a Lane Creep Wave Windows (walkable + dynamic marching intercept)
        // --------------------------------------------------------------------
        let mut tp_wave_defer: Vec<(&LaneWaveWindow, Option<u8>, f32, String)> = Vec::new();
        for w in lane_waves {
            if w.zone_id == enemy_base {
                continue;
            }
            let z_danger = danger_of(w.zone_id);
            if z_danger >= max_allowed_danger {
                continue;
            }
            let is_enemy_terr = w.zone_id.owner_side() == Some(enemy_side);
            if is_enemy_terr && (dist2d(self_pos, w.world_pos) > 3600.0 || z_danger >= 0.42) {
                continue;
            }
            let ally_core_contesting = ally_core_positions
                .iter()
                .any(|&ap| dist2d(ap, w.world_pos) <= 1650.0);
            let wave_share = if ally_core_contesting { 0.35 } else { 1.0 };
            let tower_def_gold = if w.threatens_ally_tower && !ally_core_contesting {
                20.0
            } else {
                0.0
            };
            let label = if w.is_upcoming {
                format!("{}下波线", lane_zh_name(w.lane))
            } else {
                format!("{}兵线", lane_zh_name(w.lane))
            };
            let contact_sec = if w.is_upcoming {
                w.earliest_arrive_sec + 2.0
            } else {
                0.0
            };
            let wbit = assign_wave_bit(w.lane, w.wave_spawn_clock);

            candidates.push(CandidateNode {
                kind: FarmStepKind::LaneWave,
                node_key: format!("lane:{}:{}", w.lane, w.wave_spawn_clock),
                label_zh: label.clone(),
                world_pos: w.world_pos,
                uv: w.uv,
                zone_id: w.zone_id,
                site_idx: 0,
                camp_idx: None,
                camp_tier: None,
                existing_stacks: 0,
                wave_bit: wbit,
                wave_lane: Some(w.lane),
                obj_bit: None,
                wave_contact_sec: Some(contact_sec),
                wave_under_tower: w.threatens_ally_tower,
                earliest_sec: w.earliest_arrive_sec,
                latest_sec: w.latest_arrive_sec.min(horizon_secs),
                clear_secs: profile.clear_secs_for_lane_wave(),
                expected_gold: w.expected_gold * wave_share + tower_def_gold,
                expected_xp: w.expected_xp * wave_share,
                sustain_cost_gold: profile.low_hp_caution * 14.0,
                risk_score: z_danger,
                is_enemy_territory: is_enemy_terr,
                is_next_minute: w.earliest_arrive_sec >= secs_to_respawn,
                is_stack_action: false,
                pull_second: None,
                tp_estimate: None,
            });

            // Dynamic path-intercept option for marching enemy waves along the 7.42a lane spline
            if let (Some(cur_p), Some(stop_p)) = (w.marching_cur_progress, w.marching_stop_progress)
            {
                let sampler = &self.lane_samplers[w.lane as usize];
                if sampler.is_valid() && w.earliest_arrive_sec >= 3.5 && !ally_core_contesting {
                    let total_len = sampler.total_len().max(1000.0);
                    let march_rate = 325.0 / total_len;
                    let dir = if stop_p >= cur_p { 1.0f32 } else { -1.0f32 };
                    let eta_meet = ((stop_p - cur_p) * dir).max(0.0) / march_rate;
                    let mut p_int = cur_p;
                    let mut t_int = eta_meet * 0.5;
                    for _ in 0..2 {
                        let wp = sampler.sample_progress(p_int);
                        let tr = self.nav.estimate_travel(self_pos, wp, profile);
                        t_int = tr.travel_secs.clamp(0.5, eta_meet);
                        let raw_p = cur_p + dir * (march_rate * t_int);
                        p_int = if dir > 0.0 {
                            raw_p.min(stop_p)
                        } else {
                            raw_p.max(stop_p)
                        };
                    }
                    let int_world = sampler.sample_progress(p_int);
                    let int_zone = geom.locate_zone(int_world[0], int_world[1]);
                    let int_danger = danger_of(int_zone);
                    let dist_ahead_of_stop = dist2d(int_world, w.world_pos);
                    let ally_int_contesting = ally_core_positions
                        .iter()
                        .any(|&ap| dist2d(ap, int_world) <= 1650.0);
                    if dist_ahead_of_stop >= 750.0
                        && int_zone != enemy_base
                        && int_danger < max_allowed_danger
                        && !ally_int_contesting
                        && enemy_side_allowed(int_zone, int_world, int_danger)
                    {
                        candidates.push(CandidateNode {
                            kind: FarmStepKind::LaneWave,
                            node_key: format!("lane_int:{}:{}", w.lane, w.wave_spawn_clock),
                            label_zh: format!("迎{}线", lane_zh_name(w.lane)),
                            world_pos: int_world,
                            uv: geom.overview.world_to_uv(int_world[0], int_world[1]),
                            zone_id: int_zone,
                            site_idx: 0,
                            camp_idx: None,
                            camp_tier: None,
                            existing_stacks: 0,
                            wave_bit: wbit,
                            wave_lane: Some(w.lane),
                            obj_bit: None,
                            wave_contact_sec: Some(eta_meet + 1.5),
                            wave_under_tower: false,
                            earliest_sec: (t_int - 1.5).max(0.0),
                            latest_sec: (t_int + 10.0).min(horizon_secs),
                            clear_secs: profile.clear_secs_for_lane_wave(),
                            expected_gold: w.expected_gold,
                            expected_xp: w.expected_xp,
                            sustain_cost_gold: profile.low_hp_caution * 14.0,
                            risk_score: int_danger,
                            is_enemy_territory: int_zone.owner_side() == Some(enemy_side),
                            is_next_minute: t_int >= secs_to_respawn,
                            is_stack_action: false,
                            pull_second: None,
                            tp_estimate: None,
                        });
                    }
                }
            }

            if tp_ready
                && !ally_core_contesting
                && clock_time >= 360
                && smoke_risk != RiskLevel::Critical
                && z_danger < 0.36
                && !is_enemy_terr
            {
                tp_wave_defer.push((w, wbit, z_danger, label));
            }
        }

        // Check whether immediately farmable, safe local resources already exist within the
        // 1800u core foot-side circle BEFORE adding cross-map TP candidates.
        let has_core_local_step1 = !in_ally_base
            && candidates.iter().any(|c| {
                if c.is_next_minute
                    || c.is_stack_action
                    || c.earliest_sec > 4.5
                    || c.tp_estimate.is_some()
                    || c.sustain_cost_gold >= 90.0
                {
                    return false;
                }
                if dist2d(self_pos, c.world_pos) > CORE_LOCAL_STEP1_RADIUS {
                    return false;
                }
                let tr = self.nav.estimate_travel(self_pos, c.world_pos, profile);
                if tr.via_twin_gate || tr.travel_secs > 6.5 || tr.travel_secs > c.latest_sec {
                    return false;
                }
                let wait = (c.earliest_sec - tr.travel_secs).max(0.0);
                wait <= 4.5 && (tr.travel_secs + wait + c.clear_secs) <= horizon_secs
            });

        // --------------------------------------------------------------------
        // C2. Gated TP Candidates (Exact 3 Triggers, Pos 1/2/3 Guard, Ignore Pos 4/5):
        //   1) Foot-side (<= 1800u) is empty -> TP to safe cross-map wave
        //   2) Safe wave crashing onto / threatening allied tower -> TP to defend & farm
        //   3) Allied Triangle Ancients (when foot-side empty OR stacked >= 2) -> TP Outpost/T2
        // --------------------------------------------------------------------
        for (w, wbit, z_danger, label) in tp_wave_defer {
            if has_core_local_step1 && !w.threatens_ally_tower {
                continue;
            }
            if let Some(tp_est) = self.nav.estimate_tp_to_point(
                geom,
                ally_side,
                self_pos,
                w.world_pos,
                profile,
                tower_alive,
                tp_ready,
            ) {
                let tower_def_gold = if w.threatens_ally_tower { 55.0 } else { 0.0 };
                candidates.push(CandidateNode {
                    kind: FarmStepKind::LaneWave,
                    node_key: format!("lane_tp:{}:{}", w.lane, w.wave_spawn_clock),
                    label_zh: format!("TP{label}"),
                    world_pos: w.world_pos,
                    uv: w.uv,
                    zone_id: w.zone_id,
                    site_idx: 0,
                    camp_idx: None,
                    camp_tier: None,
                    existing_stacks: 0,
                    wave_bit: wbit,
                    wave_lane: Some(w.lane),
                    obj_bit: None,
                    wave_contact_sec: Some(if w.is_upcoming {
                        w.earliest_arrive_sec + 2.0
                    } else {
                        0.0
                    }),
                    wave_under_tower: w.threatens_ally_tower,
                    earliest_sec: w.earliest_arrive_sec,
                    latest_sec: w.latest_arrive_sec.min(horizon_secs),
                    clear_secs: profile.clear_secs_for_lane_wave(),
                    expected_gold: w.expected_gold + tower_def_gold,
                    expected_xp: w.expected_xp,
                    sustain_cost_gold: profile.low_hp_caution * 14.0,
                    risk_score: z_danger,
                    is_enemy_territory: false,
                    is_next_minute: w.earliest_arrive_sec >= secs_to_respawn,
                    is_stack_action: false,
                    pull_second: None,
                    tp_estimate: Some(tp_est),
                });
            }
        }

        // TP Trigger 3: Allied Triangle Ancients (via Triangle Outpost / Mid T2 / Off T2)
        if tp_ready
            && profile.can_farm_ancients
            && clock_time >= 480
            && smoke_risk != RiskLevel::Critical
        {
            let ally_triangle = match ally_side {
                Side::Radiant => TacticalZoneId::RadiantTriangle,
                Side::Dire => TacticalZoneId::DireTriangle,
            };
            let tri_danger = danger_of(ally_triangle);
            if tri_danger < 0.35 {
                for (idx, camp) in geom.camps.iter().enumerate() {
                    if camp.zone_id != ally_triangle || !camp_tracker.is_available_now(idx) {
                        continue;
                    }
                    let tier = camp.effective_tier(clock_time);
                    if tier != CampTier::Ancient {
                        continue;
                    }
                    let camp_pos = [camp.world_x, camp.world_y];
                    let stack_cnt = camp_tracker.stack_count(idx);
                    if has_core_local_step1 && stack_cnt < 2 {
                        continue;
                    }
                    if ally_core_positions
                        .iter()
                        .any(|&ap| dist2d(ap, camp_pos) <= 1650.0)
                    {
                        continue;
                    }
                    if let Some(tp_est) = self.nav.estimate_tp_to_point(
                        geom,
                        ally_side,
                        self_pos,
                        camp_pos,
                        profile,
                        tower_alive,
                        tp_ready,
                    ) {
                        let (raw_g, raw_x) =
                            camp.expected_bounty_at(clock_time, camp.avg_creep_count);
                        let gold = raw_g * camp_tracker.stack_bounty_mult(idx);
                        let xp = raw_x * camp_tracker.stack_bounty_mult(idx);
                        let clear_secs =
                            profile.clear_secs_for_camp(tier) * camp_tracker.stack_clear_mult(idx);
                        let base_lbl = camp_short_label(camp.zone_id, tier, camp.origin);
                        let lbl = if stack_cnt >= 2 {
                            format!("TP{stack_cnt}层{base_lbl}")
                        } else {
                            format!("TP{base_lbl}")
                        };
                        candidates.push(CandidateNode {
                            kind: FarmStepKind::AncientCamp,
                            node_key: format!("camp_tp:{idx}"),
                            label_zh: lbl,
                            world_pos: camp_pos,
                            uv: camp.uv,
                            zone_id: camp.zone_id,
                            site_idx: 0,
                            camp_idx: Some(idx),
                            camp_tier: Some(tier),
                            existing_stacks: stack_cnt.max(1),
                            wave_bit: None,
                            wave_lane: None,
                            obj_bit: None,
                            wave_contact_sec: None,
                            wave_under_tower: false,
                            earliest_sec: 0.0,
                            latest_sec: (secs_to_respawn - 0.5).max(0.5),
                            clear_secs,
                            expected_gold: gold,
                            expected_xp: xp,
                            sustain_cost_gold: profile.camp_sustainability_penalty(tier),
                            risk_score: tri_danger,
                            is_enemy_territory: false,
                            is_next_minute: false,
                            is_stack_action: false,
                            pull_second: None,
                            tp_estimate: Some(tp_est),
                        });
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // D. Opportunistic 7.42a timed objectives (Water/Power Runes, Lotus, Wisdom, Bounty)
        // --------------------------------------------------------------------
        self.append_timed_objectives(
            &mut candidates,
            self_pos,
            ally_side,
            clock_time,
            secs_to_respawn,
            horizon_secs,
            enemy_base,
            max_allowed_danger,
            profile,
            &danger_of,
        );

        // Cap candidate pool to 64 (preserving locked Step 1 & stack closures if present)
        if candidates.len() > 64 {
            candidates.sort_by(|a, b| {
                let lock_a = locked_step1_key == Some(a.node_key.as_str());
                let lock_b = locked_step1_key == Some(b.node_key.as_str());
                if lock_a != lock_b {
                    return lock_b.cmp(&lock_a);
                }
                let pa = profile.estimate_death_prob(
                    a.risk_score,
                    a.risk_score,
                    smoke_risk,
                    4.0,
                    a.clear_secs,
                    a.is_enemy_territory,
                );
                let pb = profile.estimate_death_prob(
                    b.risk_score,
                    b.risk_score,
                    smoke_risk,
                    4.0,
                    b.clear_secs,
                    b.is_enemy_territory,
                );
                let sa = profile.expected_net_gold(a.expected_gold, a.expected_xp, pa, 0.0)
                    - dist2d(self_pos, a.world_pos) * 0.04;
                let sb = profile.expected_net_gold(b.expected_gold, b.expected_xp, pb, 0.0)
                    - dist2d(self_pos, b.world_pos) * 0.04;
                sb.total_cmp(&sa)
            });
            candidates.truncate(64);
        }

        // Deduplicate spatial coordinates into compact `sites_world` (`0 = self_pos`, `1..=S`)
        // so `camp:k`, `stack:k`, `camp_next:k` share 1 site for O(1) lazy travel/corridor caching.
        let mut sites_world: Vec<[f32; 2]> = Vec::with_capacity(40);
        sites_world.push(self_pos);
        for cand in &mut candidates {
            if let Some(existing) = sites_world
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, &p)| dist2d(p, cand.world_pos) <= 40.0)
                .map(|(i, _)| i as u8)
            {
                cand.site_idx = existing;
            } else {
                let idx = sites_world.len() as u8;
                sites_world.push(cand.world_pos);
                cand.site_idx = idx;
            }
        }
        let num_sites = sites_world.len();

        // Precompute base camp gross value table for fast stack-potential beam heuristic
        let mut camp_base_val = [0.0f32; 64];
        for cand in &candidates {
            if let Some(cidx) = cand.camp_idx {
                if cidx < 64 && !cand.is_stack_action {
                    let v = cand.expected_gold + profile.xp_gold_weight * cand.expected_xp;
                    if v > camp_base_val[cidx] {
                        camp_base_val[cidx] = v;
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // E. 65s TD-OPTW Dominance-Pruned Beam Search (Depth 1..=6, Width 28)
        // --------------------------------------------------------------------
        let has_near_step1 = !in_ally_base
            && !has_core_local_step1
            && candidates.iter().any(|c| {
                if c.is_next_minute
                    || c.is_stack_action
                    || c.earliest_sec > 7.5
                    || c.tp_estimate.is_some()
                    || c.sustain_cost_gold >= 90.0
                {
                    return false;
                }
                if dist2d(self_pos, c.world_pos) > NEAR_LOCAL_STEP1_RADIUS {
                    return false;
                }
                let tr = self.nav.estimate_travel(self_pos, c.world_pos, profile);
                if tr.via_twin_gate || tr.travel_secs > 10.0 || tr.travel_secs > c.latest_sec {
                    return false;
                }
                let wait = (c.earliest_sec - tr.travel_secs).max(0.0);
                wait <= 7.5 && (tr.travel_secs + wait + c.clear_secs) <= horizon_secs
            });

        let self_zone = geom.locate_zone(self_pos[0], self_pos[1]);
        let evacuating_danger = danger_of(self_zone) >= 0.50 || smoke_risk == RiskLevel::Critical;

        let (max_step1_dist, max_step1_secs): (f32, f32) = if has_core_local_step1 {
            (2050.0, 7.0)
        } else if has_near_step1 {
            (2950.0, 10.5)
        } else if in_ally_base {
            (7600.0, 26.0)
        } else if evacuating_danger {
            (5800.0, 20.0)
        } else {
            (MAX_FALLBACK_WALK_RADIUS, 14.5)
        };
        let max_next_leg_dist: f32 = if early_laning { 2400.0 } else { 3650.0 };
        let max_next_leg_secs: f32 = if early_laning { 8.0 } else { 12.5 };

        // Precompute safe-hub positioning tie-breaker (`<= 18g`) ONCE per unique site
        let site_end_pot: Vec<f32> = sites_world
            .iter()
            .map(|&p| end_position_potential(p, geom, ally_side, &danger_of, max_allowed_danger))
            .collect();

        // Lazy directed edge cache: computes `estimate_travel` + `estimate_path_risk` AT MOST ONCE
        // per unique `(from_site, to_site)` pair actually touched by the beam search.
        let mut edge_cache: Vec<Option<CachedSiteEdge>> = vec![None; num_sites * num_sites];
        let mut get_site_edge = |from_s: usize, to_s: usize| -> CachedSiteEdge {
            let slot = from_s * num_sites + to_s;
            if let Some(edge) = edge_cache[slot] {
                return edge;
            }
            let edge = if from_s == to_s {
                let z = geom.locate_zone(sites_world[to_s][0], sites_world[to_s][1]);
                CachedSiteEdge {
                    travel_secs: 0.25,
                    path_risk: danger_of(z),
                    leg_dist: 0.0,
                    via_twin_gate: false,
                    gate_uvs: None,
                }
            } else {
                let p_from = sites_world[from_s];
                let p_to = sites_world[to_s];
                let tr = self.nav.estimate_travel(p_from, p_to, profile);
                let pr = estimate_path_risk(p_from, p_to, tr, geom, &danger_of);
                CachedSiteEdge {
                    travel_secs: tr.travel_secs,
                    path_risk: pr,
                    leg_dist: dist2d(p_from, p_to),
                    via_twin_gate: tr.via_twin_gate,
                    gate_uvs: tr.gate_uvs,
                }
            };
            edge_cache[slot] = Some(edge);
            edge
        };

        // Precompute post-TP travel/corridor risk for TP candidates once
        let tp_post_risk: Vec<f32> = candidates
            .iter()
            .map(|c| {
                if let Some(tp) = c.tp_estimate {
                    let post_tr = self
                        .nav
                        .estimate_travel(tp.tower_world, c.world_pos, profile);
                    estimate_path_risk(tp.tower_world, c.world_pos, post_tr, geom, &danger_of)
                } else {
                    0.0
                }
            })
            .collect();

        // Residual farming rate (g/s) for optimistic beam pruning bound ONLY
        let residual_gps_bound = (profile.estimated_gpm / 60.0).clamp(5.0, 14.0);
        let beam_rank = |st: &BeamState| -> f32 {
            // Credit uncashed stacked camps waiting for `:00` so stack branches survive to depth+1
            let uncashed = st.stacked_camps_mask & !st.used_camps_next_min;
            let mut stack_pot = 0.0f32;
            let mut m = uncashed;
            while m != 0 {
                let cidx = m.trailing_zeros() as usize;
                m &= m - 1;
                if cidx < 64 {
                    stack_pot += camp_base_val[cidx] * 1.45 * (-secs_to_respawn / TIME_DISCOUNT_TAU_SECS).exp();
                }
            }
            let rem_time = (horizon_secs - st.elapsed).max(0.0);
            let rem_discount = (-(st.elapsed + rem_time * 0.5) / tau).exp();
            st.score + stack_pot + rem_time * residual_gps_bound * 0.42 * rem_discount
        };

        let root = BeamState {
            site_idx: 0,
            step_count: 0,
            steps: [StepRecord::default(); MAX_PLAN_DEPTH],
            elapsed: 0.0,
            score: 0.0,
            used_camps_this_min: 0,
            used_camps_next_min: 0,
            stacked_camps_mask: 0,
            blocked_respawn_mask: 0,
            tight_clear_camp: u8::MAX,
            tight_clear_respawn_prob: 1.0,
            used_waves_mask: 0,
            used_obj_mask: 0,
            last_lane_visit_sec: [-100.0; 3],
            tp_used: false,
            starts_with_locked: false,
        };

        // Track best terminal state per unique `(site_idx, starts_with_locked)` so C2 GBDT
        // terminal value inference runs AT MOST ONCE per unique reached endpoint site.
        let mut best_term_unlocked: Vec<Option<(f32, BeamState)>> = vec![None; num_sites];
        let mut best_term_locked: Vec<Option<(f32, BeamState)>> = vec![None; num_sites];

        let mut record_terminal = |st: &BeamState| {
            if st.step_count == 0 {
                return;
            }
            let s_idx = (st.site_idx as usize).min(num_sites.saturating_sub(1));
            if st.starts_with_locked
                && best_term_locked[s_idx]
                    .as_ref()
                    .map(|(sc, _)| st.score > *sc)
                    .unwrap_or(true)
            {
                best_term_locked[s_idx] = Some((st.score, *st));
            }
            if best_term_unlocked[s_idx]
                .as_ref()
                .map(|(sc, _)| st.score > *sc)
                .unwrap_or(true)
            {
                best_term_unlocked[s_idx] = Some((st.score, *st));
            }
        };

        let mut current_beam: Vec<BeamState> = Vec::with_capacity(BEAM_WIDTH);
        current_beam.push(root);
        let mut kept_beam: Vec<BeamState> = Vec::with_capacity(BEAM_WIDTH);
        let mut next_beam: Vec<(f32, BeamState)> = Vec::with_capacity(BEAM_WIDTH * 10);
        let has_twin_gates = self.nav.twin_gates.is_some();

        for depth in 0..MAX_PLAN_DEPTH {
            next_beam.clear();
            for st in &current_beam {
                let from_site = st.site_idx as usize;
                let from_pos = sites_world[from_site];

                for (ci, cand) in candidates.iter().enumerate() {
                    // 1. Structural & bitmask feasibility checks (all O(1))
                    if cand.tp_estimate.is_some() && (depth > 0 || st.tp_used) {
                        continue;
                    }
                    if cand.is_next_minute
                        && depth == 0
                        && (secs_to_respawn > 10.0 || has_core_local_step1)
                    {
                        continue;
                    }
                    if let Some(cidx) = cand.camp_idx {
                        if cidx < 64 {
                            let bit = 1u64 << cidx;
                            if cand.is_next_minute {
                                if (st.used_camps_next_min & bit) != 0
                                    || (st.blocked_respawn_mask & bit) != 0
                                {
                                    continue;
                                }
                            } else if cand.is_stack_action {
                                if (st.used_camps_this_min & bit) != 0
                                    || (st.stacked_camps_mask & bit) != 0
                                {
                                    continue;
                                }
                            } else if (st.used_camps_this_min & bit) != 0
                                || (st.stacked_camps_mask & bit) != 0
                            {
                                continue;
                            }
                        }
                    }
                    if let Some(wbit) = cand.wave_bit {
                        if (st.used_waves_mask & (1u32 << wbit)) != 0 {
                            continue;
                        }
                    }
                    if let Some(obit) = cand.obj_bit {
                        if (st.used_obj_mask & (1u32 << obit)) != 0 {
                            continue;
                        }
                    }

                    // 2. Fast Euclidean pre-filter before touching lazy edge cache
                    let to_site = cand.site_idx as usize;
                    let is_stacked_followup = cand.is_next_minute
                        && cand
                            .camp_idx
                            .map(|cidx| cidx < 64 && (st.stacked_camps_mask & (1u64 << cidx)) != 0)
                            .unwrap_or(false);
                    let is_locked_step1 =
                        depth == 0 && locked_step1_key == Some(cand.node_key.as_str());

                    let (
                        travel_secs,
                        via_twin_gate,
                        gate_uvs,
                        via_tp,
                        tp_tower_uv,
                        tp_opp_cost,
                        leg_dist,
                        path_risk,
                    ) = if let Some(tp) = cand.tp_estimate {
                        (
                            tp.total_secs,
                            false,
                            None,
                            true,
                            Some(tp.tower_uv),
                            tp.opportunity_cost_gold,
                            dist2d(tp.tower_world, cand.world_pos),
                            tp_post_risk[ci],
                        )
                    } else {
                        let dx = from_pos[0] - cand.world_pos[0];
                        let dy = from_pos[1] - cand.world_pos[1];
                        let euclid_sq = dx * dx + dy * dy;
                        let max_d = if depth == 0 {
                            if is_locked_step1 {
                                6800.0
                            } else if cand.is_stack_action || cand.kind == FarmStepKind::Objective {
                                max_step1_dist.max(2450.0)
                            } else {
                                max_step1_dist
                            }
                        } else if is_stacked_followup {
                            3600.0
                        } else {
                            max_next_leg_dist
                        };
                        let may_use_gate = has_twin_gates
                            && euclid_sq > 4500.0 * 4500.0
                            && !(depth == 0 && has_core_local_step1)
                            && cand.risk_score < 0.35;
                        if euclid_sq > max_d * max_d && !may_use_gate {
                            continue;
                        }
                        let edge = get_site_edge(from_site, to_site);
                        if edge.via_twin_gate {
                            if (depth == 0 && has_core_local_step1 && !is_locked_step1)
                                || cand.risk_score >= 0.35
                                || edge.travel_secs > 14.0
                            {
                                continue;
                            }
                        } else {
                            let max_s = if depth == 0 {
                                if is_locked_step1 {
                                    24.0
                                } else if cand.is_stack_action
                                    || cand.kind == FarmStepKind::Objective
                                {
                                    max_step1_secs.max(8.5)
                                } else {
                                    max_step1_secs
                                }
                            } else if is_stacked_followup {
                                13.0
                            } else {
                                max_next_leg_secs
                            };
                            if edge.leg_dist > max_d || edge.travel_secs > max_s {
                                continue;
                            }
                        }
                        (
                            edge.travel_secs,
                            edge.via_twin_gate,
                            edge.gate_uvs,
                            false,
                            None,
                            0.0,
                            edge.leg_dist,
                            edge.path_risk,
                        )
                    };

                    // Hard corridor safety guard (guarantees zero critical-danger routing)
                    if path_risk >= max_corridor_danger {
                        continue;
                    }

                    // 3. Time-window & 65s budget check
                    let raw_arrive = st.elapsed + travel_secs;
                    if raw_arrive > cand.latest_sec {
                        continue;
                    }
                    let wait_secs = (cand.earliest_sec - raw_arrive).max(0.0);
                    let max_wait = if is_stacked_followup {
                        10.0
                    } else if cand.is_next_minute {
                        11.0
                    } else if cand.is_stack_action {
                        7.5
                    } else {
                        8.5
                    };
                    if wait_secs > max_wait {
                        continue;
                    }
                    let start_sec = raw_arrive + wait_secs;
                    if depth == 0 && start_sec > 24.0 && !in_ally_base && !is_locked_step1 {
                        continue;
                    }
                    if let Some(lane) = cand.wave_lane {
                        if start_sec < st.last_lane_visit_sec[lane as usize] + 18.0 {
                            continue;
                        }
                    }

                    // 4. Physical bounty, wave consumption decay, and `:00` respawn / 2-stack physics
                    let mut step_gold = cand.expected_gold;
                    let mut step_xp = cand.expected_xp;
                    let mut step_clear = cand.clear_secs;
                    let mut stacked_clear_count = 0u8;

                    if let Some(contact_t) = cand.wave_contact_sec {
                        let decay_secs = (start_sec - contact_t).max(0.0);
                        let grace = if cand.wave_under_tower { 2.0 } else { 4.5 };
                        let eff_decay = (decay_secs - grace).max(0.0);
                        if eff_decay > 0.0 {
                            let decay_rate = if cand.wave_under_tower { 0.062 } else { 0.034 };
                            let min_frac = if cand.wave_under_tower { 0.18 } else { 0.25 };
                            let survival = (1.0 - decay_rate * eff_decay).clamp(min_frac, 1.0);
                            step_gold *= survival;
                            step_xp *= survival;
                        }
                    }

                    if cand.is_next_minute {
                        if let Some(cidx) = cand.camp_idx {
                            if is_stacked_followup {
                                // Exact `:53` stack -> `:00` multi-stack payoff + AoE cleave clear speedup
                                let new_stacks = (cand.existing_stacks.max(1) + 1).min(4);
                                let aoe_mult = if profile.has_aoe_clear { 1.32 } else { 1.56 };
                                let clear_mult = 1.0 + (new_stacks - 1) as f32 * (aoe_mult - 1.0);
                                step_gold *= new_stacks as f32;
                                step_xp *= new_stacks as f32;
                                step_clear *= clear_mult;
                                stacked_clear_count = new_stacks;
                            } else if st.tight_clear_camp as usize == cidx {
                                // Camp finished very close to `:00`: expected `:00` respawn reduced by spawn-block probability
                                step_gold *= st.tight_clear_respawn_prob;
                                step_xp *= st.tight_clear_respawn_prob;
                            } else if (st.used_camps_this_min & (1u64 << cidx)) == 0
                                && cand.existing_stacks >= 2
                            {
                                // Pre-existing support-stacked camp carried untouched across `:00`
                                let aoe_mult = if profile.has_aoe_clear { 1.32 } else { 1.56 };
                                let clear_mult =
                                    1.0 + (cand.existing_stacks - 1) as f32 * (aoe_mult - 1.0);
                                step_gold *= cand.existing_stacks as f32;
                                step_xp *= cand.existing_stacks as f32;
                                step_clear *= clear_mult;
                            }
                        }
                    }

                    let finish_sec = start_sec + step_clear;
                    let start_cap = if in_ally_base {
                        horizon_secs + 12.0
                    } else {
                        horizon_secs - 0.5
                    };
                    if start_sec >= start_cap {
                        continue;
                    }
                    // Smooth pro-rata horizon credit eliminates violent t=65s cliff jitter when a
                    // late step starts before 65s and finishes slightly past 65s.
                    let horizon_credit = if finish_sec <= horizon_secs || in_ally_base {
                        1.0
                    } else {
                        ((horizon_secs - start_sec) / step_clear.max(0.5)).clamp(0.15, 1.0)
                    };

                    // 5. Stage B1 Unified Single-Dimension Expected Net Gold Utility (`期望净金币`)
                    //    `U = [(1 - p_die)*(Gold + w_xp*XP) - p_die*(DeathGoldLoss + t_respawn*GPM/60) - TpOppCost - SustainCost] * exp(-t_finish/tau)`
                    let p_die = profile.estimate_death_prob(
                        cand.risk_score,
                        path_risk,
                        smoke_risk,
                        travel_secs,
                        step_clear,
                        cand.is_enemy_territory,
                    );
                    let gold_h = step_gold * horizon_credit;
                    let xp_h = step_xp * horizon_credit;
                    let is_lane_step = cand.kind == FarmStepKind::LaneWave;
                    let is_camp_step =
                        matches!(cand.kind, FarmStepKind::NeutralCamp | FarmStepKind::AncientCamp);
                    let is_rune_step = cand.kind == FarmStepKind::Objective
                        && cand.node_key.starts_with("obj:rune:");
                    let role_pref_gold = if is_lane_step {
                        lane_bonus * horizon_credit
                    } else if is_camp_step {
                        gold_h * (camp_mult - 1.0)
                    } else if is_rune_step {
                        gold_h * (rune_mult - 1.0)
                    } else {
                        0.0
                    };
                    let raw_net_gold = (1.0 - p_die.clamp(0.0, 0.95))
                        * (gold_h + profile.xp_gold_weight * xp_h + role_pref_gold)
                        - p_die.clamp(0.0, 0.95) * profile.death_cost_gold() * danger_mult
                        - tp_opp_cost
                        - cand.sustain_cost_gold * horizon_credit;

                    // Reject negative-EV steps (except safe stack pulls whose payoff lands at `:00`)
                    if cand.is_stack_action {
                        if p_die >= 0.14 {
                            continue;
                        }
                    } else if raw_net_gold <= 6.0 && !is_locked_step1 {
                        continue;
                    }

                    let t_mid = (start_sec + 0.5 * step_clear).min(horizon_secs);
                    let time_discount = (-t_mid / tau).exp();
                    let continuity_tiebreak = if depth == 0
                        && preferred_step1_key == Some(cand.node_key.as_str())
                        && leg_dist <= 2200.0
                    {
                        14.0
                    } else {
                        0.0
                    };
                    // Note: `p_die * (DeathGoldLoss + t_respawn * GPM/60)` in `expected_net_gold`
                    // already accounts for lost farm during respawn, so additive discounted U
                    // avoids double-counting death across subsequent steps.
                    let step_u = raw_net_gold * time_discount + continuity_tiebreak;

                    // 6. Advance `:00` respawn / stack / wave bitmasks cleanly (zero heap alloc)
                    let mut used_this = st.used_camps_this_min;
                    let mut used_next = st.used_camps_next_min;
                    let mut stacked_mask = st.stacked_camps_mask;
                    let mut blocked_mask = st.blocked_respawn_mask;
                    let mut tight_camp = st.tight_clear_camp;
                    let mut tight_surv = st.tight_clear_respawn_prob;

                    if let Some(cidx) = cand.camp_idx {
                        if cidx < 64 {
                            let bit = 1u64 << cidx;
                            if cand.is_next_minute {
                                used_next |= bit;
                            } else if cand.is_stack_action {
                                stacked_mask |= bit;
                            } else {
                                used_this |= bit;
                                // Physical `:00` spawn-box blocking model:
                                // finishing past `:00` blocks the `:00` respawn outright; finishing
                                // within tight margin (<5.5s Ancient / <4.0s Large / <2.5s Small-Med)
                                // carries realistic spawn-block risk if kite/damage runs slightly long.
                                let margin = secs_to_respawn - finish_sec;
                                if margin < 0.0 {
                                    blocked_mask |= bit;
                                } else {
                                    let tight_thresh = match cand.camp_tier {
                                        Some(CampTier::Ancient) => 5.5,
                                        Some(CampTier::Large) => 4.0,
                                        _ => 2.5,
                                    };
                                    if margin < tight_thresh {
                                        let p_block =
                                            ((tight_thresh - margin) / tight_thresh) * 0.72;
                                        tight_camp = cidx as u8;
                                        tight_surv = (1.0 - p_block).clamp(0.25, 1.0);
                                    }
                                }
                            }
                        }
                    }

                    let mut used_waves = st.used_waves_mask;
                    let mut lane_visit = st.last_lane_visit_sec;
                    if let Some(wbit) = cand.wave_bit {
                        used_waves |= 1u32 << wbit;
                    }
                    if let Some(lane) = cand.wave_lane {
                        lane_visit[lane as usize] = start_sec;
                    }
                    let mut used_objs = st.used_obj_mask;
                    if let Some(obit) = cand.obj_bit {
                        used_objs |= 1u32 << obit;
                    }

                    let mut steps_arr = st.steps;
                    steps_arr[depth] = StepRecord {
                        cand_idx: ci as u8,
                        start_sec,
                        clear_secs: step_clear,
                        expected_gold: step_gold,
                        expected_xp: step_xp,
                        risk_score: cand.risk_score.max(path_risk),
                        via_twin_gate,
                        gate_uvs,
                        via_tp,
                        tp_tower_uv,
                        is_next_minute: cand.is_next_minute,
                        is_stack_action: cand.is_stack_action,
                        stacked_clear_count,
                    };

                    let next_st = BeamState {
                        site_idx: cand.site_idx,
                        step_count: (depth + 1) as u8,
                        steps: steps_arr,
                        elapsed: finish_sec,
                        score: st.score + step_u,
                        used_camps_this_min: used_this,
                        used_camps_next_min: used_next,
                        stacked_camps_mask: stacked_mask,
                        blocked_respawn_mask: blocked_mask,
                        tight_clear_camp: tight_camp,
                        tight_clear_respawn_prob: tight_surv,
                        used_waves_mask: used_waves,
                        used_obj_mask: used_objs,
                        last_lane_visit_sec: lane_visit,
                        tp_used: st.tp_used || via_tp,
                        starts_with_locked: if depth == 0 {
                            is_locked_step1
                        } else {
                            st.starts_with_locked
                        },
                    };

                    record_terminal(&next_st);
                    if finish_sec < start_cap {
                        next_beam.push((beam_rank(&next_st), next_st));
                    }
                }
            }

            if next_beam.is_empty() {
                break;
            }

            // Label-Setting Dominance Pruning + Diversity-Preserving Beam Selection (`W = 24`):
            // Precomputed rank avoids O(N log N) repeated `.exp()` evaluations during sorting.
            next_beam.sort_by(|a, b| b.0.total_cmp(&a.0));

            kept_beam.clear();
            let mut per_site_cnt = [0u8; 65];
            let mut locked_kept = 0usize;

            for &(_, cand_st) in &next_beam {
                if kept_beam.len() >= BEAM_WIDTH {
                    break;
                }
                let s_idx = (cand_st.site_idx as usize).min(64);
                // Keep at most 3 diverse labels per site so one cluster never crowds out other routes
                if per_site_cnt[s_idx] >= 3 && !(cand_st.starts_with_locked && locked_kept < 2) {
                    continue;
                }
                // Exact label dominance check: if an already-kept label at the same site has
                // <= elapsed, >= score, same stack/TP flags, and a subset of visited resources,
                // then `cand_st` is strictly dominated -> prune!
                let dominated = kept_beam.iter().any(|k| {
                    k.site_idx == cand_st.site_idx
                        && k.tp_used == cand_st.tp_used
                        && k.stacked_camps_mask == cand_st.stacked_camps_mask
                        && k.starts_with_locked == cand_st.starts_with_locked
                        && k.elapsed <= cand_st.elapsed + 0.5
                        && k.score >= cand_st.score - 0.5
                        && (k.used_camps_this_min & !cand_st.used_camps_this_min) == 0
                        && (k.used_camps_next_min & !cand_st.used_camps_next_min) == 0
                        && (k.used_waves_mask & !cand_st.used_waves_mask) == 0
                });
                if dominated {
                    continue;
                }
                per_site_cnt[s_idx] += 1;
                if cand_st.starts_with_locked {
                    locked_kept += 1;
                }
                kept_beam.push(cand_st);
            }

            // Guarantee at least 1 locked-Step-1 continuation label survives for apples-to-apples MPC
            if locked_step1_key.is_some() && locked_kept == 0 {
                if let Some(&(_, best_l)) = next_beam.iter().find(|(_, s)| s.starts_with_locked) {
                    if kept_beam.len() >= BEAM_WIDTH {
                        kept_beam.pop();
                    }
                    kept_beam.push(best_l);
                }
            }

            std::mem::swap(&mut current_beam, &mut kept_beam);
        }

        // --------------------------------------------------------------------
        // E2. Stage C2 Delta-Centered Terminal Value Scoring (Pos 1 / Pos 2 GBDT vs Heuristic)
        //     - SafeCarry -> Pos 1 GBDT, MidTempo -> Pos 2 GBDT
        //     - OfflaneCore & illusion_multi_hero_ids -> keep heuristic `end_position_potential`
        // --------------------------------------------------------------------
        let mut best_overall: Option<(f32, BeamState)> = None;
        let mut best_locked_score: Option<f32> = None;
        let mut gbdt_infer_us = 0.0f32;

        let active_c2_models = if alpha_c2 > 1e-4 {
            self.value_models
                .filter(|m| {
                    profile.role_style != FarmRoleStyle::OfflaneCore
                        && !m.is_illusion_multi(self_hero.hero_id)
                })
        } else {
            None
        };

        if let Some(models) = active_c2_models {
            let t_gbdt = Instant::now();
            let mut danger_arr = [0.25f32; TacticalZoneId::COUNT];
            for (zi, d) in danger_arr.iter_mut().enumerate() {
                if let Some(zs) = zone_states.get(zi) {
                    *d = zs.danger_score;
                }
            }
            let cache = FarmValueTickCache::build(
                geom,
                &self.lane_samplers,
                ally_side,
                clock_time,
                self_hero,
                profile,
                camp_tracker,
                lane_waves,
                danger_arr,
                tower_alive,
                ally_core_positions,
                self.past60_last_hits(clock_time),
                max_allowed_danger,
            );
            let mut site_v_hat: Vec<Option<f32>> = vec![None; num_sites];
            let mut v_sum = 0.0f32;
            let mut v_cnt = 0u32;
            for s_idx in 0..num_sites {
                let rep = best_term_unlocked[s_idx]
                    .as_ref()
                    .or(best_term_locked[s_idx].as_ref());
                let Some((_, st)) = rep else {
                    continue;
                };
                let end_clock = clock_time + st.elapsed.round() as i32;
                let feats = cache.extract_features(
                    sites_world[s_idx],
                    end_clock,
                    st.used_camps_this_min,
                    st.used_camps_next_min,
                );
                if let Some(v) =
                    models.predict_for_role(profile.role_style, self_hero.hero_id, &feats)
                {
                    site_v_hat[s_idx] = Some(v);
                    v_sum += v;
                    v_cnt += 1;
                }
            }
            let mean_v = if v_cnt > 0 { v_sum / v_cnt as f32 } else { 0.0 };
            for s_idx in 0..num_sites {
                let bonus_for = |st: &BeamState| -> f32 {
                    match site_v_hat[s_idx] {
                        Some(v) => {
                            let delta_v = (v - mean_v).clamp(-300.0, 300.0);
                            let disc = (-(st.elapsed.min(horizon_secs)) / tau).exp();
                            (alpha_c2 * delta_v * disc).clamp(-180.0, 180.0)
                        }
                        None => site_end_pot[s_idx],
                    }
                };
                if let Some((sc, st)) = best_term_unlocked[s_idx] {
                    let tot = sc + bonus_for(&st);
                    if best_overall
                        .as_ref()
                        .map(|(b, _)| tot > *b)
                        .unwrap_or(true)
                    {
                        best_overall = Some((tot, st));
                    }
                }
                if let Some((sc, st)) = best_term_locked[s_idx] {
                    let tot = sc + bonus_for(&st);
                    if best_locked_score.map(|ls| tot > ls).unwrap_or(true) {
                        best_locked_score = Some(tot);
                    }
                }
            }
            gbdt_infer_us = (t_gbdt.elapsed().as_secs_f64() * 1e6) as f32;
        } else {
            for s_idx in 0..num_sites {
                let pot = site_end_pot[s_idx];
                if let Some((sc, st)) = best_term_unlocked[s_idx] {
                    let tot = sc + pot;
                    if best_overall
                        .as_ref()
                        .map(|(b, _)| tot > *b)
                        .unwrap_or(true)
                    {
                        best_overall = Some((tot, st));
                    }
                }
                if let Some((sc, _)) = best_term_locked[s_idx] {
                    let tot = sc + pot;
                    if best_locked_score.map(|ls| tot > ls).unwrap_or(true) {
                        best_locked_score = Some(tot);
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // F. Strict `2 + 1` MPC External Projection (Max 2 Immediate Solid + Max 1 Dashed Anchor)
        // --------------------------------------------------------------------
        let materialize_record = |rec: &StepRecord, idx_1based: u8| -> FarmRouteStep {
            let cand = &candidates[rec.cand_idx as usize];
            let label_zh = if rec.stacked_clear_count >= 2 {
                format!("{}层{}", rec.stacked_clear_count, cand.label_zh)
            } else {
                cand.label_zh.clone()
            };
            FarmRouteStep {
                step_index: idx_1based,
                kind: cand.kind,
                node_key: cand.node_key.clone(),
                label_zh,
                world_pos: cand.world_pos,
                uv: cand.uv,
                zone_id: cand.zone_id,
                eta_secs: rec.start_sec,
                clear_secs: rec.clear_secs,
                is_next_minute: rec.is_next_minute,
                via_twin_gate: rec.via_twin_gate,
                twin_gate_uvs: rec.gate_uvs,
                via_tp: rec.via_tp,
                tp_tower_uv: rec.tp_tower_uv,
                waypoints_uv: Vec::new(),
                expected_gold: rec.expected_gold,
                expected_xp: rec.expected_xp,
                risk_score: rec.risk_score,
                stack_second: if rec.is_stack_action {
                    cand.pull_second
                } else {
                    None
                },
            }
        };

        let (steps, best_score) = if let Some((best_sc, best_st)) = best_overall {
            let full = &best_st.steps[..best_st.step_count as usize];
            let mut out: Vec<FarmRouteStep> = Vec::with_capacity(MAX_ROUTE_STEPS);

            if full.first().is_some_and(|r| r.is_next_minute) {
                // Only next-minute steps are available right now -> emit strictly 1 dashed anchor
                out.push(materialize_record(&full[0], 1));
            } else {
                // 1) Take up to `MAX_IMMEDIATE_STEPS` (2) leading immediate steps before `:00`
                let mut stacked_in_imm = 0u64;
                let mut first_post_imm_idx = 0usize;
                for (i, rec) in full.iter().enumerate() {
                    if rec.is_next_minute {
                        break;
                    }
                    if out.len() < MAX_IMMEDIATE_STEPS {
                        if rec.is_stack_action {
                            if let Some(cidx) = candidates[rec.cand_idx as usize].camp_idx {
                                if cidx < 64 {
                                    stacked_in_imm |= 1u64 << cidx;
                                }
                            }
                        }
                        out.push(materialize_record(rec, (out.len() + 1) as u8));
                        first_post_imm_idx = i + 1;
                    }
                }

                // 2) Attach at most ONE dashed Next-Minute Anchor (`is_next_minute = true`):
                //    prefer closing a stacked camp from the immediate steps, else first post-`:00`
                //    step when within <= 42s of respawn (and outside early laning clutter).
                let rem = &full[first_post_imm_idx..];
                let stack_closure_rec = if stacked_in_imm != 0 {
                    rem.iter().find(|r| {
                        r.is_next_minute
                            && candidates[r.cand_idx as usize]
                                .camp_idx
                                .map(|ci| ci < 64 && (stacked_in_imm & (1u64 << ci)) != 0)
                                .unwrap_or(false)
                    })
                } else {
                    None
                };
                let anchor_rec = stack_closure_rec.or_else(|| {
                    if !early_laning && secs_to_respawn <= 42.0 {
                        let last_imm_pos = out.last().map(|s| s.world_pos).unwrap_or(self_pos);
                        rem.iter().find(|r| {
                            r.is_next_minute
                                && dist2d(last_imm_pos, candidates[r.cand_idx as usize].world_pos)
                                    <= 3600.0
                        })
                    } else {
                        None
                    }
                });
                if let Some(anc) = anchor_rec {
                    out.push(materialize_record(anc, (out.len() + 1) as u8));
                }
            }
            (out, best_sc)
        } else if !candidates.is_empty() {
            // Bounded Step-1 fallback when strict pruning leaves no multi-step path
            let fallback_cap = if in_ally_base {
                7600.0
            } else if evacuating_danger {
                5800.0
            } else {
                MAX_FALLBACK_WALK_RADIUS
            };
            let mut fallback: Option<(f32, FarmRouteStep)> = None;
            for cand in &candidates {
                if cand.tp_estimate.is_some() || cand.is_stack_action {
                    continue;
                }
                if dist2d(self_pos, cand.world_pos) > fallback_cap {
                    continue;
                }
                let travel = self.nav.estimate_travel(self_pos, cand.world_pos, profile);
                let raw_arrive = travel.travel_secs;
                if raw_arrive > cand.latest_sec {
                    continue;
                }
                let wait_secs = (cand.earliest_sec - raw_arrive).max(0.0);
                let start_sec = raw_arrive + wait_secs;
                let finish_sec = start_sec + cand.clear_secs;
                if finish_sec > horizon_secs + 18.0 {
                    continue;
                }
                let path_risk =
                    estimate_path_risk(self_pos, cand.world_pos, travel, geom, &danger_of);
                if path_risk >= max_corridor_danger {
                    continue;
                }
                let p_die = profile.estimate_death_prob(
                    cand.risk_score,
                    path_risk,
                    smoke_risk,
                    travel.travel_secs,
                    cand.clear_secs,
                    cand.is_enemy_territory,
                );
                let sc = (profile.expected_net_gold(cand.expected_gold, cand.expected_xp, p_die, 0.0)
                    - cand.sustain_cost_gold)
                    * (-finish_sec / TIME_DISCOUNT_TAU_SECS).exp();
                if fallback
                    .as_ref()
                    .map(|(best_sc, _)| sc > *best_sc)
                    .unwrap_or(true)
                {
                    fallback = Some((
                        sc,
                        FarmRouteStep {
                            step_index: 1,
                            kind: cand.kind,
                            node_key: cand.node_key.clone(),
                            label_zh: cand.label_zh.clone(),
                            world_pos: cand.world_pos,
                            uv: cand.uv,
                            zone_id: cand.zone_id,
                            eta_secs: start_sec,
                            clear_secs: cand.clear_secs,
                            is_next_minute: cand.is_next_minute,
                            via_twin_gate: travel.via_twin_gate,
                            twin_gate_uvs: travel.gate_uvs,
                            via_tp: false,
                            tp_tower_uv: None,
                            waypoints_uv: Vec::new(),
                            expected_gold: cand.expected_gold,
                            expected_xp: cand.expected_xp,
                            risk_score: cand.risk_score.max(path_risk),
                            stack_second: None,
                        },
                    ));
                }
            }
            match fallback {
                Some((sc, step)) => (vec![step], sc),
                None => (Vec::new(), f32::NEG_INFINITY),
            }
        } else {
            (Vec::new(), f32::NEG_INFINITY)
        };

        let total_expected_gold = steps.iter().map(|s| s.expected_gold).sum::<f32>().round() as u32;
        let total_expected_xp = steps.iter().map(|s| s.expected_xp).sum::<f32>().round() as u32;
        let secs_left_u8 = secs_to_respawn.round().clamp(1.0, 60.0) as u8;
        let summary_short = format_route_summary(secs_left_u8, total_expected_gold, &steps);

        (
            FarmRoutePlan {
                patch: TARGET_DOTA_PATCH.to_string(),
                minute_bucket,
                secs_left_in_minute: secs_left_u8,
                planned_at_clock: clock_time,
                total_expected_gold,
                total_expected_xp,
                steps,
                summary_short,
                replan_reason: replan_reason.to_string(),
                role_style: profile.role_style,
            },
            best_score,
            best_locked_score,
            gbdt_infer_us,
        )
    }

    /// Exports exact legal Step-1 candidate records with identical physical objective terms and
    /// delta-centered C2 GBDT terminal value for Stage C3 Learning-to-Rank calibration.
    #[allow(clippy::too_many_arguments)]
    pub fn export_ltr_candidates(
        &self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        self_hero: &SelfLiveHeroState,
        profile: &HeroFarmProfile,
        camp_tracker: &CampStateTracker,
        lane_waves: &[LaneWaveWindow],
        zone_states: &[ZoneDecisionState],
        smoke_risk: RiskLevel,
        tower_alive: &HashMap<String, bool>,
        ally_core_positions: &[[f32; 2]],
        past60_lh: u32,
    ) -> Vec<LtrCandidateSample> {
        let self_pos = [self_hero.xpos, self_hero.ypos];
        let secs_into_min = (clock_time % 60) as f32;
        let secs_to_respawn = (60.0 - secs_into_min).max(1.0);
        let horizon_secs = PLANNING_HORIZON_SECS;
        let enemy_side = ally_side.opposite();
        let enemy_base = match enemy_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let ally_base = match ally_side {
            Side::Radiant => TacticalZoneId::RadiantBase,
            Side::Dire => TacticalZoneId::DireBase,
        };
        let in_ally_base = dist2d(self_pos, geom.zones[ally_base.index()].center_world) <= 3600.0;
        let max_allowed_danger = match smoke_risk {
            RiskLevel::Critical => 0.44,
            RiskLevel::Danger => 0.50,
            _ => ZONE_RISK_DANGER_MIN,
        };
        let max_corridor_danger = (max_allowed_danger + 0.06).min(ZONE_RISK_CRITICAL_MIN - 0.04);
        let danger_of = |z: TacticalZoneId| -> f32 {
            zone_states
                .get(z.index())
                .map(|s| s.danger_score)
                .unwrap_or(0.25)
        };
        let enemy_side_allowed = |zone_id: TacticalZoneId, pos: [f32; 2], zd: f32| -> bool {
            if zone_id.owner_side() != Some(enemy_side) {
                return true;
            }
            clock_time >= 600
                && smoke_risk == RiskLevel::Safe
                && zd < 0.36
                && dist2d(self_pos, pos) <= 3100.0
        };

        let mut cands: Vec<CandidateNode> = Vec::with_capacity(48);
        // A. Available current-minute camps & stacks
        for (idx, camp) in geom.camps.iter().enumerate() {
            if !camp_tracker.is_available_now(idx) || camp.zone_id == enemy_base {
                continue;
            }
            let zd = danger_of(camp.zone_id);
            if zd >= max_allowed_danger {
                continue;
            }
            let cpos = [camp.world_x, camp.world_y];
            if !enemy_side_allowed(camp.zone_id, cpos, zd) {
                continue;
            }
            let tier = camp.effective_tier(clock_time);
            if tier == CampTier::Ancient && !profile.can_farm_ancients {
                continue;
            }
            let (raw_g, raw_x) = camp.expected_bounty_at(clock_time, camp.avg_creep_count);
            let conf_mult = if camp_tracker.status(idx) == CampStatus::Unknown {
                0.78
            } else {
                1.0
            };
            let stack_cnt = camp_tracker.stack_count(idx);
            let ally_share = if ally_core_positions
                .iter()
                .any(|&ap| dist2d(ap, cpos) <= 950.0)
            {
                0.45
            } else {
                1.0
            };
            let midas_gold = if profile.has_midas && tier == CampTier::Large {
                32.0
            } else {
                0.0
            };
            let gold = raw_g * conf_mult * camp_tracker.stack_bounty_mult(idx) * ally_share + midas_gold;
            let xp = raw_x * conf_mult * camp_tracker.stack_bounty_mult(idx) * ally_share;
            let clear_secs = profile.clear_secs_for_camp(tier) * camp_tracker.stack_clear_mult(idx);
            cands.push(CandidateNode {
                kind: if tier == CampTier::Ancient {
                    FarmStepKind::AncientCamp
                } else {
                    FarmStepKind::NeutralCamp
                },
                node_key: format!("camp:{idx}"),
                label_zh: String::new(),
                world_pos: cpos,
                uv: camp.uv,
                zone_id: camp.zone_id,
                site_idx: 0,
                camp_idx: Some(idx),
                camp_tier: Some(tier),
                existing_stacks: stack_cnt.max(1),
                wave_bit: None,
                wave_lane: None,
                obj_bit: None,
                wave_contact_sec: None,
                wave_under_tower: false,
                earliest_sec: 0.0,
                latest_sec: (secs_to_respawn - 0.5).max(0.5),
                clear_secs,
                expected_gold: gold,
                expected_xp: xp,
                sustain_cost_gold: profile.camp_sustainability_penalty(tier),
                risk_score: zd,
                is_enemy_territory: camp.zone_id.owner_side() == Some(enemy_side),
                is_next_minute: false,
                is_stack_action: false,
                pull_second: Some(camp.pull_second),
                tp_estimate: None,
            });
        }

        // B. Next-minute camps if within 20s of respawn (matches Step-1 eligibility)
        if secs_to_respawn <= 12.0 && clock_time >= 20 {
            let next_clock = (clock_time / 60 + 1) * 60 + 2;
            for (idx, camp) in geom.camps.iter().enumerate() {
                if camp.zone_id == enemy_base {
                    continue;
                }
                let zd = danger_of(camp.zone_id);
                if zd >= max_allowed_danger {
                    continue;
                }
                let cpos = [camp.world_x, camp.world_y];
                if !enemy_side_allowed(camp.zone_id, cpos, zd) || dist2d(self_pos, cpos) > 4200.0 {
                    continue;
                }
                let tier = camp.effective_tier(next_clock);
                if tier == CampTier::Ancient && !profile.can_farm_ancients {
                    continue;
                }
                let (gold, xp) = camp.expected_bounty_at(next_clock, camp.avg_creep_count);
                cands.push(CandidateNode {
                    kind: if tier == CampTier::Ancient {
                        FarmStepKind::AncientCamp
                    } else {
                        FarmStepKind::NeutralCamp
                    },
                    node_key: format!("camp_next:{idx}"),
                    label_zh: String::new(),
                    world_pos: cpos,
                    uv: camp.uv,
                    zone_id: camp.zone_id,
                    site_idx: 0,
                    camp_idx: Some(idx),
                    camp_tier: Some(tier),
                    existing_stacks: 0,
                    wave_bit: None,
                    wave_lane: None,
                    obj_bit: None,
                    wave_contact_sec: None,
                    wave_under_tower: false,
                    earliest_sec: secs_to_respawn + 0.5,
                    latest_sec: horizon_secs - 1.0,
                    clear_secs: profile.clear_secs_for_camp(tier),
                    expected_gold: gold,
                    expected_xp: xp,
                    sustain_cost_gold: profile.camp_sustainability_penalty(tier),
                    risk_score: zd,
                    is_enemy_territory: camp.zone_id.owner_side() == Some(enemy_side),
                    is_next_minute: true,
                    is_stack_action: false,
                    pull_second: None,
                    tp_estimate: None,
                });
            }
        }

        // C. Lane waves (walk + gated TP matching `solve_td_optw_route`'s core-local rule)
        let mut tp_defer: Vec<(&LaneWaveWindow, f32, f32)> = Vec::new();
        for w in lane_waves {
            if w.zone_id == enemy_base {
                continue;
            }
            let zd = danger_of(w.zone_id);
            if zd >= max_allowed_danger {
                continue;
            }
            let is_enemy_terr = w.zone_id.owner_side() == Some(enemy_side);
            if is_enemy_terr && (dist2d(self_pos, w.world_pos) > 3600.0 || zd >= 0.42) {
                continue;
            }
            let ally_contest = ally_core_positions
                .iter()
                .any(|&ap| dist2d(ap, w.world_pos) <= 1650.0);
            let wave_share = if ally_contest { 0.35 } else { 1.0 };
            let tower_def_gold = if w.threatens_ally_tower && !ally_contest {
                20.0
            } else {
                0.0
            };
            let contact_sec = if w.is_upcoming {
                w.earliest_arrive_sec + 2.0
            } else {
                0.0
            };
            cands.push(CandidateNode {
                kind: FarmStepKind::LaneWave,
                node_key: format!("lane:{}:{}", w.lane, w.wave_spawn_clock),
                label_zh: String::new(),
                world_pos: w.world_pos,
                uv: w.uv,
                zone_id: w.zone_id,
                site_idx: 0,
                camp_idx: None,
                camp_tier: None,
                existing_stacks: 0,
                wave_bit: None,
                wave_lane: Some(w.lane),
                obj_bit: None,
                wave_contact_sec: Some(contact_sec),
                wave_under_tower: w.threatens_ally_tower,
                earliest_sec: w.earliest_arrive_sec,
                latest_sec: w.latest_arrive_sec.min(horizon_secs),
                clear_secs: profile.clear_secs_for_lane_wave(),
                expected_gold: w.expected_gold * wave_share + tower_def_gold,
                expected_xp: w.expected_xp * wave_share,
                sustain_cost_gold: profile.low_hp_caution * 14.0,
                risk_score: zd,
                is_enemy_territory: is_enemy_terr,
                is_next_minute: w.earliest_arrive_sec >= secs_to_respawn,
                is_stack_action: false,
                pull_second: None,
                tp_estimate: None,
            });
            if self_hero.tp_ready
                && !ally_contest
                && clock_time >= 360
                && smoke_risk != RiskLevel::Critical
                && zd < 0.36
                && !is_enemy_terr
            {
                tp_defer.push((w, zd, contact_sec));
            }
        }
        let has_core_local_step1 = !in_ally_base
            && cands.iter().any(|c| {
                if c.is_next_minute
                    || c.is_stack_action
                    || c.earliest_sec > 4.5
                    || c.tp_estimate.is_some()
                    || c.sustain_cost_gold >= 90.0
                {
                    return false;
                }
                if dist2d(self_pos, c.world_pos) > CORE_LOCAL_STEP1_RADIUS {
                    return false;
                }
                let tr = self.nav.estimate_travel(self_pos, c.world_pos, profile);
                if tr.via_twin_gate || tr.travel_secs > 6.5 || tr.travel_secs > c.latest_sec {
                    return false;
                }
                let wait = (c.earliest_sec - tr.travel_secs).max(0.0);
                wait <= 4.5 && (tr.travel_secs + wait + c.clear_secs) <= horizon_secs
            });
        for (w, zd, contact_sec) in tp_defer {
            if has_core_local_step1 && !w.threatens_ally_tower {
                continue;
            }
            if let Some(tp_est) = self.nav.estimate_tp_to_point(
                geom,
                ally_side,
                self_pos,
                w.world_pos,
                profile,
                tower_alive,
                self_hero.tp_ready,
            ) {
                cands.push(CandidateNode {
                    kind: FarmStepKind::LaneWave,
                    node_key: format!("lane_tp:{}:{}", w.lane, w.wave_spawn_clock),
                    label_zh: String::new(),
                    world_pos: w.world_pos,
                    uv: w.uv,
                    zone_id: w.zone_id,
                    site_idx: 0,
                    camp_idx: None,
                    camp_tier: None,
                    existing_stacks: 0,
                    wave_bit: None,
                    wave_lane: Some(w.lane),
                    obj_bit: None,
                    wave_contact_sec: Some(contact_sec),
                    wave_under_tower: w.threatens_ally_tower,
                    earliest_sec: w.earliest_arrive_sec,
                    latest_sec: w.latest_arrive_sec.min(horizon_secs),
                    clear_secs: profile.clear_secs_for_lane_wave(),
                    expected_gold: w.expected_gold
                        + if w.threatens_ally_tower { 55.0 } else { 0.0 },
                    expected_xp: w.expected_xp,
                    sustain_cost_gold: profile.low_hp_caution * 14.0,
                    risk_score: zd,
                    is_enemy_territory: false,
                    is_next_minute: w.earliest_arrive_sec >= secs_to_respawn,
                    is_stack_action: false,
                    pull_second: None,
                    tp_estimate: Some(tp_est),
                });
            }
        }

        // D. Timed objectives (runes, lotus, wisdom, bounty)
        self.append_timed_objectives(
            &mut cands,
            self_pos,
            ally_side,
            clock_time,
            secs_to_respawn,
            horizon_secs,
            enemy_base,
            max_allowed_danger,
            profile,
            &danger_of,
        );

        // Prepare C2 zero-skew feature cache (if single-body SafeCarry/MidTempo)
        let mut danger_arr = [0.25f32; TacticalZoneId::COUNT];
        for (zi, d) in danger_arr.iter_mut().enumerate() {
            if let Some(zs) = zone_states.get(zi) {
                *d = zs.danger_score;
            }
        }
        let cache = FarmValueTickCache::build(
            geom,
            &self.lane_samplers,
            ally_side,
            clock_time,
            self_hero,
            profile,
            camp_tracker,
            lane_waves,
            danger_arr,
            tower_alive,
            ally_core_positions,
            past60_lh,
            max_allowed_danger,
        );
        let models = self.value_models;

        let mut out: Vec<LtrCandidateSample> = Vec::with_capacity(cands.len());
        let mut v_sum = 0.0f32;
        let mut v_cnt = 0u32;

        for cand in &cands {
            let (travel_secs, via_twin_gate, via_tp, tp_opp_cost, path_risk) =
                if let Some(tp) = cand.tp_estimate {
                    let post_tr = self
                        .nav
                        .estimate_travel(tp.tower_world, cand.world_pos, profile);
                    let pr = estimate_path_risk(tp.tower_world, cand.world_pos, post_tr, geom, &danger_of);
                    (tp.total_secs, false, true, tp.opportunity_cost_gold, pr)
                } else {
                    let d = dist2d(self_pos, cand.world_pos);
                    if d > if in_ally_base { 7600.0 } else { 4200.0 } {
                        continue;
                    }
                    let tr = self.nav.estimate_travel(self_pos, cand.world_pos, profile);
                    if !tr.via_twin_gate && tr.travel_secs > if in_ally_base { 26.0 } else { 15.0 } {
                        continue;
                    }
                    let pr = estimate_path_risk(self_pos, cand.world_pos, tr, geom, &danger_of);
                    (tr.travel_secs, tr.via_twin_gate, false, 0.0, pr)
                };
            if path_risk >= max_corridor_danger || travel_secs > cand.latest_sec {
                continue;
            }
            let wait_secs = (cand.earliest_sec - travel_secs).max(0.0);
            if wait_secs > 10.0 {
                continue;
            }
            let start_sec = travel_secs + wait_secs;
            let mut step_gold = cand.expected_gold;
            let mut step_xp = cand.expected_xp;
            if let Some(contact_t) = cand.wave_contact_sec {
                let decay_secs = (start_sec - contact_t).max(0.0);
                let grace = if cand.wave_under_tower { 2.0 } else { 4.5 };
                let eff_decay = (decay_secs - grace).max(0.0);
                if eff_decay > 0.0 {
                    let decay_rate = if cand.wave_under_tower { 0.062 } else { 0.034 };
                    let min_frac = if cand.wave_under_tower { 0.18 } else { 0.25 };
                    let surv = (1.0 - decay_rate * eff_decay).clamp(min_frac, 1.0);
                    step_gold *= surv;
                    step_xp *= surv;
                }
            }
            let end_elapsed = start_sec + cand.clear_secs;
            let horizon_credit = if end_elapsed <= horizon_secs || in_ally_base {
                1.0
            } else {
                ((horizon_secs - start_sec) / cand.clear_secs.max(0.5)).clamp(0.15, 1.0)
            };
            let p_die = profile
                .estimate_death_prob(
                    cand.risk_score,
                    path_risk,
                    smoke_risk,
                    travel_secs,
                    cand.clear_secs,
                    cand.is_enemy_territory,
                )
                .clamp(0.0, 0.95);
            let gold_h = step_gold * horizon_credit;
            let xp_h = step_xp * horizon_credit;
            let base_gross_surv = (1.0 - p_die) * (gold_h + profile.xp_gold_weight * xp_h);
            let death_cost_p = p_die * profile.death_cost_gold();
            let tp_and_sustain_cost = tp_opp_cost + cand.sustain_cost_gold * horizon_credit;
            let is_lane_wave = cand.kind == FarmStepKind::LaneWave;
            let is_camp = matches!(cand.kind, FarmStepKind::NeutralCamp | FarmStepKind::AncientCamp);
            let is_rune = cand.kind == FarmStepKind::Objective && cand.node_key.starts_with("obj:rune:");
            let used_c = if !cand.is_next_minute {
                cand.camp_idx
                    .filter(|&ci| ci < 64)
                    .map(|ci| 1u64 << ci)
                    .unwrap_or(0)
            } else {
                0
            };
            let used_cn = if cand.is_next_minute {
                cand.camp_idx
                    .filter(|&ci| ci < 64)
                    .map(|ci| 1u64 << ci)
                    .unwrap_or(0)
            } else {
                0
            };
            let end_clock = clock_time + end_elapsed.round() as i32;
            let feats = cache.extract_features(cand.world_pos, end_clock, used_c, used_cn);
            let v_raw = models
                .and_then(|m| m.predict_for_role(profile.role_style, self_hero.hero_id, &feats))
                .unwrap_or(0.0);
            if models.is_some()
                && profile.role_style != FarmRoleStyle::OfflaneCore
                && !models.unwrap().is_illusion_multi(self_hero.hero_id)
            {
                v_sum += v_raw;
                v_cnt += 1;
            }
            let heur_pot = end_position_potential(
                cand.world_pos,
                geom,
                ally_side,
                &danger_of,
                max_allowed_danger,
            );
            out.push(LtrCandidateSample {
                node_key: cand.node_key.clone(),
                kind: cand.kind,
                zone_idx: cand.zone_id.index() as u8,
                world_pos: cand.world_pos,
                camp_idx: cand.camp_idx,
                wave_lane: cand.wave_lane,
                base_gross_surv,
                death_cost_p,
                tp_and_sustain_cost,
                lane_term: if is_lane_wave { (1.0 - p_die) * horizon_credit } else { 0.0 },
                camp_term: if is_camp { (1.0 - p_die) * gold_h } else { 0.0 },
                rune_term: if is_rune { (1.0 - p_die) * gold_h } else { 0.0 },
                v_delta_c2: 0.0,
                v_raw_c2: v_raw,
                heur_end_pot: heur_pot,
                t_mid_secs: (start_sec + 0.5 * cand.clear_secs).min(horizon_secs),
                end_elapsed_secs: end_elapsed.min(horizon_secs),
                travel_secs,
                wait_secs,
                clear_secs: cand.clear_secs,
                p_die,
                risk_score: cand.risk_score.max(path_risk),
                is_lane_wave,
                is_tower_threat: cand.wave_under_tower,
                is_camp,
                is_ancient: cand.camp_tier == Some(CampTier::Ancient),
                is_stack: cand.is_stack_action,
                is_rune,
                is_obj: cand.kind == FarmStepKind::Objective,
                via_tp,
                via_twin_gate,
                is_next_minute: cand.is_next_minute,
                is_enemy_territory: cand.is_enemy_territory,
            });
        }

        if v_cnt > 0 {
            let mean_v = v_sum / v_cnt as f32;
            for item in &mut out {
                item.v_delta_c2 = (item.v_raw_c2 - mean_v).clamp(-300.0, 300.0);
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn append_timed_objectives<F>(
        &self,
        candidates: &mut Vec<CandidateNode>,
        self_pos: [f32; 2],
        ally_side: Side,
        clock_time: i32,
        secs_to_respawn: f32,
        horizon_secs: f32,
        enemy_base: TacticalZoneId,
        max_allowed_danger: f32,
        profile: &HeroFarmProfile,
        danger_of: &F,
    ) where
        F: Fn(TacticalZoneId) -> f32,
    {
        let enemy_side = ally_side.opposite();
        let mut next_obj_bit = 0u8;
        let mut alloc_obj_bit = || -> Option<u8> {
            if next_obj_bit < 32 {
                let b = next_obj_bit;
                next_obj_bit += 1;
                Some(b)
            } else {
                None
            }
        };

        // Recommend timed objectives reachable within the 65s horizon on non-enemy half
        let obj_nearby_safe = |obj: &crate::map_data::ObjectiveAnchor| -> Option<f32> {
            if obj.zone_id == enemy_base || obj.zone_id.owner_side() == Some(enemy_side) {
                return None;
            }
            if dist2d(self_pos, [obj.world_x, obj.world_y]) > 4400.0 {
                return None;
            }
            let zd = danger_of(obj.zone_id);
            if zd >= max_allowed_danger {
                return None;
            }
            Some(zd)
        };

        // Mid-river Water Runes (2:00 / 4:00) and Power Runes (6:00+ every 2:00)
        // Priced directly in regen/tempo gold-equivalent (clarity/salve/bottle refill value).
        let is_water_window =
            (85..=135).contains(&clock_time) || (205..=255).contains(&clock_time);
        let power_rem = (120 - (clock_time % 120)) % 120;
        let power_just_spawned = clock_time >= 360 && (clock_time % 120) <= 16;
        let is_power_window =
            clock_time >= 320 && (power_just_spawned || (power_rem as f32) <= 42.0);
        if (is_water_window || is_power_window)
            && (profile.role_style == FarmRoleStyle::MidTempo || profile.mana_caution >= 0.35)
        {
            let earliest = if is_water_window {
                let target = if clock_time <= 135 { 120 } else { 240 };
                (target - clock_time).max(0) as f32
            } else if power_just_spawned {
                0.0
            } else {
                power_rem as f32
            };
            let spell_val = if profile.is_spell_farmer { 18.0 } else { 0.0 };
            let (lbl, gold_equiv) = if is_water_window {
                (
                    "圣水符",
                    85.0 + spell_val + profile.mana_caution * 75.0 + profile.low_hp_caution * 45.0,
                )
            } else {
                let tempo_g = if clock_time <= 1080 { 155.0 } else { 125.0 };
                ("神符", tempo_g + spell_val + profile.mana_caution * 55.0)
            };
            if let Some((i, obj, zd)) = self
                .nav
                .power_runes
                .iter()
                .enumerate()
                .filter_map(|(i, obj)| {
                    let zd = obj_nearby_safe(obj)?;
                    if zd >= 0.50 {
                        return None;
                    }
                    Some((i, obj, zd, dist2d(self_pos, [obj.world_x, obj.world_y])))
                })
                .min_by(|a, b| a.3.total_cmp(&b.3))
                .map(|(i, obj, zd, _)| (i, obj, zd))
            {
                candidates.push(CandidateNode {
                    kind: FarmStepKind::Objective,
                    node_key: format!("obj:rune:{i}:{}", clock_time / 120),
                    label_zh: lbl.to_string(),
                    world_pos: [obj.world_x, obj.world_y],
                    uv: obj.uv,
                    zone_id: obj.zone_id,
                    site_idx: 0,
                    camp_idx: None,
                    camp_tier: None,
                    existing_stacks: 0,
                    wave_bit: None,
                    wave_lane: None,
                    obj_bit: alloc_obj_bit(),
                    wave_contact_sec: None,
                    wave_under_tower: false,
                    earliest_sec: earliest,
                    latest_sec: (earliest + 18.0).min(horizon_secs),
                    clear_secs: 1.5,
                    expected_gold: gold_equiv,
                    expected_xp: 20.0,
                    sustain_cost_gold: 0.0,
                    risk_score: zd,
                    is_enemy_territory: false,
                    is_next_minute: earliest >= secs_to_respawn,
                    is_stack_action: false,
                    pull_second: None,
                    tp_estimate: None,
                });
            }
        }

        // Lotus Pools (every 3:00 -> 180s)
        if clock_time >= 140 {
            let rem = (180 - (clock_time % 180)) % 180;
            let just_spawned = (clock_time % 180) <= 15;
            if just_spawned || (rem as f32) <= 40.0 {
                let earliest = if just_spawned { 0.0 } else { rem as f32 };
                for (i, obj) in self.nav.lotus_pools.iter().enumerate() {
                    let Some(zd) = obj_nearby_safe(obj) else {
                        continue;
                    };
                    candidates.push(CandidateNode {
                        kind: FarmStepKind::Objective,
                        node_key: format!("obj:lotus:{i}"),
                        label_zh: "莲花池".to_string(),
                        world_pos: [obj.world_x, obj.world_y],
                        uv: obj.uv,
                        zone_id: obj.zone_id,
                        site_idx: 0,
                        camp_idx: None,
                        camp_tier: None,
                        existing_stacks: 0,
                        wave_bit: None,
                        wave_lane: None,
                        obj_bit: alloc_obj_bit(),
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: earliest,
                        latest_sec: (earliest + 18.0).min(horizon_secs),
                        clear_secs: 2.0,
                        expected_gold: 90.0
                            + profile.mana_caution * 35.0
                            + profile.low_hp_caution * 30.0,
                        expected_xp: 30.0,
                        sustain_cost_gold: 0.0,
                        risk_score: zd,
                        is_enemy_territory: false,
                        is_next_minute: earliest >= secs_to_respawn,
                        is_stack_action: false,
                        pull_second: None,
                        tp_estimate: None,
                    });
                }
            }
        }

        // Wisdom Shrines (every 7:00 -> 420s)
        if clock_time >= 380 {
            let rem = (420 - (clock_time % 420)) % 420;
            let just_spawned = (clock_time % 420) <= 20;
            if just_spawned || (rem as f32) <= 42.0 {
                let earliest = if just_spawned { 0.0 } else { rem as f32 };
                for (i, obj) in self.nav.wisdom_shrines.iter().enumerate() {
                    let Some(zd) = obj_nearby_safe(obj) else {
                        continue;
                    };
                    candidates.push(CandidateNode {
                        kind: FarmStepKind::Objective,
                        node_key: format!("obj:wisdom:{i}"),
                        label_zh: "经验神龛".to_string(),
                        world_pos: [obj.world_x, obj.world_y],
                        uv: obj.uv,
                        zone_id: obj.zone_id,
                        site_idx: 0,
                        camp_idx: None,
                        camp_tier: None,
                        existing_stacks: 0,
                        wave_bit: None,
                        wave_lane: None,
                        obj_bit: alloc_obj_bit(),
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: earliest,
                        latest_sec: (earliest + 20.0).min(horizon_secs),
                        clear_secs: 3.5,
                        expected_gold: 50.0,
                        expected_xp: 380.0,
                        sustain_cost_gold: 0.0,
                        risk_score: zd,
                        is_enemy_territory: false,
                        is_next_minute: earliest >= secs_to_respawn,
                        is_stack_action: false,
                        pull_second: None,
                        tp_estimate: None,
                    });
                }
            }
        }

        // Bounty Runes (every 4:00 -> 240s): marginal personal gold value (~40 + 4.5*min, capped at 115g)
        if clock_time >= 200 {
            let rem = (240 - (clock_time % 240)) % 240;
            let just_spawned = (clock_time % 240) <= 12;
            if just_spawned || (rem as f32) <= 32.0 {
                let earliest = if just_spawned { 0.0 } else { rem as f32 };
                let bounty_gold = (45.0 + 4.5 * (clock_time / 60) as f32).min(115.0);
                for (i, obj) in self.nav.bounty_runes.iter().enumerate() {
                    let Some(zd) = obj_nearby_safe(obj) else {
                        continue;
                    };
                    candidates.push(CandidateNode {
                        kind: FarmStepKind::Objective,
                        node_key: format!("obj:bounty:{i}"),
                        label_zh: "赏金符".to_string(),
                        world_pos: [obj.world_x, obj.world_y],
                        uv: obj.uv,
                        zone_id: obj.zone_id,
                        site_idx: 0,
                        camp_idx: None,
                        camp_tier: None,
                        existing_stacks: 0,
                        wave_bit: None,
                        wave_lane: None,
                        obj_bit: alloc_obj_bit(),
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: earliest,
                        latest_sec: (earliest + 18.0).min(horizon_secs),
                        clear_secs: 1.5,
                        expected_gold: bounty_gold,
                        expected_xp: 0.0,
                        sustain_cost_gold: 0.0,
                        risk_score: zd,
                        is_enemy_territory: false,
                        is_next_minute: earliest >= secs_to_respawn,
                        is_stack_action: false,
                        pull_second: None,
                        tp_estimate: None,
                    });
                }
            }
        }
    }
}

/// Estimates the danger exposed while travelling between two route nodes.
///
/// Zone danger is evaluated at the destination by the candidate filter, but a long
/// rotation can cross several zones before reaching it. This sampler is deliberately
/// conservative and geometry-only. It does not pretend to know the exact pathfinding
/// spline, while still catching a route that cuts through a high-risk river or enemy
/// corridor. Twin Gate travel is split into its walkable entry and exit legs, so the
/// channel itself is not incorrectly treated as a walk across the river.
fn estimate_path_risk<F>(
    from: [f32; 2],
    to: [f32; 2],
    travel: crate::farm_graph::TravelEstimate,
    geom: &MapGeometry742a,
    danger_of: &F,
) -> f32
where
    F: Fn(TacticalZoneId) -> f32,
{
    // When real `7.42a` GridNav provided the actual walking corridor zone bitmask (e.g. a detour
    // around cliffs/trees), evaluate danger across the traversed zones instead of cutting across
    // impassable terrain on a straight line. Always exclude `start_zone` when leaving it so
    // escaping a dangerous zone into a safe camp is never penalized.
    if !travel.via_twin_gate {
        if let Some(mask) = travel.corridor_zone_mask {
            let start_zone = geom.locate_zone(from[0], from[1]);
            let end_zone = geom.locate_zone(to[0], to[1]);
            let end_bit = 1u32 << end_zone.index();
            let mut eff_mask = mask | end_bit;
            if start_zone != end_zone {
                eff_mask &= !(1u32 << start_zone.index());
            }
            if eff_mask != 0 {
                let mut sum_risk = 0.0f32;
                let mut max_risk = 0.0f32;
                let mut cnt = 0.0f32;
                for zid in TacticalZoneId::ALL {
                    if (eff_mask & (1u32 << zid.index())) != 0 {
                        let r = danger_of(zid);
                        sum_risk += r;
                        max_risk = max_risk.max(r);
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    let mean_risk = sum_risk / cnt;
                    return (0.65 * mean_risk + 0.35 * max_risk).clamp(0.0, 1.0);
                }
            }
        }
    }

    let mut segments = Vec::with_capacity(2);
    if let Some((entry_uv, exit_uv)) = travel.gate_uvs {
        segments.push((from, geom.overview.uv_to_world(entry_uv[0], entry_uv[1])));
        // Twin Gate channeling teleports between the two extracted anchors. Do not
        // sample the straight line between them as a walkable path through the map.
        segments.push((geom.overview.uv_to_world(exit_uv[0], exit_uv[1]), to));
    } else {
        segments.push((from, to));
    }

    let mut weighted_risk = 0.0f32;
    let mut weighted_length = 0.0f32;
    let mut max_risk = 0.0f32;
    for (segment_from, segment_to) in segments {
        let length = dist2d(segment_from, segment_to);
        if length <= 1e-3 {
            continue;
        }
        let samples = ((length / 650.0).ceil() as usize).clamp(1, 16);
        let step_len = length / samples as f32;
        // Sample `1..=samples` (excluding the starting position `t=0`) so escaping OUT of a
        // dangerous zone into a safe camp is not penalized by the zone the hero is already leaving.
        for sample in 1..=samples {
            let t = sample as f32 / samples as f32;
            let point = [
                segment_from[0] + (segment_to[0] - segment_from[0]) * t,
                segment_from[1] + (segment_to[1] - segment_from[1]) * t,
            ];
            let zone = geom.locate_zone(point[0], point[1]);
            let risk = danger_of(zone);
            max_risk = max_risk.max(risk);
            weighted_risk += risk * step_len;
            weighted_length += step_len;
        }
    }
    let mean_risk = if weighted_length > 1e-3 {
        weighted_risk / weighted_length
    } else {
        danger_of(geom.locate_zone(to[0], to[1]))
    };
    // The max term catches a short but lethal choke point without allowing one noisy
    // sample to dominate the whole route.
    (0.65 * mean_risk + 0.35 * max_risk).clamp(0.0, 1.0)
}

/// Modest tie-breaker favoring ending the minute close to a safe, camp-dense home hub.
fn end_position_potential<F>(
    end_pos: [f32; 2],
    geom: &MapGeometry742a,
    ally_side: Side,
    danger_of: &F,
    max_allowed_danger: f32,
) -> f32
where
    F: Fn(TacticalZoneId) -> f32,
{
    let mut pot = 0.0f32;
    for camp in &geom.camps {
        if camp.zone_id.owner_side() != Some(ally_side) {
            continue;
        }
        let zd = danger_of(camp.zone_id);
        if zd >= max_allowed_danger {
            continue;
        }
        let d = dist2d(end_pos, [camp.world_x, camp.world_y]);
        if d <= 2400.0 {
            let prox = 1.0 - (d / 2400.0);
            let tier_w = match camp.base_tier {
                CampTier::Ancient => 10.0,
                CampTier::Large => 6.0,
                CampTier::Medium => 4.5,
                CampTier::Small => 3.0,
            };
            pot += prox * tier_w * (1.0 - zd);
        }
    }
    pot.min(18.0)
}

fn parse_camp_key_idx(key: &str) -> Option<usize> {
    key.strip_prefix("camp:")
        .or_else(|| key.strip_prefix("camp_next:"))
        .or_else(|| key.strip_prefix("camp_tp:"))
        .or_else(|| key.strip_prefix("stack:"))
        .and_then(|s| s.parse::<usize>().ok())
}

fn is_step_completed(
    step: &FarmRouteStep,
    self_pos: [f32; 2],
    camp_tracker: &CampStateTracker,
    lane_waves: &[LaneWaveWindow],
    clock_time: i32,
) -> bool {
    if step.kind == FarmStepKind::StackCamp {
        let sec_of_min = (clock_time.rem_euclid(60)) as u8;
        if let Some(cidx) = parse_camp_key_idx(&step.node_key) {
            if camp_tracker.status(cidx) == CampStatus::Cleared {
                return true;
            }
        }
        if sec_of_min < 35 {
            return true;
        }
        if let Some(pull_s) = step.stack_second {
            if sec_of_min >= pull_s.saturating_add(3) {
                return true;
            }
        }
        return false;
    }
    if !step.is_next_minute {
        if let Some(cidx) = parse_camp_key_idx(&step.node_key) {
            return camp_tracker.status(cidx) == CampStatus::Cleared;
        }
    }
    if let Some(lane_suffix) = step
        .node_key
        .strip_prefix("lane:")
        .or_else(|| step.node_key.strip_prefix("lane_tp:"))
        .or_else(|| step.node_key.strip_prefix("lane_int:"))
    {
        let still_exists = lane_waves
            .iter()
            .any(|w| format!("{}:{}", w.lane, w.wave_spawn_clock) == lane_suffix);
        if !still_exists {
            return true;
        }
        if dist2d(self_pos, step.world_pos) < 520.0 && step.eta_secs <= 1.0 {
            return false;
        }
    }
    if step.node_key.starts_with("obj:") {
        if dist2d(self_pos, step.world_pos) < 320.0 {
            return true;
        }
        if step.node_key.starts_with("obj:lotus:")
            && (clock_time % 180) > 22
            && (clock_time % 180) < 150
        {
            return true;
        }
    }
    false
}

fn format_route_summary(secs_left: u8, total_gold: u32, steps: &[FarmRouteStep]) -> String {
    if steps.is_empty() {
        return format!("剩{secs_left}s · 暂避风头/等下波刷新");
    }
    let imm: Vec<&str> = steps
        .iter()
        .filter(|s| !s.is_next_minute)
        .take(MAX_IMMEDIATE_STEPS)
        .map(|s| s.label_zh.as_str())
        .collect();
    let anchor = steps
        .iter()
        .find(|s| s.is_next_minute)
        .map(|s| s.label_zh.as_str());
    let chain = match (imm.is_empty(), anchor) {
        (false, Some(anc)) => format!("{} ⇢ {anc}", imm.join("→")),
        (false, None) => imm.join("→"),
        (true, Some(anc)) => format!("⇢ {anc}"),
        (true, None) => String::new(),
    };
    format!("剩{secs_left}s +{total_gold}g · {chain}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map_data::{
        CampOrigin, MapOverviewBounds, NeutralCampAnchor, ObjectiveAnchor, TacticalZone,
        MAP_GEOMETRY_SCHEMA_VERSION,
    };
    use std::collections::{HashMap, VecDeque};

    fn load_local_cached_742a_geom() -> MapGeometry742a {
        let local_app = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA env");
        let path = std::path::PathBuf::from(local_app)
            .join("dota2rosh")
            .join("dota2-rosh-assistant")
            .join("data")
            .join("cache")
            .join("map_geometry_7.42a.json");
        MapGeometry742a::load_from_file(&path).expect("load cached real 7.42a map")
    }

    fn build_planner_test_geom() -> MapGeometry742a {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -9472.0,
            pos_y: 9472.0,
            scale: 18.5,
            overview_res: 1024.0,
        };
        let zones: Vec<TacticalZone> = TacticalZoneId::ALL
            .iter()
            .map(|&id| TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: [0.0, 0.0],
                center_uv: [0.5, 0.5],
                radius_world: 1800.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges: Vec::new(),
            })
            .collect();
        let camps = vec![
            NeutralCampAnchor {
                entity_name: "rad_main_large".to_string(),
                world_x: -1450.0,
                world_y: -3350.0,
                uv: overview.world_to_uv(-1450.0, -3350.0),
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantMainJungle,
                base_expected_gold: 95.0,
                base_expected_xp: 150.0,
                avg_creep_count: 2.3,
                pull_second: 54,
            },
            NeutralCampAnchor {
                entity_name: "rad_main_med".to_string(),
                world_x: 186.0,
                world_y: -5197.0,
                uv: overview.world_to_uv(186.0, -5197.0),
                base_tier: CampTier::Medium,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantMainJungle,
                base_expected_gold: 74.0,
                base_expected_xp: 125.0,
                avg_creep_count: 2.7,
                pull_second: 53,
            },
            NeutralCampAnchor {
                entity_name: "rad_tri_anc".to_string(),
                world_x: -5024.0,
                world_y: -96.0,
                uv: overview.world_to_uv(-5024.0, -96.0),
                base_tier: CampTier::Ancient,
                origin: CampOrigin::Ancient,
                zone_id: TacticalZoneId::RadiantTriangle,
                base_expected_gold: 165.0,
                base_expected_xp: 314.0,
                avg_creep_count: 3.0,
                pull_second: 53,
            },
            NeutralCampAnchor {
                entity_name: "dire_danger_large".to_string(),
                world_x: 1064.0,
                world_y: 2580.0,
                uv: overview.world_to_uv(1064.0, 2580.0),
                base_tier: CampTier::Large,
                origin: CampOrigin::DireHome,
                zone_id: TacticalZoneId::DireMainJungle,
                base_expected_gold: 110.0,
                base_expected_xp: 170.0,
                avg_creep_count: 2.7,
                pull_second: 53,
            },
        ];
        let objectives = vec![
            ObjectiveAnchor {
                kind: "twin_gate".to_string(),
                entity_name: "npc_dota_portal1".to_string(),
                world_x: -2828.6,
                world_y: 8462.5,
                uv: overview.world_to_uv(-2828.6, 8462.5),
                zone_id: TacticalZoneId::DireSafeOuter,
            },
            ObjectiveAnchor {
                kind: "twin_gate".to_string(),
                entity_name: "npc_dota_portal2".to_string(),
                world_x: 2802.0,
                world_y: -8448.8,
                uv: overview.world_to_uv(2802.0, -8448.8),
                zone_id: TacticalZoneId::RadiantSafeOuter,
            },
        ];
        MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers: Vec::new(),
            camps,
            objectives,
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::from([(1, 310.0)]),
            grid_nav: None,
        }
    }

    fn zone_states_with_danger(danger_map: &[(TacticalZoneId, f32)]) -> Vec<ZoneDecisionState> {
        TacticalZoneId::ALL
            .iter()
            .map(|&id| {
                let d = danger_map
                    .iter()
                    .find(|(z, _)| *z == id)
                    .map(|(_, v)| *v)
                    .unwrap_or(0.15);
                ZoneDecisionState {
                    zone_id: id,
                    zh_name: id.zh_name().to_string(),
                    center_uv: [0.5, 0.5],
                    radius_uv: 0.08,
                    danger_score: d,
                    farm_yield_score: 0.6,
                    farm_rec_score: 0.6,
                    risk_level: if d >= crate::tactical_engine::ZONE_RISK_CRITICAL_MIN {
                        RiskLevel::Critical
                    } else if d >= ZONE_RISK_DANGER_MIN {
                        RiskLevel::Danger
                    } else {
                        RiskLevel::Safe
                    },
                    expected_enemies: 0.0,
                    top_threat_hero: None,
                    has_ally_tower: true,
                    has_ally_vision: true,
                    reason_short: String::new(),
                    threat_source: crate::tactical_engine::ZoneThreatSource::None,
                    anchor_uv: None,
                    map_tag_short: String::new(),
                    barrier_vision: 0.0,
                    ally_backup_count: 0,
                }
            })
            .collect()
    }

    #[test]
    fn beam_planner_routes_lane_and_safe_camps_while_avoiding_danger_zones() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 905);
        let self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1000.0,
            ypos: -4200.0,
            health_percent: 95,
            inventory_slugs: vec!["power_treads".to_string(), "bfury".to_string()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let bot_wave = LaneWaveWindow {
            lane: 2,
            wave_spawn_clock: 900,
            world_pos: [600.0, -6100.0],
            uv: geom.overview.world_to_uv(600.0, -6100.0),
            zone_id: TacticalZoneId::RadiantMainJungle,
            earliest_arrive_sec: 0.0,
            latest_arrive_sec: 22.0,
            is_upcoming: false,
            is_flagbearer: true,
            threatens_ally_tower: false,
            marching_cur_progress: None,
            marching_stop_progress: None,
            expected_gold: 215.0,
            expected_xp: 297.0,
        };
        let zstates = zone_states_with_danger(&[(TacticalZoneId::DireMainJungle, 0.82)]);

        let plan = planner
            .update(
                &geom,
                Side::Radiant,
                905,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[bot_wave],
                &zstates,
                RiskLevel::Safe,
            )
            .expect("route plan");

        assert_eq!(plan.patch, TARGET_DOTA_PATCH);
        assert!(plan.steps.len() >= 2, "expected multi-step farming chain");
        assert!(
            plan.steps.iter().any(|s| s.kind == FarmStepKind::LaneWave),
            "expected high-value bot lane wave in route"
        );
        assert!(
            !plan
                .steps
                .iter()
                .any(|s| s.zone_id == TacticalZoneId::DireMainJungle),
            "must never route into 0.82 danger zone"
        );
        assert!(
            !plan
                .steps
                .iter()
                .any(|s| s.zone_id == TacticalZoneId::RadiantTriangle),
            "must not jump 5700u across map to Triangle when local wave and camps are right here"
        );
        assert!(
            plan.total_expected_gold >= 240,
            "expected >= 240g local chain (after realistic wave clash decay), got {}g",
            plan.total_expected_gold
        );

        // Next tick with normal movement keeps plan locked without replanning
        let locked = planner
            .update(
                &geom,
                Side::Radiant,
                907,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
            )
            .expect("locked plan");
        assert_eq!(locked.planned_at_clock, 905);
    }

    #[test]
    fn planner_reroutes_immediately_when_planned_zone_becomes_critical() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 905);
        let self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1400.0,
            ypos: -3400.0,
            health_percent: 95,
            inventory_slugs: vec!["power_treads".to_string(), "bfury".to_string()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let safe_z = zone_states_with_danger(&[]);

        let initial = planner
            .update(
                &geom,
                Side::Radiant,
                905,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe_z,
                RiskLevel::Safe,
            )
            .expect("initial");
        assert!(initial
            .steps
            .iter()
            .any(|s| s.zone_id == TacticalZoneId::RadiantMainJungle));

        // Sudden gank in RadiantMainJungle -> replan away to RadiantTriangle!
        let danger_z = zone_states_with_danger(&[
            (TacticalZoneId::RadiantMainJungle, 0.85),
            (TacticalZoneId::DireMainJungle, 0.85),
        ]);
        let rerouted = planner
            .update(
                &geom,
                Side::Radiant,
                908,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &danger_z,
                RiskLevel::Critical,
            )
            .expect("rerouted");
        assert_eq!(rerouted.replan_reason, "避险改道");
        assert!(
            !rerouted
                .steps
                .iter()
                .any(|s| s.zone_id == TacticalZoneId::RadiantMainJungle),
            "rerouted plan must vacate critical danger zone"
        );
    }

    #[test]
    fn keeps_last_actionable_route_when_strict_risk_filter_has_no_candidate() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 905);
        let self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1400.0,
            ypos: -3400.0,
            health_percent: 95,
            inventory_slugs: vec!["power_treads".to_string(), "bfury".to_string()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let safe = zone_states_with_danger(&[]);
        let initial = planner
            .update(
                &geom,
                Side::Radiant,
                905,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe,
                RiskLevel::Safe,
            )
            .expect("initial route");
        assert!(!initial.steps.is_empty());

        // Every zone is now above the strict destination threshold, so a fresh beam
        // search has no safe candidate. The HUD must keep the previous route visible
        // with an explicit stale-risk marker instead of dropping the route completely.
        let critical = zone_states_with_danger(
            &TacticalZoneId::ALL
                .iter()
                .map(|&zone| (zone, 0.90))
                .collect::<Vec<_>>(),
        );
        let retained = planner
            .update(
                &geom,
                Side::Radiant,
                908,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &critical,
                RiskLevel::Critical,
            )
            .expect("route should remain visible during transient no-candidate window");
        assert!(!retained.steps.is_empty());
        assert!(retained.summary_short.contains("暂沿旧线"));
        assert!(retained.replan_reason.contains("暂无安全新路线"));
    }

    #[test]
    fn planner_replans_when_player_walks_away_from_locked_step1() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 905);
        let mut self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1400.0,
            ypos: -3400.0,
            health_percent: 95,
            inventory_slugs: vec!["power_treads".to_string(), "bfury".to_string()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let safe_z = zone_states_with_danger(&[]);

        let initial = planner
            .update(
                &geom,
                Side::Radiant,
                905,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe_z,
                RiskLevel::Safe,
            )
            .expect("initial");
        assert_eq!(initial.steps[0].zone_id, TacticalZoneId::RadiantMainJungle);

        // Player walks steadily toward Radiant Triangle (-5024, -96) instead of main jungle
        for (i, (nx, ny)) in [
            (-2400.0, -2400.0),
            (-3200.0, -1600.0),
            (-4000.0, -800.0),
            (-4600.0, -300.0),
        ]
        .into_iter()
        .enumerate()
        {
            self_hero.xpos = nx;
            self_hero.ypos = ny;
            let _ = planner.update(
                &geom,
                Side::Radiant,
                907 + i as i32 * 2,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe_z,
                RiskLevel::Safe,
            );
        }
        let replanned = planner
            .update(
                &geom,
                Side::Radiant,
                915,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe_z,
                RiskLevel::Safe,
            )
            .expect("replanned");
        assert_eq!(
            replanned.steps[0].zone_id,
            TacticalZoneId::RadiantTriangle,
            "walking to Triangle must trigger off-route replan onto Triangle ancient"
        );
    }

    #[test]
    fn path_risk_catches_a_dangerous_corridor_between_safe_nodes() {
        let mut geom = build_planner_test_geom();
        for zone in &mut geom.zones {
            zone.center_world = [100_000.0, 100_000.0];
        }
        geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world = [-1_000.0, 0.0];
        geom.zones[TacticalZoneId::DireMainJungle.index()].center_world = [1_000.0, 0.0];
        geom.zones[TacticalZoneId::MidRiver.index()].center_world = [0.0, 0.0];

        let danger_of = |zone: TacticalZoneId| {
            if zone == TacticalZoneId::MidRiver {
                0.82
            } else {
                0.10
            }
        };
        let travel = crate::farm_graph::TravelEstimate {
            travel_secs: 8.0,
            via_twin_gate: false,
            gate_uvs: None,
            corridor_zone_mask: None,
        };
        let risk = estimate_path_risk([-1_000.0, 0.0], [1_000.0, 0.0], travel, &geom, &danger_of);
        assert!(
            risk > 0.30,
            "crossing the dangerous mid-river corridor must raise route risk, got {risk:.3}"
        );

        // Escaping OUT of the dangerous corridor into a safe home zone must not be blamed on `from`
        let escape_risk =
            estimate_path_risk([0.0, 0.0], [-1_000.0, 0.0], travel, &geom, &danger_of);
        assert!(
            escape_risk < 0.25,
            "escaping dangerous start zone to safe camp should stay low risk, got {escape_risk:.3}"
        );
    }

    #[test]
    fn plans_initial_route_while_paused_and_from_radiant_fountain_without_starving() {
        let mut geom = build_planner_test_geom();
        geom.zones[TacticalZoneId::RadiantBase.index()].center_world = [-7456.0, -6938.0];
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 600);
        // Bootless 305ms hero sitting in Radiant fountain while paused on fresh restart
        let self_hero = SelfLiveHeroState {
            level: 6,
            alive: true,
            has_pos: true,
            xpos: -7456.0,
            ypos: -6938.0,
            health_percent: 100,
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let safe_z = zone_states_with_danger(&[]);

        let initial_paused = planner
            .update(
                &geom,
                Side::Radiant,
                605,
                true,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe_z,
                RiskLevel::Safe,
            )
            .expect("initial paused plan from fountain");
        assert!(
            !initial_paused.steps.is_empty(),
            "fountain start while paused must still produce a route"
        );

        // Subsequent paused tick freezes the initial plan cleanly
        let still_paused = planner
            .update(
                &geom,
                Side::Radiant,
                610,
                true,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe_z,
                RiskLevel::Safe,
            )
            .expect("frozen paused plan");
        assert_eq!(still_paused.planned_at_clock, 605);
    }

    #[test]
    fn stale_route_fallback_does_not_stack_prefixes_on_repeated_replans() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 905);
        let self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1400.0,
            ypos: -3400.0,
            health_percent: 95,
            inventory_slugs: vec!["power_treads".to_string(), "bfury".to_string()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let safe = zone_states_with_danger(&[]);
        let _ = planner
            .update(
                &geom,
                Side::Radiant,
                905,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &safe,
                RiskLevel::Safe,
            )
            .expect("initial");

        let critical = zone_states_with_danger(
            &TacticalZoneId::ALL
                .iter()
                .map(|&zone| (zone, 0.90))
                .collect::<Vec<_>>(),
        );
        let _ = planner.update(
            &geom,
            Side::Radiant,
            908,
            false,
            &self_hero,
            &profile,
            &tracker,
            &[],
            &[],
            &critical,
            RiskLevel::Critical,
        );
        let second = planner
            .update(
                &geom,
                Side::Radiant,
                912,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &critical,
                RiskLevel::Critical,
            )
            .expect("retained second time");
        assert_eq!(
            second.summary_short.matches("风险上升·暂沿旧线·").count(),
            1,
            "fallback prefix must not stack: {}",
            second.summary_short
        );
    }

    #[test]
    fn mpc_heading_hysteresis_holds_brief_glance_and_adapts_after_sustained_turn() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 610);
        let zstates = zone_states_with_danger(&[]);
        let mut self_hero = SelfLiveHeroState {
            level: 13,
            alive: true,
            has_pos: true,
            xpos: -2600.0,
            ypos: -2200.0,
            health_percent: 95,
            mana_percent: 90,
            inventory_slugs: vec!["power_treads".into(), "bfury".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());

        let initial = planner
            .update(
                &geom,
                Side::Radiant,
                610,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
            )
            .expect("initial route");
        let first_key = initial.steps[0].node_key.clone();
        let first_pos = initial.steps[0].world_pos;

        // Walk cleanly away from Step 1 toward the opposite side of the Radiant jungle/triangle.
        let away_dx = self_hero.xpos - first_pos[0];
        let away_dy = self_hero.ypos - first_pos[1];
        let norm = (away_dx * away_dx + away_dy * away_dy).sqrt().max(1.0);
        let dir_x = away_dx / norm;
        let dir_y = away_dy / norm;

        // After only 1 second of movement, hysteresis (~1.7s) must hold the route steady.
        self_hero.xpos += dir_x * 360.0;
        self_hero.ypos += dir_y * 360.0;
        let brief = planner
            .update(
                &geom,
                Side::Radiant,
                611,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
            )
            .expect("brief hold");
        assert_eq!(
            brief.steps[0].node_key, first_key,
            "1s movement must not flicker route before ~1.7s hysteresis"
        );

        // After 3 more seconds of sustained movement toward the other camps, MPC must adapt!
        let mut adapted = brief;
        for step_sec in 612..=615 {
            self_hero.xpos += dir_x * 380.0;
            self_hero.ypos += dir_y * 380.0;
            adapted = planner
                .update(
                    &geom,
                    Side::Radiant,
                    step_sec,
                    false,
                    &self_hero,
                    &profile,
                    &tracker,
                    &[],
                    &[],
                    &zstates,
                    RiskLevel::Safe,
                )
                .expect("adapted route");
        }
        assert_ne!(
            adapted.steps[0].node_key, first_key,
            "sustained ~2s+ walk toward another cluster must adapt Step 1 dynamically"
        );
    }

    #[test]
    fn role_style_auto_detects_mid_from_early_lane_and_prioritizes_river_runes() {
        let mut geom = build_planner_test_geom();
        geom.objectives.push(ObjectiveAnchor {
            entity_name: "power_rune_top".to_string(),
            kind: "power_rune".to_string(),
            world_x: -1640.0,
            world_y: 1112.0,
            uv: geom.overview.world_to_uv(-1640.0, 1112.0),
            zone_id: TacticalZoneId::MidRiver,
        });
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 60);
        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::new();
        let mid_rates = [0.05, 0.85, 0.05, 0.03, 0.02];

        // Spend 0:30..2:00 in Mid lane so auto role detection locks MidTempo
        let mut self_hero = SelfLiveHeroState {
            level: 5,
            alive: true,
            has_pos: true,
            xpos: -700.0,
            ypos: -600.0,
            health_percent: 88,
            mana_percent: 32,
            inventory_slugs: vec!["bottle".into(), "boots".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(17), &geom, &self_hero, &VecDeque::new());
        for clk in [45, 75, 105, 120] {
            let _ = planner.update_with_context(
                &geom,
                Side::Radiant,
                clk,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                Some(&mid_rates),
            );
        }

        // At 5:52 (352s), stand near mid river with low mana: Power Rune should be prioritized!
        self_hero.level = 7;
        self_hero.xpos = -1200.0;
        self_hero.ypos = 300.0;
        let plan = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                352,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                Some(&mid_rates),
            )
            .expect("mid rune plan");
        assert_eq!(
            plan.role_style,
            crate::hero_farm_profile::FarmRoleStyle::MidTempo,
            "mid hero spending 0-4m mid must auto-detect MidTempo"
        );
        assert_eq!(
            planner.detected_role_style(),
            crate::hero_farm_profile::FarmRoleStyle::MidTempo
        );
        assert!(
            plan.steps
                .iter()
                .any(|s| s.node_key.starts_with("obj:rune:")),
            "MidTempo near river at 5:52 should route Power Rune, got {:?}",
            plan.steps.iter().map(|s| &s.node_key).collect::<Vec<_>>()
        );
    }

    #[test]
    fn tp_to_safe_wave_chains_camps_and_suppresses_when_ally_core_contests() {
        let mut geom = build_planner_test_geom();
        // Add surviving Radiant Top T1 tower right next to a distant Top lane wave
        geom.towers.push(crate::map_data::TowerAnchor {
            entity_name: "dota_goodguys_tower1_top".to_string(),
            side: Side::Radiant,
            lane: 0,
            tier: 1,
            world_x: -6336.0,
            world_y: 1856.0,
            uv: geom.overview.world_to_uv(-6336.0, 1856.0),
            zone_id: TacticalZoneId::RadiantOffOuter,
        });
        // Add a rich camp right next to Radiant Top T1 so TP chains Wave -> Camp
        let top_camp_pos = [-5400.0, 1600.0];
        geom.camps.push(NeutralCampAnchor {
            entity_name: "rad_top_off_large".to_string(),
            world_x: top_camp_pos[0],
            world_y: top_camp_pos[1],
            uv: geom.overview.world_to_uv(top_camp_pos[0], top_camp_pos[1]),
            base_tier: CampTier::Large,
            origin: CampOrigin::RadiantHome,
            zone_id: TacticalZoneId::RadiantOffOuter,
            base_expected_gold: 110.0,
            base_expected_xp: 170.0,
            avg_creep_count: 2.7,
            pull_second: 55,
        });

        let mut planner = FarmRoutePlanner::new(&geom);
        // Mark the nearby bot-jungle camps cleared so the distant safe top wave stands out cleanly
        let mut tracker = CampStateTracker::new(geom.camps.len(), 720);
        for cidx in 0..(geom.camps.len() - 1) {
            tracker.force_camp_status_for_test(cidx, CampStatus::Cleared);
        }

        let top_wave_pos = [-6200.0, 2200.0];
        let wave = LaneWaveWindow {
            lane: 0,
            wave_spawn_clock: 690,
            world_pos: top_wave_pos,
            uv: geom.overview.world_to_uv(top_wave_pos[0], top_wave_pos[1]),
            zone_id: TacticalZoneId::RadiantOffOuter,
            earliest_arrive_sec: 0.0,
            latest_arrive_sec: 22.0,
            is_upcoming: false,
            is_flagbearer: true,
            threatens_ally_tower: true,
            marching_cur_progress: None,
            marching_stop_progress: None,
            expected_gold: 260.0,
            expected_xp: 310.0,
        };
        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::from([("dota_goodguys_tower1_top".to_string(), true)]);
        let self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: 3600.0,
            ypos: -5600.0,
            health_percent: 95,
            mana_percent: 90,
            tp_ready: true,
            inventory_slugs: vec!["power_treads".into(), "bfury".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());

        // 1) No allied core near Top wave (only Pos 4/5 or empty) -> recommend TP -> Top wave -> camp
        let tp_plan = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                725,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                std::slice::from_ref(&wave),
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("tp route");
        assert!(
            tp_plan.steps[0].via_tp && tp_plan.steps[0].tp_tower_uv.is_some(),
            "expected Step 1 TP to safe distant wave, got {:?}",
            tp_plan.steps
        );
        assert!(
            tp_plan.steps.len() >= 2,
            "expected TP wave to chain into nearby camp, got {:?}",
            tp_plan.steps
        );

        // 2) Allied Pos 1/2/3 core is already standing right on that Top wave -> suppress TP!
        planner.reset();
        let contested_plan = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                726,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[wave],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[[-6100.0, 2150.0]],
                None,
            )
            .expect("contested plan");
        assert!(
            contested_plan
                .steps
                .first()
                .map(|s| !s.via_tp)
                .unwrap_or(true),
            "must NOT recommend TP when an allied core is already clearing that wave, got {:?}",
            contested_plan.steps
        );
    }

    #[test]
    fn local_first_1800u_starts_at_foot_camp_and_gates_non_tower_tp() {
        let mut geom = build_planner_test_geom();
        geom.towers.push(crate::map_data::TowerAnchor {
            entity_name: "dota_goodguys_tower1_top".to_string(),
            side: Side::Radiant,
            lane: 0,
            tier: 1,
            world_x: -6336.0,
            world_y: 1856.0,
            uv: geom.overview.world_to_uv(-6336.0, 1856.0),
            zone_id: TacticalZoneId::RadiantOffOuter,
        });
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 720);
        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::from([("dota_goodguys_tower1_top".to_string(), true)]);

        // Stand right beside `rad_main_large` (-1450, -3350), only ~400u away, while a distant
        // non-tower-threatening top wave sits 6000u away and a mid wave sits 3200u away.
        let self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1150.0,
            ypos: -3600.0,
            health_percent: 95,
            mana_percent: 90,
            tp_ready: true,
            inventory_slugs: vec!["power_treads".into(), "bfury".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let far_top_wave = LaneWaveWindow {
            lane: 0,
            wave_spawn_clock: 690,
            world_pos: [-6200.0, 2200.0],
            uv: geom.overview.world_to_uv(-6200.0, 2200.0),
            zone_id: TacticalZoneId::RadiantOffOuter,
            earliest_arrive_sec: 0.0,
            latest_arrive_sec: 22.0,
            is_upcoming: false,
            is_flagbearer: true,
            threatens_ally_tower: false,
            marching_cur_progress: None,
            marching_stop_progress: None,
            expected_gold: 245.0,
            expected_xp: 310.0,
        };
        let plan = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                725,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[far_top_wave],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("local-first plan");
        assert!(!plan.steps.is_empty());
        assert!(
            !plan.steps[0].via_tp,
            "must NOT TP away for a non-tower wave when live foot-side farm exists inside 1800u"
        );
        let d0 = dist2d([self_hero.xpos, self_hero.ypos], plan.steps[0].world_pos);
        assert!(
            d0 <= 1800.0,
            "Step 1 must start within the 1800u foot-side circle, got {d0:.0}u to {}",
            plan.steps[0].label_zh
        );
    }

    #[test]
    fn tp_to_triangle_ancients_triggers_when_foot_empty_and_respects_ally_core() {
        let mut geom = build_planner_test_geom();
        geom.objectives.push(ObjectiveAnchor {
            entity_name: "rad_triangle_outpost".to_string(),
            kind: "outpost".to_string(),
            world_x: -4096.0,
            world_y: -448.0,
            uv: geom.overview.world_to_uv(-4096.0, -448.0),
            zone_id: TacticalZoneId::RadiantTriangle,
        });
        geom.camps.push(NeutralCampAnchor {
            entity_name: "rad_tri_large".to_string(),
            world_x: -4200.0,
            world_y: 450.0,
            uv: geom.overview.world_to_uv(-4200.0, 450.0),
            base_tier: CampTier::Large,
            origin: CampOrigin::RadiantHome,
            zone_id: TacticalZoneId::RadiantTriangle,
            base_expected_gold: 112.0,
            base_expected_xp: 172.0,
            avg_creep_count: 2.7,
            pull_second: 54,
        });

        let mut planner = FarmRoutePlanner::new(&geom);
        let mut tracker = CampStateTracker::new(geom.camps.len(), 900);
        // Main jungle (camps 0 & 1) are cleared; Triangle Ancient (camp 2) + Triangle Large (camp 4) are alive.
        tracker.force_camp_status_for_test(0, CampStatus::Cleared);
        tracker.force_camp_status_for_test(1, CampStatus::Cleared);

        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::new();
        let self_hero = SelfLiveHeroState {
            level: 14,
            alive: true,
            has_pos: true,
            xpos: 3600.0,
            ypos: -5600.0,
            health_percent: 95,
            mana_percent: 90,
            tp_ready: true,
            inventory_slugs: vec!["power_treads".into(), "bfury".into(), "manta".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());

        let tp_tri = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                910,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("triangle ancient TP plan");
        assert!(
            tp_tri.steps[0].via_tp && tp_tri.steps[0].kind == FarmStepKind::AncientCamp,
            "expected TP to Triangle Ancients when foot-side is cleared, got {:?}",
            tp_tri.steps
        );
        assert!(
            tp_tri.steps.len() >= 2,
            "expected Triangle TP to chain into Triangle Large camp"
        );

        // If an allied Pos 1/2/3 core is already in Triangle, do NOT TP there
        planner.reset();
        let contested = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                911,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[[-4800.0, -100.0]],
                None,
            )
            .expect("contested triangle");
        assert!(
            contested.steps.first().map(|s| !s.via_tp).unwrap_or(true),
            "must NOT TP to Triangle Ancients when an allied core is already farming them"
        );
    }

    #[test]
    fn ancient_and_large_stack_pull_hints_trigger_and_chain_double_clear() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 720);
        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::new();

        // Stand right beside Radiant Triangle Ancient (-5024, -96) at 12:48 (`768s`, 5s before `:53`)
        let self_hero = SelfLiveHeroState {
            level: 13,
            alive: true,
            has_pos: true,
            xpos: -4500.0,
            ypos: -250.0,
            health_percent: 95,
            mana_percent: 90,
            inventory_slugs: vec!["power_treads".into(), "bfury".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());

        let plan = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                768,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("stack plan");
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kind == FarmStepKind::StackCamp && s.stack_second == Some(53)),
            "expected Ancient StackCamp (:53) hint at 12:48, got {:?}",
            plan.steps
                .iter()
                .map(|s| (&s.node_key, &s.label_zh, s.stack_second))
                .collect::<Vec<_>>()
        );
        assert!(
            plan.steps.iter().any(|s| s.label_zh.starts_with("2层")),
            "expected `:00` double-stack follow-up clear in the same chain, got {:?}",
            plan.steps.iter().map(|s| &s.label_zh).collect::<Vec<_>>()
        );
    }

    #[test]
    fn fast_clear_refills_immediately_without_vacuum_wait() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let mut tracker = CampStateTracker::new(geom.camps.len(), 900);
        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::new();
        let self_hero = SelfLiveHeroState {
            level: 15,
            alive: true,
            has_pos: true,
            xpos: -1300.0,
            ypos: -3500.0,
            health_percent: 95,
            mana_percent: 90,
            inventory_slugs: vec!["power_treads".into(), "bfury".into(), "manta".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());

        let p1 = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                910,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("initial");
        let first_idx = parse_camp_key_idx(&p1.steps[0].node_key).expect("camp step 1");

        // Player clears Step 1 in just 1 second (much faster than predicted) -> planner must
        // immediately refill from current position with `完成接续` (zero 4-second vacuum!).
        tracker.force_camp_status_for_test(first_idx, CampStatus::Cleared);
        let p2 = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                911,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[first_idx],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("instant refill");
        assert_eq!(p2.replan_reason, "完成接续");
        assert!(
            !p2.steps.is_empty() && parse_camp_key_idx(&p2.steps[0].node_key) != Some(first_idx),
            "must immediately promote & extend route after fast clear, got {:?}",
            p2.steps
        );
    }

    #[test]
    fn wave_consumption_decay_prioritizes_dying_tower_wave_before_non_decaying_camp() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 720);
        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::new();

        // Stand equidistant (~900u) between `rad_main_large` (-1450, -3350) and an active enemy
        // wave crashing into our tower at (-1450, -5150). Because the tower/creeps consume the
        // wave every second while the neutral camp waits intact until :00, pure expected-yield
        // optimization takes the decaying wave FIRST, then the camp!
        let self_hero = SelfLiveHeroState {
            level: 11,
            alive: true,
            has_pos: true,
            xpos: -1450.0,
            ypos: -4250.0,
            health_percent: 95,
            mana_percent: 90,
            inventory_slugs: vec!["power_treads".into(), "maelstrom".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let tower_wave = LaneWaveWindow {
            lane: 2,
            wave_spawn_clock: 690,
            world_pos: [-1450.0, -5150.0],
            uv: geom.overview.world_to_uv(-1450.0, -5150.0),
            zone_id: TacticalZoneId::RadiantMainJungle,
            earliest_arrive_sec: 0.0,
            latest_arrive_sec: 18.0,
            is_upcoming: false,
            is_flagbearer: false,
            threatens_ally_tower: true,
            marching_cur_progress: None,
            marching_stop_progress: None,
            expected_gold: 215.0,
            expected_xp: 297.0,
        };

        let plan = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                725,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[tower_wave],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("decay-ordered plan");
        assert!(plan.steps.len() >= 2);
        assert_eq!(
            plan.steps[0].kind,
            FarmStepKind::LaneWave,
            "decaying tower wave must be taken BEFORE non-decaying neutral camp for max yield, got {:?}",
            plan.steps.iter().map(|s| (&s.kind, &s.label_zh)).collect::<Vec<_>>()
        );
        assert_eq!(
            plan.steps[1].kind,
            FarmStepKind::NeutralCamp,
            "neutral camp should follow immediately after saving the decaying wave"
        );
    }

    #[test]
    fn marching_enemy_wave_offers_safe_intercept_without_luring_to_enemy_highground() {
        let mut geom = build_planner_test_geom();
        geom.lane_splines[1] = vec![[-4800.0, -4300.0], [0.0, 0.0], [5200.0, 4800.0]];
        let mut planner = FarmRoutePlanner::new(&geom);
        let mut tracker = CampStateTracker::new(geom.camps.len(), 720);
        // Clear nearby camps so the hero evaluates the marching mid wave cleanly
        for cidx in 0..geom.camps.len() {
            tracker.force_camp_status_for_test(cidx, CampStatus::Cleared);
        }
        let zstates = zone_states_with_danger(&[(TacticalZoneId::DireMainJungle, 0.80)]);
        let towers = HashMap::new();

        // Hero stands near Radiant Mid river (-1200, -1000). A simulated Dire wave is marching down
        // mid (`cur_p = 0.54`, moving toward `stop_p = 0.28` in Radiant Mid) — safe to meet!
        let self_hero = SelfLiveHeroState {
            level: 12,
            alive: true,
            has_pos: true,
            xpos: -1200.0,
            ypos: -1000.0,
            health_percent: 95,
            mana_percent: 90,
            inventory_slugs: vec!["power_treads".into(), "maelstrom".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(17), &geom, &self_hero, &VecDeque::new());
        let stop_world = [-2000.0, -1750.0];
        let marching_mid = LaneWaveWindow {
            lane: 1,
            wave_spawn_clock: 720,
            world_pos: stop_world,
            uv: geom.overview.world_to_uv(stop_world[0], stop_world[1]),
            zone_id: TacticalZoneId::MidRiver,
            earliest_arrive_sec: 11.0,
            latest_arrive_sec: 30.0,
            is_upcoming: true,
            is_flagbearer: true,
            threatens_ally_tower: false,
            marching_cur_progress: Some(0.54),
            marching_stop_progress: Some(0.28),
            expected_gold: 230.0,
            expected_xp: 297.0,
        };

        let plan = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                735,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[marching_mid],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                None,
            )
            .expect("marching wave intercept plan");
        assert!(
            plan.steps
                .iter()
                .any(|s| s.node_key.starts_with("lane_int:")),
            "expected safe dynamic intercept (`lane_int:`) of marching mid wave, got {:?}",
            plan.steps
                .iter()
                .map(|s| (&s.node_key, &s.label_zh))
                .collect::<Vec<_>>()
        );
        assert_ne!(
            plan.steps[0].zone_id.owner_side(),
            Some(Side::Dire),
            "intercept must never lure into enemy territory"
        );
    }

    #[test]
    fn short_horizon_caps_at_two_immediate_steps_plus_one_next_minute_anchor() {
        let geom = build_planner_test_geom();
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 925);
        let zstates = zone_states_with_danger(&[]);
        let self_hero = SelfLiveHeroState {
            level: 16,
            alive: true,
            has_pos: true,
            xpos: -1200.0,
            ypos: -4100.0,
            health_percent: 98,
            mana_percent: 95,
            inventory_slugs: vec![
                "power_treads".to_string(),
                "bfury".to_string(),
                "manta".to_string(),
            ],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let bot_wave = LaneWaveWindow {
            lane: 2,
            wave_spawn_clock: 900,
            world_pos: [400.0, -5800.0],
            uv: geom.overview.world_to_uv(400.0, -5800.0),
            zone_id: TacticalZoneId::RadiantMainJungle,
            earliest_arrive_sec: 0.0,
            latest_arrive_sec: 20.0,
            is_upcoming: false,
            is_flagbearer: true,
            threatens_ally_tower: false,
            marching_cur_progress: None,
            marching_stop_progress: None,
            expected_gold: 225.0,
            expected_xp: 297.0,
        };

        let plan = planner
            .update(
                &geom,
                Side::Radiant,
                925, // :25 -> 35s left in minute -> next-minute anchor eligible
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[bot_wave],
                &zstates,
                RiskLevel::Safe,
            )
            .expect("short-horizon plan");

        let imm_count = plan.steps.iter().filter(|s| !s.is_next_minute).count();
        let anchor_count = plan.steps.iter().filter(|s| s.is_next_minute).count();
        assert!(
            plan.steps.len() <= MAX_ROUTE_STEPS,
            "short-horizon plan must never exceed 3 total steps (got {})",
            plan.steps.len()
        );
        assert!(
            (1..=MAX_IMMEDIATE_STEPS).contains(&imm_count),
            "expected 1..=2 immediate steps, got {imm_count}"
        );
        assert!(
            anchor_count <= MAX_ANCHOR_STEPS,
            "expected at most 1 next-minute anchor, got {anchor_count}"
        );
        if anchor_count == 1 {
            assert!(
                plan.steps.last().is_some_and(|s| s.is_next_minute),
                "next-minute anchor must always be the final dashed step"
            );
            assert!(
                plan.summary_short.contains('⇢'),
                "summary must visually distinguish the dashed next-minute anchor: {}",
                plan.summary_short
            );
        }
    }

    #[test]
    fn b1_unified_expected_gold_scales_risk_tolerance_with_bkb_escape_and_low_hp() {
        let mut geom = build_planner_test_geom();
        geom.camps = vec![
            NeutralCampAnchor {
                entity_name: "safe_back_med".to_string(),
                world_x: -1800.0,
                world_y: -4200.0,
                uv: geom.overview.world_to_uv(-1800.0, -4200.0),
                base_tier: CampTier::Medium,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantSafeBack,
                base_expected_gold: 78.0,
                base_expected_xp: 125.0,
                avg_creep_count: 2.7,
                pull_second: 53,
            },
            NeutralCampAnchor {
                entity_name: "caution_outer_large".to_string(),
                world_x: -400.0,
                world_y: -4200.0,
                uv: geom.overview.world_to_uv(-400.0, -4200.0),
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantSafeOuter,
                base_expected_gold: 135.0,
                base_expected_xp: 210.0,
                avg_creep_count: 3.0,
                pull_second: 54,
            },
        ];
        // Safe back camp (d=0.06) vs equidistant high-caution outer camp (d=0.45) under Caution smoke
        let zstates = zone_states_with_danger(&[
            (TacticalZoneId::RadiantSafeBack, 0.06),
            (TacticalZoneId::RadiantSafeOuter, 0.45),
        ]);
        let tracker = CampStateTracker::new(geom.camps.len(), 905);
        let towers = HashMap::new();

        // 1) Healthy BKB + Blink + Manta + TP carry -> low p_die -> takes richer outer camp
        let tanky_hero = SelfLiveHeroState {
            hero_id: Some(1),
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1100.0,
            ypos: -4200.0,
            health_percent: 96,
            mana_percent: 90,
            gpm: 620,
            has_bkb: true,
            has_escape_item: true,
            has_dispel: true,
            tp_ready: true,
            inventory_slugs: vec![
                "power_treads".into(),
                "bfury".into(),
                "black_king_bar".into(),
                "manta".into(),
            ],
            ..Default::default()
        };
        let p_tanky = HeroFarmProfile::build(Some(1), &geom, &tanky_hero, &VecDeque::new());
        let mut planner_tanky = FarmRoutePlanner::new(&geom);
        let plan_tanky = planner_tanky
            .update_with_context(
                &geom,
                Side::Radiant,
                905,
                false,
                &tanky_hero,
                &p_tanky,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Caution,
                &towers,
                &[],
                None,
            )
            .expect("tanky plan");
        assert_eq!(
            plan_tanky.steps[0].zone_id,
            TacticalZoneId::RadiantSafeOuter,
            "healthy BKB+escape+TP carry should have low p_die and take richer caution camp"
        );

        // 2) Low-HP (32%), no-BKB, no-escape, TP-on-CD hero -> high p_die -> takes safe back camp
        let fragile_hero = SelfLiveHeroState {
            hero_id: Some(94),
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1100.0,
            ypos: -4200.0,
            health_percent: 32,
            mana_percent: 90,
            gpm: 620,
            has_bkb: false,
            has_escape_item: false,
            has_dispel: false,
            tp_ready: false,
            inventory_slugs: vec!["power_treads".into(), "maelstrom".into()],
            ..Default::default()
        };
        let p_fragile = HeroFarmProfile::build(Some(94), &geom, &fragile_hero, &VecDeque::new());
        let mut planner_fragile = FarmRoutePlanner::new(&geom);
        let plan_fragile = planner_fragile
            .update_with_context(
                &geom,
                Side::Radiant,
                905,
                false,
                &fragile_hero,
                &p_fragile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Caution,
                &towers,
                &[],
                None,
            )
            .expect("fragile plan");
        assert_eq!(
            plan_fragile.steps[0].zone_id,
            TacticalZoneId::RadiantSafeBack,
            "fragile 32% HP no-escape no-TP hero must prefer safe back camp under unified expected net gold"
        );
    }

    #[test]
    fn b2_td_optw_65s_chooses_dense_cross_minute_cluster_over_myopic_dead_end() {
        let mut geom = build_planner_test_geom();
        // West branch: single slightly richer Large camp in an isolated dead-end (no follow-up within 3650u).
        // East branch: slightly smaller entry Medium camp that chains into 3 more camps + :00 respawns inside 65s!
        geom.camps = vec![
            NeutralCampAnchor {
                entity_name: "west_dead_end_large".to_string(),
                world_x: -4400.0,
                world_y: -3500.0,
                uv: geom.overview.world_to_uv(-4400.0, -3500.0),
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantOffOuter,
                base_expected_gold: 118.0,
                base_expected_xp: 185.0,
                avg_creep_count: 2.7,
                pull_second: 54,
            },
            NeutralCampAnchor {
                entity_name: "east_entry_med".to_string(),
                world_x: -1600.0,
                world_y: -3500.0,
                uv: geom.overview.world_to_uv(-1600.0, -3500.0),
                base_tier: CampTier::Medium,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantMainJungle,
                base_expected_gold: 84.0,
                base_expected_xp: 135.0,
                avg_creep_count: 2.7,
                pull_second: 53,
            },
            NeutralCampAnchor {
                entity_name: "east_chain_large_1".to_string(),
                world_x: -700.0,
                world_y: -3500.0,
                uv: geom.overview.world_to_uv(-700.0, -3500.0),
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantMainJungle,
                base_expected_gold: 112.0,
                base_expected_xp: 175.0,
                avg_creep_count: 2.7,
                pull_second: 54,
            },
            NeutralCampAnchor {
                entity_name: "east_chain_large_2".to_string(),
                world_x: 150.0,
                world_y: -3500.0,
                uv: geom.overview.world_to_uv(150.0, -3500.0),
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantMainFront,
                base_expected_gold: 112.0,
                base_expected_xp: 175.0,
                avg_creep_count: 2.7,
                pull_second: 54,
            },
            NeutralCampAnchor {
                entity_name: "east_chain_anc".to_string(),
                world_x: 950.0,
                world_y: -3500.0,
                uv: geom.overview.world_to_uv(950.0, -3500.0),
                base_tier: CampTier::Ancient,
                origin: CampOrigin::Ancient,
                zone_id: TacticalZoneId::RadiantTriangle,
                base_expected_gold: 170.0,
                base_expected_xp: 315.0,
                avg_creep_count: 3.0,
                pull_second: 53,
            },
        ];
        // Hero stands equidistant (1400u) between west_dead_end_large (-4400) and east_entry_med (-1600)
        // at 12:35 (secs_to_respawn = 25s -> 65s horizon bridges cleanly across 13:00!)
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            level: 15,
            alive: true,
            has_pos: true,
            xpos: -3000.0,
            ypos: -3500.0,
            health_percent: 96,
            mana_percent: 95,
            inventory_slugs: vec!["power_treads".into(), "bfury".into(), "manta".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
        let tracker = CampStateTracker::new(geom.camps.len(), 755);
        let zstates = zone_states_with_danger(&[]);
        let mut planner = FarmRoutePlanner::new(&geom);

        let plan = planner
            .update(
                &geom,
                Side::Radiant,
                755,
                false,
                &self_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
            )
            .expect("65s td-optw plan");

        assert_eq!(
            plan.steps[0].zone_id,
            TacticalZoneId::RadiantMainJungle,
            "65s TD-OPTW must enter the dense east multi-camp cluster rather than the myopic west dead-end, got {:?}",
            plan.steps.iter().map(|s| (&s.node_key, &s.label_zh)).collect::<Vec<_>>()
        );
        // External MPC projection strictly stays <= 2 immediate + <= 1 dashed anchor
        let imm_cnt = plan.steps.iter().filter(|s| !s.is_next_minute).count();
        let anc_cnt = plan.steps.iter().filter(|s| s.is_next_minute).count();
        assert!(plan.steps.len() <= MAX_ROUTE_STEPS);
        assert_eq!(imm_cnt, MAX_IMMEDIATE_STEPS);
        assert!(anc_cnt <= MAX_ANCHOR_STEPS);
    }

    #[test]
    fn b3_planner_populates_walk_waypoints_for_immediate_steps_only_and_clears_anchor_or_tp() {
        let mut geom = build_planner_test_geom();
        // 24x24 GridNav covering [0..1536]x[0..1536] with a cliff wall at x=12 and ramp at y=20..22
        geom.overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -512.0,
            pos_y: 2048.0,
            scale: 2.5,
            overview_res: 1024.0,
        };
        let mut cells = vec![crate::map_data::GRIDNAV_CELL_WALKABLE; 24 * 24];
        for y in 0..20 {
            cells[y * 24 + 12] = crate::map_data::GRIDNAV_CELL_CLIFF;
        }
        geom.grid_nav = Some(crate::map_data::GridNavData742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            edge_size: 64.0,
            offset_x: 32.0,
            offset_y: 32.0,
            width: 24,
            height: 24,
            min_x: 0,
            min_y: 0,
            tree_count: 0,
            cells_2bit_b64: crate::map_data::GridNavData742a::pack_cells_2bit(&cells),
            anchors_world: vec![[192.0, 256.0], [1280.0, 256.0]],
            walk_dist_b64: crate::map_data::GridNavData742a::pack_u16_le(&[0, 2200, 2200, 0]),
            blink_dist_b64: crate::map_data::GridNavData742a::pack_u16_le(&[0, 1150, 1150, 0]),
            walk_corridor_zones_b64: crate::map_data::GridNavData742a::pack_u32_le(&[0; 4]),
        });
        geom.camps = vec![NeutralCampAnchor {
            entity_name: "cliff_far_camp".to_string(),
            world_x: 1280.0,
            world_y: 256.0,
            uv: geom.overview.world_to_uv(1280.0, 256.0),
            base_tier: CampTier::Large,
            origin: CampOrigin::RadiantHome,
            zone_id: TacticalZoneId::RadiantMainJungle,
            base_expected_gold: 115.0,
            base_expected_xp: 175.0,
            avg_creep_count: 2.7,
            pull_second: 54,
        }];
        let mut planner = FarmRoutePlanner::new(&geom);
        let tracker = CampStateTracker::new(geom.camps.len(), 750);
        let zstates = zone_states_with_danger(&[]);
        // Non-blink walker (Sven, hero_id=18) standing west of the cliff wall at (192, 256)
        let walker_hero = SelfLiveHeroState {
            hero_id: Some(18),
            level: 12,
            alive: true,
            has_pos: true,
            xpos: 192.0,
            ypos: 256.0,
            health_percent: 95,
            inventory_slugs: vec!["power_treads".into()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(Some(18), &geom, &walker_hero, &VecDeque::new());
        let plan = planner
            .update(
                &geom,
                Side::Radiant,
                750,
                false,
                &walker_hero,
                &profile,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
            )
            .expect("walker cliff detour plan");
        assert!(!plan.steps.is_empty());
        assert!(
            (1..=4).contains(&plan.steps[0].waypoints_uv.len()),
            "immediate walking step across cliff wall must carry 1..=4 GridNav waypoints, got {:?}",
            plan.steps[0].waypoints_uv
        );
        for st in &plan.steps {
            if st.is_next_minute || st.via_tp || st.via_twin_gate {
                assert!(
                    st.waypoints_uv.is_empty(),
                    "anchor/TP/gate legs must not carry walking waypoints"
                );
            }
        }
    }

    #[test]
    #[ignore = "runs 1-minute rolling planner against real locally extracted 7.42a map geometry"]
    fn plans_sub_millisecond_route_on_real_local_742a_map() {
        let geom = load_local_cached_742a_geom();
        let towers = HashMap::new();
        let fronts = [
            crate::vision::CreepFrontState {
                lane: 0,
                progress_rad_to_dire: Some(0.46),
                ..Default::default()
            },
            crate::vision::CreepFrontState {
                lane: 1,
                progress_rad_to_dire: Some(0.50),
                ..Default::default()
            },
            crate::vision::CreepFrontState {
                lane: 2,
                progress_rad_to_dire: Some(0.40),
                velocity_progress_per_sec: -0.001,
                ..Default::default()
            },
        ];

        struct SimScenario<'a> {
            name: &'a str,
            side: Side,
            clock: i32,
            level: u8,
            start_pos: [f32; 2],
            items: &'a [&'a str],
        }
        let scenarios = [
            SimScenario {
                name: "Radiant Main Jungle 16m BF AM",
                side: Side::Radiant,
                clock: 965,
                level: 15,
                start_pos: [-1200.0, -4600.0],
                items: &["power_treads", "bfury", "manta"],
            },
            SimScenario {
                name: "Radiant Triangle 14m Luna",
                side: Side::Radiant,
                clock: 845,
                level: 13,
                start_pos: [-4500.0, 200.0],
                items: &["power_treads", "mask_of_madness", "manta"],
            },
            SimScenario {
                name: "Radiant Bot Lane Early 4m",
                side: Side::Radiant,
                clock: 245,
                level: 4,
                start_pos: [4200.0, -6100.0],
                items: &["boots"],
            },
            SimScenario {
                name: "Dire Main Jungle 18m BF",
                side: Side::Dire,
                clock: 1085,
                level: 16,
                start_pos: [700.0, 4200.0],
                items: &["power_treads", "bfury"],
            },
        ];

        for sc in &scenarios {
            let (name, side, clock, level, start_pos, items) =
                (sc.name, sc.side, sc.clock, sc.level, sc.start_pos, sc.items);
            let mut planner = FarmRoutePlanner::new(&geom);
            let tracker = CampStateTracker::new(geom.camps.len(), clock);
            let mut forecaster = crate::lane_forecast::LaneWaveForecaster::new(&geom);
            let self_hero = SelfLiveHeroState {
                level,
                alive: true,
                has_pos: true,
                xpos: start_pos[0],
                ypos: start_pos[1],
                health_percent: 92,
                inventory_slugs: items.iter().map(|s| (*s).to_string()).collect(),
                ..Default::default()
            };
            forecaster.update(&geom, clock, false, &fronts, &towers, &self_hero);
            let waves = forecaster.forecast_farmable_waves(&geom, side, clock, 62.0, &towers);
            let profile = HeroFarmProfile::build(Some(1), &geom, &self_hero, &VecDeque::new());
            let zstates = zone_states_with_danger(&[(TacticalZoneId::MidRiver, 0.55)]);

            let t0 = std::time::Instant::now();
            let plan = planner
                .update(
                    &geom,
                    side,
                    clock,
                    false,
                    &self_hero,
                    &profile,
                    &tracker,
                    &[],
                    &waves,
                    &zstates,
                    RiskLevel::Safe,
                )
                .expect("real 7.42a route");
            let elapsed_us = t0.elapsed().as_micros();
            println!(
                "\n[{name}] solved in {elapsed_us} us ({} steps): {}",
                plan.steps.len(),
                plan.summary_short
            );
            let mut prev = start_pos;
            for st in &plan.steps {
                let leg_d = dist2d(prev, st.world_pos);
                println!(
                    "  #{} [{:?}] {} @ {} leg={:.0}u eta={:.1}s clear={:.1}s +{:.0}g nextMin={} gate={} stack={:?}",
                    st.step_index,
                    st.kind,
                    st.label_zh,
                    st.zone_id.zh_name(),
                    leg_d,
                    st.eta_secs,
                    st.clear_secs,
                    st.expected_gold,
                    st.is_next_minute,
                    st.via_twin_gate,
                    st.stack_second,
                );
                if !st.via_twin_gate {
                    assert!(
                        leg_d <= 3700.0,
                        "[{name}] step #{} jumped too far ({leg_d:.0}u) to {}",
                        st.step_index,
                        st.label_zh
                    );
                }
                assert_ne!(
                    st.zone_id.owner_side(),
                    Some(side.opposite()),
                    "[{name}] must not randomly route into enemy territory ({})",
                    st.zone_id.zh_name()
                );
                prev = st.world_pos;
            }
            assert!(!plan.steps.is_empty(), "[{name}] expected non-empty route");
            assert!(
                elapsed_us < 10_000,
                "[{name}] expected fast solve, took {elapsed_us} us"
            );
        }
    }

    #[test]
    #[ignore = "benchmarks FarmRoutePlanner against verified 7.42a pro replays in data/replay_audit"]
    fn benchmark_planner_against_verified_742a_pro_replays() {
        let geom = load_local_cached_742a_geom();
        let replay_dir = std::path::Path::new("data/replay_audit");
        // Curated verified 7.42a (build >= 7045) pro Pos 1 & Pos 2 cores
        let cases: &[(&str, &str, u32, FarmRoleStyle, [f32; 5])] = &[
            (
                "9160361710.json",
                "CDOTA_Unit_Hero_Juggernaut",
                8,
                FarmRoleStyle::SafeCarry,
                [0.92, 0.03, 0.03, 0.01, 0.01],
            ),
            (
                "9160979996.json",
                "CDOTA_Unit_Hero_Morphling",
                10,
                FarmRoleStyle::SafeCarry,
                [0.85, 0.12, 0.02, 0.01, 0.00],
            ),
            (
                "9161114451.json",
                "CDOTA_Unit_Hero_MonkeyKing",
                114,
                FarmRoleStyle::SafeCarry,
                [0.65, 0.25, 0.05, 0.04, 0.01],
            ),
            (
                "9162239043.json",
                "CDOTA_Unit_Hero_Alchemist",
                73,
                FarmRoleStyle::SafeCarry,
                [0.88, 0.08, 0.03, 0.01, 0.00],
            ),
            (
                "9160075165.json",
                "CDOTA_Unit_Hero_StormSpirit",
                17,
                FarmRoleStyle::MidTempo,
                [0.02, 0.94, 0.02, 0.01, 0.01],
            ),
            (
                "9161114451.json",
                "CDOTA_Unit_Hero_Puck",
                13,
                FarmRoleStyle::MidTempo,
                [0.02, 0.90, 0.04, 0.03, 0.01],
            ),
            (
                "9161056740.json",
                "CDOTA_Unit_Hero_Sniper",
                35,
                FarmRoleStyle::MidTempo,
                [0.25, 0.65, 0.04, 0.04, 0.02],
            ),
            (
                "9160027507.json",
                "CDOTA_Unit_Hero_Alchemist",
                73,
                FarmRoleStyle::SafeCarry,
                [0.88, 0.08, 0.03, 0.01, 0.00],
            ),
            (
                "9161425920.json",
                "CDOTA_Unit_Hero_Nevermore",
                11,
                FarmRoleStyle::MidTempo,
                [0.30, 0.65, 0.03, 0.01, 0.01],
            ),
        ];

        let mut total_cases = 0usize;
        let mut role_correct = 0usize;
        let mut agg_camp_transitions = 0usize;
        let mut agg_top3_zone_hits = 0usize;
        let mut agg_top3_camp_hits = 0usize;
        let mut agg_top1_zone_hits = 0usize;
        let mut agg_solve_us_sum = 0u128;
        let mut agg_solve_calls = 0usize;
        let mut agg_replans = 0usize;
        let mut agg_farm_mins = 0.0f32;
        let mut agg_pro_legs: Vec<f32> = Vec::new();
        let mut agg_tp_rotations = 0usize;

        for &(fname, hero_cls, hero_id, expected_role, pos_rates) in cases {
            let path = replay_dir.join(fname);
            if !path.exists() {
                continue;
            }
            let raw = std::fs::read(&path).expect("read replay json");
            let v: serde_json::Value = serde_json::from_slice(&raw).expect("parse replay json");
            let build = v.get("game_build").and_then(|x| x.as_u64()).unwrap_or(0);
            assert!(
                build >= 7045,
                "replay {fname} has build {build} < 7045 (non-7.42a prohibited)"
            );
            let horn_tick = v
                .get("resource_events")
                .and_then(|x| x.as_array())
                .and_then(|arr| {
                    arr.iter().find_map(|ev| {
                        let et = ev.get("event_type").and_then(|s| s.as_str())?;
                        let val = ev.get("value").and_then(|n| n.as_u64())?;
                        if et == "DotaCombatlogGameState" && val == 5 {
                            ev.get("tick").and_then(|t| t.as_u64())
                        } else {
                            None
                        }
                    })
                })
                .unwrap_or(0);
            let samples = v
                .get("samples")
                .and_then(|x| x.as_array())
                .expect("samples array");

            struct FrameHero {
                clock: i32,
                side: Side,
                pos: [f32; 2],
                alive: bool,
                enemies: Vec<[f32; 2]>,
                allies: Vec<[f32; 2]>,
            }
            let mut frames: Vec<FrameHero> = Vec::new();
            for s in samples {
                let tick = s.get("tick").and_then(|x| x.as_u64()).unwrap_or(0);
                let clock = ((tick as i64 - horn_tick as i64) / 30) as i32;
                if !(-30..=1560).contains(&clock) {
                    continue;
                }
                let Some(heroes) = s.get("heroes").and_then(|x| x.as_array()) else {
                    continue;
                };
                let mut me: Option<(u64, [f32; 2], bool)> = None;
                for h in heroes {
                    if h.get("hero").and_then(|x| x.as_str()) == Some(hero_cls) {
                        let team = h.get("team").and_then(|x| x.as_u64()).unwrap_or(2);
                        let x = h.get("x").and_then(|n| n.as_f64()).unwrap_or(0.0) as f32;
                        let y = h.get("y").and_then(|n| n.as_f64()).unwrap_or(0.0) as f32;
                        let alive = h.get("alive").and_then(|b| b.as_bool()).unwrap_or(false);
                        me = Some((team, [x, y], alive));
                        break;
                    }
                }
                let Some((my_team, my_pos, alive)) = me else {
                    continue;
                };
                let mut enemies = Vec::new();
                let mut allies = Vec::new();
                for h in heroes {
                    if h.get("hero").and_then(|x| x.as_str()) == Some(hero_cls) {
                        continue;
                    }
                    if h.get("alive").and_then(|b| b.as_bool()) != Some(true) {
                        continue;
                    }
                    let t = h.get("team").and_then(|x| x.as_u64()).unwrap_or(0);
                    let x = h.get("x").and_then(|n| n.as_f64()).unwrap_or(0.0) as f32;
                    let y = h.get("y").and_then(|n| n.as_f64()).unwrap_or(0.0) as f32;
                    if t == my_team {
                        allies.push([x, y]);
                    } else if t == 2 || t == 3 {
                        enemies.push([x, y]);
                    }
                }
                frames.push(FrameHero {
                    clock,
                    side: if my_team == 2 {
                        Side::Radiant
                    } else {
                        Side::Dire
                    },
                    pos: my_pos,
                    alive,
                    enemies,
                    allies,
                });
            }
            if frames.len() < 120 {
                continue;
            }
            total_cases += 1;

            // Detect real camp visits (`<= 680u` for >= 2s) to measure transitions & alignment
            let mut camp_visits: Vec<(i32, usize, TacticalZoneId)> = Vec::new();
            let mut cur_camp: Option<(usize, i32, usize)> = None;
            let mut tp_jumps = 0usize;
            for wi in 1..frames.len() {
                if frames[wi].alive
                    && frames[wi - 1].alive
                    && frames[wi].clock >= 300
                    && frames[wi].clock - frames[wi - 1].clock <= 3
                {
                    let jump = dist2d(frames[wi].pos, frames[wi - 1].pos);
                    if jump >= 4200.0 {
                        tp_jumps += 1;
                    }
                }
                let near_camp = geom
                    .camps
                    .iter()
                    .enumerate()
                    .map(|(ci, c)| (ci, dist2d(frames[wi].pos, [c.world_x, c.world_y])))
                    .filter(|&(_, d)| d <= 680.0)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(ci, _)| ci);
                match (cur_camp, near_camp) {
                    (Some((ci, start_c, cnt)), Some(nci)) if ci == nci => {
                        cur_camp = Some((ci, start_c, cnt + 1));
                    }
                    (Some((ci, start_c, cnt)), other) => {
                        if cnt >= 2 && start_c >= 300 {
                            camp_visits.push((start_c, ci, geom.camps[ci].zone_id));
                        }
                        cur_camp = other.map(|nci| (nci, frames[wi].clock, 1));
                    }
                    (None, Some(nci)) => {
                        cur_camp = Some((nci, frames[wi].clock, 1));
                    }
                    (None, None) => {}
                }
            }
            agg_tp_rotations += tp_jumps;

            // Run REAL FarmRoutePlanner tick-by-tick through minutes 0..25!
            let mut planner = FarmRoutePlanner::new(&geom);
            let mut camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
            let towers = HashMap::new();
            let mut last_replan_clock = -999;
            let mut replans = 0usize;
            let mut case_transitions = 0usize;
            let mut case_top1_z = 0usize;
            let mut case_top3_z = 0usize;
            let mut case_top3_c = 0usize;
            let mut last_eval_visit_idx = 0usize;
            let mut case_legs: Vec<f32> = Vec::new();
            for pair in camp_visits.windows(2) {
                if pair[1].0 - pair[0].0 <= 40 && pair[0].1 != pair[1].1 {
                    let c0 = &geom.camps[pair[0].1];
                    let c1 = &geom.camps[pair[1].1];
                    case_legs.push(dist2d([c0.world_x, c0.world_y], [c1.world_x, c1.world_y]));
                }
            }
            agg_pro_legs.extend_from_slice(&case_legs);

            for fr in &frames {
                if fr.clock < 0 {
                    continue;
                }
                let lvl = (1 + (fr.clock / 75).clamp(0, 17)) as u8;
                let items: Vec<String> = if fr.clock >= 900 {
                    vec!["power_treads".into(), "manta".into(), "bfury".into()]
                } else if fr.clock >= 480 {
                    vec!["power_treads".into(), "bottle".into()]
                } else {
                    vec!["boots".into()]
                };
                let self_hero = SelfLiveHeroState {
                    level: lvl,
                    alive: fr.alive,
                    has_pos: true,
                    xpos: fr.pos[0],
                    ypos: fr.pos[1],
                    health_percent: 88,
                    mana_percent: 78,
                    tp_ready: true,
                    inventory_slugs: items,
                    ..Default::default()
                };
                let newly_cleared = camp_tracker.update(&geom, fr.clock, false, &self_hero, None);
                // Mark a camp cleared right as the pro leaves it so planner sees realistic camp state
                for &(vc, vci, _) in &camp_visits {
                    if vc + 5 == fr.clock {
                        camp_tracker.force_camp_status_for_test(vci, CampStatus::Cleared);
                    }
                }
                // Build realistic danger map from live enemies within 3200u of any zone
                let mut z_danger: Vec<(TacticalZoneId, f32)> = Vec::new();
                for &ep in &fr.enemies {
                    let ez = geom.locate_zone(ep[0], ep[1]);
                    z_danger.push((ez, 0.72));
                }
                let zstates = zone_states_with_danger(&z_danger);
                let profile =
                    HeroFarmProfile::build(Some(hero_id), &geom, &self_hero, &VecDeque::new());

                let t0 = std::time::Instant::now();
                let plan_opt = planner.update_with_context(
                    &geom,
                    fr.side,
                    fr.clock,
                    false,
                    &self_hero,
                    &profile,
                    &camp_tracker,
                    &newly_cleared,
                    &[],
                    &zstates,
                    RiskLevel::Safe,
                    &towers,
                    &fr.allies,
                    Some(&pos_rates),
                );
                agg_solve_us_sum += t0.elapsed().as_micros();
                agg_solve_calls += 1;

                if let Some(plan) = plan_opt {
                    if fr.clock >= 300 && plan.planned_at_clock != last_replan_clock {
                        replans += 1;
                        last_replan_clock = plan.planned_at_clock;
                    }
                    // Evaluate right before each real pro camp transition (`clock` is 2-6s before arriving)
                    while last_eval_visit_idx < camp_visits.len()
                        && camp_visits[last_eval_visit_idx].0 < fr.clock + 2
                    {
                        last_eval_visit_idx += 1;
                    }
                    if let Some(&(next_c, next_ci, next_z)) = camp_visits.get(last_eval_visit_idx) {
                        let dt_to_next = next_c - fr.clock;
                        if fr.clock >= 300
                            && (4..=10).contains(&dt_to_next)
                            && !plan.steps.is_empty()
                        {
                            let next_key = format!("camp:{next_ci}");
                            let next_key_m = format!("camp_next:{next_ci}");
                            case_transitions += 1;
                            if plan.steps[0].zone_id == next_z {
                                case_top1_z += 1;
                            }
                            if plan.steps.iter().take(3).any(|s| s.zone_id == next_z) {
                                case_top3_z += 1;
                            }
                            if plan
                                .steps
                                .iter()
                                .take(3)
                                .any(|s| s.node_key == next_key || s.node_key == next_key_m)
                            {
                                case_top3_c += 1;
                            }
                            last_eval_visit_idx += 1;
                        }
                    }
                }
            }

            let detected = planner.detected_role_style();
            if detected == expected_role {
                role_correct += 1;
            }
            let farm_mins =
                ((frames.last().map(|f| f.clock).unwrap_or(300) - 300).max(60) as f32) / 60.0;
            agg_farm_mins += farm_mins;
            agg_replans += replans;
            agg_camp_transitions += case_transitions;
            agg_top1_zone_hits += case_top1_z;
            agg_top3_zone_hits += case_top3_z;
            agg_top3_camp_hits += case_top3_c;
            let avg_leg = if case_legs.is_empty() {
                0.0
            } else {
                case_legs.iter().sum::<f32>() / case_legs.len() as f32
            };
            println!(
                "[{fname} build={build} {hero_cls}] role={:?} (exp={:?}) | visits={} tp_jumps={} avg_leg={:.0}u | replans/min={:.1} | evals={} top1_zone={:.0}% top3_zone={:.0}% top3_camp={:.0}%",
                detected,
                expected_role,
                camp_visits.len(),
                tp_jumps,
                avg_leg,
                replans as f32 / farm_mins,
                case_transitions,
                100.0 * case_top1_z as f32 / case_transitions.max(1) as f32,
                100.0 * case_top3_z as f32 / case_transitions.max(1) as f32,
                100.0 * case_top3_c as f32 / case_transitions.max(1) as f32,
            );
        }

        let avg_us = agg_solve_us_sum as f64 / agg_solve_calls.max(1) as f64;
        agg_pro_legs.sort_by(|a, b| a.total_cmp(b));
        let p50_leg = agg_pro_legs
            .get(agg_pro_legs.len() / 2)
            .copied()
            .unwrap_or(0.0);
        let p90_leg = agg_pro_legs
            .get((agg_pro_legs.len() * 9) / 10)
            .copied()
            .unwrap_or(0.0);
        println!("\n=== PRO 7.42a BENCHMARK SUMMARY ({total_cases} pro cores) ===");
        println!(
            "Role Auto-Detect: {role_correct}/{total_cases} ({:.0}%)",
            100.0 * role_correct as f32 / total_cases.max(1) as f32
        );
        println!(
            "Pro Camp-to-Camp Leg Distance: median={p50_leg:.0}u, p90={p90_leg:.0}u | Cross-map TP jumps={agg_tp_rotations}"
        );
        println!(
            "Planner Alignment ({agg_camp_transitions} transitions): Top-1 Zone={:.1}% | Top-3 Zone={:.1}% | Top-3 Exact Camp={:.1}%",
            100.0 * agg_top1_zone_hits as f32 / agg_camp_transitions.max(1) as f32,
            100.0 * agg_top3_zone_hits as f32 / agg_camp_transitions.max(1) as f32,
            100.0 * agg_top3_camp_hits as f32 / agg_camp_transitions.max(1) as f32,
        );
        println!(
            "MPC Replan Cadence: {:.1}/min | Avg Solve Latency: {avg_us:.0} us",
            agg_replans as f32 / agg_farm_mins.max(1.0)
        );
        assert!(total_cases >= 5, "expected >= 5 verified 7.42a pro cores");
        assert_eq!(
            role_correct, total_cases,
            "all pro Mid & Carry cores must auto-detect correct FarmRoleStyle"
        );
    }

    #[test]
    fn c2_value_model_skips_illusion_multi_and_offlane_and_runs_for_single_body_cores() {
        let geom = build_planner_test_geom();
        let tracker = CampStateTracker::new(geom.camps.len(), 720);
        let zstates = zone_states_with_danger(&[]);
        let towers = HashMap::new();

        // 1) Single-body SafeCarry (Juggernaut id=8) -> C2 runs and records non-zero latency
        let mut planner = FarmRoutePlanner::new(&geom);
        let jugg = SelfLiveHeroState {
            hero_id: Some(8),
            level: 14,
            alive: true,
            has_pos: true,
            xpos: -1150.0,
            ypos: -3600.0,
            health_percent: 95,
            mana_percent: 90,
            last_hits: 140,
            gpm: 620,
            tp_ready: true,
            inventory_slugs: vec!["power_treads".into(), "bfury".into()],
            ..Default::default()
        };
        let p_jugg = HeroFarmProfile::build(Some(8), &geom, &jugg, &VecDeque::new());
        let plan_jugg = planner
            .update_with_context(
                &geom,
                Side::Radiant,
                725,
                false,
                &jugg,
                &p_jugg,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                Some(&[0.94, 0.01, 0.05, 0.0, 0.0]),
            )
            .expect("jugg plan");
        assert!(plan_jugg.steps.len() <= MAX_ROUTE_STEPS);
        assert!(
            planner.last_gbdt_infer_us() > 0.0,
            "expected C2 GBDT terminal value to execute for single-body SafeCarry"
        );

        // 2) Illusion/multi-unit carry (Meepo id=82, TB id=109, PL id=12) -> isolated (`0.0 us`)
        for &ill_hid in &crate::farm_value_model::ILLUSION_MULTI_HERO_IDS {
            planner.reset();
            let hero = SelfLiveHeroState {
                hero_id: Some(ill_hid),
                level: 14,
                alive: true,
                has_pos: true,
                xpos: -1150.0,
                ypos: -3600.0,
                health_percent: 95,
                last_hits: 150,
                gpm: 680,
                tp_ready: true,
                ..Default::default()
            };
            let prof = HeroFarmProfile::build(Some(ill_hid), &geom, &hero, &VecDeque::new());
            let _ = planner.update_with_context(
                &geom,
                Side::Radiant,
                725,
                false,
                &hero,
                &prof,
                &tracker,
                &[],
                &[],
                &zstates,
                RiskLevel::Safe,
                &towers,
                &[],
                Some(&[0.90, 0.05, 0.05, 0.0, 0.0]),
            );
            assert_eq!(
                planner.last_gbdt_infer_us(),
                0.0,
                "illusion/multi hero_id={ill_hid} must bypass single-body GBDT terminal model"
            );
        }

        // 3) OfflaneCore (Axe id=2) -> keeps heuristic (`0.0 us`)
        planner.reset();
        let axe = SelfLiveHeroState {
            hero_id: Some(2),
            level: 13,
            alive: true,
            has_pos: true,
            xpos: -1150.0,
            ypos: -3600.0,
            health_percent: 95,
            last_hits: 100,
            gpm: 480,
            tp_ready: true,
            ..Default::default()
        };
        let p_axe = HeroFarmProfile::build(Some(2), &geom, &axe, &VecDeque::new());
        let _ = planner.update_with_context(
            &geom,
            Side::Radiant,
            725,
            false,
            &axe,
            &p_axe,
            &tracker,
            &[],
            &[],
            &zstates,
            RiskLevel::Safe,
            &towers,
            &[],
            Some(&[0.01, 0.01, 0.95, 0.02, 0.01]),
        );
        assert_eq!(
            planner.last_gbdt_infer_us(),
            0.0,
            "OfflaneCore must keep heuristic end_position_potential"
        );
    }
}
