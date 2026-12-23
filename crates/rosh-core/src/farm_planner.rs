//! Short-horizon `7.42a` farming route planner (Exact 1–2 Immediate Steps + Optional Next-Minute Anchor, <0.2ms).
//!
//! Because Dota 2 map state shifts rapidly beyond ~15–20 seconds, this planner deliberately
//! replaces 5-step Beam Search with:
//! - **Step 1 (0–15s)** & **Step 2 (15–30s)**: globally optimal exact 2-step short-horizon sequence
//!   respecting corridor path risk, wave consumption decay, ally-core competition, and `:52–:55` stacks.
//! - **Next-Minute Anchor (optional 1 dashed step)**: macro direction anchor for the next `:00`
//!   respawn / double-stack clear / timed 7.42a objective (Rune / Lotus / Wisdom).
//!
//! Directly consumes:
//! - `MapGeometry742a` + `FarmNavGraph` (real 7.42a camps, Home Jungle & Flooded evolution,
//!   Twin Gate shortcuts, Lotus Pools, Wisdom Shrines, Bounty Runes).
//! - `CampStateTracker` (live camp availability + self-clear observations).
//! - `LaneWaveForecaster` (fused minimap clash fronts + deterministic 30s wave arrivals).
//! - `HeroFarmProfile` (7.42a move speed, items, abilities, Ancient readiness, low-HP guard).
//! - `TacticalEngine` calibrated spatiotemporal `danger_score` and `smoke_risk`.

use crate::farm_graph::{camp_short_label, dist2d, FarmNavGraph, TpEstimate};
use crate::farm_state::{CampStateTracker, CampStatus};
use crate::hero_farm_profile::{FarmRoleStyle, HeroFarmProfile};
use crate::lane_forecast::{lane_zh_name, LaneSplineSampler, LaneWaveWindow};
use crate::map_data::{CampTier, MapGeometry742a, TacticalZoneId};
use crate::tactical_engine::{RiskLevel, ZoneDecisionState};
use crate::types::{SelfLiveHeroState, Side, TARGET_DOTA_PATCH};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Maximum immediate short-horizon steps (Step 1: 0–15s, Step 2: 15–30s).
pub const MAX_IMMEDIATE_STEPS: usize = 2;
/// Maximum macro next-minute anchor steps (rendered dashed on minimap).
pub const MAX_ANCHOR_STEPS: usize = 1;
pub const MAX_ROUTE_STEPS: usize = MAX_IMMEDIATE_STEPS + MAX_ANCHOR_STEPS;
const IMMEDIATE_HORIZON_SECS: f32 = 34.0;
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
    camp_idx: Option<usize>,
    /// Unique `(lane, wave_spawn_clock)` identity so intercept/clash/TP options for the SAME
    /// spawned wave cannot be double-counted while distinct 30s waves can chain cleanly.
    lane_wave_id: Option<(u8, i32)>,
    /// Seconds from `now` when this wave starts being consumed by allied creeps/tower (decay = 0
    /// if caught/intercepted on or before `wave_contact_sec`).
    wave_contact_sec: Option<f32>,
    /// True when this wave is crashing under a surviving allied tower (faster consumption decay).
    wave_under_tower: bool,
    earliest_sec: f32,
    latest_sec: f32,
    clear_secs: f32,
    expected_gold: f32,
    expected_xp: f32,
    strategic_bonus: f32,
    sustainability_penalty: f32,
    risk_score: f32,
    risk_penalty: f32,
    is_next_minute: bool,
    is_stack_action: bool,
    pull_second: Option<u8>,
    tp_estimate: Option<TpEstimate>,
}

#[derive(Debug, Clone)]
struct ImmediatePlanState {
    pos: [f32; 2],
    prev_dir: Option<[f32; 2]>,
    prev_leg_dist: f32,
    elapsed: f32,
    score: f32,
    used_camps_this_min: u64,
    stacked_camps_mask: u64,
    used_waves: [Option<(u8, i32)>; MAX_IMMEDIATE_STEPS],
    last_lane_visit_sec: [f32; 3],
    steps: Vec<FarmRouteStep>,
}

pub struct FarmRoutePlanner {
    nav: FarmNavGraph,
    lane_samplers: [LaneSplineSampler; 3],
    active_plan: Option<FarmRoutePlan>,
    last_replan_clock: i32,
    last_tick_clock: Option<i32>,
    last_self_pos: Option<[f32; 2]>,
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
        }
    }

    /// Clears locked route state (used when switching focused hero in spectator preview).
    pub fn reset(&mut self) {
        self.active_plan = None;
        self.last_replan_clock = -999;
        self.last_tick_clock = None;
        self.last_self_pos = None;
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

            let path_limit = if smoke_risk == RiskLevel::Critical {
                0.52
            } else {
                0.66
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
                } else if danger_breached && since_replan >= 1 {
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

        // 3. Exact Short-Horizon solve (1-2 immediate steps + optional next-minute anchor, <0.2ms).
        //    When no hard trigger fired, compare candidate vs locked route with ~1.7-1.8s
        //    stability hysteresis so routes adapt smoothly to player movement without flickering.
        let (mut candidate_plan, candidate_score) = self.solve_short_horizon_route(
            geom,
            ally_side,
            clock_time,
            self_pos,
            self_hero.tp_ready,
            &eff_profile,
            camp_tracker,
            lane_waves,
            zone_states,
            smoke_risk,
            tower_alive,
            ally_core_positions,
            preferred_step1_key.as_deref(),
            hard_reason.unwrap_or("动态位置优化"),
        );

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

                    // B. Opportunistic upgrade hysteresis: adopt a strictly better route (e.g.
                    //    TP-to-safe-wave, TP-to-triangle-ancients, rune window) after ~1.8s.
                    let locked_score = self.evaluate_locked_route_residual(
                        locked,
                        geom,
                        ally_side,
                        self_pos,
                        &eff_profile,
                        zone_states,
                        smoke_risk,
                        ally_core_positions,
                    );
                    let meaningful_upgrade = cand_first.node_key != locked_first.node_key
                        && candidate_score > locked_score + 65.0
                        && candidate_score > locked_score.max(0.0) * 1.15;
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
            self.step1_key = candidate_plan.steps.first().map(|s| s.node_key.clone());
            self.step1_min_dist = candidate_plan
                .steps
                .first()
                .map(|s| dist2d(self_pos, s.world_pos))
                .unwrap_or(f32::MAX);
            self.active_plan = Some(candidate_plan);
        } else if let Some(plan) = self.active_plan.as_mut() {
            // Smoothly refresh ETAs, numbering, risk scores, and summary without changing order
            let mut cur_pos = self_pos;
            let mut cur_t = 0.0f32;
            let mut sum_gold = 0.0f32;
            let mut sum_xp = 0.0f32;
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
                    } else {
                        let tr = self
                            .nav
                            .estimate_travel(cur_pos, step.world_pos, &eff_profile);
                        cur_t += tr.travel_secs;
                        step.via_tp = false;
                        step.tp_tower_uv = None;
                    }
                } else {
                    let tr = self
                        .nav
                        .estimate_travel(cur_pos, step.world_pos, &eff_profile);
                    cur_t += tr.travel_secs;
                    step.via_twin_gate = tr.via_twin_gate;
                    step.twin_gate_uvs = tr.gate_uvs;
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

    /// Evaluates the residual net utility of continuing `locked` from `self_pos` on the same
    /// scoring scale as `solve_short_horizon_route`, enabling apples-to-apples MPC hysteresis checks.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_locked_route_residual(
        &self,
        locked: &FarmRoutePlan,
        geom: &MapGeometry742a,
        ally_side: Side,
        self_pos: [f32; 2],
        profile: &HeroFarmProfile,
        zone_states: &[ZoneDecisionState],
        smoke_risk: RiskLevel,
        ally_core_positions: &[[f32; 2]],
    ) -> f32 {
        let walk_cost_per_sec = (8.5 * profile.clear_speed_factor.sqrt()).clamp(7.5, 13.5);
        let smoke_extra_pen = match smoke_risk {
            RiskLevel::Critical => 105.0,
            RiskLevel::Danger => 50.0,
            RiskLevel::Caution => 18.0,
            RiskLevel::Safe => 0.0,
        };
        let danger_of = |z: TacticalZoneId| -> f32 {
            zone_states
                .get(z.index())
                .map(|s| s.danger_score)
                .unwrap_or(0.25)
        };
        let max_allowed_danger = match smoke_risk {
            RiskLevel::Critical => 0.48,
            RiskLevel::Danger => 0.56,
            _ => 0.64,
        };
        let mut cur_pos = self_pos;
        let mut score = 0.0f32;
        for (depth, step) in locked.steps.iter().enumerate() {
            let discount = 0.87f32.powi(depth as i32);
            let tr = self.nav.estimate_travel(cur_pos, step.world_pos, profile);
            let travel_secs = if step.via_tp { 5.0 } else { tr.travel_secs };
            let zd = danger_of(step.zone_id);
            let path_risk = if step.via_tp {
                zd
            } else {
                estimate_path_risk(cur_pos, step.world_pos, tr, geom, &danger_of)
            };
            let corridor_excess = (path_risk - zd).max(0.0);
            let ally_comp = if step.kind == FarmStepKind::LaneWave {
                if ally_core_positions
                    .iter()
                    .any(|&ap| dist2d(ap, step.world_pos) <= 1650.0)
                {
                    130.0
                } else {
                    0.0
                }
            } else if ally_core_positions
                .iter()
                .any(|&ap| dist2d(ap, step.world_pos) <= 950.0)
            {
                48.0
            } else {
                0.0
            };
            let risk_pen = zd.powf(1.65) * 215.0
                + smooth_smoke_pen(zd, smoke_extra_pen)
                + corridor_excess.powf(1.25) * 170.0
                + path_risk.powf(1.8) * 55.0;
            let long_walk_pen = if step.via_tp {
                if profile.has_travel_boots {
                    44.0
                } else {
                    118.0
                }
            } else {
                (travel_secs - 5.5).max(0.0).powi(2) * 3.0
            };
            let leg_dist = dist2d(cur_pos, step.world_pos);
            let step1_prox_adj = if depth == 0 && !step.via_tp && !step.via_twin_gate {
                if leg_dist <= CORE_LOCAL_STEP1_RADIUS {
                    ((CORE_LOCAL_STEP1_RADIUS - leg_dist) / CORE_LOCAL_STEP1_RADIUS) * 58.0
                } else {
                    -((leg_dist - CORE_LOCAL_STEP1_RADIUS) / 1000.0) * 32.0
                }
            } else {
                0.0
            };
            let net_val = step.expected_gold + 0.35 * step.expected_xp
                - risk_pen
                - ally_comp
                - travel_secs * walk_cost_per_sec
                - long_walk_pen;
            let step_time = (travel_secs + step.clear_secs).max(2.0);
            let gpm_rate = (net_val / (step_time + 2.5)).clamp(-25.0, 48.0);
            score += discount * (net_val * 0.72 + gpm_rate * 5.2 + step1_prox_adj);
            cur_pos = step.world_pos;
        }
        score + end_position_potential(cur_pos, geom, ally_side, &danger_of, max_allowed_danger)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_short_horizon_route(
        &self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        self_pos: [f32; 2],
        tp_ready: bool,
        profile: &HeroFarmProfile,
        camp_tracker: &CampStateTracker,
        lane_waves: &[LaneWaveWindow],
        zone_states: &[ZoneDecisionState],
        smoke_risk: RiskLevel,
        tower_alive: &HashMap<String, bool>,
        ally_core_positions: &[[f32; 2]],
        preferred_step1_key: Option<&str>,
        replan_reason: &str,
    ) -> (FarmRoutePlan, f32) {
        let minute_bucket = clock_time / 60;
        let secs_into_min = (clock_time % 60) as f32;
        let secs_to_respawn = (60.0 - secs_into_min).max(1.0);
        // Continuous rolling 75s horizon so routes naturally bridge across `:00` respawns
        // rather than hitting a hard wall at the minute boundary.
        let horizon_secs = 75.0f32;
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
        let early_laning = clock_time < 420; // First 7 minutes: stay strictly hyper-local to current lane
        let max_allowed_danger = match smoke_risk {
            RiskLevel::Critical => 0.48,
            RiskLevel::Danger => 0.56,
            _ => 0.64,
        };
        let smoke_extra_pen = match smoke_risk {
            RiskLevel::Critical => 105.0,
            RiskLevel::Danger => 50.0,
            RiskLevel::Caution => 18.0,
            RiskLevel::Safe => 0.0,
        };

        let danger_of = |z: TacticalZoneId| -> f32 {
            zone_states
                .get(z.index())
                .map(|s| s.danger_score)
                .unwrap_or(0.25)
        };

        // Strict enemy-territory guard: never send a player trekking from their own half into enemy
        // jungle/triangle. Enemy-side camps are only considered after 10:00 when ALREADY nearby
        // (invading/pushing) and confirmed low-risk with no smoke alert.
        let enemy_side_allowed = |zone_id: TacticalZoneId, pos: [f32; 2], zd: f32| -> Option<f32> {
            if zone_id.owner_side() != Some(enemy_side) {
                return Some(0.0);
            }
            if clock_time < 600 || smoke_risk != RiskLevel::Safe {
                return None;
            }
            if zd >= 0.36 || dist2d(self_pos, pos) > 3100.0 {
                return None;
            }
            Some(85.0 + zd * 140.0)
        };

        let mut candidates: Vec<CandidateNode> = Vec::with_capacity(48);

        // --------------------------------------------------------------------
        // A. Current-minute available 7.42a neutral camps
        // --------------------------------------------------------------------
        for (idx, camp) in geom.camps.iter().enumerate() {
            if !camp_tracker.is_available_now(idx) {
                continue;
            }
            if camp.zone_id == enemy_base {
                continue;
            }
            let z_danger = danger_of(camp.zone_id);
            if z_danger >= max_allowed_danger {
                continue;
            }
            let camp_pos = [camp.world_x, camp.world_y];
            let Some(invasion_pen) = enemy_side_allowed(camp.zone_id, camp_pos, z_danger) else {
                continue;
            };
            let tier = camp.effective_tier(clock_time);
            // Ancient camps are a hard capability gate.  A high raw bounty must not
            // tempt a low-level or low-HP hero into a camp that the profile has
            // explicitly marked as unsafe or inefficient.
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
            let gold = raw_g * conf_mult * stack_bounty_mult;
            let xp = raw_x * conf_mult * stack_bounty_mult;
            let midas_bonus = if profile.has_midas && tier == CampTier::Large {
                26.0
            } else {
                0.0
            };
            let home_bonus = if camp.zone_id.owner_side() == Some(ally_side) {
                16.0
            } else {
                0.0
            };
            let stack_priority_bonus = if stack_cnt >= 2 {
                24.0 * (stack_cnt - 1) as f32
            } else {
                0.0
            };
            let role_camp_adj = match profile.role_style {
                FarmRoleStyle::MidTempo => {
                    let d_mid = dist2d(
                        camp_pos,
                        geom.zones[TacticalZoneId::MidRiver.index()].center_world,
                    );
                    if clock_time < 600 && d_mid > 3800.0 {
                        -26.0
                    } else if d_mid <= 3200.0 {
                        12.0
                    } else {
                        0.0
                    }
                }
                FarmRoleStyle::SafeCarry => {
                    if tier == CampTier::Ancient
                        || matches!(camp.origin, crate::map_data::CampOrigin::Flooded { .. })
                            && matches!(tier, CampTier::Large | CampTier::Ancient)
                    {
                        16.0
                    } else {
                        0.0
                    }
                }
                FarmRoleStyle::OfflaneCore => {
                    if matches!(
                        camp.zone_id,
                        TacticalZoneId::RadiantTriangle
                            | TacticalZoneId::DireTriangle
                            | TacticalZoneId::RadiantOffOuter
                            | TacticalZoneId::DireOffOuter
                            | TacticalZoneId::RiverFloodedMid
                    ) {
                        14.0
                    } else {
                        0.0
                    }
                }
            };
            // Soft competition penalty when an allied Pos 1/2/3 core is already clearing this camp
            // (Pos 4/5 supports are excluded from `ally_core_positions`).
            let ally_core_camp_pen = if ally_core_positions
                .iter()
                .any(|&ap| dist2d(ap, camp_pos) <= 950.0)
            {
                48.0
            } else {
                0.0
            };
            let risk_pen = z_danger.powf(1.65) * 215.0
                + invasion_pen
                + ally_core_camp_pen
                + smooth_smoke_pen(z_danger, smoke_extra_pen);

            let kind = if tier == CampTier::Ancient {
                FarmStepKind::AncientCamp
            } else {
                FarmStepKind::NeutralCamp
            };
            let clear_secs = profile.clear_secs_for_camp(tier) * stack_clear_mult;
            let early_large_pen = if early_laning && tier == CampTier::Large && clear_secs > 12.0 {
                44.0
            } else {
                0.0
            };
            let base_lbl = camp_short_label(camp.zone_id, tier, camp.origin);
            let label_zh = if stack_cnt >= 2 {
                format!("{stack_cnt}层{base_lbl}")
            } else {
                base_lbl.clone()
            };
            candidates.push(CandidateNode {
                kind,
                node_key: format!("camp:{idx}"),
                label_zh: label_zh.clone(),
                world_pos: camp_pos,
                uv: camp.uv,
                zone_id: camp.zone_id,
                camp_idx: Some(idx),
                lane_wave_id: None,
                wave_contact_sec: None,
                wave_under_tower: false,
                earliest_sec: 0.0,
                latest_sec: (secs_to_respawn - 1.5).max(1.0),
                clear_secs,
                expected_gold: gold,
                expected_xp: xp,
                strategic_bonus: midas_bonus + home_bonus + stack_priority_bonus + role_camp_adj,
                sustainability_penalty: profile.camp_sustainability_penalty(tier) + early_large_pen,
                risk_score: z_danger,
                risk_penalty: risk_pen,
                is_next_minute: false,
                is_stack_action: false,
                pull_second: Some(camp.pull_second),
                tp_estimate: None,
            });

            // Explicit priority Stack-Pull candidate during `:38..:56` for nearby Ancient & Large
            // camps (user preference: prioritize Ancient and Large stack prompts; Small/Medium
            // never waits around just to stack).
            if clock_time >= 100
                && (4.0..=22.0).contains(&secs_to_respawn)
                && matches!(tier, CampTier::Ancient | CampTier::Large)
                && camp.zone_id.owner_side() != Some(enemy_side)
                && dist2d(self_pos, camp_pos) <= 2600.0
            {
                let pull_from_now = camp.pull_second as f32 - secs_into_min;
                if (-1.5..=16.0).contains(&pull_from_now) {
                    let stack_strat = if tier == CampTier::Ancient {
                        78.0
                    } else {
                        52.0
                    } + if profile.role_style == FarmRoleStyle::SafeCarry {
                        14.0
                    } else {
                        0.0
                    };
                    candidates.push(CandidateNode {
                        kind: FarmStepKind::StackCamp,
                        node_key: format!("stack:{idx}"),
                        label_zh: format!("屯{base_lbl}(:{})", camp.pull_second),
                        world_pos: camp_pos,
                        uv: camp.uv,
                        zone_id: camp.zone_id,
                        camp_idx: Some(idx),
                        lane_wave_id: None,
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: (pull_from_now - 2.0).max(0.0),
                        latest_sec: (pull_from_now + 1.5).max(0.5),
                        clear_secs: 3.0,
                        expected_gold: gold * 0.45,
                        expected_xp: xp * 0.35,
                        strategic_bonus: stack_strat + home_bonus,
                        sustainability_penalty: 0.0,
                        risk_score: z_danger,
                        risk_penalty: risk_pen * 0.85,
                        is_next_minute: false,
                        is_stack_action: true,
                        pull_second: Some(camp.pull_second),
                        tp_estimate: None,
                    });
                }
            }
        }

        // --------------------------------------------------------------------
        // B. Next-minute freshly respawned camps (continuous rolling bridge when <= 42s remain)
        // --------------------------------------------------------------------
        if secs_to_respawn <= 42.0 && clock_time >= 20 {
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
                    enemy_side_allowed(c.zone_id, cpos, zd)?;
                    let d = dist2d(self_pos, cpos);
                    if d > 6800.0 {
                        return None;
                    }
                    Some((idx, d + zd * 4000.0))
                })
                .collect();
            next_camps.sort_by(|a, b| a.1.total_cmp(&b.1));
            for (idx, _) in next_camps.into_iter().take(12) {
                let camp = &geom.camps[idx];
                let tier = camp.effective_tier(next_clock);
                if tier == CampTier::Ancient && !profile.can_farm_ancients {
                    continue;
                }
                let (gold, xp) = camp.expected_bounty_at(next_clock, camp.avg_creep_count);
                let z_danger = danger_of(camp.zone_id);
                let cpos = [camp.world_x, camp.world_y];
                let invasion_pen = enemy_side_allowed(camp.zone_id, cpos, z_danger).unwrap_or(90.0);
                let risk_pen = z_danger.powf(1.65) * 215.0
                    + invasion_pen
                    + smooth_smoke_pen(z_danger, smoke_extra_pen);
                let kind = if tier == CampTier::Ancient {
                    FarmStepKind::AncientCamp
                } else {
                    FarmStepKind::NeutralCamp
                };
                candidates.push(CandidateNode {
                    kind,
                    node_key: format!("camp_next:{idx}"),
                    label_zh: camp_short_label(camp.zone_id, tier, camp.origin),
                    world_pos: cpos,
                    uv: camp.uv,
                    zone_id: camp.zone_id,
                    camp_idx: Some(idx),
                    lane_wave_id: None,
                    wave_contact_sec: None,
                    wave_under_tower: false,
                    earliest_sec: secs_to_respawn + 0.5,
                    latest_sec: horizon_secs,
                    clear_secs: profile.clear_secs_for_camp(tier),
                    expected_gold: gold * 0.92,
                    expected_xp: xp * 0.92,
                    strategic_bonus: 10.0,
                    sustainability_penalty: profile.camp_sustainability_penalty(tier),
                    risk_score: z_danger,
                    risk_penalty: risk_pen,
                    is_next_minute: true,
                    is_stack_action: false,
                    pull_second: None,
                    tp_estimate: None,
                });
            }
        }

        // --------------------------------------------------------------------
        // C. Fused 7.42a Lane Creep Wave Windows (walkable candidates first)
        // --------------------------------------------------------------------
        let mut tp_wave_defer: Vec<(&LaneWaveWindow, f32, f32, String)> = Vec::new();
        for w in lane_waves {
            if w.zone_id == enemy_base {
                continue;
            }
            let z_danger = danger_of(w.zone_id);
            if z_danger >= max_allowed_danger {
                continue;
            }
            let ally_core_contesting = ally_core_positions
                .iter()
                .any(|&ap| dist2d(ap, w.world_pos) <= 1650.0);

            // Don't lure across the entire map into deep enemy-side waves when unsafe
            let wave_invasion_pen = if w.zone_id.owner_side() == Some(enemy_side) {
                if dist2d(self_pos, w.world_pos) > 3600.0 || z_danger >= 0.42 {
                    continue;
                }
                65.0 + z_danger * 130.0
            } else {
                0.0
            };
            let risk_pen = z_danger.powf(1.65) * 235.0
                + wave_invasion_pen
                + smooth_smoke_pen(z_danger, smoke_extra_pen);
            let role_wave_bonus = match profile.role_style {
                FarmRoleStyle::MidTempo => {
                    if w.lane == 1 && clock_time < 780 {
                        22.0
                    } else {
                        8.0
                    }
                }
                FarmRoleStyle::SafeCarry => 10.0,
                FarmRoleStyle::OfflaneCore => 10.0,
            };
            let push_bonus = if ally_core_contesting {
                0.0
            } else {
                role_wave_bonus
                    + if w.is_flagbearer { 10.0 } else { 0.0 }
                    + if w.threatens_ally_tower { 16.0 } else { 0.0 }
            };
            let wave_mult = if ally_core_contesting { 0.35 } else { 1.0 };
            let label = if w.is_upcoming {
                format!("{}下波线", lane_zh_name(w.lane))
            } else {
                format!("{}兵线", lane_zh_name(w.lane))
            };
            // Contact time when allied creeps/tower begin consuming this enemy wave:
            // already-clashing waves start decaying immediately (`0.0s`); marching waves start
            // decaying only once they reach the clash/tower point (`earliest_arrive_sec`).
            let contact_sec = if w.is_upcoming {
                w.earliest_arrive_sec + 2.0
            } else {
                0.0
            };
            candidates.push(CandidateNode {
                kind: FarmStepKind::LaneWave,
                node_key: format!("lane:{}:{}", w.lane, w.wave_spawn_clock),
                label_zh: label.clone(),
                world_pos: w.world_pos,
                uv: w.uv,
                zone_id: w.zone_id,
                camp_idx: None,
                lane_wave_id: Some((w.lane, w.wave_spawn_clock)),
                wave_contact_sec: Some(contact_sec),
                wave_under_tower: w.threatens_ally_tower,
                earliest_sec: w.earliest_arrive_sec,
                latest_sec: w.latest_arrive_sec,
                clear_secs: profile.clear_secs_for_lane_wave(),
                expected_gold: w.expected_gold * wave_mult,
                expected_xp: w.expected_xp * wave_mult,
                strategic_bonus: push_bonus,
                sustainability_penalty: profile.low_hp_caution * 14.0,
                risk_score: z_danger,
                risk_penalty: risk_pen,
                is_next_minute: w.earliest_arrive_sec >= secs_to_respawn,
                is_stack_action: false,
                pull_second: None,
                tp_estimate: None,
            });

            // Dynamic path-intercept option for already-spawned enemy waves marching down from
            // enemy highground along the 7.42a spline (325 u/s): if the hero can safely meet the
            // wave BEFORE it reaches allied creeps/tower, 100% of the wave gold/XP is captured
            // with zero creep/tower consumption loss!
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
                    {
                        if let Some(int_inv_pen) =
                            enemy_side_allowed(int_zone, int_world, int_danger)
                        {
                            let int_risk_pen = int_danger.powf(1.65) * 235.0
                                + int_inv_pen
                                + smooth_smoke_pen(int_danger, smoke_extra_pen);
                            candidates.push(CandidateNode {
                                kind: FarmStepKind::LaneWave,
                                node_key: format!("lane_int:{}:{}", w.lane, w.wave_spawn_clock),
                                label_zh: format!("迎{}线", lane_zh_name(w.lane)),
                                world_pos: int_world,
                                uv: geom.overview.world_to_uv(int_world[0], int_world[1]),
                                zone_id: int_zone,
                                camp_idx: None,
                                lane_wave_id: Some((w.lane, w.wave_spawn_clock)),
                                // Intercepted in lane BEFORE allied creeps/tower touch it -> no decay
                                // until the wave would actually reach `stop_p`.
                                wave_contact_sec: Some(eta_meet + 1.5),
                                wave_under_tower: false,
                                earliest_sec: (t_int - 1.5).max(0.0),
                                latest_sec: (t_int + 10.0).min(horizon_secs),
                                clear_secs: profile.clear_secs_for_lane_wave(),
                                expected_gold: w.expected_gold,
                                expected_xp: w.expected_xp,
                                strategic_bonus: push_bonus,
                                sustainability_penalty: profile.low_hp_caution * 14.0,
                                risk_score: int_danger,
                                risk_penalty: int_risk_pen,
                                is_next_minute: t_int >= secs_to_respawn,
                                is_stack_action: false,
                                pull_second: None,
                                tp_estimate: None,
                            });
                        }
                    }
                }
            }

            if tp_ready
                && !ally_core_contesting
                && clock_time >= 360
                && smoke_risk != RiskLevel::Critical
                && z_danger < 0.36
                && w.zone_id.owner_side() != Some(enemy_side)
            {
                tp_wave_defer.push((w, z_danger, risk_pen, label));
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
                    || c.sustainability_penalty >= 90.0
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
                wait <= 4.5 && (tr.travel_secs + wait + c.clear_secs) <= horizon_secs + 5.0
            });

        // --------------------------------------------------------------------
        // C2. Gated TP Candidates (Exact 3 Triggers, Pos 1/2/3 Guard, Ignore Pos 4/5):
        //   1) Foot-side (<= 1800u) is empty -> TP to safe cross-map wave
        //   2) Safe big wave crashing onto / threatening allied tower -> TP to defend & farm
        //   3) Allied Triangle Ancients (when foot-side empty OR stacked >= 2) -> TP Outpost/T2
        // --------------------------------------------------------------------
        for (w, z_danger, risk_pen, label) in tp_wave_defer {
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
                let tower_def_bonus = if w.threatens_ally_tower { 36.0 } else { 0.0 };
                let flag_bonus = if w.is_flagbearer { 14.0 } else { 0.0 };
                candidates.push(CandidateNode {
                    kind: FarmStepKind::LaneWave,
                    node_key: format!("lane_tp:{}:{}", w.lane, w.wave_spawn_clock),
                    label_zh: format!("TP{label}"),
                    world_pos: w.world_pos,
                    uv: w.uv,
                    zone_id: w.zone_id,
                    camp_idx: None,
                    lane_wave_id: Some((w.lane, w.wave_spawn_clock)),
                    wave_contact_sec: Some(if w.is_upcoming {
                        w.earliest_arrive_sec + 2.0
                    } else {
                        0.0
                    }),
                    wave_under_tower: w.threatens_ally_tower,
                    earliest_sec: w.earliest_arrive_sec,
                    latest_sec: w.latest_arrive_sec,
                    clear_secs: profile.clear_secs_for_lane_wave(),
                    expected_gold: w.expected_gold,
                    expected_xp: w.expected_xp,
                    strategic_bonus: 22.0 + tower_def_bonus + flag_bonus,
                    sustainability_penalty: profile.low_hp_caution * 14.0,
                    risk_score: z_danger,
                    risk_penalty: risk_pen,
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
                let alive_tri_camps = geom
                    .camps
                    .iter()
                    .enumerate()
                    .filter(|&(i, c)| {
                        c.zone_id == ally_triangle && camp_tracker.is_available_now(i)
                    })
                    .count();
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
                    // When foot-side already has live farm, only interrupt for a stacked Ancient;
                    // when foot-side is empty, any live Triangle Ancient is eligible.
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
                        let pair_bonus = if alive_tri_camps >= 2 { 24.0 } else { 0.0 };
                        let stack_bonus = if stack_cnt >= 2 {
                            32.0 * (stack_cnt - 1) as f32
                        } else {
                            0.0
                        };
                        candidates.push(CandidateNode {
                            kind: FarmStepKind::AncientCamp,
                            node_key: format!("camp_tp:{idx}"),
                            label_zh: lbl,
                            world_pos: camp_pos,
                            uv: camp.uv,
                            zone_id: camp.zone_id,
                            camp_idx: Some(idx),
                            lane_wave_id: None,
                            wave_contact_sec: None,
                            wave_under_tower: false,
                            earliest_sec: 0.0,
                            latest_sec: (secs_to_respawn - 1.5).max(1.0),
                            clear_secs,
                            expected_gold: gold,
                            expected_xp: xp,
                            strategic_bonus: 20.0 + pair_bonus + stack_bonus,
                            sustainability_penalty: profile.camp_sustainability_penalty(tier),
                            risk_score: tri_danger,
                            risk_penalty: tri_danger.powf(1.65) * 215.0
                                + smooth_smoke_pen(tri_danger, smoke_extra_pen),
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
        // D. Opportunistic nearby 7.42a timed objectives (Water/Power Runes, Lotus, Wisdom, Bounty)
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
            smoke_extra_pen,
            profile,
            &danger_of,
        );

        // Cap candidate pool to 64 (bitmask width) prioritizing proximity + net value
        if candidates.len() > 64 {
            candidates.sort_by(|a, b| {
                let sa = a.expected_gold + 0.35 * a.expected_xp
                    - a.risk_penalty
                    - dist2d(self_pos, a.world_pos) * 0.065;
                let sb = b.expected_gold + 0.35 * b.expected_xp
                    - b.risk_penalty
                    - dist2d(self_pos, b.world_pos) * 0.065;
                sb.total_cmp(&sa)
            });
            candidates.truncate(64);
        }

        // --------------------------------------------------------------------
        // E. Exact Short-Horizon Solver: Optimal 1-2 Immediate Steps (0..34s)
        //    + Optional Single Next-Minute Macro Anchor (dashed `is_next_minute = true`)
        //    Eliminates wasted steps 3-5 that invalidate whenever Dota 2 map state shifts >15s.
        // --------------------------------------------------------------------
        let has_near_step1 = !in_ally_base
            && !has_core_local_step1
            && candidates.iter().any(|c| {
                if c.is_next_minute
                    || c.is_stack_action
                    || c.earliest_sec > 7.5
                    || c.tp_estimate.is_some()
                    || c.sustainability_penalty >= 90.0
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
                wait <= 7.5
                    && (tr.travel_secs + wait + c.clear_secs) <= IMMEDIATE_HORIZON_SECS + 6.0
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
        let max_next_leg_dist = if early_laning { 2300.0 } else { 2650.0 };
        let max_next_leg_secs = if early_laning { 7.5 } else { 9.0 };
        let walk_cost_per_sec = (8.5 * profile.clear_speed_factor.sqrt()).clamp(7.5, 13.5);

        // Helper closure: evaluate transitioning from `st` to candidate `ci` at immediate `depth` (0 or 1).
        let eval_immediate_step = |st: &ImmediatePlanState,
                                   depth: usize,
                                   ci: usize,
                                   visited_step1: Option<usize>|
         -> Option<ImmediatePlanState> {
            let cand = &candidates[ci];
            if visited_step1 == Some(ci) {
                return None;
            }
            // Immediate steps never consume next-minute anchors unless nothing is available right now
            // and `:00` respawn is imminent (<= 10s).
            if cand.is_next_minute
                && !(depth == 0 && secs_to_respawn <= 10.0 && !has_core_local_step1)
            {
                return None;
            }
            // TP candidates are only valid on Step 1 (one TP scroll per rotation)
            if cand.tp_estimate.is_some() && depth > 0 {
                return None;
            }
            if let Some(cidx) = cand.camp_idx {
                if !cand.is_next_minute
                    && cidx < 64
                    && (st.used_camps_this_min & (1u64 << cidx)) != 0
                {
                    return None;
                }
            }
            if let Some(wid) = cand.lane_wave_id {
                if st.used_waves.contains(&Some(wid)) {
                    return None;
                }
            }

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
                let post_tp_tr = self
                    .nav
                    .estimate_travel(tp.tower_world, cand.world_pos, profile);
                let pr = estimate_path_risk(
                    tp.tower_world,
                    cand.world_pos,
                    post_tp_tr,
                    geom,
                    &danger_of,
                );
                (
                    tp.total_secs,
                    false,
                    None,
                    true,
                    Some(tp.tower_uv),
                    tp.opportunity_cost_gold,
                    dist2d(tp.tower_world, cand.world_pos),
                    pr,
                )
            } else {
                let travel = self.nav.estimate_travel(st.pos, cand.world_pos, profile);
                let ld = dist2d(st.pos, cand.world_pos);
                if travel.via_twin_gate {
                    if (depth == 0 && has_core_local_step1)
                        || cand.risk_score >= 0.35
                        || travel.travel_secs > 14.0
                    {
                        return None;
                    }
                } else if depth == 0 {
                    let (eff_max_d, eff_max_s) =
                        if cand.is_stack_action || cand.kind == FarmStepKind::Objective {
                            (max_step1_dist.max(2450.0), max_step1_secs.max(8.5))
                        } else {
                            (max_step1_dist, max_step1_secs)
                        };
                    if ld > eff_max_d || travel.travel_secs > eff_max_s {
                        return None;
                    }
                } else if ld > max_next_leg_dist || travel.travel_secs > max_next_leg_secs {
                    return None;
                }
                let pr = estimate_path_risk(st.pos, cand.world_pos, travel, geom, &danger_of);
                (
                    travel.travel_secs,
                    travel.via_twin_gate,
                    travel.gate_uvs,
                    false,
                    None,
                    0.0,
                    ld,
                    pr,
                )
            };

            let raw_arrive = st.elapsed + travel_secs;
            if raw_arrive > cand.latest_sec {
                return None;
            }
            let wait_secs = (cand.earliest_sec - raw_arrive).max(0.0);
            let max_wait = if cand.is_next_minute {
                10.0
            } else if cand.is_stack_action {
                6.5
            } else {
                7.5
            };
            if wait_secs > max_wait {
                return None;
            }
            let start_sec = raw_arrive + wait_secs;
            if depth == 0 && start_sec > 24.0 && !in_ally_base {
                return None;
            }
            if depth > 0 && start_sec > IMMEDIATE_HORIZON_SECS {
                return None;
            }

            if let Some((lane, _)) = cand.lane_wave_id {
                if start_sec < st.last_lane_visit_sec[lane as usize] + 18.0 {
                    return None;
                }
            }

            let mut step_kind = cand.kind;
            let mut step_label = cand.label_zh.clone();
            let mut step_clear = cand.clear_secs;
            let mut step_gold = cand.expected_gold;
            let mut step_xp = cand.expected_xp;
            let mut stack_bonus = 0.0f32;
            let mut stack_second: Option<u8> = if cand.is_stack_action {
                cand.pull_second
            } else {
                None
            };
            let mut did_stack_camp: Option<usize> = if cand.is_stack_action {
                cand.camp_idx
            } else {
                None
            };

            // Real Dota 2 wave consumption physics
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

            // Zero-wait opportunistic stack conversion when arriving right on `:pull_s`
            if !cand.is_stack_action && !cand.is_next_minute {
                if let Some(pull_s) = cand.pull_second {
                    let arr_sec_of_min =
                        ((clock_time as f32 + start_sec).round() as i32).rem_euclid(60) as u8;
                    let time_left_before_00 = secs_to_respawn - start_sec;
                    if wait_secs <= 0.5
                        && arr_sec_of_min >= pull_s.saturating_sub(1)
                        && arr_sec_of_min <= (pull_s + 1).min(56)
                        && time_left_before_00 < cand.clear_secs + 1.0
                    {
                        step_kind = FarmStepKind::StackCamp;
                        step_label = format!("屯{}(:{pull_s})", cand.label_zh);
                        step_clear = 3.0;
                        stack_bonus = 0.45 * cand.expected_gold + 0.16 * cand.expected_xp;
                        step_gold = cand.expected_gold * 0.45;
                        step_xp = cand.expected_xp * 0.35;
                        stack_second = Some(pull_s);
                        did_stack_camp = cand.camp_idx;
                    }
                }
            }

            let finish_sec = start_sec + step_clear;
            if finish_sec > IMMEDIATE_HORIZON_SECS + 16.0 && !in_ally_base {
                return None;
            }

            let spill_pen = if !cand.is_next_minute
                && step_kind != FarmStepKind::StackCamp
                && cand.camp_idx.is_some()
                && finish_sec > secs_to_respawn + 1.0
            {
                32.0
            } else {
                0.0
            };

            let long_walk_pen = if via_tp {
                0.0
            } else {
                (travel_secs - 5.5).max(0.0).powi(2) * 3.0
            };

            let cur_dir = if !via_twin_gate && !via_tp && leg_dist > 250.0 {
                Some([
                    (cand.world_pos[0] - st.pos[0]) / leg_dist,
                    (cand.world_pos[1] - st.pos[1]) / leg_dist,
                ])
            } else {
                None
            };
            let flow_adj = match (st.prev_dir, cur_dir) {
                (Some(pd), Some(cd)) => {
                    let dot = pd[0] * cd[0] + pd[1] * cd[1];
                    if dot > 0.25 {
                        12.0 * dot
                    } else if dot < -0.45 && leg_dist > 1400.0 && st.prev_leg_dist > 1200.0 {
                        -28.0 * (-dot)
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };

            let skip_camp_pen = if !via_twin_gate && !via_tp && leg_dist > 1300.0 {
                let skipped = candidates.iter().enumerate().any(|(oi, other)| {
                    oi != ci
                        && visited_step1 != Some(oi)
                        && other.camp_idx.is_some()
                        && !other.is_next_minute
                        && !other.is_stack_action
                        && other.sustainability_penalty < 80.0
                        && other.risk_score < 0.45
                        && point_is_on_the_way(st.pos, cand.world_pos, other.world_pos)
                });
                if skipped {
                    56.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let corridor_excess = (path_risk - cand.risk_score).max(0.0);
            let path_risk_pen = corridor_excess.powf(1.25) * 170.0 + path_risk.powf(1.8) * 55.0;

            let step1_prox_adj = if depth == 0 && !via_tp && !via_twin_gate {
                if leg_dist <= CORE_LOCAL_STEP1_RADIUS {
                    ((CORE_LOCAL_STEP1_RADIUS - leg_dist) / CORE_LOCAL_STEP1_RADIUS) * 58.0
                } else {
                    -((leg_dist - CORE_LOCAL_STEP1_RADIUS) / 1000.0) * 32.0
                }
            } else {
                0.0
            };
            let continuity_bonus = if depth == 0
                && preferred_step1_key == Some(cand.node_key.as_str())
                && leg_dist <= 2200.0
            {
                16.0
            } else {
                0.0
            };

            let wait_cost = if cand.is_stack_action {
                wait_secs * 5.0
            } else {
                wait_secs * 10.5
            };
            let net_val =
                step_gold + 0.35 * step_xp + cand.strategic_bonus + stack_bonus + flow_adj
                    - cand.sustainability_penalty
                    - cand.risk_penalty
                    - path_risk_pen
                    - tp_opp_cost
                    - spill_pen
                    - skip_camp_pen
                    - travel_secs * walk_cost_per_sec
                    - long_walk_pen
                    - wait_cost;
            let step_time = (travel_secs + wait_secs + step_clear).max(2.0);
            let gpm_rate = (net_val / (step_time + 2.5)).clamp(-25.0, 48.0);
            let discount = 0.87f32.powi(depth as i32);
            let step_utility =
                discount * (net_val * 0.72 + gpm_rate * 5.2 + step1_prox_adj + continuity_bonus);

            if step_utility <= 4.0 && depth > 0 {
                return None;
            }

            let mut new_steps = st.steps.clone();
            new_steps.push(FarmRouteStep {
                step_index: (depth + 1) as u8,
                kind: step_kind,
                node_key: cand.node_key.clone(),
                label_zh: step_label,
                world_pos: cand.world_pos,
                uv: cand.uv,
                zone_id: cand.zone_id,
                eta_secs: start_sec,
                clear_secs: step_clear,
                is_next_minute: cand.is_next_minute,
                via_twin_gate,
                twin_gate_uvs: gate_uvs,
                via_tp,
                tp_tower_uv,
                expected_gold: step_gold,
                expected_xp: step_xp,
                risk_score: cand.risk_score.max(path_risk),
                stack_second,
            });

            let mut used_waves = st.used_waves;
            let mut lane_visit = st.last_lane_visit_sec;
            if let Some((lane, spawn_clk)) = cand.lane_wave_id {
                if let Some(slot) = used_waves.iter_mut().find(|s| s.is_none()) {
                    *slot = Some((lane, spawn_clk));
                }
                lane_visit[lane as usize] = start_sec;
            }
            let mut used_camps = st.used_camps_this_min;
            if let Some(cidx) = cand.camp_idx {
                if !cand.is_next_minute && cidx < 64 {
                    used_camps |= 1u64 << cidx;
                }
            }
            let mut stacked_mask = st.stacked_camps_mask;
            if let Some(scidx) = did_stack_camp {
                if scidx < 64 {
                    stacked_mask |= 1u64 << scidx;
                }
            }

            Some(ImmediatePlanState {
                pos: cand.world_pos,
                prev_dir: cur_dir.or(st.prev_dir),
                prev_leg_dist: leg_dist,
                elapsed: finish_sec,
                score: st.score + step_utility,
                used_camps_this_min: used_camps,
                stacked_camps_mask: stacked_mask,
                used_waves,
                last_lane_visit_sec: lane_visit,
                steps: new_steps,
            })
        };

        let root_state = ImmediatePlanState {
            pos: self_pos,
            prev_dir: None,
            prev_leg_dist: 0.0,
            elapsed: 0.0,
            score: 0.0,
            used_camps_this_min: 0,
            stacked_camps_mask: 0,
            used_waves: [None; MAX_IMMEDIATE_STEPS],
            last_lane_visit_sec: [-100.0; 3],
            steps: Vec::new(),
        };

        // Helper: pick the single best Next-Minute Macro Anchor (`is_next_minute = true`) from `st`.
        // Evaluating this jointly with Step 1-2 closes the `:53 stack -> :00 2-stack clear` loop
        // while keeping total steps strictly bounded to `<= 2` immediate + `<= 1` dashed anchor.
        let select_next_minute_anchor = |st: &ImmediatePlanState| -> Option<(f32, FarmRouteStep)> {
            let has_stack_closure = st.stacked_camps_mask != 0;
            if st.steps.iter().any(|s| s.is_next_minute) {
                return None;
            }
            if !has_stack_closure && (early_laning || secs_to_respawn > 42.0) {
                return None;
            }
            let mut best_anchor: Option<(f32, FarmRouteStep)> = None;
            for cand in &candidates {
                if cand.tp_estimate.is_some() || cand.is_stack_action {
                    continue;
                }
                let is_stacked_target = cand
                    .camp_idx
                    .map(|cidx| cidx < 64 && (st.stacked_camps_mask & (1u64 << cidx)) != 0)
                    .unwrap_or(false);
                let eligible_anchor = cand.is_next_minute
                    || (cand.kind == FarmStepKind::Objective
                        && cand.earliest_sec >= st.elapsed + 3.0)
                    || (cand.kind == FarmStepKind::LaneWave
                        && cand.earliest_sec >= (secs_to_respawn - 5.0).max(st.elapsed + 4.0)
                        && cand
                            .lane_wave_id
                            .map(|wid| !st.used_waves.contains(&Some(wid)))
                            .unwrap_or(true));
                if !eligible_anchor {
                    continue;
                }
                if st.steps.iter().any(|s| s.node_key == cand.node_key) {
                    continue;
                }
                let travel = self.nav.estimate_travel(st.pos, cand.world_pos, profile);
                let ld = dist2d(st.pos, cand.world_pos);
                if !is_stacked_target {
                    if travel.via_twin_gate {
                        if cand.risk_score >= 0.35 || travel.travel_secs > 12.0 {
                            continue;
                        }
                    } else if ld > 3400.0 || travel.travel_secs > 12.0 {
                        continue;
                    }
                }
                let path_risk =
                    estimate_path_risk(st.pos, cand.world_pos, travel, geom, &danger_of);
                if path_risk >= max_allowed_danger {
                    continue;
                }
                let raw_arrive = st.elapsed + travel.travel_secs;
                let wait_secs = (cand.earliest_sec - raw_arrive).max(0.0);
                if wait_secs > 22.0 && !is_stacked_target {
                    continue;
                }
                let start_sec = raw_arrive + wait_secs;
                if start_sec > horizon_secs + 5.0 {
                    continue;
                }

                let mut step_gold = cand.expected_gold;
                let mut step_xp = cand.expected_xp;
                let mut step_clear = cand.clear_secs;
                let mut step_label = cand.label_zh.clone();
                let mut stack_bonus = 0.0f32;
                if is_stacked_target && cand.is_next_minute {
                    step_gold *= 1.90;
                    step_xp *= 1.90;
                    step_clear *= 1.40;
                    step_label = format!("2层{}", cand.label_zh);
                    stack_bonus = 96.0;
                }

                let corridor_excess = (path_risk - cand.risk_score).max(0.0);
                let path_risk_pen = corridor_excess.powf(1.25) * 170.0 + path_risk.powf(1.8) * 55.0;
                let anchor_val = step_gold + 0.35 * step_xp + cand.strategic_bonus + stack_bonus
                    - cand.sustainability_penalty
                    - cand.risk_penalty
                    - path_risk_pen
                    - travel.travel_secs * walk_cost_per_sec
                    - wait_secs * 3.5;

                if anchor_val <= 20.0 && !is_stacked_target {
                    continue;
                }
                if best_anchor
                    .as_ref()
                    .map(|(sc, _)| anchor_val > *sc)
                    .unwrap_or(true)
                {
                    best_anchor = Some((
                        anchor_val,
                        FarmRouteStep {
                            step_index: (st.steps.len() + 1) as u8,
                            kind: cand.kind,
                            node_key: cand.node_key.clone(),
                            label_zh: step_label,
                            world_pos: cand.world_pos,
                            uv: cand.uv,
                            zone_id: cand.zone_id,
                            eta_secs: start_sec,
                            clear_secs: step_clear,
                            is_next_minute: true,
                            via_twin_gate: travel.via_twin_gate,
                            twin_gate_uvs: travel.gate_uvs,
                            via_tp: false,
                            tp_tower_uv: None,
                            expected_gold: step_gold,
                            expected_xp: step_xp,
                            risk_score: cand.risk_score.max(path_risk),
                            stack_second: None,
                        },
                    ));
                }
            }
            best_anchor
        };

        // Exact global optimization over all 1-step and 2-step immediate plans + optional anchor
        let mut best_overall: Option<(f32, ImmediatePlanState)> = None;
        let mut consider_plan = |mut st: ImmediatePlanState| {
            let end_pot =
                end_position_potential(st.pos, geom, ally_side, &danger_of, max_allowed_danger);
            let mut total_sc = st.score + end_pot;
            if let Some((anchor_val, anchor_step)) = select_next_minute_anchor(&st) {
                let anchor_weight = if st.stacked_camps_mask != 0 {
                    0.62
                } else {
                    0.34
                };
                total_sc += anchor_weight * anchor_val;
                st.steps.push(anchor_step);
            }
            if best_overall
                .as_ref()
                .map(|(best_sc, _)| total_sc > *best_sc)
                .unwrap_or(true)
            {
                best_overall = Some((total_sc, st));
            }
        };

        for ci in 0..candidates.len() {
            let Some(st1) = eval_immediate_step(&root_state, 0, ci, None) else {
                continue;
            };
            consider_plan(st1.clone());
            // Only chain Step 2 when Step 1 is not already a next-minute anchor
            if st1.steps[0].is_next_minute {
                continue;
            }
            for cj in 0..candidates.len() {
                let Some(st2) = eval_immediate_step(&st1, 1, cj, Some(ci)) else {
                    continue;
                };
                consider_plan(st2);
            }
        }

        // Bounded Step-1 fallback: emit the nearest reachable safe candidate (capped at 3800u
        // outside fountain unless actively evacuating a critical gank zone).
        let fallback_cap = if in_ally_base {
            7600.0
        } else if evacuating_danger {
            5800.0
        } else {
            MAX_FALLBACK_WALK_RADIUS
        };
        let (steps, best_score) = if let Some((best_sc, s)) = best_overall {
            (s.steps, best_sc)
        } else if !candidates.is_empty() {
            let mut fallback: Option<(f32, FarmRouteStep)> = None;
            for cand in &candidates {
                if cand.tp_estimate.is_some() {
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
                if start_sec + cand.clear_secs > horizon_secs + 18.0 {
                    continue;
                }
                let path_risk =
                    estimate_path_risk(self_pos, cand.world_pos, travel, geom, &danger_of);
                let corridor_excess = (path_risk - cand.risk_score).max(0.0);
                let sc = cand.expected_gold + 0.35 * cand.expected_xp + cand.strategic_bonus
                    - cand.sustainability_penalty
                    - cand.risk_penalty
                    - corridor_excess.powf(1.25) * 170.0
                    - travel.travel_secs * walk_cost_per_sec
                    - wait_secs * 9.5;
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
                            expected_gold: cand.expected_gold,
                            expected_xp: cand.expected_xp,
                            risk_score: cand.risk_score.max(path_risk),
                            stack_second: if cand.is_stack_action {
                                cand.pull_second
                            } else {
                                None
                            },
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
        )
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
        smoke_extra_pen: f32,
        profile: &HeroFarmProfile,
        danger_of: &F,
    ) where
        F: Fn(TacticalZoneId) -> f32,
    {
        let enemy_side = ally_side.opposite();
        // Only recommend timed objectives when ALREADY nearby (<= 3200 units) on non-enemy half
        let obj_nearby_safe = |obj: &crate::map_data::ObjectiveAnchor| -> Option<f32> {
            if obj.zone_id == enemy_base || obj.zone_id.owner_side() == Some(enemy_side) {
                return None;
            }
            if dist2d(self_pos, [obj.world_x, obj.world_y]) > 3200.0 {
                return None;
            }
            let zd = danger_of(obj.zone_id);
            if zd >= max_allowed_danger {
                return None;
            }
            Some(zd)
        };

        // Mid-river Water Runes (2:00 / 4:00) and Power Runes (6:00+ every 2:00)
        // Strongly prioritized for MidTempo heroes and spell-farmers needing mana refill.
        let is_water_window =
            (102..=135).contains(&clock_time) || (222..=255).contains(&clock_time);
        let power_rem = (120 - (clock_time % 120)) % 120;
        let power_just_spawned = clock_time >= 360 && (clock_time % 120) <= 16;
        let is_power_window =
            clock_time >= 338 && (power_just_spawned || (power_rem as f32) <= 22.0);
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
            let spell_bonus = if profile.is_spell_farmer { 14.0 } else { 0.0 };
            let (lbl, base_gold, base_bonus) = if is_water_window {
                (
                    "圣水符",
                    45.0,
                    48.0 + spell_bonus
                        + profile.mana_caution * 55.0
                        + profile.low_hp_caution * 35.0,
                )
            } else {
                let tempo_b = if clock_time <= 1080 { 62.0 } else { 36.0 };
                (
                    "神符",
                    85.0,
                    tempo_b + spell_bonus + profile.mana_caution * 45.0,
                )
            };
            // Pick the closest safe river rune spawner to avoid oscillating between top & bot runes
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
                    camp_idx: None,
                    lane_wave_id: None,
                    wave_contact_sec: None,
                    wave_under_tower: false,
                    earliest_sec: earliest,
                    latest_sec: (earliest + 18.0).min(horizon_secs),
                    clear_secs: 1.5,
                    expected_gold: base_gold,
                    expected_xp: 20.0,
                    strategic_bonus: base_bonus,
                    sustainability_penalty: 0.0,
                    risk_score: zd,
                    risk_penalty: zd.powf(1.65) * 210.0 + smooth_smoke_pen(zd, smoke_extra_pen),
                    is_next_minute: earliest >= secs_to_respawn,
                    is_stack_action: false,
                    pull_second: None,
                    tp_estimate: None,
                });
            }
        }

        // Lotus Pools (every 3:00 -> 180s)
        if clock_time >= 150 {
            let rem = (180 - (clock_time % 180)) % 180;
            let just_spawned = (clock_time % 180) <= 15;
            if just_spawned || (rem as f32) <= 22.0 {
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
                        camp_idx: None,
                        lane_wave_id: None,
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: earliest,
                        latest_sec: (earliest + 18.0).min(horizon_secs),
                        clear_secs: 2.0,
                        expected_gold: 65.0,
                        expected_xp: 40.0,
                        strategic_bonus: 24.0
                            + profile.mana_caution * 30.0
                            + profile.low_hp_caution * 24.0,
                        sustainability_penalty: 0.0,
                        risk_score: zd,
                        risk_penalty: zd.powf(1.65) * 215.0 + smooth_smoke_pen(zd, smoke_extra_pen),
                        is_next_minute: earliest >= secs_to_respawn,
                        is_stack_action: false,
                        pull_second: None,
                        tp_estimate: None,
                    });
                }
            }
        }

        // Wisdom Shrines (every 7:00 -> 420s)
        if clock_time >= 390 {
            let rem = (420 - (clock_time % 420)) % 420;
            let just_spawned = (clock_time % 420) <= 20;
            if just_spawned || (rem as f32) <= 24.0 {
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
                        camp_idx: None,
                        lane_wave_id: None,
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: earliest,
                        latest_sec: (earliest + 20.0).min(horizon_secs),
                        clear_secs: 3.5,
                        expected_gold: 40.0,
                        expected_xp: 320.0,
                        strategic_bonus: 28.0,
                        sustainability_penalty: 0.0,
                        risk_score: zd,
                        risk_penalty: zd.powf(1.65) * 215.0 + smooth_smoke_pen(zd, smoke_extra_pen),
                        is_next_minute: earliest >= secs_to_respawn,
                        is_stack_action: false,
                        pull_second: None,
                        tp_estimate: None,
                    });
                }
            }
        }

        // Bounty Runes (every 4:00 -> 240s)
        if clock_time >= 215 {
            let rem = (240 - (clock_time % 240)) % 240;
            let just_spawned = (clock_time % 240) <= 12;
            if just_spawned || (rem as f32) <= 20.0 {
                let earliest = if just_spawned { 0.0 } else { rem as f32 };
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
                        camp_idx: None,
                        lane_wave_id: None,
                        wave_contact_sec: None,
                        wave_under_tower: false,
                        earliest_sec: earliest,
                        latest_sec: (earliest + 18.0).min(horizon_secs),
                        clear_secs: 1.5,
                        expected_gold: 110.0,
                        expected_xp: 0.0,
                        strategic_bonus: 18.0,
                        sustainability_penalty: 0.0,
                        risk_score: zd,
                        risk_penalty: zd.powf(1.65) * 215.0 + smooth_smoke_pen(zd, smoke_extra_pen),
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

/// True if `mid` lies strictly closer to `from` than `to` and sits within 750 units of the path.
fn point_is_on_the_way(from: [f32; 2], to: [f32; 2], mid: [f32; 2]) -> bool {
    let vx = to[0] - from[0];
    let vy = to[1] - from[1];
    let len2 = vx * vx + vy * vy;
    if len2 < 1.0 {
        return false;
    }
    let len = len2.sqrt();
    let d_mid = dist2d(from, mid);
    if d_mid >= len - 650.0 {
        return false;
    }
    let t = ((mid[0] - from[0]) * vx + (mid[1] - from[1]) * vy) / len2;
    if !(0.05..=0.80).contains(&t) {
        return false;
    }
    let px = from[0] + vx * t;
    let py = from[1] + vy * t;
    dist2d(mid, [px, py]) <= 750.0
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
    pot.min(24.0)
}

/// Smoothly ramps smoke/danger extra penalty from `z_danger = 0.22..0.58` so mild caution
/// never creates an abrupt `0.35` cliff that throws the hero across half the map.
#[inline]
fn smooth_smoke_pen(z_danger: f32, smoke_extra_pen: f32) -> f32 {
    if smoke_extra_pen <= 0.0 || z_danger <= 0.22 {
        return 0.0;
    }
    let t = ((z_danger - 0.22) / 0.36).clamp(0.0, 1.0);
    smoke_extra_pen * t.powf(1.35)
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
                    risk_level: if d >= 0.72 {
                        RiskLevel::Critical
                    } else if d >= 0.52 {
                        RiskLevel::Danger
                    } else {
                        RiskLevel::Safe
                    },
                    expected_enemies: 0.0,
                    top_threat_hero: None,
                    has_ally_tower: true,
                    has_ally_vision: true,
                    reason_short: String::new(),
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
}
