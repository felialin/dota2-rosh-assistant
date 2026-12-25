//! Fused `7.42a` lane creep wave forecaster.
//!
//! Combines:
//! 1. Exact `7.42a` `path_corner` lane splines (`MapGeometry742a.lane_splines`) and deterministic
//!    30-second (`:00` / `:30`) wave spawn & 325 ms march physics.
//! 2. Real-time minimap clash front detections (`MinimapFrameResult.creep_fronts`) and tower
//!    alive states (`building_hp` + minimap outer towers) to anchor where waves actually meet.
//! 3. Smooth occlusion fallback when hero icons or pings temporarily obscure a lane on the minimap.

use crate::map_data::{lane_wave_expected_gold_742a, MapGeometry742a, TacticalZoneId};
use crate::types::SelfLiveHeroState;
use crate::types::Side;
use crate::vision::CreepFrontState;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Standard Dota 2 lane creep base movement speed (world units per second).
const CREEP_MOVE_SPEED: f32 = 325.0;
/// Lane creep spawn interval in seconds (`:00` and `:30`).
const WAVE_INTERVAL_SECS: i32 = 30;

#[derive(Debug, Clone)]
pub struct LaneSplineSampler {
    pts: Vec<[f32; 2]>,
    cum_dist: Vec<f32>,
    total_len: f32,
}

impl LaneSplineSampler {
    pub fn from_points(pts: &[[f32; 2]]) -> Self {
        let mut cum = Vec::with_capacity(pts.len());
        let mut acc = 0.0f32;
        for i in 0..pts.len() {
            if i > 0 {
                let dx = pts[i][0] - pts[i - 1][0];
                let dy = pts[i][1] - pts[i - 1][1];
                acc += (dx * dx + dy * dy).sqrt();
            }
            cum.push(acc);
        }
        Self {
            pts: pts.to_vec(),
            cum_dist: cum,
            total_len: acc,
        }
    }

    pub fn total_len(&self) -> f32 {
        self.total_len
    }

    pub fn is_valid(&self) -> bool {
        self.pts.len() >= 2 && self.total_len > 100.0
    }

    /// Evaluates world `[x, y]` at normalized progress `p` in `[0.0..=1.0]` (Radiant -> Dire).
    pub fn sample_progress(&self, p: f32) -> [f32; 2] {
        if self.pts.is_empty() {
            return [0.0, 0.0];
        }
        if !self.is_valid() {
            return self.pts[0];
        }
        let target = p.clamp(0.0, 1.0) * self.total_len;
        let seg = self
            .cum_dist
            .partition_point(|&d| d < target)
            .saturating_sub(1)
            .min(self.pts.len() - 2);
        let seg_len = (self.cum_dist[seg + 1] - self.cum_dist[seg]).max(1e-3);
        let t = ((target - self.cum_dist[seg]) / seg_len).clamp(0.0, 1.0);
        [
            self.pts[seg][0] + (self.pts[seg + 1][0] - self.pts[seg][0]) * t,
            self.pts[seg][1] + (self.pts[seg + 1][1] - self.pts[seg][1]) * t,
        ]
    }

    /// Projects an arbitrary world point onto the spline and returns `(progress, distance_world)`.
    pub fn project_world(&self, world: [f32; 2]) -> (f32, f32) {
        if !self.is_valid() {
            return (0.5, f32::MAX);
        }
        let mut best_p = 0.5f32;
        let mut best_d2 = f32::MAX;
        for i in 0..(self.pts.len() - 1) {
            let a = self.pts[i];
            let b = self.pts[i + 1];
            let abx = b[0] - a[0];
            let aby = b[1] - a[1];
            let ab2 = (abx * abx + aby * aby).max(1e-3);
            let t = (((world[0] - a[0]) * abx + (world[1] - a[1]) * aby) / ab2).clamp(0.0, 1.0);
            let px = a[0] + abx * t;
            let py = a[1] + aby * t;
            let dx = world[0] - px;
            let dy = world[1] - py;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                let dist_along = self.cum_dist[i] + t * ab2.sqrt();
                best_p = (dist_along / self.total_len).clamp(0.0, 1.0);
            }
        }
        (best_p, best_d2.sqrt())
    }
}

/// 7.42a lane creep wave expected XP (3+ melee creeps + 1 ranged creep + periodic siege/flagbearer).
pub fn lane_wave_expected_xp_742a(clock_secs: i32) -> f32 {
    let extra_melee = if clock_secs >= 2700 {
        3.0
    } else if clock_secs >= 1800 {
        2.0
    } else if clock_secs >= 900 {
        1.0
    } else {
        0.0
    };
    let melee_cnt = 3.0 + extra_melee;
    // Standard 7.40+ melee XP (57) & ranged XP (69)
    melee_cnt * 57.0 + 69.0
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

#[derive(Debug, Clone)]
pub struct LaneWaveWindow {
    /// 0 = top, 1 = mid, 2 = bot
    pub lane: u8,
    /// Stable wave spawn timestamp (`0, 30, 60, ...`) identifying this enemy wave.
    pub wave_spawn_clock: i32,
    pub world_pos: [f32; 2],
    pub uv: [f32; 2],
    pub zone_id: TacticalZoneId,
    /// Seconds from `now` when the wave becomes farmable at `world_pos` (`0.0` = right now).
    pub earliest_arrive_sec: f32,
    /// Seconds from `now` after which the wave is likely cleared/died to tower or creeps.
    pub latest_arrive_sec: f32,
    /// True if this is an upcoming wave arriving at a predicted clash front rather than already clashing.
    pub is_upcoming: bool,
    /// True if this wave spawns a flagbearer creep (odd minutes from 2:00 onward -> 1500 AoE bonus).
    pub is_flagbearer: bool,
    /// True if this enemy wave is crashing onto / about to crash onto a surviving allied tower
    /// (defending tower farm justifies a cross-map TP even if minor jungle camps remain nearby).
    pub threatens_ally_tower: bool,
    /// Current spline progress of an already-spawned marching enemy wave (`Some` when simulated
    /// marching down from enemy highground, enabling dynamic path-intercept planning).
    pub marching_cur_progress: Option<f32>,
    /// Predicted stop/clash progress along the spline for a marching enemy wave.
    pub marching_stop_progress: Option<f32>,
    pub expected_gold: f32,
    pub expected_xp: f32,
}

#[derive(Debug, Clone)]
struct TrackedLaneState {
    /// Current best estimate of lane clash/active front (`0.0` = Radiant base, `1.0` = Dire base).
    front_progress: f32,
    /// Last directly observed leading Radiant creep wave `(progress, clock)`.
    rad_wave_obs: Option<(f32, i32)>,
    /// Last directly observed leading Dire creep wave `(progress, clock)`.
    dire_wave_obs: Option<(f32, i32)>,
    /// Last confirmed Radiant-vs-Dire active clash `(progress, clock)` on THIS lane.
    /// Kept strictly separate from `front_progress` so a non-clashing marching enemy wave
    /// never turns into a self-blocking stop wall!
    last_clash: Option<(f32, i32)>,
    /// Smoothed push velocity (`+` toward Dire, `-` toward Radiant) in `progress / sec`.
    velocity_per_sec: f32,
    last_observed_clock: Option<i32>,
    last_update_clock: Option<i32>,
    /// Tracks recent local player wave clears so we don't keep pointing at a wave we just killed.
    self_clear_lh_accum: u32,
    self_clear_started_clock: Option<i32>,
    last_self_cleared_wave_clock: Option<i32>,
}

impl Default for TrackedLaneState {
    fn default() -> Self {
        Self {
            front_progress: 0.5,
            rad_wave_obs: None,
            dire_wave_obs: None,
            last_clash: None,
            velocity_per_sec: 0.0,
            last_observed_clock: None,
            last_update_clock: None,
            self_clear_lh_accum: 0,
            self_clear_started_clock: None,
            last_self_cleared_wave_clock: None,
        }
    }
}

pub struct LaneWaveForecaster {
    samplers: [LaneSplineSampler; 3],
    lanes: [TrackedLaneState; 3],
    prev_self_lh: Option<u32>,
    recent_wave_clear_secs: VecDeque<f32>,
}

impl LaneWaveForecaster {
    pub fn new(geom: &MapGeometry742a) -> Self {
        Self {
            samplers: [
                LaneSplineSampler::from_points(&geom.lane_splines[0]),
                LaneSplineSampler::from_points(&geom.lane_splines[1]),
                LaneSplineSampler::from_points(&geom.lane_splines[2]),
            ],
            lanes: [
                TrackedLaneState::default(),
                TrackedLaneState::default(),
                TrackedLaneState::default(),
            ],
            prev_self_lh: None,
            recent_wave_clear_secs: VecDeque::with_capacity(10),
        }
    }

    pub fn recent_wave_clear_secs(&self) -> &VecDeque<f32> {
        &self.recent_wave_clear_secs
    }

    #[cfg(test)]
    pub fn lane_front_progress(&self, lane: usize) -> f32 {
        self.lanes
            .get(lane)
            .map(|l| l.front_progress)
            .unwrap_or(0.5)
    }

    /// Resets self last-hit accumulation when switching spectated heroes so cross-hero
    /// `last_hits` jumps never falsely mark an active lane wave as cleared.
    pub fn reset_self_tracking(&mut self, current_last_hits: u32) {
        self.prev_self_lh = Some(current_last_hits);
        self.recent_wave_clear_secs.clear();
        for l in &mut self.lanes {
            l.self_clear_lh_accum = 0;
            l.self_clear_started_clock = None;
            l.last_self_cleared_wave_clock = None;
        }
    }

    /// Updates the fused lane front estimate from the latest minimap `creep_fronts` and self telemetry.
    pub fn update(
        &mut self,
        geom: &MapGeometry742a,
        clock_time: i32,
        paused: bool,
        creep_fronts: &[CreepFrontState; 3],
        tower_alive: &HashMap<String, bool>,
        self_hero: &SelfLiveHeroState,
    ) {
        if paused {
            return;
        }
        let lh_delta = self
            .prev_self_lh
            .map(|prev| self_hero.last_hits.saturating_sub(prev))
            .unwrap_or(0);
        self.prev_self_lh = Some(self_hero.last_hits);

        for (lane, obs) in creep_fronts.iter().enumerate() {
            let (rad_bound, dire_bound) = self.lane_tower_bounds(geom, lane as u8, tower_alive);
            let st = &mut self.lanes[lane];
            let dt = st
                .last_update_clock
                .map(|prev| (clock_time - prev).max(0) as f32)
                .unwrap_or(0.5)
                .clamp(0.0, 5.0);
            st.last_update_clock = Some(clock_time);

            if let Some(rp) = obs.rad_front_progress {
                st.rad_wave_obs = Some((rp.clamp(0.04, 0.94), clock_time));
            }
            if let Some(dp) = obs.dire_front_progress {
                st.dire_wave_obs = Some((dp.clamp(0.04, 0.94), clock_time));
            }
            // Legacy/synthetic caller setting only `progress_rad_to_dire` counts as an active clash
            let synthetic_clash = obs.progress_rad_to_dire.is_some()
                && obs.rad_front_progress.is_none()
                && obs.dire_front_progress.is_none();
            if obs.is_clashing || synthetic_clash {
                if let Some(obs_p) = obs.progress_rad_to_dire {
                    let clamped_clash = obs_p.clamp(rad_bound.min(0.10), dire_bound.max(0.90));
                    st.last_clash = Some((clamped_clash, clock_time));
                }
            }

            if let Some(obs_p) = obs.progress_rad_to_dire {
                let clamped = obs_p.clamp(rad_bound.min(0.10), dire_bound.max(0.90));
                if let Some(prev_obs_t) = st.last_observed_clock {
                    let obs_dt = (clock_time - prev_obs_t).max(1) as f32;
                    let delta_p = clamped - st.front_progress;
                    if delta_p.abs() < 0.10 {
                        let raw_v = (delta_p / obs_dt).clamp(-0.016, 0.016);
                        st.velocity_per_sec = 0.60 * st.velocity_per_sec + 0.40 * raw_v;
                        st.front_progress = 0.20 * st.front_progress + 0.80 * clamped;
                    } else {
                        // Wave cleared or pushed sharply: snap immediately to new live front
                        st.front_progress = clamped;
                        st.velocity_per_sec = obs.velocity_progress_per_sec.clamp(-0.015, 0.015);
                    }
                } else {
                    st.front_progress = clamped;
                    st.velocity_per_sec = obs.velocity_progress_per_sec.clamp(-0.012, 0.012);
                }
                st.last_observed_clock = Some(clock_time);
            } else {
                // Occlusion fallback: smoothly extrapolate with damped velocity toward safe midline
                st.front_progress = (st.front_progress + st.velocity_per_sec * dt)
                    .clamp(rad_bound.min(0.12), dire_bound.max(0.88));
                st.velocity_per_sec *= 0.90;
                let stale_secs = st
                    .last_observed_clock
                    .map(|t| (clock_time - t).max(0))
                    .unwrap_or(99);
                if stale_secs > 25 {
                    let mid_eq = 0.5 * (rad_bound + dire_bound);
                    st.front_progress += (mid_eq - st.front_progress) * 0.04;
                }
            }

            // Detect if local player just cleared the active wave on this lane (including fast
            // burst-nuke + leave after >= 2 LH) and record actual wave-clear duration for online
            // clear-speed calibration.
            if self_hero.has_pos && self_hero.alive && self.samplers[lane].is_valid() {
                let front_world = self.samplers[lane].sample_progress(st.front_progress);
                let dx = self_hero.xpos - front_world[0];
                let dy = self_hero.ypos - front_world[1];
                let dist_to_front = (dx * dx + dy * dy).sqrt();
                let mut completed_dur: Option<f32> = None;
                if dist_to_front <= 820.0 {
                    if lh_delta > 0 {
                        if st.self_clear_started_clock.is_none() {
                            st.self_clear_started_clock = Some(clock_time);
                        }
                        st.self_clear_lh_accum = st.self_clear_lh_accum.saturating_add(lh_delta);
                        if st.self_clear_lh_accum >= 3 {
                            let cur_wave_slot =
                                (clock_time.max(0) / WAVE_INTERVAL_SECS) * WAVE_INTERVAL_SECS;
                            st.last_self_cleared_wave_clock = Some(cur_wave_slot);
                            completed_dur = st
                                .self_clear_started_clock
                                .map(|t0| (clock_time - t0).clamp(1, 16) as f32);
                            st.self_clear_lh_accum = 0;
                            st.self_clear_started_clock = None;
                        }
                    }
                } else {
                    if st.self_clear_lh_accum >= 2 {
                        let cur_wave_slot =
                            (clock_time.max(0) / WAVE_INTERVAL_SECS) * WAVE_INTERVAL_SECS;
                        st.last_self_cleared_wave_clock = Some(cur_wave_slot);
                        completed_dur = st
                            .self_clear_started_clock
                            .map(|t0| (clock_time - t0).clamp(1, 16) as f32);
                    }
                    st.self_clear_lh_accum = 0;
                    st.self_clear_started_clock = None;
                }
                if let Some(dur) = completed_dur {
                    if self.recent_wave_clear_secs.len() >= 10 {
                        self.recent_wave_clear_secs.pop_front();
                    }
                    self.recent_wave_clear_secs.push_back(dur);
                }
            }
        }
    }

    /// Simulates every already-spawned enemy creep wave marching down from enemy highground along
    /// the exact `7.42a` `path_corner` splines at `325 u/s`, anchored to observed minimap clash
    /// fronts and surviving towers. Pure deterministic physics (zero fog-of-war reading).
    pub fn simulate_enemy_waves(
        &self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        tower_alive: &HashMap<String, bool>,
    ) -> Vec<SimulatedEnemyWave> {
        if clock_time < 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(9);

        for lane in 0..3usize {
            let sampler = &self.samplers[lane];
            if !sampler.is_valid() {
                continue;
            }
            let st = &self.lanes[lane];
            let (rad_bound, dire_bound) = self.lane_tower_bounds(geom, lane as u8, tower_alive);
            let (rad_outer_p, dire_outer_p) =
                self.outermost_surviving_towers(geom, lane as u8, tower_alive);
            let (rad_spawn_p, dire_spawn_p) = self.lane_spawn_progress(geom, lane as u8);
            let total_len = sampler.total_len().max(1000.0);
            let march_rate = CREEP_MOVE_SPEED / total_len;

            let (enemy_spawn_p, dir): (f32, f32) = match ally_side {
                Side::Radiant => (dire_spawn_p, -1.0),
                Side::Dire => (rad_spawn_p, 1.0),
            };
            let (ally_outer_p, enemy_outer_p) = match ally_side {
                Side::Radiant => (rad_outer_p, dire_outer_p),
                Side::Dire => (dire_outer_p, rad_outer_p),
            };

            let enemy_obs = match ally_side {
                Side::Radiant => st.dire_wave_obs,
                Side::Dire => st.rad_wave_obs,
            }
            .filter(|&(_, t)| (clock_time - t).abs() <= 12);
            let ally_obs = match ally_side {
                Side::Radiant => st.rad_wave_obs,
                Side::Dire => st.dire_wave_obs,
            }
            .filter(|&(_, t)| (clock_time - t).abs() <= 12);
            let active_clash_p = st
                .last_clash
                .filter(|&(_, t)| (clock_time - t).abs() <= 10)
                .map(|(p, _)| p.clamp(rad_bound.min(0.10), dire_bound.max(0.90)));
            let clash_fresh = active_clash_p.is_some();

            // Helper: clamp a barrier along THIS lane so enemy creeps stop at our outermost
            // surviving tower and never behind their own barracks.
            let clamp_stop = |p: f32| -> f32 {
                match ally_side {
                    Side::Radiant => p
                        .max((rad_outer_p - 0.025).max(0.05))
                        .min(dire_spawn_p - 0.02),
                    Side::Dire => p
                        .min((dire_outer_p + 0.025).min(0.95))
                        .max(rad_spawn_p + 0.02),
                }
            };
            // Helper: pick whichever barrier stops an enemy wave marching in direction `dir`
            // FIRST (largest progress for Radiant / smallest progress for Dire).
            let earlier_barrier = |a: f32, b: f32| -> f32 {
                if dir < 0.0 {
                    a.max(b)
                } else {
                    a.min(b)
                }
            };

            // Extrapolate live allied wave position on THIS lane (stops at enemy outermost tower)
            let ally_now_opt: Option<f32> = ally_obs.map(|(ap, obs_t)| {
                let dt_obs = (clock_time - obs_t).clamp(0, 8) as f32;
                let marched = ap - dir * (march_rate * dt_obs);
                if dir < 0.0 {
                    marched.min(enemy_outer_p).clamp(0.03, 0.96)
                } else {
                    marched.max(enemy_outer_p).clamp(0.03, 0.96)
                }
            });

            let latest_spawn = (clock_time / WAVE_INTERVAL_SECS) * WAVE_INTERVAL_SECS;
            let mut spawn_t = latest_spawn;
            while spawn_t >= 0 && (clock_time - spawn_t) <= 90 {
                let age = (clock_time - spawn_t).max(0) as f32;
                let raw_p = enemy_spawn_p + dir * (age * march_rate);

                // Compute the exact independent meeting barrier `stop_p` for THIS wave on THIS lane:
                // 1) Hard floor/ceiling at our outermost surviving tower (`ally_outer_p`).
                // 2) Confirmed active clash on THIS lane (`active_clash_p`), if any.
                // 3) Head-on collision midpoint with THIS lane's approaching allied wave
                //    (observed `ally_now_opt` when approaching, or symmetric natural midpoint
                //    when unobserved) — NEVER using the enemy wave's own marching position as
                //    a stop wall!
                let mut stop_p = clamp_stop(ally_outer_p);
                if let Some(cp) = active_clash_p {
                    stop_p = earlier_barrier(stop_p, clamp_stop(cp));
                } else if let Some(ally_p) = ally_now_opt {
                    let head_on = (raw_p - ally_p) * dir < -0.01;
                    if head_on {
                        let ally_pinned_at_enemy_tower = (ally_p - enemy_outer_p).abs() <= 0.025;
                        let meet = if ally_pinned_at_enemy_tower {
                            ally_p
                        } else {
                            0.5 * (ally_p + raw_p)
                        };
                        stop_p = earlier_barrier(stop_p, clamp_stop(meet));
                    } else if enemy_obs.is_none() {
                        spawn_t -= WAVE_INTERVAL_SECS;
                        continue;
                    }
                } else {
                    let natural_meet = (0.5 * (rad_spawn_p + dire_spawn_p))
                        .clamp(rad_outer_p.min(0.45), dire_outer_p.max(0.55));
                    stop_p = earlier_barrier(stop_p, clamp_stop(natural_meet));
                }

                let past_stop_p = (raw_p - stop_p) * dir;
                let past_stop_secs = past_stop_p / march_rate;

                if past_stop_secs > 18.0 {
                    spawn_t -= WAVE_INTERVAL_SECS;
                    continue;
                }
                let self_cleared = st
                    .last_self_cleared_wave_clock
                    .map(|c| c == spawn_t && (clock_time - c) < 25)
                    .unwrap_or(false);
                if self_cleared {
                    spawn_t -= WAVE_INTERVAL_SECS;
                    continue;
                }

                let is_flag = spawn_t >= 120 && (spawn_t % 60 == 0);
                let meet_world = sampler.sample_progress(stop_p);
                let meet_uv = geom.overview.world_to_uv(meet_world[0], meet_world[1]);

                if past_stop_p >= -0.015 {
                    if ally_obs.is_some() && !clash_fresh && enemy_obs.is_none() {
                        spawn_t -= WAVE_INTERVAL_SECS;
                        continue;
                    }
                    let world_pos = meet_world;
                    let uv = meet_uv;
                    out.push(SimulatedEnemyWave {
                        lane: lane as u8,
                        wave_spawn_clock: spawn_t,
                        progress_rad_to_dire: stop_p,
                        stop_progress_rad_to_dire: stop_p,
                        world_pos,
                        uv,
                        meet_uv,
                        march_path_uvs: Vec::new(),
                        eta_to_meet_secs: 0.0,
                        is_clashing: true,
                        is_flagbearer: is_flag,
                        is_simulated_fog: !clash_fresh && enemy_obs.is_none(),
                    });
                } else {
                    let cur_p = raw_p.clamp(0.02, 0.98);
                    let dist_p = ((stop_p - cur_p) * dir).max(0.0);
                    let eta_to_meet_secs = dist_p / march_rate;
                    let world_pos = sampler.sample_progress(cur_p);
                    let uv = geom.overview.world_to_uv(world_pos[0], world_pos[1]);

                    let segs = ((dist_p / 0.045).ceil() as usize).clamp(2, 16);
                    let mut march_path_uvs = Vec::with_capacity(segs + 1);
                    for s_idx in 0..=segs {
                        let frac = s_idx as f32 / segs as f32;
                        let p = cur_p + (stop_p - cur_p) * frac;
                        let wp = sampler.sample_progress(p);
                        march_path_uvs.push(geom.overview.world_to_uv(wp[0], wp[1]));
                    }

                    out.push(SimulatedEnemyWave {
                        lane: lane as u8,
                        wave_spawn_clock: spawn_t,
                        progress_rad_to_dire: cur_p,
                        stop_progress_rad_to_dire: stop_p,
                        world_pos,
                        uv,
                        meet_uv,
                        march_path_uvs,
                        eta_to_meet_secs,
                        is_clashing: false,
                        is_flagbearer: is_flag,
                        is_simulated_fog: true,
                    });
                }

                spawn_t -= WAVE_INTERVAL_SECS;
            }
        }

        out
    }

    /// Generates farmable enemy creep wave windows across Top/Mid/Bot for the next `horizon_secs`,
    /// combining live observed clash fronts with deterministic `7.42a` waves marching down from
    /// enemy highground (including occluded lanes).
    pub fn forecast_farmable_waves(
        &self,
        geom: &MapGeometry742a,
        ally_side: Side,
        clock_time: i32,
        horizon_secs: f32,
        tower_alive: &HashMap<String, bool>,
    ) -> Vec<LaneWaveWindow> {
        if clock_time < 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(10);
        let horizon = horizon_secs.clamp(15.0, 90.0);
        let sim_waves = self.simulate_enemy_waves(geom, ally_side, clock_time, tower_alive);

        for lane in 0..3usize {
            let sampler = &self.samplers[lane];
            if !sampler.is_valid() {
                continue;
            }
            let st = &self.lanes[lane];
            let stale_secs = st
                .last_observed_clock
                .map(|t| (clock_time - t).max(0))
                .unwrap_or(i32::MAX);
            let (rad_bound, dire_bound) = self.lane_tower_bounds(geom, lane as u8, tower_alive);
            let (rad_outer_p, dire_outer_p) =
                self.outermost_surviving_towers(geom, lane as u8, tower_alive);
            let (rad_spawn_p, dire_spawn_p) = self.lane_spawn_progress(geom, lane as u8);
            let total_len = sampler.total_len().max(1000.0);
            let march_rate_p_per_sec = CREEP_MOVE_SPEED / total_len;

            // Fresh team-specific leading creep observations (`<= 12s`)
            let enemy_obs = match ally_side {
                Side::Radiant => st.dire_wave_obs,
                Side::Dire => st.rad_wave_obs,
            }
            .filter(|&(_, t)| (clock_time - t).abs() <= 12);
            let ally_obs = match ally_side {
                Side::Radiant => st.rad_wave_obs,
                Side::Dire => st.dire_wave_obs,
            }
            .filter(|&(_, t)| (clock_time - t).abs() <= 12);
            let clash_fresh = st
                .last_clash
                .map(|(_, t)| (clock_time - t).abs() <= 12)
                .unwrap_or(false);

            let pushing_toward_ally = match ally_side {
                Side::Radiant => {
                    st.velocity_per_sec < -0.0005 || (enemy_obs.is_some() && !clash_fresh)
                }
                Side::Dire => st.velocity_per_sec > 0.0005 || (enemy_obs.is_some() && !clash_fresh),
            };
            let is_near_ally_tower = |world_pos: [f32; 2]| -> bool {
                let max_d = if pushing_toward_ally { 2350.0 } else { 1750.0 };
                geom.towers.iter().any(|t| {
                    t.side == ally_side
                        && t.lane == lane as u8
                        && t.tier <= 3
                        && tower_alive.get(&t.entity_name).copied().unwrap_or(true)
                        && ((t.world_x - world_pos[0]).powi(2) + (t.world_y - world_pos[1]).powi(2))
                            .sqrt()
                            <= max_d
                })
            };

            let mut emitted_spawns: Vec<i32> = Vec::with_capacity(4);

            // 1) Live observed clash / unopposed enemy wave right now (when lane observed recently)
            let live_enemy_wave_p: Option<f32> = if clash_fresh {
                Some(st.front_progress.clamp(0.06, 0.92))
            } else if let Some((ep, obs_t)) = enemy_obs {
                let dt_obs = (clock_time - obs_t).clamp(0, 10) as f32;
                let p_now = match ally_side {
                    Side::Radiant => {
                        let marched = ep - march_rate_p_per_sec * dt_obs;
                        let ally_stop = ally_obs
                            .map(|(ap, at)| {
                                let adt = (clock_time - at).clamp(0, 10) as f32;
                                (ap + march_rate_p_per_sec * adt).min(ep)
                            })
                            .unwrap_or(rad_outer_p);
                        marched.max(rad_outer_p.max(ally_stop)).clamp(0.06, 0.92)
                    }
                    Side::Dire => {
                        let marched = ep + march_rate_p_per_sec * dt_obs;
                        let ally_stop = ally_obs
                            .map(|(ap, at)| {
                                let adt = (clock_time - at).clamp(0, 10) as f32;
                                (ap - march_rate_p_per_sec * adt).max(ep)
                            })
                            .unwrap_or(dire_outer_p);
                        marched.min(dire_outer_p.min(ally_stop)).clamp(0.06, 0.92)
                    }
                };
                Some(p_now)
            } else if ally_obs.is_some() {
                None
            } else if stale_secs <= 24 || clock_time <= 90 {
                Some(st.front_progress.clamp(0.06, 0.92))
            } else {
                None
            };

            let anchor_p = live_enemy_wave_p.unwrap_or_else(|| {
                if stale_secs <= 35 {
                    ally_obs
                        .map(|(ap, _)| ap.clamp(rad_bound.min(0.10), dire_bound.max(0.90)))
                        .unwrap_or(st.front_progress)
                } else {
                    0.5 * (rad_outer_p + dire_outer_p)
                }
            });

            let travel_dist_p = match ally_side {
                Side::Radiant => (dire_spawn_p - anchor_p).clamp(0.04, 0.95),
                Side::Dire => (anchor_p - rad_spawn_p).clamp(0.04, 0.95),
            };
            let march_time_to_front = travel_dist_p / march_rate_p_per_sec;

            // Identify the actual spawn clock of a wave currently clashing at `anchor_p`
            // (it spawned ~`march_time_to_front` seconds ago, NOT at `(clock / 30) * 30` —
            // otherwise it would collide with the newer wave still marching from enemy highground!).
            let arrived_spawn_slot = ((((clock_time as f32 - march_time_to_front).round() as i32)
                / WAVE_INTERVAL_SECS)
                * WAVE_INTERVAL_SECS)
                .max(0);
            let cur_wave_slot = (clock_time / WAVE_INTERVAL_SECS) * WAVE_INTERVAL_SECS;
            let already_cleared_current = st
                .last_self_cleared_wave_clock
                .map(|c| (c == cur_wave_slot || c == arrived_spawn_slot) && (clock_time - c) < 22)
                .unwrap_or(false);

            if let Some(p_now) = live_enemy_wave_p {
                if !already_cleared_current && (clock_time as f32) + 4.0 >= march_time_to_front {
                    let world_pos = sampler.sample_progress(p_now);
                    let uv = geom.overview.world_to_uv(world_pos[0], world_pos[1]);
                    let zone_id = geom.locate_zone(world_pos[0], world_pos[1]);
                    let is_flag = arrived_spawn_slot >= 120 && (arrived_spawn_slot % 60 == 0);
                    let threatens_ally_tower = is_near_ally_tower(world_pos);
                    out.push(LaneWaveWindow {
                        lane: lane as u8,
                        wave_spawn_clock: arrived_spawn_slot,
                        world_pos,
                        uv,
                        zone_id,
                        earliest_arrive_sec: 0.0,
                        latest_arrive_sec: 20.0,
                        is_upcoming: false,
                        is_flagbearer: is_flag,
                        threatens_ally_tower,
                        marching_cur_progress: None,
                        marching_stop_progress: None,
                        expected_gold: lane_wave_expected_gold_742a(clock_time),
                        expected_xp: lane_wave_expected_xp_742a(clock_time),
                    });
                    emitted_spawns.push(arrived_spawn_slot);
                }
            }

            // 2) Already-spawned enemy waves marching down from enemy highground right now!
            //    Included even on occluded lanes so the planner can either catch them when they
            //    reach `stop_p` OR dynamically intercept them along the 7.42a spline.
            for sw in sim_waves.iter().filter(|w| w.lane as usize == lane) {
                if emitted_spawns.contains(&sw.wave_spawn_clock) {
                    continue;
                }
                if sw.is_clashing {
                    let world_pos = sw.world_pos;
                    let zone_id = geom.locate_zone(world_pos[0], world_pos[1]);
                    out.push(LaneWaveWindow {
                        lane: lane as u8,
                        wave_spawn_clock: sw.wave_spawn_clock,
                        world_pos,
                        uv: sw.uv,
                        zone_id,
                        earliest_arrive_sec: 0.0,
                        latest_arrive_sec: 18.0,
                        is_upcoming: false,
                        is_flagbearer: sw.is_flagbearer,
                        threatens_ally_tower: is_near_ally_tower(world_pos),
                        marching_cur_progress: None,
                        marching_stop_progress: None,
                        expected_gold: lane_wave_expected_gold_742a(clock_time),
                        expected_xp: lane_wave_expected_xp_742a(clock_time),
                    });
                    emitted_spawns.push(sw.wave_spawn_clock);
                } else if sw.eta_to_meet_secs <= horizon + 12.0 {
                    let meet_world = sampler.sample_progress(sw.stop_progress_rad_to_dire);
                    let zone_id = geom.locate_zone(meet_world[0], meet_world[1]);
                    let arrival_clock = clock_time + sw.eta_to_meet_secs.round() as i32;
                    let gold = lane_wave_expected_gold_742a(arrival_clock)
                        + if sw.is_flagbearer { 16.0 } else { 0.0 };
                    out.push(LaneWaveWindow {
                        lane: lane as u8,
                        wave_spawn_clock: sw.wave_spawn_clock,
                        world_pos: meet_world,
                        uv: sw.meet_uv,
                        zone_id,
                        earliest_arrive_sec: (sw.eta_to_meet_secs - 2.5).max(0.0),
                        latest_arrive_sec: (sw.eta_to_meet_secs + 20.0).min(horizon + 15.0),
                        is_upcoming: true,
                        is_flagbearer: sw.is_flagbearer,
                        threatens_ally_tower: is_near_ally_tower(meet_world),
                        marching_cur_progress: Some(sw.progress_rad_to_dire),
                        marching_stop_progress: Some(sw.stop_progress_rad_to_dire),
                        expected_gold: gold,
                        expected_xp: lane_wave_expected_xp_742a(arrival_clock),
                    });
                    emitted_spawns.push(sw.wave_spawn_clock);
                }
            }

            // 3) Future `:00`/`:30` waves that haven't spawned yet but arrive within `horizon`
            let earliest_spawn = (((clock_time as f32 - march_time_to_front).floor() as i32)
                / WAVE_INTERVAL_SECS)
                * WAVE_INTERVAL_SECS;
            let latest_spawn = clock_time + horizon.ceil() as i32;
            let mut added_upcoming = 0usize;

            let mut spawn_t = earliest_spawn.max(0);
            while spawn_t <= latest_spawn && added_upcoming < 2 {
                if emitted_spawns.contains(&spawn_t) {
                    spawn_t += WAVE_INTERVAL_SECS;
                    continue;
                }
                let mut arrive_offset = (spawn_t as f32 + march_time_to_front) - clock_time as f32;
                let mut pred_p = anchor_p;
                for _ in 0..2 {
                    let dt_est = arrive_offset.clamp(0.0, horizon);
                    pred_p = (anchor_p + st.velocity_per_sec * dt_est)
                        .clamp(rad_bound.min(0.12), dire_bound.max(0.88));
                    let dp = match ally_side {
                        Side::Radiant => (dire_spawn_p - pred_p).clamp(0.04, 0.95),
                        Side::Dire => (pred_p - rad_spawn_p).clamp(0.04, 0.95),
                    };
                    arrive_offset =
                        (spawn_t as f32 + dp / march_rate_p_per_sec) - clock_time as f32;
                }

                if arrive_offset >= 6.0 && arrive_offset <= horizon {
                    let world_pos = sampler.sample_progress(pred_p);
                    let uv = geom.overview.world_to_uv(world_pos[0], world_pos[1]);
                    let zone_id = geom.locate_zone(world_pos[0], world_pos[1]);
                    let arrival_clock = clock_time + arrive_offset.round() as i32;
                    let is_flag = spawn_t >= 120 && (spawn_t % 60 == 0);
                    let gold = lane_wave_expected_gold_742a(arrival_clock)
                        + if is_flag { 16.0 } else { 0.0 };
                    let threatens_ally_tower = is_near_ally_tower(world_pos);
                    out.push(LaneWaveWindow {
                        lane: lane as u8,
                        wave_spawn_clock: spawn_t,
                        world_pos,
                        uv,
                        zone_id,
                        earliest_arrive_sec: (arrive_offset - 3.0).max(0.0),
                        latest_arrive_sec: (arrive_offset + 20.0).min(horizon + 15.0),
                        is_upcoming: true,
                        is_flagbearer: is_flag,
                        threatens_ally_tower,
                        marching_cur_progress: None,
                        marching_stop_progress: None,
                        expected_gold: gold,
                        expected_xp: lane_wave_expected_xp_742a(arrival_clock),
                    });
                    emitted_spawns.push(spawn_t);
                    added_upcoming += 1;
                }

                spawn_t += WAVE_INTERVAL_SECS;
            }
        }

        out
    }

    /// Computes safe `[radiant_front_limit, dire_front_limit]` along a lane from surviving towers.
    fn lane_tower_bounds(
        &self,
        geom: &MapGeometry742a,
        lane: u8,
        tower_alive: &HashMap<String, bool>,
    ) -> (f32, f32) {
        let sampler = &self.samplers[lane as usize];
        if !sampler.is_valid() {
            return (0.12, 0.88);
        }
        let mut rad_max_p = 0.10f32;
        let mut dire_min_p = 0.90f32;

        for t in &geom.towers {
            if t.lane != lane || t.tier > 3 {
                continue;
            }
            let alive = tower_alive.get(&t.entity_name).copied().unwrap_or(true);
            if !alive {
                continue;
            }
            let (p, _) = sampler.project_world([t.world_x, t.world_y]);
            match t.side {
                Side::Radiant => {
                    if p > rad_max_p {
                        rad_max_p = p;
                    }
                }
                Side::Dire => {
                    if p < dire_min_p {
                        dire_min_p = p;
                    }
                }
            }
        }
        // Allow creeps slightly past outermost tower (attacking tower or pulled back to T2/T3)
        let lo = (rad_max_p - 0.12).clamp(0.08, 0.45);
        let hi = (dire_min_p + 0.12).clamp(0.55, 0.92);
        (lo, hi)
    }

    /// Outermost surviving Radiant and Dire tower projections along `lane`.
    fn outermost_surviving_towers(
        &self,
        geom: &MapGeometry742a,
        lane: u8,
        tower_alive: &HashMap<String, bool>,
    ) -> (f32, f32) {
        let sampler = &self.samplers[lane as usize];
        if !sampler.is_valid() {
            return (0.12, 0.88);
        }
        let mut rad_max_p = 0.08f32;
        let mut dire_min_p = 0.90f32;
        for t in &geom.towers {
            if t.lane != lane || t.tier > 3 {
                continue;
            }
            if !tower_alive.get(&t.entity_name).copied().unwrap_or(true) {
                continue;
            }
            let (p, _) = sampler.project_world([t.world_x, t.world_y]);
            match t.side {
                Side::Radiant => rad_max_p = rad_max_p.max(p),
                Side::Dire => dire_min_p = dire_min_p.min(p),
            }
        }
        (rad_max_p, dire_min_p)
    }

    /// Exact 7.42a lane creep spawn progress along the spline derived from Tier 3 barracks/towers.
    fn lane_spawn_progress(&self, geom: &MapGeometry742a, lane: u8) -> (f32, f32) {
        let sampler = &self.samplers[lane as usize];
        if !sampler.is_valid() {
            return (0.02, 0.90);
        }
        let mut rad_p = 0.02f32;
        let mut dire_p = 0.90f32;
        for t in &geom.towers {
            if t.lane == lane && t.tier == 3 {
                let (p, _) = sampler.project_world([t.world_x, t.world_y]);
                match t.side {
                    Side::Radiant => rad_p = p.clamp(0.0, 0.15),
                    Side::Dire => dire_p = p.clamp(0.80, 0.98),
                }
            }
        }
        (rad_p, dire_p)
    }
}

pub fn lane_zh_name(lane: u8) -> &'static str {
    match lane {
        0 => "上路",
        1 => "中路",
        _ => "下路",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map_data::{
        MapOverviewBounds, TacticalZone, TacticalZoneId, MAP_GEOMETRY_SCHEMA_VERSION,
    };
    use crate::types::TARGET_DOTA_PATCH;

    fn make_lane_geom() -> MapGeometry742a {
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
        // Realistic ~15,000-unit mid & ~22,000-unit side splines
        let top = vec![[-6500.0, -4200.0], [-6200.0, 5400.0], [5200.0, 4900.0]];
        let mid = vec![[-4800.0, -4300.0], [0.0, 0.0], [5200.0, 4800.0]];
        let bot = vec![[-4000.0, -6100.0], [6000.0, -5600.0], [5300.0, 4800.0]];
        MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers: Vec::new(),
            camps: Vec::new(),
            objectives: Vec::new(),
            lane_splines: [top, mid, bot],
            zones,
            hero_move_speeds: HashMap::new(),
            grid_nav: None,
        }
    }

    #[test]
    fn spline_sampler_and_forecast_produce_current_and_upcoming_wave_windows() {
        let geom = make_lane_geom();
        let mut fc = LaneWaveForecaster::new(&geom);
        let self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: -4000.0,
            ypos: -4000.0,
            last_hits: 50,
            ..Default::default()
        };
        let fronts = [
            CreepFrontState {
                lane: 0,
                progress_rad_to_dire: Some(0.45),
                ..Default::default()
            },
            CreepFrontState {
                lane: 1,
                progress_rad_to_dire: Some(0.50),
                ..Default::default()
            },
            CreepFrontState {
                lane: 2,
                progress_rad_to_dire: Some(0.38),
                velocity_progress_per_sec: -0.002,
                ..Default::default()
            },
        ];
        let towers = HashMap::new();
        fc.update(&geom, 610, false, &fronts, &towers, &self_hero);

        let waves = fc.forecast_farmable_waves(&geom, Side::Radiant, 610, 60.0, &towers);
        // Expect both active current clash waves and upcoming deterministic 30s waves
        assert!(
            waves.iter().any(|w| w.lane == 2 && !w.is_upcoming),
            "expected current bot wave"
        );
        assert!(
            waves
                .iter()
                .any(|w| w.lane == 2 && w.is_upcoming && w.earliest_arrive_sec > 0.0),
            "expected upcoming timed bot wave"
        );
        // Occluded frame (None) should smoothly keep bot front near 0.38 instead of resetting
        let occluded = [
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
        ];
        fc.update(&geom, 614, false, &occluded, &towers, &self_hero);
        assert!(
            (fc.lane_front_progress(2) - 0.38).abs() < 0.05,
            "occluded lane should hold smoothly near 0.38, got {}",
            fc.lane_front_progress(2)
        );
    }

    #[test]
    fn unopposed_enemy_wave_tracks_exact_front_and_ally_only_push_avoids_phantom_wave() {
        let geom = make_lane_geom();
        let mut fc = LaneWaveForecaster::new(&geom);
        let self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: -4000.0,
            ypos: -4000.0,
            last_hits: 50,
            ..Default::default()
        };
        let towers = HashMap::new();

        // Top: only Radiant creeps pushing at 0.72 (NO Dire creeps -> no active wave for Radiant!)
        // Bot: Dire creeps pushing unopposed at 0.34, Radiant wave far behind at 0.14 (not clashing)
        let fronts = [
            CreepFrontState {
                lane: 0,
                progress_rad_to_dire: Some(0.72),
                rad_front_progress: Some(0.72),
                dire_front_progress: None,
                is_clashing: false,
                ..Default::default()
            },
            CreepFrontState {
                lane: 1,
                ..Default::default()
            },
            CreepFrontState {
                lane: 2,
                progress_rad_to_dire: Some(0.34),
                rad_front_progress: Some(0.14),
                dire_front_progress: Some(0.34),
                is_clashing: false,
                ..Default::default()
            },
        ];
        fc.update(&geom, 720, false, &fronts, &towers, &self_hero);

        let rad_waves = fc.forecast_farmable_waves(&geom, Side::Radiant, 720, 70.0, &towers);
        assert!(
            !rad_waves.iter().any(|w| w.lane == 0 && !w.is_upcoming),
            "Radiant must NOT get a fake current-wave lure on Top when only Radiant creeps exist"
        );
        let bot_now = rad_waves
            .iter()
            .find(|w| w.lane == 2 && !w.is_upcoming)
            .expect("Radiant must see active unopposed Dire wave on Bot");
        let bot_sampler = LaneSplineSampler::from_points(&geom.lane_splines[2]);
        let (p_reported, _) = bot_sampler.project_world(bot_now.world_pos);
        assert!(
            (p_reported - 0.34).abs() < 0.03,
            "unopposed Dire wave should be reported right at 0.34 (not averaged with 0.14), got {p_reported:.3}"
        );

        // From Dire perspective on the exact same frame, Top HAS a live incoming Radiant wave at 0.72!
        let dire_waves = fc.forecast_farmable_waves(&geom, Side::Dire, 720, 70.0, &towers);
        assert!(
            dire_waves.iter().any(|w| w.lane == 0 && !w.is_upcoming),
            "Dire must see the live unopposed Radiant wave pushing Top at 0.72"
        );
    }

    #[test]
    fn simulates_spawned_enemy_waves_marching_from_highground_with_path_uvs() {
        let geom = make_lane_geom();
        let fc = LaneWaveForecaster::new(&geom);
        let towers = HashMap::new();

        // At 10:12 (612s), the 10:00 (600s) wave spawned 12 seconds ago from Dire highground
        // and is actively marching down each lane toward the lane midpoint.
        let sim = fc.simulate_enemy_waves(&geom, Side::Radiant, 612, &towers);
        let mid_600 = sim
            .iter()
            .find(|w| w.lane == 1 && w.wave_spawn_clock == 600)
            .expect("10:00 mid wave must be simulated marching from Dire highground");
        assert!(
            !mid_600.is_clashing,
            "12s after spawn, mid wave should still be marching down from Dire highground"
        );
        assert!(
            mid_600.march_path_uvs.len() >= 2,
            "marching wave must carry curved minimap path polyline to meet point"
        );
        assert!(
            mid_600.eta_to_meet_secs > 1.0 && mid_600.eta_to_meet_secs < 40.0,
            "expected realistic ETA to mid clash, got {}",
            mid_600.eta_to_meet_secs
        );
        assert!(
            mid_600.progress_rad_to_dire > mid_600.stop_progress_rad_to_dire,
            "Dire wave for Radiant must approach from Dire side ({}) toward stop ({})",
            mid_600.progress_rad_to_dire,
            mid_600.stop_progress_rad_to_dire
        );
    }

    #[test]
    fn mid_lane_clashing_does_not_stop_top_and_bot_marching_waves() {
        let geom = make_lane_geom();
        let mut fc = LaneWaveForecaster::new(&geom);
        let towers = HashMap::new();
        let self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: -1000.0,
            ypos: -1000.0,
            ..Default::default()
        };

        // At 0:20 (`clock = 20s`):
        // - Mid lane (shorter ~14k) has ALREADY clashed at `0.48` (`is_clashing = true`).
        // - Top & Bot lanes (longer ~22k) have NOT met yet: Radiant wave at `0.28`, Dire wave
        //   visibly marching at `0.66` (`is_clashing = false`, `progress_rad_to_dire = 0.66`).
        // Top & Bot MUST keep marching toward their own ~0.47 head-on meet point instead of
        // freezing at `0.66` just because `progress_rad_to_dire` reported the marching enemy wave!
        let fronts = [
            CreepFrontState {
                lane: 0,
                progress_rad_to_dire: Some(0.66),
                rad_front_progress: Some(0.28),
                dire_front_progress: Some(0.66),
                is_clashing: false,
                ..Default::default()
            },
            CreepFrontState {
                lane: 1,
                progress_rad_to_dire: Some(0.48),
                rad_front_progress: Some(0.47),
                dire_front_progress: Some(0.49),
                is_clashing: true,
                ..Default::default()
            },
            CreepFrontState {
                lane: 2,
                progress_rad_to_dire: Some(0.66),
                rad_front_progress: Some(0.28),
                dire_front_progress: Some(0.66),
                is_clashing: false,
                ..Default::default()
            },
        ];
        fc.update(&geom, 20, false, &fronts, &towers, &self_hero);

        let sim = fc.simulate_enemy_waves(&geom, Side::Radiant, 20, &towers);
        let mid_0 = sim
            .iter()
            .find(|w| w.lane == 1 && w.wave_spawn_clock == 0)
            .expect("mid wave present");
        let top_0 = sim
            .iter()
            .find(|w| w.lane == 0 && w.wave_spawn_clock == 0)
            .expect("top wave present");
        let bot_0 = sim
            .iter()
            .find(|w| w.lane == 2 && w.wave_spawn_clock == 0)
            .expect("bot wave present");

        assert!(mid_0.is_clashing, "mid wave at 0:20 should be clashing");
        assert!(
            !top_0.is_clashing && top_0.march_path_uvs.len() >= 2,
            "top wave at 0:20 must keep marching independently toward its own meet point: {top_0:?}"
        );
        assert!(
            !bot_0.is_clashing && bot_0.march_path_uvs.len() >= 2,
            "bot wave at 0:20 must keep marching independently toward its own meet point: {bot_0:?}"
        );
        assert!(
            (top_0.stop_progress_rad_to_dire - 0.45).abs() < 0.08,
            "top meet point should be near head-on midpoint (~0.45), not frozen at 0.66, got {}",
            top_0.stop_progress_rad_to_dire
        );
    }
}
