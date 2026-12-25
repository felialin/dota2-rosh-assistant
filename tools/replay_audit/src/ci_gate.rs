//! Replay-in-the-Loop evaluation, golden fixture generation, and automated CI regression gate
//! powered directly by `rosh-core` (`TacticalEngine` + `FarmRoutePlanner`).

use crate::core_replay_eval::{
    assign_team_positions, index_combat_log_sightings, is_enemy_visible_to_ally,
    load_static_pos_rates, reconstruct_minimap_and_clock, replay_hero_id,
};
use crate::{HeroSample, ReplayDataset, TickSample};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use rosh_core::enemy_items::EnemyItemStore;
use rosh_core::farm_planner::{
    FarmRoutePlanner, MAX_ANCHOR_STEPS, MAX_IMMEDIATE_STEPS, MAX_ROUTE_STEPS,
};
use rosh_core::farm_state::{CampStateTracker, CampStatus};
use rosh_core::hero_farm_profile::HeroFarmProfile;
use rosh_core::lane_forecast::{LaneSplineSampler, LaneWaveForecaster};
use rosh_core::map_data::{MapGeometry742a, TacticalZoneId};
use rosh_core::tactical_engine::{
    RiskLevel, TacticalEngine, TacticalPriorsCatalog, ZoneDecisionState, ZoneThreatSource,
};
use rosh_core::types::{
    FallbackHeroNames, Position, SelfLiveHeroState, Side, TacticalHudMode, TARGET_DOTA_PATCH,
};
use rosh_core::vision::TrackedEnemyMotion;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// 10 strictly unseen held-out 7.42a test matches loaded from `benchmarks/splits_7.42a.json`.
fn held_out_test_match_ids() -> &'static [u64] {
    static IDS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        #[derive(Deserialize)]
        struct SplitsFile {
            patch: String,
            pinned_held_out_match_ids: Vec<u64>,
        }
        let raw = include_str!("../../../benchmarks/splits_7.42a.json");
        let parsed: SplitsFile = serde_json::from_str(raw).expect("parse splits_7.42a.json");
        assert_eq!(
            parsed.patch, TARGET_DOTA_PATCH,
            "splits_7.42a.json patch mismatch"
        );
        assert!(
            !parsed.pinned_held_out_match_ids.is_empty(),
            "empty held-out match list"
        );
        parsed.pinned_held_out_match_ids
    })
}

// ============================================================================
// Metrics Accumulators (Fog Spatiotemporal + Pre-Gank + Short-Horizon Planner)
// ============================================================================

#[derive(Debug, Default, Clone)]
pub struct FogEvalAccum {
    pub samples: [usize; 3],
    pub top1: [usize; 3],
    pub top2: [usize; 3],
    pub nll_sum: [f64; 3],
    pub brier_sum: [f64; 3],
    /// 12-bin reliability diagram accumulators for ECE across all 10/20/30s (query, zone) pairs
    pub ece_count: [u64; 12],
    pub ece_prob_sum: [f64; 12],
    pub ece_hit_sum: [f64; 12],
    /// Pre-gank 10s evaluation (when an ally dies in zone `dz`, was `dz` in top-3 danger zones?)
    pub pre_gank_events: usize,
    pub pre_gank_top3_hits: usize,
    pub pre_gank_ally_top2_hits: usize,
    pub pre_gank_mass_sum: f64,
    pub pre_gank_uniform_sum: f64,
}

impl FogEvalAccum {
    fn record_query(
        &mut self,
        bucket: usize,
        probs: &[f32; TacticalZoneId::COUNT],
        true_zi: usize,
    ) {
        self.samples[bucket] += 1;
        let mut order: [(usize, f32); TacticalZoneId::COUNT] =
            std::array::from_fn(|i| (i, probs[i]));
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        if order[0].0 == true_zi {
            self.top1[bucket] += 1;
            self.top2[bucket] += 1;
        } else if order[1].0 == true_zi {
            self.top2[bucket] += 1;
        }
        let p_true = (probs[true_zi] as f64).clamp(1e-6, 1.0);
        self.nll_sum[bucket] += -p_true.ln();

        let mut brier = 0.0f64;
        for (zi, &pf) in probs.iter().enumerate() {
            let p = (pf as f64).clamp(0.0, 1.0);
            let y = if zi == true_zi { 1.0 } else { 0.0 };
            brier += (p - y) * (p - y);
            let bin = ((p * 12.0).floor() as usize).min(11);
            self.ece_count[bin] += 1;
            self.ece_prob_sum[bin] += p;
            self.ece_hit_sum[bin] += y;
        }
        self.brier_sum[bucket] += brier;
    }

    fn record_pre_gank(
        &mut self,
        zone_scores: &[f32; TacticalZoneId::COUNT],
        death_zi: usize,
        ally_side: Side,
    ) {
        self.pre_gank_events += 1;
        let mut ranked: Vec<(usize, f32)> = (0..TacticalZoneId::COUNT)
            .filter(|&i| {
                !matches!(
                    TacticalZoneId::ALL[i],
                    TacticalZoneId::RadiantBase | TacticalZoneId::DireBase
                )
            })
            .map(|i| (i, zone_scores[i]))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        if ranked.iter().take(3).any(|&(i, _)| i == death_zi) {
            self.pre_gank_top3_hits += 1;
        }
        let mut ally_ranked: Vec<(usize, f32)> = ranked
            .iter()
            .copied()
            .filter(|&(i, _)| {
                let z = TacticalZoneId::ALL[i];
                z.owner_side() == Some(ally_side) || z.owner_side().is_none()
            })
            .collect();
        ally_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        if ally_ranked.iter().take(2).any(|&(i, _)| i == death_zi) {
            self.pre_gank_ally_top2_hits += 1;
        }
        let sum_all: f64 = ranked.iter().map(|&(_, s)| (s as f64).max(0.0)).sum();
        if sum_all > 1e-6 {
            self.pre_gank_mass_sum += (zone_scores[death_zi] as f64).max(0.0) / sum_all;
            self.pre_gank_uniform_sum += 1.0 / (ranked.len() as f64);
        }
    }

    pub fn summary(&self) -> FogMetricsReport {
        let pct = |h: usize, n: usize| {
            if n == 0 {
                0.0
            } else {
                100.0 * h as f64 / n as f64
            }
        };
        let mean = |s: f64, n: usize| if n == 0 { 0.0 } else { s / n as f64 };
        let total_ece_n: u64 = self.ece_count.iter().sum();
        let mut ece = 0.0f64;
        if total_ece_n > 0 {
            for b in 0..12 {
                if self.ece_count[b] > 0 {
                    let conf = self.ece_prob_sum[b] / self.ece_count[b] as f64;
                    let acc = self.ece_hit_sum[b] / self.ece_count[b] as f64;
                    ece += (self.ece_count[b] as f64 / total_ece_n as f64) * (acc - conf).abs();
                }
            }
        }
        let lift = if self.pre_gank_uniform_sum > 1e-9 {
            self.pre_gank_mass_sum / self.pre_gank_uniform_sum
        } else {
            0.0
        };
        FogMetricsReport {
            samples: self.samples,
            top1_pct: [
                pct(self.top1[0], self.samples[0]),
                pct(self.top1[1], self.samples[1]),
                pct(self.top1[2], self.samples[2]),
            ],
            top2_pct: [
                pct(self.top2[0], self.samples[0]),
                pct(self.top2[1], self.samples[1]),
                pct(self.top2[2], self.samples[2]),
            ],
            nll: [
                mean(self.nll_sum[0], self.samples[0]),
                mean(self.nll_sum[1], self.samples[1]),
                mean(self.nll_sum[2], self.samples[2]),
            ],
            brier_20s: mean(self.brier_sum[1], self.samples[1]),
            ece,
            pre_gank_events: self.pre_gank_events,
            pre_gank_top3_pct: pct(self.pre_gank_top3_hits, self.pre_gank_events),
            pre_gank_ally_top2_pct: pct(self.pre_gank_ally_top2_hits, self.pre_gank_events),
            pre_gank_lift: lift,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FogMetricsReport {
    pub samples: [usize; 3],
    pub top1_pct: [f64; 3],
    pub top2_pct: [f64; 3],
    pub nll: [f64; 3],
    pub brier_20s: f64,
    pub ece: f64,
    pub pre_gank_events: usize,
    pub pre_gank_top3_pct: f64,
    pub pre_gank_ally_top2_pct: f64,
    pub pre_gank_lift: f64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PlannerMetricsReport {
    pub total_ticks: usize,
    pub total_transitions: usize,
    pub step1_zone_align_pct: f64,
    pub short_horizon_zone_align_pct: f64,
    pub max_steps_observed: usize,
    pub max_immediate_steps_observed: usize,
    pub max_anchor_steps_observed: usize,
    pub critical_danger_violations: usize,
    pub replans_per_min: f64,
    pub avg_solve_us: f64,
    /// Quantitative farming gold/GPM audit windows (attributed real creep gold vs planner horizon)
    #[serde(default)]
    pub gold_eval_windows: usize,
    #[serde(default)]
    pub planned_farming_gpm: f64,
    #[serde(default)]
    pub actual_pro_farming_gpm: f64,
    #[serde(default)]
    pub aligned_window_actual_gpm: f64,
    #[serde(default)]
    pub diverged_window_actual_gpm: f64,
}

/// Symmetrical minimum-cost bipartite matching between previous-frame and current-frame
/// rendered alert rings (`len <= 3`). Counts how many optimally matched pairs moved farther
/// than `thresh` UV in a single frame. Identical function is used for discrete Top-2 and
/// `ThreatTrack` so rank swaps (`[A,B] -> [B,A]`) and brand-new 0->1 spawns are treated identically.
fn count_sym_ring_pos_jumps(prev: &[[f32; 2]], cur: &[[f32; 2]], thresh: f32) -> usize {
    let n = prev.len();
    let m = cur.len();
    let k = n.min(m);
    if k == 0 {
        return 0;
    }
    let dist = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    // Exact optimal k-pair matching for small ring sets (n, m <= 3)
    struct MatchCtx<'a> {
        prev: &'a [[f32; 2]],
        cur: &'a [[f32; 2]],
        k: usize,
        used: Vec<bool>,
        chosen: Vec<(usize, usize)>,
        best_cost: f32,
        best_pairs: Vec<(usize, usize)>,
    }
    fn dfs(i: usize, cost: f32, ctx: &mut MatchCtx<'_>) {
        if ctx.chosen.len() == ctx.k {
            if cost < ctx.best_cost {
                ctx.best_cost = cost;
                ctx.best_pairs = ctx.chosen.clone();
            }
            return;
        }
        if i == ctx.prev.len() || ctx.chosen.len() + (ctx.prev.len() - i) < ctx.k {
            return;
        }
        for j in 0..ctx.cur.len() {
            if !ctx.used[j] {
                ctx.used[j] = true;
                ctx.chosen.push((i, j));
                let a = ctx.prev[i];
                let b = ctx.cur[j];
                let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
                dfs(i + 1, cost + d, ctx);
                ctx.chosen.pop();
                ctx.used[j] = false;
            }
        }
        // Skip prev[i] if we still have enough remaining rows to match k pairs
        dfs(i + 1, cost, ctx);
    }
    let mut ctx = MatchCtx {
        prev,
        cur,
        k,
        used: vec![false; m],
        chosen: Vec::with_capacity(k),
        best_cost: f32::INFINITY,
        best_pairs: Vec::new(),
    };
    dfs(0, 0.0, &mut ctx);
    ctx.best_pairs
        .into_iter()
        .filter(|&(i, j)| dist(prev[i], cur[j]) > thresh)
        .count()
}

/// Continuous replay stability metrics comparing discrete Top-2 danger boxes (both legacy
/// all-source and apples-to-apples fog-only) vs. persistent Hungarian + One-Euro `ThreatTrack`s.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DangerStabilityReport {
    pub eval_minutes: f64,
    pub discrete_pos_jumps_per_min: f64,
    pub discrete_fog_pos_jumps_per_min: f64,
    pub track_pos_jumps_per_min: f64,
    pub jump_reduction_pct: f64,
    pub fog_jump_reduction_pct: f64,
    pub discrete_slot_flip_rate_pct: f64,
    pub discrete_fog_slot_flip_rate_pct: f64,
    pub track_slot_flip_rate_pct: f64,
    pub discrete_flash_ratio_pct: f64,
    pub discrete_fog_flash_ratio_pct: f64,
    pub track_flash_ratio_pct: f64,
}

#[derive(Debug, Default)]
struct DangerStabilityAccum {
    eval_secs: f64,
    disc_pos_jumps: usize,
    disc_active_frames: usize,
    disc_slot_flips: usize,
    disc_total_episodes: usize,
    disc_flash_episodes: usize,
    disc_fog_pos_jumps: usize,
    disc_fog_active_frames: usize,
    disc_fog_slot_flips: usize,
    disc_fog_total_episodes: usize,
    disc_fog_flash_episodes: usize,
    track_pos_jumps: usize,
    track_active_frames: usize,
    track_slot_flips: usize,
    track_total_episodes: usize,
    track_flash_episodes: usize,
}

#[derive(Debug, Default)]
struct PerspectiveStabilityState {
    prev_disc_zones: Vec<TacticalZoneId>,
    prev_disc_uvs: Vec<[f32; 2]>,
    disc_zone_age_secs: HashMap<TacticalZoneId, f32>,
    prev_disc_fog_zones: Vec<TacticalZoneId>,
    prev_disc_fog_uvs: Vec<[f32; 2]>,
    disc_fog_zone_age_secs: HashMap<TacticalZoneId, f32>,
    prev_track_ids: Vec<u32>,
    prev_track_uvs: Vec<[f32; 2]>,
    prev_track_ttl: HashMap<u32, f32>,
    track_active_age_secs: HashMap<u32, f32>,
}

impl PerspectiveStabilityState {
    fn observe(
        &mut self,
        snap: &rosh_core::tactical_engine::TacticalSnapshotPayload,
        dt: f32,
        acc: &mut DangerStabilityAccum,
    ) {
        const JUMP_UV_THRESH: f32 = 0.10;
        const FLASH_MAX_SECS: f32 = 3.0;
        acc.eval_secs += dt as f64;

        // 1. Legacy all-source discrete Top-2 danger zones (order-invariant set & symmetrical matching)
        let mut cur_disc_zones: Vec<TacticalZoneId> =
            snap.top_danger_zones.iter().take(2).copied().collect();
        let cur_disc_uvs: Vec<[f32; 2]> = cur_disc_zones
            .iter()
            .map(|zid| {
                let z = &snap.zones[zid.index()];
                z.anchor_uv.unwrap_or(z.center_uv)
            })
            .collect();
        cur_disc_zones.sort_by_key(|z| z.index());
        if !cur_disc_zones.is_empty() || !self.prev_disc_zones.is_empty() {
            acc.disc_active_frames += 1;
            if cur_disc_zones != self.prev_disc_zones {
                acc.disc_slot_flips += 1;
            }
        }
        acc.disc_pos_jumps +=
            count_sym_ring_pos_jumps(&self.prev_disc_uvs, &cur_disc_uvs, JUMP_UV_THRESH);
        let mut next_disc_age: HashMap<TacticalZoneId, f32> = HashMap::new();
        for &zid in &cur_disc_zones {
            let age = self.disc_zone_age_secs.get(&zid).copied().unwrap_or(0.0) + dt;
            next_disc_age.insert(zid, age);
        }
        for (zid, age) in &self.disc_zone_age_secs {
            if !next_disc_age.contains_key(zid) {
                acc.disc_total_episodes += 1;
                if *age < FLASH_MAX_SECS {
                    acc.disc_flash_episodes += 1;
                }
            }
        }
        self.disc_zone_age_secs = next_disc_age;
        self.prev_disc_zones = cur_disc_zones;
        self.prev_disc_uvs = cur_disc_uvs;

        // 2. Apples-to-apples Fog-Only discrete Top-2 subset
        let mut cur_fog_zones: Vec<TacticalZoneId> = snap
            .top_danger_zones
            .iter()
            .take(2)
            .copied()
            .filter(|zid| {
                matches!(
                    snap.zones[zid.index()].threat_source,
                    ZoneThreatSource::FogAmbush | ZoneThreatSource::SmokeFog
                )
            })
            .collect();
        let cur_fog_uvs: Vec<[f32; 2]> = cur_fog_zones
            .iter()
            .map(|zid| {
                let z = &snap.zones[zid.index()];
                z.anchor_uv.unwrap_or(z.center_uv)
            })
            .collect();
        cur_fog_zones.sort_by_key(|z| z.index());
        if !cur_fog_zones.is_empty() || !self.prev_disc_fog_zones.is_empty() {
            acc.disc_fog_active_frames += 1;
            if cur_fog_zones != self.prev_disc_fog_zones {
                acc.disc_fog_slot_flips += 1;
            }
        }
        acc.disc_fog_pos_jumps +=
            count_sym_ring_pos_jumps(&self.prev_disc_fog_uvs, &cur_fog_uvs, JUMP_UV_THRESH);
        let mut next_fog_age: HashMap<TacticalZoneId, f32> = HashMap::new();
        for &zid in &cur_fog_zones {
            let age = self
                .disc_fog_zone_age_secs
                .get(&zid)
                .copied()
                .unwrap_or(0.0)
                + dt;
            next_fog_age.insert(zid, age);
        }
        for (zid, age) in &self.disc_fog_zone_age_secs {
            if !next_fog_age.contains_key(zid) {
                acc.disc_fog_total_episodes += 1;
                if *age < FLASH_MAX_SECS {
                    acc.disc_fog_flash_episodes += 1;
                }
            }
        }
        self.disc_fog_zone_age_secs = next_fog_age;
        self.prev_disc_fog_zones = cur_fog_zones;
        self.prev_disc_fog_uvs = cur_fog_uvs;

        // 3. Persistent ThreatTracks (exact same symmetrical matching & active-only episode age)
        let active_tracks: Vec<&rosh_core::tactical_engine::ThreatTrack> = snap
            .threat_tracks
            .iter()
            .filter(|t| t.confirmed && t.opacity > 0.02)
            .collect();
        let mut cur_track_ids: Vec<u32> = active_tracks.iter().map(|t| t.track_id).collect();
        cur_track_ids.sort_unstable();
        let cur_track_uvs: Vec<[f32; 2]> = active_tracks.iter().map(|t| t.uv).collect();
        if !cur_track_ids.is_empty() || !self.prev_track_ids.is_empty() {
            acc.track_active_frames += 1;
            if cur_track_ids != self.prev_track_ids {
                acc.track_slot_flips += 1;
            }
        }
        acc.track_pos_jumps +=
            count_sym_ring_pos_jumps(&self.prev_track_uvs, &cur_track_uvs, JUMP_UV_THRESH);
        let mut next_track_age: HashMap<u32, f32> = HashMap::new();
        let mut next_track_ttl: HashMap<u32, f32> = HashMap::new();
        for tr in &active_tracks {
            let prev_age = self
                .track_active_age_secs
                .get(&tr.track_id)
                .copied()
                .unwrap_or(0.0);
            // Exclude fade-out coasting frames (where missing_ttl_secs dropped below previous TTL)
            // so coasting TTL cannot artificially inflate episode duration past FLASH_MAX_SECS.
            let is_coasting = self
                .prev_track_ttl
                .get(&tr.track_id)
                .is_some_and(|&prev_ttl| tr.missing_ttl_secs + 0.05 < prev_ttl);
            let age = if is_coasting { prev_age } else { prev_age + dt };
            next_track_age.insert(tr.track_id, age);
            next_track_ttl.insert(tr.track_id, tr.missing_ttl_secs);
        }
        for (tid, age) in &self.track_active_age_secs {
            if !next_track_age.contains_key(tid) {
                acc.track_total_episodes += 1;
                if *age < FLASH_MAX_SECS {
                    acc.track_flash_episodes += 1;
                }
            }
        }
        self.prev_track_ids = cur_track_ids;
        self.prev_track_uvs = cur_track_uvs;
        self.prev_track_ttl = next_track_ttl;
        self.track_active_age_secs = next_track_age;
    }

    fn finish(self, acc: &mut DangerStabilityAccum) {
        const FLASH_MAX_SECS: f32 = 3.0;
        for (_, age) in self.disc_zone_age_secs {
            acc.disc_total_episodes += 1;
            if age < FLASH_MAX_SECS {
                acc.disc_flash_episodes += 1;
            }
        }
        for (_, age) in self.disc_fog_zone_age_secs {
            acc.disc_fog_total_episodes += 1;
            if age < FLASH_MAX_SECS {
                acc.disc_fog_flash_episodes += 1;
            }
        }
        for (_, age) in self.track_active_age_secs {
            acc.track_total_episodes += 1;
            if age < FLASH_MAX_SECS {
                acc.track_flash_episodes += 1;
            }
        }
    }
}

impl DangerStabilityAccum {
    fn summary(&self) -> DangerStabilityReport {
        let mins = (self.eval_secs / 60.0).max(1e-6);
        let disc_jpm = self.disc_pos_jumps as f64 / mins;
        let disc_fog_jpm = self.disc_fog_pos_jumps as f64 / mins;
        let track_jpm = self.track_pos_jumps as f64 / mins;
        let jump_red = if disc_jpm > 1e-6 {
            (1.0 - track_jpm / disc_jpm) * 100.0
        } else {
            100.0
        };
        let fog_jump_red = if disc_fog_jpm > 1e-6 {
            (1.0 - track_jpm / disc_fog_jpm) * 100.0
        } else {
            100.0
        };
        let pct = |n: usize, d: usize| {
            if d == 0 {
                0.0
            } else {
                100.0 * n as f64 / d as f64
            }
        };
        DangerStabilityReport {
            eval_minutes: mins,
            discrete_pos_jumps_per_min: disc_jpm,
            discrete_fog_pos_jumps_per_min: disc_fog_jpm,
            track_pos_jumps_per_min: track_jpm,
            jump_reduction_pct: jump_red,
            fog_jump_reduction_pct: fog_jump_red,
            discrete_slot_flip_rate_pct: pct(self.disc_slot_flips, self.disc_active_frames),
            discrete_fog_slot_flip_rate_pct: pct(
                self.disc_fog_slot_flips,
                self.disc_fog_active_frames,
            ),
            track_slot_flip_rate_pct: pct(self.track_slot_flips, self.track_active_frames),
            discrete_flash_ratio_pct: pct(self.disc_flash_episodes, self.disc_total_episodes),
            discrete_fog_flash_ratio_pct: pct(
                self.disc_fog_flash_episodes,
                self.disc_fog_total_episodes,
            ),
            track_flash_ratio_pct: pct(self.track_flash_episodes, self.track_total_episodes),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenFixture742a {
    pub patch: String,
    pub schema_version: u32,
    pub description: String,
    pub geometry: MapGeometry742a,
    pub replays: Vec<ReplayDataset>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiBaseline742a {
    pub patch: String,
    pub description: String,
    /// Minimum required metrics for `rosh-core` Calibrated GBDT fog model
    pub min_top1_10s_pct: f64,
    pub min_top1_20s_pct: f64,
    pub min_top1_30s_pct: f64,
    pub min_top2_10s_pct: f64,
    pub min_top2_20s_pct: f64,
    pub min_top2_30s_pct: f64,
    pub max_nll_10s: f64,
    pub max_nll_20s: f64,
    pub max_nll_30s: f64,
    pub max_brier_20s: f64,
    pub max_ece: f64,
    pub min_pre_gank_lift: f64,
    /// Minimum required metrics for `rosh-core` Short-Horizon Farm Planner
    pub max_route_steps: usize,
    pub max_immediate_steps: usize,
    pub max_anchor_steps: usize,
    pub max_critical_danger_violations: usize,
    pub min_short_horizon_zone_align_pct: f64,
    pub max_avg_solve_us: f64,
    #[serde(default)]
    pub min_aligned_gpm_lift_pct: f64,
    /// Minimum required jump-rate reduction (%) of persistent ThreatTracks vs discrete Top-2
    #[serde(default)]
    pub min_danger_jump_reduction_pct: f64,
}

#[inline]
fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

// ============================================================================
// Core Evaluation Engine (Runs Exact `rosh-core` on ReplayDataset Slice)
// ============================================================================

pub struct FullCoreEvalResult {
    pub hold: FogMetricsReport,
    pub legacy_hmm: FogMetricsReport,
    pub gbdt_core: FogMetricsReport,
    pub planner: PlannerMetricsReport,
    pub stability: DangerStabilityReport,
}

pub fn evaluate_datasets_with_rosh_core(
    datasets: &[ReplayDataset],
    geom: &MapGeometry742a,
) -> Result<FullCoreEvalResult, Box<dyn Error>> {
    geom.validate_source_quality()?;
    let priors = TacticalPriorsCatalog::load_embedded()?;
    let pos_rates = load_static_pos_rates();
    let lane_samplers = [
        LaneSplineSampler::from_points(&geom.lane_splines[0]),
        LaneSplineSampler::from_points(&geom.lane_splines[1]),
        LaneSplineSampler::from_points(&geom.lane_splines[2]),
    ];
    let hero_names = FallbackHeroNames;

    let mut hold_acc = FogEvalAccum::default();
    let mut legacy_acc = FogEvalAccum::default();
    let mut gbdt_acc = FogEvalAccum::default();
    let mut stability_acc = DangerStabilityAccum::default();

    // Short-horizon planner accumulators (evaluated on Pos 1 & Pos 2 cores)
    let mut planner_ticks = 0usize;
    let mut planner_transitions = 0usize;
    let mut planner_step1_hits = 0usize;
    let mut planner_sh_hits = 0usize;
    let mut planner_max_steps = 0usize;
    let mut planner_max_imm = 0usize;
    let mut planner_max_anc = 0usize;
    let mut planner_danger_viol = 0usize;
    let mut planner_replans = 0usize;
    let mut planner_farm_mins = 0.0f64;
    let mut planner_solve_us_sum = 0u128;
    let mut gold_windows = 0usize;
    let mut planned_gpm_sum = 0.0f64;
    let mut actual_gpm_sum = 0.0f64;
    let mut aligned_gold_windows = 0usize;
    let mut aligned_actual_gpm_sum = 0.0f64;
    let mut diverged_gold_windows = 0usize;
    let mut diverged_actual_gpm_sum = 0.0f64;

    for dataset in datasets {
        if dataset.game_build < 7045 {
            return Err(format!(
                "拒绝非 7.42a 录像 {} (build={})",
                dataset.match_id, dataset.game_build
            )
            .into());
        }

        for ally_team in [2u32, 3u32] {
            let ally_side = if ally_team == 2 {
                Side::Radiant
            } else {
                Side::Dire
            };
            let enemy_team = if ally_team == 2 { 3 } else { 2 };
            let enemy_base = match ally_side.opposite() {
                Side::Radiant => TacticalZoneId::RadiantBase,
                Side::Dire => TacticalZoneId::DireBase,
            };

            let cl_sightings = index_combat_log_sightings(&dataset.visibility_events, ally_team);

            let mut ally_ids = Vec::new();
            let mut enemy_ids = Vec::new();
            for f in &dataset.samples {
                if f.heroes.len() >= 10 {
                    for h in &f.heroes {
                        let hid = replay_hero_id(&h.hero);
                        if h.team == ally_team && !ally_ids.contains(&hid) {
                            ally_ids.push(hid);
                        } else if h.team == enemy_team && !enemy_ids.contains(&hid) {
                            enemy_ids.push(hid);
                        }
                    }
                    break;
                }
            }
            if enemy_ids.len() < 5 || ally_ids.len() < 5 {
                continue;
            }
            let ally_roster = assign_team_positions(&ally_ids, &pos_rates);
            let enemy_roster = assign_team_positions(&enemy_ids, &pos_rates);
            let ally_core_ids: HashSet<u32> = ally_roster
                .iter()
                .filter(|(_, p)| matches!(p, Position::Safe | Position::Mid | Position::Off))
                .map(|&(hid, _)| hid)
                .collect();

            // Select ally Pos 1 (Carry) for short-horizon farm planner evaluation
            let carry_hid = ally_roster
                .iter()
                .find(|(_, p)| *p == Position::Safe)
                .map(|&(hid, _)| hid)
                .unwrap_or(ally_roster[0].0);
            let carry_pos_rates = pos_rates.get(&carry_hid).copied();

            // Pre-extract carry camp visits (stay <= 680u for >= 2 sampled frames)
            let mut carry_camp_visits: Vec<(i32, usize, TacticalZoneId)> = Vec::new();
            let mut cur_camp: Option<(usize, i32, usize)> = None;
            for f in &dataset.samples {
                if f.clock_secs < 300 || f.paused {
                    continue;
                }
                let Some(ch) = f.heroes.iter().find(|h| {
                    h.team == ally_team && replay_hero_id(&h.hero) == carry_hid && h.alive
                }) else {
                    continue;
                };
                let near_camp = geom
                    .camps
                    .iter()
                    .enumerate()
                    .map(|(ci, c)| (ci, dist2d([ch.x, ch.y], [c.world_x, c.world_y])))
                    .filter(|&(_, d)| d <= 680.0)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(ci, _)| ci);
                match (cur_camp, near_camp) {
                    (Some((ci, sc, cnt)), Some(nci)) if ci == nci => {
                        cur_camp = Some((ci, sc, cnt + 1));
                    }
                    (Some((ci, sc, cnt)), other) => {
                        if cnt >= 2 {
                            carry_camp_visits.push((sc, ci, geom.camps[ci].zone_id));
                        }
                        cur_camp = other.map(|nci| (nci, f.clock_secs, 1));
                    }
                    (None, Some(nci)) => cur_camp = Some((nci, f.clock_secs, 1)),
                    (None, None) => {}
                }
            }

            // Pre-attribute real lane/neutral creep gold events (`gold_reason` 13 or 14) to the
            // evaluated Pos 1 carry by nearest alive hero proximity at the event tick.
            let mut carry_creep_gold: Vec<(i32, u32)> = Vec::new();
            let mut carry_zone_timeline: Vec<(i32, TacticalZoneId)> = Vec::new();
            for f in &dataset.samples {
                if let Some(ch) = f.heroes.iter().find(|h| {
                    h.team == ally_team && replay_hero_id(&h.hero) == carry_hid && h.alive
                }) {
                    carry_zone_timeline.push((f.clock_secs, geom.locate_zone(ch.x, ch.y)));
                }
            }
            if !dataset.resource_events.is_empty() && !dataset.samples.is_empty() {
                for ev in &dataset.resource_events {
                    if ev.event_type != "DotaCombatlogGold" {
                        continue;
                    }
                    if !matches!(ev.gold_reason, Some(13 | 14)) {
                        continue;
                    }
                    let (Some(val), Some(gx), Some(gy)) = (ev.value, ev.location_x, ev.location_y)
                    else {
                        continue;
                    };
                    if val == 0 || val > 400 {
                        continue;
                    }
                    let idx = dataset
                        .samples
                        .partition_point(|s| s.tick < ev.tick)
                        .min(dataset.samples.len() - 1);
                    let f = if idx > 0
                        && ev.tick.abs_diff(dataset.samples[idx - 1].tick)
                            < ev.tick.abs_diff(dataset.samples[idx].tick)
                    {
                        &dataset.samples[idx - 1]
                    } else {
                        &dataset.samples[idx]
                    };
                    if f.tick.abs_diff(ev.tick) > 90 {
                        continue;
                    }
                    let nearest = f
                        .heroes
                        .iter()
                        .filter(|h| h.alive)
                        .map(|h| (h, dist2d([h.x, h.y], [gx, gy])))
                        .min_by(|a, b| a.1.total_cmp(&b.1));
                    if let Some((nh, d)) = nearest {
                        if nh.team == ally_team
                            && replay_hero_id(&nh.hero) == carry_hid
                            && d <= 1250.0
                        {
                            carry_creep_gold.push((f.clock_secs, val));
                        }
                    }
                }
                carry_creep_gold.sort_by_key(|&(c, _)| c);
            }
            let mut last_gold_eval_clock = -999i32;

            let mut engine_gbdt =
                TacticalEngine::new(ally_side, &enemy_roster, geom, priors.clone());
            let mut engine_legacy =
                TacticalEngine::new_legacy_hmm(ally_side, &enemy_roster, geom, priors.clone());
            let item_store = EnemyItemStore::new(&priors.key_items);

            let mut planner = FarmRoutePlanner::new(geom);
            let mut camp_tracker = CampStateTracker::new(geom.camps.len(), 0);
            let mut lane_forecaster = LaneWaveForecaster::new(geom);
            let mut last_replan_clock = -999;
            let mut visit_cursor = 0usize;
            let mut first_farm_clock: Option<i32> = None;
            let mut last_farm_clock: i32 = 300;

            let mut tracked: HashMap<u32, TrackedEnemyMotion> = enemy_roster
                .iter()
                .map(|&(hid, _)| (hid, TrackedEnemyMotion::new(hid)))
                .collect();
            let mut was_enemy_alive: HashMap<u32, bool> =
                enemy_roster.iter().map(|&(hid, _)| (hid, true)).collect();
            let mut prev_ally_alive: HashMap<u32, bool> =
                ally_roster.iter().map(|&(hid, _)| (hid, true)).collect();

            // Rolling 10s history of zone danger scores for pre-gank evaluation
            let mut hist_hold: VecDeque<(i32, [f32; TacticalZoneId::COUNT])> =
                VecDeque::with_capacity(16);
            let mut hist_legacy: VecDeque<(i32, [f32; TacticalZoneId::COUNT])> =
                VecDeque::with_capacity(16);
            let mut hist_gbdt: VecDeque<(i32, [f32; TacticalZoneId::COUNT])> =
                VecDeque::with_capacity(16);

            let mut prev_clock: Option<i32> = None;
            let mut stab_state = PerspectiveStabilityState::default();

            for frame in &dataset.samples {
                if frame.paused || frame.clock_secs < 0 {
                    continue;
                }
                let dt = prev_clock
                    .map(|pc| (frame.clock_secs - pc).clamp(1, 5) as f32)
                    .unwrap_or(1.0);
                prev_clock = Some(frame.clock_secs);

                let (mm, map_clock) = reconstruct_minimap_and_clock(
                    frame,
                    geom,
                    &lane_samplers,
                    ally_team,
                    &ally_core_ids,
                );

                // Update causal enemy tracks (ZERO fog leakage!)
                let mut enemy_truth: HashMap<u32, &HeroSample> = HashMap::new();
                for h in &frame.heroes {
                    if h.team != enemy_team {
                        continue;
                    }
                    let hid = replay_hero_id(&h.hero);
                    enemy_truth.insert(hid, h);
                    let Some(tr) = tracked.get_mut(&hid) else {
                        continue;
                    };
                    let prev_alive = was_enemy_alive.get(&hid).copied().unwrap_or(true);
                    tr.alive = h.alive;
                    if !h.alive {
                        tr.visible_now = false;
                        tr.missing_secs = 0.0;
                        was_enemy_alive.insert(hid, false);
                        continue;
                    }
                    if !prev_alive && h.alive {
                        was_enemy_alive.insert(hid, true);
                        let bc = geom.zones[enemy_base.index()].center_world;
                        tr.visible_now = false;
                        tr.last_seen_world = Some(bc);
                        tr.last_seen_uv = Some(geom.overview.world_to_uv(bc[0], bc[1]));
                        tr.last_seen_zone = Some(enemy_base);
                        tr.last_seen_clock = Some(frame.clock_secs);
                        tr.missing_secs = 1.0;
                        tr.velocity_world_per_sec = [0.0, 0.0];
                        tr.last_facing_world = None;
                        tr.last_facing_confidence = 0.0;
                        continue;
                    }
                    let vis = is_enemy_visible_to_ally(frame, h, ally_team, &cl_sightings);
                    if vis {
                        let cur_w = [h.x, h.y];
                        if let Some(prev_w) = tr.last_seen_world {
                            if tr.visible_now {
                                let vx = (cur_w[0] - prev_w[0]) / dt;
                                let vy = (cur_w[1] - prev_w[1]) / dt;
                                tr.velocity_world_per_sec = [
                                    0.5 * tr.velocity_world_per_sec[0] + 0.5 * vx,
                                    0.5 * tr.velocity_world_per_sec[1] + 0.5 * vy,
                                ];
                            } else {
                                tr.velocity_world_per_sec = [0.0, 0.0];
                            }
                        }
                        let rad = h.yaw_deg.to_radians();
                        tr.visible_now = true;
                        tr.last_seen_world = Some(cur_w);
                        tr.last_seen_uv = Some(geom.overview.world_to_uv(cur_w[0], cur_w[1]));
                        tr.last_seen_zone = Some(geom.locate_zone(cur_w[0], cur_w[1]));
                        tr.last_seen_clock = Some(frame.clock_secs);
                        tr.last_facing_world = Some([rad.cos(), rad.sin()]);
                        tr.last_facing_confidence = 0.85;
                        tr.missing_secs = 0.0;
                        tr.observation_confidence = 0.95;
                    } else {
                        tr.visible_now = false;
                        if tr.last_seen_clock.is_some() {
                            tr.missing_secs += dt;
                        }
                    }
                }

                // Construct self hero state for the ally Pos 1 carry
                let carry_sample = frame
                    .heroes
                    .iter()
                    .find(|h| h.team == ally_team && replay_hero_id(&h.hero) == carry_hid);
                let self_hero = if let Some(cs) = carry_sample {
                    let hp_pct = if cs.max_health > 0 {
                        ((cs.health.max(0) as f32 / cs.max_health as f32) * 100.0).round() as u8
                    } else {
                        85
                    };
                    let inv = if frame.clock_secs >= 900 {
                        vec!["power_treads".into(), "bfury".into(), "manta".into()]
                    } else if frame.clock_secs >= 480 {
                        vec!["power_treads".into()]
                    } else {
                        vec!["boots".into()]
                    };
                    SelfLiveHeroState {
                        hero_id: Some(carry_hid),
                        level: cs.level.max(1),
                        xpos: cs.x,
                        ypos: cs.y,
                        has_pos: true,
                        alive: cs.alive,
                        health_percent: hp_pct,
                        mana_percent: 80,
                        tp_ready: true,
                        inventory_slugs: inv,
                        ..Default::default()
                    }
                } else {
                    SelfLiveHeroState::default()
                };

                // Run BOTH `rosh-core` engines identically!
                let snap_gbdt = engine_gbdt.evaluate_tick(
                    geom,
                    &map_clock,
                    &self_hero,
                    &mm,
                    &tracked,
                    &item_store,
                    &hero_names,
                    TacticalHudMode::Farm,
                    true,
                );
                let snap_legacy = engine_legacy.evaluate_tick(
                    geom,
                    &map_clock,
                    &self_hero,
                    &mm,
                    &tracked,
                    &item_store,
                    &hero_names,
                    TacticalHudMode::Farm,
                    true,
                );

                if frame.clock_secs >= 180 {
                    stab_state.observe(&snap_gbdt, dt, &mut stability_acc);
                }

                // Score Hold, Legacy-54-HMM, and GBDT-Calibrated on missing enemies
                let mut hold_zone_mass = [0.0f32; TacticalZoneId::COUNT];
                let mut legacy_zone_danger = [0.0f32; TacticalZoneId::COUNT];
                let mut gbdt_zone_danger = [0.0f32; TacticalZoneId::COUNT];
                for z in &snap_legacy.zones {
                    legacy_zone_danger[z.zone_id.index()] = z.danger_score;
                }
                for z in &snap_gbdt.zones {
                    gbdt_zone_danger[z.zone_id.index()] = z.danger_score;
                }

                for &(hid, _) in &enemy_roster {
                    let Some(tr) = tracked.get(&hid) else {
                        continue;
                    };
                    if let Some(lz) = tr.last_seen_zone {
                        if tr.alive {
                            hold_zone_mass[lz.index()] += 1.0;
                        }
                    }
                    if !tr.alive || tr.visible_now || tr.last_seen_zone.is_none() {
                        continue;
                    }
                    let bucket = if (8.0..15.0).contains(&tr.missing_secs) {
                        0usize
                    } else if (15.0..25.0).contains(&tr.missing_secs) {
                        1usize
                    } else if (25.0..=40.0).contains(&tr.missing_secs) {
                        2usize
                    } else {
                        continue;
                    };
                    let Some(th) = enemy_truth.get(&hid) else {
                        continue;
                    };
                    if !th.alive {
                        continue;
                    }
                    let true_zi = geom.locate_zone(th.x, th.y).index();

                    let lz_idx = tr.last_seen_zone.unwrap().index();
                    let mut hold_p =
                        [0.10 / (TacticalZoneId::COUNT as f32 - 1.0); TacticalZoneId::COUNT];
                    hold_p[lz_idx] = 0.90;
                    hold_acc.record_query(bucket, &hold_p, true_zi);

                    if let Some(lp) = engine_legacy.enemy_zone_probs(hid) {
                        legacy_acc.record_query(bucket, lp, true_zi);
                    }
                    if let Some(gp) = engine_gbdt.enemy_zone_probs(hid) {
                        gbdt_acc.record_query(bucket, gp, true_zi);
                    }
                }

                // Check ally hero deaths for Pre-Gank 10s recall & lift (using danger snapshot from ~5..10s prior)
                for h in &frame.heroes {
                    if h.team != ally_team {
                        continue;
                    }
                    let hid = replay_hero_id(&h.hero);
                    let was_alive = prev_ally_alive.get(&hid).copied().unwrap_or(true);
                    if was_alive && !h.alive && frame.clock_secs >= 180 {
                        let death_zi = geom.locate_zone(h.x, h.y).index();
                        let pick_prior =
                            |hist: &VecDeque<(i32, [f32; TacticalZoneId::COUNT])>| -> Option<[f32; TacticalZoneId::COUNT]> {
                                hist.iter()
                                    .rev()
                                    .find(|&&(t, _)| frame.clock_secs - t >= 4 && frame.clock_secs - t <= 12)
                                    .map(|&(_, sc)| sc)
                            };
                        if let Some(sc) = pick_prior(&hist_hold) {
                            hold_acc.record_pre_gank(&sc, death_zi, ally_side);
                        }
                        if let Some(sc) = pick_prior(&hist_legacy) {
                            legacy_acc.record_pre_gank(&sc, death_zi, ally_side);
                        }
                        if let Some(sc) = pick_prior(&hist_gbdt) {
                            gbdt_acc.record_pre_gank(&sc, death_zi, ally_side);
                        }
                    }
                    prev_ally_alive.insert(hid, h.alive);
                }

                hist_hold.push_back((frame.clock_secs, hold_zone_mass));
                hist_legacy.push_back((frame.clock_secs, legacy_zone_danger));
                hist_gbdt.push_back((frame.clock_secs, gbdt_zone_danger));
                while hist_hold
                    .front()
                    .is_some_and(|&(t, _)| frame.clock_secs - t > 15)
                {
                    hist_hold.pop_front();
                    hist_legacy.pop_front();
                    hist_gbdt.pop_front();
                }

                // Short-Horizon Farm Planner evaluation (minutes 5..25 while carry is alive)
                if (300..=1560).contains(&frame.clock_secs) && self_hero.alive && self_hero.has_pos
                {
                    if first_farm_clock.is_none() {
                        first_farm_clock = Some(frame.clock_secs);
                    }
                    last_farm_clock = frame.clock_secs;
                    let newly_cleared =
                        camp_tracker.update(geom, frame.clock_secs, false, &self_hero, None);
                    for &(vc, vci, _) in &carry_camp_visits {
                        if vc + 4 == frame.clock_secs || vc + 5 == frame.clock_secs {
                            camp_tracker.set_camp_status(vci, CampStatus::Cleared);
                        }
                    }
                    let tower_alive: HashMap<String, bool> = map_clock
                        .building_hp
                        .iter()
                        .map(|(k, &(hp, _))| (k.clone(), hp > 0))
                        .collect();
                    lane_forecaster.update(
                        geom,
                        frame.clock_secs,
                        false,
                        &mm.creep_fronts,
                        &tower_alive,
                        &self_hero,
                    );
                    let waves = lane_forecaster.forecast_farmable_waves(
                        geom,
                        ally_side,
                        frame.clock_secs,
                        60.0,
                        &tower_alive,
                    );
                    let ally_others: Vec<[f32; 2]> = mm
                        .ally_core_positions
                        .iter()
                        .filter(|&&(hid, _)| hid != carry_hid)
                        .map(|&(_, w)| w)
                        .collect();
                    let profile = HeroFarmProfile::build(
                        Some(carry_hid),
                        geom,
                        &self_hero,
                        camp_tracker.recent_observations(),
                    );
                    let t0 = Instant::now();
                    let plan_opt = planner.update_with_context(
                        geom,
                        ally_side,
                        frame.clock_secs,
                        false,
                        &self_hero,
                        &profile,
                        &camp_tracker,
                        &newly_cleared,
                        &waves,
                        &snap_gbdt.zones,
                        snap_gbdt.smoke_risk,
                        &tower_alive,
                        &ally_others,
                        carry_pos_rates.as_ref(),
                    );
                    planner_solve_us_sum += t0.elapsed().as_micros();
                    planner_ticks += 1;

                    if let Some(plan) = plan_opt {
                        let imm_cnt = plan.steps.iter().filter(|s| !s.is_next_minute).count();
                        let anc_cnt = plan.steps.iter().filter(|s| s.is_next_minute).count();
                        planner_max_steps = planner_max_steps.max(plan.steps.len());
                        planner_max_imm = planner_max_imm.max(imm_cnt);
                        planner_max_anc = planner_max_anc.max(anc_cnt);

                        // Check if a freshly planned route ever violates critical danger >= 0.72
                        if plan.planned_at_clock == frame.clock_secs
                            && !plan.replan_reason.contains("暂无安全新路线")
                        {
                            for st in &plan.steps {
                                if let Some(zs) = snap_gbdt.zones.get(st.zone_id.index()) {
                                    if zs.danger_score >= 0.72 {
                                        planner_danger_viol += 1;
                                    }
                                }
                            }
                        }

                        if plan.planned_at_clock != last_replan_clock {
                            planner_replans += 1;
                            last_replan_clock = plan.planned_at_clock;
                        }

                        while visit_cursor < carry_camp_visits.len()
                            && carry_camp_visits[visit_cursor].0 < frame.clock_secs + 2
                        {
                            visit_cursor += 1;
                        }
                        if let Some(&(next_c, _, next_z)) = carry_camp_visits.get(visit_cursor) {
                            let dt_next = next_c - frame.clock_secs;
                            if (3..=12).contains(&dt_next) && !plan.steps.is_empty() {
                                planner_transitions += 1;
                                if plan.steps[0].zone_id == next_z {
                                    planner_step1_hits += 1;
                                }
                                if plan.steps.iter().any(|s| s.zone_id == next_z) {
                                    planner_sh_hits += 1;
                                }
                                visit_cursor += 1;
                            }
                        }

                        // Quantitative 30s farming GPM audit (every 10s when creep gold telemetry exists)
                        if !carry_creep_gold.is_empty()
                            && !plan.steps.is_empty()
                            && frame.clock_secs <= 1500
                            && frame.clock_secs - last_gold_eval_clock >= 10
                        {
                            last_gold_eval_clock = frame.clock_secs;
                            let t_start = frame.clock_secs;
                            let t_end = t_start + 30;
                            let g_lo = carry_creep_gold.partition_point(|&(c, _)| c < t_start);
                            let g_hi = carry_creep_gold.partition_point(|&(c, _)| c <= t_end);
                            let actual_30s_gold: u32 =
                                carry_creep_gold[g_lo..g_hi].iter().map(|&(_, v)| v).sum();
                            let actual_gpm = (actual_30s_gold as f64) * 2.0;

                            let plan_horizon =
                                plan.steps
                                    .iter()
                                    .map(|s| s.eta_secs + s.clear_secs)
                                    .fold(0.0f32, f32::max)
                                    .clamp(20.0, 60.0) as f64;
                            let planned_gpm =
                                (plan.total_expected_gold as f64) * (60.0 / plan_horizon);

                            let z_lo =
                                carry_zone_timeline.partition_point(|&(c, _)| c < t_start + 2);
                            let z_hi =
                                carry_zone_timeline.partition_point(|&(c, _)| c <= t_start + 16);
                            let followed = carry_zone_timeline[z_lo..z_hi]
                                .iter()
                                .any(|&(_, z)| plan.steps.iter().any(|s| s.zone_id == z));

                            gold_windows += 1;
                            planned_gpm_sum += planned_gpm;
                            actual_gpm_sum += actual_gpm;
                            if followed {
                                aligned_gold_windows += 1;
                                aligned_actual_gpm_sum += actual_gpm;
                            } else {
                                diverged_gold_windows += 1;
                                diverged_actual_gpm_sum += actual_gpm;
                            }
                        }
                    }
                }
            }

            stab_state.finish(&mut stability_acc);
            if let Some(t_start) = first_farm_clock {
                planner_farm_mins += ((last_farm_clock - t_start).max(60) as f64) / 60.0;
            }
        }
    }

    let pct = |h: usize, n: usize| {
        if n == 0 {
            0.0
        } else {
            100.0 * h as f64 / n as f64
        }
    };
    let planner_report = PlannerMetricsReport {
        total_ticks: planner_ticks,
        total_transitions: planner_transitions,
        step1_zone_align_pct: pct(planner_step1_hits, planner_transitions),
        short_horizon_zone_align_pct: pct(planner_sh_hits, planner_transitions),
        max_steps_observed: planner_max_steps,
        max_immediate_steps_observed: planner_max_imm,
        max_anchor_steps_observed: planner_max_anc,
        critical_danger_violations: planner_danger_viol,
        replans_per_min: if planner_farm_mins > 0.0 {
            planner_replans as f64 / planner_farm_mins
        } else {
            0.0
        },
        avg_solve_us: if planner_ticks > 0 {
            planner_solve_us_sum as f64 / planner_ticks as f64
        } else {
            0.0
        },
        gold_eval_windows: gold_windows,
        planned_farming_gpm: if gold_windows > 0 {
            planned_gpm_sum / gold_windows as f64
        } else {
            0.0
        },
        actual_pro_farming_gpm: if gold_windows > 0 {
            actual_gpm_sum / gold_windows as f64
        } else {
            0.0
        },
        aligned_window_actual_gpm: if aligned_gold_windows > 0 {
            aligned_actual_gpm_sum / aligned_gold_windows as f64
        } else {
            0.0
        },
        diverged_window_actual_gpm: if diverged_gold_windows > 0 {
            diverged_actual_gpm_sum / diverged_gold_windows as f64
        } else {
            0.0
        },
    };

    Ok(FullCoreEvalResult {
        hold: hold_acc.summary(),
        legacy_hmm: legacy_acc.summary(),
        gbdt_core: gbdt_acc.summary(),
        planner: planner_report,
        stability: stability_acc.summary(),
    })
}

fn print_eval_report(title: &str, r: &FullCoreEvalResult) {
    println!("\n==================== {title} ====================");
    println!(
        "迷雾查询样本: 10s={} · 20s={} · 30s={} | 死前10s防Gank样本={}",
        r.gbdt_core.samples[0],
        r.gbdt_core.samples[1],
        r.gbdt_core.samples[2],
        r.gbdt_core.pre_gank_events
    );
    println!(
        "{:<24} | {:>17} | {:>17} | {:>17} | {:>8} | {:>7} | {:>18}",
        "rosh-core 引擎",
        "Top-1 (10/20/30s)",
        "Top-2 (10/20/30s)",
        "NLL (10/20/30s)",
        "Brier20",
        "ECE",
        "防Gank(T3/己2/Lift)"
    );
    println!("{}", "-".repeat(128));
    for (lbl, m) in [
        ("Hold (Last-Seen)", &r.hold),
        ("Legacy-54-HMM", &r.legacy_hmm),
        ("rosh-core GBDT (Calib)", &r.gbdt_core),
    ] {
        println!(
            "{:<24} | {:5.1}/{:5.1}/{:5.1}% | {:5.1}/{:5.1}/{:5.1}% | {:5.3}/{:5.3}/{:5.3} | {:8.4} | {:7.4} | {:4.1}%/{:4.1}%/{:4.2}x",
            lbl,
            m.top1_pct[0], m.top1_pct[1], m.top1_pct[2],
            m.top2_pct[0], m.top2_pct[1], m.top2_pct[2],
            m.nll[0], m.nll[1], m.nll[2],
            m.brier_20s,
            m.ece,
            m.pre_gank_top3_pct,
            m.pre_gank_ally_top2_pct,
            m.pre_gank_lift,
        );
    }
    let p = &r.planner;
    println!("\n--- Short-Horizon 打钱规划器 (1-2步 + 下一分钟锚点) ---");
    println!(
        "  评估帧数={} | 职业转野样本={} | Step-1区域命中={:.1}% | Short-Horizon区域命中={:.1}%",
        p.total_ticks, p.total_transitions, p.step1_zone_align_pct, p.short_horizon_zone_align_pct
    );
    println!(
        "  步数上界检查: max_total={} (<= {}) | max_imm={} (<= {}) | max_anchor={} (<= {}) | 危险违约={} | 重算={:.1}/min | 耗时={:.1} us",
        p.max_steps_observed,
        MAX_ROUTE_STEPS,
        p.max_immediate_steps_observed,
        MAX_IMMEDIATE_STEPS,
        p.max_anchor_steps_observed,
        MAX_ANCHOR_STEPS,
        p.critical_danger_violations,
        p.replans_per_min,
        p.avg_solve_us,
    );
    if p.gold_eval_windows > 0 {
        println!(
            "  经济收益闭环 ({} 个30s窗口): 规划预期刷钱={:.0} GPM | 职业实测兵野={:.0} GPM | 顺路窗口实测={:.0} GPM vs 偏离窗口={:.0} GPM",
            p.gold_eval_windows,
            p.planned_farming_gpm,
            p.actual_pro_farming_gpm,
            p.aligned_window_actual_gpm,
            p.diverged_window_actual_gpm,
        );
    }
    let st = &r.stability;
    println!(
        "\n--- 连续回放危险框稳定性指标 (Project A · 公平对称口径 · {:.1} min) ---",
        st.eval_minutes
    );
    println!(
        "  离散 Top-2 (全源):   位置跳变={:.2}/min | 集合翻转率={:.1}% | 短时闪现占比={:.1}%",
        st.discrete_pos_jumps_per_min, st.discrete_slot_flip_rate_pct, st.discrete_flash_ratio_pct,
    );
    println!(
        "  离散 Top-2 (纯迷雾): 位置跳变={:.2}/min | 集合翻转率={:.1}% | 短时闪现占比={:.1}%",
        st.discrete_fog_pos_jumps_per_min,
        st.discrete_fog_slot_flip_rate_pct,
        st.discrete_fog_flash_ratio_pct,
    );
    println!(
        "  持久化 ThreatTrack:  位置跳变={:.2}/min (较全源降 {:.1}% / 较纯迷雾降 {:.1}%) | 集合翻转率={:.1}% | 实效闪现占比={:.1}%",
        st.track_pos_jumps_per_min,
        st.jump_reduction_pct,
        st.fog_jump_reduction_pct,
        st.track_slot_flip_rate_pct,
        st.track_flash_ratio_pct,
    );
}

// ============================================================================
// Subcommand: `eval-core <v4_dir_or_file> <map_geometry_7.42a.json> [all|heldout]`
// ============================================================================

pub fn run_eval_core(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() < 2 || args.len() > 3 {
        eprintln!(
            "用法: rosh-replay-audit eval-core <replay_v4目录或文件> <map_geometry_7.42a.json> [all|heldout]"
        );
        std::process::exit(2);
    }
    let input = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let split = args
        .get(2)
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_else(|| "heldout".to_string());

    let geom = MapGeometry742a::load_from_file(&geom_path)?;
    let files = if input.is_dir() {
        crate::list_replay_dataset_files(&input)?
    } else {
        vec![input]
    };

    let mut datasets = Vec::new();
    for p in &files {
        let ds = crate::load_replay_dataset(p)?;
        if ds.game_build < 7045 || ds.schema_version < 4 {
            continue;
        }
        if split == "heldout" && !held_out_test_match_ids().contains(&ds.match_id) {
            continue;
        }
        datasets.push(ds);
    }
    if datasets.is_empty() {
        return Err("未找到符合条件的 7.42a schema v4 录像".into());
    }
    let title = format!(
        "rosh-core 统一离线回测 ({} 场 7.42a 录像 · split={})",
        datasets.len(),
        split
    );
    let res = evaluate_datasets_with_rosh_core(&datasets, &geom)?;
    print_eval_report(&title, &res);
    Ok(())
}

// ============================================================================
// Subcommand: `build-golden <v4_dir> <map_geometry_7.42a.json> <out_golden.json>`
// ============================================================================

/// Builds a compact (< 2 MB), anonymized, strictly `7.42a` golden fixture from the 3 strictly
/// unseen held-out test matches so GitHub Actions CI runs true Replay-in-the-Loop gating.
pub fn run_build_golden(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 3 {
        eprintln!(
            "用法: rosh-replay-audit build-golden <replay_v4目录> <map_geometry_7.42a.json> <输出golden.json>"
        );
        std::process::exit(2);
    }
    let replay_dir = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let out_path = PathBuf::from(&args[2]);

    let geom = MapGeometry742a::load_from_file(&geom_path)?;
    let mut slices = Vec::new();

    for &mid in held_out_test_match_ids() {
        let p_gz = replay_dir.join(format!("{mid}.json.gz"));
        let p_plain = replay_dir.join(format!("{mid}.json"));
        let p = if p_gz.exists() {
            p_gz
        } else if p_plain.exists() {
            p_plain
        } else {
            continue;
        };
        let ds = crate::load_replay_dataset(&p)?;
        if ds.game_build < 7045 {
            continue;
        }
        // Active mid-game tactical window (minutes 6:00..26:00, stride 2s -> ~600 frames/match)
        // Gzip-compressed `.json.gz` compresses ~10x to < 1.2 MB while preserving ~2,500+ low-variance
        // held-out queries and ~3,000 planner ticks across 3 strictly unseen 7.42a matches!
        let mut sliced_samples: Vec<TickSample> = Vec::new();
        let mut min_tick = u32::MAX;
        let mut max_tick = 0u32;
        for (i, s) in ds.samples.into_iter().enumerate() {
            if (360..=1560).contains(&s.clock_secs) && i % 2 == 0 {
                min_tick = min_tick.min(s.tick);
                max_tick = max_tick.max(s.tick);
                let mut compact = s;
                compact.lane_creeps = compact
                    .lane_creeps
                    .into_iter()
                    .enumerate()
                    .filter(|(ci, _)| ci % 3 == 0)
                    .map(|(_, c)| c)
                    .collect();
                for h in &mut compact.heroes {
                    h.x = h.x.round();
                    h.y = h.y.round();
                    h.z = h.z.round();
                    h.yaw_deg = h.yaw_deg.round();
                }
                for w in &mut compact.wards {
                    w.x = w.x.round();
                    w.y = w.y.round();
                    w.z = w.z.round();
                }
                for t in &mut compact.towers {
                    t.x = t.x.round();
                    t.y = t.y.round();
                }
                sliced_samples.push(compact);
            }
        }
        let mut seen_vis_keys: HashSet<(u32, String, bool, bool)> = HashSet::new();
        let vis_in_window: Vec<_> = ds
            .visibility_events
            .into_iter()
            .filter(|e| {
                if e.tick < min_tick || e.tick > max_tick {
                    return false;
                }
                let vr = e.visible_radiant == Some(true);
                let vd = e.visible_dire == Some(true);
                if !vr && !vd {
                    return false;
                }
                let hero_key = e
                    .attacker_name
                    .as_deref()
                    .filter(|n| n.starts_with("npc_dota_hero_"))
                    .or_else(|| {
                        e.target_name
                            .as_deref()
                            .filter(|n| n.starts_with("npc_dota_hero_"))
                    })
                    .unwrap_or("")
                    .to_string();
                if hero_key.is_empty() {
                    return false;
                }
                seen_vis_keys.insert((e.tick / 60, hero_key, vr, vd))
            })
            .collect();
        let gold_in_window: Vec<_> = ds
            .resource_events
            .into_iter()
            .filter_map(|e| {
                if e.tick < min_tick || e.tick > max_tick {
                    return None;
                }
                if e.event_type != "DotaCombatlogGold" || !matches!(e.gold_reason, Some(13 | 14)) {
                    return None;
                }
                let (val, gx, gy) = (e.value?, e.location_x?, e.location_y?);
                if val == 0 || val > 400 {
                    return None;
                }
                Some(crate::ResourceEvent {
                    tick: e.tick,
                    event_type: e.event_type,
                    attacker_name: None,
                    target_name: None,
                    attacker_team: None,
                    target_team: None,
                    value: Some(val),
                    gold_reason: e.gold_reason,
                    xp_reason: None,
                    last_hits: None,
                    gpm: None,
                    xpm: None,
                    networth: None,
                    neutral_camp_type: None,
                    neutral_camp_team: None,
                    location_x: Some(gx.round()),
                    location_y: Some(gy.round()),
                    attacker_is_hero: None,
                    target_is_hero: None,
                })
            })
            .collect();
        slices.push(ReplayDataset {
            schema_version: ds.schema_version,
            target_patch: TARGET_DOTA_PATCH.to_string(),
            replay_major_patch: ds.replay_major_patch,
            replay_minor_patch_verified: true,
            source_file: format!("golden_{mid}.dem"),
            match_id: mid,
            game_build: ds.game_build,
            playback_seconds: ds.playback_seconds,
            sample_period_seconds: 2.0,
            perspective_visibility_reconstructed: true,
            roster: ds.roster,
            samples: sliced_samples,
            visibility_events: vis_in_window,
            resource_events: gold_in_window,
        });
    }

    let fixture = GoldenFixture742a {
        patch: TARGET_DOTA_PATCH.to_string(),
        schema_version: 4,
        description: format!(
            "Anonymized 7.42a held-out pro replay tactical slices (6:00-26:00, {} unseen matches with creep-gold telemetry) for Replay-in-the-Loop CI gating",
            slices.len()
        ),
        geometry: geom,
        replays: slices,
    };
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(&out_path)?;
    if out_path.extension().and_then(|s| s.to_str()) == Some("gz") {
        let mut enc = GzEncoder::new(BufWriter::new(file), Compression::best());
        serde_json::to_writer(&mut enc, &fixture)?;
        enc.finish()?.flush()?;
    } else {
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, &fixture)?;
        writer.flush()?;
    }
    let size_kb = fs::metadata(&out_path)?.len() as f64 / 1024.0;
    println!(
        "已生成脱敏 7.42a 黄金回测夹具: {} ({:.1} KB, {} 场未见测试赛)",
        out_path.display(),
        size_kb,
        fixture.replays.len()
    );
    Ok(())
}

// ============================================================================
// Subcommand: `ci-gate <golden_7.42a.json> <baseline_7.42a.json>`
// ============================================================================

pub fn run_ci_gate(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() != 2 {
        eprintln!(
            "用法: rosh-replay-audit ci-gate <benchmarks/golden_7.42a.json> <benchmarks/baseline_7.42a.json>"
        );
        std::process::exit(2);
    }
    let golden_path = PathBuf::from(&args[0]);
    let baseline_path = PathBuf::from(&args[1]);

    let golden_bytes = if golden_path.extension().and_then(|s| s.to_str()) == Some("gz") {
        let mut dec = GzDecoder::new(BufReader::new(File::open(&golden_path)?));
        let mut buf = Vec::new();
        dec.read_to_end(&mut buf)?;
        buf
    } else {
        fs::read(&golden_path)?
    };
    let fixture: GoldenFixture742a = serde_json::from_slice(&golden_bytes)?;
    let baseline: CiBaseline742a = serde_json::from_slice(&fs::read(&baseline_path)?)?;

    if fixture.patch != TARGET_DOTA_PATCH || baseline.patch != TARGET_DOTA_PATCH {
        return Err(format!(
            "CI 门禁补丁校验失败: 要求 {}, golden={}, baseline={}",
            TARGET_DOTA_PATCH, fixture.patch, baseline.patch
        )
        .into());
    }
    fixture.geometry.validate_source_quality()?;

    let res = evaluate_datasets_with_rosh_core(&fixture.replays, &fixture.geometry)?;
    print_eval_report("Replay-in-the-Loop CI Gate (7.42a Held-Out Golden)", &res);

    let g = &res.gbdt_core;
    let h = &res.hold;
    let l = &res.legacy_hmm;
    let p = &res.planner;
    let mut failures: Vec<String> = Vec::new();

    // 1. Absolute baseline regression gates
    if g.top1_pct[0] < baseline.min_top1_10s_pct {
        failures.push(format!(
            "Top-1 10s {:.2}% < {:.2}%",
            g.top1_pct[0], baseline.min_top1_10s_pct
        ));
    }
    if g.top1_pct[1] < baseline.min_top1_20s_pct {
        failures.push(format!(
            "Top-1 20s {:.2}% < {:.2}%",
            g.top1_pct[1], baseline.min_top1_20s_pct
        ));
    }
    if g.top1_pct[2] < baseline.min_top1_30s_pct {
        failures.push(format!(
            "Top-1 30s {:.2}% < {:.2}%",
            g.top1_pct[2], baseline.min_top1_30s_pct
        ));
    }
    if g.top2_pct[0] < baseline.min_top2_10s_pct {
        failures.push(format!(
            "Top-2 10s {:.2}% < {:.2}%",
            g.top2_pct[0], baseline.min_top2_10s_pct
        ));
    }
    if g.top2_pct[1] < baseline.min_top2_20s_pct {
        failures.push(format!(
            "Top-2 20s {:.2}% < {:.2}%",
            g.top2_pct[1], baseline.min_top2_20s_pct
        ));
    }
    if g.top2_pct[2] < baseline.min_top2_30s_pct {
        failures.push(format!(
            "Top-2 30s {:.2}% < {:.2}%",
            g.top2_pct[2], baseline.min_top2_30s_pct
        ));
    }
    if g.nll[0] > baseline.max_nll_10s {
        failures.push(format!(
            "NLL 10s {:.3} > {:.3}",
            g.nll[0], baseline.max_nll_10s
        ));
    }
    if g.nll[1] > baseline.max_nll_20s {
        failures.push(format!(
            "NLL 20s {:.3} > {:.3}",
            g.nll[1], baseline.max_nll_20s
        ));
    }
    if g.nll[2] > baseline.max_nll_30s {
        failures.push(format!(
            "NLL 30s {:.3} > {:.3}",
            g.nll[2], baseline.max_nll_30s
        ));
    }
    if g.brier_20s > baseline.max_brier_20s {
        failures.push(format!(
            "Brier 20s {:.4} > {:.4}",
            g.brier_20s, baseline.max_brier_20s
        ));
    }
    if g.ece > baseline.max_ece {
        failures.push(format!("ECE {:.4} > {:.4}", g.ece, baseline.max_ece));
    }
    if g.pre_gank_events >= 5 && g.pre_gank_lift < baseline.min_pre_gank_lift {
        failures.push(format!(
            "Pre-Gank Lift {:.2}x < {:.2}x",
            g.pre_gank_lift, baseline.min_pre_gank_lift
        ));
    }

    // 2. Relative dominance gates: Calibrated GBDT MUST beat BOTH Hold and Legacy-54-HMM
    for b in 0..3 {
        let lbl = ["10s", "20s", "30s"][b];
        if g.nll[b] >= h.nll[b] {
            failures.push(format!(
                "GBDT NLL {lbl} ({:.3}) did not beat Hold ({:.3})",
                g.nll[b], h.nll[b]
            ));
        }
        if g.nll[b] >= l.nll[b] {
            failures.push(format!(
                "GBDT NLL {lbl} ({:.3}) did not beat Legacy-54-HMM ({:.3})",
                g.nll[b], l.nll[b]
            ));
        }
        if g.top2_pct[b] <= h.top2_pct[b] {
            failures.push(format!(
                "GBDT Top-2 {lbl} ({:.1}%) did not beat Hold ({:.1}%)",
                g.top2_pct[b], h.top2_pct[b]
            ));
        }
    }
    if g.brier_20s >= l.brier_20s {
        failures.push(format!(
            "GBDT Brier20 ({:.4}) did not beat Legacy-54-HMM ({:.4})",
            g.brier_20s, l.brier_20s
        ));
    }
    if g.ece >= l.ece {
        failures.push(format!(
            "GBDT ECE ({:.4}) did not beat Legacy-54-HMM ({:.4})",
            g.ece, l.ece
        ));
    }

    // 3. Short-Horizon Farm Planner structural & safety gates
    if p.max_steps_observed > baseline.max_route_steps {
        failures.push(format!(
            "Planner max_steps {} > {}",
            p.max_steps_observed, baseline.max_route_steps
        ));
    }
    if p.max_immediate_steps_observed > baseline.max_immediate_steps {
        failures.push(format!(
            "Planner max_immediate_steps {} > {}",
            p.max_immediate_steps_observed, baseline.max_immediate_steps
        ));
    }
    if p.max_anchor_steps_observed > baseline.max_anchor_steps {
        failures.push(format!(
            "Planner max_anchor_steps {} > {}",
            p.max_anchor_steps_observed, baseline.max_anchor_steps
        ));
    }
    if p.critical_danger_violations > baseline.max_critical_danger_violations {
        failures.push(format!(
            "Planner critical_danger_violations {} > {}",
            p.critical_danger_violations, baseline.max_critical_danger_violations
        ));
    }
    if p.short_horizon_zone_align_pct < baseline.min_short_horizon_zone_align_pct {
        failures.push(format!(
            "Planner short_horizon_zone_align {:.1}% < {:.1}%",
            p.short_horizon_zone_align_pct, baseline.min_short_horizon_zone_align_pct
        ));
    }
    if p.avg_solve_us > baseline.max_avg_solve_us {
        failures.push(format!(
            "Planner avg_solve_us {:.1} > {:.1}",
            p.avg_solve_us, baseline.max_avg_solve_us
        ));
    }
    if baseline.min_aligned_gpm_lift_pct > 0.0
        && p.gold_eval_windows >= 50
        && p.diverged_window_actual_gpm > 1.0
    {
        let lift_pct = 100.0 * (p.aligned_window_actual_gpm - p.diverged_window_actual_gpm)
            / p.diverged_window_actual_gpm;
        if lift_pct < baseline.min_aligned_gpm_lift_pct {
            failures.push(format!(
                "Planner aligned GPM lift {:.1}% < {:.1}% (aligned={:.0} vs diverged={:.0})",
                lift_pct,
                baseline.min_aligned_gpm_lift_pct,
                p.aligned_window_actual_gpm,
                p.diverged_window_actual_gpm
            ));
        }
    }

    // 4. Continuous replay danger-box stability gate (Project A · symmetrical & apples-to-apples)
    let st = &res.stability;
    if baseline.min_danger_jump_reduction_pct > 0.0
        && st.discrete_pos_jumps_per_min > 0.1
        && st.jump_reduction_pct < baseline.min_danger_jump_reduction_pct
    {
        failures.push(format!(
            "Danger box jump reduction (all-source) {:.1}% < {:.1}% (discrete={:.2}/min vs track={:.2}/min)",
            st.jump_reduction_pct,
            baseline.min_danger_jump_reduction_pct,
            st.discrete_pos_jumps_per_min,
            st.track_pos_jumps_per_min
        ));
    }
    if baseline.min_danger_jump_reduction_pct > 0.0
        && st.discrete_fog_pos_jumps_per_min > 0.1
        && st.fog_jump_reduction_pct < baseline.min_danger_jump_reduction_pct
    {
        failures.push(format!(
            "Danger box jump reduction (fog-only apples-to-apples) {:.1}% < {:.1}% (discrete_fog={:.2}/min vs track={:.2}/min)",
            st.fog_jump_reduction_pct,
            baseline.min_danger_jump_reduction_pct,
            st.discrete_fog_pos_jumps_per_min,
            st.track_pos_jumps_per_min
        ));
    }

    if failures.is_empty() {
        println!("\n[PASS] Replay-in-the-Loop CI Gate 全部指标达标并击败基线！");
        Ok(())
    } else {
        eprintln!("\n[FAIL] Replay-in-the-Loop CI Gate 未通过（禁止合并）:");
        for f in &failures {
            eprintln!("  - {f}");
        }
        Err(format!("CI Gate 失败 ({} 项未达标)", failures.len()).into())
    }
}

#[allow(dead_code)]
fn _unused(_z: &ZoneDecisionState, _r: RiskLevel, _p: &Path) {}
