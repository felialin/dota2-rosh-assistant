//! Persistent fog-of-war threat tracking (`ThreatTrack`) with 32x32 risk-field NMS peak
//! extraction, exact minimum-cost Hungarian assignment, One-Euro coordinate filtering, and
//! independent fade-in confirmation (>= 1.2s) & fade-out TTL.
//!
//! Strictly decoupled from visible enemies: visible enemies drive only the continuous risk cloud
//! (`risk_field_32`), while dashed alert rings render only persistent fog/smoke `ThreatTrack`s.

use crate::map_data::{MapGeometry742a, TacticalZoneId};
use crate::tactical_engine::{
    RiskLevel, ZoneDecisionState, ZoneThreatSource, OVERLAY_CAUTION_DISPLAY_MIN,
    ZONE_RISK_CRITICAL_MIN, ZONE_RISK_DANGER_MIN,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Maximum number of concurrent persistent fog/smoke threat tracks.
pub const MAX_PERSISTENT_THREAT_TRACKS: usize = 3;
/// Continuous confirmation duration (seconds) required before a new track fades in.
pub const THREAT_CONFIRM_SECS: f32 = 1.2;
/// Fade-in ramp duration (seconds) once confirmed.
pub const THREAT_FADE_IN_SECS: f32 = 0.45;
/// Fade-out TTL (seconds) when a confirmed fog peak disappears while enemies remain missing.
pub const THREAT_FADE_OUT_TTL_SECS: f32 = 2.4;
/// Accelerated fade-out TTL (seconds) when all alive enemies are visibly accounted for.
pub const THREAT_CLEAR_TTL_SECS: f32 = 0.8;
/// Maximum overview-UV association distance between an existing track and a candidate peak.
const MAX_ASSOC_DIST_UV: f32 = 0.22;
/// Minimum overview-UV separation between extracted NMS local peaks (~3.5 cells on 32x32 grid).
const NMS_MIN_SEP_UV: f32 = 0.11;

#[inline]
fn exp_alpha(dt: f32, tau: f32) -> f32 {
    if tau <= 1e-4 {
        1.0
    } else {
        (1.0 - (-dt.max(0.0) / tau).exp()).clamp(0.0, 1.0)
    }
}

// ============================================================================
// One-Euro Filter (Casiez et al., CHI 2012)
// ============================================================================

#[derive(Debug, Clone)]
pub struct OneEuroFilter1D {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuroFilter1D {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff: min_cutoff.max(0.01),
            beta: beta.max(0.0),
            d_cutoff: d_cutoff.max(0.01),
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    #[inline]
    fn smoothing_factor(dt: f32, cutoff_hz: f32) -> f32 {
        let r = TAU * cutoff_hz.max(1e-3) * dt.max(1e-3);
        (r / (r + 1.0)).clamp(0.0, 1.0)
    }

    pub fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let dt = dt.clamp(1e-3, 4.0);
        let Some(prev_x) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };
        let dx = (x - prev_x) / dt;
        let a_d = Self::smoothing_factor(dt, self.d_cutoff);
        let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev;
        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = Self::smoothing_factor(dt, cutoff);
        let x_hat = a * x + (1.0 - a) * prev_x;
        self.x_prev = Some(x_hat);
        self.dx_prev = dx_hat;
        x_hat
    }

    pub fn value(&self) -> Option<f32> {
        self.x_prev
    }
}

#[derive(Debug, Clone)]
pub struct OneEuroFilter2D {
    fx: OneEuroFilter1D,
    fy: OneEuroFilter1D,
}

impl OneEuroFilter2D {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            fx: OneEuroFilter1D::new(min_cutoff, beta, d_cutoff),
            fy: OneEuroFilter1D::new(min_cutoff, beta, d_cutoff),
        }
    }

    pub fn filter(&mut self, uv: [f32; 2], dt: f32) -> [f32; 2] {
        [self.fx.filter(uv[0], dt), self.fy.filter(uv[1], dt)]
    }

    pub fn value(&self) -> [f32; 2] {
        [
            self.fx.value().unwrap_or(0.5),
            self.fy.value().unwrap_or(0.5),
        ]
    }
}

// ============================================================================
// Public Snapshot Schema
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreatTrackKind {
    #[default]
    FogAmbush,
    SmokeFog,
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
// Internal Tracker State & Peak Extraction
// ============================================================================

#[derive(Debug, Clone)]
struct CandidatePeak {
    uv: [f32; 2],
    radius_uv: f32,
    score: f32,
    kind: ThreatTrackKind,
    zone_id: TacticalZoneId,
    label: String,
}

#[derive(Debug, Clone)]
struct InternalTrack {
    track_id: u32,
    filter: OneEuroFilter2D,
    uv: [f32; 2],
    radius_uv: f32,
    score: f32,
    kind: ThreatTrackKind,
    zone_id: TacticalZoneId,
    label: String,
    confirm_secs: f32,
    confirmed: bool,
    age_secs: f32,
    coast_secs: f32,
    opacity: f32,
    label_hold_secs: f32,
    smoke_fast_boosted: bool,
}

impl InternalTrack {
    fn from_peak(
        track_id: u32,
        peak: &CandidatePeak,
        initial_confirm_secs: f32,
        smoke_fast_boosted: bool,
    ) -> Self {
        let mut filter = OneEuroFilter2D::new(0.35, 1.8, 1.0);
        let uv = filter.filter(peak.uv, 1.0);
        let confirmed = initial_confirm_secs >= THREAT_CONFIRM_SECS;
        let opacity = if confirmed {
            ((initial_confirm_secs - THREAT_CONFIRM_SECS) / THREAT_FADE_IN_SECS).clamp(0.15, 1.0)
        } else {
            0.0
        };
        Self {
            track_id,
            filter,
            uv,
            radius_uv: peak.radius_uv,
            score: peak.score,
            kind: peak.kind,
            zone_id: peak.zone_id,
            label: peak.label.clone(),
            confirm_secs: initial_confirm_secs,
            confirmed,
            age_secs: 0.0,
            coast_secs: 0.0,
            opacity,
            label_hold_secs: 0.0,
            smoke_fast_boosted,
        }
    }

    fn to_public(&self, smoke_risk: RiskLevel, ttl_limit: f32) -> ThreatTrack {
        let risk_level = if self.score >= ZONE_RISK_CRITICAL_MIN
            || (self.kind == ThreatTrackKind::SmokeFog && smoke_risk == RiskLevel::Critical)
        {
            RiskLevel::Critical
        } else if self.score >= ZONE_RISK_DANGER_MIN
            || (self.kind == ThreatTrackKind::SmokeFog
                && matches!(smoke_risk, RiskLevel::Danger | RiskLevel::Critical))
        {
            RiskLevel::Danger
        } else {
            RiskLevel::Caution
        };
        ThreatTrack {
            track_id: self.track_id,
            uv: self.uv,
            radius_uv: self.radius_uv,
            score: self.score,
            risk_level,
            kind: self.kind,
            zone_id: self.zone_id,
            label: self.label.clone(),
            opacity: self.opacity.clamp(0.0, 1.0),
            confirmed: self.confirmed,
            age_secs: self.age_secs,
            missing_ttl_secs: (ttl_limit - self.coast_secs).max(0.0),
        }
    }
}

#[derive(Debug, Default)]
pub struct PersistentThreatTracker {
    next_track_id: u32,
    tracks: Vec<InternalTrack>,
}

impl PersistentThreatTracker {
    pub fn new() -> Self {
        Self {
            next_track_id: 1,
            tracks: Vec::with_capacity(MAX_PERSISTENT_THREAT_TRACKS + 1),
        }
    }

    /// Extracts local NMS peaks from the smoothed fog-only 32x32 risk field, associates them
    /// across frames via exact minimum-cost Hungarian matching, smooths coordinates with a
    /// One-Euro Filter, and applies independent fade-in (>= 1.2s) and fade-out TTL lifecycles.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        fog_field_32: &[f32; 32 * 32],
        geom: &MapGeometry742a,
        zone_states: &[ZoneDecisionState],
        ally_base: TacticalZoneId,
        enemy_base: TacticalZoneId,
        smoke_risk: RiskLevel,
        confirmed_smoke_delta: bool,
        unaccounted_enemies: usize,
        dt: f32,
    ) -> Vec<ThreatTrack> {
        let dt = dt.clamp(0.01, 4.0);
        let ttl_limit = if unaccounted_enemies == 0 {
            THREAT_CLEAR_TTL_SECS
        } else {
            THREAT_FADE_OUT_TTL_SECS
        };

        let peaks = if unaccounted_enemies == 0 {
            Vec::new()
        } else {
            extract_fog_peaks_nms(
                fog_field_32,
                geom,
                zone_states,
                ally_base,
                enemy_base,
                smoke_risk,
            )
        };

        // 1. Minimum-cost Hungarian assignment between existing tracks and extracted peaks
        let n_tracks = self.tracks.len();
        let n_peaks = peaks.len();
        let mut track_matched: Vec<Option<usize>> = vec![None; n_tracks];
        let mut peak_used: Vec<bool> = vec![false; n_peaks];

        if n_tracks > 0 && n_peaks > 0 {
            let mut cost = vec![vec![1e6f32; n_peaks]; n_tracks];
            for (ti, tr) in self.tracks.iter().enumerate() {
                for (pi, pk) in peaks.iter().enumerate() {
                    let du = tr.uv[0] - pk.uv[0];
                    let dv = tr.uv[1] - pk.uv[1];
                    let dist = (du * du + dv * dv).sqrt();
                    if dist <= MAX_ASSOC_DIST_UV {
                        let kind_pen = if tr.kind == pk.kind { 0.0 } else { 0.03 };
                        cost[ti][pi] = dist + kind_pen;
                    }
                }
            }
            let pairs = solve_min_cost_assignment(&cost, MAX_ASSOC_DIST_UV + 0.035);
            for (ti, pi) in pairs {
                track_matched[ti] = Some(pi);
                peak_used[pi] = true;
            }
        }

        // 2. Update matched tracks & coast/fade-out unmatched tracks
        let score_a = exp_alpha(dt, 2.2);
        let rad_a = exp_alpha(dt, 3.0);
        let mut kept_tracks: Vec<InternalTrack> = Vec::with_capacity(self.tracks.len());

        for (ti, mut tr) in self.tracks.drain(..).enumerate() {
            tr.age_secs += dt;
            if let Some(pi) = track_matched[ti] {
                let pk = &peaks[pi];
                tr.uv = tr.filter.filter(pk.uv, dt);
                tr.score = score_a * pk.score + (1.0 - score_a) * tr.score;
                tr.radius_uv = rad_a * pk.radius_uv + (1.0 - rad_a) * tr.radius_uv;
                tr.zone_id = pk.zone_id;
                tr.coast_secs = 0.0;
                tr.label_hold_secs += dt;

                // Update label/kind smoothly: immediate on escalation to Critical smoke, smoke
                // clearance reversion (`SmokeFog -> FogAmbush`), or pre-confirmation; otherwise
                // enforce a 2.5s label dwell so moving tracks still update without 1s chatter.
                let escalated_smoke = pk.kind == ThreatTrackKind::SmokeFog
                    && smoke_risk == RiskLevel::Critical
                    && tr.kind != ThreatTrackKind::SmokeFog;
                let smoke_cleared =
                    tr.kind == ThreatTrackKind::SmokeFog && pk.kind != ThreatTrackKind::SmokeFog;
                let dwell_update =
                    (tr.label != pk.label || tr.kind != pk.kind) && tr.label_hold_secs >= 2.5;
                if !tr.confirmed || escalated_smoke || smoke_cleared || dwell_update {
                    tr.kind = pk.kind;
                    tr.label = pk.label.clone();
                    tr.label_hold_secs = 0.0;
                }

                // One-shot fast confirmation boost when a confirmed consumable smoke delta fires
                let smoke_boost = if confirmed_smoke_delta
                    && pk.kind == ThreatTrackKind::SmokeFog
                    && !tr.smoke_fast_boosted
                {
                    tr.smoke_fast_boosted = true;
                    0.80
                } else {
                    0.0
                };
                tr.confirm_secs += dt + smoke_boost;
                if tr.confirm_secs >= THREAT_CONFIRM_SECS {
                    tr.confirmed = true;
                    let fade_in = ((tr.confirm_secs - THREAT_CONFIRM_SECS) / THREAT_FADE_IN_SECS
                        + 0.25)
                        .clamp(0.0, 1.0);
                    tr.opacity = tr.opacity.max(fade_in).min(1.0);
                }
                kept_tracks.push(tr);
            } else {
                // Unmatched unconfirmed tracks decay gracefully across a brief 1-frame dip
                // instead of resetting to 0, while 1-frame blips (confirm_secs == 0) drop at once.
                if !tr.confirmed {
                    tr.coast_secs += dt;
                    tr.confirm_secs = (tr.confirm_secs - 1.5 * dt).max(0.0);
                    if tr.confirm_secs > 0.05 && tr.coast_secs < 0.85 {
                        kept_tracks.push(tr);
                    }
                    continue;
                }
                tr.coast_secs += dt;
                tr.opacity = (1.0 - tr.coast_secs / ttl_limit).clamp(0.0, 1.0);
                tr.score *= 1.0 - exp_alpha(dt, 4.0) * 0.35;
                if tr.coast_secs < ttl_limit && tr.opacity > 0.02 {
                    kept_tracks.push(tr);
                }
            }
        }

        // 3. Spawn new candidate tracks for unmatched peaks (up to MAX_PERSISTENT_THREAT_TRACKS)
        for (pi, pk) in peaks.iter().enumerate() {
            if peak_used[pi] {
                continue;
            }
            // Reject spawning too close to an already-active track
            let too_close = kept_tracks.iter().any(|tr| {
                let du = tr.uv[0] - pk.uv[0];
                let dv = tr.uv[1] - pk.uv[1];
                (du * du + dv * dv).sqrt() < NMS_MIN_SEP_UV
            });
            if too_close {
                continue;
            }
            if kept_tracks.len() >= MAX_PERSISTENT_THREAT_TRACKS {
                // Only replace a fading-out (coasting) track if the new peak is strong
                if pk.score >= 0.48 {
                    if let Some((drop_idx, _)) = kept_tracks
                        .iter()
                        .enumerate()
                        .filter(|(_, tr)| tr.coast_secs > 0.0)
                        .max_by(|a, b| a.1.coast_secs.total_cmp(&b.1.coast_secs))
                    {
                        kept_tracks.remove(drop_idx);
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            let (init_confirm, smoke_boosted) =
                if confirmed_smoke_delta && pk.kind == ThreatTrackKind::SmokeFog {
                    (0.80, true)
                } else {
                    (0.0, false)
                };
            let id = self.next_track_id;
            self.next_track_id = self.next_track_id.wrapping_add(1).max(1);
            kept_tracks.push(InternalTrack::from_peak(
                id,
                pk,
                init_confirm,
                smoke_boosted,
            ));
        }

        self.tracks = kept_tracks;

        // Emit confirmed tracks with visible opacity in stable track_id order
        let mut out: Vec<ThreatTrack> = self
            .tracks
            .iter()
            .filter(|tr| tr.confirmed && tr.opacity > 0.02)
            .map(|tr| tr.to_public(smoke_risk, ttl_limit))
            .collect();
        out.sort_by_key(|t| t.track_id);
        out
    }
}

/// Extracts up to 4 non-maximum-suppressed local peaks with 3x3 intensity-weighted sub-cell
/// centroids from a smoothed 32x32 fog-only risk field.
fn extract_fog_peaks_nms(
    field: &[f32; 32 * 32],
    geom: &MapGeometry742a,
    zone_states: &[ZoneDecisionState],
    ally_base: TacticalZoneId,
    enemy_base: TacticalZoneId,
    smoke_risk: RiskLevel,
) -> Vec<CandidatePeak> {
    let ally_base_uv = geom.zones[ally_base.index()].center_uv;
    let enemy_base_uv = geom.zones[enemy_base.index()].center_uv;

    let mut raw_peaks: Vec<(usize, usize, f32)> = Vec::new();
    for gy in 0..32usize {
        for gx in 0..32usize {
            let v = field[gy * 32 + gx];
            if v < OVERLAY_CAUTION_DISPLAY_MIN {
                continue;
            }
            // 3x3 local maximum check with boundary clamping (includes outer side-lane cells)
            let mut is_max = true;
            'nbr: for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx_i = gx as i32 + dx;
                    let ny_i = gy as i32 + dy;
                    if !(0..32).contains(&nx_i) || !(0..32).contains(&ny_i) {
                        continue;
                    }
                    let nx = nx_i as usize;
                    let ny = ny_i as usize;
                    let nv = field[ny * 32 + nx];
                    let nidx = ny * 32 + nx;
                    let cidx = gy * 32 + gx;
                    if nv > v || ((nv - v).abs() <= 1e-6 && nidx < cidx) {
                        is_max = false;
                        break 'nbr;
                    }
                }
            }
            if is_max {
                raw_peaks.push((gx, gy, v));
            }
        }
    }

    raw_peaks.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut selected: Vec<CandidatePeak> = Vec::with_capacity(4);
    for (gx, gy, peak_v) in raw_peaks {
        if selected.len() >= 4 {
            break;
        }
        // 3x3 intensity-weighted sub-cell centroid for continuous UV precision
        let mut w_sum = 0.0f32;
        let mut u_sum = 0.0f32;
        let mut v_sum = 0.0f32;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let nx_i = gx as i32 + dx;
                let ny_i = gy as i32 + dy;
                if !(0..32).contains(&nx_i) || !(0..32).contains(&ny_i) {
                    continue;
                }
                let nx = nx_i as usize;
                let ny = ny_i as usize;
                let val = field[ny * 32 + nx];
                if val > 0.20 {
                    let w = val * val;
                    u_sum += ((nx as f32 + 0.5) / 32.0) * w;
                    v_sum += ((ny as f32 + 0.5) / 32.0) * w;
                    w_sum += w;
                }
            }
        }
        let uv = if w_sum > 1e-5 {
            [u_sum / w_sum, v_sum / w_sum]
        } else {
            [(gx as f32 + 0.5) / 32.0, (gy as f32 + 0.5) / 32.0]
        };

        // Exclude base cores
        let d_ab = ((uv[0] - ally_base_uv[0]).powi(2) + (uv[1] - ally_base_uv[1]).powi(2)).sqrt();
        let d_eb = ((uv[0] - enemy_base_uv[0]).powi(2) + (uv[1] - enemy_base_uv[1]).powi(2)).sqrt();
        if d_ab <= 0.085 || d_eb <= 0.085 {
            continue;
        }

        // Spatial NMS suppression
        if selected.iter().any(|p| {
            let du = p.uv[0] - uv[0];
            let dv = p.uv[1] - uv[1];
            (du * du + dv * dv).sqrt() < NMS_MIN_SEP_UV
        }) {
            continue;
        }

        let world = geom.overview.uv_to_world(uv[0], uv[1]);
        let zone_id = geom.locate_zone(world[0], world[1]);
        if zone_id == ally_base || zone_id == enemy_base {
            continue;
        }
        let zs = zone_states.get(zone_id.index());
        // Localize SmokeFog labeling to smoke-attributed zones or Critical smoke danger peaks
        let kind = if zs.is_some_and(|z| z.threat_source == ZoneThreatSource::SmokeFog)
            || (smoke_risk == RiskLevel::Critical && peak_v >= ZONE_RISK_DANGER_MIN)
        {
            ThreatTrackKind::SmokeFog
        } else {
            ThreatTrackKind::FogAmbush
        };

        let label = match kind {
            ThreatTrackKind::SmokeFog => {
                if peak_v >= ZONE_RISK_DANGER_MIN || smoke_risk == RiskLevel::Critical {
                    "雾危".to_string()
                } else {
                    "防雾".to_string()
                }
            }
            ThreatTrackKind::FogAmbush => {
                if let Some(z) = zs {
                    if matches!(
                        z.threat_source,
                        ZoneThreatSource::FogAmbush | ZoneThreatSource::SmokeFog
                    ) && !z.map_tag_short.is_empty()
                    {
                        z.map_tag_short.clone()
                    } else if z.expected_enemies >= 1.45 {
                        "疑2+".to_string()
                    } else if peak_v >= ZONE_RISK_DANGER_MIN {
                        "疑抓".to_string()
                    } else {
                        "疑敌".to_string()
                    }
                } else if peak_v >= ZONE_RISK_DANGER_MIN {
                    "疑抓".to_string()
                } else {
                    "疑敌".to_string()
                }
            }
        };

        let radius_uv = zs.map(|z| z.radius_uv).unwrap_or(0.085).clamp(0.055, 0.125);

        selected.push(CandidatePeak {
            uv,
            radius_uv,
            score: peak_v.clamp(0.0, 1.0),
            kind,
            zone_id,
            label,
        });
    }

    selected
}

/// Exact minimum-cost bipartite matching (Hungarian optimal assignment) for small track/peak
/// matrices (`rows <= 4, cols <= 4`), maximizing matched pairs first and minimizing total cost.
fn solve_min_cost_assignment(cost: &[Vec<f32>], max_cost: f32) -> Vec<(usize, usize)> {
    let n_rows = cost.len();
    let n_cols = cost.first().map(|r| r.len()).unwrap_or(0);
    if n_rows == 0 || n_cols == 0 {
        return Vec::new();
    }

    struct Best {
        matched: usize,
        total_cost: f32,
        pairs: Vec<(usize, usize)>,
    }

    fn dfs(
        row: usize,
        cost: &[Vec<f32>],
        max_cost: f32,
        used_cols: &mut [bool],
        cur_pairs: &mut Vec<(usize, usize)>,
        cur_cost: f32,
        best: &mut Best,
    ) {
        if row == cost.len() {
            let better = cur_pairs.len() > best.matched
                || (cur_pairs.len() == best.matched && cur_cost < best.total_cost);
            if better {
                best.matched = cur_pairs.len();
                best.total_cost = cur_cost;
                best.pairs = cur_pairs.clone();
            }
            return;
        }
        // Option 1: match `row` to any valid unused column
        for col in 0..used_cols.len() {
            if !used_cols[col] && cost[row][col] <= max_cost {
                used_cols[col] = true;
                cur_pairs.push((row, col));
                dfs(
                    row + 1,
                    cost,
                    max_cost,
                    used_cols,
                    cur_pairs,
                    cur_cost + cost[row][col],
                    best,
                );
                cur_pairs.pop();
                used_cols[col] = false;
            }
        }
        // Option 2: leave `row` unmatched
        dfs(
            row + 1,
            cost,
            max_cost,
            used_cols,
            cur_pairs,
            cur_cost,
            best,
        );
    }

    let mut used_cols = vec![false; n_cols];
    let mut cur_pairs = Vec::with_capacity(n_rows.min(n_cols));
    let mut best = Best {
        matched: 0,
        total_cost: f32::INFINITY,
        pairs: Vec::new(),
    };
    dfs(
        0,
        cost,
        max_cost,
        &mut used_cols,
        &mut cur_pairs,
        0.0,
        &mut best,
    );
    best.pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_euro_filter_suppresses_stationary_jitter_and_tracks_motion() {
        let mut f = OneEuroFilter2D::new(0.35, 1.8, 1.0);
        let init = f.filter([0.50, 0.50], 0.5);
        assert!((init[0] - 0.50).abs() < 1e-5);
        // Alternating +/-0.02 jitter should be strongly damped
        let mut max_dev = 0.0f32;
        for i in 0..10 {
            let noisy = if i % 2 == 0 { 0.52 } else { 0.48 };
            let out = f.filter([noisy, 0.50], 0.5);
            max_dev = max_dev.max((out[0] - 0.50).abs());
        }
        assert!(max_dev < 0.015, "stationary jitter too high: {max_dev}");
        // Sustained motion to 0.70 should smoothly converge
        let mut cur = [0.50, 0.50];
        for _ in 0..8 {
            cur = f.filter([0.70, 0.50], 0.5);
        }
        assert!(
            cur[0] > 0.65,
            "filter failed to track sustained move: {}",
            cur[0]
        );
    }

    #[test]
    fn hungarian_assignment_finds_global_minimum_cost() {
        let cost = vec![vec![0.05, 0.12], vec![0.04, 0.25]];
        // Greedy might pick (1,0)=0.04 and (0,1)=0.12 (total 0.16), which is also optimal here;
        // check swap case: (0,0)=0.10, (0,1)=0.11; (1,0)=0.09, (1,1)=0.20 -> optimal (0,1)+(1,0)=0.20 < 0.30
        let cost2 = vec![vec![0.10, 0.11], vec![0.09, 0.20]];
        let pairs = solve_min_cost_assignment(&cost2, 0.22);
        assert_eq!(pairs, vec![(0, 1), (1, 0)]);
        let pairs1 = solve_min_cost_assignment(&cost, 0.22);
        assert_eq!(pairs1.len(), 2);
    }

    #[test]
    fn single_frame_blip_never_confirms_and_sustained_peak_fades_in_and_out() {
        let geom = crate::tactical_engine::tests::test_geom();
        let zone_states: Vec<ZoneDecisionState> = geom
            .zones
            .iter()
            .map(|z| ZoneDecisionState {
                zone_id: z.id,
                zh_name: z.zh_name.clone(),
                center_uv: z.center_uv,
                radius_uv: 0.08,
                danger_score: 0.65,
                farm_yield_score: 0.5,
                farm_rec_score: 0.1,
                risk_level: RiskLevel::Danger,
                expected_enemies: 1.2,
                top_threat_hero: None,
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "疑抓".to_string(),
                threat_source: ZoneThreatSource::FogAmbush,
                anchor_uv: Some(z.center_uv),
                map_tag_short: "疑抓".to_string(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            })
            .collect();

        let mut field = [0.0f32; 32 * 32];
        // Put a clear fog peak at center of map (cell 16, 16)
        field[16 * 32 + 16] = 0.78;
        field[16 * 32 + 15] = 0.60;
        field[16 * 32 + 17] = 0.60;
        field[15 * 32 + 16] = 0.60;
        field[17 * 32 + 16] = 0.60;

        let mut tracker = PersistentThreatTracker::new();
        // Single 0.5s frame -> must NOT confirm (< 1.2s)
        let t0 = tracker.update(
            &field,
            &geom,
            &zone_states,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Safe,
            false,
            2,
            0.5,
        );
        assert!(t0.is_empty(), "single blip must not confirm immediately");

        // Next frame empty -> unconfirmed blip dropped cleanly
        let empty = [0.0f32; 32 * 32];
        let t_drop = tracker.update(
            &empty,
            &geom,
            &zone_states,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Safe,
            false,
            2,
            0.5,
        );
        assert!(t_drop.is_empty());

        // Sustained peak across 3 x 0.5s (= 1.5s >= 1.2s) -> confirms & fades in
        for _ in 0..3 {
            tracker.update(
                &field,
                &geom,
                &zone_states,
                TacticalZoneId::RadiantBase,
                TacticalZoneId::DireBase,
                RiskLevel::Safe,
                false,
                2,
                0.5,
            );
        }
        let confirmed = tracker.update(
            &field,
            &geom,
            &zone_states,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Safe,
            false,
            2,
            0.5,
        );
        assert_eq!(confirmed.len(), 1);
        let tid = confirmed[0].track_id;
        assert!(confirmed[0].confirmed);
        assert!(confirmed[0].opacity > 0.8);

        // Peak disappears -> fades out smoothly over TTL rather than vanishing instantaneously
        let fading = tracker.update(
            &empty,
            &geom,
            &zone_states,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Safe,
            false,
            2,
            0.8,
        );
        assert_eq!(fading.len(), 1);
        assert_eq!(fading[0].track_id, tid);
        assert!(fading[0].opacity > 0.1 && fading[0].opacity < 0.85);
    }

    #[test]
    fn confirmed_track_reverts_smoke_kind_and_unconfirmed_survives_brief_dip() {
        let geom = crate::tactical_engine::tests::test_geom();
        let make_zones = |src: ZoneThreatSource, tag: &str| -> Vec<ZoneDecisionState> {
            geom.zones
                .iter()
                .map(|z| ZoneDecisionState {
                    zone_id: z.id,
                    zh_name: z.zh_name.clone(),
                    center_uv: z.center_uv,
                    radius_uv: 0.08,
                    danger_score: 0.72,
                    farm_yield_score: 0.5,
                    farm_rec_score: 0.1,
                    risk_level: RiskLevel::Danger,
                    expected_enemies: 1.5,
                    top_threat_hero: None,
                    has_ally_tower: false,
                    has_ally_vision: false,
                    reason_short: tag.to_string(),
                    threat_source: src,
                    anchor_uv: Some(z.center_uv),
                    map_tag_short: tag.to_string(),
                    barrier_vision: 0.0,
                    ally_backup_count: 0,
                })
                .collect()
        };
        let smoke_zones = make_zones(ZoneThreatSource::SmokeFog, "雾危");
        let fog_zones = make_zones(ZoneThreatSource::FogAmbush, "疑2+");

        let mut field = [0.0f32; 32 * 32];
        field[16 * 32 + 16] = 0.76;
        field[16 * 32 + 15] = 0.58;
        field[16 * 32 + 17] = 0.58;
        let empty = [0.0f32; 32 * 32];

        let mut tracker = PersistentThreatTracker::new();
        // Warm up for 0.9s (spawn + 2x0.45s), dip briefly for 0.25s, then resume -> confirms without full reset
        tracker.update(
            &field,
            &geom,
            &smoke_zones,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Critical,
            false,
            3,
            0.45,
        );
        tracker.update(
            &field,
            &geom,
            &smoke_zones,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Critical,
            false,
            3,
            0.45,
        );
        tracker.update(
            &field,
            &geom,
            &smoke_zones,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Critical,
            false,
            3,
            0.45,
        );
        // Brief 0.25s dip while still unconfirmed (confirm_secs=0.90 -> decays to 0.525)
        let dip = tracker.update(
            &empty,
            &geom,
            &smoke_zones,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Critical,
            false,
            3,
            0.25,
        );
        assert!(dip.is_empty());
        // Resuming for 0.8s pushes confirm_secs over 1.2s without restarting from 0
        let confirmed = tracker.update(
            &field,
            &geom,
            &smoke_zones,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Critical,
            false,
            3,
            0.80,
        );
        assert_eq!(confirmed.len(), 1);
        assert_eq!(confirmed[0].kind, ThreatTrackKind::SmokeFog);
        assert_eq!(confirmed[0].label, "雾危");

        // Smoke clears -> track immediately reverts from SmokeFog to FogAmbush and updates label
        let reverted = tracker.update(
            &field,
            &geom,
            &fog_zones,
            TacticalZoneId::RadiantBase,
            TacticalZoneId::DireBase,
            RiskLevel::Safe,
            false,
            2,
            0.50,
        );
        assert_eq!(reverted.len(), 1);
        assert_eq!(reverted[0].kind, ThreatTrackKind::FogAmbush);
        assert_eq!(reverted[0].label, "疑2+");
    }
}
