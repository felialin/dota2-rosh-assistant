//! Pure minimap observation, vision grid, creep front, and enemy motion types shared
//! between the live CV minimap tracker and the offline replay evaluator.

use crate::map_data::{MapGeometry742a, MapOverviewBounds, TacticalZoneId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

pub const VISION_GRID_DIM: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionSource {
    MinimapIcon,
    ColoredArrow,
    AnonymousRedCluster,
    DoubleClickCameraBox,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemyDetection {
    /// `Some(hero_id)` for identified heroes, `None` in degraded `SimpleRedGreenArrows` mode.
    pub hero_id: Option<u32>,
    pub uv: [f32; 2],
    pub world: [f32; 2],
    pub zone_id: TacticalZoneId,
    pub confidence: f32,
    pub source: DetectionSource,
    /// Unit facing vector `[hx, hy]` in Dota 2 world coordinates (`+x` East, `+y` North)
    /// extracted from the hero's minimap directional arrow, if clearly observed.
    #[serde(default)]
    pub facing_world: Option<[f32; 2]>,
    /// Reliability `[0..1]` of `facing_world` (`0.0` when arrow is absent or occluded).
    #[serde(default)]
    pub facing_confidence: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreepFrontState {
    /// 0 = top, 1 = mid, 2 = bot
    pub lane: u8,
    /// Normalized lane progress `[0..1]` from Radiant base (0.0) to Dire base (1.0).
    pub progress_rad_to_dire: Option<f32>,
    /// Leading Radiant creep cluster progress along the lane spline `[0..1]`, if observed.
    #[serde(default)]
    pub rad_front_progress: Option<f32>,
    /// Leading Dire creep cluster progress along the lane spline `[0..1]`, if observed.
    #[serde(default)]
    pub dire_front_progress: Option<f32>,
    /// True when Radiant and Dire creep clusters are actively clashing adjacent to each other.
    #[serde(default)]
    pub is_clashing: bool,
    pub world_pos: Option<[f32; 2]>,
    pub zone_id: Option<TacticalZoneId>,
    /// Positive = pushing toward Dire, Negative = pushing toward Radiant.
    pub velocity_progress_per_sec: f32,
}

#[derive(Debug, Clone)]
pub struct VisionGrid32 {
    pub visible: [bool; VISION_GRID_DIM * VISION_GRID_DIM],
    /// True when grid cells represent Dota 2 `#minimap_block` screen space (overflow-clipped `#minimap`).
    pub live_hud_block_projection: bool,
}

impl Default for VisionGrid32 {
    fn default() -> Self {
        Self {
            visible: [false; VISION_GRID_DIM * VISION_GRID_DIM],
            live_hud_block_projection: false,
        }
    }
}

impl VisionGrid32 {
    pub fn is_uv_visible(&self, u: f32, v: f32) -> bool {
        let [su, sv] = if self.live_hud_block_projection {
            MapOverviewBounds::overview_uv_to_block_uv(u, v)
        } else {
            [u, v]
        };
        let gx = ((su.clamp(0.0, 0.9999)) * VISION_GRID_DIM as f32) as usize;
        let gy = ((sv.clamp(0.0, 0.9999)) * VISION_GRID_DIM as f32) as usize;
        self.visible[gy * VISION_GRID_DIM + gx]
    }

    /// Paints a circular vision radius (in world units) into the 32x32 overview grid.
    /// Used by offline replay perspective reconstruction (wards, towers, allied heroes, creeps).
    pub fn mark_world_circle(
        &mut self,
        overview: &MapOverviewBounds,
        world_x: f32,
        world_y: f32,
        radius_world: f32,
    ) {
        let span = overview.world_span().max(1.0);
        let [cu, cv] = overview.world_to_uv(world_x, world_y);
        let r_uv = (radius_world / span).clamp(0.0, 1.0);
        let r2 = r_uv * r_uv;
        for gy in 0..VISION_GRID_DIM {
            let v = (gy as f32 + 0.5) / VISION_GRID_DIM as f32;
            let dv = v - cv;
            if dv.abs() > r_uv {
                continue;
            }
            for gx in 0..VISION_GRID_DIM {
                let u = (gx as f32 + 0.5) / VISION_GRID_DIM as f32;
                let du = u - cu;
                if du * du + dv * dv <= r2 {
                    self.visible[gy * VISION_GRID_DIM + gx] = true;
                }
            }
        }
    }

    /// Computes fraction `[0..1]` of the zone's footprint currently covered by ally vision.
    pub fn zone_coverage(&self, geom: &MapGeometry742a, zone_id: TacticalZoneId) -> f32 {
        let z = &geom.zones[zone_id.index()];
        let scale = if self.live_hud_block_projection {
            MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE
        } else {
            1.0
        };
        let r_uv = (z.radius_world / geom.overview.world_span().max(1.0)) * scale;
        let [cu, cv] = if self.live_hud_block_projection {
            MapOverviewBounds::overview_uv_to_block_uv(z.center_uv[0], z.center_uv[1])
        } else {
            z.center_uv
        };
        let mut total = 0usize;
        let mut lit = 0usize;
        for gy in 0..VISION_GRID_DIM {
            let v = (gy as f32 + 0.5) / VISION_GRID_DIM as f32;
            let dv = v - cv;
            if dv.abs() > r_uv {
                continue;
            }
            for gx in 0..VISION_GRID_DIM {
                let u = (gx as f32 + 0.5) / VISION_GRID_DIM as f32;
                let du = u - cu;
                if du * du + dv * dv <= r_uv * r_uv {
                    total += 1;
                    if self.visible[gy * VISION_GRID_DIM + gx] {
                        lit += 1;
                    }
                }
            }
        }
        if total == 0 {
            if self.is_uv_visible(cu, cv) {
                1.0
            } else {
                0.0
            }
        } else {
            lit as f32 / total as f32
        }
    }

    /// Computes `[0..1]` corridor/entry vision barrier for `zone_id`: fraction of likely threat
    /// approach edges (non-Twin-Gate neighbors flagged in `threat_corridors` or belonging to a
    /// different half of the map) whose choke segment is currently lit by ally vision.
    ///
    /// In Dota 2, a single river/stair choke ward can protect an entire jungle even when internal
    /// area coverage (`zone_coverage`) is below 0.25. Callers MUST attenuate/zero this under
    /// Smoke of Deceit, since Observer Wards do not reveal smoked heroes.
    pub fn zone_corridor_barrier(
        &self,
        geom: &MapGeometry742a,
        zone_id: TacticalZoneId,
        threat_corridors: &[bool; TacticalZoneId::COUNT],
    ) -> f32 {
        let z = &geom.zones[zone_id.index()];
        let mut checked = 0usize;
        let mut sealed = 0usize;
        for edge in &z.edges {
            if edge.via_twin_gate {
                continue;
            }
            let nb_idx = edge.to.index();
            let is_approach = threat_corridors[nb_idx] || edge.to.owner_side() != z.owner_side;
            if !is_approach {
                continue;
            }
            checked += 1;
            let nb = &geom.zones[nb_idx];
            // Sample 3 choke points along the corridor between zone center and approach neighbor.
            let mut corridor_lit = false;
            for t in [0.35f32, 0.55, 0.75] {
                let wx = z.center_world[0] + (nb.center_world[0] - z.center_world[0]) * t;
                let wy = z.center_world[1] + (nb.center_world[1] - z.center_world[1]) * t;
                let [u, v] = geom.overview.world_to_uv(wx, wy);
                if self.is_uv_visible(u, v) {
                    corridor_lit = true;
                    break;
                }
            }
            if corridor_lit {
                sealed += 1;
            }
        }
        if checked == 0 {
            0.0
        } else {
            sealed as f32 / checked as f32
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrackedEnemyMotion {
    pub hero_id: u32,
    pub alive: bool,
    pub visible_now: bool,
    pub last_seen_uv: Option<[f32; 2]>,
    pub last_seen_world: Option<[f32; 2]>,
    pub last_seen_zone: Option<TacticalZoneId>,
    pub last_seen_clock: Option<i32>,
    pub velocity_world_per_sec: [f32; 2],
    /// Last reliable minimap arrow facing unit vector in Dota 2 world coords (`+x` East, `+y` North).
    /// Frozen the instant the hero enters occlusion grace / fog so pre-disappearance heading is preserved.
    pub last_facing_world: Option<[f32; 2]>,
    pub last_facing_confidence: f32,
    pub missing_secs: f32,
    /// Confidence of the most recent identified minimap observation.
    pub observation_confidence: f32,
    /// Monotonic timestamp of the last accepted icon sample (populated by live CV tracker).
    pub last_seen_wall: Option<Instant>,
    /// Number of consecutive detections during the current visibility episode.
    pub visible_streak_frames: u8,
    pub occlusion_grace_frames: u8,
    pub dead_votes: u8,
    pub alive_votes: u8,
}

impl TrackedEnemyMotion {
    pub fn new(hero_id: u32) -> Self {
        Self {
            hero_id,
            alive: true,
            visible_now: false,
            last_seen_uv: None,
            last_seen_world: None,
            last_seen_zone: None,
            last_seen_clock: None,
            velocity_world_per_sec: [0.0, 0.0],
            last_facing_world: None,
            last_facing_confidence: 0.0,
            missing_secs: 0.0,
            observation_confidence: 0.0,
            last_seen_wall: None,
            visible_streak_frames: 0,
            occlusion_grace_frames: 0,
            dead_votes: 0,
            alive_votes: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CampIconProbe {
    /// Warm yellow/amber neutral camp icon clearly detected at this camp's UV.
    Present,
    /// Camp UV is unobstructed and lacks neutral icon pixels (cleared or unspawned).
    Absent,
    /// Covered by a hero/creep/camera box; preserve prior state instead of flickering.
    Occluded,
}

#[derive(Debug, Clone)]
pub struct MinimapFrameResult {
    pub detections: Vec<EnemyDetection>,
    pub anonymous_enemy_clusters: Vec<[f32; 2]>,
    /// Detected allied Pos 1/2/3 core world positions `(hero_id, [world_x, world_y])`.
    pub ally_core_positions: Vec<(u32, [f32; 2])>,
    pub outer_tower_alive: HashMap<String, bool>,
    pub creep_fronts: [CreepFrontState; 3],
    pub vision_grid: VisionGrid32,
    pub camera_box_uv: Option<[f32; 2]>,
    /// Per-camp minimap icon probes aligned 1:1 with `geom.camps`.
    pub camp_icon_probes: Vec<CampIconProbe>,
    /// Per-zone lower bound on enemy headcount combining identified icons plus crowded teamfight
    /// hotspot evidence.
    pub zone_crowded_enemy_floor: [u8; TacticalZoneId::COUNT],
}

impl Default for MinimapFrameResult {
    fn default() -> Self {
        Self {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map_data::{MapOverviewBounds, TacticalZone, ZoneEdge};
    use crate::types::TARGET_DOTA_PATCH;

    #[test]
    fn corridor_barrier_detects_entry_ward_even_when_zone_center_is_dark() {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -8288.0,
            pos_y: 8288.0,
            scale: 16.0,
            overview_res: 1024.0,
        };
        let mut zones = Vec::with_capacity(TacticalZoneId::COUNT);
        for zid in TacticalZoneId::ALL {
            let cw = match zid {
                TacticalZoneId::RadiantMainJungle => [-1500.0, -3500.0],
                TacticalZoneId::MidRiver => [0.0, 0.0],
                _ => [-6000.0, -6000.0],
            };
            let edges = if zid == TacticalZoneId::RadiantMainJungle {
                vec![ZoneEdge {
                    to: TacticalZoneId::MidRiver,
                    walk_distance: 3800.0,
                    via_twin_gate: false,
                    twin_gate_channel_sec: 0.0,
                }]
            } else {
                Vec::new()
            };
            zones.push(TacticalZone {
                id: zid,
                zh_name: zid.zh_name().to_string(),
                owner_side: zid.owner_side(),
                center_world: cw,
                center_uv: overview.world_to_uv(cw[0], cw[1]),
                radius_world: 1900.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges,
            });
        }
        let geom = MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: 2,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview: overview.clone(),
            towers: Vec::new(),
            camps: Vec::new(),
            objectives: Vec::new(),
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::new(),
            grid_nav: None,
        };

        // Light ONLY the choke midpoint between RadiantMainJungle and MidRiver (radius 750u)
        let mut vg = VisionGrid32::default();
        vg.mark_world_circle(&overview, -750.0, -1750.0, 750.0);
        let mut threat_corridors = [false; TacticalZoneId::COUNT];
        threat_corridors[TacticalZoneId::MidRiver.index()] = true;

        let cov = vg.zone_coverage(&geom, TacticalZoneId::RadiantMainJungle);
        let barrier = vg.zone_corridor_barrier(
            &geom,
            TacticalZoneId::RadiantMainJungle,
            &threat_corridors,
        );
        assert!(
            cov < 0.25,
            "zone center should still be mostly dark, got cov={cov:.3}"
        );
        assert!(
            barrier >= 0.99,
            "entry choke ward must seal the MidRiver corridor even when center is dark, got {barrier:.3}"
        );
    }
}
