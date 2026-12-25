//! Live `7.42a` neutral camp availability state machine.
//!
//! Fuses three read-only signals with zero extra screen captures:
//! 1. Deterministic Dota 2 neutral spawn clock (`1:00`, `2:00`, `3:00`, ...).
//! 2. Local GSI telemetry (`self_hero.xpos/ypos` + `player.last_hits` increments) for instant
//!    self-clear confirmation and per-match clear-speed observation.
//! 3. Fixed-coordinate minimap yellow-triangle icon probes from `MinimapTracker` to detect
//!    teammate clears and blocked camps with occlusion-safe debouncing.

use crate::map_data::{CampTier, MapGeometry742a};
use crate::types::SelfLiveHeroState;
use crate::vision::{CampIconProbe, MinimapFrameResult};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CampStatus {
    /// Camp is expected/confirmed alive and available to farm in the current minute.
    Alive,
    /// Camp has been cleared (or has not yet spawned before 1:00).
    Cleared,
    /// Uncertain (e.g., player stood near spawn box across `:00`); planner discounts slightly.
    Unknown,
}

#[derive(Debug, Clone)]
pub struct CampTrackEntry {
    pub status: CampStatus,
    pub last_cleared_clock: Option<i32>,
    /// Estimated stack count (`0` when cleared, `1` normal spawn, `2..=4` when pulled at `:51..:57`).
    pub stack_count: u8,
    pull_attempt_minute: Option<i32>,
    absent_votes: u8,
    present_votes: u8,
    self_entered_clock: Option<i32>,
    self_lh_gained: u32,
}

impl CampTrackEntry {
    fn new(status: CampStatus) -> Self {
        Self {
            status,
            last_cleared_clock: None,
            stack_count: if status == CampStatus::Cleared { 0 } else { 1 },
            pull_attempt_minute: None,
            absent_votes: 0,
            present_votes: 0,
            self_entered_clock: None,
            self_lh_gained: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ClearTimeObservation {
    pub tier: CampTier,
    pub actual_secs: f32,
}

pub struct CampStateTracker {
    entries: Vec<CampTrackEntry>,
    last_minute_bucket: i32,
    prev_last_hits: Option<u32>,
    active_camp_idx: Option<usize>,
    recent_observations: VecDeque<ClearTimeObservation>,
}

impl CampStateTracker {
    pub fn new(camp_count: usize, initial_clock: i32) -> Self {
        let initial_status = if initial_clock < 60 {
            CampStatus::Cleared
        } else {
            CampStatus::Alive
        };
        let bucket = if initial_clock < 60 {
            0
        } else {
            initial_clock / 60
        };
        Self {
            entries: (0..camp_count)
                .map(|_| CampTrackEntry::new(initial_status))
                .collect(),
            last_minute_bucket: bucket,
            prev_last_hits: None,
            active_camp_idx: None,
            recent_observations: VecDeque::with_capacity(12),
        }
    }

    pub fn status(&self, idx: usize) -> CampStatus {
        self.entries
            .get(idx)
            .map(|e| e.status)
            .unwrap_or(CampStatus::Unknown)
    }

    pub fn set_camp_status(&mut self, idx: usize, status: CampStatus) {
        if let Some(e) = self.entries.get_mut(idx) {
            e.status = status;
            if status == CampStatus::Cleared {
                e.stack_count = 0;
            }
        }
    }

    #[cfg(test)]
    pub fn force_camp_status_for_test(&mut self, idx: usize, status: CampStatus) {
        self.set_camp_status(idx, status);
    }

    pub fn is_available_now(&self, idx: usize) -> bool {
        matches!(self.status(idx), CampStatus::Alive | CampStatus::Unknown)
    }

    pub fn stack_count(&self, idx: usize) -> u8 {
        self.entries
            .get(idx)
            .map(|e| e.stack_count.max(u8::from(e.status != CampStatus::Cleared)))
            .unwrap_or(1)
    }

    /// Bounty/XP multiplier for stacked camps (slightly damped vs pure linear for partial aggro/loss).
    pub fn stack_bounty_mult(&self, idx: usize) -> f32 {
        match self.stack_count(idx) {
            0 | 1 => 1.0,
            2 => 1.90,
            3 => 2.75,
            _ => 3.50,
        }
    }

    /// Clear-time multiplier for stacked camps (AoE farmers clear stacks much faster than linear).
    pub fn stack_clear_mult(&self, idx: usize) -> f32 {
        match self.stack_count(idx) {
            0 | 1 => 1.0,
            2 => 1.42,
            3 => 1.82,
            _ => 2.20,
        }
    }

    pub fn recent_observations(&self) -> &VecDeque<ClearTimeObservation> {
        &self.recent_observations
    }

    /// Resets per-hero self-clear tracking when switching spectated heroes so cross-hero
    /// `last_hits` jumps never falsely mark a camp as cleared.
    pub fn reset_self_tracking(&mut self, current_last_hits: u32) {
        self.prev_last_hits = Some(current_last_hits);
        self.active_camp_idx = None;
        for e in &mut self.entries {
            e.self_entered_clock = None;
            e.self_lh_gained = 0;
        }
    }

    /// Advances camp states from GSI clock/position/last_hits + minimap camp-icon probes.
    /// Returns the indices of any camps that newly transitioned to `Cleared` on this tick
    /// (useful for event-driven route replanning when a teammate clears a planned camp).
    pub fn update(
        &mut self,
        geom: &MapGeometry742a,
        clock_time: i32,
        paused: bool,
        self_hero: &SelfLiveHeroState,
        minimap_frame: Option<&MinimapFrameResult>,
    ) -> Vec<usize> {
        if self.entries.len() != geom.camps.len() {
            *self = Self::new(geom.camps.len(), clock_time);
        }
        // If the engine booted mid-match while the game/replay is paused, still initialize camps
        // to Alive for the current minute so paused route preview never sees 28 empty camps.
        if paused {
            if clock_time >= 60 && self.last_minute_bucket == 0 {
                self.last_minute_bucket = clock_time / 60;
                for e in &mut self.entries {
                    e.status = CampStatus::Alive;
                    e.stack_count = e.stack_count.max(1);
                }
            }
            return Vec::new();
        }

        let mut newly_cleared = Vec::new();

        // 1. Neutral creeps first spawn at 1:00 (clock_time == 60) and respawn every `:00`.
        if clock_time < 60 {
            for e in &mut self.entries {
                e.status = CampStatus::Cleared;
                e.stack_count = 0;
                e.pull_attempt_minute = None;
                e.absent_votes = 0;
                e.present_votes = 0;
                e.self_entered_clock = None;
                e.self_lh_gained = 0;
            }
            self.last_minute_bucket = 0;
            self.prev_last_hits = Some(self_hero.last_hits);
            self.active_camp_idx = None;
            return newly_cleared;
        }

        let minute_bucket = clock_time / 60;
        let sec_of_min = clock_time % 60;
        if minute_bucket > self.last_minute_bucket {
            let prev_bucket = self.last_minute_bucket;
            self.last_minute_bucket = minute_bucket;
            self.active_camp_idx = None;
            for (idx, e) in self.entries.iter_mut().enumerate() {
                let camp = &geom.camps[idx];
                let self_blocking = self_hero.has_pos
                    && self_hero.alive
                    && dist2d(
                        [self_hero.xpos, self_hero.ypos],
                        [camp.world_x, camp.world_y],
                    ) < 360.0;
                let was_stacked = !self_blocking
                    && e.status == CampStatus::Alive
                    && e.pull_attempt_minute == Some(prev_bucket);
                e.status = if self_blocking {
                    CampStatus::Unknown
                } else {
                    CampStatus::Alive
                };
                if was_stacked {
                    e.stack_count = e.stack_count.max(1).saturating_add(1).min(4);
                } else if !self_blocking {
                    e.stack_count = e.stack_count.max(1);
                }
                e.pull_attempt_minute = None;
                e.absent_votes = 0;
                e.present_votes = 0;
                e.self_entered_clock = None;
                e.self_lh_gained = 0;
            }
        }

        // Detect opportunistic `:51..:57` stack pull attempts when the hero approaches a live camp
        // near stack timing without clearing it.
        if self_hero.has_pos && self_hero.alive && (51..=57).contains(&sec_of_min) {
            for (idx, camp) in geom.camps.iter().enumerate() {
                let d = dist2d(
                    [self_hero.xpos, self_hero.ypos],
                    [camp.world_x, camp.world_y],
                );
                if (360.0..=980.0).contains(&d) {
                    if let Some(e) = self.entries.get_mut(idx) {
                        if e.status == CampStatus::Alive && e.self_lh_gained == 0 {
                            e.pull_attempt_minute = Some(minute_bucket);
                        }
                    }
                }
            }
        }

        // 2. Local player proximity + GSI `last_hits` instant self-clear confirmation.
        let lh_delta = self
            .prev_last_hits
            .map(|prev| self_hero.last_hits.saturating_sub(prev))
            .unwrap_or(0);
        self.prev_last_hits = Some(self_hero.last_hits);

        let mut self_near_camp: Option<(usize, f32)> = None;
        if self_hero.has_pos && self_hero.alive {
            let mut best: Option<(usize, f32)> = None;
            for (idx, camp) in geom.camps.iter().enumerate() {
                let d = dist2d(
                    [self_hero.xpos, self_hero.ypos],
                    [camp.world_x, camp.world_y],
                );
                if d <= 720.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some((idx, d));
                }
            }
            self_near_camp = best;
        }

        // If player just left a camp where they already scored >= 2 last hits, mark it cleared.
        if let Some(prev_idx) = self.active_camp_idx {
            let still_same = self_near_camp.map(|(i, _)| i == prev_idx).unwrap_or(false);
            if !still_same {
                let mut prev_dur: Option<f32> = None;
                if let Some(e) = self.entries.get_mut(prev_idx) {
                    if e.status != CampStatus::Cleared && e.self_lh_gained >= 2 {
                        prev_dur = e
                            .self_entered_clock
                            .map(|t0| (clock_time - t0).clamp(2, 35) as f32);
                        e.status = CampStatus::Cleared;
                        e.stack_count = 0;
                        e.last_cleared_clock = Some(clock_time);
                        e.absent_votes = 3;
                        e.present_votes = 0;
                        newly_cleared.push(prev_idx);
                    }
                    e.self_entered_clock = None;
                    e.self_lh_gained = 0;
                }
                if let Some(dur) = prev_dur {
                    self.push_observation(geom.camps[prev_idx].effective_tier(clock_time), dur);
                }
                self.active_camp_idx = None;
            }
        }

        if let Some((near_idx, _)) = self_near_camp {
            self.active_camp_idx = Some(near_idx);
            let expected_creeps =
                geom.camps[near_idx].avg_creep_count.round().clamp(2.0, 5.0) as u32;
            let probe_absent_now = minimap_frame
                .and_then(|mm| mm.camp_icon_probes.get(near_idx))
                .map(|&p| p == CampIconProbe::Absent)
                .unwrap_or(false);

            let mut recorded_dur: Option<f32> = None;
            if let Some(e) = self.entries.get_mut(near_idx) {
                if e.status != CampStatus::Cleared {
                    if e.self_entered_clock.is_none() {
                        e.self_entered_clock = Some(clock_time);
                    }
                    if lh_delta > 0 {
                        e.self_lh_gained = e.self_lh_gained.saturating_add(lh_delta);
                    }
                    let cleared_by_lh = e.self_lh_gained >= expected_creeps
                        || (e.self_lh_gained >= 1 && probe_absent_now);
                    // Also handle walking right onto an already-empty camp (cleared earlier by a teammate)
                    let walked_onto_empty = probe_absent_now
                        && dist2d(
                            [self_hero.xpos, self_hero.ypos],
                            [geom.camps[near_idx].world_x, geom.camps[near_idx].world_y],
                        ) <= 420.0
                        && e.self_entered_clock
                            .map(|t0| (clock_time - t0) >= 2 && e.self_lh_gained == 0)
                            .unwrap_or(false);
                    if cleared_by_lh || walked_onto_empty {
                        if cleared_by_lh {
                            recorded_dur = e
                                .self_entered_clock
                                .map(|t0| (clock_time - t0).clamp(2, 35) as f32);
                        }
                        e.status = CampStatus::Cleared;
                        e.stack_count = 0;
                        e.last_cleared_clock = Some(clock_time);
                        e.absent_votes = 6;
                        e.present_votes = 0;
                        e.self_entered_clock = None;
                        e.self_lh_gained = 0;
                        newly_cleared.push(near_idx);
                    }
                }
            }
            if let Some(dur) = recorded_dur {
                self.push_observation(geom.camps[near_idx].effective_tier(clock_time), dur);
            }
        }

        // 3. Minimap yellow-triangle probes (teammate clears, blocked camps, confirmation).
        if let Some(mm) = minimap_frame {
            // Detect full-map lit vision (Spectator / Watch Live / bright minimal backdrop):
            // when >= 80% of the minimap reads lit, tiny scaled camp triangles are much easier
            // to miss under icons/overlays, so require stronger persistence and never wipe camps
            // right around the hero purely from minimap pixels.
            let lit_cells = mm.vision_grid.visible.iter().filter(|&&v| v).count();
            let full_map_vision =
                (lit_cells as f32 / mm.vision_grid.visible.len().max(1) as f32) >= 0.80;

            for (idx, &probe) in mm.camp_icon_probes.iter().enumerate() {
                let Some(e) = self.entries.get_mut(idx) else {
                    continue;
                };
                let camp = &geom.camps[idx];
                // Never override a very recent self-clear in the same minute with stray noise.
                let recently_cleared_this_min = e
                    .last_cleared_clock
                    .map(|c| c / 60 == minute_bucket && (clock_time - c) <= 4)
                    .unwrap_or(false);

                match probe {
                    CampIconProbe::Present => {
                        e.absent_votes = 0;
                        e.present_votes = e.present_votes.saturating_add(1);
                        if !recently_cleared_this_min && e.present_votes >= 2 {
                            e.status = CampStatus::Alive;
                            e.stack_count = e.stack_count.max(1);
                        }
                    }
                    CampIconProbe::Absent => {
                        e.present_votes = 0;
                        let self_dist = if self_hero.has_pos && self_hero.alive {
                            dist2d(
                                [self_hero.xpos, self_hero.ypos],
                                [camp.world_x, camp.world_y],
                            )
                        } else {
                            f32::MAX
                        };
                        // Protect camps right near the hero (hero icon / HP bar / spells often
                        // cover the camp triangle on 288x288 minimaps) and protect nearby camps
                        // in full-map spectator view from false minimal-bg wipes.
                        let protected_near_self =
                            self_dist <= 820.0 || (full_map_vision && self_dist <= 2200.0);
                        let visible_in_vision =
                            mm.vision_grid.is_uv_visible(camp.uv[0], camp.uv[1]);
                        if visible_in_vision && !protected_near_self {
                            e.absent_votes = e.absent_votes.saturating_add(1);
                            if e.status != CampStatus::Cleared && e.absent_votes >= 6 {
                                e.status = CampStatus::Cleared;
                                e.stack_count = 0;
                                e.last_cleared_clock = Some(clock_time);
                                newly_cleared.push(idx);
                            }
                        } else {
                            e.absent_votes = 0;
                        }
                    }
                    CampIconProbe::Occluded => {
                        // Hold current state cleanly while hero/creep/camera covers the camp UV.
                    }
                }
            }
        }

        newly_cleared.sort_unstable();
        newly_cleared.dedup();
        newly_cleared
    }

    fn push_observation(&mut self, tier: CampTier, actual_secs: f32) {
        if self.recent_observations.len() >= 12 {
            self.recent_observations.pop_front();
        }
        self.recent_observations
            .push_back(ClearTimeObservation { tier, actual_secs });
    }
}

fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map_data::{
        CampOrigin, MapOverviewBounds, NeutralCampAnchor, TacticalZone, TacticalZoneId,
        MAP_GEOMETRY_SCHEMA_VERSION,
    };
    use crate::types::TARGET_DOTA_PATCH;
    use crate::vision::{CreepFrontState, VisionGrid32};
    use std::collections::HashMap;

    fn sample_geom() -> MapGeometry742a {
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
                entity_name: "camp_0".to_string(),
                world_x: -1450.0,
                world_y: -3350.0,
                uv: overview.world_to_uv(-1450.0, -3350.0),
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantMainJungle,
                base_expected_gold: 88.0,
                base_expected_xp: 145.0,
                avg_creep_count: 2.3,
                pull_second: 54,
            },
            NeutralCampAnchor {
                entity_name: "camp_1".to_string(),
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
        ];
        MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers: Vec::new(),
            camps,
            objectives: Vec::new(),
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::new(),
            grid_nav: None,
        }
    }

    fn frame_with_probes(probes: Vec<CampIconProbe>) -> MinimapFrameResult {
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
            camp_icon_probes: probes,
            zone_crowded_enemy_floor: [0; TacticalZoneId::COUNT],
        }
    }

    #[test]
    fn camps_spawn_at_minute_one_clear_via_last_hits_and_respawn_at_next_minute() {
        let geom = sample_geom();
        let mut tracker = CampStateTracker::new(geom.camps.len(), 30);
        let mut self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: -1400.0,
            ypos: -3300.0,
            last_hits: 10,
            ..Default::default()
        };

        // Before 1:00 -> camps not spawned yet
        tracker.update(&geom, 45, false, &self_hero, None);
        assert_eq!(tracker.status(0), CampStatus::Cleared);
        assert_eq!(tracker.status(1), CampStatus::Cleared);

        // Move away and cross 1:00 -> both camps spawn Alive
        self_hero.xpos = -4000.0;
        self_hero.ypos = -4000.0;
        tracker.update(&geom, 61, false, &self_hero, None);
        assert_eq!(tracker.status(0), CampStatus::Alive);
        assert_eq!(tracker.status(1), CampStatus::Alive);

        // Walk to camp 0 and kill 2 creeps -> cleared immediately + observation recorded
        self_hero.xpos = -1450.0;
        self_hero.ypos = -3350.0;
        tracker.update(&geom, 65, false, &self_hero, None);
        self_hero.last_hits = 12;
        let cleared = tracker.update(&geom, 71, false, &self_hero, None);
        assert_eq!(cleared, vec![0]);
        assert_eq!(tracker.status(0), CampStatus::Cleared);
        assert_eq!(tracker.recent_observations().len(), 1);
        assert!((tracker.recent_observations()[0].actual_secs - 6.0).abs() < 1e-3);

        // Cross 2:00 away from camp 0 -> respawns Alive
        self_hero.xpos = -4000.0;
        self_hero.ypos = -4000.0;
        tracker.update(&geom, 121, false, &self_hero, None);
        assert_eq!(tracker.status(0), CampStatus::Alive);
    }

    #[test]
    fn minimap_probes_detect_teammate_clear_and_ignore_occlusion() {
        let geom = sample_geom();
        let mut tracker = CampStateTracker::new(geom.camps.len(), 125);
        let self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: -6000.0,
            ypos: -6000.0,
            last_hits: 40,
            ..Default::default()
        };

        // Occluded probes should never clear camp 1
        let occ = frame_with_probes(vec![CampIconProbe::Present, CampIconProbe::Occluded]);
        for t in 126..135 {
            tracker.update(&geom, t, false, &self_hero, Some(&occ));
        }
        assert_eq!(tracker.status(1), CampStatus::Alive);

        // Absent probes in FOG OF WAR must NEVER falsely mark camp 1 as Cleared!
        let fog_abs = frame_with_probes(vec![CampIconProbe::Present, CampIconProbe::Absent]);
        for t in 135..145 {
            tracker.update(&geom, t, false, &self_hero, Some(&fog_abs));
        }
        assert_eq!(
            tracker.status(1),
            CampStatus::Alive,
            "fogged camp must never be falsely cleared by dimmed minimap probe"
        );

        // Once ally vision illuminates camp 1, 6 consecutive Absent probes confirm teammate clear
        let mut lit_abs = frame_with_probes(vec![CampIconProbe::Present, CampIconProbe::Absent]);
        lit_abs.vision_grid.visible = [true; 32 * 32];
        let mut cleared_seen = false;
        for t in 146..153 {
            let newly = tracker.update(&geom, t, false, &self_hero, Some(&lit_abs));
            if newly.contains(&1) {
                cleared_seen = true;
            }
        }
        assert!(cleared_seen);
        assert_eq!(tracker.status(1), CampStatus::Cleared);
        assert_eq!(tracker.status(0), CampStatus::Alive);
    }
}
