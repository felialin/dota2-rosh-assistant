//! Pure, runtime-decoupled Dota 2 `7.42a` tactical decision & farming planning core.
//!
//! Both the live desktop runtime and the offline `rosh-replay-audit` benchmark/CI gate
//! execute the exact same pure decision functions from this crate, ensuring zero drift
//! between offline evaluation and live gameplay.

pub mod contracts;
pub mod enemy_items;
pub mod farm_graph;
pub mod farm_planner;
pub mod farm_state;
pub mod farm_value_model;
pub mod fog_model;
pub mod hero_farm_profile;
pub mod lane_forecast;
pub mod map_data;
pub mod tactical_engine;
pub mod threat_tracker;
pub mod types;
pub mod vision;

use crate::contracts::{
    RiskLevel, ZoneDecisionState, ZoneThreatSource, ZONE_RISK_CAUTION_MIN, ZONE_RISK_CRITICAL_MIN,
    ZONE_RISK_DANGER_MIN,
};
use crate::enemy_items::EnemyItemStore;
use crate::farm_planner::{FarmRoutePlan, FarmRoutePlanner};
use crate::farm_state::{CampStateTracker, CampStatus};
use crate::hero_farm_profile::HeroFarmProfile;
use crate::lane_forecast::{LaneWaveForecaster, LaneWaveWindow, SimulatedEnemyWave};
use crate::map_data::{MapGeometry742a, TacticalZoneId};
use crate::tactical_engine::{TacticalEngine, TacticalPriorsCatalog, TacticalSnapshotPayload};
use crate::types::{
    HeroNameResolver, LiveMapClockState, Position, SelfLiveHeroState, Side, TacticalHudMode,
};
use crate::vision::{MinimapFrameResult, TrackedEnemyMotion};
use std::collections::HashMap;
use std::time::Instant;

/// Complete runtime-agnostic observation snapshot for one decision tick.
pub struct CoreTickInput<'a> {
    pub geom: &'a MapGeometry742a,
    pub map_clock: &'a LiveMapClockState,
    pub self_hero: &'a SelfLiveHeroState,
    pub minimap_frame: &'a MinimapFrameResult,
    pub tracked_enemies: &'a HashMap<u32, TrackedEnemyMotion>,
    pub item_store: &'a EnemyItemStore,
    pub hero_names: &'a dyn HeroNameResolver,
    pub mode: TacticalHudMode,
    pub click_through: bool,
    pub pos_rates: Option<&'a [f32; 5]>,
    /// Optional wall-clock frame delta in seconds: `Some(dt)` calls
    /// `engine.evaluate_tick_with_dt(..., Some(dt))` (live runtime), while `None` calls
    /// `engine.evaluate_tick(...)` (offline 1 Hz replay evaluation).
    pub dt_secs: Option<f32>,
    /// When `true`, runs TD-OPTW `farm_planner.update_with_context(...)` and times it into
    /// `planner_solve_us`. When `false`, skips solving while still updating `engine`,
    /// `camp_tracker`, `lane_forecaster`, `profile`, `lane_waves`, and `tower_alive`.
    pub run_farm_planner: bool,
    /// Optional team perspective override for wave/farm planning (e.g. live spectator previewing
    /// a hero on the opposite team from `self.ally_side`).
    pub farm_side_override: Option<Side>,
    /// Optional lookahead horizon for `forecast_farmable_waves` (defaults to `60.0` seconds).
    pub wave_horizon_secs: Option<f32>,
    /// Optional pre-filtered allied core positions. When `None`, excludes `self_hero.hero_id`
    /// from `minimap_frame.ally_core_positions`.
    pub ally_core_positions_override: Option<&'a [[f32; 2]]>,
    /// When `true` and `farm_side != self.ally_side`, neutralizes danger zones and smoke risk
    /// passed to `farm_planner` so a spectated opposite-team hero never treats teammates as threats.
    pub neutralize_opposite_side_zones: bool,
    /// Optional camp indices forced to `CampStatus::Cleared` strictly after
    /// `camp_tracker.update(...)` and before `farm_planner.update_with_context(...)`.
    pub cleared_camp_overrides: &'a [usize],
}

/// Complete pure decision output for one tick (consumed by live HUD or offline evaluator).
pub struct CoreTickOutput {
    pub snapshot: TacticalSnapshotPayload,
    pub farm_route: Option<FarmRoutePlan>,
    pub simulated_enemy_waves: Vec<SimulatedEnemyWave>,
    pub newly_cleared: Vec<usize>,
    pub tower_alive: HashMap<String, bool>,
    pub lane_waves: Vec<LaneWaveWindow>,
    pub profile: HeroFarmProfile,
    pub ally_core_positions: Vec<[f32; 2]>,
    pub planner_solve_us: f64,
}

fn neutralize_zones_for_side(
    preview_side: Side,
    template: &[ZoneDecisionState],
) -> Vec<ZoneDecisionState> {
    let opp = preview_side.opposite();
    let opp_base = match opp {
        Side::Radiant => TacticalZoneId::RadiantBase,
        Side::Dire => TacticalZoneId::DireBase,
    };
    template
        .iter()
        .map(|z| {
            let mut copy = z.clone();
            let d = if z.zone_id == opp_base {
                0.95
            } else if z.zone_id.owner_side() == Some(opp) {
                0.55
            } else if z.zone_id.owner_side() == Some(preview_side) {
                0.15
            } else {
                0.26
            };
            copy.danger_score = d;
            copy.risk_level = if d >= ZONE_RISK_CRITICAL_MIN {
                RiskLevel::Critical
            } else if d >= ZONE_RISK_DANGER_MIN {
                RiskLevel::Danger
            } else if d >= ZONE_RISK_CAUTION_MIN {
                RiskLevel::Caution
            } else {
                RiskLevel::Safe
            };
            copy.top_threat_hero = None;
            copy.threat_source = ZoneThreatSource::None;
            copy.anchor_uv = None;
            copy.map_tag_short.clear();
            copy
        })
        .collect()
}

/// Unified pure decision core combining enemy spatiotemporal risk estimation, camp/wave
/// tracking, and short-horizon farming planning.
pub struct DecisionCore {
    pub engine: TacticalEngine,
    pub camp_tracker: CampStateTracker,
    pub lane_forecaster: LaneWaveForecaster,
    pub farm_planner: FarmRoutePlanner,
    pub ally_side: Side,
}

impl DecisionCore {
    pub fn new(
        ally_side: Side,
        enemy_roster: &[(u32, Position)],
        geom: &MapGeometry742a,
        priors: TacticalPriorsCatalog,
        initial_clock: i32,
    ) -> Self {
        Self {
            engine: TacticalEngine::new(ally_side, enemy_roster, geom, priors),
            camp_tracker: CampStateTracker::new(geom.camps.len(), initial_clock),
            lane_forecaster: LaneWaveForecaster::new(geom),
            farm_planner: FarmRoutePlanner::new(geom),
            ally_side,
        }
    }

    pub fn step(&mut self, input: &CoreTickInput<'_>) -> CoreTickOutput {
        let mut snapshot = match input.dt_secs {
            Some(dt) => self.engine.evaluate_tick_with_dt(
                input.geom,
                input.map_clock,
                input.self_hero,
                input.minimap_frame,
                input.tracked_enemies,
                input.item_store,
                input.hero_names,
                input.mode,
                input.click_through,
                Some(dt),
            ),
            None => self.engine.evaluate_tick(
                input.geom,
                input.map_clock,
                input.self_hero,
                input.minimap_frame,
                input.tracked_enemies,
                input.item_store,
                input.hero_names,
                input.mode,
                input.click_through,
            ),
        };

        let clock = input.map_clock.clock_time;
        let paused = input.map_clock.paused;
        let farm_side = input.farm_side_override.unwrap_or(self.ally_side);
        let newly_cleared = self.camp_tracker.update(
            input.geom,
            clock,
            paused,
            input.self_hero,
            Some(input.minimap_frame),
        );
        for &camp_idx in input.cleared_camp_overrides {
            self.camp_tracker
                .set_camp_status(camp_idx, CampStatus::Cleared);
        }

        // Merge live GSI building HP (authoritative) over minimap outer-tower states.
        let mut tower_alive = input.minimap_frame.outer_tower_alive.clone();
        for (bname, &(hp, _)) in &input.map_clock.building_hp {
            tower_alive.insert(bname.clone(), hp > 0);
        }

        self.lane_forecaster.update(
            input.geom,
            clock,
            paused,
            &input.minimap_frame.creep_fronts,
            &tower_alive,
            input.self_hero,
        );
        let simulated_enemy_waves =
            self.lane_forecaster
                .simulate_enemy_waves(input.geom, farm_side, clock, &tower_alive);
        let wave_horizon = input.wave_horizon_secs.unwrap_or(60.0);
        let lane_waves = self.lane_forecaster.forecast_farmable_waves(
            input.geom,
            farm_side,
            clock,
            wave_horizon,
            &tower_alive,
        );

        let profile = HeroFarmProfile::build(
            input.self_hero.hero_id,
            input.geom,
            input.self_hero,
            self.camp_tracker.recent_observations(),
        )
        .with_wave_clear_observations(self.lane_forecaster.recent_wave_clear_secs());

        let ally_core_positions: Vec<[f32; 2]> = match input.ally_core_positions_override {
            Some(override_pos) => override_pos.to_vec(),
            None => input
                .minimap_frame
                .ally_core_positions
                .iter()
                .filter(|&&(hid, _)| input.self_hero.hero_id != Some(hid))
                .map(|&(_, pos)| pos)
                .collect(),
        };

        let (farm_route, planner_solve_us) = if input.run_farm_planner {
            let opposite_side_zones =
                if input.neutralize_opposite_side_zones && farm_side != self.ally_side {
                    Some(neutralize_zones_for_side(farm_side, &snapshot.zones))
                } else {
                    None
                };
            let planner_zones = opposite_side_zones.as_deref().unwrap_or(&snapshot.zones);
            let planner_smoke = if opposite_side_zones.is_some() {
                RiskLevel::Safe
            } else {
                snapshot.smoke_risk
            };
            let t0 = Instant::now();
            let route = self.farm_planner.update_with_context(
                input.geom,
                farm_side,
                clock,
                paused,
                input.self_hero,
                &profile,
                &self.camp_tracker,
                &newly_cleared,
                &lane_waves,
                planner_zones,
                planner_smoke,
                &tower_alive,
                &ally_core_positions,
                input.pos_rates,
            );
            (route, t0.elapsed().as_secs_f64() * 1e6)
        } else {
            (None, 0.0)
        };

        snapshot.farm_route = farm_route.clone();
        snapshot.simulated_enemy_waves = simulated_enemy_waves.clone();

        CoreTickOutput {
            snapshot,
            farm_route,
            simulated_enemy_waves,
            newly_cleared,
            tower_alive,
            lane_waves,
            profile,
            ally_core_positions,
            planner_solve_us,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FallbackHeroNames;

    fn make_test_core() -> (MapGeometry742a, DecisionCore, EnemyItemStore) {
        let geom = crate::tactical_engine::tests::test_geom();
        let priors = TacticalPriorsCatalog::load_embedded().expect("load 7.42a priors");
        let item_store = EnemyItemStore::new(&priors.key_items);
        let roster = vec![
            (2, Position::Mid),
            (7, Position::Off),
            (14, Position::SoftSupport),
        ];
        let core = DecisionCore::new(Side::Radiant, &roster, &geom, priors, 0);
        (geom, core, item_store)
    }

    #[test]
    fn decision_core_step_respects_run_farm_planner_and_dt_secs() {
        let (geom, mut core, item_store) = make_test_core();
        let names = FallbackHeroNames;
        let tracked = HashMap::new();
        let mut mm = MinimapFrameResult::default();
        mm.outer_tower_alive
            .insert("dota_goodguys_tower1_bot".to_string(), false);
        mm.ally_core_positions.push((1, [100.0, 200.0]));
        mm.ally_core_positions.push((11, [500.0, 600.0]));

        let mut map_clock = LiveMapClockState {
            clock_time: 420,
            paused: false,
            daytime: true,
            ..Default::default()
        };
        map_clock
            .building_hp
            .insert("dota_goodguys_tower1_bot".to_string(), (1200, 1800));
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            level: 10,
            alive: true,
            has_pos: true,
            xpos: -1000.0,
            ypos: -4200.0,
            health_percent: 90,
            mana_percent: 80,
            tp_ready: true,
            ..Default::default()
        };

        let out_skip = core.step(&CoreTickInput {
            geom: &geom,
            map_clock: &map_clock,
            self_hero: &self_hero,
            minimap_frame: &mm,
            tracked_enemies: &tracked,
            item_store: &item_store,
            hero_names: &names,
            mode: TacticalHudMode::Hunt,
            click_through: true,
            pos_rates: None,
            dt_secs: Some(0.5),
            run_farm_planner: false,
            farm_side_override: None,
            wave_horizon_secs: None,
            ally_core_positions_override: None,
            neutralize_opposite_side_zones: false,
            cleared_camp_overrides: &[],
        });
        assert!(out_skip.farm_route.is_none());
        assert_eq!(out_skip.planner_solve_us, 0.0);
        assert_eq!(
            out_skip.tower_alive.get("dota_goodguys_tower1_bot"),
            Some(&true),
            "building_hp must override minimap outer_tower_alive"
        );
        assert_eq!(out_skip.ally_core_positions, vec![[500.0, 600.0]]);
        assert!(!out_skip.snapshot.zones.is_empty());

        map_clock.clock_time = 421;
        let out_plan = core.step(&CoreTickInput {
            geom: &geom,
            map_clock: &map_clock,
            self_hero: &self_hero,
            minimap_frame: &mm,
            tracked_enemies: &tracked,
            item_store: &item_store,
            hero_names: &names,
            mode: TacticalHudMode::Farm,
            click_through: true,
            pos_rates: None,
            dt_secs: None,
            run_farm_planner: true,
            farm_side_override: None,
            wave_horizon_secs: Some(75.0),
            ally_core_positions_override: None,
            neutralize_opposite_side_zones: false,
            cleared_camp_overrides: &[],
        });
        assert!(out_plan.planner_solve_us >= 0.0);
        assert_eq!(out_plan.ally_core_positions, vec![[500.0, 600.0]]);
        assert!(out_plan.profile.effective_move_speed >= 270.0);
        assert_eq!(
            out_plan.snapshot.farm_route.is_some(),
            out_plan.farm_route.is_some()
        );
    }

    #[test]
    fn decision_core_step_applies_camp_and_ally_overrides() {
        let (geom, mut core, item_store) = make_test_core();
        let names = FallbackHeroNames;
        let tracked = HashMap::new();
        let mm = MinimapFrameResult::default();
        let map_clock = LiveMapClockState {
            clock_time: 600,
            paused: false,
            daytime: true,
            ..Default::default()
        };
        let self_hero = SelfLiveHeroState {
            hero_id: Some(1),
            level: 12,
            alive: true,
            has_pos: true,
            xpos: 0.0,
            ypos: 0.0,
            health_percent: 90,
            mana_percent: 80,
            tp_ready: true,
            ..Default::default()
        };
        let custom_allies = [[1234.0, -567.0]];
        let cleared = if geom.camps.is_empty() {
            Vec::new()
        } else {
            vec![0usize]
        };

        let out = core.step(&CoreTickInput {
            geom: &geom,
            map_clock: &map_clock,
            self_hero: &self_hero,
            minimap_frame: &mm,
            tracked_enemies: &tracked,
            item_store: &item_store,
            hero_names: &names,
            mode: TacticalHudMode::Farm,
            click_through: true,
            pos_rates: None,
            dt_secs: None,
            run_farm_planner: true,
            farm_side_override: Some(Side::Dire),
            wave_horizon_secs: None,
            ally_core_positions_override: Some(&custom_allies),
            neutralize_opposite_side_zones: true,
            cleared_camp_overrides: &cleared,
        });
        assert_eq!(out.ally_core_positions, custom_allies.to_vec());
        if !cleared.is_empty() {
            assert_eq!(core.camp_tracker.status(0), CampStatus::Cleared);
        }
    }
}
