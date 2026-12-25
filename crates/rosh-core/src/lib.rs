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

use crate::enemy_items::EnemyItemStore;
use crate::farm_planner::{FarmRoutePlan, FarmRoutePlanner};
use crate::farm_state::CampStateTracker;
use crate::hero_farm_profile::HeroFarmProfile;
use crate::lane_forecast::{LaneWaveForecaster, SimulatedEnemyWave};
use crate::map_data::MapGeometry742a;
use crate::tactical_engine::{TacticalEngine, TacticalPriorsCatalog, TacticalSnapshotPayload};
use crate::types::{
    HeroNameResolver, LiveMapClockState, Position, SelfLiveHeroState, Side, TacticalHudMode,
};
use crate::vision::{MinimapFrameResult, TrackedEnemyMotion};
use std::collections::HashMap;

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
}

/// Complete pure decision output for one tick (consumed by live HUD or offline evaluator).
pub struct CoreTickOutput {
    pub snapshot: TacticalSnapshotPayload,
    pub farm_route: Option<FarmRoutePlan>,
    pub simulated_enemy_waves: Vec<SimulatedEnemyWave>,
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
        let mut snapshot = self.engine.evaluate_tick(
            input.geom,
            input.map_clock,
            input.self_hero,
            input.minimap_frame,
            input.tracked_enemies,
            input.item_store,
            input.hero_names,
            input.mode,
            input.click_through,
        );

        let clock = input.map_clock.clock_time;
        let paused = input.map_clock.paused;
        let newly_cleared = self.camp_tracker.update(
            input.geom,
            clock,
            paused,
            input.self_hero,
            Some(input.minimap_frame),
        );

        let mut tower_alive: HashMap<String, bool> = HashMap::new();
        for t in &input.geom.towers {
            let alive = if let Some(&(hp, _)) = input.map_clock.building_hp.get(&t.entity_name) {
                hp > 0
            } else if t.tier <= 2 {
                input
                    .minimap_frame
                    .outer_tower_alive
                    .get(&t.entity_name)
                    .copied()
                    .unwrap_or(true)
            } else {
                true
            };
            tower_alive.insert(t.entity_name.clone(), alive);
        }

        self.lane_forecaster.update(
            input.geom,
            clock,
            paused,
            &input.minimap_frame.creep_fronts,
            &tower_alive,
            input.self_hero,
        );
        let simulated_enemy_waves = self.lane_forecaster.simulate_enemy_waves(
            input.geom,
            self.ally_side,
            clock,
            &tower_alive,
        );
        let lane_waves = self.lane_forecaster.forecast_farmable_waves(
            input.geom,
            self.ally_side,
            clock,
            60.0,
            &tower_alive,
        );

        let profile = HeroFarmProfile::build(
            input.self_hero.hero_id,
            input.geom,
            input.self_hero,
            self.camp_tracker.recent_observations(),
        )
        .with_wave_clear_observations(self.lane_forecaster.recent_wave_clear_secs());

        let ally_core_positions: Vec<[f32; 2]> = input
            .minimap_frame
            .ally_core_positions
            .iter()
            .filter(|&&(hid, _)| input.self_hero.hero_id != Some(hid))
            .map(|&(_, pos)| pos)
            .collect();

        let farm_route = self.farm_planner.update_with_context(
            input.geom,
            self.ally_side,
            clock,
            paused,
            input.self_hero,
            &profile,
            &self.camp_tracker,
            &newly_cleared,
            &lane_waves,
            &snapshot.zones,
            snapshot.smoke_risk,
            &tower_alive,
            &ally_core_positions,
            input.pos_rates,
        );

        snapshot.farm_route = farm_route.clone();
        snapshot.simulated_enemy_waves = simulated_enemy_waves.clone();

        CoreTickOutput {
            snapshot,
            farm_route,
            simulated_enemy_waves,
        }
    }
}
