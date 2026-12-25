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
    let escape_risk = estimate_path_risk([0.0, 0.0], [-1_000.0, 0.0], travel, &geom, &danger_of);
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
                    if fr.clock >= 300 && (4..=10).contains(&dt_to_next) && !plan.steps.is_empty() {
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
