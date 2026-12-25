use super::*;
use crate::map_data::{
    CampOrigin, CampTier, MapOverviewBounds, NeutralCampAnchor, TacticalZone, TowerAnchor, ZoneEdge,
};
use crate::types::{FallbackHeroNames, SpectatorHeroTruth};
use crate::vision::{CreepFrontState, VisionGrid32};

pub(crate) fn test_geom() -> MapGeometry742a {
    let overview = MapOverviewBounds {
        patch: TARGET_DOTA_PATCH.to_string(),
        pos_x: -9472.0,
        pos_y: 9472.0,
        scale: 18.5,
        overview_res: 1024.0,
    };
    // Authentic 7.42a VPK 29-micro-zone centers & radii (derived from local maps/dota.vpk)
    let authentic_742a_layout = |id: TacticalZoneId| -> ([f32; 2], f32) {
        match id {
            TacticalZoneId::RadiantBase => ([0.106, 0.866], 2100.0),
            TacticalZoneId::RadiantMidLane => ([0.388, 0.605], 1450.0),
            TacticalZoneId::RadiantMainJungle => ([0.409, 0.716], 1550.0),
            TacticalZoneId::RadiantMainFront => ([0.548, 0.743], 1550.0),
            TacticalZoneId::RadiantSafeBack => ([0.439, 0.893], 1550.0),
            TacticalZoneId::RadiantSafeOuter => ([0.702, 0.891], 1600.0),
            TacticalZoneId::RadiantTriangle => ([0.259, 0.514], 1550.0),
            TacticalZoneId::RadiantOffLane => ([0.161, 0.474], 1450.0),
            TacticalZoneId::RadiantOffOuter => ([0.070, 0.529], 1550.0),
            TacticalZoneId::RadiantTormentor => ([0.896, 0.733], 1500.0),
            TacticalZoneId::DireBase => ([0.878, 0.152], 2100.0),
            TacticalZoneId::DireMidLane => ([0.593, 0.418], 1450.0),
            TacticalZoneId::DireMainJungle => ([0.560, 0.322], 1550.0),
            TacticalZoneId::DireMainFront => ([0.451, 0.253], 1550.0),
            TacticalZoneId::DireSafeBack => ([0.539, 0.120], 1550.0),
            TacticalZoneId::DireSafeOuter => ([0.286, 0.117], 1600.0),
            TacticalZoneId::DireTriangle => ([0.704, 0.511], 1550.0),
            TacticalZoneId::DireOffLane => ([0.834, 0.549], 1450.0),
            TacticalZoneId::DireOffOuter => ([0.932, 0.500], 1550.0),
            TacticalZoneId::DireTormentor => ([0.098, 0.222], 1500.0),
            TacticalZoneId::TopRiverRoshan => ([0.331, 0.374], 1450.0),
            TacticalZoneId::TopPowerRune => ([0.413, 0.441], 1350.0),
            TacticalZoneId::MidRiver => ([0.489, 0.510], 1350.0),
            TacticalZoneId::BotPowerRune => ([0.562, 0.564], 1350.0),
            TacticalZoneId::BotRiverRoshan => ([0.649, 0.645], 1450.0),
            TacticalZoneId::TopLaneMidpoint => ([0.228, 0.198], 1550.0),
            TacticalZoneId::BotLaneMidpoint => ([0.803, 0.805], 1550.0),
            TacticalZoneId::RiverFloodedMid => ([0.301, 0.278], 1450.0),
            TacticalZoneId::RiverFloodedBot => ([0.728, 0.730], 1450.0),
        }
    };
    let mut zones: Vec<TacticalZone> = TacticalZoneId::ALL
        .iter()
        .map(|&id| {
            let ([u, v], radius_world) = authentic_742a_layout(id);
            let cw = overview.uv_to_world(u, v);
            TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: cw,
                center_uv: [u, v],
                radius_world,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: match id {
                    TacticalZoneId::RadiantSafeOuter => Some(Side::Radiant),
                    TacticalZoneId::DireSafeOuter => Some(Side::Dire),
                    _ => None,
                },
                edges: Vec::new(),
            }
        })
        .collect();

    // Connect adjacent 29-zone corridors cleanly
    let pairs = [
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantMidLane),
        (
            TacticalZoneId::RadiantBase,
            TacticalZoneId::RadiantMainJungle,
        ),
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantSafeBack),
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantTriangle),
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantOffLane),
        (TacticalZoneId::RadiantMidLane, TacticalZoneId::MidRiver),
        (
            TacticalZoneId::RadiantMidLane,
            TacticalZoneId::RadiantMainJungle,
        ),
        (
            TacticalZoneId::RadiantMidLane,
            TacticalZoneId::RadiantTriangle,
        ),
        (TacticalZoneId::RadiantMidLane, TacticalZoneId::TopPowerRune),
        (TacticalZoneId::RadiantMidLane, TacticalZoneId::BotPowerRune),
        (
            TacticalZoneId::RadiantMainJungle,
            TacticalZoneId::RadiantMainFront,
        ),
        (
            TacticalZoneId::RadiantMainJungle,
            TacticalZoneId::RadiantSafeBack,
        ),
        (
            TacticalZoneId::RadiantMainJungle,
            TacticalZoneId::BotPowerRune,
        ),
        (
            TacticalZoneId::RadiantMainFront,
            TacticalZoneId::RadiantSafeOuter,
        ),
        (
            TacticalZoneId::RadiantMainFront,
            TacticalZoneId::BotRiverRoshan,
        ),
        (
            TacticalZoneId::RadiantMainFront,
            TacticalZoneId::RiverFloodedBot,
        ),
        (
            TacticalZoneId::RadiantSafeBack,
            TacticalZoneId::RadiantSafeOuter,
        ),
        (
            TacticalZoneId::RadiantTriangle,
            TacticalZoneId::RadiantOffLane,
        ),
        (
            TacticalZoneId::RadiantTriangle,
            TacticalZoneId::TopPowerRune,
        ),
        (
            TacticalZoneId::RadiantTriangle,
            TacticalZoneId::TopRiverRoshan,
        ),
        (
            TacticalZoneId::RadiantOffLane,
            TacticalZoneId::RadiantOffOuter,
        ),
        (
            TacticalZoneId::RadiantOffLane,
            TacticalZoneId::TopLaneMidpoint,
        ),
        (
            TacticalZoneId::RadiantSafeOuter,
            TacticalZoneId::BotLaneMidpoint,
        ),
        (
            TacticalZoneId::RadiantSafeOuter,
            TacticalZoneId::RadiantTormentor,
        ),
        (TacticalZoneId::DireBase, TacticalZoneId::DireMidLane),
        (TacticalZoneId::DireBase, TacticalZoneId::DireMainJungle),
        (TacticalZoneId::DireBase, TacticalZoneId::DireSafeBack),
        (TacticalZoneId::DireBase, TacticalZoneId::DireTriangle),
        (TacticalZoneId::DireBase, TacticalZoneId::DireOffLane),
        (TacticalZoneId::DireMidLane, TacticalZoneId::MidRiver),
        (TacticalZoneId::DireMidLane, TacticalZoneId::DireMainJungle),
        (TacticalZoneId::DireMidLane, TacticalZoneId::DireTriangle),
        (TacticalZoneId::DireMidLane, TacticalZoneId::TopPowerRune),
        (TacticalZoneId::DireMidLane, TacticalZoneId::BotPowerRune),
        (
            TacticalZoneId::DireMainJungle,
            TacticalZoneId::DireMainFront,
        ),
        (TacticalZoneId::DireMainJungle, TacticalZoneId::DireSafeBack),
        (TacticalZoneId::DireMainJungle, TacticalZoneId::TopPowerRune),
        (TacticalZoneId::DireMainFront, TacticalZoneId::DireSafeOuter),
        (
            TacticalZoneId::DireMainFront,
            TacticalZoneId::TopRiverRoshan,
        ),
        (
            TacticalZoneId::DireMainFront,
            TacticalZoneId::RiverFloodedMid,
        ),
        (TacticalZoneId::DireSafeBack, TacticalZoneId::DireSafeOuter),
        (TacticalZoneId::DireTriangle, TacticalZoneId::DireOffLane),
        (TacticalZoneId::DireTriangle, TacticalZoneId::BotPowerRune),
        (TacticalZoneId::DireTriangle, TacticalZoneId::BotRiverRoshan),
        (TacticalZoneId::DireOffLane, TacticalZoneId::DireOffOuter),
        (TacticalZoneId::DireOffLane, TacticalZoneId::BotLaneMidpoint),
        (
            TacticalZoneId::DireSafeOuter,
            TacticalZoneId::TopLaneMidpoint,
        ),
        (TacticalZoneId::DireSafeOuter, TacticalZoneId::DireTormentor),
        (TacticalZoneId::TopRiverRoshan, TacticalZoneId::TopPowerRune),
        (TacticalZoneId::TopPowerRune, TacticalZoneId::MidRiver),
        (TacticalZoneId::MidRiver, TacticalZoneId::BotPowerRune),
        (TacticalZoneId::BotPowerRune, TacticalZoneId::BotRiverRoshan),
        (
            TacticalZoneId::TopRiverRoshan,
            TacticalZoneId::RiverFloodedMid,
        ),
        (
            TacticalZoneId::BotRiverRoshan,
            TacticalZoneId::RiverFloodedBot,
        ),
    ];
    for (a, b) in pairs {
        zones[a.index()].edges.push(ZoneEdge {
            to: b,
            walk_distance: 2200.0,
            via_twin_gate: false,
            twin_gate_channel_sec: 0.0,
        });
        zones[b.index()].edges.push(ZoneEdge {
            to: a,
            walk_distance: 2200.0,
            via_twin_gate: false,
            twin_gate_channel_sec: 0.0,
        });
    }

    let camps = vec![
        NeutralCampAnchor {
            entity_name: "rad_tri_anc".to_string(),
            world_x: zones[TacticalZoneId::RadiantTriangle.index()].center_world[0],
            world_y: zones[TacticalZoneId::RadiantTriangle.index()].center_world[1],
            uv: zones[TacticalZoneId::RadiantTriangle.index()].center_uv,
            base_tier: CampTier::Ancient,
            origin: CampOrigin::Ancient,
            zone_id: TacticalZoneId::RadiantTriangle,
            base_expected_gold: 175.0,
            base_expected_xp: 280.0,
            avg_creep_count: 3.0,
            pull_second: 53,
        },
        NeutralCampAnchor {
            entity_name: "rad_safe_camp".to_string(),
            world_x: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[0],
            world_y: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[1],
            uv: zones[TacticalZoneId::RadiantSafeOuter.index()].center_uv,
            base_tier: CampTier::Large,
            origin: CampOrigin::RadiantHome,
            zone_id: TacticalZoneId::RadiantSafeOuter,
            base_expected_gold: 108.0,
            base_expected_xp: 165.0,
            avg_creep_count: 2.3,
            pull_second: 54,
        },
    ];
    zones[TacticalZoneId::RadiantTriangle.index()]
        .camp_indices
        .push(0);
    zones[TacticalZoneId::RadiantSafeOuter.index()]
        .camp_indices
        .push(1);

    let towers = vec![TowerAnchor {
        entity_name: "dota_goodguys_tower1_bot".to_string(),
        side: Side::Radiant,
        lane: 2,
        tier: 1,
        world_x: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[0],
        world_y: zones[TacticalZoneId::RadiantSafeOuter.index()].center_world[1],
        uv: zones[TacticalZoneId::RadiantSafeOuter.index()].center_uv,
        zone_id: TacticalZoneId::RadiantSafeOuter,
    }];
    zones[TacticalZoneId::RadiantSafeOuter.index()]
        .tower_names
        .push("dota_goodguys_tower1_bot".to_string());

    MapGeometry742a {
        patch: TARGET_DOTA_PATCH.to_string(),
        schema_version: crate::map_data::MAP_GEOMETRY_SCHEMA_VERSION,
        source_map_vpk_len: 0,
        source_map_vpk_mtime: 0,
        overview,
        towers,
        camps,
        objectives: Vec::new(),
        lane_splines: [Vec::new(), Vec::new(), Vec::new()],
        zones,
        hero_move_speeds: HashMap::from([(2, 315.0), (17, 285.0), (26, 290.0), (94, 275.0)]),
        grid_nav: None,
    }
}

fn empty_minimap_frame() -> MinimapFrameResult {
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
        camp_icon_probes: Vec::new(),
        zone_crowded_enemy_floor: [0; TacticalZoneId::COUNT],
    }
}

#[test]
fn embedded_742a_priors_load_and_validate_patch() {
    let priors = TacticalPriorsCatalog::load_embedded().expect("load 7.42a priors");
    assert_eq!(priors.patch, "7.42a");
    assert!(priors.key_items.len() >= 50);
    assert!(
        priors.heroes.len() >= 128,
        "all 128 Dota 2 7.42a heroes must have explicit tactical priors, found {}",
        priors.heroes.len()
    );
    let unique_ids: std::collections::HashSet<u32> =
        priors.heroes.iter().map(|h| h.hero_id).collect();
    assert_eq!(
        unique_ids.len(),
        priors.heroes.len(),
        "duplicate hero_id in tactical_priors_7.42a.json"
    );
    let valid_items: std::collections::HashSet<&str> =
        priors.key_items.iter().map(|k| k.slug.as_str()).collect();
    for h in &priors.heroes {
        assert!(
            (0.3..=1.6).contains(&h.base_catch_score),
            "out-of-range catch score for hero {}",
            h.hero_id
        );
        assert!(
            (0.3..=1.6).contains(&h.base_burst_score),
            "out-of-range burst score for hero {}",
            h.hero_id
        );
        assert!(
            (-1.0..=1.0).contains(&h.farm_vs_gank_bias),
            "out-of-range farm_vs_gank_bias for hero {}",
            h.hero_id
        );
        for slug in &h.signature_items {
            assert!(
                valid_items.contains(slug.as_str()),
                "unknown signature item '{}' on hero {}",
                slug,
                h.hero_id
            );
        }
    }
}

#[test]
fn confirmed_blink_raises_danger_and_self_bkb_mitigates_orchid_threat() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let mut item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (94, Position::Safe),        // Medusa
        (17, Position::Mid),         // Storm
        (2, Position::Off),          // Axe
        (26, Position::SoftSupport), // Lion
        (5, Position::HardSupport),  // CM
    ];
    for &(hid, pos) in &roster {
        let prof = priors.profile_for(hid, pos);
        item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
    }

    let mut engine_vuln = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
    let mut engine_bkb = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let hero_db = FallbackHeroNames;
    let mm = empty_minimap_frame();
    let clock = LiveMapClockState {
        clock_time: 900,
        daytime: true,
        ..Default::default()
    };

    // Storm visible in MidRiver with confirmed Orchid
    item_store.apply_inspection_snapshot(17, &["orchid".to_string()], 890);
    let mut tracked = HashMap::new();
    let mut storm = TrackedEnemyMotion::new(17);
    storm.visible_now = true;
    storm.last_seen_uv = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_uv);
    storm.last_seen_world = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_world);
    storm.last_seen_zone = Some(TacticalZoneId::MidRiver);
    storm.last_seen_clock = Some(900);
    tracked.insert(17, storm);

    let vulnerable_self = SelfLiveHeroState {
        alive: true,
        health_percent: 70,
        has_bkb: false,
        has_dispel: false,
        has_escape_item: false,
        ..Default::default()
    };
    let bkb_self = SelfLiveHeroState {
        alive: true,
        health_percent: 95,
        has_bkb: true,
        has_dispel: true,
        has_escape_item: true,
        ..Default::default()
    };

    let snap_vuln = engine_vuln.evaluate_tick(
        &geom,
        &clock,
        &vulnerable_self,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let snap_bkb = engine_bkb.evaluate_tick(
        &geom,
        &clock,
        &bkb_self,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    let d_vuln = snap_vuln.zones[TacticalZoneId::MidRiver.index()].danger_score;
    let d_bkb = snap_bkb.zones[TacticalZoneId::MidRiver.index()].danger_score;
    assert!(
        d_vuln > d_bkb + 0.08,
        "Self BKB+dispel should meaningfully reduce Orchid danger: vuln={d_vuln:.3} vs bkb={d_bkb:.3}"
    );
    // Verify temporal EMA smoothing interpolates smoothly across consecutive ticks
    let snap_bkb_after_vuln = engine_vuln.evaluate_tick(
        &geom,
        &clock,
        &bkb_self,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let d_smooth = snap_bkb_after_vuln.zones[TacticalZoneId::MidRiver.index()].danger_score;
    assert!(
        d_smooth < d_vuln && d_smooth > d_bkb,
        "EMA smoothing should interpolate smoothly between ticks: vuln={d_vuln:.3}, smooth={d_smooth:.3}, bkb={d_bkb:.3}"
    );
}

#[test]
fn hunt_mode_ranks_isolated_carry_above_grouped_enemies_and_triggers_smoke_alert() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let mut item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (94, Position::Safe),        // Medusa isolated in DireTriangle
        (17, Position::Mid),         // Storm missing 18s
        (2, Position::Off),          // Axe missing 18s
        (26, Position::SoftSupport), // Lion missing 18s
        (5, Position::HardSupport),  // CM dead
    ];
    for &(hid, pos) in &roster {
        let prof = priors.profile_for(hid, pos);
        item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
    }
    item_store.apply_inspection_snapshot(94, &["manta".to_string()], 1000);

    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let hero_db = FallbackHeroNames;
    let mm = empty_minimap_frame();
    let clock = LiveMapClockState {
        clock_time: 1020,
        daytime: true,
        ..Default::default()
    };
    let self_hero = SelfLiveHeroState {
        alive: true,
        health_percent: 100,
        ..Default::default()
    };

    let mut tracked = HashMap::new();
    // Medusa spotted alone in DireTriangle
    let mut medusa = TrackedEnemyMotion::new(94);
    medusa.visible_now = true;
    medusa.last_seen_uv = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_uv);
    medusa.last_seen_world = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
    medusa.last_seen_zone = Some(TacticalZoneId::DireTriangle);
    medusa.last_seen_clock = Some(1020);
    tracked.insert(94, medusa);

    // Storm + Axe + Lion all missing for 18s -> triggers Smoke alert!
    for hid in [17u32, 2, 26] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.visible_now = false;
        m.last_seen_uv = Some(geom.zones[TacticalZoneId::TopLaneMidpoint.index()].center_uv);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::TopLaneMidpoint.index()].center_world);
        m.last_seen_zone = Some(TacticalZoneId::TopLaneMidpoint);
        m.last_seen_clock = Some(1002);
        m.missing_secs = 18.0;
        tracked.insert(hid, m);
    }
    let mut cm = TrackedEnemyMotion::new(5);
    cm.alive = false;
    tracked.insert(5, cm);

    let snap = engine.evaluate_tick(
        &geom,
        &clock,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Hunt,
        true,
    );

    assert!(matches!(
        snap.smoke_risk,
        RiskLevel::Danger | RiskLevel::Critical
    ));
    assert!(!snap.global_alerts.is_empty());
    let top_hunt = snap.hunt_targets.first().expect("should have hunt target");
    assert_eq!(top_hunt.hero_id, 94);
    assert_eq!(top_hunt.primary_zone, TacticalZoneId::DireTriangle);
    assert!(top_hunt.defensive_items.iter().any(|s| s.contains("分身✓")));

    // Verify ReplayBenchEvaluator tracks pre-gank recall cleanly
    let mut bench = ReplayBenchEvaluator::new(1);
    let mut truth = SpectatorGroundTruth {
        is_spectator_payload: true,
        heroes: HashMap::new(),
    };
    let d_pos = geom.zones[TacticalZoneId::DireTriangle.index()].center_world;
    truth.heroes.insert(
        1,
        SpectatorHeroTruth {
            hero_id: 1,
            side: Some(Side::Radiant),
            xpos: d_pos[0],
            ypos: d_pos[1],
            alive: true,
            level: 14,
            item_slugs: vec![],
            ..Default::default()
        },
    );
    bench.record_frame(&snap, &engine, &truth, &geom);
    assert!(bench.metrics.total_zone_ticks > 0);
}

#[test]
fn intent3_gank_converges_on_exposed_ally_core_from_minimap() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (94, Position::Safe),
        (17, Position::Mid),
        (2, Position::Off),
        (26, Position::SoftSupport),
        (5, Position::HardSupport),
    ];
    let hero_db = FallbackHeroNames;
    let mut engine_exposed = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
    let mut engine_calm = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);

    // Local player is safe in RadiantBase; an allied Pos 1 core is isolated in BotLaneMidpoint!
    let self_hero = SelfLiveHeroState {
        hero_id: Some(10),
        alive: true,
        has_pos: true,
        xpos: geom.zones[TacticalZoneId::RadiantBase.index()].center_world[0],
        ypos: geom.zones[TacticalZoneId::RadiantBase.index()].center_world[1],
        health_percent: 100,
        ..Default::default()
    };
    let mut mm_exposed = empty_minimap_frame();
    mm_exposed.ally_core_positions.push((
        1,
        geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world,
    ));
    let mm_calm = empty_minimap_frame();

    // Storm + Axe + Lion last seen in DireOffLane (1 hop from BotLaneMidpoint), then fogged 14s
    let mut tracked_vis = HashMap::new();
    for hid in [17u32, 2, 26] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::DireOffLane);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::DireOffLane.index()].center_world);
        m.last_seen_clock = Some(900);
        tracked_vis.insert(hid, m);
    }
    let c0 = LiveMapClockState {
        clock_time: 900,
        daytime: true,
        ..Default::default()
    };
    engine_exposed.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm_exposed,
        &tracked_vis,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    engine_calm.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm_calm,
        &tracked_vis,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    let mut tracked_fog = tracked_vis;
    let mut last_snap_exp = None;
    let mut last_snap_calm = None;
    for step in 1..=14 {
        for m in tracked_fog.values_mut() {
            m.visible_now = false;
            m.missing_secs = step as f32;
        }
        let c = LiveMapClockState {
            clock_time: 900 + step,
            daytime: true,
            ..Default::default()
        };
        last_snap_exp = Some(engine_exposed.evaluate_tick(
            &geom,
            &c,
            &self_hero,
            &mm_exposed,
            &tracked_fog,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        ));
        last_snap_calm = Some(engine_calm.evaluate_tick(
            &geom,
            &c,
            &self_hero,
            &mm_calm,
            &tracked_fog,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        ));
    }

    let bot_danger_exp = last_snap_exp
        .unwrap()
        .zones
        .iter()
        .find(|z| z.zone_id == TacticalZoneId::BotLaneMidpoint)
        .unwrap()
        .danger_score;
    let bot_danger_calm = last_snap_calm
        .unwrap()
        .zones
        .iter()
        .find(|z| z.zone_id == TacticalZoneId::BotLaneMidpoint)
        .unwrap()
        .danger_score;
    let gank_exp = engine_exposed.enemy_intent_shares(17).unwrap()[INTENT_GANK];
    let gank_calm = engine_calm.enemy_intent_shares(17).unwrap()[INTENT_GANK];
    assert!(
        bot_danger_exp > bot_danger_calm + 0.03 && gank_exp > gank_calm + 0.04,
        "exposed ally core on minimap should increase Gank intent & target-zone danger: danger={bot_danger_exp:.3} vs {bot_danger_calm:.3}, gank={gank_exp:.3} vs {gank_calm:.3}"
    );
}

#[test]
fn calibrated_gbdt_negative_vision_suppresses_warded_zone_presence() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(17, Position::Mid)];
    let hero_db = FallbackHeroNames;
    let mut engine_dark = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
    let mut engine_warded = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let self_hero = SelfLiveHeroState::default();

    let mm_dark = empty_minimap_frame();
    let mut mm_warded = empty_minimap_frame();
    let mid_c = geom.zones[TacticalZoneId::MidRiver.index()].center_world;
    mm_warded
        .vision_grid
        .mark_world_circle(&geom.overview, mid_c[0], mid_c[1], 2400.0);

    let mut tracked = HashMap::new();
    let mut storm = TrackedEnemyMotion::new(17);
    storm.visible_now = true;
    storm.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
    storm.last_seen_world = Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_world);
    storm.last_seen_clock = Some(700);
    tracked.insert(17, storm);

    let c0 = LiveMapClockState {
        clock_time: 700,
        daytime: true,
        ..Default::default()
    };
    engine_dark.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm_dark,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    engine_warded.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm_warded,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    let m = tracked.get_mut(&17).unwrap();
    m.visible_now = false;
    m.missing_secs = 12.0;
    let c1 = LiveMapClockState {
        clock_time: 712,
        daytime: true,
        ..Default::default()
    };
    engine_dark.evaluate_tick(
        &geom,
        &c1,
        &self_hero,
        &mm_dark,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    engine_warded.evaluate_tick(
        &geom,
        &c1,
        &self_hero,
        &mm_warded,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    let p_dark = engine_dark.enemy_zone_probs(17).unwrap()[TacticalZoneId::MidRiver.index()];
    let p_warded = engine_warded.enemy_zone_probs(17).unwrap()[TacticalZoneId::MidRiver.index()];
    assert!(
        p_warded < p_dark * 0.70,
        "ally negative vision in MidRiver must substantially reduce predicted presence: warded={p_warded:.3} vs dark={p_dark:.3}"
    );
}

#[test]
fn intent3_shadow_support_tracks_visible_enemy_core_and_raises_counter_gank_risk() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (94, Position::Safe),        // Medusa pushing RadiantSafeOuter visibly
        (26, Position::SoftSupport), // Lion disappeared 1 hop behind in BotLaneMidpoint
        (5, Position::HardSupport),  // CM also disappeared nearby in BotLaneMidpoint
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();
    let self_hero = SelfLiveHeroState {
        alive: true,
        has_pos: true,
        xpos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[0],
        ypos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[1],
        health_percent: 100,
        ..Default::default()
    };

    let mut tracked = HashMap::new();
    let mut medusa = TrackedEnemyMotion::new(94);
    medusa.visible_now = true;
    medusa.last_seen_zone = Some(TacticalZoneId::RadiantSafeOuter);
    medusa.last_seen_world =
        Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);
    medusa.last_seen_clock = Some(1000);
    tracked.insert(94, medusa);

    for hid in [26u32, 5] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::BotLaneMidpoint);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world);
        m.last_seen_clock = Some(1000);
        tracked.insert(hid, m);
    }
    let c0 = LiveMapClockState {
        clock_time: 1000,
        daytime: true,
        ..Default::default()
    };
    engine.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Hunt,
        true,
    );

    let mut last_snap = None;
    for step in 1..=14 {
        for hid in [26u32, 5] {
            let m = tracked.get_mut(&hid).unwrap();
            m.visible_now = false;
            m.missing_secs = step as f32;
        }
        tracked.get_mut(&94).unwrap().last_seen_clock = Some(1000 + step);
        let c = LiveMapClockState {
            clock_time: 1000 + step,
            daytime: true,
            ..Default::default()
        };
        last_snap = Some(engine.evaluate_tick(
            &geom,
            &c,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        ));
    }
    let lion_shadow = engine.enemy_intent_shares(26).unwrap()[INTENT_SHADOW];
    let probs_26 = engine.enemy_zone_probs(26).unwrap();
    let lion_local = probs_26[TacticalZoneId::BotLaneMidpoint.index()]
        + probs_26[TacticalZoneId::RadiantSafeOuter.index()]
        + probs_26[TacticalZoneId::RiverFloodedBot.index()]
        + probs_26[TacticalZoneId::DireOffLane.index()];
    assert!(
        lion_shadow >= 0.45 && lion_local >= 0.65,
        "missing support behind visible pushing carry should hold high Shadow intent: shadow={lion_shadow:.3}, local={lion_local:.3}"
    );
    let snap = last_snap.unwrap();
    let med_rec = snap
        .hunt_targets
        .iter()
        .find(|r| r.hero_id == 94)
        .expect("medusa hunt rec");
    assert!(
        matches!(
            med_rec.counter_gank_risk,
            RiskLevel::Danger | RiskLevel::Critical
        ),
        "shadowing supports behind pushing carry should raise counter-gank risk: {:?}",
        med_rec.counter_gank_risk
    );
}

#[test]
fn reachability_cone_blocks_impossible_cross_map_leak_for_dire_top_lich() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (31, Position::HardSupport), // Lich (normal ms, no global TP)
        (94, Position::Safe),
        (17, Position::Mid),
        (2, Position::Off),
        (26, Position::SoftSupport),
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[0],
        ypos: geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world[1],
        health_percent: 60,
        ..Default::default()
    };

    // Light up Dire top (`DireSafeOuter` & `DireBase`) while leaving RadiantMainJungle dark
    let mut mm = empty_minimap_frame();
    for gy in 0..10 {
        for gx in 12..32 {
            mm.vision_grid.visible[gy * 32 + gx] = true;
        }
    }
    // Dire outer towers destroyed (mid-late game near Dire high ground)
    let mut tracked = HashMap::new();
    let mut lich = TrackedEnemyMotion::new(31);
    lich.visible_now = true;
    lich.last_seen_zone = Some(TacticalZoneId::DireSafeOuter);
    // Near Dire top high ground (east side of DireSafeOuter)
    lich.last_seen_world = Some([2200.0, 5000.0]);
    lich.last_seen_uv = Some(geom.overview.world_to_uv(2200.0, 5000.0));
    lich.last_seen_clock = Some(1500);
    tracked.insert(31, lich);

    // Keep other 4 enemies dead so ONLY Lich is active
    for hid in [94u32, 17, 2, 26] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = false;
        tracked.insert(hid, m);
    }

    let c0 = LiveMapClockState {
        clock_time: 1500,
        daytime: true,
        ..Default::default()
    };
    engine.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    // Even while visible at DireSafeOuter, Twin Gate must NEVER smear Lich onto RadiantSafeOuter!
    let p_rad_safe_vis =
        engine.enemy_zone_probs(31).unwrap()[TacticalZoneId::RadiantSafeOuter.index()];
    assert_eq!(
        p_rad_safe_vis, 0.0,
        "visible Lich at Dire top must have 0.0 mass at RadiantSafeOuter"
    );

    // Lich vanishes for 1..10 seconds near Dire top high ground
    for step in 1..=10 {
        let m = tracked.get_mut(&31).unwrap();
        m.visible_now = false;
        m.missing_secs = step as f32;
        let c = LiveMapClockState {
            clock_time: 1500 + step,
            daytime: true,
            ..Default::default()
        };
        let snap = engine.evaluate_tick(
            &geom,
            &c,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let probs = engine.enemy_zone_probs(31).unwrap();
        assert_eq!(
            probs[TacticalZoneId::RadiantMainJungle.index()],
            0.0,
            "at missing={step}s Lich from Dire top high ground cannot physically reach RadiantMainJungle"
        );
        assert_eq!(
            probs[TacticalZoneId::RadiantSafeOuter.index()],
            0.0,
            "at missing={step}s Lich from Dire top high ground cannot physically reach RadiantSafeOuter via Twin Gate"
        );
        assert_ne!(
            snap.zones[TacticalZoneId::RadiantMainJungle.index()].top_threat_hero,
            Some(31),
            "RadiantMainJungle danger label must never blame unreachable Lich at {step}s"
        );
    }
}

#[test]
fn spectator_full_vision_preserves_local_belief_without_dark_corner_collapse() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(31, Position::HardSupport)];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let self_hero = SelfLiveHeroState::default();

    // Simulate Spectator "Both Teams" full-map vision (almost every cell lit except bottom corner)
    let mut mm = empty_minimap_frame();
    for idx in 0..mm.vision_grid.visible.len() {
        mm.vision_grid.visible[idx] = true;
    }
    for gy in 24..32 {
        for gx in 0..10 {
            mm.vision_grid.visible[gy * 32 + gx] = false;
        }
    }

    let mut tracked = HashMap::new();
    let mut lich = TrackedEnemyMotion::new(31);
    lich.visible_now = true;
    lich.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
    lich.last_seen_world = Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_world);
    lich.last_seen_clock = Some(800);
    tracked.insert(31, lich);

    let c0 = LiveMapClockState {
        clock_time: 800,
        daytime: true,
        ..Default::default()
    };
    engine.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    for step in 1..=6 {
        let m = tracked.get_mut(&31).unwrap();
        m.visible_now = false;
        m.missing_secs = step as f32;
        let c = LiveMapClockState {
            clock_time: 800 + step,
            daytime: true,
            ..Default::default()
        };
        engine.evaluate_tick(
            &geom,
            &c,
            &self_hero,
            &mm,
            &tracked,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
    }
    let probs = engine.enemy_zone_probs(31).unwrap();
    let local_dire = probs[TacticalZoneId::DireMainJungle.index()]
        + probs[TacticalZoneId::DireMainFront.index()]
        + probs[TacticalZoneId::DireSafeBack.index()]
        + probs[TacticalZoneId::DireSafeOuter.index()]
        + probs[TacticalZoneId::DireMidLane.index()]
        + probs[TacticalZoneId::DireBase.index()]
        + probs[TacticalZoneId::TopPowerRune.index()]
        + probs[TacticalZoneId::TopLaneMidpoint.index()]
        + probs[TacticalZoneId::MidRiver.index()];
    assert!(
        local_dire > 0.85,
        "full-map spectator vision must not collapse probability into a dark distant corner: local_dire={local_dire:.3}"
    );
}

#[test]
fn minimap_arrow_heading_steers_fog_diffusion_without_displacement_velocity() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(31, Position::HardSupport)];
    let hero_db = FallbackHeroNames;
    let mut engine_west = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
    let mut engine_south = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();
    let self_hero = SelfLiveHeroState::default();

    // Start in DireMainJungle with ZERO displacement velocity (brief 1-frame ward flash!),
    // differing ONLY in the minimap arrow facing direction:
    // - West/NW toward DireMainFront vs South toward DireMidLane (both 1-hop neighbors).
    let origin = geom.zones[TacticalZoneId::DireMainJungle.index()].center_world;
    let to_front = geom.zones[TacticalZoneId::DireMainFront.index()].center_world;
    let to_mid = geom.zones[TacticalZoneId::DireMidLane.index()].center_world;
    let norm2 = |a: [f32; 2], b: [f32; 2]| {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let d = (dx * dx + dy * dy).sqrt().max(1.0);
        [dx / d, dy / d]
    };

    let make_track = |heading: [f32; 2]| {
        let mut m = TrackedEnemyMotion::new(31);
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
        m.last_seen_world = Some(origin);
        m.last_seen_clock = Some(700);
        m.velocity_world_per_sec = [0.0, 0.0];
        m.last_facing_world = Some(heading);
        m.last_facing_confidence = 0.88;
        let mut map = HashMap::new();
        map.insert(31, m);
        map
    };

    let mut t_west = make_track(norm2(origin, to_front));
    let mut t_south = make_track(norm2(origin, to_mid));
    let c0 = LiveMapClockState {
        clock_time: 700,
        daytime: true,
        ..Default::default()
    };
    engine_west.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm,
        &t_west,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    engine_south.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm,
        &t_south,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    for step in 1..=8 {
        for t in [&mut t_west, &mut t_south] {
            let m = t.get_mut(&31).unwrap();
            m.visible_now = false;
            m.missing_secs = step as f32;
        }
        let c = LiveMapClockState {
            clock_time: 700 + step,
            daytime: true,
            ..Default::default()
        };
        engine_west.evaluate_tick(
            &geom,
            &c,
            &self_hero,
            &mm,
            &t_west,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        engine_south.evaluate_tick(
            &geom,
            &c,
            &self_hero,
            &mm,
            &t_south,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
    }

    let pw = engine_west.enemy_zone_probs(31).unwrap();
    let ps = engine_south.enemy_zone_probs(31).unwrap();
    assert!(
        pw[TacticalZoneId::DireMainFront.index()]
            > ps[TacticalZoneId::DireMainFront.index()] + 0.03
            && pw[TacticalZoneId::DireMainFront.index()]
                > ps[TacticalZoneId::DireMainFront.index()] * 1.5,
        "arrow pointing to DireMainFront should steer mass there (>1.5x and +0.03): {:.3} vs {:.3}",
        pw[TacticalZoneId::DireMainFront.index()],
        ps[TacticalZoneId::DireMainFront.index()]
    );
    assert!(
        ps[TacticalZoneId::DireMidLane.index()] > pw[TacticalZoneId::DireMidLane.index()] + 0.03,
        "arrow pointing to DireMidLane should steer mass there: {:.3} vs {:.3}",
        ps[TacticalZoneId::DireMidLane.index()],
        pw[TacticalZoneId::DireMidLane.index()]
    );
}

#[test]
fn all_five_enemies_bot_keeps_top_triangle_safe_and_never_marks_it_danger() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    // Include a global hero (Spirit Breaker = 71) + 4 other enemies ALL visibly on Bot Lane!
    let roster = vec![
        (18, Position::Safe),        // Sven
        (17, Position::Mid),         // Storm
        (71, Position::Off),         // Spirit Breaker (GlobalCharge)
        (26, Position::SoftSupport), // Lion
        (31, Position::HardSupport), // Lich
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame(); // Top Triangle is completely dark & unwarded!
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[0],
        ypos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[1],
        health_percent: 100,
        ..Default::default()
    };

    let mut tracked = HashMap::new();
    for &(hid, _) in &roster {
        let mut m = TrackedEnemyMotion::new(hid);
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::BotLaneMidpoint);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world);
        m.last_seen_uv = Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_uv);
        m.last_seen_clock = Some(1200);
        tracked.insert(hid, m);
    }

    let clock = LiveMapClockState {
        clock_time: 1200,
        daytime: true,
        ..Default::default()
    };
    let snap = engine.evaluate_tick(
        &geom,
        &clock,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let top_tri = &snap.zones[TacticalZoneId::RadiantTriangle.index()];
    assert_eq!(
        top_tri.risk_level,
        RiskLevel::Safe,
        "Radiant Top Triangle must be Safe when all 5 enemies are on Bot Lane: danger={:.3}",
        top_tri.danger_score
    );
    assert!(
        !snap
            .top_danger_zones
            .contains(&TacticalZoneId::RadiantTriangle),
        "Radiant Top Triangle must NEVER be in top_danger_zones when all 5 enemies are Bot: {:?}",
        snap.top_danger_zones
    );
    assert!(
        snap.top_danger_zones
            .contains(&TacticalZoneId::BotLaneMidpoint),
        "BotLaneMidpoint where all 5 enemies are fighting must be a danger zone: {:?}",
        snap.top_danger_zones
    );
}

#[test]
fn stacked_bot_teamfight_cluster_suppresses_false_smoke_and_unseen_triangle_danger() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (18, Position::Safe),
        (17, Position::Mid),
        (2, Position::Off),
        (26, Position::SoftSupport),
        (31, Position::HardSupport),
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[0],
        ypos: geom.zones[TacticalZoneId::RadiantTriangle.index()].center_world[1],
        health_percent: 100,
        ..Default::default()
    };

    // Only 2 enemy faces recognized on Bot Lane (3 teammates overlapped underneath),
    // while `zone_crowded_enemy_floor` reports >=4 enemies stacked at BotLaneMidpoint!
    let mut mm = empty_minimap_frame();
    mm.zone_crowded_enemy_floor[TacticalZoneId::BotLaneMidpoint.index()] = 4;

    let mut tracked = HashMap::new();
    for hid in [18u32, 17] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::BotLaneMidpoint);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::BotLaneMidpoint.index()].center_world);
        m.last_seen_clock = Some(1000);
        tracked.insert(hid, m);
    }
    // Remaining 3 heroes are occluded (never seen yet or stale missing 20s)
    let mut m_unseen = TrackedEnemyMotion::new(2);
    m_unseen.visible_now = false;
    tracked.insert(2, m_unseen);
    for hid in [26u32, 31] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.visible_now = false;
        m.last_seen_zone = Some(TacticalZoneId::DireTriangle);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
        m.last_seen_clock = Some(980);
        m.missing_secs = 20.0;
        tracked.insert(hid, m);
    }

    let clock = LiveMapClockState {
        clock_time: 1000,
        daytime: true,
        ..Default::default()
    };
    let snap = engine.evaluate_tick(
        &geom,
        &clock,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert_eq!(
        snap.smoke_risk,
        RiskLevel::Safe,
        "4-man crowded Bot fight must suppress bogus 3-missing smoke alert"
    );
    assert!(
        !snap
            .top_danger_zones
            .contains(&TacticalZoneId::RadiantTriangle),
        "Top Triangle must NEVER be marked danger during a crowded Bot fight: {:?}",
        snap.top_danger_zones
    );
}

#[test]
fn hunt_mode_primary_zone_hysteresis_prevents_one_second_ping_pong() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(18, Position::Safe)]; // Sven
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: 0.0,
        ypos: 0.0,
        health_percent: 100,
        ..Default::default()
    };

    let mut tracked = HashMap::new();
    let mut sven = TrackedEnemyMotion::new(18);
    sven.visible_now = false;
    sven.last_seen_zone = Some(TacticalZoneId::RadiantSafeOuter);
    sven.last_seen_world = Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);
    sven.last_seen_clock = Some(900);
    sven.missing_secs = 8.0;
    tracked.insert(18, sven);

    let enemy_tower_in_zone = [false; TacticalZoneId::COUNT];
    // Tick 1: Sven slightly higher in bottom-right (`RadiantSafeOuter` 42% vs top-left `DireSafeOuter` 40%)
    engine.enemies[0].zone_probs = [0.0; TacticalZoneId::COUNT];
    engine.enemies[0].zone_probs[TacticalZoneId::RadiantSafeOuter.index()] = 0.42;
    engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.40;
    let r1 = engine.score_hunt_targets(
        &geom,
        &enemy_tower_in_zone,
        &self_hero,
        &tracked,
        &item_store,
        &hero_db,
    );
    assert_eq!(r1[0].primary_zone, TacticalZoneId::RadiantSafeOuter);

    // Tick 2: Small 3% fluctuation (`DireSafeOuter` 42% vs `RadiantSafeOuter` 39%) -> MUST hold!
    engine.enemies[0].zone_probs[TacticalZoneId::RadiantSafeOuter.index()] = 0.39;
    engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.42;
    let r2 = engine.score_hunt_targets(
        &geom,
        &enemy_tower_in_zone,
        &self_hero,
        &tracked,
        &item_store,
        &hero_db,
    );
    assert_eq!(
        r2[0].primary_zone,
        TacticalZoneId::RadiantSafeOuter,
        "small probability fluctuation must not ping-pong Hunt reticle across map"
    );

    // Tick 3: Clear lead (> +12% margin: `DireSafeOuter` 52% vs `RadiantSafeOuter` 32%) -> switches cleanly!
    engine.enemies[0].zone_probs[TacticalZoneId::RadiantSafeOuter.index()] = 0.32;
    engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.52;
    let r3 = engine.score_hunt_targets(
        &geom,
        &enemy_tower_in_zone,
        &self_hero,
        &tracked,
        &item_store,
        &hero_db,
    );
    assert_eq!(r3[0].primary_zone, TacticalZoneId::DireSafeOuter);
}

#[test]
fn visible_hunt_target_omits_percentage_and_recent_fog_stays_near_last_seen_uv() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(18, Position::Safe)]; // Sven
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: 0.0,
        ypos: 0.0,
        health_percent: 100,
        ..Default::default()
    };

    // Sven visible on edge of DireTriangle (offset from zone center_uv!)
    let center_uv = geom.zones[TacticalZoneId::DireTriangle.index()].center_uv;
    let edge_uv = [
        (center_uv[0] + 0.06).min(0.95),
        (center_uv[1] - 0.06).max(0.05),
    ];
    let edge_world = geom.overview.uv_to_world(edge_uv[0], edge_uv[1]);

    let mut tracked = HashMap::new();
    let mut sven = TrackedEnemyMotion::new(18);
    sven.visible_now = true;
    sven.last_seen_zone = Some(TacticalZoneId::DireTriangle);
    sven.last_seen_world = Some(edge_world);
    sven.last_seen_uv = Some(edge_uv);
    sven.last_seen_clock = Some(900);
    tracked.insert(18, sven);

    let c0 = LiveMapClockState {
        clock_time: 900,
        daytime: true,
        ..Default::default()
    };
    let snap_vis = engine.evaluate_tick(
        &geom,
        &c0,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Hunt,
        true,
    );
    assert!(snap_vis.hunt_targets[0].visible_now);
    assert!(
        snap_vis.summary_line.contains("视野内") && !snap_vis.summary_line.contains('%'),
        "visible Hunt target must NOT show bogus XX% prediction: {}",
        snap_vis.summary_line
    );

    // Brief 2s fog flicker: primary_uv MUST stay anchored near edge_uv (not snap 40px to center_uv)
    let m = tracked.get_mut(&18).unwrap();
    m.visible_now = false;
    m.missing_secs = 2.0;
    let c1 = LiveMapClockState {
        clock_time: 902,
        daytime: true,
        ..Default::default()
    };
    let snap_fog = engine.evaluate_tick(
        &geom,
        &c1,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Hunt,
        true,
    );
    let fog_uv = snap_fog.hunt_targets[0].primary_uv;
    let d_edge = ((fog_uv[0] - edge_uv[0]).powi(2) + (fog_uv[1] - edge_uv[1]).powi(2)).sqrt();
    let d_center = ((fog_uv[0] - center_uv[0]).powi(2) + (fog_uv[1] - center_uv[1]).powi(2)).sqrt();
    assert!(
        d_edge < d_center,
        "recently vanished target must stay near last_seen_uv rather than snapping to center_uv: d_edge={d_edge:.4} vs d_center={d_center:.4}"
    );
}

#[test]
fn diffuse_low_confidence_fog_hero_does_not_spawn_bouncing_hunt_reticle() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(18, Position::Safe)];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let self_hero = SelfLiveHeroState::default();

    let mut tracked = HashMap::new();
    let mut sven = TrackedEnemyMotion::new(18);
    sven.visible_now = false;
    sven.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
    sven.last_seen_clock = Some(900);
    sven.missing_secs = 14.0;
    tracked.insert(18, sven);

    // Spread belief thinly across 3 zones (~34% / 33% / 33%) -> too diffuse for a Hunt circle!
    engine.enemies[0].zone_probs = [0.0; TacticalZoneId::COUNT];
    engine.enemies[0].zone_probs[TacticalZoneId::DireMainJungle.index()] = 0.34;
    engine.enemies[0].zone_probs[TacticalZoneId::DireSafeOuter.index()] = 0.33;
    engine.enemies[0].zone_probs[TacticalZoneId::MidRiver.index()] = 0.33;

    let recs = engine.score_hunt_targets(
        &geom,
        &[false; TacticalZoneId::COUNT],
        &self_hero,
        &tracked,
        &item_store,
        &hero_db,
    );
    assert!(
        recs.is_empty(),
        "diffuse <=34% fog belief must not spawn a bouncing Hunt reticle: {:?}",
        recs
    );
}

#[test]
fn smoke_invalidates_observer_ward_safety_and_triggers_evacuation_safe_zones() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let roster = vec![
        (18, Position::Safe),
        (17, Position::Mid),
        (2, Position::Off),
        (26, Position::SoftSupport),
        (31, Position::HardSupport),
    ];
    let hero_db = FallbackHeroNames;

    // Place self in RadiantMainJungle with an Observer Ward lighting the entire zone,
    // NO standing tower, and NO allied backup nearby.
    let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: r_main[0],
        ypos: r_main[1],
        health_percent: 65,
        tp_ready: true,
        ..Default::default()
    };
    let mut mm = empty_minimap_frame();
    mm.vision_grid
        .mark_world_circle(&geom.overview, r_main[0], r_main[1], 2400.0);

    // 4 enemies missing for 15s (triggers Critical smoke risk after 7:00)
    let mut tracked_smoke = HashMap::new();
    for (i, &(hid, _)) in roster.iter().enumerate() {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        if i == 0 {
            m.visible_now = true;
            m.last_seen_zone = Some(TacticalZoneId::DireSafeOuter);
            m.last_seen_world =
                Some(geom.zones[TacticalZoneId::DireSafeOuter.index()].center_world);
            m.last_seen_clock = Some(900);
        } else {
            m.visible_now = false;
            m.last_seen_zone = Some(TacticalZoneId::MidRiver);
            m.last_seen_world = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_world);
            m.last_seen_clock = Some(885);
            m.missing_secs = 15.0;
        }
        tracked_smoke.insert(hid, m);
    }
    let clock = LiveMapClockState {
        clock_time: 900,
        daytime: true,
        ..Default::default()
    };

    let item_store = EnemyItemStore::new(&priors.key_items);
    let mut eng_smoke = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
    let snap_smoke = eng_smoke.evaluate_tick(
        &geom,
        &clock,
        &self_hero,
        &mm,
        &tracked_smoke,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert_eq!(snap_smoke.smoke_risk, RiskLevel::Critical);
    let r_main_z = &snap_smoke.zones[TacticalZoneId::RadiantMainJungle.index()];
    assert!(
        r_main_z.has_ally_vision,
        "warded zone should still report has_ally_vision"
    );
    assert_eq!(
        r_main_z.barrier_vision, 0.0,
        "Critical smoke must zero out observer-ward entry barrier"
    );
    assert!(
        snap_smoke.evacuating,
        "unprotected carry outside base under Critical smoke must trigger evacuation: self_d={:.3}",
        snap_smoke.self_danger_score
    );
    assert!(
        !snap_smoke.evacuation_safe_zones.is_empty(),
        "evacuation mode must provide reachable safe pockets"
    );
}

#[test]
fn fog_ambush_near_self_is_not_crowded_out_by_distant_visible_enemies() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (18, Position::Safe),        // visible far away on DireSafeOuter
        (31, Position::HardSupport), // visible far away on TopLaneMidpoint
        (2, Position::Off),          // missing in fog near RadiantMainJungle
        (17, Position::Mid),         // missing in fog near RadiantMainJungle
        (26, Position::SoftSupport), // missing in fog near RadiantMainJungle
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();

    // Local player farming RadiantMainJungle
    let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: r_main[0],
        ypos: r_main[1],
        health_percent: 80,
        ..Default::default()
    };

    let mut tracked = HashMap::new();
    for &(hid, vis_z_opt) in &[
        (18u32, Some(TacticalZoneId::DireSafeOuter)),
        (31, Some(TacticalZoneId::TopLaneMidpoint)),
        (2, None),
        (17, None),
        (26, None),
    ] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        if let Some(vz) = vis_z_opt {
            m.visible_now = true;
            m.last_seen_zone = Some(vz);
            m.last_seen_world = Some(geom.zones[vz.index()].center_world);
            m.last_seen_clock = Some(1100);
        } else {
            m.visible_now = false;
            m.last_seen_zone = Some(TacticalZoneId::RadiantMainJungle);
            m.last_seen_world = Some(r_main);
            m.last_seen_clock = Some(1089);
            m.missing_secs = 11.0;
        }
        tracked.insert(hid, m);
    }

    let clock = LiveMapClockState {
        clock_time: 1100,
        daytime: true,
        ..Default::default()
    };
    let snap = engine.evaluate_tick(
        &geom,
        &clock,
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert!(
        snap.top_danger_zones
            .contains(&TacticalZoneId::RadiantMainJungle),
        "fog ambush near local player must NOT be crowded out by distant visible enemies: {:?}",
        snap.top_danger_zones
    );
    let z_state = &snap.zones[TacticalZoneId::RadiantMainJungle.index()];
    assert!(
        matches!(
            z_state.threat_source,
            ZoneThreatSource::FogAmbush | ZoneThreatSource::SmokeFog
        ),
        "expected FogAmbush/SmokeFog threat_source, got {:?}",
        z_state.threat_source
    );
}

#[test]
fn ally_backup_reduces_zone_danger_and_records_backup_count() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(2, Position::Off), (26, Position::SoftSupport)];
    let hero_db = FallbackHeroNames;

    let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: r_main[0],
        ypos: r_main[1],
        health_percent: 90,
        ..Default::default()
    };
    let mut tracked = HashMap::new();
    for &(hid, _) in &roster {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        m.visible_now = false;
        m.last_seen_zone = Some(TacticalZoneId::MidRiver);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::MidRiver.index()].center_world);
        m.last_seen_clock = Some(900);
        m.missing_secs = 8.0;
        tracked.insert(hid, m);
    }
    let clock = LiveMapClockState {
        clock_time: 908,
        daytime: true,
        ..Default::default()
    };

    let mm_alone = empty_minimap_frame();
    let mut mm_backed = empty_minimap_frame();
    // 2 distinct allied cores standing near RadiantMainJungle
    mm_backed
        .ally_core_positions
        .push((10, [r_main[0] + 800.0, r_main[1] + 200.0]));
    mm_backed
        .ally_core_positions
        .push((11, [r_main[0] - 750.0, r_main[1] - 300.0]));

    let mut eng_alone = TacticalEngine::new(Side::Radiant, &roster, &geom, priors.clone());
    let mut eng_backed = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let snap_alone = eng_alone.evaluate_tick(
        &geom,
        &clock,
        &self_hero,
        &mm_alone,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let snap_backed = eng_backed.evaluate_tick(
        &geom,
        &clock,
        &self_hero,
        &mm_backed,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let z_alone = &snap_alone.zones[TacticalZoneId::RadiantMainJungle.index()];
    let z_backed = &snap_backed.zones[TacticalZoneId::RadiantMainJungle.index()];
    assert_eq!(z_backed.ally_backup_count, 2);
    assert!(
        z_backed.danger_score < z_alone.danger_score,
        "ally backup should reduce pickoff danger: backed={:.3} vs alone={:.3}",
        z_backed.danger_score,
        z_alone.danger_score
    );
}

#[test]
fn dynamic_anchor_uv_shifts_toward_sighting_and_builds_risk_field_32() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (2, Position::Off),
        (17, Position::Mid),
        (26, Position::SoftSupport),
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();

    let mid_c = geom.zones[TacticalZoneId::MidRiver.index()].center_world;
    let off_pt = [mid_c[0] + 1100.0, mid_c[1] + 900.0];
    let off_uv = geom.overview.world_to_uv(off_pt[0], off_pt[1]);
    let center_uv = geom.zones[TacticalZoneId::MidRiver.index()].center_uv;

    let mut tracked = HashMap::new();
    for &(hid, _) in &roster {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::MidRiver);
        m.last_seen_world = Some(off_pt);
        m.last_seen_uv = Some(off_uv);
        m.last_seen_clock = Some(1000);
        tracked.insert(hid, m);
    }
    let clock = LiveMapClockState {
        clock_time: 1000,
        daytime: true,
        ..Default::default()
    };
    let snap = engine.evaluate_tick(
        &geom,
        &clock,
        &SelfLiveHeroState::default(),
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let mid_z = &snap.zones[TacticalZoneId::MidRiver.index()];
    let anchor = mid_z
        .anchor_uv
        .expect("active danger zone must emit dynamic anchor_uv");
    let d_off = ((anchor[0] - off_uv[0]).powi(2) + (anchor[1] - off_uv[1]).powi(2)).sqrt();
    let d_center = ((anchor[0] - center_uv[0]).powi(2) + (anchor[1] - center_uv[1]).powi(2)).sqrt();
    assert!(
        d_off < d_center,
        "dynamic anchor_uv must shift toward actual sighting: d_off={d_off:.4} vs d_center={d_center:.4}"
    );
    assert_eq!(
        snap.risk_field_32.len(),
        32 * 32,
        "active danger frame must emit 32x32 continuous risk field"
    );
    assert!(
        snap.risk_field_32.iter().any(|&q| q >= 120),
        "risk_field_32 must contain elevated cells around the threat anchor"
    );
    // Radiant base cell must stay carved to 0
    let rb_uv = geom.zones[TacticalZoneId::RadiantBase.index()].center_uv;
    let gx = ((rb_uv[0] * 32.0) as usize).min(31);
    let gy = ((rb_uv[1] * 32.0) as usize).min(31);
    assert_eq!(
        snap.risk_field_32[gy * 32 + gx],
        0,
        "Radiant base core must never be painted by threat risk field"
    );
}

#[test]
fn hunt_mode_populates_counter_gank_zones_for_shadowed_target() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (18, Position::Safe),        // target visible in DireTriangle
        (26, Position::SoftSupport), // backup lurking in DireMainJungle
        (31, Position::HardSupport), // backup lurking in DireMainJungle
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();

    let mut tracked = HashMap::new();
    let mut sven = TrackedEnemyMotion::new(18);
    sven.alive = true;
    sven.visible_now = true;
    sven.last_seen_zone = Some(TacticalZoneId::DireTriangle);
    sven.last_seen_world = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
    sven.last_seen_uv = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_uv);
    sven.last_seen_clock = Some(1000);
    tracked.insert(18, sven);

    for hid in [26u32, 31] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::BotPowerRune);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::BotPowerRune.index()].center_world);
        m.last_seen_uv = Some(geom.zones[TacticalZoneId::BotPowerRune.index()].center_uv);
        m.last_seen_clock = Some(1000);
        tracked.insert(hid, m);
    }

    let clock = LiveMapClockState {
        clock_time: 1000,
        daytime: true,
        ..Default::default()
    };
    let snap = engine.evaluate_tick(
        &geom,
        &clock,
        &SelfLiveHeroState {
            hero_id: Some(1),
            alive: true,
            has_pos: true,
            xpos: 0.0,
            ypos: 0.0,
            health_percent: 100,
            ..Default::default()
        },
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Hunt,
        true,
    );
    assert!(!snap.hunt_targets.is_empty());
    assert!(
        snap.hunt_counter_gank_zones
            .iter()
            .any(|cg| cg.zone_id == TacticalZoneId::BotPowerRune),
        "expected BotPowerRune backup counter-gank zone in Hunt mode, got {:?}",
        snap.hunt_counter_gank_zones
    );
}

#[test]
fn smoke_risk_debounces_single_tick_occlusion_glitch() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (18, Position::Safe),
        (17, Position::Mid),
        (2, Position::Off),
        (26, Position::SoftSupport),
        (31, Position::HardSupport),
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();
    let self_hero = SelfLiveHeroState::default();

    // Tick 0 (t=900): All 5 enemies visible -> Safe smoke_risk
    let mut tracked_vis = HashMap::new();
    for &(hid, _) in &roster {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        m.visible_now = true;
        m.last_seen_zone = Some(TacticalZoneId::DireMainJungle);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_world);
        m.last_seen_uv = Some(geom.zones[TacticalZoneId::DireMainJungle.index()].center_uv);
        m.last_seen_clock = Some(900);
        tracked_vis.insert(hid, m);
    }
    let s0 = engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 900,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked_vis,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert_eq!(s0.smoke_risk, RiskLevel::Safe);

    // Tick 1 (t=901, dt=1.0s < 2.0s debounce): 1-frame occlusion drops 4 enemies missing >= 14s
    let mut tracked_glitch = tracked_vis.clone();
    for hid in [17u32, 2, 26, 31] {
        let m = tracked_glitch.get_mut(&hid).unwrap();
        m.visible_now = false;
        m.missing_secs = 14.0;
    }
    let s1 = engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 901,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked_glitch,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert_eq!(
        s1.smoke_risk,
        RiskLevel::Safe,
        "1-second transient occlusion must NOT immediately flash smoke_risk to Critical"
    );

    // Tick 2 (t=902, total sustained 2.0s): genuine sustained missing now escalates cleanly
    let s2 = engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 902,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked_glitch,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert_eq!(
        s2.smoke_risk,
        RiskLevel::Critical,
        "sustained >= 2.0s 4-man fog disappearance must escalate to Critical"
    );
}

#[test]
fn coordinate_driven_risk_field_tracks_visible_enemy_at_exact_uv() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(2, Position::Off), (17, Position::Mid)];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();

    let exact_uv = [0.62, 0.38];
    let exact_w = geom.overview.uv_to_world(exact_uv[0], exact_uv[1]);
    let exact_z = geom.locate_zone(exact_w[0], exact_w[1]);
    let mut tracked = HashMap::new();
    for &(hid, _) in &roster {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        m.visible_now = true;
        m.last_seen_zone = Some(exact_z);
        m.last_seen_world = Some(exact_w);
        m.last_seen_uv = Some(exact_uv);
        m.last_seen_clock = Some(1000);
        tracked.insert(hid, m);
    }
    let snap = engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 1000,
            daytime: true,
            ..Default::default()
        },
        &SelfLiveHeroState::default(),
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert_eq!(snap.risk_field_32.len(), 32 * 32);
    let gx = ((exact_uv[0] * 32.0) as usize).min(31);
    let gy = ((exact_uv[1] * 32.0) as usize).min(31);
    assert!(
        snap.risk_field_32[gy * 32 + gx] >= 130,
        "coordinate-driven risk_field_32 must peak directly at enemy exact UV: got {}",
        snap.risk_field_32[gy * 32 + gx]
    );
}

#[test]
fn danger_zone_dwell_and_evac_schmitt_trigger_prevent_one_second_flicker() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![
        (18, Position::Safe),
        (17, Position::Mid),
        (2, Position::Off),
        (26, Position::SoftSupport),
        (31, Position::HardSupport),
    ];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();

    // Player safely farming RadiantMainJungle while 3 enemies are visibly fighting in MidRiver
    let r_main = geom.zones[TacticalZoneId::RadiantMainJungle.index()].center_world;
    let self_hero = SelfLiveHeroState {
        hero_id: Some(1),
        alive: true,
        has_pos: true,
        xpos: r_main[0],
        ypos: r_main[1],
        health_percent: 85,
        tp_ready: true,
        ..Default::default()
    };

    let mut tracked = HashMap::new();
    for &(hid, vz) in &[
        (18u32, TacticalZoneId::DireSafeOuter),
        (31, TacticalZoneId::DireMainJungle),
        (17, TacticalZoneId::MidRiver),
        (2, TacticalZoneId::MidRiver),
        (26, TacticalZoneId::MidRiver),
    ] {
        let mut m = TrackedEnemyMotion::new(hid);
        m.alive = true;
        m.visible_now = true;
        m.last_seen_zone = Some(vz);
        m.last_seen_world = Some(geom.zones[vz.index()].center_world);
        m.last_seen_uv = Some(geom.zones[vz.index()].center_uv);
        m.last_seen_clock = Some(1000);
        tracked.insert(hid, m);
    }

    // Tick 0: MidRiver enters top_danger_zones cleanly; player is safe (not evacuating)
    let s0 = engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 1000,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert!(s0.top_danger_zones.contains(&TacticalZoneId::MidRiver));
    assert!(!s0.evacuating);

    // Tick 1 (1s later): 3 enemies briefly enter fog for 1s at MidRiver -> dwell holds MidRiver
    // in top_danger_zones without dropping or swapping to distant zones
    for hid in [17u32, 2, 26] {
        let m = tracked.get_mut(&hid).unwrap();
        m.visible_now = false;
        m.missing_secs = 1.0;
    }
    let s1 = engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 1001,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    assert!(
        s1.top_danger_zones.contains(&TacticalZoneId::MidRiver),
        "3.5s dwell must keep MidRiver locked during brief 1s fog dip: {:?}",
        s1.top_danger_zones
    );
    assert!(
        !s1.evacuating,
        "single-tick slight danger bump must not immediately trip evacuating"
    );
}

#[test]
fn calibrated_gbdt_soft_observation_prevents_low_conf_blip_from_collapsing_fog() {
    let geom = test_geom();
    let priors = TacticalPriorsCatalog::load_embedded().expect("load priors");
    let item_store = EnemyItemStore::new(&priors.key_items);
    let roster = vec![(2, Position::Off)];
    let hero_db = FallbackHeroNames;
    let mut engine = TacticalEngine::new(Side::Radiant, &roster, &geom, priors);
    let mm = empty_minimap_frame();
    let self_hero = SelfLiveHeroState::default();

    // Tick 0 (t=900): High-confidence sighting in DireTriangle
    let mut tracked = HashMap::new();
    let mut axe = TrackedEnemyMotion::new(2);
    axe.alive = true;
    axe.visible_now = true;
    axe.observation_confidence = 0.95;
    axe.visible_streak_frames = 3;
    axe.last_seen_zone = Some(TacticalZoneId::DireTriangle);
    axe.last_seen_world = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_world);
    axe.last_seen_uv = Some(geom.zones[TacticalZoneId::DireTriangle.index()].center_uv);
    axe.last_seen_clock = Some(900);
    tracked.insert(2, axe);
    engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 900,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );

    // Tick 1 (t=905): Enters fog around DireTriangle
    {
        let m = tracked.get_mut(&2).unwrap();
        m.visible_now = false;
        m.missing_secs = 5.0;
    }
    engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 905,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let prior_dire_tri = engine.enemy_zone_probs(2).unwrap()[TacticalZoneId::DireTriangle.index()];
    assert!(prior_dire_tri > 0.25);

    // Tick 2 (t=906): Single-frame low-confidence false blip on opposite corner (RadiantSafeOuter)
    {
        let m = tracked.get_mut(&2).unwrap();
        m.visible_now = true;
        m.observation_confidence = 0.45;
        m.visible_streak_frames = 1;
        m.last_seen_zone = Some(TacticalZoneId::RadiantSafeOuter);
        m.last_seen_world = Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_world);
        m.last_seen_uv = Some(geom.zones[TacticalZoneId::RadiantSafeOuter.index()].center_uv);
        m.last_seen_clock = Some(906);
        m.missing_secs = 0.0;
    }
    engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 906,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let p_blip_t = engine.enemy_zone_probs(2).unwrap()[TacticalZoneId::RadiantSafeOuter.index()];
    assert!(
        p_blip_t < 0.55,
        "single low-conf frame must not 100% collapse belief onto blip: p={p_blip_t:.3}"
    );

    // Tick 3 (t=907): Blip vanishes back into fog -> CalibratedGbdt MUST retain pre-blip prior mass
    {
        let m = tracked.get_mut(&2).unwrap();
        m.visible_now = false;
        m.missing_secs = 1.0;
    }
    engine.evaluate_tick(
        &geom,
        &LiveMapClockState {
            clock_time: 907,
            daytime: true,
            ..Default::default()
        },
        &self_hero,
        &mm,
        &tracked,
        &item_store,
        &hero_db,
        TacticalHudMode::Farm,
        true,
    );
    let p_after = engine.enemy_zone_probs(2).unwrap();
    assert!(
        p_after[TacticalZoneId::DireTriangle.index()] > 0.15,
        "CalibratedGbdt must retain pre-blip fog mass on frame T+1 after low-conf blip vanishes: dire_tri={:.3}, blip={:.3}",
        p_after[TacticalZoneId::DireTriangle.index()],
        p_after[TacticalZoneId::RadiantSafeOuter.index()]
    );
    assert!(
        p_after[TacticalZoneId::RadiantSafeOuter.index()] < 0.70,
        "CalibratedGbdt must not 100% collapse onto vanished low-conf blip: {:.3}",
        p_after[TacticalZoneId::RadiantSafeOuter.index()]
    );
}
