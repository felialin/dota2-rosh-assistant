use super::*;
use crate::config::{Side, TARGET_DOTA_PATCH};
use crate::map_data::TacticalZoneId;
use crate::tactical_engine::{EnemyCardSummary, EnemyItemBadge, ThreatTrack, ZoneThreatSource};

fn test_layout() -> OverlayLayout {
    OverlayLayout {
        win_x: 0,
        win_y: 1470,
        win_w: 488,
        win_h: 690,
        strip_h: 202,
        strip_box_h: 128,
        quick_bar_h: 56,
        gap: 8,
        map_w: 488,
        map_h: 488,
        ui_scale: 2.0,
    }
}

#[test]
fn render_overlay_pixels_preserves_transparent_minimap_background() {
    let layout = test_layout();
    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 720,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: false,
        ally_side: Side::Radiant,
        self_uv: Some([0.3, 0.7]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![
            ZoneDecisionState {
                zone_id: TacticalZoneId::RadiantMainJungle,
                zh_name: "天辉下野".to_string(),
                center_uv: [0.35, 0.72],
                radius_uv: 0.11,
                danger_score: 0.12,
                farm_yield_score: 0.85,
                farm_rec_score: 0.80,
                risk_level: RiskLevel::Safe,
                expected_enemies: 0.1,
                top_threat_hero: None,
                has_ally_tower: true,
                has_ally_vision: true,
                reason_short: "安全".to_string(),
                threat_source: ZoneThreatSource::None,
                anchor_uv: None,
                map_tag_short: String::new(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            },
            ZoneDecisionState {
                zone_id: TacticalZoneId::DireTriangle,
                zh_name: "夜魇三角".to_string(),
                center_uv: [0.68, 0.34],
                radius_uv: 0.11,
                danger_score: 0.82,
                farm_yield_score: 0.70,
                farm_rec_score: 0.10,
                risk_level: RiskLevel::Critical,
                expected_enemies: 1.8,
                top_threat_hero: Some(2),
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "高危".to_string(),
                threat_source: ZoneThreatSource::FogAmbush,
                anchor_uv: None,
                map_tag_short: "疑抓".to_string(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            },
        ],
        top_safe_farm: vec![TacticalZoneId::RadiantMainJungle],
        top_danger_zones: vec![TacticalZoneId::DireTriangle],
        hunt_targets: Vec::new(),
        enemies: vec![EnemyCardSummary {
            hero_id: 2,
            hero_name: "斧王".to_string(),
            assigned_pos: 3,
            alive: true,
            visible_now: false,
            ever_seen: true,
            missing_secs: 14,
            last_seen_uv: Some([0.65, 0.35]),
            last_facing_world: Some([-0.707, -0.707]),
            last_facing_confidence: 0.80,
            predicted_zone: TacticalZoneId::DireTriangle,
            predicted_uv: [0.66, 0.36],
            predicted_prob: 0.58,
            needs_inspect: true,
            inspect_hint: Some("查".to_string()),
            item_badges: vec![EnemyItemBadge {
                slug: "blink".to_string(),
                zh_short: "跳".to_string(),
                state: "confirmed".to_string(),
            }],
        }],
        summary_line: "安全发育: 天辉下野 · 警惕: 夜魇三角".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: vec![ThreatTrack {
            track_id: 1,
            uv: [0.68, 0.34],
            radius_uv: 0.11,
            score: 0.82,
            risk_level: RiskLevel::Critical,
            kind: ThreatTrackKind::FogAmbush,
            zone_id: TacticalZoneId::DireTriangle,
            label: "疑抓".to_string(),
            opacity: 1.0,
            confirmed: true,
            age_secs: 3.0,
            missing_ttl_secs: 2.4,
        }],
        hunt_counter_gank_zones: Vec::new(),
    };

    let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([220, 60, 40, 255]));
    icons.insert(2, CachedHeroIcon::from_rgba_image(&synth_icon));

    let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let regions = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.75, Some(2), &icons);

    assert!(
        regions.len() >= 9,
        "expected >=9 hit regions, got {}",
        regions.len()
    );

    let mut map_total = 0usize;
    let mut map_transparent = 0usize;
    let mut map_drawn = 0usize;
    for y in layout.strip_h..layout.win_h {
        for x in 0..layout.win_w {
            let a = buf[((y * layout.win_w + x) * 4 + 3) as usize];
            map_total += 1;
            if a == 0 {
                map_transparent += 1;
            } else {
                map_drawn += 1;
            }
        }
    }
    let transparent_ratio = map_transparent as f32 / map_total as f32;
    assert!(
        transparent_ratio > 0.88,
        "Direct2D minimap overlay must stay >88% transparent, got {:.2}%",
        transparent_ratio * 100.0
    );
    assert!(
        map_drawn > 500,
        "expected vector rings/labels drawn on minimap, got {map_drawn} px"
    );
}

#[test]
fn render_farm_route_overlay_draws_route_and_keeps_minimap_mostly_transparent() {
    let layout = test_layout();
    let route = FarmRoutePlan {
        patch: TARGET_DOTA_PATCH.to_string(),
        minute_bucket: 15,
        secs_left_in_minute: 28,
        planned_at_clock: 932,
        total_expected_gold: 430,
        total_expected_xp: 610,
        steps: vec![
            crate::farm_planner::FarmRouteStep {
                step_index: 1,
                kind: FarmStepKind::LaneWave,
                node_key: "lane:2:930".to_string(),
                label_zh: "下路兵线".to_string(),
                world_pos: [600.0, -6100.0],
                uv: [0.54, 0.82],
                zone_id: TacticalZoneId::RadiantMainJungle,
                eta_secs: 4.5,
                clear_secs: 4.0,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 215.0,
                expected_xp: 297.0,
                risk_score: 0.14,
                stack_second: None,
            },
            crate::farm_planner::FarmRouteStep {
                step_index: 2,
                kind: FarmStepKind::NeutralCamp,
                node_key: "camp:5".to_string(),
                label_zh: "主野大野".to_string(),
                world_pos: [-1400.0, -3400.0],
                uv: [0.43, 0.68],
                zone_id: TacticalZoneId::RadiantMainJungle,
                eta_secs: 14.0,
                clear_secs: 4.8,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 112.0,
                expected_xp: 175.0,
                risk_score: 0.12,
                stack_second: None,
            },
            crate::farm_planner::FarmRouteStep {
                step_index: 3,
                kind: FarmStepKind::AncientCamp,
                node_key: "camp_next:2".to_string(),
                label_zh: "2层远古".to_string(),
                world_pos: [-5024.0, -96.0],
                uv: [0.24, 0.51],
                zone_id: TacticalZoneId::RadiantTriangle,
                eta_secs: 30.5,
                clear_secs: 6.5,
                is_next_minute: true,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 220.0,
                expected_xp: 310.0,
                risk_score: 0.10,
                stack_second: None,
            },
        ],
        summary_short: "剩28s +430g · 下路兵线→主野大野 ⇢ 2层远古".to_string(),
        replan_reason: "初始化路线".to_string(),
        role_style: crate::hero_farm_profile::FarmRoleStyle::SafeCarry,
    };
    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 932,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.48, 0.78]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![ZoneDecisionState {
            zone_id: TacticalZoneId::DireTriangle,
            zh_name: "夜魇三角".to_string(),
            center_uv: [0.70, 0.30],
            radius_uv: 0.11,
            danger_score: 0.78,
            farm_yield_score: 0.70,
            farm_rec_score: 0.05,
            risk_level: RiskLevel::Critical,
            expected_enemies: 1.5,
            top_threat_hero: Some(2),
            has_ally_tower: false,
            has_ally_vision: false,
            reason_short: "高危".to_string(),
            threat_source: ZoneThreatSource::FogAmbush,
            anchor_uv: None,
            map_tag_short: "疑抓".to_string(),
            barrier_vision: 0.0,
            ally_backup_count: 0,
        }],
        top_safe_farm: vec![TacticalZoneId::RadiantMainJungle],
        top_danger_zones: vec![TacticalZoneId::DireTriangle],
        hunt_targets: Vec::new(),
        enemies: Vec::new(),
        summary_line: route.summary_short.clone(),
        farm_route: Some(route),
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.85, None, &icons);

    let mut map_total = 0usize;
    let mut map_transparent = 0usize;
    let mut map_drawn = 0usize;
    for y in layout.strip_h..layout.win_h {
        for x in 0..layout.win_w {
            let a = buf[((y * layout.win_w + x) * 4 + 3) as usize];
            map_total += 1;
            if a == 0 {
                map_transparent += 1;
            } else {
                map_drawn += 1;
            }
        }
    }
    let transparent_ratio = map_transparent as f32 / map_total as f32;
    assert!(
        transparent_ratio > 0.86,
        "Direct2D farm route overlay must keep >86% minimap transparent, got {:.2}%",
        transparent_ratio * 100.0
    );
    assert!(
        map_drawn > 1200,
        "expected Step 1 glow beacon, Step 2, anchor diamond, and danger wash drawn, got {map_drawn} px"
    );
}

#[test]
fn b3_farm_route_polyline_renders_bent_waypoints_without_straight_line_shortcut() {
    let layout = test_layout();
    // Self at (0.28, 0.72), Step 1 at (0.64, 0.72), bent north via ramp corner (0.46, 0.44).
    let route = FarmRoutePlan {
        patch: TARGET_DOTA_PATCH.to_string(),
        minute_bucket: 15,
        secs_left_in_minute: 35,
        planned_at_clock: 925,
        total_expected_gold: 115,
        total_expected_xp: 175,
        steps: vec![crate::farm_planner::FarmRouteStep {
            step_index: 1,
            kind: FarmStepKind::NeutralCamp,
            node_key: "camp:5".to_string(),
            label_zh: "内野大野".to_string(),
            world_pos: [1200.0, -3500.0],
            uv: [0.64, 0.72],
            zone_id: TacticalZoneId::RadiantMainJungle,
            eta_secs: 4.5,
            clear_secs: 4.5,
            is_next_minute: false,
            via_twin_gate: false,
            twin_gate_uvs: None,
            via_tp: false,
            tp_tower_uv: None,
            waypoints_uv: vec![[0.46, 0.44]],
            expected_gold: 115.0,
            expected_xp: 175.0,
            risk_score: 0.12,
            stack_second: None,
        }],
        summary_short: "剩35s +115g · 内野大野".to_string(),
        replan_reason: "初始化路线".to_string(),
        role_style: crate::hero_farm_profile::FarmRoleStyle::SafeCarry,
    };
    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 925,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.28, 0.72]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: Vec::new(),
        top_safe_farm: Vec::new(),
        top_danger_zones: Vec::new(),
        hunt_targets: Vec::new(),
        enemies: Vec::new(),
        summary_line: route.summary_short.clone(),
        farm_route: Some(route),
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };
    let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.85, None, &icons);

    let sample_box_max_alpha = |ov_u: f32, ov_v: f32, r_px: i32| -> u8 {
        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(ov_u, ov_v);
        let cx = (bu.clamp(0.03, 0.97) * layout.map_w as f32).round() as i32;
        let cy =
            (layout.strip_h as f32 + bv.clamp(0.03, 0.97) * layout.map_h as f32).round() as i32;
        let mut max_a = 0u8;
        for dy in -r_px..=r_px {
            for dx in -r_px..=r_px {
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0
                    && y >= layout.strip_h as i32
                    && (x as u32) < layout.win_w
                    && (y as u32) < layout.win_h
                {
                    let a = buf[((y as u32 * layout.win_w + x as u32) * 4 + 3) as usize];
                    max_a = max_a.max(a);
                }
            }
        }
        max_a
    };

    let corner_alpha = sample_box_max_alpha(0.46, 0.44, 4);
    let wall_shortcut_alpha = sample_box_max_alpha(0.46, 0.72, 3);
    assert!(
        corner_alpha >= 120,
        "B3 polyline must paint the bent GridNav corner waypoint (alpha={corner_alpha})"
    );
    assert_eq!(
        wall_shortcut_alpha, 0,
        "B3 polyline must NOT cut straight through the wall midpoint between self and Step 1"
    );
}

#[test]
fn render_ghost_avatar_at_last_seen_uv_and_skips_visible_or_dead_enemies() {
    let layout = test_layout();
    let last_uv = [0.28f32, 0.30f32];
    let pred_uv = [0.76f32, 0.76f32];
    let vis_uv = [0.74f32, 0.26f32];
    let dead_uv = [0.26f32, 0.74f32];

    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 800,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: None,
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: Vec::new(),
        top_safe_farm: Vec::new(),
        top_danger_zones: Vec::new(),
        hunt_targets: Vec::new(),
        enemies: vec![
            EnemyCardSummary {
                hero_id: 2,
                hero_name: "斧王".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 14,
                last_seen_uv: Some(last_uv),
                last_facing_world: Some([0.0, 1.0]),
                last_facing_confidence: 0.85,
                predicted_zone: TacticalZoneId::DireTriangle,
                predicted_uv: pred_uv,
                predicted_prob: 0.65,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            },
            EnemyCardSummary {
                hero_id: 17,
                hero_name: "蓝猫".to_string(),
                assigned_pos: 2,
                alive: true,
                visible_now: true,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some(vis_uv),
                last_facing_world: None,
                last_facing_confidence: 0.0,
                predicted_zone: TacticalZoneId::MidRiver,
                predicted_uv: vis_uv,
                predicted_prob: 1.0,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            },
            EnemyCardSummary {
                hero_id: 26,
                hero_name: "莱恩".to_string(),
                assigned_pos: 5,
                alive: false,
                visible_now: false,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some(dead_uv),
                last_facing_world: None,
                last_facing_confidence: 0.0,
                predicted_zone: TacticalZoneId::DireBase,
                predicted_uv: dead_uv,
                predicted_prob: 0.0,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            },
        ],
        summary_line: "测试虚化头像".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let mut synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 0]));
    for y in 4..28u32 {
        for x in 4..28u32 {
            synth_icon.put_pixel(x, y, image::Rgba([225, 70, 50, 255]));
        }
    }
    icons.insert(2, CachedHeroIcon::from_rgba_image(&synth_icon));
    icons.insert(17, CachedHeroIcon::from_rgba_image(&synth_icon));
    icons.insert(26, CachedHeroIcon::from_rgba_image(&synth_icon));

    let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.80, None, &icons);

    let sample_box = |uv: [f32; 2]| -> (usize, u8) {
        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(uv[0], uv[1]);
        let cx = (bu * layout.map_w as f32).round() as i32;
        let cy = layout.strip_h as i32 + (bv * layout.map_h as f32).round() as i32;
        let mut non_zero = 0usize;
        let mut max_a = 0u8;
        for dy in -18..=18 {
            for dx in -18..=18 {
                let x = (cx + dx).clamp(0, layout.win_w as i32 - 1) as u32;
                let y = (cy + dy).clamp(layout.strip_h as i32, layout.win_h as i32 - 1) as u32;
                let a = buf[((y * layout.win_w + x) * 4 + 3) as usize];
                if a > 0 {
                    non_zero += 1;
                    if a > max_a {
                        max_a = a;
                    }
                }
            }
        }
        (non_zero, max_a)
    };

    let (ghost_px, ghost_max_a) = sample_box(last_uv);
    assert!(
        ghost_px > 400,
        "expected ghosted hero avatar rendered at last_seen_uv, got {ghost_px} px"
    );
    assert!(
        ghost_max_a > 40 && ghost_max_a < 235,
        "ghost avatar must remain semi-transparent/faded, got max_a={ghost_max_a}"
    );

    let (pred_px, _) = sample_box(pred_uv);
    assert_eq!(
        pred_px, 0,
        "ghost must anchor to last_seen_uv, not predicted_uv"
    );
    let (vis_px, _) = sample_box(vis_uv);
    assert_eq!(
        vis_px, 0,
        "must NOT draw ghost over a currently visible enemy"
    );
    let (dead_px, _) = sample_box(dead_uv);
    assert_eq!(dead_px, 0, "must NOT draw ghost for a dead enemy");
}

#[test]
fn render_fresh_zero_sec_flash_ghost_immediately_with_amber_highlight_ring() {
    let layout = test_layout();
    let flash_uv = [0.68f32, 0.32f32];
    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 622,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: None,
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: Vec::new(),
        top_safe_farm: Vec::new(),
        top_danger_zones: Vec::new(),
        hunt_targets: Vec::new(),
        enemies: vec![EnemyCardSummary {
            hero_id: 75,
            hero_name: "沉默术士".to_string(),
            assigned_pos: 5,
            alive: true,
            visible_now: false,
            ever_seen: true,
            missing_secs: 0,
            last_seen_uv: Some(flash_uv),
            last_facing_world: Some([0.0, -1.0]),
            last_facing_confidence: 0.72,
            predicted_zone: TacticalZoneId::DireTriangle,
            predicted_uv: flash_uv,
            predicted_prob: 0.85,
            needs_inspect: false,
            inspect_hint: None,
            item_badges: Vec::new(),
        }],
        summary_line: "瞬间露头虚影测试".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let mut synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 0]));
    for y in 4..28u32 {
        for x in 4..28u32 {
            synth_icon.put_pixel(x, y, image::Rgba([160, 120, 210, 255]));
        }
    }
    icons.insert(75, CachedHeroIcon::from_rgba_image(&synth_icon));

    let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.80, None, &icons);

    let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(flash_uv[0], flash_uv[1]);
    let cx = (bu * layout.map_w as f32).round() as i32;
    let cy = layout.strip_h as i32 + (bv * layout.map_h as f32).round() as i32;
    let mut amber_ring_px = 0usize;
    for dy in -28..=28 {
        for dx in -28..=28 {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if (19.0..=27.0).contains(&d) {
                let x = (cx + dx).clamp(0, layout.win_w as i32 - 1) as u32;
                let y = (cy + dy).clamp(layout.strip_h as i32, layout.win_h as i32 - 1) as u32;
                let off = ((y * layout.win_w + x) * 4) as usize;
                let (b, g, r, a) = (buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
                if a > 40 && r > b.saturating_add(40) && g > b.saturating_add(25) {
                    amber_ring_px += 1;
                }
            }
        }
    }
    assert!(
        amber_ring_px > 40,
        "fresh 0s flash ghost must display warm amber attention ring, got {amber_ring_px} px"
    );
}

#[test]
fn direct2d_safe_state_suppresses_low_danger_clutter_and_keeps_minimap_ultra_clean() {
    let layout = test_layout();
    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 600,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.32, 0.72]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![ZoneDecisionState {
            zone_id: TacticalZoneId::MidRiver,
            zh_name: "中路河道".to_string(),
            center_uv: [0.50, 0.50],
            radius_uv: 0.11,
            danger_score: 0.25, // Below 0.42 danger gate -> must stay completely hidden!
            farm_yield_score: 0.50,
            farm_rec_score: 0.40,
            risk_level: RiskLevel::Safe,
            expected_enemies: 0.2,
            top_threat_hero: None,
            has_ally_tower: false,
            has_ally_vision: false,
            reason_short: "安全".to_string(),
            threat_source: ZoneThreatSource::None,
            anchor_uv: None,
            map_tag_short: String::new(),
            barrier_vision: 0.0,
            ally_backup_count: 0,
        }],
        top_safe_farm: Vec::new(),
        top_danger_zones: vec![TacticalZoneId::MidRiver],
        hunt_targets: Vec::new(),
        enemies: Vec::new(),
        summary_line: "安全发育".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.80, None, &icons);

    let mut non_zero_map_px = 0usize;
    for y in layout.strip_h..layout.win_h {
        for x in 0..layout.win_w {
            if buf[((y * layout.win_w + x) * 4 + 3) as usize] > 0 {
                non_zero_map_px += 1;
            }
        }
    }
    assert_eq!(
        non_zero_map_px, 0,
        "safe low-danger zone (<0.42) with no active route must leave minimap 100% transparent"
    );
}

#[test]
fn direct2d_reused_gpu_context_renders_full_tactical_frame_fast() {
    use windows::Win32::Graphics::Direct3D11::{
        ID3D11Texture2D, D3D11_BIND_RENDER_TARGET, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    };

    let layout = test_layout();
    let route = FarmRoutePlan {
        patch: TARGET_DOTA_PATCH.to_string(),
        minute_bucket: 15,
        secs_left_in_minute: 28,
        planned_at_clock: 932,
        total_expected_gold: 430,
        total_expected_xp: 610,
        steps: vec![
            crate::farm_planner::FarmRouteStep {
                step_index: 1,
                kind: FarmStepKind::LaneWave,
                node_key: "lane:2:930".to_string(),
                label_zh: "下路兵线".to_string(),
                world_pos: [600.0, -6100.0],
                uv: [0.54, 0.82],
                zone_id: TacticalZoneId::RadiantMainJungle,
                eta_secs: 4.5,
                clear_secs: 4.0,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 215.0,
                expected_xp: 297.0,
                risk_score: 0.14,
                stack_second: None,
            },
            crate::farm_planner::FarmRouteStep {
                step_index: 2,
                kind: FarmStepKind::NeutralCamp,
                node_key: "camp:5".to_string(),
                label_zh: "主野大野".to_string(),
                world_pos: [-1400.0, -3400.0],
                uv: [0.43, 0.68],
                zone_id: TacticalZoneId::RadiantMainJungle,
                eta_secs: 14.0,
                clear_secs: 4.8,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 112.0,
                expected_xp: 175.0,
                risk_score: 0.12,
                stack_second: None,
            },
            crate::farm_planner::FarmRouteStep {
                step_index: 3,
                kind: FarmStepKind::AncientCamp,
                node_key: "camp_next:2".to_string(),
                label_zh: "2层远古".to_string(),
                world_pos: [-5024.0, -96.0],
                uv: [0.24, 0.51],
                zone_id: TacticalZoneId::RadiantTriangle,
                eta_secs: 30.5,
                clear_secs: 6.5,
                is_next_minute: true,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: Vec::new(),
                expected_gold: 220.0,
                expected_xp: 310.0,
                risk_score: 0.10,
                stack_second: None,
            },
        ],
        summary_short: "剩28s +430g · 下路兵线→主野大野 ⇢ 2层远古".to_string(),
        replan_reason: "初始化路线".to_string(),
        role_style: crate::hero_farm_profile::FarmRoleStyle::SafeCarry,
    };
    let snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 932,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.48, 0.78]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![ZoneDecisionState {
            zone_id: TacticalZoneId::DireTriangle,
            zh_name: "夜魇三角".to_string(),
            center_uv: [0.70, 0.30],
            radius_uv: 0.11,
            danger_score: 0.78,
            farm_yield_score: 0.70,
            farm_rec_score: 0.05,
            risk_level: RiskLevel::Critical,
            expected_enemies: 1.5,
            top_threat_hero: Some(2),
            has_ally_tower: false,
            has_ally_vision: false,
            reason_short: "高危".to_string(),
            threat_source: ZoneThreatSource::FogAmbush,
            anchor_uv: None,
            map_tag_short: "疑抓".to_string(),
            barrier_vision: 0.0,
            ally_backup_count: 0,
        }],
        top_safe_farm: vec![TacticalZoneId::RadiantMainJungle],
        top_danger_zones: vec![TacticalZoneId::DireTriangle],
        hunt_targets: Vec::new(),
        enemies: vec![EnemyCardSummary {
            hero_id: 2,
            hero_name: "斧王".to_string(),
            assigned_pos: 3,
            alive: true,
            visible_now: false,
            ever_seen: true,
            missing_secs: 5,
            last_seen_uv: Some([0.65, 0.35]),
            last_facing_world: Some([-0.707, -0.707]),
            last_facing_confidence: 0.80,
            predicted_zone: TacticalZoneId::DireTriangle,
            predicted_uv: [0.66, 0.36],
            predicted_prob: 0.58,
            needs_inspect: false,
            inspect_hint: None,
            item_badges: Vec::new(),
        }],
        summary_line: route.summary_short.clone(),
        farm_route: Some(route),
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([220, 60, 40, 255]));
    icons.insert(2, CachedHeroIcon::from_rgba_image(&synth_icon));

    unsafe {
        let mut res = D2dResources::new(true).expect("D2D hardware/WARP init");
        res.sync_gpu_icons(&icons);
        let rt_desc = D3D11_TEXTURE2D_DESC {
            Width: layout.win_w,
            Height: layout.win_h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut rt_tex: Option<ID3D11Texture2D> = None;
        res.d3d_device
            .CreateTexture2D(&rt_desc, None, Some(&mut rt_tex))
            .expect("create RT texture");
        let surface: IDXGISurface = rt_tex.expect("RT tex").cast().expect("cast IDXGISurface");
        let bmp_props = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
            ..Default::default()
        };
        let target_bmp = res
            .d2d_ctx
            .CreateBitmapFromDxgiSurface(&surface, Some(&bmp_props))
            .expect("create D2D target bitmap");
        res.d2d_ctx.SetTarget(&target_bmp);

        // Warm up text format & glyph atlas cache (1st frame)
        res.d2d_ctx.BeginDraw();
        let _ = draw_overlay_d2d(&mut res, layout, &snap, 0.85, None, 0.5);
        res.d2d_ctx.EndDraw(None, None).expect("warmup EndDraw");

        let frames = 30u32;
        let t0 = Instant::now();
        for i in 0..frames {
            let p = (i as f32 / frames as f32) * std::f32::consts::TAU;
            res.d2d_ctx.BeginDraw();
            let _ = draw_overlay_d2d(&mut res, layout, &snap, 0.85, None, 0.5 + 0.5 * p.sin());
            res.d2d_ctx.EndDraw(None, None).expect("bench EndDraw");
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        println!("Direct2D GPU reused-context avg frame time ({frames} frames): {avg_ms:.3} ms");
        assert!(
            avg_ms < 25.0,
            "Direct2D frame render exceeded 25ms budget: {avg_ms:.3} ms"
        );
    }
}

#[test]
#[ignore = "live desktop DWM verification of real TacticalOverlayWindow locked & unlocked cross-process click-through"]
fn verify_live_overlay_window_never_blocks_minimap_across_processes() {
    let mut cfg = AppConfig::default();
    // Put the test overlay in a small top-left region (does not disturb the bottom-left minimap)
    cfg.tactical.minimap_rect = crate::config::NormRect {
        x: 0.01,
        y: 0.12,
        w: 0.12,
        h: 0.20,
    };
    let mut overlay =
        TacticalOverlayWindow::create(&cfg, true, |_| {}).expect("TacticalOverlayWindow::create");

    let mut snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 600,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.35, 0.72]),
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: Vec::new(),
        top_safe_farm: Vec::new(),
        top_danger_zones: Vec::new(),
        hunt_targets: Vec::new(),
        enemies: Vec::new(),
        summary_line: "穿透验证".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };

    let query_xproc = |sx: i32, sy: i32| -> usize {
        let script = format!(
            "import ctypes; from ctypes import wintypes; u=ctypes.windll.user32; u.WindowFromPoint.argtypes=[wintypes.POINT]; u.WindowFromPoint.restype=wintypes.HWND; print(u.WindowFromPoint(wintypes.POINT({sx},{sy})))"
        );
        let out = std::process::Command::new("tools\\fog_model\\.venv\\Scripts\\python.exe")
            .args(["-c", &script])
            .output()
            .expect("python WindowFromPoint");
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<usize>()
            .unwrap_or(0)
    };

    let vis_id = overlay.hwnd.0 as usize;
    let hit_id = overlay.strip_hit_hwnd.map(|h| h.0 as usize).unwrap_or(0);
    let map_pt_x = overlay.layout.win_x + (overlay.layout.map_w as i32) / 2;
    let map_pt_y =
        overlay.layout.win_y + overlay.layout.strip_h as i32 + (overlay.layout.map_h as i32) / 2;

    // 1. Locked mode: NEITHER top strip NOR minimap may intercept cross-process clicks
    overlay.render_snapshot(&snap, 0.80, true);
    std::thread::sleep(std::time::Duration::from_millis(80));
    let regions = overlay.hit_state.lock().unwrap().regions.clone();
    assert!(!regions.is_empty(), "expected strip mode button hit region");
    let btn = &regions[0];
    let btn_pt_x = overlay.layout.win_x + (btn.x + btn.w * 0.5).round() as i32;
    let btn_pt_y = overlay.layout.win_y + (btn.y + btn.h * 0.5).round() as i32;

    let locked_map_hwnd = query_xproc(map_pt_x, map_pt_y);
    let locked_btn_hwnd = query_xproc(btn_pt_x, btn_pt_y);
    assert_ne!(
        locked_map_hwnd, vis_id,
        "locked minimap blocked by visual hwnd!"
    );
    assert_ne!(
        locked_map_hwnd, hit_id,
        "locked minimap blocked by strip hit hwnd!"
    );
    assert_ne!(
        locked_btn_hwnd, vis_id,
        "locked strip blocked by visual hwnd!"
    );
    assert_ne!(
        locked_btn_hwnd, hit_id,
        "locked strip blocked by strip hit hwnd!"
    );

    // 2. Unlocked mode: top strip button IS clickable via strip_hit_hwnd, minimap STILL 100% click-through!
    snap.click_through = false;
    overlay.set_click_through(false);
    overlay.render_snapshot(&snap, 0.80, true);
    std::thread::sleep(std::time::Duration::from_millis(80));

    let unlocked_map_hwnd = query_xproc(map_pt_x, map_pt_y);
    let unlocked_btn_hwnd = query_xproc(btn_pt_x, btn_pt_y);
    assert_ne!(
        unlocked_map_hwnd, vis_id,
        "unlocked minimap MUST NOT be blocked by visual hwnd!"
    );
    assert_ne!(
        unlocked_map_hwnd, hit_id,
        "unlocked minimap MUST NOT be blocked by strip hit hwnd!"
    );
    assert_eq!(
        unlocked_btn_hwnd, hit_id,
        "unlocked top strip button should be clickable via strip_hit_hwnd"
    );
    println!(
        "PASS: locked(map_ok, strip_pass_through) + unlocked(map_100%_pass_through, strip_btn_clickable)"
    );
}

#[test]
fn render_p2_risk_cloud_evacuation_and_hunt_counter_gank_keep_transparency_clean() {
    let layout = test_layout();
    let mut field = vec![0u8; 32 * 32];
    // Paint a localized high-risk blob centered around (22, 10) in overview space
    for gy in 7..=13 {
        for gx in 19..=25 {
            let d2 = ((gx as f32 - 22.0).powi(2) + (gy as f32 - 10.0).powi(2)).sqrt();
            let v = (0.85 * (-d2 * d2 / 8.0).exp()).clamp(0.0, 1.0);
            field[gy * 32 + gx] = (v * 255.0).round() as u8;
        }
    }
    let farm_snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 1020,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: Some([0.48, 0.52]),
        smoke_risk: RiskLevel::Critical,
        global_alerts: Vec::new(),
        zones: vec![
            ZoneDecisionState {
                zone_id: TacticalZoneId::RadiantTriangle,
                zh_name: "天辉三角区".to_string(),
                center_uv: [0.28, 0.56],
                radius_uv: 0.10,
                danger_score: 0.14,
                farm_yield_score: 0.85,
                farm_rec_score: 0.78,
                risk_level: RiskLevel::Safe,
                expected_enemies: 0.05,
                top_threat_hero: None,
                has_ally_tower: true,
                has_ally_vision: false,
                reason_short: "入口有眼".to_string(),
                threat_source: ZoneThreatSource::None,
                anchor_uv: None,
                map_tag_short: String::new(),
                barrier_vision: 0.80,
                ally_backup_count: 1,
            },
            ZoneDecisionState {
                zone_id: TacticalZoneId::DireTriangle,
                zh_name: "夜魇三角区".to_string(),
                center_uv: [0.68, 0.34],
                radius_uv: 0.11,
                danger_score: 0.78,
                farm_yield_score: 0.70,
                farm_rec_score: 0.0,
                risk_level: RiskLevel::Critical,
                expected_enemies: 2.1,
                top_threat_hero: Some(2),
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "斧王疑抓12s".to_string(),
                threat_source: ZoneThreatSource::SmokeFog,
                anchor_uv: Some([0.70, 0.31]),
                map_tag_short: "雾危".to_string(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            },
        ],
        top_safe_farm: vec![TacticalZoneId::RadiantTriangle],
        top_danger_zones: vec![TacticalZoneId::DireTriangle],
        hunt_targets: Vec::new(),
        enemies: Vec::new(),
        summary_line: "⚠撤退→天辉三角区 · 危:夜魇三角区(雾危)".to_string(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Danger,
        self_danger_score: 0.66,
        evacuating: true,
        evacuation_safe_zones: vec![TacticalZoneId::RadiantTriangle],
        risk_field_32: field,
        threat_tracks: vec![ThreatTrack {
            track_id: 1,
            uv: [0.70, 0.31],
            radius_uv: 0.11,
            score: 0.78,
            risk_level: RiskLevel::Critical,
            kind: ThreatTrackKind::SmokeFog,
            zone_id: TacticalZoneId::DireTriangle,
            label: "雾危".to_string(),
            opacity: 0.95,
            confirmed: true,
            age_secs: 2.8,
            missing_ttl_secs: 2.4,
        }],
        hunt_counter_gank_zones: Vec::new(),
    };

    let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &farm_snap, 0.80, None, &icons);

    let mut map_total = 0usize;
    let mut map_transparent = 0usize;
    let mut map_drawn = 0usize;
    for y in layout.strip_h..layout.win_h {
        for x in 0..layout.win_w {
            let a = buf[((y * layout.win_w + x) * 4 + 3) as usize];
            map_total += 1;
            if a == 0 {
                map_transparent += 1;
            } else {
                map_drawn += 1;
            }
        }
    }
    let trans_ratio = map_transparent as f32 / map_total as f32;
    assert!(
        trans_ratio > 0.78,
        "P2 risk cloud + evacuation must keep minimap mostly transparent, got {:.2}%",
        trans_ratio * 100.0
    );
    assert!(
        map_drawn > 1500,
        "expected GPU risk cloud, danger ring, evacuation pocket, and self retreat cue, got {map_drawn} px"
    );

    // Hunt mode counter-gank overlay rendering verification
    let hunt_snap = TacticalSnapshotPayload {
        mode: TacticalHudMode::Hunt,
        smoke_risk: RiskLevel::Safe,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        hunt_targets: vec![crate::tactical_engine::HuntTargetRec {
            hero_id: 18,
            hero_name: "斯温".to_string(),
            assigned_pos: 1,
            visible_now: true,
            missing_secs: 0,
            primary_zone: TacticalZoneId::DireTriangle,
            primary_zone_name: "夜魇三角区".to_string(),
            primary_uv: [0.68, 0.34],
            primary_prob: 0.92,
            secondary_zone: None,
            isolation_score: 0.52,
            counter_gank_risk: RiskLevel::Danger,
            gank_window_score: 0.65,
            approach_secs: 10.0,
            defensive_items: Vec::new(),
            reason_short: "谨防反蹲/抱团".to_string(),
        }],
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: vec![crate::tactical_engine::HuntCounterGankZone {
            zone_id: TacticalZoneId::MidRiver,
            anchor_uv: [0.50, 0.50],
            risk_level: RiskLevel::Danger,
            expected_backup: 1.5,
            label_short: "疑2援".to_string(),
        }],
        ..farm_snap
    };
    let mut hbuf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
    let _ = render_into_pargb_buffer_d2d(&mut hbuf, layout, &hunt_snap, 0.80, None, &icons);
    let mut hunt_drawn = 0usize;
    for y in layout.strip_h..layout.win_h {
        for x in 0..layout.win_w {
            if hbuf[((y * layout.win_w + x) * 4 + 3) as usize] > 0 {
                hunt_drawn += 1;
            }
        }
    }
    assert!(
        hunt_drawn > 800,
        "Hunt mode must render target reticle + counter-gank warning + connector, got {hunt_drawn} px"
    );
}

#[test]
fn empty_or_unconfirmed_threat_tracks_never_fallback_to_discrete_danger_rings() {
    let layout = test_layout();
    let base_snap = TacticalSnapshotPayload {
        patch: TARGET_DOTA_PATCH.to_string(),
        clock_time: 720,
        daytime: true,
        mode: TacticalHudMode::Farm,
        click_through: true,
        ally_side: Side::Radiant,
        self_uv: None,
        smoke_risk: RiskLevel::Safe,
        global_alerts: Vec::new(),
        zones: vec![ZoneDecisionState {
            zone_id: TacticalZoneId::DireTriangle,
            zh_name: "夜魇三角".to_string(),
            center_uv: [0.68, 0.34],
            radius_uv: 0.11,
            danger_score: 0.85,
            farm_yield_score: 0.70,
            farm_rec_score: 0.0,
            risk_level: RiskLevel::Critical,
            expected_enemies: 1.8,
            top_threat_hero: Some(2),
            has_ally_tower: false,
            has_ally_vision: false,
            reason_short: "高危".to_string(),
            threat_source: ZoneThreatSource::FogAmbush,
            anchor_uv: Some([0.68, 0.34]),
            map_tag_short: "疑抓".to_string(),
            barrier_vision: 0.0,
            ally_backup_count: 0,
        }],
        top_safe_farm: Vec::new(),
        top_danger_zones: vec![TacticalZoneId::DireTriangle],
        hunt_targets: Vec::new(),
        enemies: Vec::new(),
        summary_line: String::new(),
        farm_route: None,
        simulated_enemy_waves: Vec::new(),
        self_danger_level: RiskLevel::Safe,
        self_danger_score: 0.0,
        evacuating: false,
        evacuation_safe_zones: Vec::new(),
        risk_field_32: Vec::new(),
        threat_tracks: Vec::new(),
        hunt_counter_gank_zones: Vec::new(),
    };
    let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
    let count_map_px = |snap: &TacticalSnapshotPayload| -> usize {
        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer_d2d(&mut buf, layout, snap, 0.80, None, &icons);
        let mut drawn = 0usize;
        for y in layout.strip_h..layout.win_h {
            for x in 0..layout.win_w {
                if buf[((y * layout.win_w + x) * 4 + 3) as usize] > 0 {
                    drawn += 1;
                }
            }
        }
        drawn
    };
    // Empty `threat_tracks` (e.g. during < 1.2s confirmation warmup) MUST draw 0 ring pixels
    assert_eq!(
        count_map_px(&base_snap),
        0,
        "empty threat_tracks must never fall back to discrete top_danger_zones rings"
    );
    // Confirmed ThreatTrack draws ring + label cleanly
    let confirmed_snap = TacticalSnapshotPayload {
        threat_tracks: vec![ThreatTrack {
            track_id: 7,
            uv: [0.68, 0.34],
            radius_uv: 0.11,
            score: 0.85,
            risk_level: RiskLevel::Critical,
            kind: ThreatTrackKind::FogAmbush,
            zone_id: TacticalZoneId::DireTriangle,
            label: "疑抓".to_string(),
            opacity: 0.90,
            confirmed: true,
            age_secs: 2.0,
            missing_ttl_secs: 2.4,
        }],
        ..base_snap
    };
    assert!(
        count_map_px(&confirmed_snap) > 300,
        "confirmed ThreatTrack must render dashed ring and label"
    );
}
