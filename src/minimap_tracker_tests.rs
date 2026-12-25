use super::*;
use crate::config::TARGET_DOTA_PATCH;
use crate::map_data::{MapOverviewBounds, TacticalZone, TowerAnchor};
use image::Rgba;

fn make_synthetic_geom() -> MapGeometry742a {
    let overview = MapOverviewBounds {
        patch: TARGET_DOTA_PATCH.to_string(),
        pos_x: -9472.0,
        pos_y: 9472.0,
        scale: 18.5,
        overview_res: 1024.0,
    };
    let zones: Vec<TacticalZone> = TacticalZoneId::ALL
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let u = 0.1 + (i % 6) as f32 * 0.16;
            let v = 0.15 + (i / 6) as f32 * 0.34;
            let cw = overview.uv_to_world(u, v);
            TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: cw,
                center_uv: [u, v],
                radius_world: 1800.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges: Vec::new(),
            }
        })
        .collect();
    let rad_mid_t1_w = overview.uv_to_world(0.40, 0.60);
    let dire_mid_t1_w = overview.uv_to_world(0.60, 0.40);
    let towers = vec![
        TowerAnchor {
            entity_name: "dota_goodguys_tower1_mid".to_string(),
            side: Side::Radiant,
            lane: 1,
            tier: 1,
            world_x: rad_mid_t1_w[0],
            world_y: rad_mid_t1_w[1],
            uv: [0.40, 0.60],
            zone_id: TacticalZoneId::MidRiver,
        },
        TowerAnchor {
            entity_name: "dota_badguys_tower1_mid".to_string(),
            side: Side::Dire,
            lane: 1,
            tier: 1,
            world_x: dire_mid_t1_w[0],
            world_y: dire_mid_t1_w[1],
            uv: [0.60, 0.40],
            zone_id: TacticalZoneId::MidRiver,
        },
    ];
    MapGeometry742a {
        patch: TARGET_DOTA_PATCH.to_string(),
        schema_version: crate::map_data::MAP_GEOMETRY_SCHEMA_VERSION,
        source_map_vpk_len: 0,
        source_map_vpk_mtime: 0,
        overview,
        towers,
        camps: Vec::new(),
        objectives: Vec::new(),
        lane_splines: [Vec::new(), vec![rad_mid_t1_w, dire_mid_t1_w], Vec::new()],
        zones,
        hero_move_speeds: HashMap::new(),
        grid_nav: None,
    }
}

fn make_distinct_icon(seed: u8) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(24, 24, Rgba([0, 0, 0, 0]));
    for y in 0..24u32 {
        for x in 0..24u32 {
            let dx = x as f32 - 11.5;
            let dy = y as f32 - 11.5;
            if (dx * dx + dy * dy).sqrt() <= 10.2 {
                let (r, g, b) = match seed {
                    1 => (
                        if x < 12 { 235 } else { 40 },
                        if y < 12 { 70 } else { 200 },
                        55,
                    ),
                    2 => (
                        45,
                        if (x + y) % 5 < 2 { 240 } else { 55 },
                        if x > 10 { 235 } else { 70 },
                    ),
                    _ => (
                        if y < 11 { 245 } else { 60 },
                        if x < 11 { 220 } else { 50 },
                        if y >= 11 { 230 } else { 40 },
                    ),
                };
                img.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
    }
    img
}

#[test]
fn locates_and_tracks_multiple_enemy_icons_on_synthetic_minimap() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(256, 256, Rgba([26, 30, 34, 255]));
    let mut frame = bg.clone();

    let icon_a = make_distinct_icon(1);
    let icon_b = make_distinct_icon(2);
    let icon_c = make_distinct_icon(3);

    // Stamp 3 enemy icons onto known minimap positions + red rings
    let placements = [
        (2u32, &icon_a, 72u32, 88u32),
        (17u32, &icon_b, 174u32, 142u32),
        (26u32, &icon_c, 120u32, 196u32),
    ];
    for &(_, icon, cx, cy) in &placements {
        for y in 0..icon.height() {
            for x in 0..icon.width() {
                let p = icon.get_pixel(x, y);
                if p[3] >= 128 {
                    frame.put_pixel(cx - 12 + x, cy - 12 + y, *p);
                }
            }
        }
    }

    // Draw Radiant mid T1 green square alive, leave Dire mid T1 dark (destroyed)
    let rtx = (0.40 * 255.0) as u32;
    let rty = (0.60 * 255.0) as u32;
    for dy in 0..4 {
        for dx in 0..4 {
            frame.put_pixel(rtx - 2 + dx, rty - 2 + dy, Rgba([40, 220, 60, 255]));
        }
    }

    let matcher = MinimapIconMatcher::from_in_memory_icons(&[
        (2, icon_a.clone()),
        (17, icon_b.clone()),
        (26, icon_c.clone()),
    ]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        Some(24.0),
        &geom,
        Some(bg),
    );

    let mut res = tracker.process_minimap_frame(&frame, &geom, 600);
    // Run 5 frames to verify monotonic tower destruction vote
    for step in 1..=5 {
        res = tracker.process_minimap_frame(&frame, &geom, 600 + step);
    }

    assert_eq!(
        res.detections.len(),
        3,
        "should identify all 3 enemy heroes"
    );
    for &(hid, _, cx, cy) in &placements {
        let d = res
            .detections
            .iter()
            .find(|x| x.hero_id == Some(hid))
            .expect("hero should be detected");
        let px = d.uv[0] * 256.0;
        let py = d.uv[1] * 256.0;
        assert!(
            (px - cx as f32).abs() <= 4.0 && (py - cy as f32).abs() <= 4.0,
            "hero {hid} position error too large: got ({px},{py}) expected ({cx},{cy})"
        );
    }
    assert_eq!(
        res.outer_tower_alive.get("dota_goodguys_tower1_mid"),
        Some(&true)
    );
    assert_eq!(
        res.outer_tower_alive.get("dota_badguys_tower1_mid"),
        Some(&false)
    );
}

#[test]
fn detects_dead_grayscale_vs_alive_colored_topbar_portraits() {
    let dead = RgbaImage::from_pixel(40, 24, Rgba([62, 63, 64, 255]));
    let alive = RgbaImage::from_pixel(40, 24, Rgba([210, 85, 50, 255]));
    assert!(is_portrait_desaturated_dead(&dead));
    assert!(!is_portrait_desaturated_dead(&alive));
}

#[test]
fn detects_white_camera_box_center_on_minimap() {
    let mut frame = RgbaImage::from_pixel(256, 256, Rgba([30, 34, 38, 255]));
    // Draw a white viewport box centered at (160, 100)
    for x in 140..=180 {
        frame.put_pixel(x, 88, Rgba([245, 245, 245, 255]));
        frame.put_pixel(x, 112, Rgba([245, 245, 245, 255]));
    }
    for y in 88..=112 {
        frame.put_pixel(140, y, Rgba([245, 245, 245, 255]));
        frame.put_pixel(180, y, Rgba([245, 245, 245, 255]));
    }
    let uv = detect_white_camera_box_uv(&frame).expect("should detect white camera box");
    assert!((uv[0] * 256.0 - 160.0).abs() < 2.0);
    assert!((uv[1] * 256.0 - 100.0).abs() < 2.0);
}

#[test]
fn creep_front_ignores_alive_towers_and_auto_calibrates_spectator_dire_colors() {
    let mut geom = make_synthetic_geom();
    // Mid spline from (-4800, -4300) to (5200, 4800), with Radiant T1 at ~0.35 and Dire T1 at ~0.65
    let mid_spline = vec![[-4800.0, -4300.0], [0.0, 0.0], [5200.0, 4800.0]];
    geom.lane_splines[1] = mid_spline.clone();
    let rad_t1_w = [-1400.0, -1200.0];
    let dire_t1_w = [1700.0, 1600.0];
    geom.towers = vec![
        TowerAnchor {
            entity_name: "dota_goodguys_tower1_mid".to_string(),
            side: Side::Radiant,
            lane: 1,
            tier: 1,
            world_x: rad_t1_w[0],
            world_y: rad_t1_w[1],
            uv: geom.overview.world_to_uv(rad_t1_w[0], rad_t1_w[1]),
            zone_id: TacticalZoneId::MidRiver,
        },
        TowerAnchor {
            entity_name: "dota_badguys_tower1_mid".to_string(),
            side: Side::Dire,
            lane: 1,
            tier: 1,
            world_x: dire_t1_w[0],
            world_y: dire_t1_w[1],
            uv: geom.overview.world_to_uv(dire_t1_w[0], dire_t1_w[1]),
            zone_id: TacticalZoneId::MidRiver,
        },
    ];

    let bg = RgbaImage::from_pixel(256, 256, Rgba([28, 32, 34, 255]));
    let mut frame = bg.clone();
    let draw_box = |img: &mut RgbaImage, uv: [f32; 2], r: i32, col: Rgba<u8>| {
        let cx = (uv[0] * 255.0).round() as i32;
        let cy = (uv[1] * 255.0).round() as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                let x = (cx + dx).clamp(0, 255) as u32;
                let y = (cy + dy).clamp(0, 255) as u32;
                img.put_pixel(x, y, col);
            }
        }
    };

    // Draw BOTH surviving towers (Radiant=GREEN, Dire=RED — standard & spectator colors)
    draw_box(&mut frame, geom.towers[0].uv, 3, Rgba([40, 235, 60, 255]));
    draw_box(&mut frame, geom.towers[1].uv, 3, Rgba([240, 45, 45, 255]));

    // Draw actual creeps clashing near Radiant T2 (`p ≈ 0.20`), far behind Radiant T1!
    let samples = resample_polyline(&mid_spline, 100);
    let rad_creep_uv = geom.overview.world_to_uv(samples[19][0], samples[19][1]);
    let dire_creep_uv = geom.overview.world_to_uv(samples[22][0], samples[22][1]);
    draw_box(&mut frame, rad_creep_uv, 2, Rgba([60, 245, 70, 255]));
    draw_box(&mut frame, dire_creep_uv, 2, Rgba([250, 50, 50, 255]));

    // Even when tracker is initialized with `ally_side = Side::Dire` (spectator or Team Colors),
    // auto-calibration must detect Radiant=Green / Dire=Red and find the true clash near ~0.205,
    // NOT the midpoint between Radiant T1 (0.35) and Dire T1 (0.65) = 0.50!
    let mut tracker = MinimapTracker::with_matcher(
        Side::Dire,
        MinimapIconMatcher::from_in_memory_icons(&[]),
        MinimapVisualMode::HeroIcons,
        Some(20.0),
        &geom,
        Some(bg),
    );
    let res = tracker.process_minimap_frame(&frame, &geom, 600);
    let mid = &res.creep_fronts[1];
    assert!(
        mid.is_clashing,
        "expected active clash near Radiant T2: {mid:?}"
    );
    let p = mid.progress_rad_to_dire.expect("mid front detected");
    assert!(
        (p - 0.205).abs() < 0.05,
        "expected clash near 0.205 (ignoring alive T1 towers at 0.35/0.65), got {p:.3} ({mid:?})"
    );
}

#[test]
#[ignore = "uses real extracted local Dota 2 7.42a minimap backdrop and hero icons"]
fn tracks_real_742a_enemy_icons_over_real_minimal_backdrop() {
    let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a map");
    let bg_path = crate::config::AppConfig::cache_dir()
        .join(format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png"));
    let raw_bg = image::open(&bg_path)
        .expect("extract tactical VPK assets first")
        .to_rgba8();
    let bg = resize(&raw_bg, 256, 256, FilterType::Triangle);
    let mut frame = bg.clone();

    // 5 real enemy hero IDs: AM(1), Axe(2), Storm(17), Lion(26), PA(44)
    let enemies = [1u32, 2, 17, 26, 44];
    let paths = vpk::load_minimap_icon_paths_for_heroes(&enemies);
    assert_eq!(paths.len(), 5, "all 5 enemy minimap icons must exist");

    let spots = [
        (1u32, 54u32, 206u32),
        (2u32, 118u32, 128u32),
        (17u32, 182u32, 72u32),
        (26u32, 78u32, 82u32),
        (44u32, 198u32, 188u32),
    ];
    for &(hid, cx, cy) in &spots {
        let icon = resize(
            &image::open(&paths[&hid][0]).expect("open icon").to_rgba8(),
            20,
            20,
            FilterType::Triangle,
        );
        for y in 0..20u32 {
            for x in 0..20u32 {
                let p = icon.get_pixel(x, y);
                if p[3] >= 96 {
                    frame.put_pixel(cx - 10 + x, cy - 10 + y, *p);
                }
            }
        }
    }

    let mut tracker = MinimapTracker::new(
        Side::Radiant,
        &enemies,
        MinimapVisualMode::HeroIcons,
        Some(20.0),
        &geom,
        Some(&bg_path),
    );
    // Synthetic raw-overview frame (no #minimap_block bezel crop and no red arrow halos).
    tracker.set_live_hud_projection(false);
    let res = tracker.process_minimap_frame(&frame, &geom, 900);
    println!(
        "Real 7.42a Minimap CV: detected {}/5 enemies",
        res.detections.len()
    );
    for d in &res.detections {
        println!(
            "  hero={:?} uv=({:.3},{:.3}) zone={} conf={:.3}",
            d.hero_id,
            d.uv[0],
            d.uv[1],
            d.zone_id.zh_name(),
            d.confidence
        );
    }
    assert_eq!(
        res.detections.len(),
        5,
        "must identify all 5 real 7.42a enemy icons"
    );
    for &(hid, cx, cy) in &spots {
        let d = res
            .detections
            .iter()
            .find(|x| x.hero_id == Some(hid))
            .expect("hero detected");
        let err_x = (d.uv[0] * 256.0 - cx as f32).abs();
        let err_y = (d.uv[1] * 256.0 - cy as f32).abs();
        assert!(
            err_x <= 4.0 && err_y <= 4.0,
            "hero {hid} error ({err_x:.1}, {err_y:.1}) px"
        );
    }
}

fn stamp_icon(frame: &mut RgbaImage, icon: &RgbaImage, cx: i32, cy: i32, side: u32) {
    let resized = resize(icon, side, side, FilterType::Triangle);
    let half = (side / 2) as i32;
    for y in 0..side {
        for x in 0..side {
            let p = resized.get_pixel(x, y);
            if p[3] >= 128 {
                let fx = cx - half + x as i32;
                let fy = cy - half + y as i32;
                if fx >= 0 && fy >= 0 && fx < frame.width() as i32 && fy < frame.height() as i32 {
                    frame.put_pixel(fx as u32, fy as u32, *p);
                }
            }
        }
    }
}

fn draw_arrow_halo(frame: &mut RgbaImage, cx: i32, cy: i32, r_px: i32, col: Rgba<u8>) {
    for dy in -r_px..=r_px {
        for dx in -r_px..=r_px {
            let d2 = dx * dx + dy * dy;
            if d2 >= (r_px - 3).max(1).pow(2) && d2 <= r_px * r_px && dx >= 0 {
                let fx = cx + dx;
                let fy = cy + dy;
                if fx >= 0 && fy >= 0 && fx < frame.width() as i32 && fy < frame.height() as i32 {
                    frame.put_pixel(fx as u32, fy as u32, col);
                }
            }
        }
    }
}

#[test]
fn reappears_across_map_with_player_colors_and_resets_missing_timer() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 32, 36, 255]));
    let icon_a = make_distinct_icon(1);
    let icon_b = make_distinct_icon(2);
    let matcher =
        MinimapIconMatcher::from_in_memory_icons(&[(109, icon_a.clone()), (75, icon_b.clone())]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        None,
        &geom,
        Some(bg.clone()),
    );
    tracker.set_live_hud_projection(true);

    // Frame 1 (t=600): Enemy #109 appears top-left with CYAN player color (ZERO neon red!)
    let mut f1 = bg.clone();
    draw_arrow_halo(&mut f1, 68, 72, 14, Rgba([101, 217, 247, 255]));
    stamp_icon(&mut f1, &icon_a, 68, 72, 22);
    let r1 = tracker.process_minimap_frame(&f1, &geom, 600);
    assert!(
        r1.detections.iter().any(|d| d.hero_id == Some(109)),
        "must detect cyan-arrow enemy without neon red"
    );
    assert!(tracker.enemies[&109].visible_now);
    assert_eq!(tracker.enemies[&109].missing_secs, 0.0);
    let first_uv = tracker.enemies[&109].last_seen_uv.expect("last_seen_uv");

    // Frames 2..8: Enemy disappears into fog -> missing timer climbs to 18s
    for step in 1..=7 {
        tracker.process_minimap_frame(&bg, &geom, 600 + step * 3);
    }
    assert!(!tracker.enemies[&109].visible_now);
    assert!(tracker.enemies[&109].missing_secs >= 15.0);
    assert_eq!(tracker.enemies[&109].last_seen_uv, Some(first_uv));

    // Frame 9 (t=624): Enemy reappears all the way across the map (bottom-right, >8000u away!)
    // with PINK player color (no neon red) AND standing next to green ally creeps!
    let mut f9 = bg.clone();
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            f9.put_pixel(
                (234 + dx) as u32,
                (212 + dy) as u32,
                Rgba([40, 240, 60, 255]),
            );
        }
    }
    draw_arrow_halo(&mut f9, 220, 216, 14, Rgba([254, 134, 194, 255]));
    stamp_icon(&mut f9, &icon_a, 220, 216, 22);
    let r9 = tracker.process_minimap_frame(&f9, &geom, 624);
    assert!(
        r9.detections.iter().any(|d| d.hero_id == Some(109)),
        "must immediately detect reappearance across the map without teleport penalty"
    );
    assert!(tracker.enemies[&109].visible_now);
    assert_eq!(tracker.enemies[&109].missing_secs, 0.0);
    let new_uv = tracker.enemies[&109].last_seen_uv.expect("updated uv");
    assert!(new_uv[0] > 0.65 && new_uv[1] > 0.65);
}

#[test]
fn detects_smaller_scale_enemy_with_white_camera_box_occlusion() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([24, 28, 34, 255]));
    let icon_a = make_distinct_icon(1);
    let icon_b = make_distinct_icon(3);
    let matcher =
        MinimapIconMatcher::from_in_memory_icons(&[(74, icon_a.clone()), (86, icon_b.clone())]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        None,
        &geom,
        Some(bg.clone()),
    );
    tracker.set_live_hud_projection(true);

    // Stamp enemy #74 at smaller 18px scale (default 24px) AND draw a 2px white camera border
    // line slicing directly through the icon face!
    let mut frame = bg.clone();
    draw_arrow_halo(&mut frame, 144, 140, 12, Rgba([245, 45, 45, 255]));
    stamp_icon(&mut frame, &icon_a, 144, 140, 18);
    for x in 110..=180u32 {
        frame.put_pixel(x, 140, Rgba([250, 250, 250, 255]));
        frame.put_pixel(x, 141, Rgba([248, 248, 248, 255]));
    }

    let res = tracker.process_minimap_frame(&frame, &geom, 700);
    assert!(
        res.detections.iter().any(|d| d.hero_id == Some(74)),
        "must recover smaller-scale enemy icon crossed by white camera box border"
    );
}

#[test]
fn rejects_ally_hero_icon_while_accepting_enemy_near_green_creeps() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 30, 34, 255]));
    let enemy_icon = make_distinct_icon(1);
    let ally_icon = make_distinct_icon(2);
    let matcher = MinimapIconMatcher::from_in_memory_icons(&[(14, enemy_icon.clone())]);
    let ally_matcher = MinimapIconMatcher::from_in_memory_icons(&[(48, ally_icon.clone())]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        Some(22.0),
        &geom,
        Some(bg.clone()),
    );
    tracker.set_live_hud_projection(true);
    tracker.set_ally_matcher_for_test(ally_matcher);

    let mut frame = bg.clone();
    // Ally hero at (80, 180) with green halo
    draw_arrow_halo(&mut frame, 80, 180, 14, Rgba([40, 235, 65, 255]));
    stamp_icon(&mut frame, &ally_icon, 80, 180, 22);
    // Enemy hero at (180, 120) fighting right next to green ally creeps (no red arrow!)
    for dy in -3i32..=3 {
        for dx in -3i32..=3 {
            frame.put_pixel(
                (194 + dx) as u32,
                (120 + dy) as u32,
                Rgba([40, 240, 60, 255]),
            );
            frame.put_pixel(
                (180 + dx) as u32,
                (134 + dy) as u32,
                Rgba([40, 240, 60, 255]),
            );
        }
    }
    stamp_icon(&mut frame, &enemy_icon, 180, 120, 22);

    let res = tracker.process_minimap_frame(&frame, &geom, 800);
    assert_eq!(res.detections.len(), 1, "expected only the enemy hero");
    assert_eq!(res.detections[0].hero_id, Some(14));
    let px = MapOverviewBounds::overview_uv_to_block_uv(
        res.detections[0].uv[0],
        res.detections[0].uv[1],
    )[0] * 288.0;
    assert!((px - 180.0).abs() <= 4.0, "detected at wrong x={px}");
}

#[test]
fn detects_green_radiant_enemy_in_spectator_dire_mode() {
    let mut geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 30, 34, 255]));
    let mut frame = bg.clone();
    // Draw Radiant T1 green & Dire T1 red (Watch Live / Spectator polarity)
    for t in &geom.towers {
        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(t.uv[0], t.uv[1]);
        let tx = (bu * 287.0).round() as i32;
        let ty = (bv * 287.0).round() as i32;
        let col = if t.side == Side::Radiant {
            Rgba([35, 235, 55, 255])
        } else {
            Rgba([240, 40, 40, 255])
        };
        for dy in -3..=3 {
            for dx in -3..=3 {
                frame.put_pixel((tx + dx) as u32, (ty + dy) as u32, col);
            }
        }
    }
    let rad_enemy_icon = make_distinct_icon(3);
    draw_arrow_halo(&mut frame, 96, 192, 14, Rgba([35, 235, 55, 255]));
    stamp_icon(&mut frame, &rad_enemy_icon, 96, 192, 22);

    let matcher = MinimapIconMatcher::from_in_memory_icons(&[(48, rad_enemy_icon)]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Dire,
        matcher,
        MinimapVisualMode::HeroIcons,
        Some(22.0),
        &geom,
        Some(bg),
    );
    tracker.set_live_hud_projection(true);
    let res = tracker.process_minimap_frame(&frame, &geom, 500);
    assert!(
        res.detections.iter().any(|d| d.hero_id == Some(48)),
        "must detect green-halo Radiant enemy when ally_side=Dire in Watch Live polarity"
    );
    let _ = &mut geom;
}

#[test]
#[ignore = "uses real extracted local Dota 2 7.42a assets to verify 0 FP + 5/5 player-color recall"]
fn real_742a_player_color_reappearance_and_zero_false_positives() {
    let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a map");
    let bg_path = crate::config::AppConfig::cache_dir()
        .join(format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png"));
    let raw_bg = image::open(&bg_path)
        .expect("load minimal backdrop")
        .to_rgba8();

    // Crop exact #minimap_block slice at 288x288 to mirror live Dota 2 capture 1:1
    let bw = raw_bg.width() as f32;
    let bh = raw_bg.height() as f32;
    let x0 = ((-MapOverviewBounds::MINIMAP_BLOCK_OFFSET_U
        / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE)
        * bw)
        .round() as u32;
    let y0 = ((-MapOverviewBounds::MINIMAP_BLOCK_OFFSET_V
        / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE)
        * bh)
        .round() as u32;
    let cw = ((1.0 / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE) * bw).round() as u32;
    let ch = ((1.0 / MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE) * bh).round() as u32;
    let lit_bg = resize(
        &crop_imm(&raw_bg, x0, y0, cw, ch).to_image(),
        288,
        288,
        FilterType::Triangle,
    );

    // Simulate realistic fog-of-war minimap (~0.44x dimmed terrain + white camera box + towers)
    let mut fog_base = lit_bg.clone();
    for p in fog_base.pixels_mut() {
        p[0] = (p[0] as f32 * 0.44) as u8;
        p[1] = (p[1] as f32 * 0.44) as u8;
        p[2] = (p[2] as f32 * 0.44) as u8;
    }
    for t in &geom.towers {
        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(t.uv[0], t.uv[1]);
        let tx = (bu * 287.0).round() as i32;
        let ty = (bv * 287.0).round() as i32;
        let col = if t.side == Side::Radiant {
            Rgba([35, 225, 55, 255])
        } else {
            Rgba([235, 40, 40, 255])
        };
        for dy in -2..=2 {
            for dx in -2..=2 {
                let fx = (tx + dx).clamp(0, 287) as u32;
                let fy = (ty + dy).clamp(0, 287) as u32;
                fog_base.put_pixel(fx, fy, col);
            }
        }
    }
    // White camera viewport outline
    for x in 120..=170u32 {
        fog_base.put_pixel(x, 125, Rgba([248, 248, 248, 255]));
        fog_base.put_pixel(x, 155, Rgba([248, 248, 248, 255]));
    }
    for y in 125..=155u32 {
        fog_base.put_pixel(120, y, Rgba([248, 248, 248, 255]));
        fog_base.put_pixel(170, y, Rgba([248, 248, 248, 255]));
    }

    // Exact enemy & ally rosters from user's live match:
    // Enemies: TB(109), Invoker(74), Pudge(14), Rubick(86), Silencer(75)
    // Allies:  Luna(48), Brood(61), Magnus(97), DarkWillow(119), Muerta(138)
    let enemies = [109u32, 74, 14, 86, 75];
    let allies = [48u32, 61, 97, 119, 138];
    let enemy_paths = vpk::load_minimap_icon_paths_for_heroes(&enemies);
    let ally_paths = vpk::load_minimap_icon_paths_for_heroes(&allies);

    // Stamp all 5 allied heroes onto fog_base with green arrows
    let ally_spots = [
        (48u32, 74i32, 224i32),
        (61, 140, 150),
        (97, 110, 185),
        (119, 60, 140),
        (138, 190, 232),
    ];
    for &(aid, ax, ay) in &ally_spots {
        let icon = image::open(&ally_paths[&aid][0])
            .expect("open ally icon")
            .to_rgba8();
        draw_arrow_halo(&mut fog_base, ax, ay, 13, Rgba([35, 235, 60, 255]));
        stamp_icon(&mut fog_base, &icon, ax, ay, 20);
    }

    let mut tracker = MinimapTracker::new(
        Side::Radiant,
        &enemies,
        MinimapVisualMode::HeroIcons,
        None,
        &geom,
        Some(&bg_path),
    );
    tracker.set_ally_hero_ids(&allies);

    // Phase A: 0 enemies visible -> MUST have 0 false positives!
    let t0 = Instant::now();
    let empty_res = tracker.process_minimap_frame(&fog_base, &geom, 500);
    let empty_ms = t0.elapsed().as_secs_f32() * 1000.0;
    println!(
        "Real 7.42a Empty Fog Test ({empty_ms:.2}ms): detections={}",
        empty_res.detections.len()
    );
    for d in &empty_res.detections {
        println!("  UNEXPECTED FP: {:?}", d);
    }
    assert_eq!(
        empty_res.detections.len(),
        0,
        "fogged minimap with 5 allies + towers + camera box must produce 0 false positives"
    );

    // Phase B: All 5 enemies visible at 20px with dota_minimap_simple_colors=false (player colors!)
    let mut live_frame = fog_base.clone();
    let enemy_spots = [
        (109u32, 222i32, 68i32, Rgba([254, 134, 194, 255])), // Pink
        (74u32, 154i32, 126i32, Rgba([161, 180, 71, 255])),  // Olive
        (14u32, 88i32, 68i32, Rgba([101, 217, 247, 255])),   // Light Blue
        (86u32, 224i32, 158i32, Rgba([0, 131, 33, 255])),    // Dark Green
        (75u32, 196i32, 108i32, Rgba([164, 105, 0, 255])),   // Brown
    ];
    for &(eid, ex, ey, pcol) in &enemy_spots {
        let icon = image::open(&enemy_paths[&eid][0])
            .expect("open enemy icon")
            .to_rgba8();
        draw_arrow_halo(&mut live_frame, ex, ey, 13, pcol);
        stamp_icon(&mut live_frame, &icon, ex, ey, 20);
    }
    let t1 = Instant::now();
    let live_res = tracker.process_minimap_frame(&live_frame, &geom, 510);
    let live_ms = t1.elapsed().as_secs_f32() * 1000.0;
    println!(
        "Real 7.42a 5-Enemy Player-Color Test ({live_ms:.2}ms): detected {}/5",
        live_res.detections.len()
    );
    for d in &live_res.detections {
        println!(
            "  DETECTED #{:?} conf={:.3} uv=({:.3},{:.3})",
            d.hero_id, d.confidence, d.uv[0], d.uv[1]
        );
    }
    assert_eq!(
        live_res.detections.len(),
        5,
        "must detect all 5 enemies with player-colored arrows and 20px icon scale"
    );

    // Phase C: Warm steady-state frame (calibrated scale + cached backdrop) + full vanish/reappear
    let t2 = Instant::now();
    let warm_res = tracker.process_minimap_frame(&live_frame, &geom, 511);
    let warm_ms = t2.elapsed().as_secs_f32() * 1000.0;
    println!(
        "Real 7.42a Warm Steady-State ({warm_ms:.2}ms, cal_px={:?}): detected {}/5",
        tracker.calibrated_icon_px,
        warm_res.detections.len()
    );
    for d in &warm_res.detections {
        println!("  WARM #{:?} conf={:.3}", d.hero_id, d.confidence);
    }
    assert_eq!(warm_res.detections.len(), 5);

    // Phase D: Vanish all 5 enemies into fog -> static 10 Hz probe must be <1ms & 0 FP;
    // then 1-frame Watcher/wave flash of Silencer (#75) across the map MUST be caught!
    for step in 1..=5 {
        tracker.process_minimap_frame(&fog_base, &geom, 515 + step * 3);
    }
    assert!(!tracker.enemies[&75].visible_now);
    let old_silencer_uv = tracker.enemies[&75].last_seen_uv.expect("old silencer uv");

    // Static 10 Hz probe (nothing changed) -> early-exit <1ms, changed=false
    let t_idle = Instant::now();
    let idle_changed = tracker.probe_brief_enemy_flashes(&fog_base, &geom, 531);
    let idle_ms = t_idle.elapsed().as_secs_f32() * 1000.0;
    println!("Real 7.42a 10Hz Static Flash Probe ({idle_ms:.2}ms): changed={idle_changed}");
    assert!(!idle_changed);

    // Single-frame flash of Silencer (#75) on bottom-left Watcher (86, 214) with cyan Watcher +
    // green ally creeps nearby!
    let mut flash_frame = fog_base.clone();
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            flash_frame.put_pixel(
                (96 + dx) as u32,
                (214 + dy) as u32,
                Rgba([40, 235, 65, 255]),
            );
            flash_frame.put_pixel(
                (86 + dx) as u32,
                (206 + dy) as u32,
                Rgba([80, 215, 255, 255]),
            );
        }
    }
    let sil_icon = image::open(&enemy_paths[&75][0])
        .expect("open silencer")
        .to_rgba8();
    draw_arrow_halo(&mut flash_frame, 86, 214, 13, Rgba([164, 105, 0, 255]));
    stamp_icon(&mut flash_frame, &sil_icon, 86, 214, 20);

    let t_flash = Instant::now();
    let flash_changed = tracker.probe_brief_enemy_flashes(&flash_frame, &geom, 532);
    let flash_ms = t_flash.elapsed().as_secs_f32() * 1000.0;
    let new_sil_uv = tracker.enemies[&75].last_seen_uv.expect("new silencer uv");
    println!(
        "Real 7.42a 10Hz 1-Frame Watcher Flash ({flash_ms:.2}ms): changed={flash_changed} vis={} uv=({:.3},{:.3}) old=({:.3},{:.3})",
        tracker.enemies[&75].visible_now,
        new_sil_uv[0],
        new_sil_uv[1],
        old_silencer_uv[0],
        old_silencer_uv[1]
    );
    assert!(
        flash_changed,
        "must catch 1-frame Watcher/wave flash immediately"
    );
    assert!(tracker.enemies[&75].visible_now);
    assert!(new_sil_uv[0] < 0.45 && new_sil_uv[1] > 0.65);
}

#[test]
fn extracts_icon_arrow_heading_across_compass_directions_and_freezes_in_fog() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([22, 26, 32, 255]));
    let icon_a = make_distinct_icon(1);
    let matcher = MinimapIconMatcher::from_in_memory_icons(&[(31, icon_a.clone())]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        Some(22.0),
        &geom,
        Some(bg.clone()),
    );
    tracker.set_live_hud_projection(true);

    // Draw an icon at (144, 144) with a symmetric thin ring (r=11..12) plus a triangular
    // protruding arrowhead pointing in arbitrary world direction `(wx, wy)` (note image dy = -wy!).
    let draw_headed_icon =
        |img: &mut RgbaImage, cx: i32, cy: i32, wx: f32, wy: f32, col: Rgba<u8>| {
            draw_arrow_halo(img, cx, cy, 12, col);
            let dir_x = wx;
            let dir_y = -wy; // world +y (North) -> image -y (up)
            let perp_x = -dir_y;
            let perp_y = dir_x;
            for step in 13..=24 {
                let frac = (step - 13) as f32 / 11.0;
                let half_w = ((1.0 - frac) * 4.5).max(0.6);
                let bw = half_w.ceil() as i32;
                for off in -bw..=bw {
                    let px = (cx as f32 + dir_x * step as f32 + perp_x * off as f32).round() as i32;
                    let py = (cy as f32 + dir_y * step as f32 + perp_y * off as f32).round() as i32;
                    if px >= 0 && py >= 0 && px < img.width() as i32 && py < img.height() as i32 {
                        img.put_pixel(px as u32, py as u32, col);
                    }
                }
            }
            stamp_icon(img, &icon_a, cx, cy, 22);
        };

    // Test North-West, South-West, East, and South world headings (checking exact Y-axis flip!)
    let d45 = std::f32::consts::FRAC_1_SQRT_2;
    let dirs: [(f32, f32); 4] = [(-d45, d45), (-d45, -d45), (1.0, 0.0), (0.0, -1.0)];
    for (idx, &(wx, wy)) in dirs.iter().enumerate() {
        let mut frame = bg.clone();
        let col = if idx % 2 == 0 {
            Rgba([245, 42, 42, 255]) // simple team red
        } else {
            Rgba([101, 217, 247, 255]) // Dire player cyan
        };
        draw_headed_icon(&mut frame, 144, 144, wx, wy, col);
        let res = tracker.process_minimap_frame(&frame, &geom, 500 + idx as i32 * 5);
        let det = res
            .detections
            .iter()
            .find(|d| d.hero_id == Some(31))
            .expect("should detect headed enemy icon");
        let [hx, hy] = det
            .facing_world
            .expect("should extract minimap arrow heading");
        let cos_sim = hx * wx + hy * wy;
        assert!(
            cos_sim > 0.90,
            "heading mismatch for world ({wx:.2},{wy:.2}): got ({hx:.2},{hy:.2}), cos={cos_sim:.3}"
        );
        assert!(det.facing_confidence >= 0.45);
    }

    // Now enemy vanishes into fog: last heading (South = (0, -1)) MUST remain frozen!
    let frozen_before = tracker.enemies[&31]
        .last_facing_world
        .expect("heading before fog");
    for step in 1..=8 {
        tracker.process_minimap_frame(&bg, &geom, 520 + step * 2);
    }
    assert!(!tracker.enemies[&31].visible_now);
    assert_eq!(tracker.enemies[&31].last_facing_world, Some(frozen_before));
    assert!(tracker.enemies[&31].last_seen_uv.is_some());
}

#[test]
fn dark_alive_portrait_is_not_falsely_marked_dead_and_erasing_ghost() {
    // Dark-toned alive portrait (like Lich/Razor) with dark background + subtle colored accents
    let mut dark_alive = RgbaImage::from_pixel(40, 24, Rgba([28, 34, 46, 255]));
    for y in 6..18 {
        for x in 12..28 {
            dark_alive.put_pixel(x, y, Rgba([40, 95, 130, 255]));
        }
    }
    assert!(
        !is_portrait_desaturated_dead(&dark_alive),
        "dark colored alive portrait must not be misclassified as dead grayscale"
    );
    let dead_gray = RgbaImage::from_pixel(40, 24, Rgba([58, 60, 62, 255]));
    assert!(is_portrait_desaturated_dead(&dead_gray));
}

#[test]
fn visible_hero_continuity_blocks_single_frame_cross_map_ping_pong() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([24, 28, 34, 255]));
    let icon_sven = make_distinct_icon(2);
    let matcher = MinimapIconMatcher::from_in_memory_icons(&[(18, icon_sven.clone())]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        Some(22.0),
        &geom,
        Some(bg.clone()),
    );
    tracker.set_live_hud_projection(true);

    // Frame 1: Sven clearly visible at bottom-right (220, 220)
    let mut f1 = bg.clone();
    draw_arrow_halo(&mut f1, 220, 220, 14, Rgba([245, 42, 42, 255]));
    stamp_icon(&mut f1, &icon_sven, 220, 220, 22);
    let r1 = tracker.process_minimap_frame(&f1, &geom, 800);
    assert_eq!(r1.detections.len(), 1);
    let bot_right_uv = tracker.enemies[&18].last_seen_uv.expect("sven uv");
    assert!(bot_right_uv[0] > 0.65 && bot_right_uv[1] > 0.65);

    // Frame 2: Sudden 1-frame cross-map blip at top-left (60, 60) while bottom-right vanished
    // -> MUST NOT immediately teleport Sven to top-left on 1 single frame!
    let mut f2 = bg.clone();
    draw_arrow_halo(&mut f2, 60, 60, 14, Rgba([245, 42, 42, 255]));
    stamp_icon(&mut f2, &icon_sven, 60, 60, 22);
    let r2 = tracker.process_minimap_frame(&f2, &geom, 801);
    assert!(
        r2.detections.is_empty(),
        "single-frame sudden cross-map jump must wait for 2-frame confirmation"
    );
    assert_eq!(tracker.enemies[&18].last_seen_uv, Some(bot_right_uv));

    // Frame 3: Genuine TP stays at top-left on consecutive 2nd frame -> confirms cleanly!
    let r3 = tracker.process_minimap_frame(&f2, &geom, 801);
    assert_eq!(r3.detections.len(), 1);
    let new_uv = tracker.enemies[&18].last_seen_uv.expect("confirmed tp uv");
    assert!(new_uv[0] < 0.35 && new_uv[1] < 0.35);
}

#[test]
fn single_frame_brief_flash_at_watcher_or_wave_updates_ghost_immediately() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([24, 28, 34, 255]));
    let icon_a = make_distinct_icon(1);
    let icon_b = make_distinct_icon(2);
    let ally_icon = make_distinct_icon(3);
    let matcher =
        MinimapIconMatcher::from_in_memory_icons(&[(109, icon_a.clone()), (75, icon_b.clone())]);
    let ally_matcher = MinimapIconMatcher::from_in_memory_icons(&[(48, ally_icon)]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        Some(22.0),
        &geom,
        Some(bg.clone()),
    );
    tracker.set_live_hud_projection(true);
    tracker.set_ally_matcher_for_test(ally_matcher);

    // Frame 1 (t=600): Enemy #109 seen in top-left (68, 72)
    let mut f1 = bg.clone();
    draw_arrow_halo(&mut f1, 68, 72, 14, Rgba([254, 134, 194, 255]));
    stamp_icon(&mut f1, &icon_a, 68, 72, 22);
    let r1 = tracker.process_minimap_frame(&f1, &geom, 600);
    assert_eq!(r1.detections.len(), 1);
    let old_uv = tracker.enemies[&109].last_seen_uv.expect("old top-left uv");
    assert!(old_uv[0] < 0.35 && old_uv[1] < 0.35);

    // Enemy disappears into fog for 20s -> ghost anchored at top-left
    for step in 1..=4 {
        tracker.process_minimap_frame(&bg, &geom, 600 + step * 5);
    }
    assert!(!tracker.enemies[&109].visible_now);
    assert_eq!(tracker.enemies[&109].last_seen_uv, Some(old_uv));

    // SINGLE 100ms FLASH at bottom-right Watcher / creep wave (218, 212) with a cyan
    // Watcher eye + green ally creep cluster touching the icon edge!
    let mut flash = bg.clone();
    for dy in -3i32..=3 {
        for dx in -3i32..=3 {
            flash.put_pixel(
                (230 + dx) as u32,
                (212 + dy) as u32,
                Rgba([35, 240, 60, 255]),
            );
        }
    }
    draw_arrow_halo(&mut flash, 218, 212, 14, Rgba([0, 131, 33, 255])); // Dark Green Dire arrow
    stamp_icon(&mut flash, &icon_a, 218, 212, 22);
    // Cyan Watcher eye touching upper-left face corner
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            flash.put_pixel(
                (211 + dx) as u32,
                (206 + dy) as u32,
                Rgba([75, 215, 255, 255]),
            );
        }
    }

    let changed = tracker.probe_brief_enemy_flashes(&flash, &geom, 621);
    assert!(
        changed,
        "10Hz flash probe must catch single-frame Watcher/wave flash"
    );
    assert!(tracker.enemies[&109].visible_now);
    let flashed_uv = tracker.enemies[&109]
        .last_seen_uv
        .expect("updated watcher uv");
    assert!(
        flashed_uv[0] > 0.65 && flashed_uv[1] > 0.65,
        "ghost anchor must move immediately to Watcher/wave spot, got {flashed_uv:?}"
    );

    // Immediately vanishes on next frames (even leaving a red captured Watcher dot behind!)
    let mut post_watcher = bg.clone();
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            post_watcher.put_pixel(
                (218 + dx) as u32,
                (212 + dy) as u32,
                Rgba([235, 40, 40, 255]),
            );
        }
    }
    let mut flipped_to_ghost = false;
    for step in 1..=3 {
        if tracker.probe_brief_enemy_flashes(&post_watcher, &geom, 621 + step) {
            flipped_to_ghost = true;
        }
    }
    assert!(
        flipped_to_ghost && !tracker.enemies[&109].visible_now,
        "brief flash must flip quickly back to a map ghost (<=3 frames) even over a captured Watcher icon"
    );
    assert_eq!(tracker.enemies[&109].last_seen_uv, Some(flashed_uv));
}

#[test]
fn white_camera_box_sweep_does_not_trigger_false_flash_probe() {
    let geom = make_synthetic_geom();
    let bg = RgbaImage::from_pixel(288, 288, Rgba([26, 30, 36, 255]));
    let icon_a = make_distinct_icon(1);
    let matcher = MinimapIconMatcher::from_in_memory_icons(&[(109, icon_a.clone())]);
    let mut tracker = MinimapTracker::with_matcher(
        Side::Radiant,
        matcher,
        MinimapVisualMode::HeroIcons,
        Some(22.0),
        &geom,
        Some(bg.clone()),
    );
    tracker.set_live_hud_projection(true);

    // Establish initial ghost at (70, 70)
    let mut f1 = bg.clone();
    draw_arrow_halo(&mut f1, 70, 70, 14, Rgba([245, 42, 42, 255]));
    stamp_icon(&mut f1, &icon_a, 70, 70, 22);
    tracker.process_minimap_frame(&f1, &geom, 500);
    for step in 1..=4 {
        tracker.process_minimap_frame(&bg, &geom, 500 + step * 3);
    }
    assert!(!tracker.enemies[&109].visible_now);
    let ghost_uv = tracker.enemies[&109].last_seen_uv.expect("ghost uv");

    // Sweep white camera box across empty fog
    let mut cam_frame = bg.clone();
    for x in 150..=210u32 {
        cam_frame.put_pixel(x, 140, Rgba([245, 245, 245, 255]));
        cam_frame.put_pixel(x, 180, Rgba([245, 245, 245, 255]));
    }
    for y in 140..=180u32 {
        cam_frame.put_pixel(150, y, Rgba([245, 245, 245, 255]));
        cam_frame.put_pixel(210, y, Rgba([245, 245, 245, 255]));
    }
    let changed = tracker.probe_brief_enemy_flashes(&cam_frame, &geom, 515);
    assert!(
        !changed,
        "white camera box movement must not trigger false flash"
    );
    assert!(!tracker.enemies[&109].visible_now);
    assert_eq!(tracker.enemies[&109].last_seen_uv, Some(ghost_uv));
}

#[test]
fn fog_boundary_edge_reports_zero_foreground_while_real_icon_stays_high() {
    // Minimal backdrop cyan-grey terrain [84, 114, 122]
    let bg = RgbaImage::from_pixel(288, 288, Rgba([84, 114, 122, 255]));
    // Construct a high-contrast Fog-of-War edge right through (100, 120):
    // left half lit (1.08x), right half fogged (0.38x)
    let mut mm = bg.clone();
    for y in 0..288u32 {
        for x in 0..288u32 {
            let scale = if x < 100 { 1.08f32 } else { 0.38f32 };
            mm.put_pixel(
                x,
                y,
                Rgba([
                    (84.0 * scale) as u8,
                    (114.0 * scale) as u8,
                    (122.0 * scale) as u8,
                    255,
                ]),
            );
        }
    }
    let edge_fg =
        patch_foreground_change_ratio(&mm, Some(&bg), 100.0, 120.0, 24.0).expect("edge fg ratio");
    assert!(
        edge_fg < 0.05,
        "empty fog-of-war boundary edge must have near-zero fg_ratio, got {edge_fg:.3}"
    );

    // Stamping a real hero icon across that same fog edge must still exceed 0.70!
    let icon = make_distinct_icon(2);
    stamp_icon(&mut mm, &icon, 100, 120, 24);
    let hero_fg =
        patch_foreground_change_ratio(&mm, Some(&bg), 100.0, 120.0, 24.0).expect("hero fg ratio");
    assert!(
        hero_fg >= 0.70,
        "real hero icon over fog edge must retain high fg_ratio, got {hero_fg:.3}"
    );
}

#[test]
fn green_ally_arrow_aa_skirt_does_not_spoof_dire_player_color_ring() {
    let bg = RgbaImage::from_pixel(288, 288, Rgba([40, 52, 58, 255]));
    let mut mm = bg.clone();
    // Bright green ally halo at r=14..16 plus anti-aliased dark-green skirt at r=17..19
    // matching Dire Dark Green [0, 131, 33] closely
    draw_arrow_halo(&mut mm, 120, 140, 15, Rgba([35, 235, 60, 255]));
    for dy in -19i32..=19 {
        for dx in -19i32..=19 {
            let d2 = dx * dx + dy * dy;
            if (270..=361).contains(&d2) {
                mm.put_pixel(
                    (120 + dx) as u32,
                    (140 + dy) as u32,
                    Rgba([16, 132, 38, 255]),
                );
            }
        }
    }
    let (a_ring, e_ring, p_ring) =
        sample_halo_counts(&mm, Some(&bg), 120.0, 140.0, 24.0, Side::Dire, true);
    assert!(
        a_ring >= 16,
        "expected strong green ally ring, got {a_ring}"
    );
    assert_eq!(e_ring, 0);
    assert_eq!(
        p_ring, 0,
        "green ally AA skirt must not spoof Dire player_color_ring, got {p_ring}"
    );

    // By contrast, a genuine Dire Dark Green player-color enemy (no bright green ally halo)
    // must still register full player_color_ring!
    let mut mm_enemy = bg.clone();
    draw_arrow_halo(&mut mm_enemy, 180, 120, 14, Rgba([0, 131, 33, 255]));
    let (ea_ring, ee_ring, ep_ring) =
        sample_halo_counts(&mm_enemy, Some(&bg), 180.0, 120.0, 24.0, Side::Dire, true);
    assert_eq!(ea_ring, 0);
    assert_eq!(ee_ring, 0);
    assert!(
        ep_ring >= 15,
        "genuine Dire Dark Green enemy arrow must still count in player_color_ring, got {ep_ring}"
    );
}

#[test]
fn backdrop_shift_calibration_recovers_offset_and_skips_dark_frames() {
    // Textured non-uniform terrain pattern with neutral low-saturation colors
    let mut base = RgbaImage::new(288, 288);
    for y in 0..288u32 {
        for x in 0..288u32 {
            let stripe = (((x / 18) + (y / 22)) % 2) as u8;
            let diag = if (x as i32 - y as i32).abs() < 16 {
                1u8
            } else {
                0u8
            };
            let r = 55 + stripe * 32 + diag * 18;
            let g = 70 + stripe * 28 + diag * 14;
            let b = 82 + stripe * 22 + diag * 20;
            base.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    // Exact unshifted fogged frame -> (0, 0)
    let mut exact_fog = base.clone();
    for p in exact_fog.pixels_mut() {
        p[0] = (p[0] as f32 * 0.48) as u8;
        p[1] = (p[1] as f32 * 0.48) as u8;
        p[2] = (p[2] as f32 * 0.48) as u8;
    }
    assert_eq!(calibrate_backdrop_xy_shift(&exact_fog, &base), Some((0, 0)));

    // Shifted by (+4, +5) under partial fog -> recovers (4, 5)
    let shifted = shift_image_clamped(&exact_fog, 4, 5);
    assert_eq!(calibrate_backdrop_xy_shift(&shifted, &base), Some((4, 5)));

    // Dark alt-tab desktop frame -> returns None (defers calibration)
    let dark = RgbaImage::from_pixel(288, 288, Rgba([6, 6, 8, 255]));
    assert_eq!(calibrate_backdrop_xy_shift(&dark, &base), None);
}

#[test]
fn neural_onnx_detects_real_vpk_heroes_and_benchmarks_vs_legacy_zncc() {
    let geom = make_synthetic_geom();
    // Use 5 real local VPK enemy icons + 5 ally icons (gracefully skip if VPK not extracted)
    let enemy_ids = [1u32, 2, 7, 11, 14];
    let ally_ids = [5u32, 8, 17, 25, 44];
    let enemy_matcher_nn = MinimapIconMatcher::load_for_enemies(&enemy_ids);
    if enemy_matcher_nn.raw_icons().len() < 5 {
        return;
    }
    let enemy_matcher_zncc = MinimapIconMatcher::load_for_enemies(&enemy_ids);

    let bg_path =
        crate::config::AppConfig::cache_dir().join(format!("map_overview_{TARGET_DOTA_PATCH}.png"));
    let bg = image::open(&bg_path)
        .map(|im| resize(&im.to_rgba8(), 256, 256, FilterType::Triangle))
        .unwrap_or_else(|_| RgbaImage::from_pixel(256, 256, Rgba([28, 34, 38, 255])));

    // Build a challenging 5-enemy scene: 2 isolated + 3 tightly clumped in a teamfight
    // alongside 3 allied heroes with green halos
    let mut frame = bg.clone();
    for p in frame.pixels_mut() {
        p[0] = (p[0] as f32 * 0.58) as u8;
        p[1] = (p[1] as f32 * 0.58) as u8;
        p[2] = (p[2] as f32 * 0.58) as u8;
    }
    let placements: [(u32, i32, i32); 5] = [
        (1, 56, 72),    // isolated top-left
        (2, 198, 184),  // isolated bot-right
        (7, 122, 124),  // teamfight clump A
        (11, 136, 132), // teamfight clump B (~16px overlap)
        (14, 116, 140), // teamfight clump C (~17px overlap)
    ];
    for &(hid, cx, cy) in &placements {
        if let Some((_, icon)) = enemy_matcher_nn
            .raw_icons()
            .iter()
            .find(|(id, _)| *id == hid)
        {
            draw_arrow_halo(&mut frame, cx, cy, 12, Rgba([235, 48, 42, 255]));
            stamp_icon(&mut frame, icon, cx, cy, 22);
        }
    }
    let ally_matcher_tmp = MinimapIconMatcher::load_for_enemies(&ally_ids);
    let ally_spots = [(5u32, 94, 152), (8, 152, 110), (17, 174, 68)];
    for &(hid, cx, cy) in &ally_spots {
        if let Some((_, icon)) = ally_matcher_tmp
            .raw_icons()
            .iter()
            .find(|(id, _)| *id == hid)
        {
            draw_arrow_halo(&mut frame, cx, cy, 12, Rgba([40, 230, 62, 255]));
            stamp_icon(&mut frame, icon, cx, cy, 22);
        }
    }

    let mut tr_nn = MinimapTracker::with_matcher(
        Side::Radiant,
        enemy_matcher_nn,
        MinimapVisualMode::HeroIcons,
        None,
        &geom,
        Some(bg.clone()),
    );
    tr_nn.set_detector_backend(MinimapDetectorBackend::NeuralOnnx);
    tr_nn.set_ally_hero_ids(&ally_ids);
    tr_nn.set_ally_core_ids(&[8, 17]);

    let mut tr_zncc = MinimapTracker::with_matcher(
        Side::Radiant,
        enemy_matcher_zncc,
        MinimapVisualMode::HeroIcons,
        None,
        &geom,
        Some(bg.clone()),
    );
    tr_zncc.set_detector_backend(MinimapDetectorBackend::LegacyZncc);
    tr_zncc.set_ally_hero_ids(&ally_ids);
    tr_zncc.set_ally_core_ids(&[8, 17]);

    // Warmup 1 frame then time 5 frames (and inspect neural peak breakdown)
    let eng = NeuralMinimapEngine::global().expect("neural engine");
    let td0 = Instant::now();
    let peaks_dbg = eng
        .detect_peaks(&frame, Some(&bg), 0.16, 24)
        .expect("peaks");
    let det_only_ms = td0.elapsed().as_secs_f64() * 1000.0;
    let te0 = Instant::now();
    for p in &peaks_dbg {
        let _ = eng.encode_minimap_crop(&frame, p.cx, p.cy, p.icon_px);
    }
    let enc_all_ms = te0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Neural Timing Split] detector={det_only_ms:.2}ms | encoder({} crops)={enc_all_ms:.2}ms",
        peaks_dbg.len()
    );
    for p in &peaks_dbg {
        println!(
            "  peak cx={:.1} cy={:.1} sz={:.1} hm={:.2}",
            p.cx, p.cy, p.icon_px, p.det_score
        );
    }

    let res_nn = tr_nn.process_minimap_frame(&frame, &geom, 900);
    for d in &res_nn.detections {
        println!(
            "  NN det hero={:?} px=({:.1},{:.1}) conf={:.2}",
            d.hero_id,
            d.uv[0] * 256.0,
            d.uv[1] * 256.0,
            d.confidence
        );
    }
    let t0 = Instant::now();
    for k in 1..=5 {
        let _ = tr_nn.process_minimap_frame(&frame, &geom, 900 + k);
    }
    let nn_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;

    let res_zncc = tr_zncc.process_minimap_frame(&frame, &geom, 900);
    let t1 = Instant::now();
    for k in 1..=5 {
        let _ = tr_zncc.process_minimap_frame(&frame, &geom, 900 + k);
    }
    let zncc_ms = t1.elapsed().as_secs_f64() * 1000.0 / 5.0;

    let score_dets = |dets: &[EnemyDetection]| -> (usize, usize, f32) {
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut err_sum = 0.0f32;
        for d in dets {
            let Some(hid) = d.hero_id else { continue };
            let px = d.uv[0] * 256.0;
            let py = d.uv[1] * 256.0;
            if let Some(&(_, gx, gy)) = placements.iter().find(|&&(h, _, _)| h == hid) {
                let dist = ((px - gx as f32).powi(2) + (py - gy as f32).powi(2)).sqrt();
                if dist <= 7.0 {
                    tp += 1;
                    err_sum += dist;
                } else {
                    fp += 1;
                }
            } else {
                fp += 1;
            }
        }
        (tp, fp, if tp > 0 { err_sum / tp as f32 } else { 0.0 })
    };

    let (nn_tp, nn_fp, nn_err) = score_dets(&res_nn.detections);
    let (zn_tp, zn_fp, zn_err) = score_dets(&res_zncc.detections);
    println!(
        "[A/B Benchmark] NeuralOnnx (tract-onnx): TP={nn_tp}/5 FP={nn_fp} err={nn_err:.2}px ally_cores={} latency={nn_ms:.2}ms/frame",
        res_nn.ally_core_positions.len()
    );
    println!(
        "[A/B Benchmark] LegacyZncc:              TP={zn_tp}/5 FP={zn_fp} err={zn_err:.2}px ally_cores={} latency={zncc_ms:.2}ms/frame",
        res_zncc.ally_core_positions.len()
    );

    assert!(
        nn_tp >= 4 && nn_fp == 0,
        "NeuralOnnx should recover >=4/5 enemies (incl. teamfight clump) with 0 FP, got TP={nn_tp} FP={nn_fp}"
    );
}
