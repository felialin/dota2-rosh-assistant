use super::*;
use crate::gsi::{LiveMapClockState, SelfLiveHeroState};
use crate::tactical_engine::TacticalEngine;
use image::imageops::FilterType;

#[test]
#[ignore = "live 4K screenshot audit; set ROSH_LIVE_PROBE_PNG and run with --ignored --nocapture"]
fn live_742a_full_screen_audit() {
    let png_path = std::env::var("ROSH_LIVE_PROBE_PNG")
        .expect("Set ROSH_LIVE_PROBE_PNG to a captured Dota 2 screenshot");
    let full = capture::load_image_file(std::path::Path::new(&png_path))
        .expect("Failed to load live screenshot");
    let cfg = AppConfig::load();
    let hero_db = HeroDb::load_from_cache();
    let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a geom");
    let _ = vpk::ensure_tactical_vpk_assets_extracted(&hero_db, false);
    let matcher = PortraitMatcher::load_all();

    println!(
        "=== LIVE AUDIT: {}x{} (patch {}) ===",
        full.width(),
        full.height(),
        TARGET_DOTA_PATCH
    );

    let hname = |id: u32| -> String {
        hero_db
            .heroes
            .get(&id)
            .map(|h| h.display_name().to_string())
            .unwrap_or_else(|| format!("#{id}"))
    };

    // 1. Exact 7.42a 16:9 default ingame topbar ROIs (accepting dead grayscale portraits >= 0.55)
    println!("\n--- [1] EXACT 7.42a INGAME TOPBAR ROIS ---");
    let (def_rad, def_dire) = config::default_16x9_ingame_topbar_rois();
    let mut detected_rad_ids: Vec<u32> = Vec::new();
    let mut detected_dire_ids: Vec<u32> = Vec::new();
    for (side_name, rects, is_rad) in [("Radiant", &def_rad, true), ("Dire", &def_dire, false)] {
        for (i, r) in rects.iter().enumerate() {
            let crop = capture::crop_norm(&full, *r);
            let out = matcher.match_slot(&crop, cfg.inner_crop_ratio, 0.35, 0.02);
            match out {
                MatchOutcome::Matched {
                    hero_id,
                    score,
                    margin,
                    ..
                } => {
                    if is_rad {
                        detected_rad_ids.push(hero_id);
                    } else {
                        detected_dire_ids.push(hero_id);
                    }
                    println!(
                        "  {side_name}[{i}] MATCHED #{hero_id} {} score={score:.3} margin={margin:.3}",
                        hname(hero_id)
                    );
                }
                MatchOutcome::Hovered {
                    best_score,
                    best_id: Some(hero_id),
                } if best_score >= 0.55 => {
                    if is_rad {
                        detected_rad_ids.push(hero_id);
                    } else {
                        detected_dire_ids.push(hero_id);
                    }
                    println!(
                        "  {side_name}[{i}] DEAD_MATCHED #{hero_id} {} score={best_score:.3}",
                        hname(hero_id)
                    );
                }
                MatchOutcome::Unknown {
                    best_score,
                    best_id,
                }
                | MatchOutcome::Hovered {
                    best_score,
                    best_id,
                } => {
                    let name = best_id.map(hname).unwrap_or_else(|| "?".to_string());
                    println!(
                        "  {side_name}[{i}] UNKNOWN best={best_id:?} {name} score={best_score:.3}"
                    );
                }
                MatchOutcome::Empty => println!("  {side_name}[{i}] EMPTY"),
            }
        }
    }

    // 2. Fast grid search exact 7.42a 16:9 topbar alignment on live screenshot
    println!("\n--- [2] FAST GRID SEARCH EXACT 7.42a TOPBAR ROIS ---");
    println!(
        "  Current defaults: rad[0]={:?} step={:.5} | dire[0]={:?} step={:.5}",
        cfg.tactical.ingame_radiant_topbar[0],
        cfg.tactical.ingame_radiant_topbar[1].x - cfg.tactical.ingame_radiant_topbar[0].x,
        cfg.tactical.ingame_dire_topbar[0],
        cfg.tactical.ingame_dire_topbar[1].x - cfg.tactical.ingame_dire_topbar[0].x,
    );
    let w_n = 64.0f32 / 1920.0;
    let h_n = 34.0f32 / 1080.0;
    for (side_name, base_min, base_max) in [
        ("Radiant", 0.275f32, 0.305f32),
        ("Dire", 0.540f32, 0.580f32),
    ] {
        let mut best_sum = -1.0f32;
        let mut best_cfg = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut best_hits: Vec<(usize, u32, f32, f32)> = Vec::new();
        for step_px in [62.0f32, 63.0, 64.0] {
            let st = step_px / 1920.0;
            for y_px in [0.0f32, 2.0, 4.0] {
                let yy = y_px / 1080.0;
                let mut x = base_min;
                while x <= base_max {
                    let mut sum = 0.0f32;
                    let mut hits = Vec::new();
                    for i in 0..5 {
                        let r = NormRect::new(x + i as f32 * st, yy, w_n, h_n);
                        let crop = capture::crop_norm(&full, r);
                        match matcher.match_slot(&crop, cfg.inner_crop_ratio, 0.35, 0.02) {
                            MatchOutcome::Matched {
                                hero_id,
                                score,
                                margin,
                                ..
                            } => {
                                sum += score + 0.5;
                                hits.push((i, hero_id, score, margin));
                            }
                            MatchOutcome::Unknown {
                                best_score,
                                best_id,
                            }
                            | MatchOutcome::Hovered {
                                best_score,
                                best_id,
                            } => {
                                sum += best_score;
                                hits.push((i, best_id.unwrap_or(0), best_score, 0.0));
                            }
                            MatchOutcome::Empty => {}
                        }
                    }
                    if sum > best_sum {
                        best_sum = sum;
                        best_cfg = (x, st, yy, h_n);
                        best_hits = hits;
                    }
                    x += 0.003;
                }
            }
        }
        println!(
            "  BEST {side_name}: start_x={:.5} ({:.1}px@1080p) step={:.5} ({:.1}px) y={:.5} h={:.5} sum={:.3}",
            best_cfg.0,
            best_cfg.0 * 1920.0,
            best_cfg.1,
            best_cfg.1 * 1920.0,
            best_cfg.2,
            best_cfg.3,
            best_sum
        );
        for (i, hid, sc, mg) in &best_hits {
            println!(
                "    slot[{i}]: #{hid} {} score={sc:.3} margin={mg:.3}",
                hname(*hid)
            );
        }
    }

    // 3. Minimap alignment & hero icon detection audit
    println!("\n--- [3] MINIMAP ALIGNMENT & HERO ICON DETECTION ---");
    let backdrop_path =
        AppConfig::cache_dir().join(format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png"));
    let backdrop_opt = backdrop_path.exists().then_some(backdrop_path.as_path());
    println!(
        "  Backdrop cached: {} ({})",
        backdrop_path.exists(),
        backdrop_path.display()
    );

    // Find best minimap square alignment against overview minimal image
    if let Some(bp) = backdrop_opt {
        if let Ok(bg_img) = image::open(bp) {
            let bg128 = bg_img
                .resize_exact(128, 128, FilterType::Triangle)
                .to_luma8();
            let bg_f: Vec<f32> = bg128.pixels().map(|p| p[0] as f32).collect();
            let bg_mean = bg_f.iter().sum::<f32>() / bg_f.len() as f32;
            let bg_std = (bg_f.iter().map(|v| (v - bg_mean).powi(2)).sum::<f32>()
                / bg_f.len() as f32)
                .sqrt()
                .max(1e-5);
            let mut best = (-1.0f32, 0u32, 0u32, 0u32);
            for sz in (448..=492).step_by(4) {
                for x0 in (0..=28).step_by(4) {
                    for y0 in (full.height() - sz - 28..=full.height() - sz).step_by(4) {
                        let crop = image::imageops::crop_imm(&full, x0, y0, sz, sz).to_image();
                        let c128 = image::imageops::resize(&crop, 128, 128, FilterType::Triangle);
                        let mut sum = 0.0f32;
                        let mut cf = Vec::with_capacity(128 * 128);
                        for p in c128.pixels() {
                            let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                            sum += l;
                            cf.push(l);
                        }
                        let cm = sum / cf.len() as f32;
                        let cs = (cf.iter().map(|v| (v - cm).powi(2)).sum::<f32>()
                            / cf.len() as f32)
                            .sqrt()
                            .max(1e-5);
                        let corr = cf
                            .iter()
                            .zip(bg_f.iter())
                            .map(|(a, b)| ((a - cm) / cs) * ((b - bg_mean) / bg_std))
                            .sum::<f32>()
                            / cf.len() as f32;
                        if corr > best.0 {
                            best = (corr, x0, y0, sz);
                        }
                    }
                }
            }
            println!(
                "  BEST MINIMAP OVERVIEW FIT: corr={:.4} px=({},{},{}x{}) norm=({:.5},{:.5},{:.5},{:.5})",
                best.0,
                best.1,
                best.2,
                best.3,
                best.3,
                best.1 as f32 / full.width() as f32,
                best.2 as f32 / full.height() as f32,
                best.3 as f32 / full.width() as f32,
                best.3 as f32 / full.height() as f32
            );
        }
    }

    // Dynamically use the detected topbar heroes from this live screenshot
    let ally_side = match std::env::var("ROSH_LIVE_SIDE").as_deref() {
        Ok("Radiant") | Ok("radiant") => Side::Radiant,
        _ => Side::Dire,
    };
    let mm_raw = capture::crop_norm(&full, cfg.tactical.minimap_rect);
    let mm_288 = image::imageops::resize(&mm_raw, 288, 288, FilterType::Triangle);

    let rad_ids: Vec<u32> = if detected_rad_ids.len() == 5 {
        detected_rad_ids.clone()
    } else {
        vec![35, 20, 23, 44, 37]
    };
    let dire_ids: Vec<u32> = if detected_dire_ids.len() == 5 {
        detected_dire_ids.clone()
    } else {
        vec![39, 14, 71, 30, 48]
    };
    let enemy_ids_for_side: Vec<u32> = match ally_side {
        Side::Radiant => dire_ids.clone(),
        Side::Dire => rad_ids.clone(),
    };

    for icon_px in [None, Some(22.0f32), Some(24.0), Some(26.0)] {
        let mut tr = MinimapTracker::new(
            ally_side,
            &enemy_ids_for_side,
            cfg.tactical.minimap_visual_mode,
            icon_px,
            &geom,
            backdrop_opt,
        );
        let t0 = Instant::now();
        let res = tr.process_minimap_frame(&mm_288, &geom, 1172);
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let vis_pct = res.vision_grid.visible.iter().filter(|&&v| v).count() as f32 / 10.24;
        println!(
            "  MinimapTracker(ally={ally_side:?} icon_px={icon_px:?}, {elapsed_ms:.2}ms): {} detections, vision={vis_pct:.1}%, cam={:?}",
            res.detections.len(),
            res.camera_box_uv,
        );
        for d in &res.detections {
            let nm = d.hero_id.map(&hname).unwrap_or_else(|| "anon".to_string());
            println!(
                "    -> {:?} {} conf={:.3} uv=({:.3},{:.3}) zone={}",
                d.hero_id,
                nm,
                d.confidence,
                d.uv[0],
                d.uv[1],
                d.zone_id.zh_name()
            );
        }
    }

    // 4. Farm & Hunt Mode live evaluation (5 frames so tower status settles)
    println!("\n--- [4] FARM & HUNT MODE LIVE EVALUATION (ally={ally_side:?}) ---");
    let priors = TacticalPriorsCatalog::load_embedded().expect("priors");
    let role_tags: HashMap<u32, Vec<String>> = hero_db
        .heroes
        .iter()
        .map(|(&id, h)| (id, h.roles.clone()))
        .collect();
    let prior_data = RolePriorData {
        pos_rates: hero_db.pos_rates.clone(),
        stratz_qualified: HashMap::new(),
        lane_probs: hero_db.lane_probs.clone(),
        role_tags,
        user_overrides: cfg.role_overrides.clone(),
    };
    let assigned = solver::infer_enemy_positions(&enemy_ids_for_side, &HashMap::new(), &prior_data);
    let rad_roster: Vec<(u32, Position)> = assigned
        .slots
        .into_iter()
        .flatten()
        .filter_map(|s| Position::from_pos_id(s.position).map(|p| (s.hero_id, p)))
        .collect();
    let mut tracker = MinimapTracker::new(
        ally_side,
        &enemy_ids_for_side,
        cfg.tactical.minimap_visual_mode,
        None,
        &geom,
        backdrop_opt,
    );
    let mut mm_res = tracker.process_minimap_frame(&mm_288, &geom, 1170);
    for f in 1..6 {
        mm_res = tracker.process_minimap_frame(&mm_288, &geom, 1170 + f);
    }
    let mut alive_towers: Vec<_> = mm_res
        .outer_tower_alive
        .iter()
        .filter(|(_, &v)| v)
        .map(|(k, _)| k.as_str())
        .collect();
    alive_towers.sort();
    let mut dead_towers: Vec<_> = mm_res
        .outer_tower_alive
        .iter()
        .filter(|(_, &v)| !v)
        .map(|(k, _)| k.as_str())
        .collect();
    dead_towers.sort();
    println!(
        "  OUTER TOWERS (5f): alive={} {:?} | dead={} {:?}",
        alive_towers.len(),
        alive_towers,
        dead_towers.len(),
        dead_towers
    );
    let vis_pct = mm_res.vision_grid.visible.iter().filter(|&&v| v).count() as f32 / 10.24;
    println!(
        "  VISION GRID: {vis_pct:.1}% lit | fronts={:?}",
        mm_res.creep_fronts
    );
    let mut item_store = EnemyItemStore::new(&priors.key_items);
    for &(hid, pos) in &rad_roster {
        let prof = priors.profile_for(hid, pos);
        item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
    }
    item_store.tick_timing_windows(1172);
    let mut engine = TacticalEngine::new(ally_side, &rad_roster, &geom, priors);
    let clock_state = LiveMapClockState {
        clock_time: 1172,
        daytime: false,
        nightstalker_night: false,
        ..Default::default()
    };
    let self_hero = SelfLiveHeroState {
        level: 4,
        alive: true,
        xpos: 6000.0,
        ypos: 5800.0,
        has_pos: true,
        has_bkb: false,
        has_dispel: false,
        has_escape_item: true,
        tp_ready: true,
        health_percent: 100,
        ..Default::default()
    };

    for m in [TacticalHudMode::Farm, TacticalHudMode::Hunt] {
        let snap = engine.evaluate_tick(
            &geom,
            &clock_state,
            &self_hero,
            &mm_res,
            &tracker.enemies,
            &item_store,
            &hero_db,
            m,
            true,
        );
        println!(
            "  MODE={m:?} smoke={:?} summary='{}'",
            snap.smoke_risk, snap.summary_line
        );
        println!("    top_safe_farm={:?}", snap.top_safe_farm);
        println!("    top_danger_zones={:?}", snap.top_danger_zones);
        for ht in &snap.hunt_targets {
            println!(
                "    hunt: {} -> {} ({:.0}%) iso={:.2} cg={:?} score={:.2} '{}'",
                ht.hero_name,
                ht.primary_zone_name,
                ht.primary_prob * 100.0,
                ht.isolation_score,
                ht.counter_gank_risk,
                ht.gank_window_score,
                ht.reason_short
            );
        }
        for e in &snap.enemies {
            let badges: Vec<String> = e
                .item_badges
                .iter()
                .map(|b| format!("{}({})", b.zh_short, b.state))
                .collect();
            println!(
                "    enemy: {} pos={} alive={} vis={} miss={}s pred={:?}({:.0}%) insp={} items={:?}",
                e.hero_name,
                e.assigned_pos,
                e.alive,
                e.visible_now,
                e.missing_secs,
                e.predicted_zone,
                e.predicted_prob * 100.0,
                e.needs_inspect,
                badges
            );
        }
    }
    let _ = dire_ids;
}

#[test]
fn authoritative_spectator_roster_uses_public_team_ids_without_phantom_heroes() {
    use crate::gsi::SpectatorHeroTruth;
    let mut truth = SpectatorGroundTruth {
        is_spectator_payload: true,
        heroes: HashMap::new(),
    };
    for (idx, hid) in [19u32, 21, 50, 126, 7].into_iter().enumerate() {
        truth.heroes.insert(
            hid,
            SpectatorHeroTruth {
                hero_id: hid,
                side: Some(Side::Dire),
                slot_index: Some(idx as u8),
                alive: true,
                ..Default::default()
            },
        );
    }
    truth.heroes.insert(
        1,
        SpectatorHeroTruth {
            hero_id: 1,
            side: Some(Side::Radiant),
            slot_index: Some(0),
            alive: true,
            ..Default::default()
        },
    );
    let (ids, slots) = extract_authoritative_enemy_roster(&truth, &[], &[], Side::Radiant, None);
    assert_eq!(ids, vec![19, 21, 50, 126, 7]);
    assert!(!ids.contains(&77), "Lycan must not appear");
    assert_eq!(slots, [Some(19), Some(21), Some(50), Some(126), Some(7)]);
}

#[test]
fn resolve_topbar_rejects_low_confidence_phantom_lycan_and_respects_whitelist() {
    use crate::matcher::MatchCandidate;
    let outcomes = [
        // Simulated tournament team banner matching Lycan (#77) weakly at 0.48
        MatchOutcome::Matched {
            hero_id: 77,
            score: 0.48,
            margin: 0.04,
            top: vec![
                MatchCandidate {
                    hero_id: 77,
                    score: 0.48,
                },
                MatchCandidate {
                    hero_id: 19,
                    score: 0.44,
                },
            ],
        },
        MatchOutcome::Matched {
            hero_id: 19,
            score: 0.91,
            margin: 0.32,
            top: vec![MatchCandidate {
                hero_id: 19,
                score: 0.91,
            }],
        },
        MatchOutcome::Matched {
            hero_id: 21,
            score: 0.89,
            margin: 0.28,
            top: vec![MatchCandidate {
                hero_id: 21,
                score: 0.89,
            }],
        },
        MatchOutcome::Matched {
            hero_id: 50,
            score: 0.86,
            margin: 0.25,
            top: vec![MatchCandidate {
                hero_id: 50,
                score: 0.86,
            }],
        },
        MatchOutcome::Hovered {
            best_id: Some(77),
            best_score: 0.56,
        },
    ];

    // Without whitelist, strict in-game thresholds reject both noisy Lycan matches
    let (slots, ids, _) = resolve_topbar_slot_outcomes(
        &outcomes,
        None,
        None,
        INGAME_TOPBAR_MIN_THRESHOLD,
        INGAME_TOPBAR_MIN_MARGIN,
    );
    assert!(!ids.contains(&77));
    assert_eq!(ids.len(), 3);
    assert_eq!(slots[0], None);
    assert_eq!(slots[4], None);

    // With authoritative whitelist, even a higher-scoring phantom hero cannot enter
    let wl = [19u32, 21, 50, 126, 7];
    let mut with_strong_phantom = outcomes.clone();
    with_strong_phantom[0] = MatchOutcome::Matched {
        hero_id: 77,
        score: 0.72,
        margin: 0.20,
        top: vec![MatchCandidate {
            hero_id: 77,
            score: 0.72,
        }],
    };
    let (wl_slots, wl_ids, _) = resolve_topbar_slot_outcomes(
        &with_strong_phantom,
        None,
        Some(&wl),
        INGAME_TOPBAR_MIN_THRESHOLD,
        INGAME_TOPBAR_MIN_MARGIN,
    );
    assert!(!wl_ids.contains(&77));
    assert_eq!(wl_slots[0], None);
    assert_eq!(wl_ids.len(), 3);
}

#[test]
fn reconcile_keeps_five_hero_roster_on_same_match_partial_scan_but_replaces_stale_draft() {
    let cfg = AppConfig::default();
    let hero_db = HeroDb::default();
    let existing = vec![
        (19, Position::Safe),
        (21, Position::Mid),
        (50, Position::HardSupport),
        (126, Position::SoftSupport),
        (7, Position::Off),
    ];
    // Same match, 1 hero occluded (4/5 overlap) -> keep all 5
    let same_partial = vec![
        (19, Position::Safe),
        (21, Position::Mid),
        (50, Position::HardSupport),
        (7, Position::Off),
    ];
    let kept = reconcile_enemy_rosters(&existing, &same_partial, &cfg, &hero_db);
    assert_eq!(kept.len(), 5);
    assert!(kept.iter().any(|(id, _)| *id == 126));

    // Same match, 1 hero misread in 1-frame topbar scan (4/5 overlap) -> MUST preserve Draft roster!
    let same_one_misread = vec![
        (19, Position::Safe),
        (21, Position::Mid),
        (50, Position::HardSupport),
        (131, Position::SoftSupport),
        (7, Position::Off),
    ];
    let kept_draft = reconcile_enemy_rosters(&existing, &same_one_misread, &cfg, &hero_db);
    assert_eq!(kept_draft.len(), 5);
    assert!(kept_draft.iter().any(|(id, _)| *id == 126));
    assert!(!kept_draft.iter().any(|(id, _)| *id == 131));

    // New match, 4 completely different heroes (0 overlap) -> replace stale draft
    let new_match = vec![
        (1, Position::Safe),
        (2, Position::Off),
        (3, Position::HardSupport),
        (4, Position::Mid),
    ];
    let replaced = reconcile_enemy_rosters(&existing, &new_match, &cfg, &hero_db);
    assert_eq!(replaced.len(), 4);
    assert!(replaced.iter().all(|(id, _)| [1, 2, 3, 4].contains(id)));
}

#[test]
fn tournament_topbar_rois_shift_outward_by_one_slot() {
    let (std_rad, std_dire) = config::default_16x9_ingame_topbar_rois();
    let (t_rad, t_dire) = config::default_16x9_tournament_ingame_topbar_rois();
    let step = 62.0 / 1920.0;
    assert!(((std_rad[0].x - t_rad[0].x) - step).abs() < 1e-5);
    assert!(((t_dire[0].x - std_dire[0].x) - step).abs() < 1e-5);
}

#[test]
#[ignore = "read-only live desktop minimap + engine watch audit; set ROSH_WATCH_SECS and ROSH_WATCH_DIR"]
fn live_5min_watch_audit() {
    use crate::map_data::{MapOverviewBounds, TacticalZoneId};
    use std::io::Write;
    let duration_secs: u64 = std::env::var("ROSH_WATCH_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300);
    let out_dir = std::path::PathBuf::from(
        std::env::var("ROSH_WATCH_DIR").unwrap_or_else(|_| "scratch/live_watch".to_string()),
    );
    let frames_dir = out_dir.join("frames");
    let _ = std::fs::create_dir_all(&frames_dir);
    let mut log = std::fs::File::create(out_dir.join("events.log")).expect("create events.log");

    let cfg = AppConfig::load();
    let hero_db = HeroDb::load_from_cache();
    let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a geom");
    let _ = vpk::ensure_tactical_vpk_assets_extracted(&hero_db, false);
    let priors = TacticalPriorsCatalog::load_embedded().expect("load 7.42a priors");

    // Parse latest roster + side from diagnostics.log so we match the running app's exact match
    let parse_latest_diag_roster = |hdb: &HeroDb| -> (Side, Vec<u32>) {
        let mut side = Side::Radiant;
        let mut ids: Vec<u32> = Vec::new();
        let diag_path = AppConfig::app_data_dir().join("diagnostics.log");
        if let Ok(txt) = std::fs::read_to_string(&diag_path) {
            for line in txt.lines().rev() {
                if line.contains("局内战术引擎已启动") || line.contains("GSI 同步观战/公开敌方阵容")
                {
                    if line.contains("我方 Dire") {
                        side = Side::Dire;
                    } else if line.contains("我方 Radiant") {
                        side = Side::Radiant;
                    }
                    if let (Some(lb), Some(rb)) = (line.find('['), line.rfind(']')) {
                        let names = &line[lb + 1..rb];
                        for nm in names.split('/') {
                            let nm = nm.trim();
                            if let Some(h) = hdb.heroes.values().find(|h| {
                                h.display_name() == nm
                                    || h.zh_name.as_deref() == Some(nm)
                                    || h.localized_name == nm
                            }) {
                                if !ids.contains(&h.id) {
                                    ids.push(h.id);
                                }
                            }
                        }
                    }
                    if ids.len() >= 5 {
                        break;
                    }
                }
            }
        }
        (side, ids)
    };

    let (mut ally_side, mut enemy_ids) = parse_latest_diag_roster(&hero_db);
    // Also scan live topbar to discover all 5 allied heroes (and fallback enemy IDs if needed)
    let ally_disc = discover_enemy_roster_oneshot(&cfg, &hero_db, ally_side.opposite(), None, None);
    let ally_ids: Vec<u32> = ally_disc.roster.iter().map(|&(id, _)| id).collect();
    if enemy_ids.len() < 5 {
        let e_disc = discover_enemy_roster_oneshot(&cfg, &hero_db, ally_side, None, None);
        if !e_disc.roster.is_empty() {
            enemy_ids = e_disc.roster.iter().map(|&(id, _)| id).collect();
        }
    }
    let enemy_disc_slots = discover_enemy_roster_oneshot(
        &cfg,
        &hero_db,
        ally_side,
        None,
        (!enemy_ids.is_empty()).then_some(enemy_ids.as_slice()),
    );
    let enemy_tb_rects = enemy_disc_slots
        .winning_rects
        .unwrap_or(match ally_side.opposite() {
            Side::Radiant => cfg.tactical.ingame_radiant_topbar,
            Side::Dire => cfg.tactical.ingame_dire_topbar,
        });
    let enemy_tb_slots = sanitize_topbar_slot_ids(enemy_disc_slots.slot_ids, &enemy_ids);

    let enemy_roster = infer_roster_positions(&enemy_ids, &cfg, &hero_db);
    let backdrop_name = if cfg.tactical.minimap_simple_bg {
        format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png")
    } else {
        format!("map_overview_{TARGET_DOTA_PATCH}.png")
    };
    let backdrop_path = AppConfig::cache_dir().join(&backdrop_name);
    let backdrop_opt = backdrop_path.exists().then_some(backdrop_path.as_path());

    let mut tracker = MinimapTracker::new(
        ally_side,
        &enemy_ids,
        cfg.tactical.minimap_visual_mode,
        cfg.tactical.minimap_icon_px,
        &geom,
        backdrop_opt,
    );
    tracker.set_ally_hero_ids(&ally_ids);
    let mut hunt_engine = TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
    let mut farm_engine = TacticalEngine::new(ally_side, &enemy_roster, &geom, priors.clone());
    let mut item_store = EnemyItemStore::new(&priors.key_items);
    for &(hid, pos) in &enemy_roster {
        let prof = priors.profile_for(hid, pos);
        item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
    }

    let enemy_names: Vec<String> = enemy_ids.iter().map(|&id| hero_db.hero_name(id)).collect();
    let ally_names: Vec<String> = ally_ids.iter().map(|&id| hero_db.hero_name(id)).collect();
    let _ = writeln!(
        log,
        "WATCH START duration={}s side={:?} simple_bg={} mode={:?} icon_px={:?} rect=({:.4},{:.4},{:.4},{:.4})\n  enemies=[{}]\n  allies=[{}]\n  topbar_slots={:?}",
        duration_secs,
        ally_side,
        cfg.tactical.minimap_simple_bg,
        cfg.tactical.minimap_visual_mode,
        cfg.tactical.minimap_icon_px,
        cfg.tactical.minimap_rect.x,
        cfg.tactical.minimap_rect.y,
        cfg.tactical.minimap_rect.w,
        cfg.tactical.minimap_rect.h,
        enemy_names.join("/"),
        ally_names.join("/"),
        enemy_tb_slots
    );
    println!(
        "LIVE WATCH STARTED: {}s, side={:?}, enemies=[{}], allies=[{}]",
        duration_secs,
        ally_side,
        enemy_names.join("/"),
        ally_names.join("/")
    );

    let draw_box = |img: &mut image::RgbaImage, cx: i32, cy: i32, r: i32, col: image::Rgba<u8>| {
        let (w, h) = (img.width() as i32, img.height() as i32);
        for dx in -r..=r {
            for &y in &[cy - r, cy + r] {
                let x = cx + dx;
                if x >= 0 && x < w && y >= 0 && y < h {
                    img.put_pixel(x as u32, y as u32, col);
                }
            }
        }
        for dy in -r..=r {
            for &x in &[cx - r, cx + r] {
                let y = cy + dy;
                if x >= 0 && x < w && y >= 0 && y < h {
                    img.put_pixel(x as u32, y as u32, col);
                }
            }
        }
    };

    let start = Instant::now();
    let mut tick: usize = 0;
    let mut saved_frames: usize = 0;
    let mut last_periodic_save: u64 = 0;
    let mut prev_vis: HashMap<u32, bool> = HashMap::new();
    let mut prev_det_uv: HashMap<u32, [f32; 2]> = HashMap::new();
    let mut prev_hunt_pos: HashMap<u32, (TacticalZoneId, [f32; 2])> = HashMap::new();
    let mut prev_hunt_pair: Vec<u32> = Vec::new();
    let mut vis_flip_count: HashMap<u32, usize> = HashMap::new();
    let mut det_frame_count: HashMap<u32, usize> = HashMap::new();
    let mut total_fg_frames: usize = 0;
    let mut jump_events: usize = 0;
    let mut hunt_jump_events: usize = 0;
    let mut hunt_swap_events: usize = 0;
    let mut last_roster_check = Instant::now();

    while start.elapsed().as_secs() < duration_secs {
        let loop_t0 = Instant::now();
        tick += 1;
        let elapsed_s = start.elapsed().as_secs();
        let dota_fg = capture::is_dota2_foreground();

        // Periodically check if the user switched matches in diagnostics.log
        if last_roster_check.elapsed().as_secs() >= 15 {
            last_roster_check = Instant::now();
            let (nside, nids) = parse_latest_diag_roster(&hero_db);
            if nids.len() == 5 && (nids != enemy_ids || nside != ally_side) {
                ally_side = nside;
                enemy_ids = nids;
                let new_roster = infer_roster_positions(&enemy_ids, &cfg, &hero_db);
                tracker = MinimapTracker::new(
                    ally_side,
                    &enemy_ids,
                    cfg.tactical.minimap_visual_mode,
                    cfg.tactical.minimap_icon_px,
                    &geom,
                    backdrop_opt,
                );
                tracker.set_ally_hero_ids(&ally_ids);
                hunt_engine = TacticalEngine::new(ally_side, &new_roster, &geom, priors.clone());
                farm_engine = TacticalEngine::new(ally_side, &new_roster, &geom, priors.clone());
                let names: Vec<String> =
                    enemy_ids.iter().map(|&id| hero_db.hero_name(id)).collect();
                let _ = writeln!(
                    log,
                    "[t={elapsed_s}s] MATCH SWITCHED -> side={ally_side:?} enemies=[{}]",
                    names.join("/")
                );
            }
        }

        if !dota_fg && tick.is_multiple_of(10) {
            let _ = writeln!(
                log,
                "[t={elapsed_s}s] note: dota_fg=false (still capturing primary monitor)"
            );
        }
        total_fg_frames += 1;

        let mm_img =
            match capture::capture_primary_region_scaled(cfg.tactical.minimap_rect, 288, 288) {
                Ok(img) => img,
                Err(e) => {
                    let _ = writeln!(log, "[t={elapsed_s}s] minimap capture error: {e}");
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }
            };

        // Update enemy alive/dead from topbar crops every 2 ticks (~1s)
        if tick.is_multiple_of(2) {
            let strip = bounding_rect(&enemy_tb_rects);
            if let Ok(strip_img) = capture::capture_primary_region(strip) {
                let crops: Vec<_> = enemy_tb_rects
                    .iter()
                    .map(|r| capture::crop_norm_inside_strip(&strip_img, *r, strip))
                    .collect();
                let pairs: Vec<(u32, &_)> = enemy_tb_slots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, oh)| (*oh).zip(crops.get(i)))
                    .collect();
                if !pairs.is_empty() {
                    tracker.update_enemy_topbar_alive(&pairs, &geom, 1200 + elapsed_s as i32);
                }
            }
        }

        let sim_clock = 1200 + elapsed_s as i32;
        let res = tracker.process_minimap_frame(&mm_img, &geom, sim_clock);
        let map_clock = LiveMapClockState {
            clock_time: sim_clock,
            daytime: true,
            ..Default::default()
        };
        let self_hero = SelfLiveHeroState {
            alive: true,
            has_pos: true,
            xpos: 0.0,
            ypos: 0.0,
            health_percent: 100,
            ..Default::default()
        };
        let hunt_snap = hunt_engine.evaluate_tick(
            &geom,
            &map_clock,
            &self_hero,
            &res,
            &tracker.enemies,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        );
        let farm_snap = farm_engine.evaluate_tick(
            &geom,
            &map_clock,
            &self_hero,
            &res,
            &tracker.enemies,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );

        let mut anomaly_tag: Option<String> = None;
        let mut per_hero_parts = Vec::new();
        let mut missing_probe_ids: Vec<u32> = Vec::new();
        for &hid in &enemy_ids {
            let hname = hero_db.hero_name(hid);
            let raw_det = res.detections.iter().find(|d| d.hero_id == Some(hid));
            if raw_det.is_some() {
                *det_frame_count.entry(hid).or_default() += 1;
            }
            if let Some(st) = tracker.enemies.get(&hid) {
                if let Some(&pv) = prev_vis.get(&hid) {
                    if pv != st.visible_now {
                        *vis_flip_count.entry(hid).or_default() += 1;
                        anomaly_tag.get_or_insert_with(|| format!("vis_flip_{hid}"));
                    }
                }
                prev_vis.insert(hid, st.visible_now);

                if let Some(d) = raw_det {
                    if let Some(&puv) = prev_det_uv.get(&hid) {
                        let duv = ((d.uv[0] - puv[0]).powi(2) + (d.uv[1] - puv[1]).powi(2)).sqrt();
                        if duv > 0.14 {
                            jump_events += 1;
                            anomaly_tag = Some(format!("det_jump_{hid}_{:.2}", duv));
                            let _ = writeln!(
                                log,
                                "  !! DET_JUMP {hname}({hid}): ({:.2},{:.2}) -> ({:.2},{:.2}) duv={:.2} conf={:.2} z={}",
                                puv[0], puv[1], d.uv[0], d.uv[1], duv, d.confidence, d.zone_id.zh_name()
                            );
                        }
                    }
                    prev_det_uv.insert(hid, d.uv);
                } else if st.alive {
                    missing_probe_ids.push(hid);
                }

                let uv_s = st
                    .last_seen_uv
                    .map(|u| format!("({:.2},{:.2})", u[0], u[1]))
                    .unwrap_or_else(|| "(-)".to_string());
                let z_s = st.last_seen_zone.map(|z| z.zh_name()).unwrap_or("-");
                let r_s = raw_det
                    .map(|d| format!("{:.2}", d.confidence))
                    .unwrap_or_else(|| "-".to_string());
                per_hero_parts.push(format!(
                    "{}:a={} v={} r={} m={:.0}s {} {}",
                    hname,
                    if st.alive { 1 } else { 0 },
                    if st.visible_now { 1 } else { 0 },
                    r_s,
                    st.missing_secs,
                    z_s,
                    uv_s
                ));
            }
        }

        // Track Hunt target jumps and target-pair swaps
        let cur_pair: Vec<u32> = hunt_snap
            .hunt_targets
            .iter()
            .take(2)
            .map(|t| t.hero_id)
            .collect();
        if !prev_hunt_pair.is_empty() && cur_pair != prev_hunt_pair {
            hunt_swap_events += 1;
            anomaly_tag.get_or_insert_with(|| "hunt_swap".to_string());
        }
        prev_hunt_pair = cur_pair;

        let mut hunt_parts = Vec::new();
        for t in hunt_snap.hunt_targets.iter().take(2) {
            if let Some(&(pz, puv)) = prev_hunt_pos.get(&t.hero_id) {
                let duv = ((t.primary_uv[0] - puv[0]).powi(2) + (t.primary_uv[1] - puv[1]).powi(2))
                    .sqrt();
                if duv > 0.10 || pz != t.primary_zone {
                    hunt_jump_events += 1;
                    anomaly_tag = Some(format!("hunt_jump_{}", t.hero_id));
                    let _ = writeln!(
                        log,
                        "  !! HUNT_JUMP {}({}): {}({:.2},{:.2}) -> {}({:.2},{:.2}) vis={} m={}s p={:.0}%",
                        t.hero_name, t.hero_id, pz.zh_name(), puv[0], puv[1],
                        t.primary_zone.zh_name(), t.primary_uv[0], t.primary_uv[1],
                        t.visible_now, t.missing_secs, t.primary_prob * 100.0
                    );
                }
            }
            prev_hunt_pos.insert(t.hero_id, (t.primary_zone, t.primary_uv));
            hunt_parts.push(format!(
                "{}[v={} m={}s {} {:.0}% uv=({:.2},{:.2}) sc={:.2}]",
                t.hero_name,
                if t.visible_now { 1 } else { 0 },
                t.missing_secs,
                t.primary_zone.zh_name(),
                t.primary_prob * 100.0,
                t.primary_uv[0],
                t.primary_uv[1],
                t.gank_window_score
            ));
        }

        let mean_vis: f32 = TacticalZoneId::ALL
            .iter()
            .map(|&z| res.vision_grid.zone_coverage(&geom, z))
            .sum::<f32>()
            / TacticalZoneId::COUNT as f32;
        let danger_str: Vec<&str> = farm_snap
            .top_danger_zones
            .iter()
            .map(|z| z.zh_name())
            .collect();
        let crowded_str: Vec<String> = res
            .zone_crowded_enemy_floor
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(zi, &c)| format!("{}={}", TacticalZoneId::ALL[zi].zh_name(), c))
            .collect();

        if tick.is_multiple_of(2) || anomaly_tag.is_some() {
            let _ = writeln!(
                log,
                "[t={elapsed_s:>3}s] cal={:?} r_grn={} mvis={:.2} crowd=[{}] danger=[{}] smoke={:?}\n  heroes: {}\n  hunt:   {} | sum={}",
                tracker.debug_calibrated_icon_px(),
                tracker.debug_radiant_is_green(),
                mean_vis,
                crowded_str.join(","),
                danger_str.join(","),
                farm_snap.smoke_risk,
                per_hero_parts.join(" | "),
                hunt_parts.join(" ; "),
                hunt_snap.summary_line
            );
        }

        // Every 10s OR on jump anomaly, run exhaustive unconstrained peak scan for undetected heroes!
        let periodic_probe = elapsed_s >= last_periodic_save + 15 || tick == 1;
        if (periodic_probe || anomaly_tag.is_some()) && !missing_probe_ids.is_empty() {
            for &hid in missing_probe_ids.iter().take(5) {
                let peaks = tracker.debug_top_peaks_for_hero(&mm_img, &geom, hid, 2);
                let _ = writeln!(
                    log,
                    "  PEAK_PROBE {}({hid}): {}",
                    hero_db.hero_name(hid),
                    if peaks.is_empty() {
                        "none>=0.38".to_string()
                    } else {
                        peaks.join(" || ")
                    }
                );
            }
        }

        // Save raw + annotated minimap PNG on periodic checkpoints (every 30s) or major jumps (cap 18)
        let should_save_png = saved_frames < 18
            && (elapsed_s >= last_periodic_save + 30
                || tick == 1
                || anomaly_tag
                    .as_deref()
                    .is_some_and(|t| t.starts_with("det_jump") || t.starts_with("hunt_jump")));
        if should_save_png {
            if elapsed_s >= last_periodic_save + 30 || tick == 1 {
                last_periodic_save = elapsed_s;
            }
            let tag = anomaly_tag
                .clone()
                .unwrap_or_else(|| "periodic".to_string());
            let raw_path = frames_dir.join(format!("t{:03}_{tag}_raw.png", elapsed_s));
            let _ = mm_img.save(&raw_path);

            let mut ann = mm_img.clone();
            for d in &res.detections {
                let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(d.uv[0], d.uv[1]);
                draw_box(
                    &mut ann,
                    (bu * 288.0) as i32,
                    (bv * 288.0) as i32,
                    11,
                    image::Rgba([0, 255, 80, 255]),
                );
            }
            for t in hunt_snap.hunt_targets.iter().take(2) {
                let [bu, bv] =
                    MapOverviewBounds::overview_uv_to_block_uv(t.primary_uv[0], t.primary_uv[1]);
                draw_box(
                    &mut ann,
                    (bu * 288.0) as i32,
                    (bv * 288.0) as i32,
                    14,
                    image::Rgba([255, 210, 0, 255]),
                );
            }
            for &dz in &farm_snap.top_danger_zones {
                let cuv = geom.zones[dz.index()].center_uv;
                let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(cuv[0], cuv[1]);
                draw_box(
                    &mut ann,
                    (bu * 288.0) as i32,
                    (bv * 288.0) as i32,
                    17,
                    image::Rgba([255, 50, 50, 255]),
                );
            }
            let ann_path = frames_dir.join(format!("t{:03}_{tag}_ann.png", elapsed_s));
            let _ = ann.save(&ann_path);
            saved_frames += 1;
        }

        let _ = log.flush();
        let spent = loop_t0.elapsed();
        if spent < Duration::from_millis(500) {
            std::thread::sleep(Duration::from_millis(500) - spent);
        }
    }

    let summary = format!(
        "\n=== WATCH SUMMARY ({duration_secs}s, fg_frames={total_fg_frames}) ===\n  det_jumps={jump_events}, hunt_jumps={hunt_jump_events}, hunt_swaps={hunt_swap_events}, saved_frames={saved_frames}\n  per_hero_det_frames={:?}\n  per_hero_vis_flips={:?}\n",
        det_frame_count, vis_flip_count
    );
    let _ = writeln!(log, "{summary}");
    println!("{summary}");
}

#[test]
#[ignore = "replays captured 288x288 live frames to verify 0 static FPs & full TP recall"]
fn replay_16_live_watch_frames() {
    use crate::config::MinimapVisualMode;
    use crate::map_data::{MapOverviewBounds, TacticalZoneId};

    let frames_dir = std::path::PathBuf::from(
        std::env::var("ROSH_WATCH_DIR").unwrap_or_else(|_| "scratch/live_watch".to_string()),
    )
    .join("frames");
    let mut raw_paths: Vec<std::path::PathBuf> = std::fs::read_dir(&frames_dir)
        .expect("read frames dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.ends_with("_raw.png"))
        })
        .collect();
    raw_paths.sort();

    let cfg = AppConfig::load();
    let hero_db = HeroDb::load_from_cache();
    let geom = crate::map_data::load_or_extract_map_geometry(false).expect("load 7.42a geom");
    let priors = TacticalPriorsCatalog::load_embedded().expect("load 7.42a priors");
    let backdrop_name = if cfg.tactical.minimap_simple_bg {
        format!("map_overview_minimal_{TARGET_DOTA_PATCH}.png")
    } else {
        format!("map_overview_{TARGET_DOTA_PATCH}.png")
    };
    let backdrop_path = AppConfig::cache_dir().join(&backdrop_name);
    let backdrop_opt = backdrop_path.exists().then_some(backdrop_path.as_path());

    let parse_ids = |var: &str, default: Vec<u32>| -> Vec<u32> {
        std::env::var(var)
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|p| p.trim().parse::<u32>().ok())
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or(default)
    };
    let enemies = parse_ids("ROSH_WATCH_ENEMIES", vec![18u32, 19, 55, 63, 43]);
    let allies = parse_ids("ROSH_WATCH_ALLIES", vec![121u32]);
    let is_match1 = enemies == vec![18u32, 19, 55, 63, 43];
    let enemy_roster = infer_roster_positions(&enemies, &cfg, &hero_db);

    let backend_mode = std::env::var("ROSH_WATCH_BACKEND").unwrap_or_default();
    if backend_mode == "ab" {
        let mut tr_nn = MinimapTracker::new(
            Side::Radiant,
            &enemies,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            backdrop_opt,
        );
        tr_nn.set_detector_backend(crate::config::MinimapDetectorBackend::NeuralOnnx);
        tr_nn.set_ally_hero_ids(&allies);

        let mut tr_zncc = MinimapTracker::new(
            Side::Radiant,
            &enemies,
            MinimapVisualMode::HeroIcons,
            None,
            &geom,
            backdrop_opt,
        );
        tr_zncc.set_detector_backend(crate::config::MinimapDetectorBackend::LegacyZncc);
        tr_zncc.set_ally_hero_ids(&allies);

        let mut nn_total_ms = 0.0f64;
        let mut zn_total_ms = 0.0f64;
        let mut nn_dets = 0usize;
        let mut zn_dets = 0usize;
        let mut agree_pairs = 0usize;
        for (idx, p) in raw_paths.iter().enumerate() {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            let img = image::open(p).expect("open raw").to_rgba8();
            let clock = 1200 + (idx as i32) * 2;
            let t0 = Instant::now();
            let r_nn = tr_nn.process_minimap_frame(&img, &geom, clock);
            let dt_nn = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let r_zn = tr_zncc.process_minimap_frame(&img, &geom, clock);
            let dt_zn = t1.elapsed().as_secs_f64() * 1000.0;
            if idx > 0 {
                nn_total_ms += dt_nn;
                zn_total_ms += dt_zn;
            }
            nn_dets += r_nn.detections.len();
            zn_dets += r_zn.detections.len();
            let fmt = |dets: &[crate::minimap_tracker::EnemyDetection]| -> String {
                dets.iter()
                    .map(|d| {
                        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(d.uv[0], d.uv[1]);
                        format!(
                            "{}({:.2} @{:.0},{:.0})",
                            hero_db.hero_name(d.hero_id.unwrap_or(0)),
                            d.confidence,
                            bu * 256.0,
                            bv * 256.0
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            for dn in &r_nn.detections {
                if r_zn.detections.iter().any(|dz| {
                    dz.hero_id == dn.hero_id
                        && ((dz.uv[0] - dn.uv[0]).powi(2) + (dz.uv[1] - dn.uv[1]).powi(2)).sqrt()
                            < 0.045
                }) {
                    agree_pairs += 1;
                }
            }
            println!(
                "{fname:14} | NN({dt_nn:5.1}ms): [{}]\n               | ZN({dt_zn:5.1}ms): [{}]",
                fmt(&r_nn.detections),
                fmt(&r_zn.detections)
            );
        }
        let n = (raw_paths.len().saturating_sub(1)).max(1) as f64;
        println!(
            "\n=== REAL-GAME A/B SUMMARY ({} frames, excluding cold frame 0) ===\n  NeuralOnnx: total_dets={nn_dets}, avg_ms={:.2}ms/frame, cal_px={:?}\n  LegacyZncc: total_dets={zn_dets}, avg_ms={:.2}ms/frame, cal_px={:?}\n  Exact Same-Hero Same-Spot Agreement: {agree_pairs} detections",
            raw_paths.len(),
            nn_total_ms / n,
            tr_nn.debug_calibrated_icon_px(),
            zn_total_ms / n,
            tr_zncc.debug_calibrated_icon_px(),
        );
        return;
    }

    let mut tracker = MinimapTracker::new(
        Side::Radiant,
        &enemies,
        MinimapVisualMode::HeroIcons,
        None,
        &geom,
        backdrop_opt,
    );
    if backend_mode == "zncc" {
        tracker.set_detector_backend(crate::config::MinimapDetectorBackend::LegacyZncc);
    }
    tracker.set_ally_hero_ids(&allies);
    let mut farm_engine = TacticalEngine::new(Side::Radiant, &enemy_roster, &geom, priors.clone());
    let mut hunt_engine = TacticalEngine::new(Side::Radiant, &enemy_roster, &geom, priors.clone());
    let mut item_store = EnemyItemStore::new(&priors.key_items);
    for &(hid, pos) in &enemy_roster {
        let prof = priors.profile_for(hid, pos);
        item_store.register_enemy(hid, pos, &prof.signature_items, &[]);
    }
    let self_hero = SelfLiveHeroState {
        alive: true,
        has_pos: true,
        xpos: -5200.0,
        ypos: -4900.0,
        health_percent: 100,
        ..Default::default()
    };

    let mut prev_det: HashMap<u32, [f32; 2]> = HashMap::new();
    let mut det_jumps = 0usize;
    let mut total_dets = 0usize;

    for (idx, p) in raw_paths.iter().enumerate() {
        let fname = p.file_name().unwrap().to_string_lossy().to_string();
        // Skip the 2 alt-tab/desktop dark frames in Match 1 (t028, t030) just like live dota_fg gate
        if is_match1 && (fname.starts_with("t028_") || fname.starts_with("t030_")) {
            println!("{fname:28} [SKIPPED: dota_fg=false alt-tab frame]");
            continue;
        }
        let img = image::open(p).expect("open raw").to_rgba8();
        let clock = 1800 + (idx as i32) * 5;
        let map_clock = LiveMapClockState {
            clock_time: clock,
            daytime: true,
            ..Default::default()
        };
        let res = tracker.process_minimap_frame(&img, &geom, clock);
        let _ = tracker.probe_brief_enemy_flashes(&img, &geom, clock);

        let farm_snap = farm_engine.evaluate_tick(
            &geom,
            &map_clock,
            &self_hero,
            &res,
            &tracker.enemies,
            &item_store,
            &hero_db,
            TacticalHudMode::Farm,
            true,
        );
        let hunt_snap = hunt_engine.evaluate_tick(
            &geom,
            &map_clock,
            &self_hero,
            &res,
            &tracker.enemies,
            &item_store,
            &hero_db,
            TacticalHudMode::Hunt,
            true,
        );

        let mut dets_str = Vec::new();
        for d in &res.detections {
            total_dets += 1;
            let hid = d.hero_id.unwrap_or(0);
            if let Some(&puv) = prev_det.get(&hid) {
                let duv = ((d.uv[0] - puv[0]).powi(2) + (d.uv[1] - puv[1]).powi(2)).sqrt();
                if duv > 0.16 {
                    det_jumps += 1;
                }
            }
            prev_det.insert(hid, d.uv);
            let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(d.uv[0], d.uv[1]);
            dets_str.push(format!(
                "{}({:.2} @{:.0},{:.0} {})",
                hero_db.hero_name(hid),
                d.confidence,
                bu * 288.0,
                bv * 288.0,
                d.zone_id.zh_name()
            ));
        }
        let danger: Vec<&str> = farm_snap
            .top_danger_zones
            .iter()
            .map(|z| z.zh_name())
            .collect();
        let hunt: Vec<String> = hunt_snap
            .hunt_targets
            .iter()
            .take(2)
            .map(|t| {
                format!(
                    "{}[v={} m={}s {} {:.0}%]",
                    t.hero_name,
                    if t.visible_now { 1 } else { 0 },
                    t.missing_secs,
                    t.primary_zone.zh_name(),
                    t.primary_prob * 100.0
                )
            })
            .collect();
        let mvis: f32 = TacticalZoneId::ALL
            .iter()
            .map(|&z| res.vision_grid.zone_coverage(&geom, z))
            .sum::<f32>()
            / TacticalZoneId::COUNT as f32;
        println!(
            "{fname:28} shift={:?} cal={:?} mvis={mvis:.2} dets=[{}] danger=[{}] hunt=[{}]",
            tracker.debug_calibrated_bg_shift(),
            tracker
                .debug_calibrated_icon_px()
                .map(|v| (v * 10.0).round() / 10.0),
            dets_str.join(", "),
            danger.join(","),
            hunt.join("; ")
        );

        let assert_mode = std::env::var("ROSH_WATCH_ASSERT").unwrap_or_default();
        if assert_mode == "none" {
            continue;
        }
        // Key ground-truth assertions from pixel audits:
        if is_match1 {
            if fname.starts_with("t000_") || fname.starts_with("t042_") {
                assert_eq!(
                    res.detections.len(),
                    0,
                    "{fname} has 0 enemies visible; must produce 0 FPs, got {:?}",
                    dets_str
                );
            }
            if fname.starts_with("t060_") {
                let ids: Vec<u32> = res.detections.iter().filter_map(|d| d.hero_id).collect();
                assert!(
                    ids.contains(&55),
                    "t060 must detect Dark Seer (55), got {:?}",
                    dets_str
                );
            }
            if fname.starts_with("t084_") {
                assert!(
                    !res.detections
                        .iter()
                        .any(|d| d.hero_id == Some(18) && d.uv[1] < 0.55),
                    "t084 must NOT falsely place Sven in top lane! got {:?}",
                    dets_str
                );
            }
        } else if assert_mode == "v3" {
            // Match 3 (`live_watch_v3`): t009 has a giant golden `!` ping and 0 enemies!
            if fname.starts_with("t009_") {
                assert_eq!(
                    res.detections.len(),
                    0,
                    "v3 t009 golden '!' ping must produce 0 FPs, got {:?}",
                    dets_str
                );
            }
        } else {
            // Match 2 pixel-audited assertions (`live_watch_v2`):
            if fname.starts_with("t000_") || fname.starts_with("t047_") {
                assert_eq!(
                    res.detections.len(),
                    0,
                    "Match 2 {fname} has 0 enemies visible; must produce 0 FPs, got {:?}",
                    dets_str
                );
            }
            if fname.starts_with("t062_") {
                assert!(
                    !res.detections.iter().any(|d| d.hero_id == Some(105)),
                    "Match 2 t062 must NOT trigger arrow-rider Techies FP below Dawnbreaker! got {:?}",
                    dets_str
                );
            }
            if fname.starts_with("t095_") {
                assert!(
                    !res.detections.iter().any(|d| d.hero_id == Some(112)),
                    "Match 2 t095 must NOT trigger top-HUD-bezel Winter Wyvern FP! got {:?}",
                    dets_str
                );
            }
        }
    }
    println!(
        "REPLAY TOTAL: frames={}, total_dets={}, det_jumps={}",
        raw_paths.len(),
        total_dets,
        det_jumps
    );
}

#[test]
fn real_4k_ingame_topbar_strip_matches_all_five_radiant_heroes() {
    let strip_path = std::path::Path::new("data/live_spectator_742a/topbar_strip_mid.png");
    if !strip_path.exists() {
        return;
    }
    let strip = capture::load_image_file(strip_path).expect("load topbar_strip_mid.png");
    let cfg = AppConfig::load();
    let hero_db = HeroDb::load_from_cache();
    let matcher = PortraitMatcher::load_all();
    if matcher.template_vec_count() == 0 {
        return;
    }
    let hname = |id: u32| -> String {
        hero_db
            .heroes
            .get(&id)
            .map(|h| h.display_name().to_string())
            .unwrap_or_else(|| format!("#{id}"))
    };
    let (def_rad, def_dire) = config::default_16x9_ingame_topbar_rois();
    let strip_rect = NormRect::new(0.18, 0.0, 0.64, 0.055);
    for (lbl, rects) in [
        ("def_RAD", &def_rad),
        ("cfg_RAD", &cfg.tactical.ingame_radiant_topbar),
        ("def_DIRE", &def_dire),
    ] {
        let (slots, ids, sc) = scan_topbar_candidate_rects_in_strip(
            &matcher,
            &cfg,
            &strip,
            strip_rect,
            rects,
            Side::Radiant,
            None,
            None,
        );
        let names: Vec<String> = slots
            .iter()
            .map(|o| o.map(&hname).unwrap_or_else(|| "-".into()))
            .collect();
        println!("{lbl:8} -> {}/5 sum={sc:.2} | {:?}", ids.len(), names);
        if lbl == "def_RAD" {
            // Known 5 Radiant heroes in topbar_strip_mid.png: Slark(93), SK(16), BM(38), DB(135), Lion(26)
            for expected in [93u32, 16, 38, 135, 26] {
                assert!(
                    ids.contains(&expected),
                    "def_RAD must detect #{} ({}) cleanly, got {:?} ({:?})",
                    expected,
                    hname(expected),
                    ids,
                    names
                );
            }
        }
    }
}
