use super::*;

#[test]
fn merge_gsi_draft_picks_fills_missing_slots_without_duplicating_visual_matches() {
    let mut observed = [None; 10];
    let mut confs = [0.0f32; 10];
    observed[0] = Some(17);
    confs[0] = 0.91;
    observed[6] = Some(26);
    confs[6] = 0.88;

    merge_gsi_draft_picks(&mut observed, &mut confs, &[17, 39, 0], &[2, 26, 8]);

    assert_eq!(observed[0], Some(17));
    assert_eq!(observed[1], Some(39));
    assert!((confs[1] - 0.99).abs() < 1e-6);
    assert_eq!(observed[5], Some(2));
    assert_eq!(observed[6], Some(26));
    assert_eq!(observed[7], Some(8));
    assert_eq!(observed[8], None);
}

#[test]
fn player_id_matching_is_case_and_punctuation_tolerant() {
    assert!(player_name_matches("Wind", "WIND"));
    assert!(player_name_matches("  Wind_123  ", "wind123"));
    assert!(!player_name_matches("Wisp", "WIND"));
}

#[test]
fn confirmed_local_hero_gets_primary_slot_when_role_ocr_is_missing() {
    let mut state = AppState::new(AppConfig::default());
    state.ally_side = Side::Dire;
    state.detected_dire = [Some(11), Some(22), Some(33), Some(44), Some(55)];
    state.detected_dire_roles = [None; 5];
    state.my_hero_id = Some(44);
    state.config.primary_role = Position::Mid.pos_id();

    let slots = state.effective_ally_slots();
    assert_eq!(slots[Position::Mid.index()], Some(44));
    assert_eq!(slots.iter().filter(|slot| slot.is_some()).count(), 5);
}

#[test]
fn configured_player_slot_stays_empty_until_local_hero_is_detected() {
    let mut state = AppState::new(AppConfig::default());
    state.ally_side = Side::Dire;
    state.detected_dire = [Some(11), Some(22), Some(33), None, Some(55)];
    state.detected_dire_roles = [None; 5];
    state.my_player_slot = Some((Side::Dire, 3));
    state.config.primary_role = Position::Mid.pos_id();

    let slots = state.effective_ally_slots();
    assert_eq!(slots[Position::Mid.index()], None);
    assert_eq!(slots.iter().filter(|slot| slot.is_some()).count(), 4);
}

#[test]
#[ignore = "hits live OpenDota/Valve/Steam CDN and initializes WinRT OCR"]
fn live_pipeline_smoke_test() {
    let ocr = RoleOcr::new();
    println!("OCR lang_tag = {}", ocr.lang_tag);
    assert!(
        ocr.lang_tag.to_lowercase().contains("zh"),
        "expected zh OCR pack, got {}",
        ocr.lang_tag
    );

    let mut db = HeroDb::load_from_cache();
    let n = db
        .refresh_from_opendota(true)
        .expect("opendota refresh failed");
    let zh_count = db.heroes.values().filter(|h| h.zh_name.is_some()).count();
    println!("Heroes = {}, zh_names = {}", n, zh_count);
    assert!(n >= 120);
    assert!(zh_count >= 120);
    println!(
        "Sample names: AM={}, Riki={}, Sven={}",
        db.hero_name(1),
        db.hero_name(32),
        db.hero_name(18)
    );

    let (ok, failed) =
        db.download_missing_templates(false, |d, t| println!("Downloaded {}/{}", d, t));
    let tpl_count = db.template_count();
    println!(
        "Templates total = {} (newly downloaded = {}, failed = {})",
        tpl_count, ok, failed
    );
    assert!(
        tpl_count >= 120,
        "expected >=120 templates, got {}",
        tpl_count
    );

    let matcher = PortraitMatcher::load_all();
    let sample_ids = [1u32, 2, 5, 17, 18, 26, 32, 44, 74, 137];
    let mut hits = 0usize;
    for &id in &sample_ids {
        let p = AppConfig::templates_dir().join(format!("{}.png", id));
        let img = image::open(&p).expect("open template").to_rgba8();
        // Simulate top-bar slight frame crop + 1.08x brightness shift
        let w = img.width();
        let h = img.height();
        let mut framed =
            image::imageops::crop_imm(&img, w / 20, h / 20, w * 9 / 10, h * 9 / 10).to_image();
        for px in framed.pixels_mut() {
            px[0] = ((px[0] as f32 * 1.08).min(255.0)) as u8;
            px[1] = ((px[1] as f32 * 1.08).min(255.0)) as u8;
            px[2] = ((px[2] as f32 * 1.08).min(255.0)) as u8;
        }
        match matcher.match_slot(&framed, 0.04, 0.48, 0.03) {
            MatchOutcome::Matched {
                hero_id,
                score,
                margin,
                ..
            } if hero_id == id => {
                hits += 1;
                println!(
                    "MATCH {} ({}) -> {:.3} Δ{:.3}",
                    id,
                    db.hero_name(id),
                    score,
                    margin
                );
            }
            other => println!("MISS {} ({}) -> {:?}", id, db.hero_name(id), other),
        }
    }
    assert_eq!(
        hits,
        sample_ids.len(),
        "expected 10/10 framed+brightened matches"
    );

    // Test live OpenDota laneRoles + solver on AM (1), Storm (17), Axe (2), Lion (26), CM (5)
    let lineup = [1u32, 17, 2, 26, 5];
    for &hid in &lineup {
        let p = db.fetch_lane_role_if_missing(hid);
        println!("laneRoles {} ({}) = {:?}", hid, db.hero_name(hid), p);
    }
    let prior = RolePriorData {
        pos_rates: db.pos_rates.clone(),
        stratz_qualified: HashMap::new(),
        lane_probs: db.lane_probs.clone(),
        role_tags: db.role_tags_map(),
        user_overrides: HashMap::new(),
    };
    let res = solver::infer_enemy_positions(&lineup, &HashMap::new(), &prior);
    for (i, slot) in res.slots.iter().enumerate() {
        let s = slot.as_ref().unwrap();
        println!(
            "Pos {}: {} ({}) conf={:.0}% alts={:?}",
            i + 1,
            db.hero_name(s.hero_id),
            s.hero_id,
            s.confidence * 100.0,
            s.alternatives
        );
    }
    assert_eq!(res.slots.iter().filter(|s| s.is_some()).count(), 5);
}

#[test]
#[ignore = "evaluates the 2 user-uploaded real Dota 2 draft screenshots"]
fn test_real_user_screenshots() {
    let screenshot = |name: &str| -> Option<std::path::PathBuf> {
        std::env::var_os(name).map(std::path::PathBuf::from)
    };
    let Some(img1_path) = screenshot("ROSH_TEST_SCREENSHOT_IMG1") else {
        eprintln!("set ROSH_TEST_SCREENSHOT_IMG1/IMG2/INGAME/BOT to run this ignored test");
        return;
    };
    let Some(img2_path) = screenshot("ROSH_TEST_SCREENSHOT_IMG2") else {
        eprintln!("set ROSH_TEST_SCREENSHOT_IMG2 to run this ignored test");
        return;
    };
    let Some(ingame_path) = screenshot("ROSH_TEST_SCREENSHOT_INGAME") else {
        eprintln!("set ROSH_TEST_SCREENSHOT_INGAME to run this ignored test");
        return;
    };
    let Some(bot_path) = screenshot("ROSH_TEST_SCREENSHOT_BOT") else {
        eprintln!("set ROSH_TEST_SCREENSHOT_BOT to run this ignored test");
        return;
    };
    let db = HeroDb::load_from_cache();
    let matcher = PortraitMatcher::load_all();
    let ocr = RoleOcr::new();
    println!("Loaded templates, OCR={}", ocr.lang_tag);

    // Exact measured card bounds on img1 (1858x185, topY=30) & img2 (1826x194, topY=31)
    let cases = [
        (
            "img1_0_22",
            img1_path.as_path(),
            30u32,
            [31u32, 180, 329, 477, 626],
            [1110u32, 1258, 1403, 1555, 1704],
            130u32,
            72u32,
            126u32, // role row offset from topY (y=156..178)
        ),
        (
            "img2_0_03",
            img2_path.as_path(),
            31u32,
            [16u32, 165, 314, 463, 612],
            [1095u32, 1242, 1390, 1540, 1689],
            129u32,
            71u32,
            124u32,
        ),
    ];

    for (label, path, top_y, rad_xs, dire_xs, cw, ch, role_off) in cases {
        println!("\n========== {} ==========", label);
        let img = image::open(path).expect("open screenshot").to_rgba8();

        for (side_name, xs) in [("RAD", rad_xs), ("DIRE", dire_xs)] {
            let mut role_crops = Vec::new();
            for (i, &x0) in xs.iter().enumerate() {
                let full_card = image::imageops::crop_imm(&img, x0, top_y + 6, cw, ch).to_image();
                // Upper-middle clutter-free portrait (skip top player bar, bottom rank/i/badge, side slant)
                let ux = x0 + (cw as f32 * 0.14) as u32;
                let uy = top_y + 6 + (ch as f32 * 0.04) as u32;
                let uw = (cw as f32 * 0.72) as u32;
                let uh = (ch as f32 * 0.62) as u32;
                let upper_card = image::imageops::crop_imm(&img, ux, uy, uw, uh).to_image();

                // Compute brightness/saturation stats for empty & hover detection
                let (mean_l, std_l, mean_sat) = img_stats(&upper_card);

                let m_raw = matcher.match_slot(&full_card, 0.04, 0.44, 0.02);
                println!(
                    "{}[{}] stats(L={:.2},std={:.2},sat={:.2}) | MATCH={}",
                    side_name,
                    i,
                    mean_l,
                    std_l,
                    mean_sat,
                    format_match(&m_raw, &db)
                );

                let ry = (top_y + role_off).min(img.height().saturating_sub(24));
                let rh = 24u32.min(img.height() - ry);
                let rc = image::imageops::crop_imm(&img, x0, ry, cw.min(img.width() - x0), rh)
                    .to_image();
                role_crops.push(rc);
            }
            let arr: [RgbaImage; 5] = role_crops.try_into().unwrap();
            let (roles, hits, raw_texts) = ocr.read_team_roles(&arr);
            println!("  {} OCR hits={}:", side_name, hits);
            for i in 0..5 {
                println!(
                    "    slot {} => {:?} (raw={:?})",
                    i,
                    roles[i].map(|p| p.label_zh()),
                    raw_texts[i]
                );
            }
        }
    }

    let mut db2 = HeroDb::load_from_cache();

    // Test TRUE full-screen 16:9 in-game screenshot using default_16x9_draft_rois() directly!
    println!("\n========== TRUE_INGAME_16x9 (default_16x9_draft_rois!) ==========");
    let ingame = image::open(ingame_path)
        .expect("open ingame screenshot")
        .to_rgba8();
    let (rad_p, dire_p, _, _) = config::default_16x9_draft_rois();
    let mut rad_ids = Vec::new();
    let mut dire_ids = Vec::new();
    for (i, rect) in rad_p.iter().enumerate() {
        let c = capture::crop_norm(&ingame, *rect);
        let st = PortraitMatcher::portrait_zone_stats(&c);
        let m = matcher.match_slot(&c, 0.04, 0.45, 0.02);
        println!(
            "INGAME RAD[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
            i,
            st.0,
            st.1,
            st.2,
            format_match(&m, &db2)
        );
        if let MatchOutcome::Matched { hero_id, .. } = m {
            rad_ids.push(hero_id);
        }
    }
    for (i, rect) in dire_p.iter().enumerate() {
        let c = capture::crop_norm(&ingame, *rect);
        let st = PortraitMatcher::portrait_zone_stats(&c);
        let m = matcher.match_slot(&c, 0.04, 0.45, 0.02);
        println!(
            "INGAME DIRE[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
            i,
            st.0,
            st.1,
            st.2,
            format_match(&m, &db2)
        );
        if let MatchOutcome::Matched { hero_id, .. } = m {
            dire_ids.push(hero_id);
        }
    }
    // Run solver on Dire detected heroes
    for &hid in &dire_ids {
        let _ = db2.fetch_lane_role_if_missing(hid);
    }
    let prior_d = RolePriorData {
        pos_rates: db2.pos_rates.clone(),
        stratz_qualified: HashMap::new(),
        lane_probs: db2.lane_probs.clone(),
        role_tags: db2.role_tags_map(),
        user_overrides: HashMap::new(),
    };
    let res_d = solver::infer_enemy_positions(&dire_ids, &HashMap::new(), &prior_d);
    println!("\nINGAME DIRE inferred positions:");
    for (i, slot) in res_d.slots.iter().enumerate() {
        if let Some(s) = slot {
            println!(
                "  Pos {}: {} ({}) conf={:.0}%",
                i + 1,
                db2.hero_name(s.hero_id),
                s.hero_id,
                s.confidence * 100.0
            );
        }
    }

    // Test live bot-game screenshot (media_1797785165947_6352f653.jpg)
    println!("\n========== BOT_GAME_SCREENSHOT (default_16x9_draft_rois!) ==========");
    let bot = image::open(bot_path)
        .expect("open bot screenshot")
        .to_rgba8();
    for (i, rect) in rad_p.iter().enumerate() {
        let c = capture::crop_norm(&bot, *rect);
        let st = PortraitMatcher::portrait_zone_stats(&c);
        let m = matcher.match_slot(&c, 0.04, 0.46, 0.03);
        println!(
            "BOT RAD[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
            i,
            st.0,
            st.1,
            st.2,
            format_match(&m, &db2)
        );
    }
    for (i, rect) in dire_p.iter().enumerate() {
        let c = capture::crop_norm(&bot, *rect);
        let st = PortraitMatcher::portrait_zone_stats(&c);
        let m = matcher.match_slot(&c, 0.04, 0.46, 0.03);
        println!(
            "BOT DIRE[{}] stats(L={:.2},std={:.2},sat={:.2}) => {}",
            i,
            st.0,
            st.1,
            st.2,
            format_match(&m, &db2)
        );
    }
    let center_bot = capture::crop_norm(&bot, NormRect::new(0.43, 0.00, 0.14, 0.11));
    println!("BOT center OCR = {:?}", ocr.read_draft_phase(&center_bot));
    let self_bot = capture::crop_norm(&bot, NormRect::new(0.06, 0.11, 0.25, 0.12));
    println!("BOT self-hero banner OCR = {:?}", ocr.read_role(&self_bot));
    let center_in = capture::crop_norm(&ingame, NormRect::new(0.43, 0.00, 0.14, 0.11));
    println!("INGAME center OCR = {:?}", ocr.read_draft_phase(&center_in));
    let self_in = capture::crop_norm(&ingame, NormRect::new(0.06, 0.11, 0.25, 0.12));
    println!(
        "INGAME self-hero banner OCR = {:?}",
        ocr.read_role(&self_in)
    );

    // Test live enemy position inference on img1 Radiant lineup: Necro(36), Undying(85), Primal Beast(137), Clockwerk(51)
    let enemy = [36u32, 85, 137, 51];
    for &hid in &enemy {
        let p = db2.fetch_lane_role_if_missing(hid);
        println!(
            "img1 enemy laneRoles {} ({}) = {:?}",
            hid,
            db2.hero_name(hid),
            p
        );
    }
    let prior = RolePriorData {
        pos_rates: db2.pos_rates.clone(),
        stratz_qualified: HashMap::new(),
        lane_probs: db2.lane_probs.clone(),
        role_tags: db2.role_tags_map(),
        user_overrides: HashMap::new(),
    };
    let res = solver::infer_enemy_positions(&enemy, &HashMap::new(), &prior);
    println!("\nimg1 inferred enemy Radiant positions (without STRATZ qual yet):");
    for (i, slot) in res.slots.iter().enumerate() {
        if let Some(s) = slot {
            println!(
                "  Pos {}: {} ({}) conf={:.0}% alts={:?}",
                i + 1,
                db2.hero_name(s.hero_id),
                s.hero_id,
                s.confidence * 100.0,
                s.alternatives
            );
        } else {
            println!("  Pos {}: (空位待选)", i + 1);
        }
    }
}

#[test]
#[ignore = "runs Rust enemy solver for 4v4 last-pick Mid and 2v2 early Mid scenarios"]
fn test_mid_draft_scenarios() {
    let mut db = HeroDb::load_from_cache();
    let scenarios: [(&str, &[u32]); 2] = [
        ("Scenario1_4v4_LastPickMid", &[8, 29, 26, 5]),
        ("Scenario2_2v2_EarlyMid", &[26, 5]),
    ];
    for (name, enemy) in scenarios {
        println!("\n=== {} ===", name);
        for &hid in enemy {
            let p = db.fetch_lane_role_if_missing(hid);
            println!("  laneRoles {} ({}) = {:?}", hid, db.hero_name(hid), p);
        }
        let prior = RolePriorData {
            pos_rates: db.pos_rates.clone(),
            stratz_qualified: HashMap::new(),
            lane_probs: db.lane_probs.clone(),
            role_tags: db.role_tags_map(),
            user_overrides: HashMap::new(),
        };
        let res = solver::infer_enemy_positions(enemy, &HashMap::new(), &prior);
        for (i, slot) in res.slots.iter().enumerate() {
            if let Some(s) = slot {
                println!(
                    "  Dire Pos {}: {} ({}) conf={:.0}% alts={:?}",
                    i + 1,
                    db.hero_name(s.hero_id),
                    s.hero_id,
                    s.confidence * 100.0,
                    s.alternatives
                );
            } else {
                println!("  Dire Pos {}: (空)", i + 1);
            }
        }
    }
}

#[test]
#[ignore = "tests Valve Chinese item catalog and OpenDota 5v5 matchup build query"]
fn test_post_draft_5v5_build_pipeline() {
    let hero_db = HeroDb::load_from_cache();
    let mut item_db = ItemDb::load_from_cache();
    let count = item_db
        .refresh_from_valve(true)
        .expect("valve itemlist failed");
    println!("Valve Chinese items loaded: {}", count);
    assert!(count >= 150);
    for slug in [
        "diffusal_blade",
        "manta",
        "disperser",
        "black_king_bar",
        "sphere",
        "skadi",
    ] {
        let (zh, _) = item_db.display_by_slug(slug);
        println!("  {} => {}", slug, zh);
    }

    // Scenario 1 completed 10-hero game: Riki Mid (32) vs Jugg(8), Puck(13), Tide(29), Lion(26), CM(5)
    let enemies = [8u32, 13, 29, 26, 5];
    let matches = builds::fetch_opendota_matchup_builds(32, Position::Mid, &enemies, &item_db)
        .expect("opendota matchup query failed");
    println!("OpenDota matched games: {}", matches.len());
    assert!(!matches.is_empty());
    for m in &matches {
        let ov: Vec<String> = m
            .overlap_enemies
            .iter()
            .map(|id| hero_db.hero_name(*id))
            .collect();
        let tl: Vec<String> = m
            .timeline
            .iter()
            .take(7)
            .map(|i| format!("{} {}", i.time_text, i.zh_name))
            .collect();
        println!(
            "  match={} {} KDA={} dur={} overlap={:?} | {}",
            m.match_id,
            if m.won { "胜" } else { "负" },
            m.kda,
            m.duration_text,
            ov,
            tl.join(" -> ")
        );
    }
    let tips = builds::build_matchup_tips(&enemies, Position::Mid, None, &item_db, |id| {
        hero_db.hero_name(id)
    });
    println!("Matchup tips ({}):", tips.len());
    for t in &tips {
        println!("  [{}] {} - {}", t.priority, t.zh_name, t.reason);
    }
}

#[test]
#[ignore = "verifies local VPK Arcana/Persona extraction, GSI install, and 10/10 real match accuracy"]
fn test_vpk_arcana_and_real_match_10_of_10() {
    let db = HeroDb::load_from_cache();
    let sum =
        vpk::ensure_vpk_portraits_extracted(&db, true).expect("VPK portrait extraction failed");
    println!(
        "VPK extracted from {:?}: topbar={} selection={}",
        sum.dota_dir, sum.topbar_count, sum.selection_count
    );
    assert!(
        sum.topbar_count >= 170,
        "expected >=170 topbar portraits (base + Arcana/Persona)"
    );
    assert!(
        sum.selection_count >= 170,
        "expected >=170 selection portraits"
    );

    // Verify BGRA8888 channel order on Axe alt portrait (hero 2 = Axe -> red > blue!)
    let axe_alt_path = AppConfig::vpk_templates_dir().join("2_alt.png");
    if axe_alt_path.exists() {
        let im = image::open(&axe_alt_path).unwrap().to_rgba8();
        let (mut sr, mut sb) = (0u64, 0u64);
        for p in im.pixels() {
            sr += p[0] as u64;
            sb += p[2] as u64;
        }
        println!(
            "BGRA sanity check (2_alt.png Axe): sum_R={} sum_B={}",
            sr, sb
        );
        assert!(
            sr > sb,
            "Axe alt portrait should have R > B (BGRA->RGBA swap correct)"
        );
    }

    // Verify Juggernaut Arcana, Rubick Arcana, and Pudge Persona exist in vpk_templates
    for fname in ["8_alt1.png", "86_alt.png", "14_persona1.png"] {
        let p = AppConfig::vpk_templates_dir().join(fname);
        assert!(
            p.exists(),
            "expected extracted VPK Arcana/Persona portrait {}",
            fname
        );
    }

    // Install official Dota 2 GSI config
    let (gsi_path, created) = gsi::ensure_gsi_config_installed(41937).expect("GSI install failed");
    println!(
        "GSI config installed at {:?} (newly_created={})",
        gsi_path, created
    );

    // Reload matcher with ALL VPK Arcana/Persona portraits!
    let matcher = PortraitMatcher::load_all();
    println!(
        "Total matcher feature vectors loaded: {}",
        matcher.template_vec_count()
    );

    // 1. REAL USER MATCH `last_draft_topbar.png` (3840x313 strip) — MUST HIT 10/10 INCLUDING JUGG ARCANA & RUBICK ARCANA!
    let real_strip_path = AppConfig::app_data_dir()
        .join("debug")
        .join("last_draft_topbar.png");
    let strip = image::open(&real_strip_path)
        .expect("open last_draft_topbar.png")
        .to_rgba8();
    let cfg = AppConfig::default();
    let strip_rect = compute_top_strip(&cfg);
    let mut outcomes: [MatchOutcome; 10] = std::array::from_fn(|_| MatchOutcome::Empty);
    println!("\n=== REAL MATCH last_draft_topbar.png (3840x313) ===");
    for (i, (outcome, rect)) in outcomes
        .iter_mut()
        .zip(cfg.radiant_portraits.iter())
        .take(5)
        .enumerate()
    {
        let c = capture::crop_norm_inside_strip(&strip, *rect, strip_rect);
        *outcome = matcher.match_slot(
            &c,
            cfg.inner_crop_ratio,
            cfg.match_threshold,
            cfg.match_margin,
        );
        println!("  RAD[{}]  => {}", i, format_match(outcome, &db));
    }
    for (i, (outcome, rect)) in outcomes
        .iter_mut()
        .skip(5)
        .zip(cfg.dire_portraits.iter())
        .take(5)
        .enumerate()
    {
        let c = capture::crop_norm_inside_strip(&strip, *rect, strip_rect);
        *outcome = matcher.match_slot(
            &c,
            cfg.inner_crop_ratio,
            cfg.match_threshold,
            cfg.match_margin,
        );
        println!("  DIRE[{}] => {}", i, format_match(outcome, &db));
    }
    let (resolved, confs) = PortraitMatcher::resolve_10_slots(
        &outcomes,
        &HashSet::new(),
        cfg.match_threshold,
        cfg.match_margin,
    );
    let expected_rad = [Some(110), Some(73), Some(113), Some(56), Some(53)];
    let expected_dire = [Some(85), Some(45), Some(137), Some(8), Some(86)];
    println!("Resolved 10 slots: {:?}", resolved);
    println!("Confidences: {:?}", confs);
    assert_eq!(&resolved[0..5], &expected_rad, "RAD 5/5 mismatch!");
    assert_eq!(
        &resolved[5..10],
        &expected_dire,
        "DIRE 5/5 (including Jugg Arcana #8 & Rubick Arcana #86) mismatch!"
    );

    // 2. Verify img1 Pudge Persona (DIRE[2]: x=1403, y=36, 130x72) now matches hero #14!
    let Some(img1_path) =
        std::env::var_os("ROSH_TEST_SCREENSHOT_IMG1").map(std::path::PathBuf::from)
    else {
        eprintln!("set ROSH_TEST_SCREENSHOT_IMG1 to run this ignored test");
        return;
    };
    let img1 = image::open(img1_path).expect("open img1").to_rgba8();
    let pudge_crop = image::imageops::crop_imm(&img1, 1403, 36, 130, 72).to_image();
    let pudge_m = matcher.match_slot(&pudge_crop, 0.04, 0.44, 0.02);
    println!(
        "\n=== img1 DIRE[2] Toy Butcher Pudge Persona => {} ===",
        format_match(&pudge_m, &db)
    );
    match pudge_m {
        MatchOutcome::Matched { hero_id, .. } => {
            assert_eq!(hero_id, 14, "Expected Pudge (#14) for Toy Butcher Persona!")
        }
        other => panic!("Expected Matched Pudge (#14), got {:?}", other),
    }

    // 3. Verify Traditional/Simplified self-hero matching ("兽" -> 137 獸)
    let zh_list: Vec<(u32, String)> = db
        .heroes
        .iter()
        .filter_map(|(id, h)| h.zh_name.clone().map(|z| (*id, z)))
        .collect();
    assert_eq!(
        ocr::match_hero_name_in_text("使用英雄 · 兽", &zh_list),
        Some(137)
    );
    assert_eq!(
        ocr::match_hero_name_in_text("使用英雄 · 獸", &zh_list),
        Some(137)
    );

    // 4. Verify HeroGridScanner loads all selection templates & custom user grid configs
    let gs = HeroGridScanner::load(&db);
    assert!(
        gs.has_templates(),
        "HeroGridScanner should load >=80 VPK selection templates"
    );
    println!(
        "HeroGridScanner ready: selection_templates={}",
        vpk::vpk_selection_count()
    );
}

fn img_stats(img: &RgbaImage) -> (f32, f32, f32) {
    let n = (img.width() * img.height()) as f32;
    let (mut sl, mut sl2, mut ss) = (0.0f32, 0.0f32, 0.0f32);
    for p in img.pixels() {
        let (r, g, b) = (
            p[0] as f32 / 255.0,
            p[1] as f32 / 255.0,
            p[2] as f32 / 255.0,
        );
        let l = 0.299 * r + 0.587 * g + 0.114 * b;
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let sat = if mx > 0.01 { (mx - mn) / mx } else { 0.0 };
        sl += l;
        sl2 += l * l;
        ss += sat;
    }
    let ml = sl / n;
    let std = (sl2 / n - ml * ml).max(0.0).sqrt();
    (ml, std, ss / n)
}
