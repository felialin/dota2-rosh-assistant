use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

const INTENT_COUNT: usize = 3;
const INTENT_FARM: usize = 0;
const INTENT_GANK: usize = 1;
const INTENT_SHADOW: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TeamSide {
    Radiant,
    Dire,
}

impl TeamSide {
    fn from_team_id(team: u32) -> Option<Self> {
        match team {
            2 => Some(Self::Radiant),
            3 => Some(Self::Dire),
            _ => None,
        }
    }

    fn opposite(self) -> Self {
        match self {
            Self::Radiant => Self::Dire,
            Self::Dire => Self::Radiant,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RoleClass {
    Carry,   // Pos 1
    Core,    // Pos 2 / 3
    Support, // Pos 4 / 5
}

#[derive(Clone)]
struct Edge {
    to: usize,
    walk_distance: f32,
    via_gate: bool,
    gate_secs: f32,
}

#[derive(Clone)]
struct ZoneInfo {
    id: String,
    owner: Option<TeamSide>,
    center_x: f32,
    center_y: f32,
    camp_count: usize,
    has_radiant_tower: bool,
    has_dire_tower: bool,
    is_radiant_base: bool,
    is_dire_base: bool,
    is_farm_jungle: bool,
    is_outer_lane: bool,
    is_river_or_mid: bool,
    edges: Vec<Edge>,
}

impl ZoneInfo {
    fn has_tower_for(&self, side: TeamSide) -> bool {
        match side {
            TeamSide::Radiant => self.has_radiant_tower,
            TeamSide::Dire => self.has_dire_tower,
        }
    }

    fn is_base_for(&self, side: TeamSide) -> bool {
        match side {
            TeamSide::Radiant => self.is_radiant_base,
            TeamSide::Dire => self.is_dire_base,
        }
    }
}

#[derive(Clone)]
struct Sighting {
    time: f32,
    x: f32,
    y: f32,
    zone: usize,
}

#[derive(Clone)]
struct HeroFrame {
    team: u32,
    hero: String,
    x: f32,
    y: f32,
    zone: usize,
    health: i32,
    alive: bool,
}

struct SampleFrame {
    time: f32,
    heroes: Vec<HeroFrame>,
}

#[derive(Clone)]
struct DeathEvent {
    time: f32,
    victim: String,
    victim_team: u32,
    attacker: Option<String>,
}

#[derive(Default, Clone)]
struct BucketStats {
    samples: [usize; 3],
    top1: [usize; 3],
    top2: [usize; 3],
    nll_sum: [f64; 3],
    brier_sum: [f64; 3],
}

impl BucketStats {
    fn record(&mut self, bucket: usize, probs: &[f32], true_zone: usize) {
        self.samples[bucket] += 1;
        let mut best1 = 0usize;
        let mut best2 = 0usize;
        let mut p1 = -1.0f32;
        let mut p2 = -1.0f32;
        for (i, &p) in probs.iter().enumerate() {
            if p > p1 {
                p2 = p1;
                best2 = best1;
                p1 = p;
                best1 = i;
            } else if p > p2 {
                p2 = p;
                best2 = i;
            }
        }
        if best1 == true_zone {
            self.top1[bucket] += 1;
        }
        if best1 == true_zone || best2 == true_zone {
            self.top2[bucket] += 1;
        }
        let pt = probs[true_zone].clamp(1e-4, 1.0) as f64;
        self.nll_sum[bucket] += -pt.ln();
        let mut brier = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            let target = if i == true_zone { 1.0 } else { 0.0 };
            let d = p as f64 - target;
            brier += d * d;
        }
        self.brier_sum[bucket] += brier;
    }

    fn add(&mut self, other: &Self) {
        for b in 0..3 {
            self.samples[b] += other.samples[b];
            self.top1[b] += other.top1[b];
            self.top2[b] += other.top2[b];
            self.nll_sum[b] += other.nll_sum[b];
            self.brier_sum[b] += other.brier_sum[b];
        }
    }
}

#[derive(Default, Clone)]
struct PreGankStats {
    events: usize,
    top3_hits: usize,
    top5_hits: usize,
    ally_half_events: usize,
    ally_half_top2_hits: usize,
    victim_danger_sum: f64,
    bg_danger_sum: f64,
}

impl PreGankStats {
    fn add(&mut self, other: &Self) {
        self.events += other.events;
        self.top3_hits += other.top3_hits;
        self.top5_hits += other.top5_hits;
        self.ally_half_events += other.ally_half_events;
        self.ally_half_top2_hits += other.ally_half_top2_hits;
        self.victim_danger_sum += other.victim_danger_sum;
        self.bg_danger_sum += other.bg_danger_sum;
    }

    fn recall_top3(&self) -> f64 {
        if self.events == 0 {
            0.0
        } else {
            self.top3_hits as f64 * 100.0 / self.events as f64
        }
    }

    fn recall_ally_top2(&self) -> f64 {
        if self.ally_half_events == 0 {
            0.0
        } else {
            self.ally_half_top2_hits as f64 * 100.0 / self.ally_half_events as f64
        }
    }

    fn lift(&self) -> f64 {
        if self.bg_danger_sum <= 1e-9 {
            0.0
        } else {
            self.victim_danger_sum / self.bg_danger_sum
        }
    }
}

#[derive(Default, Clone)]
struct ShadowStats {
    pos_scores: Vec<f32>,
    neg_scores: Vec<f32>,
}

impl ShadowStats {
    fn add(&mut self, other: &Self) {
        self.pos_scores.extend_from_slice(&other.pos_scores);
        self.neg_scores.extend_from_slice(&other.neg_scores);
    }

    fn mean_pos(&self) -> f64 {
        if self.pos_scores.is_empty() {
            0.0
        } else {
            self.pos_scores.iter().map(|&v| v as f64).sum::<f64>() / self.pos_scores.len() as f64
        }
    }

    fn mean_neg(&self) -> f64 {
        if self.neg_scores.is_empty() {
            0.0
        } else {
            self.neg_scores.iter().map(|&v| v as f64).sum::<f64>() / self.neg_scores.len() as f64
        }
    }

    /// Exact Mann-Whitney U ROC-AUC via sorted merge.
    fn auc(&self) -> f64 {
        if self.pos_scores.is_empty() || self.neg_scores.is_empty() {
            return 0.5;
        }
        let mut tagged: Vec<(f32, bool)> =
            Vec::with_capacity(self.pos_scores.len() + self.neg_scores.len());
        for &s in &self.pos_scores {
            tagged.push((s, true));
        }
        for &s in &self.neg_scores {
            tagged.push((s, false));
        }
        tagged.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut rank_sum_pos = 0.0f64;
        let mut i = 0usize;
        while i < tagged.len() {
            let mut j = i + 1;
            while j < tagged.len() && (tagged[j].0 - tagged[i].0).abs() <= 1e-7 {
                j += 1;
            }
            // Average 1-based rank for tied slice [i..j)
            let avg_rank = (i + 1 + j) as f64 * 0.5;
            let pos_in_tie = tagged[i..j].iter().filter(|x| x.1).count();
            rank_sum_pos += avg_rank * pos_in_tie as f64;
            i = j;
        }
        let n_pos = self.pos_scores.len() as f64;
        let n_neg = self.neg_scores.len() as f64;
        (rank_sum_pos - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)
    }
}

#[derive(Default, Clone)]
struct IntentShareAccum {
    by_role: [[f64; INTENT_COUNT]; 3],
    counts: [usize; 3],
}

impl IntentShareAccum {
    fn record(&mut self, role: RoleClass, shares: [f32; INTENT_COUNT]) {
        let ri = match role {
            RoleClass::Carry => 0,
            RoleClass::Core => 1,
            RoleClass::Support => 2,
        };
        self.counts[ri] += 1;
        for (slot, &share) in self.by_role[ri].iter_mut().zip(shares.iter()) {
            *slot += share as f64;
        }
    }

    fn add(&mut self, other: &Self) {
        for ri in 0..3 {
            self.counts[ri] += other.counts[ri];
            for k in 0..INTENT_COUNT {
                self.by_role[ri][k] += other.by_role[ri][k];
            }
        }
    }
}

#[derive(Default, Clone)]
struct ModelMetrics {
    buckets: BucketStats,
    pre_gank: PreGankStats,
    shadow: ShadowStats,
}

impl ModelMetrics {
    fn add(&mut self, other: &Self) {
        self.buckets.add(&other.buckets);
        self.pre_gank.add(&other.pre_gank);
        self.shadow.add(&other.shadow);
    }
}

#[derive(Default, Clone)]
struct EvalSummary {
    hold: ModelMetrics,
    legacy_hmm: ModelMetrics,
    ablation_diff: ModelMetrics,
    intent3: ModelMetrics,
    intent3_marginal_danger: PreGankStats,
    intent3_oracle_exp: ModelMetrics,
    intent_shares: IntentShareAccum,
}

impl EvalSummary {
    fn add(&mut self, other: &Self) {
        self.hold.add(&other.hold);
        self.legacy_hmm.add(&other.legacy_hmm);
        self.ablation_diff.add(&other.ablation_diff);
        self.intent3.add(&other.intent3);
        self.intent3_marginal_danger
            .add(&other.intent3_marginal_danger);
        self.intent3_oracle_exp.add(&other.intent3_oracle_exp);
        self.intent_shares.add(&other.intent_shares);
    }
}

struct EnemyTrackState {
    hero: String,
    role: RoleClass,
    sightings: Vec<Sighting>,
    sighting_idx: usize,
    initialized: bool,
    alive: bool,
    just_respawned: bool,
    last_seen_time: Option<f32>,
    last_seen_zone: usize,
    last_seen_pos: [f32; 2],
    velocity: [f32; 2],
    state_time: f32,
    // Model states
    hold_probs: Vec<f32>,
    legacy_probs: Vec<f32>,
    ablation_probs: Vec<f32>,
    /// Factorized `[zone][intent]` joint probabilities for 3-intent HMM (player-observable exposure).
    intent3_joint: Vec<[f32; INTENT_COUNT]>,
    /// Diagnostic variant using oracle enemy-vision ally exposure.
    intent3_oracle_joint: Vec<[f32; INTENT_COUNT]>,
}

impl EnemyTrackState {
    fn new(hero: String, role: RoleClass, sightings: Vec<Sighting>, zone_count: usize) -> Self {
        Self {
            hero,
            role,
            sightings,
            sighting_idx: 0,
            initialized: false,
            alive: true,
            just_respawned: false,
            last_seen_time: None,
            last_seen_zone: 0,
            last_seen_pos: [0.0, 0.0],
            velocity: [0.0, 0.0],
            state_time: 0.0,
            hold_probs: vec![0.0; zone_count],
            legacy_probs: vec![0.0; zone_count],
            ablation_probs: vec![0.0; zone_count],
            intent3_joint: vec![[0.0; INTENT_COUNT]; zone_count],
            intent3_oracle_joint: vec![[0.0; INTENT_COUNT]; zone_count],
        }
    }

    fn collapse_to_zone(&mut self, zone: usize, init_intents: [f32; INTENT_COUNT]) {
        self.hold_probs.fill(0.0);
        self.hold_probs[zone] = 1.0;

        self.legacy_probs.fill(0.0);
        self.legacy_probs[zone] = 1.0;

        self.ablation_probs.fill(0.0);
        self.ablation_probs[zone] = 1.0;

        for row in &mut self.intent3_joint {
            *row = [0.0; INTENT_COUNT];
        }
        self.intent3_joint[zone] = init_intents;

        for row in &mut self.intent3_oracle_joint {
            *row = [0.0; INTENT_COUNT];
        }
        self.intent3_oracle_joint[zone] = init_intents;
    }

    fn intent3_marginals(&self) -> Vec<f32> {
        self.intent3_joint
            .iter()
            .map(|r| r[0] + r[1] + r[2])
            .collect()
    }

    fn intent3_oracle_marginals(&self) -> Vec<f32> {
        self.intent3_oracle_joint
            .iter()
            .map(|r| r[0] + r[1] + r[2])
            .collect()
    }

    fn intent3_shares(&self) -> [f32; INTENT_COUNT] {
        let mut s = [0.0f32; INTENT_COUNT];
        for row in &self.intent3_joint {
            for k in 0..INTENT_COUNT {
                s[k] += row[k];
            }
        }
        let tot: f32 = s.iter().sum();
        if tot > 1e-6 {
            for v in &mut s {
                *v /= tot;
            }
        }
        s
    }
}

#[derive(Clone)]
struct FrameContext {
    clock: f32,
    enemy_side: TeamSide,
    enemy_base: usize,
    missing_enemies: usize,
    missing_playmakers: usize,
    /// Exposed Ally Pos 1/2/3 core zone weights (observable heuristic, zero fog leakage).
    ally_core_exposure: Vec<f32>,
    /// Diagnostic oracle exposure from Combat Log `visible_<enemy>`.
    ally_core_exposure_oracle: Vec<f32>,
    /// Shadow anchor weights: zones containing or directly behind a visible enemy core.
    shadow_anchor: Vec<f32>,
    has_visible_enemy_core_outside_base: bool,
    /// Enemy farm attractiveness per zone.
    farm_zone_attr: Vec<f32>,
    /// Enemy-owned tower zones.
    enemy_tower_zones: Vec<usize>,
    /// True when at least one alive ally is inside or 1-hop outside `enemy_base` (sieging HG).
    allies_besieging_enemy_base: bool,
}

pub fn run(args: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    if args.len() < 2 || args.len() > 3 {
        eprintln!(
            "用法:\n  单局: cargo run --manifest-path tools/replay_audit/Cargo.toml -- intent <录像.json> <map_geometry_7.42a.json> [视角2|3|both]\n  批量: cargo run --manifest-path tools/replay_audit/Cargo.toml -- intent <data/replay_audit目录> <map_geometry_7.42a.json> [both]"
        );
        std::process::exit(2);
    }
    let input_path = PathBuf::from(&args[0]);
    let geom_path = PathBuf::from(&args[1]);
    let side_arg = args
        .get(2)
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_else(|| "both".to_string());

    let geometry: Value = serde_json::from_slice(&fs::read(&geom_path)?)?;
    if geometry.get("patch").and_then(Value::as_str) != Some("7.42a") {
        return Err("地图数据缺少精确的 7.42a patch 标记".into());
    }
    let zones = parse_zones(&geometry)?;
    let dist_mat = build_shortest_time_matrix(&zones);
    let role_lookup = load_static_role_lookup();

    let mut replay_files = Vec::new();
    if input_path.is_dir() {
        for ent in fs::read_dir(&input_path)? {
            let p = ent?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                replay_files.push(p);
            }
        }
        replay_files.sort();
    } else {
        replay_files.push(input_path);
    }

    let sides: Vec<u32> = match side_arg.as_str() {
        "2" | "radiant" => vec![2],
        "3" | "dire" => vec![3],
        _ => vec![2, 3],
    };

    let mut total = EvalSummary::default();
    let mut dev_split = EvalSummary::default();
    let mut test_split = EvalSummary::default();
    let mut active_perspectives = 0usize;
    let mut valid_match_idx = 0usize;

    for replay_path in &replay_files {
        let replay: Value = serde_json::from_slice(&fs::read(replay_path)?)?;
        let mut match_had_sightings = false;
        let is_held_out = valid_match_idx >= 3;
        for &team in &sides {
            let summary =
                evaluate_replay_perspective(&replay, team, &zones, &dist_mat, &role_lookup)?;
            let n_samples: usize = summary.hold.buckets.samples.iter().sum();
            if n_samples == 0 {
                continue;
            }
            match_had_sightings = true;
            active_perspectives += 1;
            let fname = replay_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("replay.json");
            let tag = if replay_files.len() > 1 {
                if is_held_out {
                    "[TEST]"
                } else {
                    "[DEV] "
                }
            } else {
                ""
            };
            println!(
                "{tag}{} (视角{}) · Top-1(10/20/30s): Hold={:.1}/{:.1}/{:.1}% | Legacy={:.1}/{:.1}/{:.1}% | Abl={:.1}/{:.1}/{:.1}% | 3-Intent={:.1}/{:.1}/{:.1}% · PreGank3(L->3I)={:.0}%->{:.0}% · ShadowAUC={:.3}->{:.3}",
                fname,
                team,
                pct(summary.hold.buckets.top1[0], summary.hold.buckets.samples[0]),
                pct(summary.hold.buckets.top1[1], summary.hold.buckets.samples[1]),
                pct(summary.hold.buckets.top1[2], summary.hold.buckets.samples[2]),
                pct(summary.legacy_hmm.buckets.top1[0], summary.legacy_hmm.buckets.samples[0]),
                pct(summary.legacy_hmm.buckets.top1[1], summary.legacy_hmm.buckets.samples[1]),
                pct(summary.legacy_hmm.buckets.top1[2], summary.legacy_hmm.buckets.samples[2]),
                pct(summary.ablation_diff.buckets.top1[0], summary.ablation_diff.buckets.samples[0]),
                pct(summary.ablation_diff.buckets.top1[1], summary.ablation_diff.buckets.samples[1]),
                pct(summary.ablation_diff.buckets.top1[2], summary.ablation_diff.buckets.samples[2]),
                pct(summary.intent3.buckets.top1[0], summary.intent3.buckets.samples[0]),
                pct(summary.intent3.buckets.top1[1], summary.intent3.buckets.samples[1]),
                pct(summary.intent3.buckets.top1[2], summary.intent3.buckets.samples[2]),
                summary.legacy_hmm.pre_gank.recall_top3(),
                summary.intent3.pre_gank.recall_top3(),
                summary.legacy_hmm.shadow.auc(),
                summary.intent3.shadow.auc(),
            );
            total.add(&summary);
            if is_held_out {
                test_split.add(&summary);
            } else {
                dev_split.add(&summary);
            }
        }
        if match_had_sightings {
            valid_match_idx += 1;
        }
    }

    print_summary_block(
        &format!("全部有效录像 ({active_perspectives} 视角 / {valid_match_idx} 局)"),
        &total,
    );
    if valid_match_idx >= 4 {
        print_summary_block("DEV 调参集 (前 3 局 / 6 视角)", &dev_split);
        print_summary_block(
            "HELD-OUT 验证集 (后 3 局 / 6 视角，未参与调参)",
            &test_split,
        );
    }

    println!("\n--- 3-Intent 模型按角色平均推断意图分布 (Farm / Gank / Shadow) ---");
    for (ri, rname) in [
        (0, "Pos 1 (Carry)"),
        (1, "Pos 2/3 (Core)"),
        (2, "Pos 4/5 (Support)"),
    ] {
        let c = total.intent_shares.counts[ri].max(1) as f64;
        println!(
            "  {:<18}: Farm={:5.1}% · Gank={:5.1}% · Shadow(蹲人)={:5.1}%  (n={})",
            rname,
            total.intent_shares.by_role[ri][INTENT_FARM] * 100.0 / c,
            total.intent_shares.by_role[ri][INTENT_GANK] * 100.0 / c,
            total.intent_shares.by_role[ri][INTENT_SHADOW] * 100.0 / c,
            total.intent_shares.counts[ri],
        );
    }

    println!("\n说明: 已自动跳过缺少英雄名可见性事件的 4 场残缺样本；3-Intent(玩家可见) 严格只用玩家视角正证据 + 公共存活/死亡 + 我方5人位置 + 公共地形暴露度，未读取敌方迷雾真值。");
    Ok(())
}

fn print_summary_block(title: &str, s: &EvalSummary) {
    println!("\n================ {title} ================");
    println!(
        "样本数: 10s(8-15s)={} · 20s(15-25s)={} · 30s(25-40s)={} | 死前10s防Gank样本={} | 露头核心蹲人样本(正={}/负={})",
        s.hold.buckets.samples[0],
        s.hold.buckets.samples[1],
        s.hold.buckets.samples[2],
        s.intent3.pre_gank.events,
        s.intent3.shadow.pos_scores.len(),
        s.intent3.shadow.neg_scores.len(),
    );
    println!(
        "{:<22} | {:>17} | {:>17} | {:>15} | {:>10} | {:>20} | {:>16}",
        "模型",
        "Top-1 (10/20/30s)",
        "Top-2 (10/20/30s)",
        "NLL (10/20/30s)",
        "Brier(20s)",
        "防Gank(T3/己半T2/Lift)",
        "蹲人(AUC/Pos-Neg)"
    );
    println!("{}", "-".repeat(136));
    for (label, m) in [
        ("Hold (末次停留)", &s.hold),
        ("Legacy-HMM (原扩散)", &s.legacy_hmm),
        ("Ablation (修塔+生死)", &s.ablation_diff),
        ("3-Intent (玩家可见)", &s.intent3),
        ("3-Intent (神谕暴露)", &s.intent3_oracle_exp),
    ] {
        print_model_row(label, m);
    }
    println!(
        "  ↳ 3-Intent 纯边缘概率防Gank (不加意图杀伤权重): T3={:4.1}% / 己半T2={:4.1}% / Lift={:4.2}x",
        s.intent3_marginal_danger.recall_top3(),
        s.intent3_marginal_danger.recall_ally_top2(),
        s.intent3_marginal_danger.lift(),
    );
}

fn print_model_row(label: &str, m: &ModelMetrics) {
    let t1_0 = pct(m.buckets.top1[0], m.buckets.samples[0]);
    let t1_1 = pct(m.buckets.top1[1], m.buckets.samples[1]);
    let t1_2 = pct(m.buckets.top1[2], m.buckets.samples[2]);
    let t2_0 = pct(m.buckets.top2[0], m.buckets.samples[0]);
    let t2_1 = pct(m.buckets.top2[1], m.buckets.samples[1]);
    let t2_2 = pct(m.buckets.top2[2], m.buckets.samples[2]);
    let nll0 = mean_f64(m.buckets.nll_sum[0], m.buckets.samples[0]);
    let nll1 = mean_f64(m.buckets.nll_sum[1], m.buckets.samples[1]);
    let nll2 = mean_f64(m.buckets.nll_sum[2], m.buckets.samples[2]);
    let brier20 = mean_f64(m.buckets.brier_sum[1], m.buckets.samples[1]);
    let shadow_delta = m.shadow.mean_pos() - m.shadow.mean_neg();
    println!(
        "{:<22} | {:5.1}/{:5.1}/{:5.1}% | {:5.1}/{:5.1}/{:5.1}% | {:4.2}/{:4.2}/{:4.2} | {:10.4} | {:4.1}%/{:5.1}%/{:4.2}x | {:5.3} ({:+5.3})",
        label,
        t1_0, t1_1, t1_2,
        t2_0, t2_1, t2_2,
        nll0, nll1, nll2,
        brier20,
        m.pre_gank.recall_top3(),
        m.pre_gank.recall_ally_top2(),
        m.pre_gank.lift(),
        m.shadow.auc(),
        shadow_delta,
    );
}

fn evaluate_replay_perspective(
    replay: &Value,
    perspective_team: u32,
    zones: &[ZoneInfo],
    dist_mat: &[Vec<f32>],
    role_lookup: &HashMap<String, RoleClass>,
) -> Result<EvalSummary, Box<dyn Error>> {
    let ally_side = TeamSide::from_team_id(perspective_team).ok_or("视角阵营只能是 2 或 3")?;
    let enemy_side = ally_side.opposite();
    let enemy_team = if perspective_team == 2 { 3 } else { 2 };
    let tick_rate = replay_tick_rate(replay);

    let mut ally_heroes = BTreeSet::new();
    let mut enemy_heroes = BTreeSet::new();
    for row in replay
        .get("roster")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 roster")?
    {
        let Some(team) = row.get("team").and_then(Value::as_u64).map(|v| v as u32) else {
            continue;
        };
        let Some(raw) = row.get("hero").and_then(Value::as_str) else {
            continue;
        };
        let name = canonical_hero_name(raw);
        if team == perspective_team {
            ally_heroes.insert(name);
        } else if team == enemy_team {
            enemy_heroes.insert(name);
        }
    }

    let frames = parse_sample_frames(replay, zones)?;
    if frames.is_empty() {
        return Ok(EvalSummary::default());
    }

    // Build truth index for sighting fallback (only when combat log lacks location_x/y)
    let mut truth_by_hero: HashMap<String, Vec<(f32, f32, f32, usize)>> = HashMap::new();
    for f in &frames {
        for h in &f.heroes {
            truth_by_hero
                .entry(h.hero.clone())
                .or_default()
                .push((f.time, h.x, h.y, h.zone));
        }
    }

    let enemy_sightings = collect_hero_sightings(
        replay,
        perspective_team,
        &enemy_heroes,
        &truth_by_hero,
        zones,
        tick_rate,
    );
    let total_enemy_sightings: usize = enemy_sightings.values().map(|v| v.len()).sum();
    if total_enemy_sightings < 50 {
        return Ok(EvalSummary::default());
    }
    // Diagnostic-only oracle exposure timestamps (when enemy actually had vision of ally)
    let ally_oracle_sightings = collect_hero_sightings(
        replay,
        enemy_team,
        &ally_heroes,
        &truth_by_hero,
        zones,
        tick_rate,
    );
    let deaths = collect_hero_deaths(replay, tick_rate);
    let ally_nw_timeline = collect_team_networth_timeline(replay, &ally_heroes, tick_rate);

    let enemy_roles = assign_team_roles(&enemy_heroes, role_lookup);
    let ally_static_roles = assign_team_roles(&ally_heroes, role_lookup);

    let mut tracks: Vec<EnemyTrackState> = enemy_heroes
        .iter()
        .map(|h| {
            let role = enemy_roles.get(h).copied().unwrap_or(RoleClass::Core);
            let s = enemy_sightings.get(h).cloned().unwrap_or_default();
            EnemyTrackState::new(h.clone(), role, s, zones.len())
        })
        .collect();

    let enemy_base = zones
        .iter()
        .position(|z| z.is_base_for(enemy_side))
        .unwrap_or(0);
    let enemy_tower_zones: Vec<usize> = zones
        .iter()
        .enumerate()
        .filter_map(|(i, z)| z.has_tower_for(enemy_side).then_some(i))
        .collect();
    let farm_zone_attr: Vec<f32> = zones
        .iter()
        .map(|z| {
            let mut w = 0.12f32;
            if z.owner == Some(enemy_side) && !z.is_base_for(enemy_side) {
                w += 0.90 + 0.35 * (z.camp_count as f32).min(5.0);
                if z.is_farm_jungle {
                    w += 0.45;
                }
            } else if z.owner.is_none() {
                w += 0.25 + 0.15 * (z.camp_count as f32).min(3.0);
            } else if z.is_base_for(enemy_side) {
                w = 0.08;
            }
            w
        })
        .collect();

    // Index ally core deaths for Pre-Gank Danger Recall at `t_death - 10s`
    let mut death_checks: Vec<(f32, String, usize, Option<String>)> = Vec::new();
    for d in &deaths {
        if d.victim_team != perspective_team || d.time < 180.0 {
            continue;
        }
        let check_t = (d.time - 10.0).max(0.0);
        // Victim's zone at `t_death` (where the gank actually killed them)
        if let Some(rows) = truth_by_hero.get(&d.victim) {
            if let Some(&(_, _, _, vz)) = rows
                .iter()
                .min_by(|a, b| (a.0 - d.time).abs().total_cmp(&(b.0 - d.time).abs()))
            {
                death_checks.push((check_t, d.victim.clone(), vz, d.attacker.clone()));
            }
        }
    }
    death_checks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut death_check_idx = 0usize;

    // Pointers for oracle ally exposure stream
    let mut ally_oracle_idx: HashMap<String, usize> = HashMap::new();
    let mut ally_oracle_last_seen: HashMap<String, f32> = HashMap::new();
    // Pointers for causal ally networth up to time `t`
    let mut ally_nw_idx: HashMap<String, usize> = HashMap::new();
    let mut ally_nw_cur: HashMap<String, u32> = HashMap::new();

    let mut summary = EvalSummary::default();

    for frame in &frames {
        let t = frame.time;

        // 0. Advance causal ally networth and oracle ally-exposure clocks
        for h in &ally_heroes {
            if let Some(rows) = ally_nw_timeline.get(h) {
                let idx = ally_nw_idx.entry(h.clone()).or_insert(0);
                while *idx < rows.len() && rows[*idx].0 <= t {
                    ally_nw_cur.insert(h.clone(), rows[*idx].1);
                    *idx += 1;
                }
            }
            if let Some(rows) = ally_oracle_sightings.get(h) {
                let idx = ally_oracle_idx.entry(h.clone()).or_insert(0);
                while *idx < rows.len() && rows[*idx].time <= t {
                    ally_oracle_last_seen.insert(h.clone(), rows[*idx].time);
                    *idx += 1;
                }
            }
        }

        // Map current frame heroes by name
        let mut frame_enemies: HashMap<&str, &HeroFrame> = HashMap::new();
        let mut frame_allies: Vec<&HeroFrame> = Vec::new();
        for hf in &frame.heroes {
            if hf.team == enemy_team {
                frame_enemies.insert(hf.hero.as_str(), hf);
            } else if hf.team == perspective_team {
                frame_allies.push(hf);
            }
        }

        // Determine current Ally Pos 1/2/3 cores causally (public team networth >= min 4, else static)
        let ally_core_set =
            infer_causal_ally_cores(&ally_heroes, &ally_nw_cur, &ally_static_roles, t);

        // 1. Ingest all positive enemy sightings up to `t` & public alive/dead transitions
        for tr in &mut tracks {
            let public_alive = frame_enemies
                .get(tr.hero.as_str())
                .map(|h| h.alive)
                .unwrap_or(tr.alive);

            // Process sightings strictly <= t
            while tr.sighting_idx < tr.sightings.len() && tr.sightings[tr.sighting_idx].time <= t {
                let s = tr.sightings[tr.sighting_idx].clone();
                tr.sighting_idx += 1;
                if s.time <= 0.0 {
                    continue;
                }
                if tr.initialized && s.time > tr.state_time {
                    let dt = s.time - tr.state_time;
                    diffuse_legacy(&mut tr.legacy_probs, zones, dt, s.time);
                    tr.state_time = s.time;
                }
                if let Some(prev_t) = tr.last_seen_time {
                    let dt_obs = s.time - prev_t;
                    if (0.5..=6.0).contains(&dt_obs) {
                        let vx = (s.x - tr.last_seen_pos[0]) / dt_obs;
                        let vy = (s.y - tr.last_seen_pos[1]) / dt_obs;
                        let spd = (vx * vx + vy * vy).sqrt();
                        if spd <= 950.0 {
                            tr.velocity = [
                                0.5 * tr.velocity[0] + 0.5 * vx,
                                0.5 * tr.velocity[1] + 0.5 * vy,
                            ];
                        } else {
                            tr.velocity = [0.0, 0.0];
                        }
                    } else if dt_obs > 6.0 {
                        tr.velocity = [0.0, 0.0];
                    }
                }
                let init_i = initial_intent_on_sighting(tr.role, &zones[s.zone], enemy_side);
                tr.collapse_to_zone(s.zone, init_i);
                tr.just_respawned = false;
                tr.last_seen_time = Some(s.time);
                tr.last_seen_zone = s.zone;
                tr.last_seen_pos = [s.x, s.y];
                tr.initialized = true;
                tr.state_time = s.time;
            }

            // Public top-bar alive/dead reset (does NOT touch `legacy_probs` so Legacy stays exact!)
            if tr.alive && !public_alive {
                tr.alive = false;
                tr.just_respawned = false;
                tr.velocity = [0.0, 0.0];
                tr.ablation_probs.fill(0.0);
                tr.ablation_probs[enemy_base] = 1.0;
                for row in &mut tr.intent3_joint {
                    *row = [0.0; INTENT_COUNT];
                }
                tr.intent3_joint[enemy_base] = [1.0, 0.0, 0.0];
                for row in &mut tr.intent3_oracle_joint {
                    *row = [0.0; INTENT_COUNT];
                }
                tr.intent3_oracle_joint[enemy_base] = [1.0, 0.0, 0.0];
                tr.hold_probs.fill(0.0);
                tr.hold_probs[enemy_base] = 1.0;
                tr.last_seen_zone = enemy_base;
                tr.last_seen_time = Some(t);
                tr.state_time = t;
                tr.initialized = true;
            } else if !tr.alive && public_alive {
                tr.alive = true;
                tr.just_respawned = true;
                tr.velocity = [0.0, 0.0];
                let respawn_i = role_base_intent_prior(tr.role);
                tr.ablation_probs.fill(0.0);
                tr.ablation_probs[enemy_base] = 1.0;
                for row in &mut tr.intent3_joint {
                    *row = [0.0; INTENT_COUNT];
                }
                tr.intent3_joint[enemy_base] = respawn_i;
                for row in &mut tr.intent3_oracle_joint {
                    *row = [0.0; INTENT_COUNT];
                }
                tr.intent3_oracle_joint[enemy_base] = respawn_i;
                tr.hold_probs.fill(0.0);
                tr.hold_probs[enemy_base] = 1.0;
                tr.last_seen_zone = enemy_base;
                tr.last_seen_time = Some(t);
                tr.state_time = t;
                tr.initialized = true;
            }
        }

        // 2. Build joint player-observable context for this second
        let ctx = build_frame_context(
            t,
            ally_side,
            enemy_side,
            enemy_base,
            &enemy_tower_zones,
            &farm_zone_attr,
            zones,
            &frame_allies,
            &ally_core_set,
            &ally_oracle_last_seen,
            &tracks,
        );

        // 3. Propagate all models forward to `t`
        for tr in &mut tracks {
            if !tr.initialized || t <= tr.state_time {
                continue;
            }
            let dt = t - tr.state_time;
            let fog_age = tr.last_seen_time.map(|ls| (t - ls).max(0.0)).unwrap_or(0.0);

            // Legacy HMM (identical to forecast_eval.rs)
            diffuse_legacy(&mut tr.legacy_probs, zones, dt, t);
            apply_legacy_tower_prior(&mut tr.legacy_probs, zones, fog_age, dt);

            if tr.alive {
                // Ablation diffusion (enemy towers only + heading + role stay rate, no 3-intent)
                step_ablation_diffusion(
                    &mut tr.ablation_probs,
                    zones,
                    dt,
                    t,
                    fog_age,
                    tr.velocity,
                    tr.role,
                    enemy_side,
                    &ctx.enemy_tower_zones,
                );

                // Full 3-Intent Switching HMM (player-observable exposure)
                let leaving_fountain =
                    tr.just_respawned && fog_age <= 18.0 && !ctx.allies_besieging_enemy_base;
                step_intent3_hmm(
                    &mut tr.intent3_joint,
                    zones,
                    dist_mat,
                    dt,
                    fog_age,
                    tr.velocity,
                    tr.role,
                    leaving_fountain,
                    &ctx,
                    false,
                );

                // Diagnostic 3-Intent with oracle enemy-vision ally exposure
                step_intent3_hmm(
                    &mut tr.intent3_oracle_joint,
                    zones,
                    dist_mat,
                    dt,
                    fog_age,
                    tr.velocity,
                    tr.role,
                    leaving_fountain,
                    &ctx,
                    true,
                );
            }
            tr.state_time = t;
        }

        // 4. Score Fog Zone Top-1 / Top-2 / NLL / Brier on all alive fogged enemies
        for tr in &tracks {
            if !tr.initialized || !tr.alive {
                continue;
            }
            let Some(last_seen) = tr.last_seen_time else {
                continue;
            };
            let age = t - last_seen;
            let Some(bucket) = bucket_index(age) else {
                continue;
            };
            let Some(truth_hf) = frame_enemies.get(tr.hero.as_str()) else {
                continue;
            };
            if !truth_hf.alive {
                continue;
            }
            let true_zone = truth_hf.zone;
            let i3_marg = tr.intent3_marginals();
            let i3_ora_marg = tr.intent3_oracle_marginals();

            summary
                .hold
                .buckets
                .record(bucket, &tr.hold_probs, true_zone);
            summary
                .legacy_hmm
                .buckets
                .record(bucket, &tr.legacy_probs, true_zone);
            summary
                .ablation_diff
                .buckets
                .record(bucket, &tr.ablation_probs, true_zone);
            summary.intent3.buckets.record(bucket, &i3_marg, true_zone);
            summary
                .intent3_oracle_exp
                .buckets
                .record(bucket, &i3_ora_marg, true_zone);
            summary.intent_shares.record(tr.role, tr.intent3_shares());
        }

        // 5. Score Pre-Gank Danger Warning at `t_death - 10s` for Ally Pos 1/2/3 deaths
        while death_check_idx < death_checks.len() && death_checks[death_check_idx].0 <= t {
            let (check_t, ref victim, victim_zone, ref attacker_opt) =
                death_checks[death_check_idx];
            death_check_idx += 1;
            if (t - check_t).abs() > 2.0 {
                continue;
            }
            if !ally_core_set.contains(victim) {
                continue;
            }
            // Only evaluate genuine fog ganks: killer (or >=1 enemy) was missing >= 5s at t_death-10s
            let killer_in_fog = attacker_opt
                .as_ref()
                .and_then(|att| tracks.iter().find(|tr| &tr.hero == att))
                .map(|tr| {
                    tr.initialized
                        && tr.alive
                        && tr.last_seen_time.map(|ls| t - ls >= 5.0).unwrap_or(false)
                })
                .unwrap_or(false);
            if !killer_in_fog {
                continue;
            }

            score_pre_gank(
                &mut summary.hold.pre_gank,
                zones,
                ally_side,
                enemy_base,
                victim_zone,
                &tracks,
                |tr| tr.hold_probs.clone(),
            );
            score_pre_gank(
                &mut summary.legacy_hmm.pre_gank,
                zones,
                ally_side,
                enemy_base,
                victim_zone,
                &tracks,
                |tr| tr.legacy_probs.clone(),
            );
            score_pre_gank(
                &mut summary.ablation_diff.pre_gank,
                zones,
                ally_side,
                enemy_base,
                victim_zone,
                &tracks,
                |tr| tr.ablation_probs.clone(),
            );
            score_pre_gank(
                &mut summary.intent3.pre_gank,
                zones,
                ally_side,
                enemy_base,
                victim_zone,
                &tracks,
                |tr| weighted_danger_probs(&tr.intent3_joint),
            );
            score_pre_gank(
                &mut summary.intent3_marginal_danger,
                zones,
                ally_side,
                enemy_base,
                victim_zone,
                &tracks,
                |tr| tr.intent3_marginals(),
            );
            score_pre_gank(
                &mut summary.intent3_oracle_exp.pre_gank,
                zones,
                ally_side,
                enemy_base,
                victim_zone,
                &tracks,
                |tr| weighted_danger_probs(&tr.intent3_oracle_joint),
            );
        }

        // 6. Score Shadow / Counter-Gank detection every 5s on visible enemy cores outside base
        if (t as i32) % 5 == 0 && t >= 240.0 {
            for vis_tr in &tracks {
                if !vis_tr.initialized || !vis_tr.alive || vis_tr.role == RoleClass::Support {
                    continue;
                }
                let vis_age = vis_tr.last_seen_time.map(|ls| t - ls).unwrap_or(999.0);
                if vis_age > 4.0 || vis_tr.last_seen_zone == enemy_base {
                    continue;
                }
                let anchor_z = vis_tr.last_seen_zone;
                let mut local_zones = vec![anchor_z];
                for e in &zones[anchor_z].edges {
                    local_zones.push(e.to);
                }

                // Ground truth: is ANY fogged alive enemy teammate (age >= 6s) actually in local_zones?
                let mut any_fogged_teammate = false;
                let mut true_shadow = false;
                for other in &tracks {
                    if other.hero == vis_tr.hero || !other.initialized || !other.alive {
                        continue;
                    }
                    let o_age = other.last_seen_time.map(|ls| t - ls).unwrap_or(0.0);
                    if o_age < 6.0 {
                        continue;
                    }
                    any_fogged_teammate = true;
                    if let Some(ohf) = frame_enemies.get(other.hero.as_str()) {
                        if ohf.alive && local_zones.contains(&ohf.zone) {
                            true_shadow = true;
                        }
                    }
                }
                if !any_fogged_teammate {
                    continue;
                }

                let push_shadow = |st: &mut ShadowStats, score: f32| {
                    if true_shadow {
                        st.pos_scores.push(score);
                    } else {
                        st.neg_scores.push(score);
                    }
                };
                push_shadow(
                    &mut summary.hold.shadow,
                    hidden_support_mass(&tracks, &vis_tr.hero, t, &local_zones, |tr| {
                        tr.hold_probs.clone()
                    }),
                );
                push_shadow(
                    &mut summary.legacy_hmm.shadow,
                    hidden_support_mass(&tracks, &vis_tr.hero, t, &local_zones, |tr| {
                        tr.legacy_probs.clone()
                    }),
                );
                push_shadow(
                    &mut summary.ablation_diff.shadow,
                    hidden_support_mass(&tracks, &vis_tr.hero, t, &local_zones, |tr| {
                        tr.ablation_probs.clone()
                    }),
                );
                push_shadow(
                    &mut summary.intent3.shadow,
                    hidden_support_mass(&tracks, &vis_tr.hero, t, &local_zones, |tr| {
                        tr.intent3_marginals()
                    }),
                );
                push_shadow(
                    &mut summary.intent3_oracle_exp.shadow,
                    hidden_support_mass(&tracks, &vis_tr.hero, t, &local_zones, |tr| {
                        tr.intent3_oracle_marginals()
                    }),
                );
            }
        }
    }

    Ok(summary)
}

fn weighted_danger_probs(joint: &[[f32; INTENT_COUNT]]) -> Vec<f32> {
    // Gank and Shadow carry higher ambush lethality than passive Farm.
    joint
        .iter()
        .map(|r| 0.55 * r[INTENT_FARM] + 1.35 * r[INTENT_GANK] + 1.10 * r[INTENT_SHADOW])
        .collect()
}

fn hidden_support_mass<F>(
    tracks: &[EnemyTrackState],
    anchor_hero: &str,
    t: f32,
    local_zones: &[usize],
    probs_fn: F,
) -> f32
where
    F: Fn(&EnemyTrackState) -> Vec<f32>,
{
    let mut sum = 0.0f32;
    for other in tracks {
        if other.hero == anchor_hero || !other.initialized || !other.alive {
            continue;
        }
        let age = other.last_seen_time.map(|ls| t - ls).unwrap_or(0.0);
        if age < 6.0 {
            continue;
        }
        let p = probs_fn(other);
        for &z in local_zones {
            sum += p[z];
        }
    }
    sum
}

fn score_pre_gank<F>(
    stats: &mut PreGankStats,
    zones: &[ZoneInfo],
    ally_side: TeamSide,
    enemy_base: usize,
    victim_zone: usize,
    tracks: &[EnemyTrackState],
    probs_fn: F,
) where
    F: Fn(&EnemyTrackState) -> Vec<f32>,
{
    let mut zone_danger = vec![0.0f32; zones.len()];
    for tr in tracks {
        if !tr.initialized || !tr.alive {
            continue;
        }
        let p = probs_fn(tr);
        for (zi, &pv) in p.iter().enumerate() {
            zone_danger[zi] += pv;
            for e in &zones[zi].edges {
                zone_danger[e.to] += 0.25 * pv;
            }
        }
    }
    // Exclude enemy base from ranking (always dangerous by default)
    let mut non_base: Vec<(usize, f32)> = zone_danger
        .iter()
        .enumerate()
        .filter(|&(zi, _)| zi != enemy_base)
        .map(|(zi, &d)| (zi, d))
        .collect();
    non_base.sort_by(|a, b| b.1.total_cmp(&a.1));

    let rank = non_base
        .iter()
        .position(|&(zi, _)| zi == victim_zone)
        .unwrap_or(zones.len());
    let bg_mean =
        non_base.iter().map(|(_, d)| *d as f64).sum::<f64>() / non_base.len().max(1) as f64;

    stats.events += 1;
    if rank < 3 {
        stats.top3_hits += 1;
    }
    if rank < 5 {
        stats.top5_hits += 1;
    }
    // Also evaluate practical player-side warning: when the victim dies in ally half or river,
    // was the victim's zone ranked Top-2 among all ally-half + river zones (excluding bases)?
    let victim_on_ally_or_river = (zones[victim_zone].owner == Some(ally_side)
        && !zones[victim_zone].is_base_for(ally_side))
        || zones[victim_zone].owner.is_none();
    if victim_on_ally_or_river {
        let mut ally_river: Vec<(usize, f32)> = zone_danger
            .iter()
            .enumerate()
            .filter(|&(zi, _)| {
                (zones[zi].owner == Some(ally_side) && !zones[zi].is_base_for(ally_side))
                    || zones[zi].owner.is_none()
            })
            .map(|(zi, &d)| (zi, d))
            .collect();
        ally_river.sort_by(|a, b| b.1.total_cmp(&a.1));
        let ar_rank = ally_river
            .iter()
            .position(|&(zi, _)| zi == victim_zone)
            .unwrap_or(zones.len());
        stats.ally_half_events += 1;
        if ar_rank < 2 {
            stats.ally_half_top2_hits += 1;
        }
    }
    stats.victim_danger_sum += zone_danger[victim_zone] as f64;
    stats.bg_danger_sum += bg_mean;
}

#[allow(clippy::too_many_arguments)]
fn build_frame_context(
    clock: f32,
    ally_side: TeamSide,
    enemy_side: TeamSide,
    enemy_base: usize,
    enemy_tower_zones: &[usize],
    farm_zone_attr: &[f32],
    zones: &[ZoneInfo],
    frame_allies: &[&HeroFrame],
    ally_core_set: &BTreeSet<String>,
    ally_oracle_last_seen: &HashMap<String, f32>,
    tracks: &[EnemyTrackState],
) -> FrameContext {
    let mut missing_enemies = 0usize;
    let mut missing_playmakers = 0usize;
    let mut visible_enemy_positions: Vec<[f32; 2]> = Vec::new();
    let mut shadow_anchor = vec![0.0f32; zones.len()];
    let mut has_visible_enemy_core_outside_base = false;

    for tr in tracks {
        if !tr.initialized || !tr.alive {
            continue;
        }
        let age = tr.last_seen_time.map(|ls| clock - ls).unwrap_or(999.0);
        if age >= 5.0 {
            missing_enemies += 1;
            if tr.role != RoleClass::Carry {
                missing_playmakers += 1;
            }
        } else {
            visible_enemy_positions.push(tr.last_seen_pos);
            let z = tr.last_seen_zone;
            if z != enemy_base && tr.role != RoleClass::Support {
                has_visible_enemy_core_outside_base = true;
                // Deeper visible enemy core (pushed into river/ally half) invites stronger shadow/bait
                let depth_mult = if zones[z].owner == Some(ally_side) {
                    1.35
                } else if zones[z].owner.is_none() {
                    1.15
                } else {
                    0.85
                };
                let core_mult = if tr.role == RoleClass::Carry {
                    1.25
                } else {
                    1.0
                };
                let base_w = depth_mult * core_mult;
                shadow_anchor[z] += base_w;
                for e in &zones[z].edges {
                    // Fog neighbors toward enemy side / river behind the visible core are prime shadow spots
                    let behind_mult = if zones[e.to].owner == Some(enemy_side) {
                        0.85
                    } else if zones[e.to].owner.is_none() {
                        0.70
                    } else {
                        0.45
                    };
                    shadow_anchor[e.to] += base_w * behind_mult;
                }
            }
        }
    }

    let mut ally_core_exposure = vec![0.0f32; zones.len()];
    let mut ally_core_exposure_oracle = vec![0.0f32; zones.len()];

    for ally in frame_allies {
        if !ally.alive || !ally_core_set.contains(&ally.hero) {
            continue;
        }
        let az = ally.zone;
        let zinfo = &zones[az];
        if zinfo.is_base_for(ally_side) {
            continue;
        }

        // Player-observable exposure heuristic (zero enemy fog leakage!)
        // Distinguish genuinely overextended/vulnerable ally cores from cores safely farming under own tower.
        let mut exp: f32 = if zinfo.owner == Some(enemy_side) {
            1.05
        } else if zinfo.owner.is_none() {
            0.55
        } else if zinfo.is_outer_lane {
            0.40
        } else {
            0.08
        };
        if zinfo.has_tower_for(enemy_side) {
            exp += 0.25;
        }
        if zinfo.has_tower_for(ally_side) && zinfo.owner == Some(ally_side) {
            exp *= 0.65;
        }
        // Exposed to a currently visible enemy hero (enemy definitely has vision!)
        if visible_enemy_positions
            .iter()
            .any(|ep| distance(ally.x, ally.y, ep[0], ep[1]) <= 1800.0)
        {
            exp += 0.40;
        }
        // Low HP ally core is a high-priority gank target (public ally HP bar on top-bar/minimap)
        if ally.health > 0 && ally.health < 750 {
            exp += 0.25;
        }
        // Isolation bonus: no ally teammate within 1800 units makes this core a prime gank target
        let nearby_allies = frame_allies
            .iter()
            .filter(|o| {
                o.alive && o.hero != ally.hero && distance(ally.x, ally.y, o.x, o.y) <= 1800.0
            })
            .count();
        if nearby_allies == 0 {
            exp *= 1.30;
        } else if nearby_allies >= 2 {
            exp *= 0.60;
        }
        exp = exp.clamp(0.0, 1.5);
        ally_core_exposure[az] += exp;

        // Diagnostic oracle exposure: ally literally visible to enemy in Combat Log within last 6s
        let oracle_vis = ally_oracle_last_seen
            .get(&ally.hero)
            .map(|&ls| clock - ls <= 6.0)
            .unwrap_or(false);
        let oracle_exp = if oracle_vis {
            (exp + 0.55).min(1.6)
        } else {
            exp * 0.22
        };
        ally_core_exposure_oracle[az] += oracle_exp;
    }

    let mut enemy_base_siege_zones = vec![enemy_base];
    for e in &zones[enemy_base].edges {
        enemy_base_siege_zones.push(e.to);
    }
    let allies_besieging_enemy_base = frame_allies
        .iter()
        .any(|a| a.alive && enemy_base_siege_zones.contains(&a.zone));

    FrameContext {
        clock,
        enemy_side,
        enemy_base,
        missing_enemies,
        missing_playmakers,
        ally_core_exposure,
        ally_core_exposure_oracle,
        shadow_anchor,
        has_visible_enemy_core_outside_base,
        farm_zone_attr: farm_zone_attr.to_vec(),
        enemy_tower_zones: enemy_tower_zones.to_vec(),
        allies_besieging_enemy_base,
    }
}

fn role_base_intent_prior(role: RoleClass) -> [f32; INTENT_COUNT] {
    match role {
        RoleClass::Carry => [0.76, 0.13, 0.11],
        RoleClass::Core => [0.54, 0.28, 0.18],
        RoleClass::Support => [0.28, 0.32, 0.40],
    }
}

fn initial_intent_on_sighting(
    role: RoleClass,
    zone: &ZoneInfo,
    enemy_side: TeamSide,
) -> [f32; INTENT_COUNT] {
    let mut p = role_base_intent_prior(role);
    if zone.owner == Some(enemy_side) && zone.is_farm_jungle {
        p[INTENT_FARM] *= 1.45;
    } else if zone.owner == Some(enemy_side.opposite()) {
        p[INTENT_GANK] *= 1.55;
        p[INTENT_FARM] *= 0.65;
    } else if zone.is_river_or_mid {
        p[INTENT_GANK] *= 1.20;
        p[INTENT_SHADOW] *= 1.15;
    }
    normalize3(p)
}

fn normalize3(mut p: [f32; INTENT_COUNT]) -> [f32; INTENT_COUNT] {
    let s: f32 = p.iter().sum();
    if s > 1e-6 {
        for v in &mut p {
            *v /= s;
        }
        p
    } else {
        [1.0 / 3.0; INTENT_COUNT]
    }
}

#[allow(clippy::too_many_arguments)]
fn step_intent3_hmm(
    joint: &mut [[f32; INTENT_COUNT]],
    zones: &[ZoneInfo],
    dist_mat: &[Vec<f32>],
    dt: f32,
    fog_age: f32,
    velocity: [f32; 2],
    role: RoleClass,
    leaving_fountain: bool,
    ctx: &FrameContext,
    use_oracle_exposure: bool,
) {
    let mut remaining = dt.max(0.0);
    while remaining > 1e-4 {
        let step = remaining.min(1.0);
        step_intent3_substep(
            joint,
            zones,
            dist_mat,
            step,
            fog_age,
            velocity,
            role,
            leaving_fountain,
            ctx,
            use_oracle_exposure,
        );
        remaining -= step;
    }

    // Intent-aware enemy tower TP prior after 4s in fog
    if fog_age > 4.0 && dt > 0.0 && !ctx.enemy_tower_zones.is_empty() {
        let exp = if use_oracle_exposure {
            &ctx.ally_core_exposure_oracle
        } else {
            &ctx.ally_core_exposure
        };
        let mut gank_tw = vec![0.0f32; ctx.enemy_tower_zones.len()];
        let mut shadow_tw = vec![0.0f32; ctx.enemy_tower_zones.len()];
        let mut farm_tw = vec![0.0f32; ctx.enemy_tower_zones.len()];
        for (ti, &tz) in ctx.enemy_tower_zones.iter().enumerate() {
            // Farm TP: prefer enemy-side farm towers
            farm_tw[ti] = ctx.farm_zone_attr[tz].max(0.1);
            // Gank TP: prefer enemy towers closest to high-exposure ally cores
            let mut gw = 0.15f32;
            for (az, &e_val) in exp.iter().enumerate() {
                if e_val > 0.05 {
                    let d = dist_mat[tz][az].max(3.0);
                    gw += e_val * (14.0 / d).min(2.5);
                }
            }
            gank_tw[ti] = gw;
            // Shadow TP: prefer enemy towers closest to visible enemy core anchors
            let mut sw = 0.15f32;
            for (sz, &s_val) in ctx.shadow_anchor.iter().enumerate() {
                if s_val > 0.05 {
                    let d = dist_mat[tz][sz].max(3.0);
                    sw += s_val * (14.0 / d).min(2.5);
                }
            }
            shadow_tw[ti] = sw;
        }
        let normalize_vec = |v: &mut [f32]| {
            let s: f32 = v.iter().sum();
            if s > 1e-6 {
                for x in v.iter_mut() {
                    *x /= s;
                }
            }
        };
        normalize_vec(&mut farm_tw);
        normalize_vec(&mut gank_tw);
        normalize_vec(&mut shadow_tw);

        let alphas = [
            (0.010 * dt).clamp(0.0, 0.05), // Farm rarely TPs randomly
            (0.022 * dt).clamp(0.0, 0.09), // Gank TP to side/mid tower
            (0.020 * dt).clamp(0.0, 0.08), // Counter-gank Shadow TP to defend/bait
        ];
        let mut intent_totals = [0.0f32; INTENT_COUNT];
        for row in joint.iter() {
            for k in 0..INTENT_COUNT {
                intent_totals[k] += row[k];
            }
        }
        for row in joint.iter_mut() {
            for k in 0..INTENT_COUNT {
                row[k] *= 1.0 - alphas[k];
            }
        }
        for (ti, &tz) in ctx.enemy_tower_zones.iter().enumerate() {
            joint[tz][INTENT_FARM] +=
                intent_totals[INTENT_FARM] * alphas[INTENT_FARM] * farm_tw[ti];
            joint[tz][INTENT_GANK] +=
                intent_totals[INTENT_GANK] * alphas[INTENT_GANK] * gank_tw[ti];
            joint[tz][INTENT_SHADOW] +=
                intent_totals[INTENT_SHADOW] * alphas[INTENT_SHADOW] * shadow_tw[ti];
        }
        normalize_joint(joint);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_intent3_substep(
    joint: &mut [[f32; INTENT_COUNT]],
    zones: &[ZoneInfo],
    dist_mat: &[Vec<f32>],
    dt: f32,
    fog_age: f32,
    velocity: [f32; 2],
    role: RoleClass,
    leaving_fountain: bool,
    ctx: &FrameContext,
    use_oracle_exposure: bool,
) {
    let n = zones.len();
    let exp = if use_oracle_exposure {
        &ctx.ally_core_exposure_oracle
    } else {
        &ctx.ally_core_exposure
    };
    // 1. Zone-localized, context-modulated intent switching!
    // Crucially, Shadow (蹲人) only spikes for heroes already within ~2 hops of a visible enemy core,
    // and Gank only spikes when an exposed ally core is reachable and post-laning (or >=2 missing).
    let laning_phase = ctx.clock < 420.0;
    let mid_late = if laning_phase { 0.35 } else { 1.0 };

    // Compute per-zone goal potentials for Gank (reachable exposed ally cores) and local Shadow reach
    let mut gank_pot = vec![0.0f32; n];
    let mut shadow_reach = vec![0.0f32; n];
    for zi in 0..n {
        let mut gv = exp[zi] * 1.6;
        for (az, &e_val) in exp.iter().enumerate() {
            if e_val > 0.10 {
                let d = dist_mat[zi][az].max(2.0);
                gv += e_val * (-d / 16.0).exp();
            }
        }
        gank_pot[zi] = gv;

        let mut sv = ctx.shadow_anchor[zi];
        for (sz, &s_val) in ctx.shadow_anchor.iter().enumerate() {
            if s_val > 0.10 && dist_mat[zi][sz] <= 20.0 {
                sv = sv.max(s_val * (-dist_mat[zi][sz] / 14.0).exp());
            }
        }
        shadow_reach[zi] = sv;
    }

    let switch_rate = (dt / 26.0).clamp(0.0, 0.12);
    let mut after_switch = vec![[0.0f32; INTENT_COUNT]; n];
    for zi in 0..n {
        let row = joint[zi];
        let row_sum = row[0] + row[1] + row[2];
        if row_sum <= 1e-7 {
            continue;
        }
        let mut target_i = role_base_intent_prior(role);

        // Local Gank boost: requires reachable exposed ally core (gank_pot > 0.45) + missing synergy
        let local_gank = gank_pot[zi];
        if local_gank > 0.45 {
            let coop_boost = match ctx.missing_enemies {
                0 | 1 => 0.75,
                2 => 1.15,
                _ => 1.45,
            };
            let playmaker_boost = if ctx.missing_playmakers >= 1 {
                1.15
            } else {
                0.80
            };
            target_i[INTENT_GANK] *=
                1.0 + 0.55 * mid_late * (local_gank - 0.35).min(1.4) * coop_boost * playmaker_boost;
        } else {
            target_i[INTENT_GANK] *= 0.50;
        }

        // Local Shadow boost: only when a visible enemy core outside base is within ~2 hops
        if ctx.has_visible_enemy_core_outside_base && shadow_reach[zi] > 0.25 {
            let role_shadow_scale = match role {
                RoleClass::Support => 1.65,
                RoleClass::Core => 1.05,
                RoleClass::Carry => 0.45,
            };
            target_i[INTENT_SHADOW] *= 1.0 + 0.80 * shadow_reach[zi].min(1.5) * role_shadow_scale;
        } else {
            target_i[INTENT_SHADOW] *= 0.35;
        }

        // Laning phase or solo missing core stays predominantly on Farm / Lane hold
        if laning_phase || (ctx.missing_enemies <= 1 && role != RoleClass::Support) {
            target_i[INTENT_FARM] *= 1.45;
        }
        target_i = normalize3(target_i);

        for k in 0..INTENT_COUNT {
            after_switch[zi][k] =
                row[k] * (1.0 - switch_rate) + row_sum * switch_rate * target_i[k];
        }
    }

    // 2. Intent-conditioned spatial transitions
    let speed = 320.0 + if ctx.clock >= 360.0 { 45.0 } else { 0.0 };
    let vel_mag = (velocity[0] * velocity[0] + velocity[1] * velocity[1]).sqrt();
    let lane_stay_bonus = if laning_phase { 1.45 } else { 1.0 };

    let mut next = vec![[0.0f32; INTENT_COUNT]; n];
    for zi in 0..n {
        let z = &zones[zi];
        if z.edges.is_empty() {
            for k in 0..INTENT_COUNT {
                next[zi][k] += after_switch[zi][k];
            }
            continue;
        }
        let mut shortest_travel = f32::INFINITY;
        for e in &z.edges {
            let t_sec = if e.via_gate {
                e.gate_secs + 1.5
            } else {
                (e.walk_distance / speed).max(2.0)
            };
            shortest_travel = shortest_travel.min(t_sec);
        }

        for intent in 0..INTENT_COUNT {
            let mass = after_switch[zi][intent];
            if mass <= 1e-7 {
                continue;
            }

            // Empirical stay/leave hazard by (zone, intent):
            // - Fountain (`enemy_base`): fast exit ONLY right after respawning when base is not besieged;
            //   otherwise defending high ground has high stay persistence!
            // - Farm: strong persistence in camp/lane farm zones (clearing takes 15-30s)
            // - Shadow: strongest persistence when sitting in a shadow zone behind a visible core
            // - Gank: faster rotation toward exposed ally cores, lingers once in kill zone
            let stay_mult = if zi == ctx.enemy_base {
                if leaving_fountain {
                    1.15
                } else {
                    4.6
                }
            } else {
                let base = match intent {
                    INTENT_FARM => {
                        if z.owner == Some(ctx.enemy_side) {
                            5.2 + 0.35 * (z.camp_count as f32).min(4.0)
                        } else if z.is_outer_lane || z.is_river_or_mid {
                            3.6
                        } else {
                            2.4
                        }
                    }
                    INTENT_GANK => {
                        if exp[zi] >= 0.45 {
                            4.2
                        } else {
                            2.3
                        }
                    }
                    INTENT_SHADOW => {
                        if ctx.shadow_anchor[zi] >= 0.40 {
                            6.0
                        } else {
                            2.8
                        }
                    }
                    _ => 3.0,
                };
                base * lane_stay_bonus
            };
            let eff_travel = if zi == ctx.enemy_base && leaving_fountain {
                (shortest_travel * stay_mult).max(5.0)
            } else {
                (shortest_travel * stay_mult).max(11.0)
            };
            let leave = (dt / eff_travel).clamp(0.0, 0.25);
            next[zi][intent] += mass * (1.0 - leave);

            let mut w_sum = 0.0f32;
            let mut edge_w = Vec::with_capacity(z.edges.len());
            for e in &z.edges {
                let travel = if e.via_gate {
                    e.gate_secs + 1.5
                } else {
                    (e.walk_distance / speed).max(2.0)
                };
                let mut w = 1.0 / travel;

                // Last-seen heading alignment during first 8s in fog
                if fog_age <= 8.0 && vel_mag >= 110.0 && !e.via_gate {
                    let target = &zones[e.to];
                    let dx = target.center_x - z.center_x;
                    let dy = target.center_y - z.center_y;
                    let dist = (dx * dx + dy * dy).sqrt().max(1.0);
                    let cos_sim = (dx * velocity[0] + dy * velocity[1]) / (dist * vel_mag);
                    w *= (1.0 + 0.45 * cos_sim).clamp(0.55, 1.45);
                }

                // Never randomly drift back into own fountain unless dead
                if e.to == ctx.enemy_base && zi != ctx.enemy_base {
                    w *= 0.25;
                }

                // Intent-directed destination attractiveness
                let dir_gain = match intent {
                    INTENT_FARM => ctx.farm_zone_attr[e.to],
                    INTENT_GANK => {
                        let delta = (gank_pot[e.to] - gank_pot[zi]).max(-0.4);
                        (0.25 + gank_pot[e.to] + 1.8 * delta.max(0.0)).max(0.06)
                    }
                    INTENT_SHADOW => {
                        let sh = ctx.shadow_anchor[e.to];
                        let own_bias = if zones[e.to].owner == Some(ctx.enemy_side) {
                            0.30
                        } else {
                            0.14
                        };
                        (own_bias + 2.8 * sh).max(0.06)
                    }
                    _ => 1.0,
                };
                w *= dir_gain;
                edge_w.push((e.to, w));
                w_sum += w;
            }
            if w_sum > 1e-6 {
                for (to, w) in edge_w {
                    next[to][intent] += mass * leave * (w / w_sum);
                }
            } else {
                next[zi][intent] += mass * leave;
            }
        }
    }

    // 3. Mild 7.42a objective-clock pull (Power Rune / Lotus / Wisdom)
    let c = ctx.clock as i32;
    if c > 120 {
        let mut obj = vec![1.0f32; n];
        if (c % 180) >= 160 || (c % 180) <= 10 {
            for (zi, z) in zones.iter().enumerate() {
                if z.id.contains("Tormentor") {
                    obj[zi] *= 1.0 + 0.04 * dt;
                }
            }
        }
        if c >= 340 && ((c % 120) >= 108 || (c % 120) <= 8) {
            for (zi, z) in zones.iter().enumerate() {
                if z.is_river_or_mid {
                    obj[zi] *= 1.0 + 0.04 * dt;
                }
            }
        }
        for (row, &scale) in next.iter_mut().zip(obj.iter()) {
            if (scale - 1.0).abs() > 1e-6 {
                for slot in row.iter_mut() {
                    *slot *= scale;
                }
            }
        }
    }

    joint[..n].copy_from_slice(&next[..n]);
    normalize_joint(joint);
}

fn normalize_joint(joint: &mut [[f32; INTENT_COUNT]]) {
    let mut sum = 0.0f32;
    for row in joint.iter() {
        sum += row[0] + row[1] + row[2];
    }
    if sum > 1e-6 {
        for row in joint.iter_mut() {
            for v in row.iter_mut() {
                *v /= sum;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_ablation_diffusion(
    probs: &mut [f32],
    zones: &[ZoneInfo],
    dt: f32,
    clock: f32,
    fog_age: f32,
    velocity: [f32; 2],
    role: RoleClass,
    enemy_side: TeamSide,
    enemy_tower_zones: &[usize],
) {
    let mut remaining = dt.max(0.0);
    let speed = 320.0 + if clock >= 360.0 { 45.0 } else { 0.0 };
    let vel_mag = (velocity[0] * velocity[0] + velocity[1] * velocity[1]).sqrt();
    let stay_scale = match role {
        RoleClass::Carry => 3.2,
        RoleClass::Core => 2.5,
        RoleClass::Support => 2.3,
    };
    while remaining > 1e-4 {
        let step = remaining.min(1.0);
        let mut next = vec![0.0f32; probs.len()];
        for (zi, z) in zones.iter().enumerate() {
            let mass = probs[zi];
            if mass <= 1e-7 {
                continue;
            }
            if z.edges.is_empty() {
                next[zi] += mass;
                continue;
            }
            let mut weights = Vec::with_capacity(z.edges.len());
            let mut sum_w = 0.0f32;
            let mut shortest = f32::INFINITY;
            for e in &z.edges {
                let travel = if e.via_gate {
                    e.gate_secs + 1.5
                } else {
                    (e.walk_distance / speed).max(2.0)
                };
                shortest = shortest.min(travel);
                let mut w = 1.0 / travel;
                if fog_age <= 8.0 && vel_mag >= 110.0 && !e.via_gate {
                    let target = &zones[e.to];
                    let dx = target.center_x - z.center_x;
                    let dy = target.center_y - z.center_y;
                    let dist = (dx * dx + dy * dy).sqrt().max(1.0);
                    let cos_sim = (dx * velocity[0] + dy * velocity[1]) / (dist * vel_mag);
                    w *= (1.0 + 0.40 * cos_sim).clamp(0.60, 1.40);
                }
                if zones[e.to].owner == Some(enemy_side) && !zones[e.to].is_base_for(enemy_side) {
                    w *= 1.25;
                }
                weights.push((e.to, w));
                sum_w += w;
            }
            let eff_travel = (shortest * stay_scale).max(10.0);
            let leave = (step / eff_travel).clamp(0.0, 0.16);
            next[zi] += mass * (1.0 - leave);
            for (to, w) in weights {
                next[to] += mass * leave * (w / sum_w);
            }
        }
        let s: f32 = next.iter().sum();
        if s > 1e-6 {
            for (i, v) in next.into_iter().enumerate() {
                probs[i] = v / s;
            }
        }
        remaining -= step;
    }

    if fog_age > 4.0 && dt > 0.0 && !enemy_tower_zones.is_empty() {
        let alpha = (0.025 * dt).clamp(0.0, 0.10);
        let share = alpha / enemy_tower_zones.len() as f32;
        for p in probs.iter_mut() {
            *p *= 1.0 - alpha;
        }
        for &tz in enemy_tower_zones {
            probs[tz] += share;
        }
        let s: f32 = probs.iter().sum();
        if s > 1e-6 {
            for p in probs.iter_mut() {
                *p /= s;
            }
        }
    }
}

/// Exact Legacy-HMM diffusion matching `forecast_eval.rs`.
fn diffuse_legacy(probs: &mut [f32], zones: &[ZoneInfo], dt: f32, clock: f32) {
    let mut remaining = dt.max(0.0);
    while remaining > 1e-4 {
        let step = remaining.min(1.0);
        let speed = 315.0 + if clock >= 360.0 { 45.0 } else { 0.0 };
        let mut next = vec![0.0f32; probs.len()];
        for (index, zone) in zones.iter().enumerate() {
            let mass = probs[index];
            if mass <= 1e-6 {
                continue;
            }
            let mut weights = Vec::new();
            let mut inverse_travel_sum = 0.0;
            let mut shortest_travel = f32::INFINITY;
            for edge in &zone.edges {
                let travel = if edge.via_gate {
                    edge.gate_secs + 1.5
                } else {
                    (edge.walk_distance / speed).max(2.0)
                };
                let inv = 1.0 / travel;
                weights.push((edge.to, inv));
                inverse_travel_sum += inv;
                shortest_travel = shortest_travel.min(travel);
            }
            if inverse_travel_sum <= 1e-6 {
                next[index] += mass;
                continue;
            }
            let effective_travel = (shortest_travel * 1.6).max(8.0);
            let leave = (step / effective_travel).clamp(0.0, 0.20);
            next[index] += mass * (1.0 - leave);
            for (to, inv) in weights {
                next[to] += mass * leave * inv / inverse_travel_sum;
            }
        }
        let sum: f32 = next.iter().sum();
        if sum > 1e-6 {
            for (i, v) in next.into_iter().enumerate() {
                probs[i] = v / sum;
            }
        }
        remaining -= step;
    }
}

fn apply_legacy_tower_prior(probs: &mut [f32], zones: &[ZoneInfo], fog_age: f32, dt: f32) {
    if fog_age <= 4.0 || dt <= 0.0 {
        return;
    }
    let tower_indices: Vec<usize> = zones
        .iter()
        .enumerate()
        .filter_map(|(i, z)| (z.has_radiant_tower || z.has_dire_tower).then_some(i))
        .collect();
    if tower_indices.is_empty() {
        return;
    }
    let alpha = (0.05 * dt).clamp(0.0, 0.20);
    let tower_mass = alpha / tower_indices.len() as f32;
    for p in probs.iter_mut() {
        *p *= 1.0 - alpha;
    }
    for idx in tower_indices {
        probs[idx] += tower_mass;
    }
    let sum: f32 = probs.iter().sum();
    if sum > 1e-6 {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
}

fn build_shortest_time_matrix(zones: &[ZoneInfo]) -> Vec<Vec<f32>> {
    let n = zones.len();
    let mut d = vec![vec![999.0f32; n]; n];
    for i in 0..n {
        d[i][i] = 0.0;
        for e in &zones[i].edges {
            let cost = if e.via_gate {
                e.gate_secs + 1.5
            } else {
                (e.walk_distance / 350.0).max(2.0)
            };
            d[i][e.to] = d[i][e.to].min(cost);
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                if d[i][k] + d[k][j] < d[i][j] {
                    d[i][j] = d[i][k] + d[k][j];
                }
            }
        }
    }
    d
}

fn infer_causal_ally_cores(
    ally_heroes: &BTreeSet<String>,
    ally_nw_cur: &HashMap<String, u32>,
    static_roles: &HashMap<String, RoleClass>,
    clock: f32,
) -> BTreeSet<String> {
    if clock >= 240.0 && ally_nw_cur.len() >= 3 {
        let mut ranked: Vec<(&String, u32)> = ally_heroes
            .iter()
            .map(|h| (h, ally_nw_cur.get(h).copied().unwrap_or(0)))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        if ranked[0].1 >= 1500 {
            return ranked.into_iter().take(3).map(|(h, _)| h.clone()).collect();
        }
    }
    ally_heroes
        .iter()
        .filter(|h| static_roles.get(*h).copied().unwrap_or(RoleClass::Core) != RoleClass::Support)
        .cloned()
        .collect()
}

fn load_static_role_lookup() -> HashMap<String, RoleClass> {
    let mut map = HashMap::new();
    // Try loading project's static `assets/default_pos_rates.json` + local `heroes.json`
    // so role priors match the main app's static draft prior with zero replay leakage.
    let rates_path = Path::new("assets/default_pos_rates.json");
    let heroes_path = std::env::var_os("LOCALAPPDATA").map(|p| {
        PathBuf::from(p)
            .join("dota2rosh")
            .join("dota2-rosh-assistant")
            .join("data")
            .join("cache")
            .join("heroes.json")
    });
    if let (Ok(rates_raw), Some(hp)) = (fs::read(rates_path), heroes_path) {
        if let Ok(heroes_raw) = fs::read(hp) {
            if let (Ok(rates_val), Ok(heroes_val)) = (
                serde_json::from_slice::<Value>(&rates_raw),
                serde_json::from_slice::<Value>(&heroes_raw),
            ) {
                let rates_obj = rates_val
                    .get("rates")
                    .and_then(Value::as_object)
                    .or_else(|| rates_val.as_object());
                if let (Some(ro), Some(hlist)) = (
                    rates_obj,
                    heroes_val.get("heroes").and_then(Value::as_array),
                ) {
                    for h in hlist {
                        let Some(id) = h.get("id").and_then(Value::as_u64) else {
                            continue;
                        };
                        let Some(short) = h.get("short_name").and_then(Value::as_str) else {
                            continue;
                        };
                        let Some(arr) = ro.get(&id.to_string()).and_then(Value::as_array) else {
                            continue;
                        };
                        if arr.len() >= 5 {
                            let p1 = arr[0].as_f64().unwrap_or(0.0);
                            let p23 =
                                arr[1].as_f64().unwrap_or(0.0) + arr[2].as_f64().unwrap_or(0.0);
                            let p45 =
                                arr[3].as_f64().unwrap_or(0.0) + arr[4].as_f64().unwrap_or(0.0);
                            let cls = if p1 >= p23 && p1 >= p45 {
                                RoleClass::Carry
                            } else if p45 >= p1 + p23 {
                                RoleClass::Support
                            } else {
                                RoleClass::Core
                            };
                            map.insert(canonical_hero_name(short), cls);
                        }
                    }
                }
            }
        }
    }
    map
}

fn assign_team_roles(
    heroes: &BTreeSet<String>,
    lookup: &HashMap<String, RoleClass>,
) -> HashMap<String, RoleClass> {
    let mut out = HashMap::new();
    let mut carries = 0usize;
    let mut supports = 0usize;
    for h in heroes {
        let cls = lookup
            .get(h)
            .copied()
            .unwrap_or_else(|| fallback_role_by_name(h));
        if cls == RoleClass::Carry {
            carries += 1;
        } else if cls == RoleClass::Support {
            supports += 1;
        }
        out.insert(h.clone(), cls);
    }
    // Keep at least 1 carry & 1 support when lookup is unavailable
    if carries == 0 {
        if let Some(first) = heroes.iter().next() {
            out.insert(first.clone(), RoleClass::Carry);
        }
    }
    if supports == 0 {
        if let Some(last) = heroes.iter().next_back() {
            out.insert(last.clone(), RoleClass::Support);
        }
    }
    out
}

fn fallback_role_by_name(h: &str) -> RoleClass {
    match h {
        "antimage" | "drowranger" | "juggernaut" | "morphling" | "phantomlancer"
        | "phantomassassin" | "facelessvoid" | "luna" | "medusa" | "slark" | "spectre"
        | "terrorblade" | "trollwarlord" | "ursa" | "lifestealer" | "sven" | "wraithking"
        | "weaver" | "gyrocopter" | "clinkz" | "drow" | "templarassassin" | "muerta" | "kez" => {
            RoleClass::Carry
        }
        "crystalmaiden" | "lion" | "witchdoctor" | "dazzle" | "shadowshaman" | "lich"
        | "jakiro" | "warlock" | "oracle" | "winterwyvern" | "disruptor" | "bane"
        | "shadowdemon" | "chen" | "enchantress" | "rubick" | "grimstroke" | "hoodwink"
        | "snapfire" | "phoenix" | "tusk" | "clockwerk" | "rattletrap" | "earthspirit"
        | "skywrathmage" | "silencer" | "ancientapparition" | "vengefulspirit" | "undying"
        | "omniknight" | "abaddon" | "io" | "wisp" | "keeperofthelight" | "ringmaster"
        | "pugna" | "mirana" | "bountyhunter" | "nyxassassin" | "techies" | "treant" => {
            RoleClass::Support
        }
        _ => RoleClass::Core,
    }
}

fn parse_zones(geometry: &Value) -> Result<Vec<ZoneInfo>, Box<dyn Error>> {
    let values = geometry
        .get("zones")
        .and_then(Value::as_array)
        .ok_or("地图数据缺少 zones")?;
    let names: BTreeMap<String, usize> = values
        .iter()
        .enumerate()
        .filter_map(|(i, z)| {
            z.get("id")
                .and_then(Value::as_str)
                .map(|s| (s.to_string(), i))
        })
        .collect();
    let zone_count = values.len();
    values
        .iter()
        .map(|z| {
            let id = z
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let owner = match z.get("owner_side").and_then(Value::as_str) {
                Some("radiant") => Some(TeamSide::Radiant),
                Some("dire") => Some(TeamSide::Dire),
                _ => None,
            };
            let center = z
                .get("center_world")
                .and_then(Value::as_array)
                .ok_or("zone 缺少 center_world")?;
            let towers = z
                .get("tower_names")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let has_radiant_tower = towers
                .iter()
                .filter_map(Value::as_str)
                .any(|s| s.contains("goodguys"));
            let has_dire_tower = towers
                .iter()
                .filter_map(Value::as_str)
                .any(|s| s.contains("badguys"));
            let camp_count = z
                .get("camp_indices")
                .and_then(Value::as_array)
                .map(|a| a.len())
                .unwrap_or(0);
            let edges = z
                .get("edges")
                .and_then(Value::as_array)
                .ok_or("zone 缺少 edges")?
                .iter()
                .filter_map(|edge| {
                    let to = edge
                        .get("to")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize)
                        .or_else(|| {
                            edge.get("to")
                                .and_then(Value::as_str)
                                .and_then(|s| names.get(s).copied())
                        })?;
                    (to < zone_count).then_some(Edge {
                        to,
                        walk_distance: edge
                            .get("walk_distance")
                            .and_then(Value::as_f64)
                            .unwrap_or(1000.0) as f32,
                        via_gate: edge
                            .get("via_twin_gate")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                        gate_secs: edge
                            .get("twin_gate_channel_sec")
                            .and_then(Value::as_f64)
                            .unwrap_or(3.5) as f32,
                    })
                })
                .collect();
            Ok(ZoneInfo {
                is_radiant_base: id == "RadiantBase",
                is_dire_base: id == "DireBase",
                is_farm_jungle: id.contains("Jungle") || id.contains("Triangle"),
                is_outer_lane: id.contains("Outer") || id.contains("Midpoint"),
                is_river_or_mid: id.contains("River"),
                id,
                owner,
                center_x: center.first().and_then(Value::as_f64).unwrap_or(0.0) as f32,
                center_y: center.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                camp_count,
                has_radiant_tower,
                has_dire_tower,
                edges,
            })
        })
        .collect()
}

fn parse_sample_frames(
    replay: &Value,
    zones: &[ZoneInfo],
) -> Result<Vec<SampleFrame>, Box<dyn Error>> {
    let samples = replay
        .get("samples")
        .and_then(Value::as_array)
        .ok_or("录像 JSON 缺少 samples")?;
    let mut frames = Vec::with_capacity(samples.len());
    for s in samples {
        let Some(time) = s.get("replay_seconds").and_then(Value::as_f64) else {
            continue;
        };
        let Some(rows) = s.get("heroes").and_then(Value::as_array) else {
            continue;
        };
        let mut heroes = Vec::with_capacity(rows.len());
        for h in rows {
            let Some(team) = h.get("team").and_then(Value::as_u64).map(|v| v as u32) else {
                continue;
            };
            let Some(raw) = h.get("hero").and_then(Value::as_str) else {
                continue;
            };
            let (Some(x), Some(y)) = (
                h.get("x").and_then(Value::as_f64),
                h.get("y").and_then(Value::as_f64),
            ) else {
                continue;
            };
            let alive = h.get("alive").and_then(Value::as_bool).unwrap_or(true);
            let health = h.get("health").and_then(Value::as_i64).unwrap_or(0) as i32;
            heroes.push(HeroFrame {
                team,
                hero: canonical_hero_name(raw),
                x: x as f32,
                y: y as f32,
                zone: locate_zone(zones, x as f32, y as f32),
                health,
                alive,
            });
        }
        frames.push(SampleFrame {
            time: time as f32,
            heroes,
        });
    }
    frames.sort_by(|a, b| a.time.total_cmp(&b.time));
    Ok(frames)
}

fn collect_hero_sightings(
    replay: &Value,
    viewer_team: u32,
    heroes: &BTreeSet<String>,
    truth: &HashMap<String, Vec<(f32, f32, f32, usize)>>,
    zones: &[ZoneInfo],
    tick_rate: f32,
) -> HashMap<String, Vec<Sighting>> {
    let mut result: HashMap<String, Vec<Sighting>> = HashMap::new();
    let Some(events) = replay.get("visibility_events").and_then(Value::as_array) else {
        return result;
    };
    for event in events {
        let Some(raw) = event.get("target_name").and_then(Value::as_str) else {
            continue;
        };
        let name = canonical_hero_name(raw);
        if !heroes.contains(&name) {
            continue;
        }
        let visible = if viewer_team == 2 {
            event.get("visible_radiant")
        } else {
            event.get("visible_dire")
        };
        if visible.and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let tick = event.get("tick").and_then(Value::as_u64).unwrap_or(0) as f32;
        let time = tick / tick_rate;
        let (x, y, zone) = match (
            event.get("location_x").and_then(Value::as_f64),
            event.get("location_y").and_then(Value::as_f64),
        ) {
            (Some(lx), Some(ly)) => (
                lx as f32,
                ly as f32,
                locate_zone(zones, lx as f32, ly as f32),
            ),
            _ => {
                let Some(rows) = truth.get(&name) else {
                    continue;
                };
                let Some(&(_, tx, ty, tz)) = rows
                    .iter()
                    .min_by(|a, b| (a.0 - time).abs().total_cmp(&(b.0 - time).abs()))
                else {
                    continue;
                };
                (tx, ty, tz)
            }
        };
        result
            .entry(name)
            .or_default()
            .push(Sighting { time, x, y, zone });
    }
    for rows in result.values_mut() {
        rows.sort_by(|a, b| a.time.total_cmp(&b.time));
        rows.dedup_by(|a, b| (a.time - b.time).abs() < 0.05 && a.zone == b.zone);
    }
    result
}

fn collect_hero_deaths(replay: &Value, tick_rate: f32) -> Vec<DeathEvent> {
    let mut out = Vec::new();
    let Some(events) = replay.get("resource_events").and_then(Value::as_array) else {
        return out;
    };
    for e in events {
        let et = e.get("event_type").and_then(Value::as_str).unwrap_or("");
        if !et.contains("Death") || e.get("target_is_hero").and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let Some(victim_raw) = e.get("target_name").and_then(Value::as_str) else {
            continue;
        };
        let Some(vteam) = e
            .get("target_team")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
        else {
            continue;
        };
        let tick = e.get("tick").and_then(Value::as_u64).unwrap_or(0) as f32;
        let attacker = if e.get("attacker_is_hero").and_then(Value::as_bool) == Some(true) {
            e.get("attacker_name")
                .and_then(Value::as_str)
                .map(canonical_hero_name)
        } else {
            None
        };
        out.push(DeathEvent {
            time: tick / tick_rate,
            victim: canonical_hero_name(victim_raw),
            victim_team: vteam,
            attacker,
        });
    }
    out.sort_by(|a, b| a.time.total_cmp(&b.time));
    out
}

fn collect_team_networth_timeline(
    replay: &Value,
    heroes: &BTreeSet<String>,
    tick_rate: f32,
) -> HashMap<String, Vec<(f32, u32)>> {
    let mut out: HashMap<String, Vec<(f32, u32)>> = HashMap::new();
    let Some(events) = replay.get("resource_events").and_then(Value::as_array) else {
        return out;
    };
    for e in events {
        let Some(nw) = e.get("networth").and_then(Value::as_u64).map(|v| v as u32) else {
            continue;
        };
        let Some(raw) = e.get("target_name").and_then(Value::as_str) else {
            continue;
        };
        let name = canonical_hero_name(raw);
        if !heroes.contains(&name) {
            continue;
        }
        let tick = e.get("tick").and_then(Value::as_u64).unwrap_or(0) as f32;
        out.entry(name).or_default().push((tick / tick_rate, nw));
    }
    for rows in out.values_mut() {
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    out
}

fn bucket_index(age: f32) -> Option<usize> {
    if (8.0..15.0).contains(&age) {
        Some(0)
    } else if (15.0..25.0).contains(&age) {
        Some(1)
    } else if (25.0..=40.0).contains(&age) {
        Some(2)
    } else {
        None
    }
}

fn locate_zone(zones: &[ZoneInfo], x: f32, y: f32) -> usize {
    zones
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            distance(a.center_x, a.center_y, x, y)
                .total_cmp(&distance(b.center_x, b.center_y, x, y))
        })
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn distance(x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    ((x1 - x2).powi(2) + (y1 - y2).powi(2)).sqrt()
}

fn pct(hit: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        hit as f64 * 100.0 / total as f64
    }
}

fn mean_f64(sum: f64, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

fn canonical_hero_name(name: &str) -> String {
    let mut v = name.to_lowercase();
    for p in ["cdota_unit_hero_", "npc_dota_hero_"] {
        v = v.trim_start_matches(p).to_string();
    }
    v.retain(|c| c.is_ascii_alphanumeric());
    match v.as_str() {
        "skeletonking" => "wraithking".into(),
        "magnataur" => "magnus".into(),
        "shredder" => "timbersaw".into(),
        "doombringer" => "doom".into(),
        "necrolyte" => "necrophos".into(),
        "nevermore" => "shadowfiend".into(),
        "zuus" => "zeus".into(),
        "furion" => "naturesprophet".into(),
        "rattletrap" => "clockwerk".into(),
        "windrunner" => "windranger".into(),
        "wisp" => "io".into(),
        "abyssalunderlord" => "underlord".into(),
        "obsidiandestroyer" => "outworlddestroyer".into(),
        _ => v,
    }
}

fn replay_tick_rate(replay: &Value) -> f32 {
    if let Some(samples) = replay.get("samples").and_then(Value::as_array) {
        let mut rates: Vec<f64> = samples
            .iter()
            .filter_map(|sample| {
                let tick = sample.get("tick")?.as_f64()?;
                let seconds = sample.get("replay_seconds")?.as_f64()?;
                (tick > 0.0 && seconds > 0.0).then_some(tick / seconds)
            })
            .collect();
        if !rates.is_empty() {
            rates.sort_by(f64::total_cmp);
            return rates[rates.len() / 2].clamp(1.0, 240.0) as f32;
        }
    }
    30.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intent3_step_preserves_probability_mass_and_shifts_gank_toward_exposed_core() {
        let zones = vec![
            ZoneInfo {
                id: "DireBase".into(),
                owner: Some(TeamSide::Dire),
                center_x: 5000.0,
                center_y: 5000.0,
                camp_count: 0,
                has_radiant_tower: false,
                has_dire_tower: true,
                is_radiant_base: false,
                is_dire_base: true,
                is_farm_jungle: false,
                is_outer_lane: false,
                is_river_or_mid: false,
                edges: vec![Edge {
                    to: 1,
                    walk_distance: 2000.0,
                    via_gate: false,
                    gate_secs: 0.0,
                }],
            },
            ZoneInfo {
                id: "DireMainJungle".into(),
                owner: Some(TeamSide::Dire),
                center_x: 1000.0,
                center_y: 1000.0,
                camp_count: 4,
                has_radiant_tower: false,
                has_dire_tower: false,
                is_radiant_base: false,
                is_dire_base: false,
                is_farm_jungle: true,
                is_outer_lane: false,
                is_river_or_mid: false,
                edges: vec![
                    Edge {
                        to: 0,
                        walk_distance: 2000.0,
                        via_gate: false,
                        gate_secs: 0.0,
                    },
                    Edge {
                        to: 2,
                        walk_distance: 800.0,
                        via_gate: false,
                        gate_secs: 0.0,
                    },
                ],
            },
            ZoneInfo {
                id: "RadiantSafeOuter".into(),
                owner: Some(TeamSide::Radiant),
                center_x: 0.0,
                center_y: -1000.0,
                camp_count: 1,
                has_radiant_tower: true,
                has_dire_tower: false,
                is_radiant_base: false,
                is_dire_base: false,
                is_farm_jungle: false,
                is_outer_lane: true,
                is_river_or_mid: false,
                edges: vec![Edge {
                    to: 1,
                    walk_distance: 800.0,
                    via_gate: false,
                    gate_secs: 0.0,
                }],
            },
        ];
        let dist = build_shortest_time_matrix(&zones);
        let ctx_gank = FrameContext {
            clock: 900.0,
            enemy_side: TeamSide::Dire,
            enemy_base: 0,
            missing_enemies: 3,
            missing_playmakers: 2,
            ally_core_exposure: vec![0.0, 0.0, 1.3],
            ally_core_exposure_oracle: vec![0.0, 0.0, 1.3],
            shadow_anchor: vec![0.0, 0.0, 0.0],
            has_visible_enemy_core_outside_base: false,
            farm_zone_attr: vec![0.08, 2.5, 0.12],
            enemy_tower_zones: vec![0],
            allies_besieging_enemy_base: false,
        };
        let ctx_calm = FrameContext {
            ally_core_exposure: vec![0.0, 0.0, 0.0],
            missing_enemies: 1,
            missing_playmakers: 0,
            ..ctx_gank.clone()
        };

        let mut j_gank = vec![[0.0; 3], [0.4, 0.4, 0.2], [0.0; 3]];
        let mut j_calm = vec![[0.0; 3], [0.4, 0.4, 0.2], [0.0; 3]];
        step_intent3_hmm(
            &mut j_gank,
            &zones,
            &dist,
            12.0,
            12.0,
            [0.0, 0.0],
            RoleClass::Core,
            false,
            &ctx_gank,
            false,
        );
        step_intent3_hmm(
            &mut j_calm,
            &zones,
            &dist,
            12.0,
            12.0,
            [0.0, 0.0],
            RoleClass::Core,
            false,
            &ctx_calm,
            false,
        );
        let sum_g: f32 = j_gank.iter().map(|r| r[0] + r[1] + r[2]).sum();
        assert!((sum_g - 1.0).abs() < 1e-4);
        let p_target_gank: f32 = j_gank[2].iter().sum();
        let p_target_calm: f32 = j_calm[2].iter().sum();
        assert!(
            p_target_gank > p_target_calm,
            "exposed ally core + missing enemies should draw more gank mass ({p_target_gank} vs {p_target_calm})"
        );
    }
}
