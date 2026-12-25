//! Offline Dota 2 `7.42a` static meta snapshot loader, OTA updater,
//! Bayesian Log-Odds draft evaluator, and per-position item timing quantile engine.
//!
//! Replaces embedded STRATZ/D2PT WebView2 DOM scrapers completely:
//! - 0 WebView memory, 0 Cloudflare/Steam login walls, 0 DOM fragility.
//! - Sub-millisecond offline draft scoring (synergy + counter Log-Odds matrices)
//!   and per-bracket/position item timing quantiles (P25 / P50 / P75).
//! - Strict `TARGET_DOTA_PATCH` ("7.42a") provenance check on both bundled and cached/OTA snapshots.

use crate::builds::{
    normalize_item_slug, D2ptBuildReport, D2ptLategameBucket, D2ptNeutralItem, D2ptNeutralTier,
    D2ptProgItem, D2ptStartItem, D2ptStartingBuild, D2ptStatItem, D2ptVsEnemySlice, D2ptVsItem,
    D2ptVsStatsReport, ItemDb,
};
use crate::config::{AppConfig, Position, Side, TARGET_DOTA_PATCH};
use crate::diagnostics;
use crate::heroes::HeroDb;
use crate::storage;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const SNAPSHOT_SCHEMA_VERSION: u32 = 1;
pub const MAX_SNAPSHOT_BYTES: usize = 2 * 1024 * 1024;
pub const SNAPSHOT_STALE_SECS: u64 = 12 * 3600;
#[allow(unused_imports)]
pub use crate::config::DEFAULT_SNAPSHOT_URL;

/// Converts net Log-Odds delta into intuitive winrate-percentage-equivalent score points.
/// Around p = 0.5, d(sigmoid)/dz = 0.25 -> `delta_logit * 25.0 ~= delta_winrate_pct`.
const LOGIT_TO_SCORE_SCALE: f32 = 25.0;

const BUNDLED_SNAPSHOT_JSON: &str = include_str!("../assets/meta_snapshot_7.42a.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotOrigin {
    Bundled,
    Cached,
    Remote,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BracketHeroRow {
    /// Total observed games in bracket
    pub g: u32,
    /// Total observed wins in bracket
    pub w: u32,
    /// Empirical Bayes base log-odds in milli-logits (`logit(p_hat) * 1000`)
    pub l: i16,
    /// Pos 1..=5 play-rate permille (`sum ~= 1000`)
    pub p: [u16; 5],
    /// 5-bit qualification bitmask (bit 0 = Pos 1 .. bit 4 = Pos 5)
    pub q: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BracketMeta {
    pub sample_matches: u64,
    pub heroes: HashMap<u32, BracketHeroRow>,
    /// Upper-triangle symmetric synergy delta matrix in milli-logits (`i < j`)
    pub with_ml: Vec<i16>,
    /// Upper-triangle antisymmetric counter delta matrix in milli-logits (`i < j`, advantage of `i` over `j`)
    pub vs_ml: Vec<i16>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotStartSet {
    pub i: Vec<String>,
    pub m: u32,
    /// Win rate permille (e.g. `532` = 53.2%)
    pub wr: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotItemQuantile {
    /// Normalized Valve item slug
    pub s: String,
    /// Buy rate in tenths of a percent (`645` = 64.5%)
    pub b: u16,
    /// 25th percentile completion minute
    pub p25: u8,
    /// 50th percentile (median) completion minute
    pub p50: u8,
    /// 75th percentile completion minute
    pub p75: u8,
    /// Empirical Bayes winrate lift in tenths of a percent (`+42` = +4.2%)
    pub wr: i16,
    /// Core item flag
    pub c: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotNeutralEntry {
    pub s: String,
    /// Pick share permille within tier
    pub p: u16,
    /// Win rate permille
    pub wr: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotVsSurge {
    /// Enemy hero ID triggering this item surge
    pub e: u32,
    /// Item slug
    pub s: String,
    /// Purchase rate vs this enemy in tenths of a percent
    pub b: u16,
    /// Average completion minute vs this enemy
    pub m: u8,
    /// Sample matches facing this enemy
    pub n: u32,
    /// Win rate permille when purchased vs this enemy
    pub wr: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotBuild {
    pub m: u32,
    pub wr: u16,
    #[serde(default)]
    pub st: Vec<SnapshotStartSet>,
    #[serde(default)]
    pub it: Vec<SnapshotItemQuantile>,
    #[serde(default)]
    pub lg: Vec<String>,
    #[serde(default)]
    pub nt: HashMap<String, Vec<SnapshotNeutralEntry>>,
    #[serde(default)]
    pub vs: Vec<SnapshotVsSurge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaSnapshot {
    pub schema_version: u32,
    pub patch: String,
    pub generated_at: u64,
    #[serde(default)]
    pub patch_start_ts: u64,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub sample_matches: u64,
    #[serde(default)]
    pub prior_k: u32,
    pub hero_ids: Vec<u32>,
    pub brackets: HashMap<String, BracketMeta>,
    pub builds: HashMap<String, SnapshotBuild>,
    #[serde(skip)]
    hero_index: HashMap<u32, usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftRecHero {
    #[serde(rename = "heroId")]
    pub hero_id: u32,
    #[serde(rename = "shortName")]
    pub short_name: String,
    #[serde(default)]
    pub name: String,
    #[serde(rename = "imgUrl", default)]
    pub img_url: String,
    #[serde(default)]
    pub score: Option<f32>,
    #[serde(rename = "scoreText", default)]
    pub score_text: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default = "default_true")]
    pub qualified: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
pub struct DraftEvalOutput {
    pub bracket: String,
    pub radiant_score: f32,
    pub dire_score: f32,
    pub radiant_win_prob: f32,
    pub ally_recs: [Vec<DraftRecHero>; 5],
}

#[derive(Debug, Clone, Serialize)]
pub struct SnapshotMetaInfo {
    pub patch: String,
    pub source: String,
    pub origin: SnapshotOrigin,
    pub generated_at: u64,
    pub age_hours: u64,
    pub sample_matches: u64,
    pub available_brackets: Vec<String>,
    pub hero_count: usize,
    pub build_count: usize,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

fn upper_triangle_index(i: usize, j: usize, n: usize) -> usize {
    debug_assert!(i < j && j < n);
    i * n - (i * (i + 1)) / 2 + (j - i - 1)
}

fn build_http_client() -> Result<reqwest::blocking::Client, String> {
    static CLIENT: OnceLock<Result<reqwest::blocking::Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(20))
                .user_agent("dota2-rosh-assistant/0.2")
                .build()
                .map_err(|e| e.to_string())
        })
        .clone()
}

impl MetaSnapshot {
    pub fn cache_path() -> PathBuf {
        AppConfig::cache_dir().join(format!("meta_snapshot_{}.json", TARGET_DOTA_PATCH))
    }

    fn rebuild_index(&mut self) {
        self.hero_index.clear();
        self.hero_index.reserve(self.hero_ids.len());
        for (idx, &hid) in self.hero_ids.iter().enumerate() {
            self.hero_index.insert(hid, idx);
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_min_heroes(100)
    }

    fn validate_with_min_heroes(&self, min_heroes: usize) -> Result<(), String> {
        if self.schema_version != SNAPSHOT_SCHEMA_VERSION {
            return Err(format!(
                "快照 schema 版本不兼容: 期望 {}, 实际 {}",
                SNAPSHOT_SCHEMA_VERSION, self.schema_version
            ));
        }
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "静态快照版本不匹配: 期望 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        if self.hero_ids.len() < min_heroes {
            return Err(format!(
                "快照英雄数不足: {} < {}",
                self.hero_ids.len(),
                min_heroes
            ));
        }
        for w in self.hero_ids.windows(2) {
            if w[0] >= w[1] {
                return Err("快照 hero_ids 必须严格递增去重".to_string());
            }
        }
        if !self.brackets.contains_key("DIVINE") {
            return Err("快照缺少默认 DIVINE 分段数据".to_string());
        }
        let n = self.hero_ids.len();
        let expected_tri = n * (n.saturating_sub(1)) / 2;
        for (bname, bmeta) in &self.brackets {
            if bmeta.with_ml.len() != expected_tri {
                return Err(format!(
                    "分段 {} 协同矩阵长度异常: {} != {}",
                    bname,
                    bmeta.with_ml.len(),
                    expected_tri
                ));
            }
            if bmeta.vs_ml.len() != expected_tri {
                return Err(format!(
                    "分段 {} 克制矩阵长度异常: {} != {}",
                    bname,
                    bmeta.vs_ml.len(),
                    expected_tri
                ));
            }
        }
        for (k, b) in &self.builds {
            for it in &b.it {
                if !(it.p25 <= it.p50 && it.p50 <= it.p75) {
                    return Err(format!(
                        "出装分位数单调性异常 ({} / {}): p25={} p50={} p75={}",
                        k, it.s, it.p25, it.p50, it.p75
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        if raw.len() > MAX_SNAPSHOT_BYTES {
            return Err(format!(
                "快照体积超限: {} bytes > {} bytes",
                raw.len(),
                MAX_SNAPSHOT_BYTES
            ));
        }
        let mut snap: Self =
            serde_json::from_str(raw).map_err(|e| format!("解析离线快照 JSON 失败: {e}"))?;
        snap.validate()?;
        snap.rebuild_index();
        Ok(snap)
    }

    /// Loads and strictly validates the compile-time bundled `7.42a` meta snapshot.
    pub fn load_bundled() -> Result<Self, String> {
        Self::from_json_str(BUNDLED_SNAPSHOT_JSON)
    }

    /// Loads the newest valid `7.42a` snapshot: prefers cached OTA snapshot over bundled
    /// if valid and newer, falling back cleanly to the compile-time bundled snapshot.
    pub fn load_best() -> (Self, SnapshotOrigin) {
        let bundled = Self::from_json_str(BUNDLED_SNAPSHOT_JSON)
            .expect("bundled assets/meta_snapshot_7.42a.json must be valid 7.42a snapshot");

        let cache_p = Self::cache_path();
        if let Ok(text) = fs::read_to_string(&cache_p) {
            match Self::from_json_str(&text) {
                Ok(cached) if cached.generated_at >= bundled.generated_at => {
                    return (cached, SnapshotOrigin::Cached);
                }
                Ok(_) => {}
                Err(err) => {
                    diagnostics::warn("本地缓存静态快照校验失败，回退内置快照", err);
                }
            }
        }
        (bundled, SnapshotOrigin::Bundled)
    }

    pub fn is_stale(&self) -> bool {
        now_secs().saturating_sub(self.generated_at) >= SNAPSHOT_STALE_SECS
    }

    pub fn info(&self, origin: SnapshotOrigin, bracket: &str) -> SnapshotMetaInfo {
        let mut available_brackets: Vec<String> = self.brackets.keys().cloned().collect();
        available_brackets.sort_by_key(|b| match b.as_str() {
            "DIVINE" => 0,
            "ANCIENT" => 1,
            "ALL" => 2,
            _ => 3,
        });
        let b_samples = self
            .resolve_bracket(bracket)
            .map(|(_, bm)| bm.sample_matches)
            .unwrap_or(self.sample_matches);
        SnapshotMetaInfo {
            patch: self.patch.clone(),
            source: self.source.clone(),
            origin,
            generated_at: self.generated_at,
            age_hours: now_secs().saturating_sub(self.generated_at) / 3600,
            sample_matches: b_samples.max(self.sample_matches),
            available_brackets,
            hero_count: self.hero_ids.len(),
            build_count: self.builds.len(),
        }
    }

    /// Downloads a fresh static snapshot from `url` (strictly capped at 2 MB and validated
    /// against `TARGET_DOTA_PATCH`), atomically persisting it to `%LOCALAPPDATA%/.../cache`.
    pub fn fetch_remote(
        url: &str,
        current_generated_at: u64,
        force: bool,
    ) -> Result<Option<Self>, String> {
        let trimmed = url.trim();
        if trimmed.is_empty() || !trimmed.starts_with("https://") {
            return Err("静态快照地址必须为有效 HTTPS URL".to_string());
        }
        let client = build_http_client()?;
        let resp = client
            .get(trimmed)
            .send()
            .map_err(|e| format!("拉取远程静态快照失败: {e}"))?
            .error_for_status()
            .map_err(|e| format!("远程静态快照状态错误: {e}"))?;

        let mut buf = Vec::new();
        resp.take((MAX_SNAPSHOT_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| format!("读取远程快照内容失败: {e}"))?;
        if buf.len() > MAX_SNAPSHOT_BYTES {
            return Err(format!(
                "远程快照超过体积上限 ({} MB)",
                MAX_SNAPSHOT_BYTES / (1024 * 1024)
            ));
        }

        let text = String::from_utf8(buf).map_err(|e| format!("远程快照 UTF-8 编码无效: {e}"))?;
        let snap = Self::from_json_str(&text)?;
        if !force && snap.generated_at <= current_generated_at {
            return Ok(None);
        }
        storage::atomic_write_with_backup(&Self::cache_path(), text.as_bytes())
            .map_err(|e| format!("保存本地快照缓存失败: {e}"))?;
        Ok(Some(snap))
    }

    pub fn resolve_bracket<'a>(&'a self, requested: &str) -> Option<(&'a str, &'a BracketMeta)> {
        let key = requested.trim().to_ascii_uppercase();
        if let Some((k, v)) = self.brackets.get_key_value(&key) {
            return Some((k.as_str(), v));
        }
        if let Some((k, v)) = self.brackets.get_key_value("DIVINE") {
            return Some((k.as_str(), v));
        }
        self.brackets.iter().next().map(|(k, v)| (k.as_str(), v))
    }

    /// Returns O(1) Bayesian-smoothed Log-Odds synergy delta between allies `h1` and `h2`.
    pub fn synergy_delta(&self, bracket: &str, h1: u32, h2: u32) -> f32 {
        if h1 == h2 {
            return 0.0;
        }
        let Some((_, bm)) = self.resolve_bracket(bracket) else {
            return 0.0;
        };
        let (Some(&i0), Some(&j0)) = (self.hero_index.get(&h1), self.hero_index.get(&h2)) else {
            return 0.0;
        };
        let (i, j) = if i0 < j0 { (i0, j0) } else { (j0, i0) };
        let idx = upper_triangle_index(i, j, self.hero_ids.len());
        bm.with_ml.get(idx).copied().unwrap_or(0) as f32 / 1000.0
    }

    /// Returns O(1) Bayesian-smoothed Log-Odds counter delta of `h1` against enemy `h2`.
    /// Strictly antisymmetric: `counter_delta(b, a, c) == -counter_delta(b, c, a)`.
    pub fn counter_delta(&self, bracket: &str, h1: u32, h2: u32) -> f32 {
        if h1 == h2 {
            return 0.0;
        }
        let Some((_, bm)) = self.resolve_bracket(bracket) else {
            return 0.0;
        };
        let (Some(&i0), Some(&j0)) = (self.hero_index.get(&h1), self.hero_index.get(&h2)) else {
            return 0.0;
        };
        if i0 < j0 {
            let idx = upper_triangle_index(i0, j0, self.hero_ids.len());
            bm.vs_ml.get(idx).copied().unwrap_or(0) as f32 / 1000.0
        } else {
            let idx = upper_triangle_index(j0, i0, self.hero_ids.len());
            -(bm.vs_ml.get(idx).copied().unwrap_or(0) as f32 / 1000.0)
        }
    }

    pub fn base_logit(&self, bracket: &str, hero_id: u32) -> f32 {
        let Some((_, bm)) = self.resolve_bracket(bracket) else {
            return 0.0;
        };
        bm.heroes
            .get(&hero_id)
            .map(|r| r.l as f32 / 1000.0)
            .unwrap_or(0.0)
    }

    pub fn pos_rates_map(&self, bracket: &str) -> HashMap<u32, [f32; 5]> {
        let Some((_, bm)) = self.resolve_bracket(bracket) else {
            return HashMap::new();
        };
        bm.heroes
            .iter()
            .map(|(&hid, row)| {
                let mut arr = [0.0f32; 5];
                let mut sum = 0.0f32;
                for (slot, &permille) in arr.iter_mut().zip(row.p.iter()) {
                    *slot = permille as f32 / 1000.0;
                    sum += *slot;
                }
                if sum > 0.0 {
                    for v in &mut arr {
                        *v /= sum;
                    }
                }
                (hid, arr)
            })
            .collect()
    }

    pub fn qualification_map(&self, bracket: &str) -> HashMap<u32, [bool; 5]> {
        let Some((_, bm)) = self.resolve_bracket(bracket) else {
            return HashMap::new();
        };
        bm.heroes
            .iter()
            .map(|(&hid, row)| {
                let flags = [
                    (row.q & (1 << 0)) != 0,
                    (row.q & (1 << 1)) != 0,
                    (row.q & (1 << 2)) != 0,
                    (row.q & (1 << 3)) != 0,
                    (row.q & (1 << 4)) != 0,
                ];
                (hid, flags)
            })
            .collect()
    }

    /// Evaluates the full draft in < 0.2 ms:
    /// - Computes Radiant/Dire team scores & win probability from base + synergy + counter Log-Odds.
    /// - Ranks every unpicked, unbanned hero for each of the 5 ally positions with reason breakdown.
    pub fn evaluate_draft(
        &self,
        bracket: &str,
        radiant: [Option<u32>; 5],
        dire: [Option<u32>; 5],
        banned: &[u32],
        ally_side: Side,
        hero_db: &HeroDb,
    ) -> DraftEvalOutput {
        let resolved_bracket = self
            .resolve_bracket(bracket)
            .map(|(k, _)| k.to_string())
            .unwrap_or_else(|| "DIVINE".to_string());

        let rad_ids: Vec<u32> = radiant.iter().flatten().copied().collect();
        let dire_ids: Vec<u32> = dire.iter().flatten().copied().collect();

        // Team-level Log-Odds score decomposition:
        //   team_logit(T, O) = sum_{h in T} theta_h + sum_{a<b in T} with(a,b) + 0.5 * sum_{h in T, e in O} vs(h,e)
        // Note: rad_logit - dire_logit = (base_rad - base_dire) + (syn_rad - syn_dire) + sum_{r,d} vs(r,d)
        let team_logit = |team: &[u32], opp: &[u32]| -> f32 {
            let mut z = 0.0f32;
            for (idx, &h) in team.iter().enumerate() {
                z += self.base_logit(&resolved_bracket, h);
                for &a in &team[(idx + 1)..] {
                    z += self.synergy_delta(&resolved_bracket, h, a);
                }
                for &e in opp {
                    z += 0.5 * self.counter_delta(&resolved_bracket, h, e);
                }
            }
            z
        };

        let rad_logit = team_logit(&rad_ids, &dire_ids);
        let dire_logit = team_logit(&dire_ids, &rad_ids);
        let radiant_win_prob = sigmoid(rad_logit - dire_logit);
        let radiant_score = (rad_logit * LOGIT_TO_SCORE_SCALE * 10.0).round() / 10.0;
        let dire_score = (dire_logit * LOGIT_TO_SCORE_SCALE * 10.0).round() / 10.0;

        let (ally_ids, enemy_ids) = match ally_side {
            Side::Radiant => (&rad_ids, &dire_ids),
            Side::Dire => (&dire_ids, &rad_ids),
        };

        let mut unavailable: HashSet<u32> =
            HashSet::with_capacity(rad_ids.len() + dire_ids.len() + banned.len());
        unavailable.extend(rad_ids.iter().copied());
        unavailable.extend(dire_ids.iter().copied());
        unavailable.extend(banned.iter().copied());

        let Some((_, bm)) = self.resolve_bracket(&resolved_bracket) else {
            return DraftEvalOutput {
                bracket: resolved_bracket,
                radiant_score,
                dire_score,
                radiant_win_prob,
                ally_recs: Default::default(),
            };
        };

        // Precompute hero-level score & top synergy/counter drivers once across all 5 positions
        struct ScoredCand {
            hero_id: u32,
            score: f32,
            reason: String,
            qual_mask: u8,
            pos_rates: [u16; 5],
        }

        let mut cands: Vec<ScoredCand> = Vec::with_capacity(self.hero_ids.len());
        for &hid in &self.hero_ids {
            if unavailable.contains(&hid) {
                continue;
            }
            let Some(row) = bm.heroes.get(&hid) else {
                continue;
            };
            let base = row.l as f32 / 1000.0;
            let mut syn_sum = 0.0f32;
            let mut best_syn: Option<(u32, f32)> = None;
            for &aid in ally_ids {
                let d = self.synergy_delta(&resolved_bracket, hid, aid);
                syn_sum += d;
                if d > 0.015 && best_syn.map(|(_, bd)| d > bd).unwrap_or(true) {
                    best_syn = Some((aid, d));
                }
            }
            let mut ctr_sum = 0.0f32;
            let mut best_ctr: Option<(u32, f32)> = None;
            for &eid in enemy_ids {
                let d = self.counter_delta(&resolved_bracket, hid, eid);
                ctr_sum += d;
                if d > 0.015 && best_ctr.map(|(_, bd)| d > bd).unwrap_or(true) {
                    best_ctr = Some((eid, d));
                }
            }

            let total_logit = base + syn_sum + ctr_sum;
            let score = (total_logit * LOGIT_TO_SCORE_SCALE * 10.0).round() / 10.0;

            let mut parts: Vec<String> = Vec::with_capacity(2);
            if let Some((eid, d)) = best_ctr {
                parts.push(format!(
                    "克 {}+{:.1}",
                    hero_db.hero_name(eid),
                    d * LOGIT_TO_SCORE_SCALE
                ));
            }
            if let Some((aid, d)) = best_syn {
                parts.push(format!(
                    "协 {}+{:.1}",
                    hero_db.hero_name(aid),
                    d * LOGIT_TO_SCORE_SCALE
                ));
            }
            if parts.is_empty() && row.g > 0 {
                let wr_pct = (row.w as f32 / row.g as f32) * 100.0;
                parts.push(format!("胜率 {:.1}%", wr_pct));
            }

            cands.push(ScoredCand {
                hero_id: hid,
                score,
                reason: parts.join(" · "),
                qual_mask: row.q,
                pos_rates: row.p,
            });
        }

        let mut ally_recs: [Vec<DraftRecHero>; 5] = Default::default();
        for (pos_idx, rec_slot) in ally_recs.iter_mut().enumerate() {
            let bit = 1u8 << pos_idx;
            let mut per_pos: Vec<(&ScoredCand, f32, bool)> = cands
                .iter()
                .map(|c| {
                    let qual = (c.qual_mask & bit) != 0;
                    // Mild role-fit tie-breaker so primary role heroes float above 8% flex picks on equal score
                    let role_bonus = if qual {
                        (c.pos_rates[pos_idx] as f32 / 1000.0).min(0.6) * 0.45
                    } else {
                        0.0
                    };
                    (c, c.score + role_bonus, qual)
                })
                .collect();

            per_pos.sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| b.1.total_cmp(&a.1))
                    .then_with(|| a.0.hero_id.cmp(&b.0.hero_id))
            });

            *rec_slot = per_pos
                .into_iter()
                .map(|(c, _, qual)| {
                    let meta = hero_db.heroes.get(&c.hero_id);
                    let score_text = if c.score >= 0.0 {
                        format!("+{:.1}", c.score)
                    } else {
                        format!("{:.1}", c.score)
                    };
                    DraftRecHero {
                        hero_id: c.hero_id,
                        short_name: meta.map(|m| m.short_name.clone()).unwrap_or_default(),
                        name: meta
                            .map(|m| m.display_name().to_string())
                            .unwrap_or_else(|| format!("#{}", c.hero_id)),
                        img_url: meta.map(|m| m.steam_img_url.clone()).unwrap_or_default(),
                        score: Some(c.score),
                        score_text,
                        reason: c.reason.clone(),
                        qualified: qual,
                    }
                })
                .collect();
        }

        DraftEvalOutput {
            bracket: resolved_bracket,
            radiant_score,
            dire_score,
            radiant_win_prob,
            ally_recs,
        }
    }

    fn lookup_build(
        &self,
        hero_id: u32,
        pos: Position,
    ) -> Option<(&SnapshotBuild, Position, bool)> {
        let exact_key = format!("{}:{}", hero_id, pos.pos_id());
        if let Some(b) = self.builds.get(&exact_key) {
            return Some((b, pos, true));
        }
        // Fallback: pick the hero's highest-sample position entry in snapshot
        let prefix = format!("{}:", hero_id);
        self.builds
            .iter()
            .filter_map(|(k, b)| {
                let rest = k.strip_prefix(&prefix)?;
                let pid = rest.parse::<u8>().ok()?;
                let p = Position::from_pos_id(pid)?;
                Some((b, p, false))
            })
            .max_by_key(|(b, _, _)| b.m)
    }

    /// Synthesizes an offline `D2ptBuildReport` populated with P25 / P50 / P75 timing quantiles
    /// in < 0.1 ms with zero WebView / network calls.
    pub fn build_report_for(
        &self,
        hero_id: u32,
        position: Position,
        bracket: &str,
        hero_db: &HeroDb,
        item_db: &ItemDb,
    ) -> Option<D2ptBuildReport> {
        let (sb, matched_pos, exact) = self.lookup_build(hero_id, position)?;
        let hero_meta = hero_db.heroes.get(&hero_id);
        let hero_slug = hero_meta.map(|h| h.short_name.clone()).unwrap_or_default();
        let localized = hero_meta
            .map(|h| h.localized_name.as_str())
            .unwrap_or_default();
        let wr_pct = sb.wr as f32 / 10.0;
        let summary = if exact {
            format!(
                "离线快照 {} · {} · {:.1}%胜率 ({}场)",
                self.patch, bracket, wr_pct, sb.m
            )
        } else {
            format!(
                "离线快照 {} · 借用{}样本 · {:.1}%胜率 ({}场)",
                self.patch,
                matched_pos.label_zh(),
                wr_pct,
                sb.m
            )
        };

        let starting: Vec<D2ptStartingBuild> = sb
            .st
            .iter()
            .map(|st| {
                let items =
                    st.i.iter()
                        .map(|slug| {
                            let norm = normalize_item_slug(slug);
                            let (name, icon_url) = item_db.display_by_slug(&norm);
                            let id = item_db.lookup(&norm, None).map(|m| m.id).unwrap_or(0);
                            D2ptStartItem {
                                id,
                                slug: norm,
                                name,
                                icon_url,
                            }
                        })
                        .collect();
                D2ptStartingBuild {
                    matches: format!("{} 场", st.m),
                    win_rate: format!("{:.1}%", st.wr as f32 / 10.0),
                    lane_delta: String::new(),
                    items,
                }
            })
            .collect();

        // Build chronological core progression sorted by P50 timing
        let mut prog_src: Vec<&SnapshotItemQuantile> =
            sb.it.iter().filter(|it| it.c || it.b >= 220).collect();
        prog_src.sort_by_key(|it| (it.p50, std::cmp::Reverse(it.b)));
        let progression: Vec<D2ptProgItem> = prog_src
            .into_iter()
            .take(7)
            .map(|it| {
                let norm = normalize_item_slug(&it.s);
                let (name, icon_url) = item_db.display_by_slug(&norm);
                D2ptProgItem {
                    slug: norm,
                    name,
                    timing: format!("{}m", it.p50),
                    time_range: format!("P25 {}m–P75 {}m", it.p25, it.p75),
                    p25_min: it.p25,
                    p50_min: it.p50,
                    p75_min: it.p75,
                    is_core: it.c,
                    icon_url,
                }
            })
            .collect();

        let lategame = if sb.lg.is_empty() {
            Vec::new()
        } else {
            let items: Vec<D2ptStartItem> = sb
                .lg
                .iter()
                .map(|slug| {
                    let norm = normalize_item_slug(slug);
                    let (name, icon_url) = item_db.display_by_slug(&norm);
                    let id = item_db.lookup(&norm, None).map(|m| m.id).unwrap_or(0);
                    D2ptStartItem {
                        id,
                        slug: norm,
                        name,
                        icon_url,
                    }
                })
                .collect();
            vec![D2ptLategameBucket {
                label: "Minute 35+".to_string(),
                items,
            }]
        };

        let mut neutrals: Vec<D2ptNeutralTier> = Vec::new();
        for tier_lbl in ["T1", "T2", "T3", "T4"] {
            if let Some(entries) = sb.nt.get(tier_lbl) {
                if !entries.is_empty() {
                    let items = entries
                        .iter()
                        .map(|n| {
                            let norm = normalize_item_slug(&n.s);
                            let (name, icon_url) = item_db.display_by_slug(&norm);
                            D2ptNeutralItem {
                                slug: norm,
                                name,
                                pick_rate: format!("{:.0}%", n.p as f32 / 10.0),
                                win_rate: format!("{:.1}%", n.wr as f32 / 10.0),
                                icon_url,
                            }
                        })
                        .collect();
                    neutrals.push(D2ptNeutralTier {
                        tier: tier_lbl.to_string(),
                        items,
                    });
                }
            }
        }

        let stats: Vec<D2ptStatItem> = sb
            .it
            .iter()
            .map(|it| {
                let norm = normalize_item_slug(&it.s);
                let (name, icon_url) = item_db.display_by_slug(&norm);
                let lift_val = it.wr as f32 / 10.0;
                let lift = if lift_val >= 0.0 {
                    format!("+{:.1}%", lift_val)
                } else {
                    format!("{:.1}%", lift_val)
                };
                D2ptStatItem {
                    slug: norm,
                    name,
                    buy_rate: format!("{:.1}%", it.b as f32 / 10.0),
                    avg_time: format!("{}m", it.p50),
                    time_range: format!("P25 {}m–P75 {}m", it.p25, it.p75),
                    p25_min: it.p25,
                    p50_min: it.p50,
                    p75_min: it.p75,
                    lift,
                    is_core: it.c,
                    icon_url,
                }
            })
            .collect();

        let ref_url = if !localized.is_empty() {
            crate::builds::d2pt_build_url(localized, matched_pos)
        } else {
            String::new()
        };

        Some(D2ptBuildReport {
            hero_slug,
            role: matched_pos.label_zh().to_string(),
            url: ref_url,
            summary,
            starting,
            progression,
            lategame,
            neutrals,
            stats,
        })
    }

    /// Extracts offline baseline + enemy-specific item surges for `builds::synthesize_match_plan`.
    pub fn vs_stats_for(
        &self,
        hero_id: u32,
        position: Position,
        enemy_ids: &[u32],
        enemy_positions: &[(u32, u8)],
        hero_db: &HeroDb,
    ) -> Option<D2ptVsStatsReport> {
        let (sb, _, _) = self.lookup_build(hero_id, position)?;
        let baseline_items: Vec<D2ptVsItem> = sb
            .it
            .iter()
            .map(|it| D2ptVsItem {
                slug: normalize_item_slug(&it.s),
                avg_min: it.p50 as u32,
                buy_pct: it.b as f32 / 10.0,
                qty: 1,
            })
            .collect();

        let lane_pos: &[u8] = match position {
            Position::Mid => &[2],
            Position::Safe | Position::HardSupport => &[3, 4],
            Position::Off | Position::SoftSupport => &[1, 5],
        };
        let enemy_set: HashSet<u32> = enemy_ids.iter().copied().collect();

        // Group matching vs surges by enemy_id
        let mut by_enemy: HashMap<u32, Vec<&SnapshotVsSurge>> = HashMap::new();
        for sv in &sb.vs {
            if enemy_set.contains(&sv.e) {
                by_enemy.entry(sv.e).or_default().push(sv);
            }
        }

        let mut per_enemy = Vec::new();
        for (eid, rows) in by_enemy {
            let epos = enemy_positions
                .iter()
                .find(|(id, _)| *id == eid)
                .map(|(_, p)| *p)
                .unwrap_or(0);
            let max_n = rows.iter().map(|r| r.n).max().unwrap_or(0);
            let items: Vec<D2ptVsItem> = rows
                .iter()
                .map(|r| D2ptVsItem {
                    slug: normalize_item_slug(&r.s),
                    avg_min: r.m as u32,
                    buy_pct: r.b as f32 / 10.0,
                    qty: 1,
                })
                .collect();
            per_enemy.push(D2ptVsEnemySlice {
                enemy_id: eid,
                enemy_name: hero_db.hero_name(eid),
                is_lane: lane_pos.contains(&epos),
                is_pair: false,
                wins_only: false,
                source: "meta_snapshot".to_string(),
                enemy_pos: epos,
                matches: max_n,
                win_rate: None,
                items,
            });
        }

        Some(D2ptVsStatsReport {
            baseline_matches: sb.m,
            baseline_items,
            per_enemy,
        })
    }

    /// Exports P50 item timing priors (`hero_id -> [(slug, p50_sec)]`) for live tactical handoff.
    pub fn enemy_timing_priors(
        &self,
        enemy_roster: &[(u32, Position)],
    ) -> HashMap<u32, Vec<(String, i32)>> {
        let mut out = HashMap::new();
        for &(hid, pos) in enemy_roster {
            if let Some((sb, _, _)) = self.lookup_build(hid, pos) {
                let timings: Vec<(String, i32)> = sb
                    .it
                    .iter()
                    .filter(|it| it.b >= 120 && it.p50 > 0)
                    .map(|it| (normalize_item_slug(&it.s), (it.p50 as i32) * 60))
                    .collect();
                if !timings.is_empty() {
                    out.insert(hid, timings);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heroes::HeroMeta;

    fn make_synthetic_snapshot() -> MetaSnapshot {
        // 3 heroes: 1 (AM), 13 (Puck), 29 (Tide)
        let hero_ids = vec![1, 13, 29];
        let mut heroes = HashMap::new();
        heroes.insert(
            1,
            BracketHeroRow {
                g: 1000,
                w: 520,
                l: 80,
                p: [920, 30, 20, 15, 15],
                q: 0b00001, // Pos 1
            },
        );
        heroes.insert(
            13,
            BracketHeroRow {
                g: 1000,
                w: 500,
                l: 0,
                p: [10, 930, 20, 20, 20],
                q: 0b00010, // Pos 2
            },
        );
        heroes.insert(
            29,
            BracketHeroRow {
                g: 1000,
                w: 480,
                l: -80,
                p: [15, 25, 920, 20, 20],
                q: 0b00100, // Pos 3
            },
        );
        // Pairs (0,1)=(1,13), (0,2)=(1,29), (1,2)=(13,29)
        let bm = BracketMeta {
            sample_matches: 5000,
            heroes,
            with_ml: vec![60, 140, -30], // AM+Tide strong synergy (+140 ml)
            vs_ml: vec![-180, 90, 120],  // Puck counters AM (-180 ml for AM vs Puck)
        };
        let mut brackets = HashMap::new();
        brackets.insert("DIVINE".to_string(), bm);

        let mut builds = HashMap::new();
        builds.insert(
            "13:2".to_string(),
            SnapshotBuild {
                m: 120,
                wr: 534,
                st: vec![SnapshotStartSet {
                    i: vec!["tango".into(), "branches".into()],
                    m: 40,
                    wr: 550,
                }],
                it: vec![
                    SnapshotItemQuantile {
                        s: "power_treads".into(),
                        b: 750,
                        p25: 6,
                        p50: 7,
                        p75: 9,
                        wr: 15,
                        c: true,
                    },
                    SnapshotItemQuantile {
                        s: "witch_blade".into(),
                        b: 820,
                        p25: 12,
                        p50: 14,
                        p75: 17,
                        wr: 38,
                        c: true,
                    },
                    SnapshotItemQuantile {
                        s: "blink".into(),
                        b: 790,
                        p25: 17,
                        p50: 20,
                        p75: 24,
                        wr: 44,
                        c: true,
                    },
                ],
                lg: vec!["sheepstick".into(), "octarine_core".into()],
                nt: HashMap::new(),
                vs: vec![SnapshotVsSurge {
                    e: 1,
                    s: "orchid".into(),
                    b: 480,
                    m: 15,
                    n: 18,
                    wr: 611,
                }],
            },
        );

        let mut snap = MetaSnapshot {
            schema_version: SNAPSHOT_SCHEMA_VERSION,
            patch: TARGET_DOTA_PATCH.to_string(),
            generated_at: 1_798_000_000,
            patch_start_ts: 1_795_037_287,
            source: "opendota_api".to_string(),
            sample_matches: 5000,
            prior_k: 45,
            hero_ids,
            brackets,
            builds,
            hero_index: HashMap::new(),
        };
        snap.validate_with_min_heroes(3).unwrap();
        snap.rebuild_index();
        snap
    }

    fn make_hero_db() -> HeroDb {
        let mut db = HeroDb::default();
        for (id, short, en, zh) in [
            (1, "antimage", "Anti-Mage", "敌法师"),
            (13, "puck", "Puck", "帕克"),
            (29, "tidehunter", "Tidehunter", "潮汐猎人"),
        ] {
            db.heroes.insert(
                id,
                HeroMeta {
                    id,
                    npc_name: format!("npc_dota_hero_{short}"),
                    short_name: short.to_string(),
                    localized_name: en.to_string(),
                    zh_name: Some(zh.to_string()),
                    primary_attr: String::new(),
                    roles: Vec::new(),
                    steam_img_url: format!("https://cdn.cloudflare.steamstatic.com/{short}.png"),
                    stratz_img_url: String::new(),
                },
            );
        }
        db
    }

    #[test]
    fn synergy_is_symmetric_and_counter_is_antisymmetric() {
        let snap = make_synthetic_snapshot();
        assert!((snap.synergy_delta("DIVINE", 1, 29) - 0.140).abs() < 1e-6);
        assert!((snap.synergy_delta("DIVINE", 29, 1) - 0.140).abs() < 1e-6);

        // AM (1) vs Puck (13) = -0.180 => Puck (13) vs AM (1) = +0.180
        assert!((snap.counter_delta("DIVINE", 1, 13) + 0.180).abs() < 1e-6);
        assert!((snap.counter_delta("DIVINE", 13, 1) - 0.180).abs() < 1e-6);
    }

    #[test]
    fn draft_evaluator_ranks_counter_and_synergy_cleanly() {
        let snap = make_synthetic_snapshot();
        let db = make_hero_db();
        // Enemy picked AM (1); ally should strongly prefer Puck (13) for Pos 2
        let eval = snap.evaluate_draft(
            "DIVINE",
            [None; 5],
            [Some(1), None, None, None, None],
            &[],
            Side::Radiant,
            &db,
        );
        let mid_recs = &eval.ally_recs[Position::Mid.index()];
        assert_eq!(mid_recs[0].hero_id, 13);
        assert!(mid_recs[0].qualified);
        assert!(mid_recs[0].score.unwrap() > 4.0);
        assert!(mid_recs[0].reason.contains("敌法师"));
    }

    #[test]
    fn rejects_non_742a_patch_snapshot() {
        let mut snap = make_synthetic_snapshot();
        snap.patch = "7.41".to_string();
        assert!(snap.validate_with_min_heroes(3).is_err());
    }

    #[test]
    fn bundled_742a_snapshot_loads_and_scores_in_milliseconds() {
        let (snap, origin) = MetaSnapshot::load_best();
        assert_eq!(snap.patch, TARGET_DOTA_PATCH);
        assert!(snap.hero_ids.len() >= 120);
        assert!(snap.brackets.contains_key("DIVINE"));
        assert!(!snap.builds.is_empty());
        assert!(matches!(
            origin,
            SnapshotOrigin::Bundled | SnapshotOrigin::Cached
        ));

        let db = HeroDb::load_from_cache();
        let t0 = std::time::Instant::now();
        let eval = snap.evaluate_draft(
            "DIVINE",
            [Some(1), None, Some(29), None, Some(5)],
            [Some(8), Some(13), Some(2), Some(26), Some(30)],
            &[17, 74],
            Side::Radiant,
            &db,
        );
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(
            elapsed_ms < 50,
            "offline draft evaluation should be sub-millisecond/fast, took {}ms",
            elapsed_ms
        );
        assert!(!eval.ally_recs[Position::Mid.index()].is_empty());
        assert!(eval.radiant_win_prob > 0.05 && eval.radiant_win_prob < 0.95);
    }

    #[test]
    fn enemy_timing_priors_export_p50_seconds() {
        let snap = make_synthetic_snapshot();
        let priors = snap.enemy_timing_priors(&[(13, Position::Mid)]);
        let puck = priors.get(&13).expect("puck priors");
        assert!(puck.iter().any(|(s, sec)| s == "blink" && *sec == 20 * 60));
    }

    #[test]
    fn bundled_742a_snapshot_builds_complete_offline_item_quantiles_and_plan() {
        let (snap, _) = MetaSnapshot::load_best();
        let hero_db = HeroDb::load_from_cache();
        let item_db = ItemDb::load_from_cache();

        // Puck (13) Mid vs AM (1), Jugg (8), Tide (29), Lion (26), CM (5)
        let enemies = [1u32, 8, 29, 26, 5];
        let enemy_pos = [(1, 1), (8, 2), (29, 3), (26, 4), (5, 5)];
        let report = snap
            .build_report_for(13, Position::Mid, "DIVINE", &hero_db, &item_db)
            .expect("bundled 7.42a snapshot must have Puck Mid build");
        assert!(report.summary.contains("7.42a"));
        assert!(!report.progression.is_empty());
        assert!(!report.stats.is_empty());
        for st in &report.stats {
            assert!(
                st.p25_min <= st.p50_min && st.p50_min <= st.p75_min,
                "quantiles must be monotonic for {}",
                st.slug
            );
        }

        let vs = snap.vs_stats_for(13, Position::Mid, &enemies, &enemy_pos, &hero_db);
        assert!(vs.is_some());
        let tips = crate::builds::build_matchup_tips(
            &enemies,
            Position::Mid,
            Some(&report),
            &item_db,
            |id| hero_db.hero_name(id),
        );
        let plan = crate::builds::synthesize_match_plan(
            crate::builds::MatchPlanInputs {
                my_hero_id: 13,
                position: Position::Mid,
                ally_ids: &[13, 18, 2, 86, 30],
                enemy_ids: &enemies,
                enemy_positions: &enemy_pos,
                d2pt: Some(&report),
                vs_stats: vs.as_ref(),
                tips: &tips,
            },
            &item_db,
            |id| hero_db.hero_name(id),
        );
        assert!(!plan.steps.is_empty());
        assert!(plan.steps.iter().any(|s| !s.quantile_range.is_empty()));
        assert!(plan.data_source_note.contains("7.42a"));
    }

    #[test]
    fn bundled_742a_snapshot_heroes_have_tactical_priors() {
        let snap =
            MetaSnapshot::from_json_str(BUNDLED_SNAPSHOT_JSON).expect("bundled 7.42a snapshot");
        let priors = rosh_core::tactical_engine::TacticalPriorsCatalog::load_embedded()
            .expect("embedded 7.42a tactical priors");
        let prior_ids: HashSet<u32> = priors.heroes.iter().map(|h| h.hero_id).collect();
        let missing: Vec<u32> = snap
            .hero_ids
            .iter()
            .copied()
            .filter(|id| !prior_ids.contains(id))
            .collect();
        assert!(
            missing.is_empty(),
            "missing 7.42a tactical priors for snapshot hero_ids: {:?}",
            missing
        );
    }
}
