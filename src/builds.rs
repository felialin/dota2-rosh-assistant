use crate::config::{AppConfig, Position};
use crate::storage;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const ITEM_CACHE_TTL_SECS: u64 = 7 * 24 * 3600;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemMeta {
    pub id: u32,
    pub slug: String,
    pub zh_name: String,
    pub en_name: String,
    pub icon_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedItems {
    fetched_at: u64,
    items: Vec<ItemMeta>,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveItemFeed {
    result: ValveItemResult,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveItemResult {
    data: ValveItemData,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveItemData {
    itemabilities: Vec<ValveItemRow>,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveItemRow {
    id: u32,
    #[serde(default)]
    name: String,
    #[serde(default)]
    name_loc: String,
    #[serde(default)]
    name_english_loc: String,
}

#[derive(Debug, Clone, Default)]
pub struct ItemDb {
    items: Vec<ItemMeta>,
    pub by_id: HashMap<u32, usize>,
    by_slug: HashMap<String, usize>,
    by_en_name: HashMap<String, usize>,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn build_http_client() -> Result<reqwest::blocking::Client, String> {
    static CLIENT: OnceLock<Result<reqwest::blocking::Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(14))
                .user_agent("dota2-rosh-assistant/0.1")
                .build()
                .map_err(|e| e.to_string())
        })
        .clone()
}

impl ItemDb {
    fn cache_path() -> PathBuf {
        AppConfig::cache_dir().join("items.json")
    }

    pub fn load_from_cache() -> Self {
        let mut db = Self::default();
        if let Ok(text) = fs::read_to_string(Self::cache_path()) {
            if let Ok(cached) = serde_json::from_str::<CachedItems>(&text) {
                for it in cached.items {
                    db.insert_item(it);
                }
            }
        }
        db
    }

    fn insert_item(&mut self, it: ItemMeta) {
        let idx = self.items.len();
        if !it.en_name.trim().is_empty() {
            let k = normalize_en_key(&it.en_name);
            if !k.is_empty() {
                self.by_en_name.entry(k).or_insert(idx);
            }
        }
        self.by_slug.insert(it.slug.clone(), idx);
        self.by_id.insert(it.id, idx);
        self.items.push(it);
    }

    pub fn is_cache_fresh() -> bool {
        if let Ok(text) = fs::read_to_string(Self::cache_path()) {
            if let Ok(cached) = serde_json::from_str::<CachedItems>(&text) {
                return now_secs().saturating_sub(cached.fetched_at) < ITEM_CACHE_TTL_SECS
                    && cached.items.len() >= 150;
            }
        }
        false
    }

    pub fn refresh_from_valve(&mut self, force: bool) -> Result<usize, String> {
        if !force && Self::is_cache_fresh() && self.by_id.len() >= 150 {
            return Ok(self.by_id.len());
        }
        let client = build_http_client()?;
        let feed: ValveItemFeed = client
            .get("https://www.dota2.com/datafeed/itemlist?language=schinese")
            .send()
            .map_err(|e| format!("请求 Valve 中文物品库失败: {e}"))?
            .error_for_status()
            .map_err(|e| format!("Valve 物品库状态错误: {e}"))?
            .json()
            .map_err(|e| format!("解析 Valve 物品库失败: {e}"))?;

        let mut list = Vec::new();
        self.items.clear();
        self.by_id.clear();
        self.by_slug.clear();
        self.by_en_name.clear();

        for row in feed.result.data.itemabilities {
            let slug = row
                .name
                .strip_prefix("item_")
                .unwrap_or(&row.name)
                .to_string();
            if slug.is_empty() || slug.starts_with("recipe_") {
                continue;
            }
            let meta = ItemMeta {
                id: row.id,
                icon_url: format!(
                    "https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react/items/{}.png",
                    slug
                ),
                zh_name: if row.name_loc.trim().is_empty() {
                    row.name_english_loc.clone()
                } else {
                    row.name_loc
                },
                en_name: row.name_english_loc,
                slug: slug.clone(),
            };
            self.insert_item(meta.clone());
            list.push(meta);
        }

        let cached = CachedItems {
            fetched_at: now_secs(),
            items: list,
        };
        if let Ok(json) = serde_json::to_string(&cached) {
            let _ = storage::atomic_write(&Self::cache_path(), json.as_bytes());
        }
        Ok(self.by_id.len())
    }

    pub fn lookup(&self, slug: &str, en_hint: Option<&str>) -> Option<&ItemMeta> {
        let norm = normalize_item_slug(slug);
        if let Some(&idx) = self.by_slug.get(&norm) {
            return self.items.get(idx);
        }
        if let Some(eh) = en_hint {
            let ek = normalize_en_key(eh);
            if let Some(&idx) = self.by_en_name.get(&ek) {
                return self.items.get(idx);
            }
        }
        let sk = normalize_en_key(slug);
        self.by_en_name
            .get(&sk)
            .and_then(|&idx| self.items.get(idx))
    }

    pub fn display_by_slug(&self, slug: &str) -> (String, String) {
        if let Some(m) = self.lookup(slug, None) {
            return (m.zh_name.clone(), m.icon_url.clone());
        }
        let norm = normalize_item_slug(slug);
        (
            norm.replace('_', " "),
            format!(
                "https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react/items/{}.png",
                norm
            ),
        )
    }

    pub fn display_by_id(&self, id: u32) -> Option<&ItemMeta> {
        self.by_id.get(&id).and_then(|&idx| self.items.get(idx))
    }
}

fn normalize_en_key(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

pub fn normalize_item_slug(raw: &str) -> String {
    let s = raw.trim().to_lowercase();
    let s = s.strip_prefix("item_").unwrap_or(&s);
    match s {
        "manta_style" => "manta".to_string(),
        "black_king_bar" | "bkb" => "black_king_bar".to_string(),
        "linkens_sphere" => "sphere".to_string(),
        "eye_of_skadi" => "skadi".to_string(),
        "scythe_of_vyse" => "sheepstick".to_string(),
        "aghanims_scepter" => "ultimate_scepter".to_string(),
        "aghanims_blessing" => "ultimate_scepter_2".to_string(),
        "skull_basher" => "basher".to_string(),
        "battle_fury" => "bfury".to_string(),
        "assault_cuirass" => "assault".to_string(),
        "heart_of_tarrasque" => "heart".to_string(),
        "daedalus" => "greater_crit".to_string(),
        "crystalys" => "lesser_crit".to_string(),
        "pipe_of_insight" => "pipe".to_string(),
        "euls_scepter" | "euls_scepter_of_divinity" => "cyclone".to_string(),
        "shadow_blade" => "invis_sword".to_string(),
        "orchid_malevolence" => "orchid".to_string(),
        "gleipnir" => "gungir".to_string(),
        "refresher_orb" => "refresher".to_string(),
        "parasma" => "devastator".to_string(),
        "khanda" => "angels_demise".to_string(),
        "blink_dagger" => "blink".to_string(),
        "ghost_scepter" => "ghost".to_string(),
        "boots_of_travel" => "travel_boots".to_string(),
        "boots_of_travel_2" => "travel_boots_2".to_string(),
        "armlet_of_mordiggian" => "armlet".to_string(),
        "vladmirs_offering" => "vladmir".to_string(),
        "drums_of_endurance" | "drum_of_endurance" => "ancient_janggo".to_string(),
        "divine_rapier" => "rapier".to_string(),
        "gem_of_true_sight" => "gem".to_string(),
        "dagon_5" => "dagon_5".to_string(),
        "boots_of_speed" => "boots".to_string(),
        "iron_branch" => "branches".to_string(),
        _ => s.to_string(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptStartItem {
    pub id: u32,
    pub slug: String,
    pub name: String,
    pub icon_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptStartingBuild {
    pub matches: String,
    pub win_rate: String,
    pub lane_delta: String,
    pub items: Vec<D2ptStartItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptProgItem {
    pub slug: String,
    pub name: String,
    pub timing: String,
    #[serde(default)]
    pub time_range: String,
    #[serde(default)]
    pub p25_min: u8,
    #[serde(default)]
    pub p50_min: u8,
    #[serde(default)]
    pub p75_min: u8,
    pub is_core: bool,
    pub icon_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptStatItem {
    pub slug: String,
    pub name: String,
    pub buy_rate: String,
    pub avg_time: String,
    pub time_range: String,
    #[serde(default)]
    pub p25_min: u8,
    #[serde(default)]
    pub p50_min: u8,
    #[serde(default)]
    pub p75_min: u8,
    pub lift: String,
    pub is_core: bool,
    pub icon_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptLategameBucket {
    pub label: String,
    pub items: Vec<D2ptStartItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptNeutralItem {
    pub slug: String,
    pub name: String,
    #[serde(default)]
    pub pick_rate: String,
    #[serde(default)]
    pub win_rate: String,
    pub icon_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptNeutralTier {
    pub tier: String,
    pub items: Vec<D2ptNeutralItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct D2ptBuildReport {
    pub hero_slug: String,
    pub role: String,
    pub url: String,
    pub summary: String,
    pub starting: Vec<D2ptStartingBuild>,
    pub progression: Vec<D2ptProgItem>,
    #[serde(default)]
    pub lategame: Vec<D2ptLategameBucket>,
    #[serde(default)]
    pub neutrals: Vec<D2ptNeutralTier>,
    pub stats: Vec<D2ptStatItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineItem {
    pub slug: String,
    pub zh_name: String,
    pub icon_url: String,
    pub time_sec: i32,
    pub time_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealMatchBuild {
    pub match_id: u64,
    pub duration_text: String,
    pub won: bool,
    pub kda: String,
    pub overlap_enemies: Vec<u32>,
    pub final_items: Vec<TimelineItem>,
    pub timeline: Vec<TimelineItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchupTip {
    pub slug: String,
    pub zh_name: String,
    pub icon_url: String,
    pub priority: String, // "高" | "推荐" | "备选"
    pub reason: String,
    pub d2pt_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptVsItem {
    pub slug: String,
    #[serde(default)]
    pub avg_min: u32,
    #[serde(default)]
    pub buy_pct: f32,
    #[serde(default = "default_one_u8")]
    pub qty: u8,
}

fn default_one_u8() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct D2ptVsEnemySlice {
    pub enemy_id: u32,
    pub enemy_name: String,
    #[serde(default)]
    pub is_lane: bool,
    #[serde(default)]
    pub is_pair: bool,
    #[serde(default)]
    pub wins_only: bool,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub enemy_pos: u8,
    #[serde(default)]
    pub matches: u32,
    #[serde(default)]
    pub win_rate: Option<f32>,
    #[serde(default)]
    pub items: Vec<D2ptVsItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct D2ptVsStatsReport {
    #[serde(default)]
    pub baseline_matches: u32,
    #[serde(default)]
    pub baseline_items: Vec<D2ptVsItem>,
    #[serde(default)]
    pub per_enemy: Vec<D2ptVsEnemySlice>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VsSurgeEvidence {
    pub slug: String,
    pub zh_name: String,
    pub icon_url: String,
    pub base_buy_pct: f32,
    pub weighted_vs_pct: f32,
    pub delta_buy_pct: f32,
    pub delta_min: i32,
    pub avg_min: u32,
    pub total_vs_matches: u32,
    #[serde(default)]
    pub resonance_count: usize,
    #[serde(default)]
    pub wr_lift: Option<f32>,
    pub drivers: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedBuildStep {
    pub order: u8,
    pub slug: String,
    pub zh_name: String,
    pub icon_url: String,
    pub target_min: String,
    #[serde(default)]
    pub quantile_range: String,
    /// "核心" | "提前" | "对策" | "替换" | "后期"
    pub tag: String,
    pub replaces: Option<String>,
    #[serde(default)]
    pub wr_lift_text: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MatchBuildPlan {
    pub lane_matchup_label: String,
    pub lane_tips: Vec<String>,
    pub lane_items: Vec<TimelineItem>,
    pub threat_tags: Vec<String>,
    pub ally_notes: Vec<String>,
    pub steps: Vec<PlannedBuildStep>,
    pub vs_surges: Vec<VsSurgeEvidence>,
    pub data_source_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullBuildAdvice {
    #[serde(default)]
    pub request_id: u64,
    pub hero_id: u32,
    pub position: u8,
    pub enemy_ids: Vec<u32>,
    #[serde(default)]
    pub ally_ids: Vec<u32>,
    #[serde(default)]
    pub enemy_positions: Vec<(u32, u8)>,
    pub loading_matches: bool,
    pub d2pt_url: String,
    pub d2pt: Option<D2ptBuildReport>,
    #[serde(default)]
    pub vs_stats: Option<D2ptVsStatsReport>,
    #[serde(default)]
    pub custom_plan: Option<MatchBuildPlan>,
    pub matchup_tips: Vec<MatchupTip>,
    pub real_matches: Vec<RealMatchBuild>,
    pub stratz_guide_enemy_id: Option<u32>,
}

pub fn d2pt_role_slug(pos: Position) -> &'static str {
    match pos {
        Position::Safe => "carry",
        Position::Mid => "mid",
        Position::Off => "offlane",
        Position::SoftSupport => "pos%204",
        Position::HardSupport => "pos%205",
    }
}

pub fn d2pt_build_url(localized_name: &str, pos: Position) -> String {
    // D2PT uses URL-encoded localized hero name (e.g. "Arc%20Warden", "Anti-Mage", "Riki")
    let encoded: String = localized_name
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => (b as char).to_string(),
            b' ' => "%20".to_string(),
            _ => format!("%{:02X}", b),
        })
        .collect();
    format!(
        "https://dota2protracker.com/hero/{}?role={}&section=builds",
        encoded,
        d2pt_role_slug(pos)
    )
}

#[derive(Debug, Clone, Deserialize)]
struct ExplorerResp {
    #[serde(default)]
    rows: Vec<ExplorerMatchRow>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExplorerPurchaseEntry {
    key: String,
    time: i32,
}

#[derive(Debug, Clone, Deserialize)]
struct ExplorerMatchRow {
    match_id: u64,
    duration: u32,
    player_slot: u32,
    radiant_win: bool,
    kills: u32,
    deaths: u32,
    assists: u32,
    #[serde(default)]
    item_0: u32,
    #[serde(default)]
    item_1: u32,
    #[serde(default)]
    item_2: u32,
    #[serde(default)]
    item_3: u32,
    #[serde(default)]
    item_4: u32,
    #[serde(default)]
    item_5: u32,
    #[serde(default)]
    enemy_heroes: Vec<u32>,
    #[serde(default)]
    purchase_log: Vec<ExplorerPurchaseEntry>,
}

fn format_mmss(sec: i32) -> String {
    if sec < 0 {
        return "出门".to_string();
    }
    let m = sec / 60;
    let s = sec % 60;
    format!("{:02}:{:02}", m, s)
}

fn is_major_timeline_item(slug: &str) -> bool {
    if slug.starts_with("recipe_") || slug.is_empty() {
        return false;
    }
    // Exclude consumables, wards, small early components so the build order timeline reads cleanly.
    const SKIP: &[&str] = &[
        "tango",
        "clarity",
        "flask",
        "enchanted_mango",
        "faerie_fire",
        "branches",
        "slippers",
        "mantle",
        "gauntlets",
        "circlet",
        "iron_branch",
        "quelling_blade",
        "stout_shield",
        "tpscroll",
        "ward_observer",
        "ward_sentry",
        "ward_dispenser",
        "smoke_of_deceit",
        "dust",
        "blood_grenade",
        "blight_stone",
        "orb_of_frost",
        "orb_of_venom",
        "boots",
        "gloves",
        "boots_of_elves",
        "robe",
        "belt_of_strength",
        "band_of_elvenskin",
        "blade_of_alacrity",
        "ogre_axe",
        "staff_of_wizardry",
        "mithril_hammer",
        "broadsword",
        "claymore",
        "javelin",
        "chainmail",
        "helm_of_iron_will",
        "platemail",
        "quarterstaff",
        "sage_mask",
        "ring_of_protection",
        "ring_of_regen",
        "ring_of_health",
        "void_stone",
        "energy_booster",
        "vitality_booster",
        "point_booster",
        "diadem",
        "tiara_of_selemene",
        "cornucopia",
        "fluffy_hat",
        "sobi_mask",
        "cloak",
        "blitz_knuckles",
        "voodoo_mask",
        "shadow_amulet",
        "wind_lace",
        "crown",
        "talisman_of_evasion",
        "eagle",
        "reaver",
        "mystic_staff",
        "ultimate_orb",
        "demon_edge",
        "relic",
        "hyperstone",
        "gem",
        "cheese",
        "famango",
        "great_famango",
        "greater_famango",
        "refresher_shard",
        "magic_stick",
        "orb_of_blight",
        "oblivion_staff",
        "pers",
        "soul_booster",
        "ring_of_tarrasque",
    ];
    !SKIP.contains(&slug)
}

/// Fetches recent parsed pro/league matches from OpenDota Explorer matching `hero_id` + `position`,
/// prioritizing games that faced the largest overlap with THIS game's 5 enemy heroes.
pub fn fetch_opendota_matchup_builds(
    hero_id: u32,
    position: Position,
    enemy_ids: &[u32],
    item_db: &ItemDb,
) -> Result<Vec<RealMatchBuild>, String> {
    let client = build_http_client()?;
    let lane_clause = match position {
        Position::Safe => "AND pm.lane_role = 1",
        Position::Mid => "AND pm.lane_role = 2",
        Position::Off => "AND pm.lane_role = 3",
        // Separate supports from core builds using low GPM / support gold profile
        Position::SoftSupport | Position::HardSupport => "AND pm.gold_per_min < 460",
    };

    let clean_enemies: Vec<u32> = enemy_ids.iter().copied().filter(|&x| x > 0).collect();
    // Filter strictly to recent matches (last 180 days) so outdated items from old patches never pollute builds.
    let min_start = now_secs().saturating_sub(180 * 24 * 3600);
    let build_sql = |clause: &str| -> String {
        if !clean_enemies.is_empty() {
            let in_list = clean_enemies
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "SELECT m.match_id, m.duration, m.start_time, pm.player_slot, m.radiant_win, pm.kills, pm.deaths, pm.assists, \
                 pm.item_0, pm.item_1, pm.item_2, pm.item_3, pm.item_4, pm.item_5, pm.purchase_log, \
                 ARRAY(SELECT opp.hero_id FROM player_matches opp WHERE opp.match_id = m.match_id AND (opp.player_slot < 128) <> (pm.player_slot < 128) AND opp.hero_id IN ({in_list})) AS enemy_heroes \
                 FROM player_matches pm JOIN matches m ON pm.match_id = m.match_id \
                 WHERE pm.hero_id = {hero_id} {clause} AND pm.purchase_log IS NOT NULL AND m.duration >= 1200 AND m.start_time >= {min_start} \
                 ORDER BY COALESCE(array_length(ARRAY(SELECT opp.hero_id FROM player_matches opp WHERE opp.match_id = m.match_id AND (opp.player_slot < 128) <> (pm.player_slot < 128) AND opp.hero_id IN ({in_list})), 1), 0) DESC, \
                          ((pm.player_slot < 128) = m.radiant_win) DESC, m.start_time DESC LIMIT 12"
            )
        } else {
            format!(
                "SELECT m.match_id, m.duration, m.start_time, pm.player_slot, m.radiant_win, pm.kills, pm.deaths, pm.assists, \
                 pm.item_0, pm.item_1, pm.item_2, pm.item_3, pm.item_4, pm.item_5, pm.purchase_log, ARRAY[]::int[] AS enemy_heroes \
                 FROM player_matches pm JOIN matches m ON pm.match_id = m.match_id \
                 WHERE pm.hero_id = {hero_id} {clause} AND pm.purchase_log IS NOT NULL AND m.duration >= 1200 AND m.start_time >= {min_start} \
                 ORDER BY ((pm.player_slot < 128) = m.radiant_win) DESC, m.start_time DESC LIMIT 8"
            )
        }
    };

    let mut resp: ExplorerResp = client
        .get("https://api.opendota.com/api/explorer")
        .query(&[("sql", build_sql(lane_clause))])
        .send()
        .map_err(|e| format!("查询 OpenDota 对局失败: {e}"))?
        .error_for_status()
        .map_err(|e| format!("OpenDota Explorer 状态错误: {e}"))?
        .json()
        .map_err(|e| format!("解析 OpenDota 对局失败: {e}"))?;

    // Fallback: if strict lane filter had 0 recent pro matches (e.g., off-meta mid), relax lane filter
    if resp.rows.is_empty() && !lane_clause.is_empty() {
        if let Ok(r2) = client
            .get("https://api.opendota.com/api/explorer")
            .query(&[("sql", build_sql(""))])
            .send()
            .and_then(|r| r.error_for_status())
            .and_then(|r| r.json::<ExplorerResp>())
        {
            resp = r2;
        }
    }

    let mut out = Vec::new();
    for row in resp.rows.into_iter().take(4) {
        let won = (row.player_slot < 128) == row.radiant_win;
        let mut seen = HashSet::new();
        let mut timeline = Vec::new();
        for entry in row.purchase_log {
            let norm = normalize_item_slug(&entry.key);
            if !is_major_timeline_item(&norm) || !seen.insert(norm.clone()) {
                continue;
            }
            let (zh_name, icon_url) = item_db.display_by_slug(&norm);
            timeline.push(TimelineItem {
                slug: norm,
                zh_name,
                icon_url,
                time_sec: entry.time,
                time_text: format_mmss(entry.time),
            });
        }
        let final_ids = [
            row.item_0, row.item_1, row.item_2, row.item_3, row.item_4, row.item_5,
        ];
        let mut final_items = Vec::new();
        for fid in final_ids {
            if fid == 0 {
                continue;
            }
            if let Some(meta) = item_db.display_by_id(fid) {
                final_items.push(TimelineItem {
                    slug: meta.slug.clone(),
                    zh_name: meta.zh_name.clone(),
                    icon_url: meta.icon_url.clone(),
                    time_sec: 0,
                    time_text: String::new(),
                });
            }
        }
        out.push(RealMatchBuild {
            match_id: row.match_id,
            duration_text: format_mmss(row.duration as i32),
            won,
            kda: format!("{}/{}/{}", row.kills, row.deaths, row.assists),
            overlap_enemies: row.enemy_heroes,
            final_items,
            timeline,
        });
    }
    Ok(out)
}

/// Generates role-aware matchup-specific item adjustments strictly anchored to real enemy hero threats
/// AND cross-checked against the hero's real D2PT item pool (never invents unplayed meme items).
pub fn build_matchup_tips(
    enemy_ids: &[u32],
    position: Position,
    d2pt: Option<&D2ptBuildReport>,
    item_db: &ItemDb,
    hero_name_fn: impl Fn(u32) -> String,
) -> Vec<MatchupTip> {
    let e_set: HashSet<u32> = enemy_ids.iter().copied().collect();
    let is_support = matches!(position, Position::SoftSupport | Position::HardSupport);
    let names_of = |ids: &[u32]| -> String {
        ids.iter()
            .filter(|id| e_set.contains(id))
            .map(|id| hero_name_fn(*id))
            .collect::<Vec<_>>()
            .join("、")
    };

    const INSTANT_POINT_DISABLE: &[u32] = &[
        26, 27, 3, 69, 38, 104, 65, 20, 86, 62,
        137, // Lion, SS, Bane, Doom, BM, LC, Bat, VS, Rubick, BH, PB
    ];
    const HEAVY_MAGIC_CC: &[u32] = &[
        29, 5, 7, 16, 33, 13, 75, 101, 22, 34, 64, 74, 30, 52, 76, 45,
        110, // Tide..Leshrac, OD, Pugna, Phoenix
    ];
    const SILENCE_ROOT_DISPEL: &[u32] = &[
        5, 75, 101, 39, 13, 6, 32, 47, 121, 43, 123, 102, 23, 88, 114, // CM..Nyx, MK
    ];
    const EVASION_THREAT: &[u32] = &[44, 21, 78, 113, 46]; // PA, WR, Brew, Arc, TA
    const HEAVY_HEAL_REGEN: &[u32] = &[36, 99, 59, 73, 14, 82, 49, 10, 54, 94, 42, 50, 111, 91];
    const SAVE_AND_GHOST: &[u32] = &[50, 111, 36, 21, 66, 58, 57, 102, 91, 5, 26, 45, 79];
    const STRONG_PASSIVE_BREAK: &[u32] = &[99, 44, 59, 67, 49, 47, 98, 102, 42, 109, 29]; // BB, PA, Huskar, Spec, DK, Viper, Timber, Abaddon, WK, TB, Tide
    const HIGH_MOBILITY_CATCH: &[u32] = &[17, 13, 126, 106, 1, 10, 63, 39, 32, 93, 120, 145]; // Storm, Puck, VoidS, Ember, AM, Morph, Weaver, QoP, Riki, Slark, Pango, Kez
    const HEAVY_PHYS_BURST: &[u32] = &[44, 56, 46, 18, 95, 70, 104, 8, 12, 81, 41, 6, 35, 114];
    const ILLUSION_SUMMON: &[u32] = &[12, 89, 81, 113, 61, 38, 53, 77, 66, 109, 82];

    let stat_lookup = |slug: &str| -> (bool, String) {
        let Some(rep) = d2pt else {
            return (false, String::new());
        };
        let norm = normalize_item_slug(slug);
        if let Some(st) = rep
            .stats
            .iter()
            .find(|s| normalize_item_slug(&s.slug) == norm)
        {
            let hint = format!(
                "{} · 均时 {} · {}",
                if st.is_core { "CORE" } else { &st.buy_rate },
                st.avg_time,
                st.lift
            );
            return (true, hint);
        }
        if let Some(pr) = rep
            .progression
            .iter()
            .find(|p| normalize_item_slug(&p.slug) == norm)
        {
            return (
                true,
                format!(
                    "{} · 均时 {}",
                    if pr.is_core { "CORE" } else { "推荐" },
                    pr.timing
                ),
            );
        }
        if rep.lategame.iter().any(|bk| {
            bk.items
                .iter()
                .any(|it| normalize_item_slug(&it.slug) == norm)
        }) {
            return (true, "后期常用".to_string());
        }
        (false, String::new())
    };

    let mut tips = Vec::new();
    let mut seen_slugs: HashSet<String> = HashSet::new();
    let mut push_tip =
        |slug: &str, matched: String, count: usize, reason_tpl: &str, always_show: bool| -> bool {
            if count == 0 || seen_slugs.contains(slug) {
                return false;
            }
            let (in_d2pt, hint) = stat_lookup(slug);
            if !in_d2pt && !always_show && d2pt.is_some() {
                return false;
            }
            let (zh_name, icon_url) = item_db.display_by_slug(slug);
            let priority = if count >= 2 {
                "高"
            } else if in_d2pt {
                "推荐"
            } else {
                "备选"
            };
            seen_slugs.insert(slug.to_string());
            tips.push(MatchupTip {
                slug: slug.to_string(),
                zh_name,
                icon_url,
                priority: priority.to_string(),
                reason: format!("{reason_tpl}（{matched}）"),
                d2pt_hint: if in_d2pt {
                    hint
                } else {
                    "对策备选".to_string()
                },
            });
            true
        };

    // 1. Magic burst & AoE CC
    let cc_m = names_of(HEAVY_MAGIC_CC);
    let cc_c = HEAVY_MAGIC_CC
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if is_support {
        if !push_tip(
            "glimmer_cape",
            cc_m.clone(),
            cc_c,
            "保队友/抗敌方法术爆发",
            true,
        ) {
            push_tip("pipe", cc_m.clone(), cc_c, "团队抗敌方法术爆发", false);
        }
    } else {
        // Core: prefer BKB if in D2PT or >=2 heavy magic CC; also check Mage Slayer / Eternal Shroud / Pipe
        if !push_tip(
            "black_king_bar",
            cc_m.clone(),
            cc_c,
            "敌方团控/法术爆发多，提高 BKB 顺位",
            cc_c >= 2,
        ) && !push_tip(
            "eternal_shroud",
            cc_m.clone(),
            cc_c,
            "抗敌方持续法术爆发",
            false,
        ) {
            push_tip(
                "mage_slayer",
                cc_m.clone(),
                cc_c,
                "削减敌方法核技能伤害",
                false,
            );
        }
    }

    // 2. Instant point disable
    let pd_m = names_of(INSTANT_POINT_DISABLE);
    let pd_c = INSTANT_POINT_DISABLE
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if is_support {
        if !push_tip(
            "lotus_orb",
            pd_m.clone(),
            pd_c,
            "反射/驱散敌方先手点控",
            false,
        ) {
            push_tip("force_staff", pd_m, pd_c, "救被先手点控的队友", false);
        }
    } else {
        push_tip("sphere", pd_m, pd_c, "防敌方先手点控", false);
    }

    // 3. Silence / Root / Dispel
    let sr_m = names_of(SILENCE_ROOT_DISPEL);
    let sr_c = SILENCE_ROOT_DISPEL
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if !push_tip("manta", sr_m.clone(), sr_c, "弱驱散解沉默/禁锢", false)
        && !push_tip(
            "cyclone",
            sr_m.clone(),
            sr_c,
            "风杖自保并驱散沉默/突脸",
            false,
        )
    {
        push_tip("disperser", sr_m, sr_c, "驱散减速/沉默并提速追击", false);
    }

    // 4. High mobility / slippery enemies
    let mob_m = names_of(HIGH_MOBILITY_CATCH);
    let mob_c = HIGH_MOBILITY_CATCH
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if !push_tip(
        "sheepstick",
        mob_m.clone(),
        mob_c,
        "先手变羊抓高机动核心",
        false,
    ) && !push_tip(
        "orchid",
        mob_m.clone(),
        mob_c,
        "沉默限制高机动英雄切入",
        false,
    ) && !push_tip(
        "bloodthorn",
        mob_m.clone(),
        mob_c,
        "血棘克制高机动与闪避",
        false,
    ) {
        push_tip("gungir", mob_m, mob_c, "范围缠绕抓高机动英雄", false);
    }

    // 5. Evasion
    let ev_m = names_of(EVASION_THREAT);
    let ev_c = EVASION_THREAT
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if !is_support
        && !push_tip(
            "monkey_king_bar",
            ev_m.clone(),
            ev_c,
            "必中克制高闪避目标",
            false,
        )
    {
        push_tip("bloodthorn", ev_m, ev_c, "沉默+必中克制高闪避", false);
    }

    // 6. Strong passives (Break)
    let br_m = names_of(STRONG_PASSIVE_BREAK);
    let br_c = STRONG_PASSIVE_BREAK
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if !is_support {
        push_tip("silver_edge", br_m, br_c, "破被动克制核心被动英雄", false);
    }

    // 7. Heavy heal / regen
    let hl_m = names_of(HEAVY_HEAL_REGEN);
    let hl_c = HEAVY_HEAL_REGEN
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if !push_tip("skadi", hl_m.clone(), hl_c, "压制高回复/吸血前排", false)
        && !push_tip(
            "shivas_guard",
            hl_m.clone(),
            hl_c,
            "减治疗+减攻速压制回复阵容",
            false,
        )
    {
        push_tip("spirit_vessel", hl_m, hl_c, "大骨灰强力压制回血核心", false);
    }

    // 8. Saves & Ghost
    let sv_m = names_of(SAVE_AND_GHOST);
    let sv_c = SAVE_AND_GHOST
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if !is_support {
        push_tip("nullifier", sv_m, sv_c, "驱散救人技能、绿杖与微光", false);
    }

    // 9. Heavy physical burst / Illusions
    let ph_m = names_of(HEAVY_PHYS_BURST);
    let ph_c = HEAVY_PHYS_BURST
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if is_support {
        if !push_tip("ghost", ph_m.clone(), ph_c, "绿杖防物理爆发切后排", false) {
            push_tip(
                "solar_crest",
                ph_m,
                ph_c,
                "护盾+护甲保核心抗物理爆发",
                false,
            );
        }
    } else if !push_tip(
        "heavens_halberd",
        ph_m.clone(),
        ph_c,
        "缴械克制物理站桩核心",
        false,
    ) && !push_tip(
        "shivas_guard",
        ph_m.clone(),
        ph_c,
        "高护甲+减攻速抗物理爆发",
        false,
    ) {
        push_tip("butterfly", ph_m, ph_c, "闪避对拼物理核心", false);
    }

    let il_m = names_of(ILLUSION_SUMMON);
    let il_c = ILLUSION_SUMMON
        .iter()
        .filter(|id| e_set.contains(id))
        .count();
    if !push_tip(
        "mjollnir",
        il_m.clone(),
        il_c,
        "连锁闪电清幻象/召唤物",
        false,
    ) {
        push_tip(
            "crimson_guard",
            il_m,
            il_c,
            "格挡幻象与召唤物高频物理伤害",
            false,
        );
    }

    tips.truncate(6);
    tips
}

fn parse_min_str(s: &str) -> u32 {
    let mut num = 0u32;
    let mut found = false;
    for ch in s.chars() {
        if let Some(d) = ch.to_digit(10) {
            num = num.saturating_mul(10).saturating_add(d);
            found = true;
        } else if found {
            break;
        }
    }
    num
}

fn parse_lift_pct(s: &str) -> Option<f32> {
    let clean: String = s
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.' || *c == '+' || *c == '-')
        .collect();
    if clean.is_empty() || clean == "-" || clean == "+" {
        return None;
    }
    clean.parse::<f32>().ok()
}

fn is_starter_or_trinket(slug: &str) -> bool {
    matches!(
        slug,
        "tango"
            | "clarity"
            | "flask"
            | "enchanted_mango"
            | "faerie_fire"
            | "branches"
            | "iron_branch"
            | "circlet"
            | "mantle"
            | "slippers"
            | "gauntlets"
            | "quelling_blade"
            | "magic_stick"
            | "magic_wand"
            | "bottle"
            | "null_talisman"
            | "wraith_band"
            | "bracer"
            | "soul_ring"
            | "infused_raindrop"
            | "ring_of_basilius"
            | "orb_of_corrosion"
            | "orb_of_venom"
            | "orb_of_frost"
            | "blight_stone"
            | "wind_lace"
            | "boots"
            | "ward_observer"
            | "ward_sentry"
            | "smoke_of_deceit"
            | "dust"
            | "blood_grenade"
            | "tpscroll"
            | "gem"
    )
}

fn is_boots_item(slug: &str) -> bool {
    matches!(
        slug,
        "power_treads"
            | "phase_boots"
            | "arcane_boots"
            | "tranquil_boots"
            | "travel_boots"
            | "travel_boots_2"
            | "guardian_greaves"
            | "boots_of_bearing"
    )
}

/// Synthesizes a unified, match-specific 0-10m + 1->6 major item build plan combining:
/// 1. D2PT Hero+Role baseline progression & lategame 6-slot inventories
/// 2. Live D2PT `vs <enemy>` high-MMR purchase-rate & timing deltas (Empirical Bayes smoothed)
/// 3. Direct lane opponent(s) early-game counters (using solved enemy Pos 1..5)
/// 4. Ally team synergy (hard-control gap boost & team-aura deduplication)
pub struct MatchPlanInputs<'a> {
    pub my_hero_id: u32,
    pub position: Position,
    pub ally_ids: &'a [u32],
    pub enemy_ids: &'a [u32],
    pub enemy_positions: &'a [(u32, u8)],
    pub d2pt: Option<&'a D2ptBuildReport>,
    pub vs_stats: Option<&'a D2ptVsStatsReport>,
    pub tips: &'a [MatchupTip],
}

pub fn synthesize_match_plan(
    input: MatchPlanInputs<'_>,
    item_db: &ItemDb,
    hero_name_fn: impl Fn(u32) -> String,
) -> MatchBuildPlan {
    let MatchPlanInputs {
        my_hero_id,
        position,
        ally_ids,
        enemy_ids,
        enemy_positions,
        d2pt,
        vs_stats,
        tips,
    } = input;
    let is_support = matches!(position, Position::SoftSupport | Position::HardSupport);
    let e_set: HashSet<u32> = enemy_ids.iter().copied().filter(|&x| x > 0).collect();
    let other_allies: Vec<u32> = ally_ids
        .iter()
        .copied()
        .filter(|&id| id > 0 && id != my_hero_id)
        .collect();

    // ---- 1. Direct lane opponent(s) ----
    let lane_enemy_positions: &[u8] = match position {
        Position::Mid => &[2],
        Position::Safe | Position::HardSupport => &[3, 4],
        Position::Off | Position::SoftSupport => &[1, 5],
    };
    let lane_enemies: Vec<u32> = enemy_positions
        .iter()
        .filter(|(_, p)| lane_enemy_positions.contains(p))
        .map(|(id, _)| *id)
        .filter(|&id| id > 0)
        .collect();

    let lane_prefix = match position {
        Position::Mid => "对位中单",
        Position::Safe | Position::HardSupport => "对线敌方劣势路",
        Position::Off | Position::SoftSupport => "对线敌方优势路",
    };
    let lane_matchup_label = if lane_enemies.is_empty() {
        format!("{}：待确认", lane_prefix)
    } else {
        let names: Vec<String> = lane_enemies.iter().map(|&id| hero_name_fn(id)).collect();
        format!("{}：{}", lane_prefix, names.join(" + "))
    };

    // ---- 2. Enemy threat profile tags ----
    const HEAVY_MAGIC: &[u32] = &[
        22, 34, 52, 76, 101, 45, 25, 39, 13, 17, 74, 36, 110, 64, 5, 30,
    ];
    const HARD_CC: &[u32] = &[
        26, 27, 3, 69, 38, 104, 65, 29, 7, 16, 33, 137, 86, 20, 129, 97,
    ];
    const HIGH_MOBILITY: &[u32] = &[17, 13, 126, 106, 1, 10, 63, 39, 32, 93, 120, 145];
    const HEAVY_HEAL: &[u32] = &[36, 99, 59, 73, 14, 49, 10, 54, 50, 111, 91, 42];
    const STRONG_PASSIVE: &[u32] = &[99, 44, 59, 67, 49, 47, 98, 102, 42, 109, 29];
    const PHYS_BURST: &[u32] = &[44, 56, 46, 18, 95, 70, 104, 8, 12, 81, 41, 6, 35, 114];
    const SPELL_SPAM_LANE: &[u32] = &[
        22, 65, 99, 45, 17, 106, 52, 13, 25, 101, 5, 79, 39, 51, 97, 88, 43, 11, 76, 137,
    ];
    const MAGIC_NUKE_LANE: &[u32] = &[22, 101, 25, 39, 13, 34, 45, 17, 52, 76, 40, 74, 11, 19, 126];
    const LANE_BULLY: &[u32] = &[59, 47, 35, 39, 25, 40, 76, 65, 98, 15, 46, 11, 137];

    let count_in = |bucket: &[u32]| bucket.iter().filter(|id| e_set.contains(id)).count();
    let mut threat_tags = Vec::new();
    let magic_cnt = count_in(HEAVY_MAGIC);
    let cc_cnt = count_in(HARD_CC);
    let mob_cnt = count_in(HIGH_MOBILITY);
    let heal_cnt = count_in(HEAVY_HEAL);
    let phys_cnt = count_in(PHYS_BURST);
    let passive_cnt = count_in(STRONG_PASSIVE);
    if magic_cnt >= 2 {
        threat_tags.push(format!("法术爆发({})", magic_cnt));
    }
    if cc_cnt >= 2 {
        threat_tags.push(format!("强先手控({})", cc_cnt));
    }
    if phys_cnt >= 2 {
        threat_tags.push(format!("高物理爆发({})", phys_cnt));
    }
    if mob_cnt >= 1 {
        threat_tags.push(format!("高机动核({})", mob_cnt));
    }
    if heal_cnt >= 2 {
        threat_tags.push(format!("高回复续航({})", heal_cnt));
    }
    if passive_cnt >= 2 {
        threat_tags.push(format!("强被动前排({})", passive_cnt));
    }

    // ---- 3. Ally team synergy & gap analysis ----
    const ALLY_HARD_CATCH: &[u32] = &[
        26, 27, 7, 29, 96, 129, 97, 33, 104, 49, 137, 18, 120, 28, 107, 51, 86, 20, 84, 30, 100,
        88, 65, 14, 3, 5, 19, 68, 2, 16, 108, 119, 123, 38, 69,
    ];
    const ALLY_AURA_CARRIERS: &[u32] = &[29, 108, 96, 55, 57, 102, 92, 66, 38, 16, 2, 83, 85, 78];

    let ally_catch_cnt = other_allies
        .iter()
        .filter(|id| ALLY_HARD_CATCH.contains(id))
        .count();
    let ally_needs_catch = ally_catch_cnt <= 1 && mob_cnt >= 1;
    let ally_aura_names: Vec<String> = other_allies
        .iter()
        .filter(|id| ALLY_AURA_CARRIERS.contains(id))
        .map(|&id| hero_name_fn(id))
        .collect();

    let mut ally_notes = Vec::new();
    if ally_needs_catch {
        let mob_names: Vec<String> = HIGH_MOBILITY
            .iter()
            .filter(|id| e_set.contains(id))
            .map(|&id| hero_name_fn(id))
            .collect();
        ally_notes.push(format!(
            "我方缺稳定硬控，面对 {} 建议提高 羊刀 / 紫苑 / 缚灵索 顺位",
            mob_names.join("、")
        ));
    }
    if !ally_aura_names.is_empty() && !is_support && position != Position::Off {
        ally_notes.push(format!(
            "队友 {} 可承担团队光环（笛子/赤红/大鞋），你可专注输出与自保装",
            ally_aura_names.join("、")
        ));
    }

    // ---- 4. Winrate-Lift Map + Empirical Bayes Multi-Enemy Resonance `vs_stats` ----
    let mut wr_lift_map: HashMap<String, f32> = HashMap::new();
    let mut wr_lift_text_map: HashMap<String, String> = HashMap::new();
    if let Some(rep) = d2pt {
        for st in &rep.stats {
            let norm = normalize_item_slug(&st.slug);
            if let Some(v) = parse_lift_pct(&st.lift) {
                wr_lift_map.insert(norm.clone(), v);
                if v >= 2.0 {
                    wr_lift_text_map.insert(norm, format!("+{:.1}%胜率", v));
                } else if v <= -3.0 {
                    wr_lift_text_map.insert(norm, format!("{:.1}%胜率", v));
                }
            }
        }
    }

    let mut vs_surges: Vec<VsSurgeEvidence> = Vec::new();
    let mut surge_by_slug: HashMap<String, VsSurgeEvidence> = HashMap::new();
    let mut total_d2pt_vs_games = 0u32;
    let mut total_stratz_divine_wins = 0u32;

    if let Some(vs) = vs_stats {
        let mut base_map: HashMap<String, (f32, u32)> = HashMap::new();
        for bi in &vs.baseline_items {
            let norm = normalize_item_slug(&bi.slug);
            base_map.insert(norm, (bi.buy_pct, bi.avg_min));
        }
        if let Some(rep) = d2pt {
            for st in &rep.stats {
                let norm = normalize_item_slug(&st.slug);
                base_map.entry(norm).or_insert_with(|| {
                    let pct = st
                        .buy_rate
                        .trim_end_matches('%')
                        .parse::<f32>()
                        .unwrap_or(if st.is_core { 65.0 } else { 5.0 });
                    (pct, parse_min_str(&st.avg_time))
                });
            }
        }

        struct Acc {
            w_sum: f32,
            w_vs_buy: f32,
            w_delta_buy: f32,
            w_time_sum: f32,
            w_delta_min: f32,
            w_avg_min: f32,
            total_matches: u32,
            pos_enemy_ids: HashSet<u32>,
            drivers: Vec<(f32, String)>,
        }
        let mut accs: HashMap<String, Acc> = HashMap::new();

        for slice in &vs.per_enemy {
            if slice.source == "stratz_divine" {
                total_stratz_divine_wins = total_stratz_divine_wins.saturating_add(slice.matches);
            } else {
                total_d2pt_vs_games = total_d2pt_vs_games.saturating_add(slice.matches);
            }
            if slice.matches < 2 {
                continue;
            }
            // Prioritize winning slices, direct lane opponent, and multi-core pairs!
            let base_w = if slice.is_pair {
                2.6f32
            } else if slice.is_lane || lane_enemies.contains(&slice.enemy_id) {
                2.0f32
            } else if matches!(slice.enemy_pos, 1..=3) {
                1.35f32
            } else {
                0.90f32
            };
            let win_mult = if slice.wins_only || slice.source == "stratz_divine" {
                1.25f32
            } else {
                0.85f32
            };
            let w_enemy = base_w * win_mult;
            let shrink = (slice.matches as f32) / (slice.matches as f32 + 4.0);
            let e_zh = if slice.is_pair {
                slice.enemy_name.clone()
            } else {
                hero_name_fn(slice.enemy_id)
            };
            let src_tag = if slice.source == "stratz_divine" {
                "超凡胜"
            } else if slice.wins_only {
                "胜"
            } else {
                "场"
            };

            for it in &slice.items {
                let norm = normalize_item_slug(&it.slug);
                if is_starter_or_trinket(&norm) || is_boots_item(&norm) {
                    continue;
                }
                let (base_buy, base_min) = base_map.get(&norm).copied().unwrap_or((3.0, 0));
                let delta_buy = (it.buy_pct - base_buy) * shrink;
                let delta_min = if it.avg_min > 0 && base_min > 0 && it.buy_pct >= 18.0 {
                    (it.avg_min as f32 - base_min as f32) * shrink
                } else {
                    0.0
                };

                let entry = accs.entry(norm.clone()).or_insert_with(|| Acc {
                    w_sum: 0.0,
                    w_vs_buy: 0.0,
                    w_delta_buy: 0.0,
                    w_time_sum: 0.0,
                    w_delta_min: 0.0,
                    w_avg_min: 0.0,
                    total_matches: 0,
                    pos_enemy_ids: HashSet::new(),
                    drivers: Vec::new(),
                });
                entry.w_sum += w_enemy;
                entry.w_vs_buy += w_enemy * it.buy_pct;
                entry.w_delta_buy += w_enemy * delta_buy;
                entry.total_matches += slice.matches;
                if it.avg_min > 0 && it.buy_pct >= 15.0 {
                    entry.w_time_sum += w_enemy;
                    entry.w_delta_min += w_enemy * delta_min;
                    entry.w_avg_min += w_enemy * it.avg_min as f32;
                }
                if delta_buy >= 4.0 || delta_min <= -3.0 {
                    entry.pos_enemy_ids.insert(slice.enemy_id);
                    let tag = if delta_buy >= 4.0 {
                        format!(
                            "打{} {:.0}%({}{})",
                            e_zh, it.buy_pct, slice.matches, src_tag
                        )
                    } else {
                        format!(
                            "打{} {}m提前({}{})",
                            e_zh, it.avg_min, slice.matches, src_tag
                        )
                    };
                    entry
                        .drivers
                        .push((delta_buy.abs() + (-delta_min).max(0.0), tag));
                }
            }
        }

        for (norm, mut acc) in accs {
            if acc.w_sum < 0.5 {
                continue;
            }
            let (base_buy, base_min) = base_map.get(&norm).copied().unwrap_or((3.0, 0));
            let weighted_vs_pct = acc.w_vs_buy / acc.w_sum;
            // Multi-enemy resonance stacking: an item independently demanded by 2 or 3+ enemies
            // gets boosted rather than diluted by averaging!
            let res_cnt = acc.pos_enemy_ids.len();
            let res_mult = match res_cnt {
                0 | 1 => 1.0f32,
                2 => 1.35f32,
                _ => 1.65f32,
            };
            let delta_buy_pct = (acc.w_delta_buy / acc.w_sum) * res_mult;
            let delta_min = if acc.w_time_sum > 0.0 {
                (acc.w_delta_min / acc.w_time_sum).round() as i32
            } else {
                0
            };
            let avg_min = if acc.w_time_sum > 0.0 {
                (acc.w_avg_min / acc.w_time_sum).round() as u32
            } else {
                base_min
            };
            let wr_lift = wr_lift_map.get(&norm).copied();
            if delta_buy_pct >= 6.0 || (delta_min <= -4 && weighted_vs_pct >= 25.0) {
                acc.drivers.sort_by(|a, b| b.0.total_cmp(&a.0));
                let drivers: Vec<String> =
                    acc.drivers.into_iter().take(3).map(|(_, s)| s).collect();
                let (zh_name, icon_url) = item_db.display_by_slug(&norm);
                let ev = VsSurgeEvidence {
                    slug: norm.clone(),
                    zh_name,
                    icon_url,
                    base_buy_pct: base_buy,
                    weighted_vs_pct,
                    delta_buy_pct,
                    delta_min,
                    avg_min,
                    total_vs_matches: acc.total_matches,
                    resonance_count: res_cnt,
                    wr_lift,
                    drivers,
                };
                surge_by_slug.insert(norm, ev.clone());
                vs_surges.push(ev);
            }
        }
        vs_surges.sort_by(|a, b| {
            let la = a.wr_lift.unwrap_or(0.0).clamp(-8.0, 10.0) * 1.4;
            let lb = b.wr_lift.unwrap_or(0.0).clamp(-8.0, 10.0) * 1.4;
            let sa = a.delta_buy_pct + (-a.delta_min).max(0) as f32 * 1.5 + la;
            let sb = b.delta_buy_pct + (-b.delta_min).max(0) as f32 * 1.5 + lb;
            sb.total_cmp(&sa)
        });
        vs_surges.truncate(6);
    }

    // ---- 5. Build 0-10m Lane-Opponent Early Plan ----
    let mut lane_tips = Vec::new();
    let mut lane_items: Vec<TimelineItem> = Vec::new();
    let mut push_lane_item = |slug: &str| {
        let norm = normalize_item_slug(slug);
        if lane_items.iter().any(|x| x.slug == norm) {
            return;
        }
        let (zh_name, icon_url) = item_db.display_by_slug(&norm);
        lane_items.push(TimelineItem {
            slug: norm,
            zh_name,
            icon_url,
            time_sec: 0,
            time_text: String::new(),
        });
    };

    // Add hero's natural early items from D2PT progression (<10m trinkets)
    if let Some(rep) = d2pt {
        for pr in &rep.progression {
            let norm = normalize_item_slug(&pr.slug);
            if matches!(
                norm.as_str(),
                "bottle"
                    | "magic_wand"
                    | "null_talisman"
                    | "wraith_band"
                    | "bracer"
                    | "soul_ring"
                    | "orb_of_corrosion"
            ) {
                push_lane_item(&norm);
            }
        }
    }

    let lane_spam: Vec<String> = lane_enemies
        .iter()
        .filter(|id| SPELL_SPAM_LANE.contains(id))
        .map(|&id| hero_name_fn(id))
        .collect();
    if !lane_spam.is_empty() {
        push_lane_item("magic_wand");
        lane_tips.push(format!(
            "对位 {} 频繁丢技能，优先大魔棒换血续航",
            lane_spam.join("、")
        ));
    }
    let lane_nuke: Vec<String> = lane_enemies
        .iter()
        .filter(|id| MAGIC_NUKE_LANE.contains(id))
        .map(|&id| hero_name_fn(id))
        .collect();
    if !lane_nuke.is_empty() {
        push_lane_item("infused_raindrop");
        lane_tips.push(format!(
            "3分钟后补凝魂之露防 {} 爆发单杀",
            lane_nuke.join("、")
        ));
    }
    let lane_bully: Vec<String> = lane_enemies
        .iter()
        .filter(|id| LANE_BULLY.contains(id))
        .map(|&id| hero_name_fn(id))
        .collect();
    if !lane_bully.is_empty() {
        lane_tips.push(format!(
            "对位 {} 线霸压制力强，早补草鞋与回复、慎贪裸点金",
            lane_bully.join("、")
        ));
    }
    if lane_tips.is_empty() {
        lane_tips.push("按常规对线节奏补齐小件与鞋子，平稳过渡到第一件核心节奏装".to_string());
    }
    lane_items.truncate(5);

    // ---- 6. Build Authentic Major-Item Skeleton & Synthesize 1->6 Custom Plan ----
    #[derive(Clone)]
    struct DraftStep {
        slug: String,
        avg_min: u32,
        is_core: bool,
        tag: String,
        replaces: Option<String>,
        reason: String,
    }

    let mut stat_min_map: HashMap<String, u32> = HashMap::new();
    let mut quantile_map: HashMap<String, String> = HashMap::new();
    let mut d2pt_pool: HashSet<String> = HashSet::new();
    if let Some(rep) = d2pt {
        for pr in &rep.progression {
            let n = normalize_item_slug(&pr.slug);
            d2pt_pool.insert(n.clone());
            let m = if pr.p50_min > 0 {
                pr.p50_min as u32
            } else {
                parse_min_str(&pr.timing)
            };
            if m > 0 {
                stat_min_map.entry(n.clone()).or_insert(m);
            }
            if pr.p25_min > 0 && pr.p75_min > 0 {
                quantile_map
                    .entry(n)
                    .or_insert_with(|| format!("P25 {}m–P75 {}m", pr.p25_min, pr.p75_min));
            }
        }
        for st in &rep.stats {
            let n = normalize_item_slug(&st.slug);
            d2pt_pool.insert(n.clone());
            let m = if st.p50_min > 0 {
                st.p50_min as u32
            } else {
                parse_min_str(&st.avg_time)
            };
            if m > 0 {
                stat_min_map.entry(n.clone()).or_insert(m);
            }
            if st.p25_min > 0 && st.p75_min > 0 {
                quantile_map
                    .entry(n)
                    .or_insert_with(|| format!("P25 {}m–P75 {}m", st.p25_min, st.p75_min));
            }
        }
        for bk in &rep.lategame {
            for it in &bk.items {
                d2pt_pool.insert(normalize_item_slug(&it.slug));
            }
        }
    }

    let mut steps_raw: Vec<DraftStep> = Vec::new();
    let mut seen_major: HashSet<String> = HashSet::new();
    if let Some(rep) = d2pt {
        // Check if progression contains upgraded items so we don't duplicate intermediate sub-items
        let has_pike = rep
            .progression
            .iter()
            .any(|p| normalize_item_slug(&p.slug) == "hurricane_pike")
            || rep.lategame.iter().any(|b| {
                b.items
                    .iter()
                    .any(|i| normalize_item_slug(&i.slug) == "hurricane_pike")
            });
        for pr in &rep.progression {
            let norm = normalize_item_slug(&pr.slug);
            if is_starter_or_trinket(&norm) {
                continue;
            }
            if norm == "force_staff" && has_pike && !is_support {
                continue; // Hurricane Pike covers Force Staff for ranged cores
            }
            if !seen_major.insert(norm.clone()) {
                continue;
            }
            let m = parse_min_str(&pr.timing);
            steps_raw.push(DraftStep {
                slug: norm,
                avg_min: m,
                is_core: pr.is_core,
                tag: if pr.is_core {
                    "核心".to_string()
                } else {
                    "后期".to_string()
                },
                replaces: None,
                reason: if pr.is_core {
                    "7.42a 离线快照核心节奏装（中位完成时机）".to_string()
                } else {
                    "常规后期成型装".to_string()
                },
            });
        }
        // Extend cleanly through Minute 55+ lategame 6-slot items, favoring positive-WR-lift items
        let mut late_cands: Vec<(f32, String, u32, String)> = Vec::new();
        for bk in rep.lategame.iter().rev() {
            for it in &bk.items {
                let norm = normalize_item_slug(&it.slug);
                if is_starter_or_trinket(&norm)
                    || is_boots_item(&norm)
                    || !seen_major.insert(norm.clone())
                {
                    continue;
                }
                let m = stat_min_map.get(&norm).copied().unwrap_or(45);
                let lift = wr_lift_map.get(&norm).copied().unwrap_or(0.0);
                // Avoid negative-WR late-game trap items (e.g. -8.7% Swift Blink) unless forced by vs_stats
                if lift <= -5.0 && !surge_by_slug.contains_key(&norm) {
                    continue;
                }
                late_cands.push((
                    lift,
                    norm,
                    m,
                    format!(
                        "D2PT {} 常见六神成装",
                        bk.label.replace("Minute ", "") + "m"
                    ),
                ));
            }
        }
        // Also consider top high-WR-lift (>+5% WR, >=15% buy rate) late items from Item Stats (e.g. Aghs +9.4%)
        for st in &rep.stats {
            let norm = normalize_item_slug(&st.slug);
            if is_starter_or_trinket(&norm) || is_boots_item(&norm) || seen_major.contains(&norm) {
                continue;
            }
            let lift = wr_lift_map.get(&norm).copied().unwrap_or(0.0);
            let buy = st
                .buy_rate
                .trim_end_matches('%')
                .parse::<f32>()
                .unwrap_or(0.0);
            let m = parse_min_str(&st.avg_time);
            if lift >= 5.0 && buy >= 15.0 && m >= 18 {
                seen_major.insert(norm.clone());
                late_cands.push((
                    lift + 2.0,
                    norm,
                    m,
                    format!("高胜率成型装（购买率 {} · {}）", st.buy_rate, st.lift),
                ));
            }
        }
        late_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, norm, m, reason) in late_cands.into_iter().take(3) {
            steps_raw.push(DraftStep {
                slug: norm,
                avg_min: m,
                is_core: false,
                tag: "后期".to_string(),
                replaces: None,
                reason,
            });
        }
    }

    let tip_by_slug: HashMap<String, &MatchupTip> = tips
        .iter()
        .map(|t| (normalize_item_slug(&t.slug), t))
        .collect();

    // ---- Rule 1: Rush (`提前`) items already in the build that need earlier timing ----
    let mut rush_indices: Vec<(usize, String, u32)> = Vec::new();
    for (idx, st) in steps_raw.iter().enumerate() {
        if is_boots_item(&st.slug) || idx <= 1 {
            continue;
        }
        let vs_ev = surge_by_slug.get(&st.slug);
        let tip = tip_by_slug.get(&st.slug).copied();
        let vs_rush = vs_ev
            .map(|e| e.delta_min <= -4 && e.total_vs_matches >= 3)
            .unwrap_or(false);
        let vs_surge_hi = vs_ev.map(|e| e.delta_buy_pct >= 12.0).unwrap_or(false);
        let tip_hi = tip.map(|t| t.priority == "高").unwrap_or(false);
        let ally_catch_rush = ally_needs_catch
            && matches!(
                st.slug.as_str(),
                "sheepstick" | "orchid" | "bloodthorn" | "gungir"
            );

        if (vs_rush || tip_hi || vs_surge_hi || ally_catch_rush) && idx >= 3 {
            let mut reasons = Vec::new();
            if let Some(ev) = vs_ev {
                if !ev.drivers.is_empty() {
                    reasons.push(format!("高分对抗实盘: {}", ev.drivers.join("、")));
                }
            }
            if let Some(t) = tip {
                reasons.push(t.reason.clone());
            } else if ally_catch_rush {
                reasons.push("我方缺硬控，建议提前补留人装".to_string());
            }
            let new_min = vs_ev
                .filter(|e| e.avg_min > 0 && e.avg_min < st.avg_min)
                .map(|e| e.avg_min)
                .unwrap_or_else(|| st.avg_min.saturating_sub(5).max(16));
            rush_indices.push((idx, reasons.join("；"), new_min));
        } else if let Some(t) = tip {
            // Even if already early enough, annotate why it's great this game!
            rush_indices.push((idx, format!("KEEP:{}", t.reason), st.avg_min));
        }
    }

    // Apply annotations and physically move up to 1-2 rushed items forward cleanly
    let mut promoted_count = 0usize;
    for (orig_idx, reason, new_min) in rush_indices {
        if let Some(keep_r) = reason.strip_prefix("KEEP:") {
            if let Some(st) = steps_raw.get_mut(orig_idx) {
                st.reason = keep_r.to_string();
            }
            continue;
        }
        if promoted_count >= 2 || orig_idx >= steps_raw.len() {
            continue;
        }
        let mut item = steps_raw.remove(orig_idx);
        item.tag = "提前".to_string();
        item.avg_min = new_min;
        item.reason = reason;
        // Place right after Boots + 1st mandatory core item (slot index 2)
        let target_idx = 2usize.min(steps_raw.len());
        steps_raw.insert(target_idx, item);
        promoted_count += 1;
    }

    // ---- Rule 2: Insert / Substitute (`对策` / `替换`) high-value matchup items NOT yet in skeleton ----
    let mut counter_candidates: Vec<(f32, String, u32, String)> = Vec::new();

    // From real D2PT + STRATZ Divine+ winning `vs_stats` surges first (highest credibility!)
    for ev in &vs_surges {
        if steps_raw.iter().any(|s| s.slug == ev.slug) {
            continue;
        }
        let lift = ev.wr_lift.unwrap_or(0.0);
        // Penalize negative-WR trap items unless strongly demanded by >=2 enemies or huge surge
        if lift <= -4.0 && ev.resonance_count < 2 && ev.delta_buy_pct < 25.0 {
            continue;
        }
        if ev.delta_buy_pct >= 10.0 {
            let res_prefix = if ev.resonance_count >= 2 {
                format!("共振克制{}人 · ", ev.resonance_count)
            } else {
                String::new()
            };
            let reason = if let Some(t) = tip_by_slug.get(&ev.slug) {
                format!("{}{} · {}", res_prefix, ev.drivers.join("、"), t.reason)
            } else {
                format!(
                    "{}胜局异动（常规 {:.0}% → 本局 {:.0}% · {}）",
                    res_prefix,
                    ev.base_buy_pct,
                    ev.weighted_vs_pct,
                    ev.drivers.join("、")
                )
            };
            let score = 100.0 + ev.delta_buy_pct + lift.clamp(-8.0, 12.0) * 2.5;
            counter_candidates.push((score, ev.slug.clone(), ev.avg_min.max(20), reason));
        }
    }

    // From tactical matchup_tips (weighted by real item winrate lift!)
    for t in tips {
        let norm = normalize_item_slug(&t.slug);
        if steps_raw.iter().any(|s| s.slug == norm)
            || counter_candidates.iter().any(|(_, sl, _, _)| sl == &norm)
        {
            continue;
        }
        let in_pool = d2pt_pool.contains(&norm);
        let lift = wr_lift_map.get(&norm).copied().unwrap_or(0.0);
        if in_pool || t.priority == "高" {
            let score = (if t.priority == "高" { 60.0 } else { 35.0 })
                + (if in_pool { 20.0 } else { 0.0 })
                + lift.clamp(-8.0, 12.0) * 2.5;
            let m = stat_min_map.get(&norm).copied().unwrap_or(28);
            counter_candidates.push((score, norm, m, t.reason.clone()));
        }
    }

    // Ally catch-gap fallback: pick the highest-WR-lift catch item in this hero's D2PT pool!
    if ally_needs_catch {
        let mut catch_pool: Vec<(f32, &str)> = ["sheepstick", "orchid", "bloodthorn", "gungir"]
            .into_iter()
            .filter(|s| d2pt_pool.contains(*s) && !steps_raw.iter().any(|r| r.slug == *s))
            .map(|s| (wr_lift_map.get(s).copied().unwrap_or(0.0), s))
            .collect();
        catch_pool.sort_by(|a, b| b.0.total_cmp(&a.0));
        if let Some((lift, best_catch)) = catch_pool.first().copied() {
            if !counter_candidates
                .iter()
                .any(|(_, sl, _, _)| sl == best_catch)
            {
                let m = stat_min_map.get(best_catch).copied().unwrap_or(30);
                counter_candidates.push((
                    55.0 + lift.clamp(-6.0, 12.0) * 2.0,
                    best_catch.to_string(),
                    m,
                    "我方缺稳定硬控，补高胜率控制装抓敌方高机动核".to_string(),
                ));
            }
        }
    }

    counter_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_, slug, avg_min, reason) in counter_candidates.into_iter().take(2) {
        // If already >= 7 steps, replace the LOWEST winrate-lift non-CORE late item!
        let mut replaces_zh: Option<String> = None;
        if steps_raw.len() >= 7 {
            let rep_idx = steps_raw
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    !s.is_core
                        && !is_boots_item(&s.slug)
                        && s.tag == "后期"
                        && !surge_by_slug.contains_key(&s.slug)
                        && !tip_by_slug.contains_key(&s.slug)
                })
                .min_by(|(_, a), (_, b)| {
                    let la = wr_lift_map.get(&a.slug).copied().unwrap_or(0.0);
                    let lb = wr_lift_map.get(&b.slug).copied().unwrap_or(0.0);
                    la.total_cmp(&lb)
                })
                .map(|(i, _)| i);
            if let Some(ri) = rep_idx {
                let removed = steps_raw.remove(ri);
                replaces_zh = Some(item_db.display_by_slug(&removed.slug).0);
            }
        }

        let tag = if replaces_zh.is_some() {
            "替换".to_string()
        } else {
            "对策".to_string()
        };
        let pos_idx = steps_raw
            .iter()
            .position(|s| !is_boots_item(&s.slug) && s.avg_min > avg_min && s.avg_min > 0)
            .unwrap_or(steps_raw.len())
            .max(1.min(steps_raw.len()));
        steps_raw.insert(
            pos_idx,
            DraftStep {
                slug,
                avg_min,
                is_core: false,
                tag,
                replaces: replaces_zh,
                reason,
            },
        );
    }

    // Cap to clean 7-step progression (Boots + 6 major items)
    steps_raw.truncate(7);

    let steps: Vec<PlannedBuildStep> = steps_raw
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            let (zh_name, icon_url) = item_db.display_by_slug(&s.slug);
            let target_min = if s.avg_min > 0 {
                format!("{}m", s.avg_min)
            } else {
                "后期".to_string()
            };
            let wr_lift_text = wr_lift_text_map.get(&s.slug).cloned();
            let quantile_range = quantile_map.get(&s.slug).cloned().unwrap_or_default();
            PlannedBuildStep {
                order: (i + 1) as u8,
                slug: s.slug,
                zh_name,
                icon_url,
                target_min,
                quantile_range,
                tag: s.tag,
                replaces: s.replaces,
                wr_lift_text,
                reason: s.reason,
            }
        })
        .collect();

    let data_source_note = if total_d2pt_vs_games > 0 || total_stratz_divine_wins > 0 {
        format!(
            "离线快照 7.42a · 分位数 + 对抗实盘({}场)",
            total_d2pt_vs_games.saturating_add(total_stratz_divine_wins)
        )
    } else if d2pt.is_some() {
        "离线快照 7.42a · 分段出装分位数 (<1ms)".to_string()
    } else {
        "离线快照对策推演".to_string()
    };

    MatchBuildPlan {
        lane_matchup_label,
        lane_tips,
        lane_items,
        threat_tags,
        ally_notes,
        steps,
        vs_surges,
        data_source_note,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_d2pt_and_valve_slugs() {
        assert_eq!(normalize_item_slug("manta_style"), "manta");
        assert_eq!(normalize_item_slug("linkens_sphere"), "sphere");
        assert_eq!(normalize_item_slug("item_eye_of_skadi"), "skadi");
    }

    #[test]
    fn builds_encoded_d2pt_urls() {
        assert_eq!(
            d2pt_build_url("Arc Warden", Position::Mid),
            "https://dota2protracker.com/hero/Arc%20Warden?role=mid&section=builds"
        );
        assert_eq!(
            d2pt_build_url("Riki", Position::Safe),
            "https://dota2protracker.com/hero/Riki?role=carry&section=builds"
        );
    }

    #[test]
    fn matchup_tips_prioritize_real_threats() {
        let mut db = ItemDb::default();
        db.insert_item(ItemMeta {
            id: 116,
            slug: "black_king_bar".into(),
            zh_name: "黑皇杖".into(),
            en_name: "Black King Bar".into(),
            icon_url: String::new(),
        });
        let d2pt = D2ptBuildReport {
            stats: vec![D2ptStatItem {
                slug: "sphere".into(),
                name: "Linken's Sphere".into(),
                buy_rate: "8.4%".into(),
                avg_time: "36m".into(),
                time_range: "(30m-43m)".into(),
                p25_min: 30,
                p50_min: 36,
                p75_min: 43,
                lift: "+26.9%".into(),
                is_core: false,
                icon_url: String::new(),
            }],
            ..Default::default()
        };
        let tips = build_matchup_tips(&[29, 26, 5, 8], Position::Mid, Some(&d2pt), &db, |id| {
            format!("H{id}")
        });
        assert!(tips.iter().any(|t| t.slug == "black_king_bar"));
        assert!(tips.iter().any(|t| t.slug == "sphere"));
        // Pos 5 support should prefer Glimmer Cape rather than forcing BKB
        let sup_tips = build_matchup_tips(
            &[29, 26, 5, 8],
            Position::HardSupport,
            Some(&d2pt),
            &db,
            |id| format!("H{id}"),
        );
        assert!(sup_tips.iter().any(|t| t.slug == "glimmer_cape"));
        assert!(!sup_tips.iter().any(|t| t.slug == "black_king_bar"));
        // Recipe items must never enter OpenDota timelines
        assert!(!is_major_timeline_item("recipe_black_king_bar"));
        assert!(is_major_timeline_item("black_king_bar"));

        // Verify MatchBuildPlan synthesizer promotes BKB & inserts vs-Puck Orchid surge cleanly
        let d2pt_od = D2ptBuildReport {
            progression: vec![
                D2ptProgItem {
                    slug: "power_treads".into(),
                    name: "Power Treads".into(),
                    timing: "7m".into(),
                    time_range: "P25 6m–P75 9m".into(),
                    p25_min: 6,
                    p50_min: 7,
                    p75_min: 9,
                    is_core: true,
                    icon_url: String::new(),
                },
                D2ptProgItem {
                    slug: "witch_blade".into(),
                    name: "Witch Blade".into(),
                    timing: "14m".into(),
                    time_range: "P25 12m–P75 16m".into(),
                    p25_min: 12,
                    p50_min: 14,
                    p75_min: 16,
                    is_core: true,
                    icon_url: String::new(),
                },
                D2ptProgItem {
                    slug: "blink".into(),
                    name: "Blink".into(),
                    timing: "21m".into(),
                    time_range: "P25 18m–P75 24m".into(),
                    p25_min: 18,
                    p50_min: 21,
                    p75_min: 24,
                    is_core: true,
                    icon_url: String::new(),
                },
                D2ptProgItem {
                    slug: "hurricane_pike".into(),
                    name: "Hurricane Pike".into(),
                    timing: "26m".into(),
                    time_range: "P25 23m–P75 30m".into(),
                    p25_min: 23,
                    p50_min: 26,
                    p75_min: 30,
                    is_core: true,
                    icon_url: String::new(),
                },
                D2ptProgItem {
                    slug: "black_king_bar".into(),
                    name: "BKB".into(),
                    timing: "33m".into(),
                    time_range: "P25 28m–P75 37m".into(),
                    p25_min: 28,
                    p50_min: 33,
                    p75_min: 37,
                    is_core: false,
                    icon_url: String::new(),
                },
                D2ptProgItem {
                    slug: "sheepstick".into(),
                    name: "Hex".into(),
                    timing: "38m".into(),
                    time_range: "P25 33m–P75 43m".into(),
                    p25_min: 33,
                    p50_min: 38,
                    p75_min: 43,
                    is_core: false,
                    icon_url: String::new(),
                },
            ],
            ..Default::default()
        };
        let vs_rep = D2ptVsStatsReport {
            baseline_matches: 120,
            baseline_items: vec![
                D2ptVsItem {
                    slug: "orchid".into(),
                    avg_min: 18,
                    buy_pct: 2.0,
                    qty: 1,
                },
                D2ptVsItem {
                    slug: "black_king_bar".into(),
                    avg_min: 33,
                    buy_pct: 35.0,
                    qty: 1,
                },
            ],
            per_enemy: vec![D2ptVsEnemySlice {
                enemy_id: 13,
                enemy_name: "Puck".into(),
                is_lane: true,
                is_pair: false,
                wins_only: true,
                source: "d2pt".into(),
                enemy_pos: 2,
                matches: 8,
                win_rate: Some(62.5),
                items: vec![
                    D2ptVsItem {
                        slug: "orchid".into(),
                        avg_min: 14,
                        buy_pct: 50.0,
                        qty: 1,
                    },
                    D2ptVsItem {
                        slug: "black_king_bar".into(),
                        avg_min: 24,
                        buy_pct: 60.0,
                        qty: 1,
                    },
                ],
            }],
        };
        let plan = synthesize_match_plan(
            MatchPlanInputs {
                my_hero_id: 76,
                position: Position::Mid,
                ally_ids: &[76, 8, 53, 45, 85],
                enemy_ids: &[8, 13, 29, 26, 5],
                enemy_positions: &[(8, 1), (13, 2), (29, 3), (26, 4), (5, 5)],
                d2pt: Some(&d2pt_od),
                vs_stats: Some(&vs_rep),
                tips: &tips,
            },
            &db,
            |id| format!("H{id}"),
        );
        assert!(plan.lane_matchup_label.contains("H13"));
        assert!(plan
            .vs_surges
            .iter()
            .any(|s| s.slug == "orchid" && s.delta_buy_pct > 20.0));
        assert!(plan.steps.iter().any(|s| s.slug == "orchid"));
        assert!(plan
            .steps
            .iter()
            .any(|s| s.slug == "black_king_bar" && s.tag == "提前"));
    }
}
