use crate::config::AppConfig;
use crate::storage;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const CACHE_TTL_SECS: u64 = 7 * 24 * 3600;

#[derive(Debug, Clone, Deserialize)]
struct OpenDotaHero {
    id: u32,
    name: String,
    localized_name: String,
    #[serde(default)]
    primary_attr: String,
    #[serde(default)]
    roles: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct OpenDotaLaneRoleRow {
    lane_role: u32,
    games: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveHeroFeedResp {
    result: ValveHeroFeedResult,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveHeroFeedResult {
    data: ValveHeroFeedData,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveHeroFeedData {
    heroes: Vec<ValveHeroItem>,
}

#[derive(Debug, Clone, Deserialize)]
struct ValveHeroItem {
    id: u32,
    #[serde(default)]
    name_loc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroMeta {
    pub id: u32,
    pub npc_name: String,
    pub short_name: String,
    pub localized_name: String,
    #[serde(default)]
    pub zh_name: Option<String>,
    #[serde(default)]
    pub primary_attr: String,
    #[serde(default)]
    pub roles: Vec<String>,
    pub steam_img_url: String,
    pub stratz_img_url: String,
}

impl HeroMeta {
    pub fn display_name(&self) -> &str {
        self.zh_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.localized_name)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedHeroes {
    fetched_at: u64,
    heroes: Vec<HeroMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedLaneRole {
    fetched_at: u64,
    /// Normalized [safe, mid, off] probabilities
    probs: [f32; 3],
}

#[derive(Debug, Clone, Default)]
pub struct HeroDb {
    pub heroes: HashMap<u32, HeroMeta>,
    pub by_short: HashMap<String, u32>,
    pub lane_probs: HashMap<u32, [f32; 3]>,
    /// Real Divine-bracket Pos 1..=5 probability distribution per heroId (from STRATZ positions meta).
    pub pos_rates: HashMap<u32, [f32; 5]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedPosRates {
    fetched_at: u64,
    bracket: String,
    rates: HashMap<u32, [f32; 5]>,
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
                .timeout(Duration::from_secs(12))
                .user_agent("dota2-rosh-assistant/0.1")
                .build()
                .map_err(|e| e.to_string())
        })
        .clone()
}

impl HeroDb {
    fn heroes_cache_path() -> PathBuf {
        AppConfig::cache_dir().join("heroes.json")
    }

    fn zh_cache_path() -> PathBuf {
        AppConfig::cache_dir().join("zh_names.json")
    }

    fn lane_cache_path() -> PathBuf {
        AppConfig::cache_dir().join("lane_roles.json")
    }

    pub fn pos_rates_cache_path() -> PathBuf {
        AppConfig::cache_dir().join("pos_rates.json")
    }

    #[allow(dead_code)]
    pub fn is_pos_rates_fresh() -> bool {
        if let Ok(text) = fs::read_to_string(Self::pos_rates_cache_path()) {
            if let Ok(cached) = serde_json::from_str::<CachedPosRates>(&text) {
                return now_secs().saturating_sub(cached.fetched_at) < CACHE_TTL_SECS
                    && cached.rates.len() >= 100;
            }
        }
        false
    }

    #[allow(dead_code)]
    pub fn save_pos_rates(&mut self, bracket: &str, rates: HashMap<u32, [f32; 5]>) {
        if rates.len() < 80 {
            return;
        }
        self.pos_rates = rates.clone();
        let cached = CachedPosRates {
            fetched_at: now_secs(),
            bracket: bracket.to_string(),
            rates,
        };
        if let Ok(json) = serde_json::to_string(&cached) {
            let _ = storage::atomic_write(&Self::pos_rates_cache_path(), json.as_bytes());
        }
    }

    pub fn load_from_cache() -> Self {
        let mut db = Self::default();
        if let Ok(text) = fs::read_to_string(Self::heroes_cache_path()) {
            if let Ok(cached) = serde_json::from_str::<CachedHeroes>(&text) {
                for h in cached.heroes {
                    db.by_short.insert(h.short_name.clone(), h.id);
                    db.heroes.insert(h.id, h);
                }
            }
        }
        if let Ok(text) = fs::read_to_string(Self::zh_cache_path()) {
            if let Ok(zh_map) = serde_json::from_str::<HashMap<u32, String>>(&text) {
                for (id, zh) in zh_map {
                    if let Some(h) = db.heroes.get_mut(&id) {
                        h.zh_name = Some(zh);
                    }
                }
            }
        }
        if let Ok(text) = fs::read_to_string(Self::lane_cache_path()) {
            if let Ok(lane_map) = serde_json::from_str::<HashMap<u32, CachedLaneRole>>(&text) {
                let now = now_secs();
                for (id, entry) in lane_map {
                    if now.saturating_sub(entry.fetched_at) < CACHE_TTL_SECS * 4 {
                        db.lane_probs.insert(id, entry.probs);
                    }
                }
            }
        }
        if let Ok(text) = fs::read_to_string(Self::pos_rates_cache_path()) {
            if let Ok(cached) = serde_json::from_str::<CachedPosRates>(&text) {
                db.pos_rates = cached.rates;
            }
        }
        if db.pos_rates.len() < 80 {
            const BUNDLED_POS_RATES: &str = include_str!("../assets/default_pos_rates.json");
            if let Ok(cached) = serde_json::from_str::<CachedPosRates>(BUNDLED_POS_RATES) {
                db.pos_rates = cached.rates;
            }
        }
        db
    }

    pub fn is_cache_fresh() -> bool {
        if let Ok(text) = fs::read_to_string(Self::heroes_cache_path()) {
            if let Ok(cached) = serde_json::from_str::<CachedHeroes>(&text) {
                return now_secs().saturating_sub(cached.fetched_at) < CACHE_TTL_SECS
                    && cached.heroes.len() >= 100;
            }
        }
        false
    }

    pub fn refresh_from_opendota(&mut self, force: bool) -> Result<usize, String> {
        if !force && Self::is_cache_fresh() && self.heroes.len() >= 100 {
            return Ok(self.heroes.len());
        }
        let client = build_http_client()?;
        let list: Vec<OpenDotaHero> = client
            .get("https://api.opendota.com/api/heroes")
            .send()
            .map_err(|e| format!("请求 OpenDota 英雄列表失败: {e}"))?
            .error_for_status()
            .map_err(|e| format!("OpenDota 状态错误: {e}"))?
            .json()
            .map_err(|e| format!("解析英雄列表失败: {e}"))?;

        let existing_zh: HashMap<u32, String> = self
            .heroes
            .iter()
            .filter_map(|(id, h)| h.zh_name.clone().map(|z| (*id, z)))
            .collect();

        let mut heroes_vec = Vec::with_capacity(list.len());
        self.heroes.clear();
        self.by_short.clear();

        for row in list {
            let short = row
                .name
                .strip_prefix("npc_dota_hero_")
                .unwrap_or(&row.name)
                .to_string();
            let meta = HeroMeta {
                id: row.id,
                npc_name: row.name,
                steam_img_url: format!(
                    "https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react/heroes/{}.png",
                    short
                ),
                stratz_img_url: format!(
                    "https://cdn.stratz.com/images/dota2/heroes/{}_horz.png",
                    short
                ),
                short_name: short.clone(),
                localized_name: row.localized_name,
                zh_name: existing_zh.get(&row.id).cloned(),
                primary_attr: row.primary_attr,
                roles: row.roles,
            };
            self.by_short.insert(short, meta.id);
            self.heroes.insert(meta.id, meta.clone());
            heroes_vec.push(meta);
        }

        let cached = CachedHeroes {
            fetched_at: now_secs(),
            heroes: heroes_vec,
        };
        if let Ok(json) = serde_json::to_string(&cached) {
            let _ = storage::atomic_write(&Self::heroes_cache_path(), json.as_bytes());
        }
        // Also fetch official Simplified Chinese hero names from Valve's public datafeed (zero API key).
        let _ = self.refresh_zh_names_from_valve(&client);
        Ok(self.heroes.len())
    }

    pub fn refresh_zh_names_from_valve(
        &mut self,
        client: &reqwest::blocking::Client,
    ) -> Result<usize, String> {
        let resp: ValveHeroFeedResp = client
            .get("https://www.dota2.com/datafeed/herolist?language=schinese")
            .send()
            .map_err(|e| format!("请求官方中文英雄名失败: {e}"))?
            .error_for_status()
            .map_err(|e| format!("官方中文源状态错误: {e}"))?
            .json()
            .map_err(|e| format!("解析官方中文英雄名失败: {e}"))?;
        let pairs: Vec<(u32, String)> = resp
            .result
            .data
            .heroes
            .into_iter()
            .filter(|h| !h.name_loc.trim().is_empty())
            .map(|h| (h.id, h.name_loc))
            .collect();
        let count = pairs.len();
        self.merge_zh_names(&pairs);
        Ok(count)
    }

    pub fn merge_zh_names(&mut self, pairs: &[(u32, String)]) -> bool {
        let mut changed = false;
        for (id, name) in pairs {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(h) = self.heroes.get_mut(id) {
                if h.zh_name.as_deref() != Some(trimmed) {
                    h.zh_name = Some(trimmed.to_string());
                    changed = true;
                }
            }
        }
        if changed {
            let map: HashMap<u32, String> = self
                .heroes
                .iter()
                .filter_map(|(id, h)| h.zh_name.clone().map(|z| (*id, z)))
                .collect();
            if let Ok(json) = serde_json::to_string(&map) {
                let _ = storage::atomic_write(&Self::zh_cache_path(), json.as_bytes());
            }
        }
        changed
    }

    pub fn role_tags_map(&self) -> HashMap<u32, Vec<String>> {
        self.heroes
            .iter()
            .map(|(id, h)| (*id, h.roles.clone()))
            .collect()
    }

    pub fn hero_name(&self, hero_id: u32) -> String {
        self.heroes
            .get(&hero_id)
            .map(|h| h.display_name().to_string())
            .unwrap_or_else(|| format!("#{}", hero_id))
    }

    pub fn fetch_lane_role_if_missing(&mut self, hero_id: u32) -> Option<[f32; 3]> {
        if let Some(&p) = self.lane_probs.get(&hero_id) {
            return Some(p);
        }
        let client = build_http_client().ok()?;
        let url = format!(
            "https://api.opendota.com/api/scenarios/laneRoles?hero_id={}",
            hero_id
        );
        let rows: Vec<OpenDotaLaneRoleRow> = client
            .get(url)
            .send()
            .ok()?
            .error_for_status()
            .ok()?
            .json()
            .ok()?;

        // Aggregate games for lane_role 1 (Safe), 2 (Mid), 3 (Off)
        let mut counts = [0.0f32; 3];
        for r in rows {
            if let Ok(g) = r.games.parse::<f32>() {
                match r.lane_role {
                    1 => counts[0] += g,
                    2 => counts[1] += g,
                    3 => counts[2] += g,
                    _ => {}
                }
            }
        }
        let sum = counts[0] + counts[1] + counts[2];
        if sum < 5.0 {
            return None;
        }
        // Laplace smoothing so rare flex lanes aren't strictly zeroed out
        let smoothed = [counts[0] + 2.0, counts[1] + 2.0, counts[2] + 2.0];
        let s_sum = smoothed[0] + smoothed[1] + smoothed[2];
        let probs = [
            smoothed[0] / s_sum,
            smoothed[1] / s_sum,
            smoothed[2] / s_sum,
        ];
        self.lane_probs.insert(hero_id, probs);
        self.persist_lane_roles();
        Some(probs)
    }

    fn persist_lane_roles(&self) {
        let now = now_secs();
        let map: HashMap<u32, CachedLaneRole> = self
            .lane_probs
            .iter()
            .map(|(id, probs)| {
                (
                    *id,
                    CachedLaneRole {
                        fetched_at: now,
                        probs: *probs,
                    },
                )
            })
            .collect();
        if let Ok(json) = serde_json::to_string(&map) {
            let _ = storage::atomic_write(&Self::lane_cache_path(), json.as_bytes());
        }
    }

    pub fn download_missing_templates<F>(&self, force: bool, mut on_progress: F) -> (usize, usize)
    where
        F: FnMut(usize, usize),
    {
        let dir = AppConfig::templates_dir();
        let targets: Vec<HeroMeta> = self
            .heroes
            .values()
            .filter(|h| force || !dir.join(format!("{}.png", h.id)).exists())
            .cloned()
            .collect();

        let total = targets.len();
        if total == 0 {
            on_progress(0, 0);
            return (0, 0);
        }

        let client = match build_http_client() {
            Ok(c) => c,
            Err(_) => return (0, total),
        };

        let queue = Arc::new(Mutex::new(targets));
        let done = Arc::new(Mutex::new(0usize));
        let ok_count = Arc::new(Mutex::new(0usize));

        let workers = 6usize.min(total);
        std::thread::scope(|s| {
            for _ in 0..workers {
                let q = Arc::clone(&queue);
                let d = Arc::clone(&done);
                let okc = Arc::clone(&ok_count);
                let client_ref = &client;
                let dir_ref = &dir;
                s.spawn(move || loop {
                    let item = { q.lock().unwrap().pop() };
                    let Some(hero) = item else { break };
                    let out_path = dir_ref.join(format!("{}.png", hero.id));
                    let success = download_portrait(client_ref, &hero.steam_img_url, &out_path)
                        || download_portrait(client_ref, &hero.stratz_img_url, &out_path);
                    if success {
                        *okc.lock().unwrap() += 1;
                    }
                    *d.lock().unwrap() += 1;
                });
            }
        });

        let ok = *ok_count.lock().unwrap();
        let finished = *done.lock().unwrap();
        on_progress(finished, total);
        (ok, total.saturating_sub(ok))
    }

    pub fn save_custom_template(hero_id: u32, crop: &RgbaImage) -> Result<PathBuf, String> {
        let dir = AppConfig::custom_templates_dir();
        let ts = now_secs();
        let path = dir.join(format!("{}_{}.png", hero_id, ts));
        crop.save(&path)
            .map_err(|e| format!("保存自定义头像失败: {e}"))?;
        Ok(path)
    }

    pub fn template_count(&self) -> usize {
        let dir = AppConfig::templates_dir();
        fs::read_dir(dir)
            .map(|it| {
                it.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("png"))
                    .count()
            })
            .unwrap_or(0)
    }
}

fn download_portrait(client: &reqwest::blocking::Client, url: &str, out_path: &PathBuf) -> bool {
    let Ok(resp) = client.get(url).send() else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(bytes) = resp.bytes() else {
        return false;
    };
    // Decode by magic bytes so WebP served under .png URLs works cleanly.
    let Ok(img) = image::load_from_memory(&bytes) else {
        return false;
    };
    img.to_rgba8().save(out_path).is_ok()
}

impl rosh_core::types::HeroNameResolver for HeroDb {
    fn hero_name(&self, hero_id: u32) -> String {
        HeroDb::hero_name(self, hero_id)
    }
}
