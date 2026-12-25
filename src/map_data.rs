//! Read-only Dota 2 `7.42a` static map geometry, Source 2 Binary KV3 v5 / EntityLump parser,
//! 18-zone tactical graph generator, and `7.42a` neutral/lane bounty scaling rules.
//!
//! Strict Data Provenance Policy:
//! - Zero legacy (`7.33`/`7.38`/`7.40`/`7.41`) hardcoded coordinates or camp tables.
//! - All coordinates, overview projection bounds, towers, neutral camps, Twin Gates,
//!   Lotus Pools, Wisdom Shrines, Roshan pits, Tormentors, runes, and lane `path_corner`
//!   splines are statically extracted from the local installed `7.42a` Dota 2
//!   `pak01_dir.vpk` and `maps/dota.vpk`.
//! - Every persisted dataset carries `"patch": "7.42a"` and is validated against
//!   `crate::config::TARGET_DOTA_PATCH` at load time.

use crate::config::{AppConfig, Side, TARGET_DOTA_PATCH};
use crate::storage;
use crate::vpk::{self, VpkArchive};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

// ============================================================================
// Public 7.42a Map & Tactical Graph Data Structures
// ============================================================================

pub use rosh_core::map_data::*;

pub fn map_geometry_cache_path() -> PathBuf {
    AppConfig::cache_dir().join(format!("map_geometry_{TARGET_DOTA_PATCH}.json"))
}

/// Loads cached `7.42a` map geometry if fresh and patch-validated; otherwise parses local
/// `maps/dota.vpk` and `pak01_dir.vpk` statically (read-only) and persists the cache.
pub fn load_or_extract_map_geometry(force: bool) -> Result<MapGeometry742a, String> {
    let dota_dir =
        vpk::find_dota_dir().ok_or_else(|| "未检测到本地 Dota 2 安装目录".to_string())?;
    load_or_extract_map_geometry_from_dir(&dota_dir, force)
}

pub fn load_or_extract_map_geometry_from_dir(
    dota_dir: &Path,
    force: bool,
) -> Result<MapGeometry742a, String> {
    let map_vpk_path = dota_dir.join("maps").join("dota.vpk");
    let map_meta =
        fs::metadata(&map_vpk_path).map_err(|e| format!("读取 maps/dota.vpk 失败: {e}"))?;
    let map_len = map_meta.len();
    let map_mtime = map_meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let cache_file = map_geometry_cache_path();
    if !force {
        if let Ok(text) = fs::read_to_string(&cache_file) {
            if let Ok(cached) = serde_json::from_str::<MapGeometry742a>(&text) {
                if cached.validate_source_quality().is_ok()
                    && cached.schema_version == MAP_GEOMETRY_SCHEMA_VERSION
                    && cached.source_map_vpk_len == map_len
                    && cached.source_map_vpk_mtime == map_mtime
                {
                    return Ok(cached);
                }
            }
        }
    }

    let extracted = extract_map_geometry_742a(dota_dir, map_len, map_mtime)?;
    extracted.validate_source_quality()?;
    if let Ok(json) = serde_json::to_string_pretty(&extracted) {
        let _ = storage::atomic_write(&cache_file, json.as_bytes());
    }
    Ok(extracted)
}

// ============================================================================
// 7.42a Overview & NPC Text Parsers (`pak01_dir.vpk`)
// ============================================================================

/// Parses `resource/overviews/dota.txt` directly from `pak01_dir.vpk`.
pub fn parse_overview_txt(text: &str) -> Result<MapOverviewBounds, String> {
    let mut pos_x: Option<f32> = None;
    let mut pos_y: Option<f32> = None;
    let mut scale: Option<f32> = None;

    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() || line == "{" || line == "}" {
            continue;
        }
        let tokens: Vec<&str> = line
            .split_whitespace()
            .map(|t| t.trim_matches('"'))
            .collect();
        if tokens.len() >= 2 {
            match tokens[0].to_ascii_lowercase().as_str() {
                "pos_x" => pos_x = tokens[1].parse::<f32>().ok(),
                "pos_y" => pos_y = tokens[1].parse::<f32>().ok(),
                "scale" => scale = tokens[1].parse::<f32>().ok(),
                _ => {}
            }
        }
    }

    let bounds = MapOverviewBounds {
        patch: TARGET_DOTA_PATCH.to_string(),
        pos_x: pos_x.ok_or_else(|| "resource/overviews/dota.txt 缺少 pos_x".to_string())?,
        pos_y: pos_y.ok_or_else(|| "resource/overviews/dota.txt 缺少 pos_y".to_string())?,
        scale: scale.ok_or_else(|| "resource/overviews/dota.txt 缺少 scale".to_string())?,
        overview_res: 1024.0,
    };
    bounds.validate_patch()?;
    Ok(bounds)
}

#[derive(Debug, Clone, Default)]
pub struct NpcUnitBounty {
    pub gold_min: f32,
    pub gold_max: f32,
    pub xp: f32,
}

/// Quote-aware KV1 line stripper: removes `//` comments outside quotes and counts `{`/`}` outside quotes.
fn strip_kv1_line_and_count_braces(raw_line: &str) -> (String, i32, i32) {
    let mut clean = String::with_capacity(raw_line.len());
    let mut in_quotes = false;
    let mut escape = false;
    let mut opens = 0i32;
    let mut closes = 0i32;
    let bytes = raw_line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i];
        if !in_quotes && ch == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            break;
        }
        if in_quotes {
            if escape {
                escape = false;
            } else if ch == b'\\' {
                escape = true;
            } else if ch == b'"' {
                in_quotes = false;
            }
        } else if ch == b'"' {
            in_quotes = true;
        } else if ch == b'{' {
            opens += 1;
        } else if ch == b'}' {
            closes += 1;
        }
        clean.push(ch as char);
        i += 1;
    }
    (clean.trim().to_string(), opens, closes)
}

/// Parses 7.42a neutral unit gold/XP values from `scripts/npc/npc_units.txt`.
/// Uses a quote-aware KV1 scanner so nested blocks and quoted braces/slashes never drift brace depth.
pub fn parse_neutral_bounties_from_npc_units(text: &str) -> HashMap<String, NpcUnitBounty> {
    let mut map = HashMap::new();
    let mut current_unit: Option<String> = None;
    let mut brace_depth: i32 = 0;
    let mut cur = NpcUnitBounty::default();
    let clean_text = text.trim_start_matches('\u{feff}');

    for raw_line in clean_text.lines() {
        let (line, opens, closes) = strip_kv1_line_and_count_braces(raw_line);
        if line.is_empty() {
            continue;
        }

        // Top-level unit header inside `"DOTAUnits" { "npc_dota_neutral_..." { ... } }`
        if brace_depth == 1 && closes == 0 {
            let token_part = line.split('{').next().unwrap_or("").trim();
            if token_part.starts_with('"')
                && token_part.ends_with('"')
                && token_part.matches('"').count() == 2
            {
                let trimmed = token_part.trim_matches('"');
                if trimmed.starts_with("npc_dota_neutral_") {
                    current_unit = Some(trimmed.to_string());
                    cur = NpcUnitBounty::default();
                }
            }
        } else if brace_depth == 2 && current_unit.is_some() {
            if let Some((k, v)) = parse_kv1_pair(&line) {
                match k {
                    "BountyGoldMin" => cur.gold_min = v.parse().unwrap_or(cur.gold_min),
                    "BountyGoldMax" => cur.gold_max = v.parse().unwrap_or(cur.gold_max),
                    "BountyXP" => cur.xp = v.parse().unwrap_or(cur.xp),
                    _ => {}
                }
            }
        }

        brace_depth = (brace_depth + opens - closes).max(0);
        if closes > 0 && brace_depth <= 1 {
            if let Some(u) = current_unit.take() {
                if cur.gold_max > 0.0 || cur.xp > 0.0 {
                    map.insert(u, cur.clone());
                }
            }
        }
    }
    map
}

/// Parses 7.42a hero base move speeds from `scripts/npc/npc_heroes.txt`.
pub fn parse_hero_move_speeds_from_npc_heroes(text: &str) -> HashMap<String, f32> {
    let mut map = HashMap::new();
    let mut current_hero: Option<String> = None;
    let mut brace_depth: i32 = 0;
    let mut base_ms: f32 = 300.0;

    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let opens = line.chars().filter(|&c| c == '{').count() as i32;
        let closes = line.chars().filter(|&c| c == '}').count() as i32;

        if brace_depth == 1 && opens == 0 && closes == 0 {
            let trimmed = line.trim_matches('"');
            if trimmed == "npc_dota_hero_base" || trimmed.starts_with("npc_dota_hero_") {
                current_hero = Some(trimmed.to_string());
            }
        } else if brace_depth == 2 {
            if let Some((k, v)) = parse_kv1_pair(line) {
                if k == "MovementSpeed" {
                    if let Ok(ms) = v.parse::<f32>() {
                        if current_hero.as_deref() == Some("npc_dota_hero_base") {
                            base_ms = ms;
                        } else if let Some(ref h) = current_hero {
                            map.insert(h.clone(), ms);
                        }
                    }
                }
            }
        }

        brace_depth += opens - closes;
        if brace_depth == 1 {
            if let Some(h) = current_hero.take() {
                if h != "npc_dota_hero_base" {
                    map.entry(h).or_insert(base_ms);
                }
            }
        }
    }
    map
}

fn parse_kv1_pair(line: &str) -> Option<(&str, &str)> {
    let mut parts = line.split('"');
    let _before = parts.next()?;
    let key = parts.next()?;
    let _mid = parts.next()?;
    let val = parts.next()?;
    Some((key, val))
}

/// Computes exact average 0-minute `(gold, xp, avg_creep_count)` per camp tier and Home Jungle side
/// using real `7.42a` `npc_units.txt` neutral unit bounties.
///
/// Enforces all `7.42a` Home Jungle invariants:
/// - Radiant Home Jungle: Kobold (2 Kobolds)/Hill Troll (Small); Wolf/Ogre/Radigull (Medium);
///   Centaur/Wildwing/Eimermole (Large).
/// - Dire Home Jungle: Vhoul/Ghost/Harpy (Small); Satyr/Mud Golem/Odobenus (Medium);
///   Large Satyr (2x Mindstealer)/Hellbear/Dark Troll (Large).
/// - Flooded / Amphibian: Tadpole / Froglet / Grown Frog / Ancient Frog.
/// - Ancient: Black Dragon / Granite Golem / Frostbitten Golem (Ancient Thunderhide removed in 7.42).
fn estimate_742a_camp_base_bounty(
    tier: CampTier,
    origin: CampOrigin,
    unit_bounties: &HashMap<String, NpcUnitBounty>,
) -> Result<(f32, f32, f32), String> {
    let avg_roster_pool = |camps: &[&[(&str, f32)]]| -> Option<(f32, f32, f32)> {
        let mut g_total = 0.0f32;
        let mut x_total = 0.0f32;
        let mut c_total = 0.0f32;
        let mut valid_camps = 0usize;
        for camp in camps {
            let mut cg = 0.0f32;
            let mut cx = 0.0f32;
            let mut cc = 0.0f32;
            let mut matched = 0usize;
            for &(unit, count) in *camp {
                let b = unit_bounties.get(unit)?;
                cg += 0.5 * (b.gold_min + b.gold_max) * count;
                cx += b.xp * count;
                cc += count;
                matched += 1;
            }
            if matched == camp.len() {
                g_total += cg;
                x_total += cx;
                c_total += cc;
                valid_camps += 1;
            }
        }
        (valid_camps == camps.len() && valid_camps > 0).then(|| {
            let denom = valid_camps as f32;
            (g_total / denom, x_total / denom, c_total / denom)
        })
    };

    Ok(match (tier, origin) {
        (CampTier::Small, CampOrigin::RadiantHome) => avg_roster_pool(&[
            &[
                ("npc_dota_neutral_kobold_taskmaster", 1.0),
                ("npc_dota_neutral_kobold_tunneler", 1.0),
                ("npc_dota_neutral_kobold", 2.0),
            ],
            &[
                ("npc_dota_neutral_forest_troll_berserker", 2.0),
                ("npc_dota_neutral_kobold_taskmaster", 1.0),
            ],
            &[
                ("npc_dota_neutral_forest_troll_berserker", 2.0),
                ("npc_dota_neutral_forest_troll_high_priest", 1.0),
            ],
        ])
        .ok_or_else(|| "7.42a Radiant small camp roster reward data missing".to_string())?,
        (CampTier::Small, CampOrigin::DireHome) => avg_roster_pool(&[
            &[("npc_dota_neutral_gnoll_assassin", 3.0)],
            &[
                ("npc_dota_neutral_ghost", 1.0),
                ("npc_dota_neutral_fel_beast", 2.0),
            ],
            &[
                ("npc_dota_neutral_harpy_storm", 1.0),
                ("npc_dota_neutral_harpy_scout", 2.0),
            ],
        ])
        .ok_or_else(|| "7.42a Dire small camp roster reward data missing".to_string())?,
        (CampTier::Small, CampOrigin::Flooded { .. }) => {
            avg_roster_pool(&[&[("npc_dota_neutral_tadpole", 3.0)]])
                .ok_or_else(|| "7.42a flooded small camp roster reward data missing".to_string())?
        }
        (CampTier::Medium, CampOrigin::RadiantHome) => avg_roster_pool(&[
            &[
                ("npc_dota_neutral_alpha_wolf", 1.0),
                ("npc_dota_neutral_giant_wolf", 2.0),
            ],
            &[
                ("npc_dota_neutral_ogre_magi", 1.0),
                ("npc_dota_neutral_ogre_mauler", 2.0),
            ],
            &[("npc_dota_neutral_radigull", 2.0)],
        ])
        .ok_or_else(|| "7.42a Radiant medium camp roster reward data missing".to_string())?,
        (CampTier::Medium, CampOrigin::DireHome) => avg_roster_pool(&[
            &[
                ("npc_dota_neutral_satyr_soulstealer", 2.0),
                ("npc_dota_neutral_satyr_trickster", 2.0),
            ],
            &[
                ("npc_dota_neutral_mud_golem", 2.0),
                ("npc_dota_neutral_mud_golem_split", 4.0),
            ],
            &[
                ("npc_dota_neutral_odobenus_frostmage", 1.0),
                ("npc_dota_neutral_odobenus_footman", 2.0),
            ],
        ])
        .ok_or_else(|| "7.42a Dire medium camp roster reward data missing".to_string())?,
        (CampTier::Medium, CampOrigin::Flooded { .. }) => avg_roster_pool(&[&[
            ("npc_dota_neutral_froglet", 2.0),
            ("npc_dota_neutral_froglet_mage", 1.0),
        ]])
        .ok_or_else(|| "7.42a flooded medium camp roster reward data missing".to_string())?,
        (CampTier::Large, CampOrigin::RadiantHome) => avg_roster_pool(&[
            &[
                ("npc_dota_neutral_centaur_khan", 1.0),
                ("npc_dota_neutral_centaur_outrunner", 1.0),
            ],
            &[
                ("npc_dota_neutral_enraged_wildkin", 1.0),
                ("npc_dota_neutral_wildkin", 2.0),
            ],
            &[
                ("npc_dota_neutral_eimermole_foreman", 1.0),
                ("npc_dota_neutral_eimermole", 1.0),
            ],
        ])
        .ok_or_else(|| "7.42a Radiant large camp roster reward data missing".to_string())?,
        (CampTier::Large, CampOrigin::DireHome) => avg_roster_pool(&[
            &[
                ("npc_dota_neutral_satyr_hellcaller", 1.0),
                ("npc_dota_neutral_satyr_soulstealer", 2.0),
            ],
            &[
                ("npc_dota_neutral_polar_furbolg_ursa_warrior", 1.0),
                ("npc_dota_neutral_polar_furbolg_champion", 1.0),
            ],
            &[
                ("npc_dota_neutral_dark_troll_warlord", 1.0),
                ("npc_dota_neutral_dark_troll", 2.0),
            ],
        ])
        .ok_or_else(|| "7.42a Dire large camp roster reward data missing".to_string())?,
        (CampTier::Large, CampOrigin::Flooded { .. }) => avg_roster_pool(&[&[
            ("npc_dota_neutral_grown_frog", 2.0),
            ("npc_dota_neutral_grown_frog_mage", 1.0),
        ]])
        .ok_or_else(|| "7.42a flooded large camp roster reward data missing".to_string())?,
        (CampTier::Ancient, CampOrigin::Flooded { .. }) => avg_roster_pool(&[&[
            ("npc_dota_neutral_ancient_frog", 2.0),
            ("npc_dota_neutral_ancient_frog_mage", 1.0),
        ]])
        .ok_or_else(|| "7.42a flooded ancient camp roster reward data missing".to_string())?,
        (CampTier::Ancient, _) | (_, CampOrigin::Ancient) => avg_roster_pool(&[
            &[
                ("npc_dota_neutral_black_dragon", 1.0),
                ("npc_dota_neutral_black_drake", 2.0),
            ],
            &[
                ("npc_dota_neutral_granite_golem", 1.0),
                ("npc_dota_neutral_rock_golem", 2.0),
            ],
            &[
                ("npc_dota_neutral_ice_shaman", 1.0),
                ("npc_dota_neutral_frostbitten_golem", 2.0),
            ],
        ])
        .ok_or_else(|| "7.42a ancient camp roster reward data missing".to_string())?,
    })
}

// ============================================================================
// Source 2 Binary KV3 (v1..v5, Uncompressed / LZ4 / Zstd) & EntityLump Parser
// ============================================================================

/// Valve Source 2 `StringToken` MurmurHash2 (seed `0x31415926`, ASCII case-insensitive).
pub fn murmur2_token(key: &str) -> u32 {
    const SEED: u32 = 0x3141_5926;
    const M: u32 = 0x5BD1_E995;
    const R: u32 = 24;

    if key.is_empty() {
        return 0;
    }
    let bytes = key.as_bytes();
    let len = bytes.len();
    let mut h = SEED ^ (len as u32);
    let mut i = 0usize;

    while i + 4 <= len {
        let mut k = u32::from_le_bytes([
            bytes[i].to_ascii_lowercase(),
            bytes[i + 1].to_ascii_lowercase(),
            bytes[i + 2].to_ascii_lowercase(),
            bytes[i + 3].to_ascii_lowercase(),
        ]);
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h = h.wrapping_mul(M) ^ k;
        i += 4;
    }

    let rem = len - i;
    if rem > 0 {
        let mut tail = 0u32;
        for j in (i..len).rev() {
            tail = (tail << 8) | (bytes[j].to_ascii_lowercase() as u32);
        }
        h = (h ^ tail).wrapping_mul(M);
    }

    h ^= h >> 13;
    h = h.wrapping_mul(M);
    h ^= h >> 15;
    h
}

#[derive(Debug, Clone)]
enum Kv3Val {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    Blob(Vec<u8>),
    Array(Vec<Kv3Val>),
    Object(HashMap<String, Kv3Val>),
}

impl Kv3Val {
    fn as_object(&self) -> Option<&HashMap<String, Kv3Val>> {
        match self {
            Kv3Val::Object(m) => Some(m),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Kv3Val]> {
        match self {
            Kv3Val::Array(a) => Some(a),
            _ => None,
        }
    }

    fn as_blob(&self) -> Option<&[u8]> {
        match self {
            Kv3Val::Blob(b) => Some(b),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Kv3Val::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Kv3Val::Int(v) => Some(*v),
            Kv3Val::UInt(v) => Some(*v as i64),
            Kv3Val::Float(v) => Some(*v as i64),
            Kv3Val::Str(s) => s.trim().parse::<i64>().ok(),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            Kv3Val::Float(v) => Some(*v as f32),
            Kv3Val::Int(v) => Some(*v as f32),
            Kv3Val::UInt(v) => Some(*v as f32),
            Kv3Val::Str(s) => s.trim().parse::<f32>().ok(),
            _ => None,
        }
    }
}

/// Extracts the `DATA` block slice from a compiled Source 2 resource file (`.vents_c`, etc.).
fn find_source2_data_block(raw: &[u8]) -> Result<&[u8], String> {
    if raw.len() < 16 {
        return Err("Source 2 资源文件过短".to_string());
    }
    let blk_off = i32::from_le_bytes(raw[8..12].try_into().unwrap()) as i64;
    let blk_cnt = i32::from_le_bytes(raw[12..16].try_into().unwrap());
    if blk_cnt <= 0 || blk_cnt > 64 {
        return Err(format!("无效 Source 2 block 数量: {blk_cnt}"));
    }
    let table_start = (8i64 + blk_off) as usize;
    for i in 0..(blk_cnt as usize) {
        let bp = table_start + i * 12;
        if bp + 12 > raw.len() {
            break;
        }
        if &raw[bp..bp + 4] == b"DATA" {
            let rel = i32::from_le_bytes(raw[bp + 4..bp + 8].try_into().unwrap()) as i64;
            let sz = u32::from_le_bytes(raw[bp + 8..bp + 12].try_into().unwrap()) as usize;
            let abs = (bp as i64 + 4 + rel) as usize;
            if abs + sz <= raw.len() {
                return Ok(&raw[abs..abs + sz]);
            }
        }
    }
    Err("Source 2 资源缺少 DATA 块".to_string())
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("二进制流读取越界".to_string());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_cstr(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != 0 {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("CString 缺少终止符".to_string());
        }
        let s = String::from_utf8_lossy(&self.data[start..self.pos]).to_string();
        self.pos += 1;
        Ok(s)
    }
}

struct Kv3Lanes<'a> {
    b1: &'a [u8],
    b2: &'a [u8],
    b4: &'a [u8],
    b8: &'a [u8],
}

impl<'a> Kv3Lanes<'a> {
    fn empty() -> Self {
        Self {
            b1: &[],
            b2: &[],
            b4: &[],
            b8: &[],
        }
    }

    fn take1(&mut self) -> Result<u8, String> {
        if self.b1.is_empty() {
            return Err("KV3 b1 lane underflow".to_string());
        }
        let v = self.b1[0];
        self.b1 = &self.b1[1..];
        Ok(v)
    }

    fn take1_slice(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.b1.len() < n {
            return Err("KV3 b1 slice underflow".to_string());
        }
        let s = &self.b1[..n];
        self.b1 = &self.b1[n..];
        Ok(s)
    }

    fn take2(&mut self) -> Result<[u8; 2], String> {
        if self.b2.len() < 2 {
            return Err("KV3 b2 lane underflow".to_string());
        }
        let v: [u8; 2] = self.b2[..2].try_into().unwrap();
        self.b2 = &self.b2[2..];
        Ok(v)
    }

    fn take4(&mut self) -> Result<[u8; 4], String> {
        if self.b4.len() < 4 {
            return Err("KV3 b4 lane underflow".to_string());
        }
        let v: [u8; 4] = self.b4[..4].try_into().unwrap();
        self.b4 = &self.b4[4..];
        Ok(v)
    }

    fn take8(&mut self) -> Result<[u8; 8], String> {
        if self.b8.len() < 8 {
            return Err("KV3 b8 lane underflow".to_string());
        }
        let v: [u8; 8] = self.b8[..8].try_into().unwrap();
        self.b8 = &self.b8[8..];
        Ok(v)
    }
}

fn align_up(off: &mut usize, align: usize) {
    let rem = *off % align;
    if rem != 0 {
        *off += align - rem;
    }
}

fn decompress_zstd_exact(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if src.is_empty() && expected_len == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut cursor = src;
    while !cursor.is_empty() && out.len() < expected_len {
        let mut decoder = ruzstd::StreamingDecoder::new(cursor)
            .map_err(|e| format!("Zstd 解码器初始化失败: {e}"))?;
        let mut chunk = [0u8; 16384];
        loop {
            let n = decoder
                .read(&mut chunk)
                .map_err(|e| format!("Zstd 解压失败: {e}"))?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n]);
        }
        cursor = decoder.into_inner();
    }
    if out.len() != expected_len {
        return Err(format!(
            "Zstd 解压长度不匹配: 期望 {expected_len}, 实际 {}",
            out.len()
        ));
    }
    Ok(out)
}

fn decompress_buffer(
    method: u32,
    compressed: &[u8],
    uncompressed_len: usize,
) -> Result<Vec<u8>, String> {
    match method {
        0 => {
            if compressed.len() < uncompressed_len {
                return Err("KV3 未压缩缓冲长度不足".to_string());
            }
            Ok(compressed[..uncompressed_len].to_vec())
        }
        1 => lz4_flex::block::decompress(compressed, uncompressed_len)
            .map_err(|e| format!("KV3 LZ4 解压失败: {e}")),
        2 => decompress_zstd_exact(compressed, uncompressed_len),
        other => Err(format!("不支持的 KV3 压缩方式: {other}")),
    }
}

fn slice_lanes<'a>(
    buf: &'a [u8],
    start_off: usize,
    c1: usize,
    c2: usize,
    c4: usize,
    c8: usize,
    align_empty8: bool,
) -> Result<(Kv3Lanes<'a>, usize), String> {
    let mut off = start_off;
    let mut lanes = Kv3Lanes::empty();
    if c1 > 0 {
        let end = off + c1;
        if end > buf.len() {
            return Err("KV3 b1 越界".to_string());
        }
        lanes.b1 = &buf[off..end];
        off = end;
    }
    if c2 > 0 {
        align_up(&mut off, 2);
        let end = off + c2 * 2;
        if end > buf.len() {
            return Err("KV3 b2 越界".to_string());
        }
        lanes.b2 = &buf[off..end];
        off = end;
    }
    if c4 > 0 {
        align_up(&mut off, 4);
        let end = off + c4 * 4;
        if end > buf.len() {
            return Err("KV3 b4 越界".to_string());
        }
        lanes.b4 = &buf[off..end];
        off = end;
    }
    if c8 > 0 {
        align_up(&mut off, 8);
        let end = off + c8 * 8;
        if end > buf.len() {
            return Err("KV3 b8 越界".to_string());
        }
        lanes.b8 = &buf[off..end];
        off = end;
    } else if align_empty8 {
        align_up(&mut off, 8);
    }
    Ok((lanes, off))
}

fn read_nul_strings(src: &mut &[u8], count: usize) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let nul = src
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "KV3 字符串表缺少终止符".to_string())?;
        out.push(String::from_utf8_lossy(&src[..nul]).to_string());
        *src = &src[nul + 1..];
    }
    Ok(out)
}

struct Kv3Ctx<'a> {
    version: u32,
    types: &'a [u8],
    obj_lengths: &'a [u8],
    strings: Vec<String>,
    blobs: Vec<Vec<u8>>,
    next_blob: usize,
    main: Kv3Lanes<'a>,
    aux: Kv3Lanes<'a>,
}

impl<'a> Kv3Ctx<'a> {
    fn read_type(&mut self) -> Result<u8, String> {
        if self.types.is_empty() {
            return Err("KV3 types stream underflow".to_string());
        }
        let mut b = self.types[0];
        self.types = &self.types[1..];
        if self.version >= 3 {
            if (b & 0x80) != 0 {
                if self.types.is_empty() {
                    return Err("KV3 flag byte underflow".to_string());
                }
                self.types = &self.types[1..];
            }
            if (b & 0x40) != 0 {
                if self.types.is_empty() {
                    return Err("KV3 extra flag byte underflow".to_string());
                }
                self.types = &self.types[1..];
            }
            b &= 0x3F;
        } else {
            if (b & 0x80) != 0 {
                if self.types.is_empty() {
                    return Err("KV3 legacy flag byte underflow".to_string());
                }
                self.types = &self.types[1..];
            }
            b &= 0x7F;
        }
        Ok(b)
    }

    fn get_string(&self, id: i32) -> String {
        if id >= 0 && (id as usize) < self.strings.len() {
            self.strings[id as usize].clone()
        } else {
            String::new()
        }
    }

    fn read_obj_len(&mut self) -> Result<usize, String> {
        if self.version >= 5 {
            if self.obj_lengths.len() < 4 {
                return Err("KV3 object lengths underflow".to_string());
            }
            let n = i32::from_le_bytes(self.obj_lengths[..4].try_into().unwrap());
            self.obj_lengths = &self.obj_lengths[4..];
            Ok(n.max(0) as usize)
        } else {
            let n = i32::from_le_bytes(self.main.take4()?);
            Ok(n.max(0) as usize)
        }
    }

    fn read_value(&mut self, dtype: u8, use_aux: bool) -> Result<Kv3Val, String> {
        let take1 = |ctx: &mut Self| -> Result<u8, String> {
            if use_aux {
                ctx.aux.take1()
            } else {
                ctx.main.take1()
            }
        };
        let take2 = |ctx: &mut Self| -> Result<[u8; 2], String> {
            if use_aux {
                ctx.aux.take2()
            } else {
                ctx.main.take2()
            }
        };
        let take4 = |ctx: &mut Self| -> Result<[u8; 4], String> {
            if use_aux {
                ctx.aux.take4()
            } else {
                ctx.main.take4()
            }
        };
        let take8 = |ctx: &mut Self| -> Result<[u8; 8], String> {
            if use_aux {
                ctx.aux.take8()
            } else {
                ctx.main.take8()
            }
        };

        match dtype {
            1 => Ok(Kv3Val::Null),
            2 => Ok(Kv3Val::Bool(take1(self)? != 0)),
            3 => Ok(Kv3Val::Int(i64::from_le_bytes(take8(self)?))),
            4 => Ok(Kv3Val::UInt(u64::from_le_bytes(take8(self)?))),
            5 => Ok(Kv3Val::Float(f64::from_le_bytes(take8(self)?))),
            6 => {
                let id = i32::from_le_bytes(self.main.take4()?);
                Ok(Kv3Val::Str(self.get_string(id)))
            }
            7 => {
                if self.version < 2 {
                    let len = i32::from_le_bytes(self.main.take4()?).max(0) as usize;
                    let slice = self.main.take1_slice(len)?;
                    Ok(Kv3Val::Blob(slice.to_vec()))
                } else {
                    if self.next_blob >= self.blobs.len() {
                        return Err("KV3 binary blob index out of bounds".to_string());
                    }
                    let b = std::mem::take(&mut self.blobs[self.next_blob]);
                    self.next_blob += 1;
                    Ok(Kv3Val::Blob(b))
                }
            }
            8 => {
                let len = i32::from_le_bytes(self.main.take4()?).max(0) as usize;
                let mut arr = Vec::with_capacity(len);
                for _ in 0..len {
                    let t = self.read_type()?;
                    arr.push(self.read_value(t, false)?);
                }
                Ok(Kv3Val::Array(arr))
            }
            9 => {
                let len = self.read_obj_len()?;
                let mut obj = HashMap::with_capacity(len);
                for _ in 0..len {
                    let t = self.read_type()?;
                    let name_id = i32::from_le_bytes(self.main.take4()?);
                    let key = self.get_string(name_id);
                    let val = self.read_value(t, false)?;
                    obj.insert(key, val);
                }
                Ok(Kv3Val::Object(obj))
            }
            10 | 24 | 25 => {
                let len = if dtype == 10 {
                    i32::from_le_bytes(self.main.take4()?).max(0) as usize
                } else {
                    self.main.take1()? as usize
                };
                let elem_type = self.read_type()?;
                let elem_aux = dtype == 25 && self.version >= 5;
                // Fast path for byte arrays (common in `m_keyValuesData`!)
                if elem_type == 23 {
                    let bytes = if elem_aux {
                        self.aux.take1_slice(len)?
                    } else {
                        self.main.take1_slice(len)?
                    };
                    return Ok(Kv3Val::Blob(bytes.to_vec()));
                }
                let mut arr = Vec::with_capacity(len);
                for _ in 0..len {
                    arr.push(self.read_value(elem_type, elem_aux)?);
                }
                Ok(Kv3Val::Array(arr))
            }
            11 => Ok(Kv3Val::Int(i32::from_le_bytes(take4(self)?) as i64)),
            12 => Ok(Kv3Val::UInt(u32::from_le_bytes(take4(self)?) as u64)),
            13 => Ok(Kv3Val::Bool(true)),
            14 => Ok(Kv3Val::Bool(false)),
            15 => Ok(Kv3Val::Int(0)),
            16 => Ok(Kv3Val::Int(1)),
            17 => Ok(Kv3Val::Float(0.0)),
            18 => Ok(Kv3Val::Float(1.0)),
            19 => Ok(Kv3Val::Float(f32::from_le_bytes(take4(self)?) as f64)),
            20 => Ok(Kv3Val::Int(i16::from_le_bytes(take2(self)?) as i64)),
            21 => Ok(Kv3Val::UInt(u16::from_le_bytes(take2(self)?) as u64)),
            22 => Ok(Kv3Val::Int((take1(self)? as i8) as i64)),
            23 => Ok(Kv3Val::UInt(take1(self)? as u64)),
            26 => Ok(Kv3Val::UInt(0)),
            27 => Ok(Kv3Val::UInt(1)),
            other => Err(format!("未知 KV3 节点类型: {other}")),
        }
    }
}

/// Decodes a Source 2 binary KV3 block (versions 2..=5, Uncompressed/LZ4/Zstd).
fn parse_binary_kv3(block: &[u8]) -> Result<Kv3Val, String> {
    let mut r = ByteReader::new(block);
    let magic = r.read_u32()?;
    let version = magic & 0xFF;
    let sig = magic & 0xFFFF_FF00;
    if sig != 0x4B56_3300 || !(2..=5).contains(&version) {
        return Err(format!("不支持的 KV3 头: 0x{magic:08X}"));
    }
    let _format_guid = r.read_bytes(16)?;
    let comp_method = r.read_u32()?;
    let comp_dict_id = r.read_u16()?;
    if comp_dict_id != 0 {
        return Err(format!("不支持的 KV3 压缩字典 ID: {comp_dict_id}"));
    }
    let _comp_frame_size = r.read_u16()?;
    let count_b1 = r.read_i32()?.max(0) as usize;
    let count_b4 = r.read_i32()?.max(0) as usize;
    let count_b8 = r.read_i32()?.max(0) as usize;
    let count_types = r.read_i32()?.max(0) as usize;
    let _count_obj_u16 = r.read_u16()?;
    let _count_arr_u16 = r.read_u16()?;
    let size_uncomp_total = r.read_i32()?.max(0) as usize;
    let size_comp_total = r.read_i32()?.max(0) as usize;
    let count_blocks = r.read_i32()?.max(0) as usize;
    let size_binary_blobs = r.read_i32()?.max(0) as usize;

    let (count_b2, _size_blk_comp_sizes) = if version >= 4 {
        (r.read_i32()?.max(0) as usize, r.read_i32()?.max(0) as usize)
    } else {
        (0, 0)
    };

    let (
        size_uncomp_b1,
        size_comp_b1,
        size_uncomp_b2,
        size_comp_b2,
        c1_b2,
        c2_b2,
        c4_b2,
        c8_b2,
        count_obj_b2,
    ) = if version >= 5 {
        let su1 = r.read_i32()?.max(0) as usize;
        let sc1 = r.read_i32()?.max(0) as usize;
        let su2 = r.read_i32()?.max(0) as usize;
        let sc2 = r.read_i32()?.max(0) as usize;
        let b2c1 = r.read_i32()?.max(0) as usize;
        let b2c2 = r.read_i32()?.max(0) as usize;
        let b2c4 = r.read_i32()?.max(0) as usize;
        let b2c8 = r.read_i32()?.max(0) as usize;
        let _nodes = r.read_i32()?;
        let objs = r.read_i32()?.max(0) as usize;
        let _arrs = r.read_i32()?;
        let _arr_elems = r.read_i32()?;
        (su1, sc1, su2, sc2, b2c1, b2c2, b2c4, b2c8, objs)
    } else {
        (size_uncomp_total, size_comp_total, 0, 0, 0, 0, 0, 0, 0)
    };

    let decomp_b1_len = if version < 5 && comp_method == 2 {
        size_uncomp_b1 + size_binary_blobs
    } else {
        size_uncomp_b1
    };
    let comp_b1_slice = if comp_method == 0 {
        r.read_bytes(decomp_b1_len)?
    } else {
        r.read_bytes(size_comp_b1)?
    };
    let buf1 = decompress_buffer(comp_method, comp_b1_slice, decomp_b1_len)?;

    let buf2 = if version >= 5 {
        let comp_b2_slice = if comp_method == 0 {
            r.read_bytes(size_uncomp_b2)?
        } else {
            r.read_bytes(size_comp_b2)?
        };
        decompress_buffer(comp_method, comp_b2_slice, size_uncomp_b2)?
    } else {
        Vec::new()
    };

    // Parse Buffer 1 lanes + string table
    let (mut b1_lanes, mut b1_off) = slice_lanes(
        &buf1[..size_uncomp_b1],
        0,
        count_b1,
        count_b2,
        count_b4,
        count_b8,
        version < 5,
    )?;
    let count_strings = i32::from_le_bytes(b1_lanes.take4()?).max(0) as usize;

    let (strings, main_lanes, aux_lanes, types, obj_lengths, blob_meta_slice) = if version >= 5 {
        let strings = read_nul_strings(&mut b1_lanes.b1, count_strings)?;
        let obj_bytes_end = count_obj_b2 * 4;
        if obj_bytes_end > buf2.len() {
            return Err("KV3 v5 object lengths 越界".to_string());
        }
        let obj_lengths = &buf2[..obj_bytes_end];
        let (b2_lanes, mut off2) =
            slice_lanes(&buf2, obj_bytes_end, c1_b2, c2_b2, c4_b2, c8_b2, false)?;
        if off2 + count_types > buf2.len() {
            return Err("KV3 v5 types 越界".to_string());
        }
        let types = &buf2[off2..off2 + count_types];
        off2 += count_types;
        (
            strings,
            b2_lanes,
            b1_lanes,
            types,
            obj_lengths,
            &buf2[off2..],
        )
    } else {
        let mut str_slice = &buf1[b1_off..size_uncomp_b1];
        let before = str_slice.len();
        let strings = read_nul_strings(&mut str_slice, count_strings)?;
        let consumed_str = before - str_slice.len();
        b1_off += consumed_str;
        let types_len = count_types.saturating_sub(consumed_str);
        if b1_off + types_len > size_uncomp_b1 {
            return Err("KV3 v2..4 types 越界".to_string());
        }
        let types = &buf1[b1_off..b1_off + types_len];
        b1_off += types_len;
        (
            strings,
            b1_lanes,
            Kv3Lanes::empty(),
            types,
            &[][..],
            &buf1[b1_off..size_uncomp_b1],
        )
    };

    // Parse binary blobs if count_blocks > 0
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    if count_blocks > 0 {
        let lengths_end = count_blocks * 4;
        if blob_meta_slice.len() < lengths_end + 4 {
            return Err("KV3 blob 长度表越界".to_string());
        }
        let mut blob_lens = Vec::with_capacity(count_blocks);
        for i in 0..count_blocks {
            let l = i32::from_le_bytes(blob_meta_slice[i * 4..i * 4 + 4].try_into().unwrap()).max(0)
                as usize;
            blob_lens.push(l);
        }
        let trailer = u32::from_le_bytes(
            blob_meta_slice[lengths_end..lengths_end + 4]
                .try_into()
                .unwrap(),
        );
        if trailer != 0xFFEE_DD00 {
            return Err(format!("KV3 blob trailer 无效: 0x{trailer:08X}"));
        }
        let mut comp_sizes = &blob_meta_slice[lengths_end + 4..];

        match comp_method {
            0 => {
                for l in blob_lens {
                    blobs.push(r.read_bytes(l)?.to_vec());
                }
            }
            1 => {
                // Chained LZ4 blob frames: maintain rolling 64 KiB dictionary across frames.
                let mut history = Vec::<u8>::with_capacity(65536);
                for l in blob_lens {
                    let mut blob = Vec::with_capacity(l);
                    while blob.len() < l {
                        if comp_sizes.len() < 2 {
                            return Err("KV3 LZ4 blob compressed size underflow".to_string());
                        }
                        let csz = u16::from_le_bytes([comp_sizes[0], comp_sizes[1]]) as usize;
                        comp_sizes = &comp_sizes[2..];
                        let frame_in = r.read_bytes(csz)?;
                        let remain = l - blob.len();
                        let frame_max = remain.min(16384);
                        let dict_slice = if history.len() > 65536 {
                            &history[history.len() - 65536..]
                        } else {
                            &history[..]
                        };
                        let decoded =
                            lz4_flex::block::decompress_with_dict(frame_in, frame_max, dict_slice)
                                .map_err(|e| format!("KV3 LZ4 blob 解压失败: {e}"))?;
                        blob.extend_from_slice(&decoded);
                        history.extend_from_slice(&decoded);
                        if history.len() > 131072 {
                            let trim = history.len() - 65536;
                            history.drain(..trim);
                        }
                    }
                    blobs.push(blob);
                }
            }
            2 => {
                if version >= 5 {
                    let comp_blob_len = size_comp_total
                        .saturating_sub(size_comp_b1)
                        .saturating_sub(size_comp_b2);
                    let comp_slice = r.read_bytes(comp_blob_len)?;
                    let all_blobs = decompress_zstd_exact(comp_slice, size_binary_blobs)?;
                    let mut off = 0usize;
                    for l in blob_lens {
                        if off + l > all_blobs.len() {
                            return Err("KV3 Zstd blob 切片越界".to_string());
                        }
                        blobs.push(all_blobs[off..off + l].to_vec());
                        off += l;
                    }
                } else {
                    let mut off = size_uncomp_b1;
                    for l in blob_lens {
                        if off + l > buf1.len() {
                            return Err("KV3 v2..4 Zstd blob 切片越界".to_string());
                        }
                        blobs.push(buf1[off..off + l].to_vec());
                        off += l;
                    }
                }
            }
            _ => return Err(format!("不支持的 blob 压缩方式: {comp_method}")),
        }
    }

    let mut ctx = Kv3Ctx {
        version,
        types,
        obj_lengths,
        strings,
        blobs,
        next_blob: 0,
        main: main_lanes,
        aux: aux_lanes,
    };
    let root_type = ctx.read_type()?;
    ctx.read_value(root_type, false)
}

#[derive(Debug, Clone)]
enum EntityPropVal {
    Str(String),
    Vec3([f32; 3]),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl EntityPropVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            EntityPropVal::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_vec3(&self) -> Option<[f32; 3]> {
        match self {
            EntityPropVal::Vec3(v) => Some(*v),
            EntityPropVal::Str(s) => parse_vec3_str(s),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            EntityPropVal::Int(v) => Some(*v),
            EntityPropVal::Float(v) => Some(*v as i64),
            EntityPropVal::Bool(b) => Some(if *b { 1 } else { 0 }),
            EntityPropVal::Str(s) => s.trim().parse::<i64>().ok(),
            _ => None,
        }
    }
}

fn parse_vec3_str(s: &str) -> Option<[f32; 3]> {
    let mut it = s.split_whitespace();
    let x = it.next()?.parse::<f32>().ok()?;
    let y = it.next()?.parse::<f32>().ok()?;
    let z = it.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    Some([x, y, z])
}

#[derive(Debug, Clone, Default)]
struct ParsedEntity {
    props: HashMap<u32, EntityPropVal>,
}

impl ParsedEntity {
    fn get_str(&self, key: &str) -> Option<&str> {
        self.props.get(&murmur2_token(key))?.as_str()
    }

    fn get_vec3(&self, key: &str) -> Option<[f32; 3]> {
        self.props.get(&murmur2_token(key))?.as_vec3()
    }

    fn get_i64(&self, key: &str) -> Option<i64> {
        self.props.get(&murmur2_token(key))?.as_i64()
    }
}

fn parse_binary_entity_props(bytes: &[u8]) -> Result<ParsedEntity, String> {
    let mut r = ByteReader::new(bytes);
    let ver = r.read_u32()?;
    if ver != 1 {
        return Err(format!("不支持的 EntityLump 实体版本: {ver}"));
    }
    let kv_count = r.read_u32()?;
    let attr_count = r.read_u32()?;
    let mut ent = ParsedEntity::default();

    let read_typed = |r: &mut ByteReader<'_>| -> Result<EntityPropVal, String> {
        let ftype = r.read_u32()?;
        match ftype {
            0x01 => Ok(EntityPropVal::Float(r.read_f32()? as f64)),
            0x03 | 0x27 => Ok(EntityPropVal::Vec3([
                r.read_f32()?,
                r.read_f32()?,
                r.read_f32()?,
            ])),
            0x05 => Ok(EntityPropVal::Int(r.read_i32()? as i64)),
            0x06 => Ok(EntityPropVal::Bool(r.read_u8()? != 0)),
            0x09 => {
                let _rgba = r.read_bytes(4)?;
                Ok(EntityPropVal::Int(0))
            }
            0x1A => Ok(EntityPropVal::Int(r.read_i64()?)),
            0x1E => Ok(EntityPropVal::Str(r.read_cstr()?)),
            0x21 => Ok(EntityPropVal::Int(r.read_u64()? as i64)),
            0x22 => Ok(EntityPropVal::Float(r.read_f64()?)),
            0x25 => Ok(EntityPropVal::Int(r.read_u32()? as i64)),
            other => Err(format!("未知 EntityFieldType: 0x{other:X}")),
        }
    };

    for _ in 0..kv_count {
        let hash = r.read_u32()?;
        let val = read_typed(&mut r)?;
        ent.props.insert(hash, val);
    }
    for _ in 0..attr_count {
        let _hash = r.read_u32()?;
        let _name = r.read_cstr()?;
        let _val = read_typed(&mut r)?;
    }
    Ok(ent)
}

fn parse_kv3_entity_props(kv: &HashMap<String, Kv3Val>) -> ParsedEntity {
    let mut ent = ParsedEntity::default();
    if let Some(vals) = kv.get("values").and_then(|v| v.as_object()) {
        for (k, v) in vals {
            let prop = match v {
                Kv3Val::Str(s) => EntityPropVal::Str(s.clone()),
                Kv3Val::Bool(b) => EntityPropVal::Bool(*b),
                Kv3Val::Int(n) => EntityPropVal::Int(*n),
                Kv3Val::UInt(n) => EntityPropVal::Int(*n as i64),
                Kv3Val::Float(f) => EntityPropVal::Float(*f),
                Kv3Val::Array(arr) if arr.len() == 3 => {
                    if let (Some(x), Some(y), Some(z)) =
                        (arr[0].as_f32(), arr[1].as_f32(), arr[2].as_f32())
                    {
                        EntityPropVal::Vec3([x, y, z])
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            ent.props.insert(murmur2_token(k), prop);
        }
    }
    ent
}

fn parse_vents_entities(vents_bytes: &[u8]) -> Result<Vec<ParsedEntity>, String> {
    let data_block = find_source2_data_block(vents_bytes)?;
    let root = parse_binary_kv3(data_block)?;
    let root_obj = root
        .as_object()
        .ok_or_else(|| "vents_c 根节点不是对象".to_string())?;
    let arr = root_obj
        .get("m_entityKeyValues")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "vents_c 缺少 m_entityKeyValues".to_string())?;

    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if let Some(kv3_data) = obj.get("keyValues3Data").and_then(|v| v.as_object()) {
            let ent = parse_kv3_entity_props(kv3_data);
            if ent.get_str("classname").is_some() {
                out.push(ent);
            }
        } else if let Some(blob) = obj.get("m_keyValuesData").and_then(|v| v.as_blob()) {
            if let Ok(ent) = parse_binary_entity_props(blob) {
                if ent.get_str("classname").is_some() {
                    out.push(ent);
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 7.42a Entity Extraction & 18-Zone Topological Graph Builder
// ============================================================================

fn extract_map_geometry_742a(
    dota_dir: &Path,
    map_vpk_len: u64,
    map_vpk_mtime: u64,
) -> Result<MapGeometry742a, String> {
    let pak = VpkArchive::open(&dota_dir.join("pak01_dir.vpk"))?;
    let overview_txt = pak.read_text("txt", "resource/overviews", "dota")?;
    let overview = parse_overview_txt(&overview_txt)?;

    let npc_units_txt = pak
        .read_text("txt", "scripts/npc", "npc_units")
        .map_err(|e| format!("读取 7.42a scripts/npc/npc_units.txt 失败: {e}"))?;
    let unit_bounties = parse_neutral_bounties_from_npc_units(&npc_units_txt);
    if unit_bounties.is_empty() {
        return Err("7.42a npc_units.txt 未解析出中立单位奖励数据，拒绝使用估算值".to_string());
    }
    let hero_move_speeds = extract_742a_hero_move_speeds_from_vpk(&pak);

    let map_vpk = VpkArchive::open(&dota_dir.join("maps").join("dota.vpk"))?;
    let mut all_entities = Vec::new();
    for ent_name in [
        "default_ents",
        "world_layer_radiant_base",
        "world_layer_dire_base",
    ] {
        if let Some(entry) = map_vpk.find_entry("vents_c", "maps/dota/entities", ent_name) {
            let raw = map_vpk.read_entry_bytes(entry)?;
            let mut parsed = parse_vents_entities(&raw)?;
            all_entities.append(&mut parsed);
        }
    }
    if all_entities.is_empty() {
        return Err("未从 maps/dota.vpk 解析出任何地图实体".to_string());
    }

    let mut towers: Vec<TowerAnchor> = Vec::new();
    let mut camps: Vec<NeutralCampAnchor> = Vec::new();
    let mut objectives: Vec<ObjectiveAnchor> = Vec::new();
    let mut path_corners: HashMap<String, ([f32; 2], Option<String>)> = HashMap::new();
    let mut radiant_fountain: Option<[f32; 2]> = None;
    let mut dire_fountain: Option<[f32; 2]> = None;

    for ent in &all_entities {
        let Some(cls) = ent.get_str("classname") else {
            continue;
        };
        let Some(origin) = ent.get_vec3("origin") else {
            continue;
        };
        let wx = origin[0];
        let wy = origin[1];
        let tname = ent
            .get_str("targetname")
            .unwrap_or("")
            .trim_start_matches("[PR#]")
            .to_string();
        let uv = overview.world_to_uv(wx, wy);

        if cls == "npc_dota_tower" {
            let lower = tname.to_ascii_lowercase();
            let team_num = ent.get_i64("teamnumber").unwrap_or(0);
            let side = if lower.contains("goodguys") || team_num == 2 {
                Side::Radiant
            } else {
                Side::Dire
            };
            let tier = if lower.contains("tower1") {
                1
            } else if lower.contains("tower2") {
                2
            } else if lower.contains("tower3") {
                3
            } else if lower.contains("tower4") {
                4
            } else {
                continue;
            };
            let lane = if lower.contains("_top") {
                0
            } else if lower.contains("_mid") {
                1
            } else if lower.contains("_bot") {
                2
            } else {
                3
            };
            towers.push(TowerAnchor {
                entity_name: tname,
                side,
                lane,
                tier,
                world_x: wx,
                world_y: wy,
                uv,
                zone_id: TacticalZoneId::MidRiver, // assigned once anchor centroids are built
            });
        } else if cls == "npc_dota_neutral_spawner" {
            let ntype = ent.get_i64("NeutralType").unwrap_or(1);
            let base_tier = match ntype {
                0 => CampTier::Small,
                1 => CampTier::Medium,
                2 => CampTier::Large,
                _ => CampTier::Ancient,
            };
            let vol_raw = ent
                .get_str("VolumeName")
                .unwrap_or("")
                .trim_start_matches("[PR#]")
                .to_string();
            let camp_label = if !tname.is_empty() {
                tname.clone()
            } else {
                vol_raw.clone()
            };
            let lower = camp_label.to_ascii_lowercase();
            let vol = vol_raw.to_ascii_lowercase();
            let is_flooded = lower.contains("flood")
                || vol.contains("flood")
                || lower.contains("river")
                || lower.contains("amphib")
                || ent.get_i64("Flooded").unwrap_or(0) > 0
                || ent.get_i64("IsFlooded").unwrap_or(0) > 0;
            let is_radiant_side = lower.contains("good")
                || lower.contains("radiant")
                || (wx + wy < 0.0 && !lower.contains("evil") && !lower.contains("dire"));

            let camp_origin = if is_flooded {
                // 7.41+/7.42a flooded camps evolve over time with camp-specific caps:
                // bounty-adjacent flooded camps can reach Ancient; others cap at Large.
                let max_tier = if base_tier == CampTier::Ancient
                    || lower.contains("bounty")
                    || lower.contains("ancient")
                {
                    CampTier::Ancient
                } else {
                    CampTier::Large
                };
                CampOrigin::Flooded { max_tier }
            } else if base_tier == CampTier::Ancient {
                CampOrigin::Ancient
            } else if is_radiant_side {
                CampOrigin::RadiantHome
            } else {
                CampOrigin::DireHome
            };
            let (base_expected_gold, base_expected_xp, avg_creep_count) =
                estimate_742a_camp_base_bounty(base_tier, camp_origin, &unit_bounties)?;
            let pull_type = ent.get_i64("PullType").unwrap_or(1);
            let pull_second = match (base_tier, pull_type) {
                (CampTier::Ancient, _) => 53,
                (_, 3 | 5) => 53,
                (_, 0) => 55,
                _ => 54,
            };
            camps.push(NeutralCampAnchor {
                entity_name: camp_label,
                world_x: wx,
                world_y: wy,
                uv,
                base_tier,
                origin: camp_origin,
                zone_id: TacticalZoneId::MidRiver,
                base_expected_gold,
                base_expected_xp,
                avg_creep_count,
                pull_second,
            });
        } else if cls == "path_corner" && !tname.is_empty() {
            let next = ent
                .get_str("target")
                .map(|s| s.trim_start_matches("[PR#]").to_string())
                .filter(|s| !s.is_empty());
            path_corners.insert(tname, ([wx, wy], next));
        } else if cls == "ent_dota_fountain" {
            let team_num = ent.get_i64("teamnumber").unwrap_or(0);
            if team_num == 2 || tname.to_ascii_lowercase().contains("good") {
                radiant_fountain = Some([wx, wy]);
            } else {
                dire_fountain = Some([wx, wy]);
            }
        } else {
            let kind = match cls {
                "npc_dota_unit_twin_gate" | "dota_unit_twin_gate" => Some("twin_gate"),
                "npc_dota_lotus_pool" | "dota_lotus_pool" => Some("lotus_pool"),
                "npc_dota_xp_fountain" | "dota_xp_fountain" => Some("wisdom_shrine"),
                "npc_dota_roshan_spawner" | "dota_roshan_spawner" => Some("roshan_pit"),
                "npc_dota_miniboss_spawner" | "dota_miniboss_spawner" => Some("tormentor"),
                "dota_item_rune_spawner_powerup" => Some("power_rune"),
                "dota_item_rune_spawner_bounty" => Some("bounty_rune"),
                "npc_dota_watch_tower" => Some("outpost"),
                _ => {
                    let tl = tname.to_ascii_lowercase();
                    if tl.contains("roshan_location") || tl.contains("roshan_spawner") {
                        Some("roshan_pit")
                    } else if tl.contains("tormentor_spawn") || tl.contains("miniboss_spawn") {
                        Some("tormentor")
                    } else {
                        None
                    }
                }
            };
            if let Some(k) = kind {
                objectives.push(ObjectiveAnchor {
                    kind: k.to_string(),
                    entity_name: tname,
                    world_x: wx,
                    world_y: wy,
                    uv,
                    zone_id: TacticalZoneId::MidRiver,
                });
            }
        }
    }

    // Refine flooded camp classification spatially for any camp sitting directly inside the
    // river/stream corridor or adjacent to bounty runes when entity names omit "flood".
    let bounty_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "bounty_rune")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    for camp in &mut camps {
        let on_river_diag = (camp.world_x + camp.world_y).abs() < 1500.0
            && camp.world_x.abs() < 5200.0
            && camp.world_y.abs() < 5200.0;
        let near_bounty = bounty_pts.iter().any(|b| {
            let dx = camp.world_x - b[0];
            let dy = camp.world_y - b[1];
            dx * dx + dy * dy < 1400.0 * 1400.0
        });
        if on_river_diag && !matches!(camp.origin, CampOrigin::Flooded { .. }) {
            let cap = if near_bounty {
                CampTier::Ancient
            } else {
                CampTier::Large
            };
            camp.origin = CampOrigin::Flooded { max_tier: cap };
            let (g, x, cnt) =
                estimate_742a_camp_base_bounty(camp.base_tier, camp.origin, &unit_bounties)?;
            camp.base_expected_gold = g;
            camp.base_expected_xp = x;
            camp.avg_creep_count = cnt;
        }
    }

    let lane_splines = build_lane_splines(&path_corners)?;
    let mut zones = build_29_zones_from_742a_anchors(
        &overview,
        &towers,
        &camps,
        &objectives,
        &lane_splines,
        radiant_fountain,
        dire_fountain,
    )?;

    // Bind every tower, camp, and objective to its nearest derived 7.42a zone.
    for t in &mut towers {
        t.zone_id = nearest_zone_id(&zones, t.world_x, t.world_y);
        zones[t.zone_id.index()]
            .tower_names
            .push(t.entity_name.clone());
    }
    for (idx, c) in camps.iter_mut().enumerate() {
        c.zone_id = nearest_zone_id(&zones, c.world_x, c.world_y);
        zones[c.zone_id.index()].camp_indices.push(idx);
    }
    for o in &mut objectives {
        o.zone_id = nearest_zone_id(&zones, o.world_x, o.world_y);
    }

    let grid_nav = build_grid_nav_742a(
        &map_vpk,
        &camps,
        &objectives,
        &towers,
        &lane_splines,
        &zones,
    )?;

    Ok(MapGeometry742a {
        patch: TARGET_DOTA_PATCH.to_string(),
        schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
        source_map_vpk_len: map_vpk_len,
        source_map_vpk_mtime: map_vpk_mtime,
        overview,
        towers,
        camps,
        objectives,
        lane_splines,
        zones,
        hero_move_speeds,
        grid_nav: Some(grid_nav),
    })
}

// ============================================================================
// Native 7.42a GridNav (`maps/dota.gnv`) + TreeMap (`maps/dota.trm`) Extractor
// ============================================================================
// Binary schema verified directly against ValveResourceFormat (`GridNavFile.cs`,
// magic `0xFADEBEAD`) and local 7.42a `maps/dota.vpk`.

const DOTA_GNV_MAGIC: u32 = 0xFADE_BEAD;
const GNV_FLAG_TRAVERSABLE: u8 = 0x01;
const GNV_FLAG_BLOCKED: u8 = 0x02;
const GNV_FLAG_HERO_BLOCKING: u8 = 0x04;

#[derive(Debug, Clone)]
struct RawGridNavFile {
    edge_size: f32,
    offset_x: f32,
    offset_y: f32,
    width: usize,
    height: usize,
    min_x: i32,
    min_y: i32,
    flags: Vec<u8>,
}

fn parse_dota_gnv(raw: &[u8]) -> Result<RawGridNavFile, String> {
    if raw.len() < 32 {
        return Err("maps/dota.gnv 文件过短".to_string());
    }
    let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    if magic != DOTA_GNV_MAGIC {
        return Err(format!(
            "maps/dota.gnv magic 无效: 期望 0x{:08X}, 实际 0x{:08X}",
            DOTA_GNV_MAGIC, magic
        ));
    }
    let edge_size = f32::from_le_bytes(raw[4..8].try_into().unwrap());
    let offset_x = f32::from_le_bytes(raw[8..12].try_into().unwrap());
    let offset_y = f32::from_le_bytes(raw[12..16].try_into().unwrap());
    let width = i32::from_le_bytes(raw[16..20].try_into().unwrap());
    let height = i32::from_le_bytes(raw[20..24].try_into().unwrap());
    let min_x = i32::from_le_bytes(raw[24..28].try_into().unwrap());
    let min_y = i32::from_le_bytes(raw[28..32].try_into().unwrap());

    if edge_size <= 0.0 || width <= 0 || height <= 0 || width > 2048 || height > 2048 {
        return Err(format!(
            "maps/dota.gnv 网格参数异常: edge={edge_size}, dim={width}x{height}"
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let expected = 32usize.saturating_add(w.saturating_mul(h));
    if raw.len() < expected {
        return Err(format!(
            "maps/dota.gnv 数据截断: 期望至少 {expected} 字节, 实际 {}",
            raw.len()
        ));
    }
    Ok(RawGridNavFile {
        edge_size,
        offset_x,
        offset_y,
        width: w,
        height: h,
        min_x,
        min_y,
        flags: raw[32..32 + w * h].to_vec(),
    })
}

/// Parses Valve Source 2 `maps/dota.trm` (`trmp` v1) static tree coordinate table.
fn parse_dota_trm(raw: &[u8]) -> Result<Vec<[i32; 2]>, String> {
    if raw.len() < 20 || &raw[0..4] != b"trmp" {
        return Err("maps/dota.trm 文件头无效".to_string());
    }
    let header_size = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let layer_count = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let tree_count = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
    if header_size < 20 || header_size > raw.len() || layer_count > 64 || tree_count > 50_000 {
        return Err(format!(
            "maps/dota.trm 头部参数异常: hdr={header_size}, layers={layer_count}, trees={tree_count}"
        ));
    }
    let mut pos = header_size;
    for _ in 0..layer_count {
        let Some(rel_nul) = raw[pos..].iter().position(|&b| b == 0) else {
            return Err("maps/dota.trm 图层名称缺少终止符".to_string());
        };
        pos += rel_nul + 1;
    }
    let needed = pos.saturating_add(tree_count.saturating_mul(12));
    if raw.len() < needed {
        return Err(format!(
            "maps/dota.trm 树木记录截断: 需要 {needed} 字节, 实际 {}",
            raw.len()
        ));
    }
    let mut trees = Vec::with_capacity(tree_count);
    for i in 0..tree_count {
        let off = pos + i * 12;
        let tx = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let ty = i32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
        trees.push([tx, ty]);
    }
    Ok(trees)
}

fn build_grid_nav_742a(
    map_vpk: &VpkArchive,
    camps: &[NeutralCampAnchor],
    objectives: &[ObjectiveAnchor],
    towers: &[TowerAnchor],
    lane_splines: &[Vec<[f32; 2]>; 3],
    zones: &[TacticalZone],
) -> Result<GridNavData742a, String> {
    let gnv_entry = map_vpk
        .find_entry("gnv", "maps", "dota")
        .ok_or_else(|| "maps/dota.vpk 中缺少 maps/dota.gnv".to_string())?;
    let gnv_raw = map_vpk.read_entry_bytes(gnv_entry)?;
    let gnv = parse_dota_gnv(&gnv_raw)?;

    let trees = match map_vpk.find_entry("trm", "maps", "dota") {
        Some(trm_entry) => {
            let trm_raw = map_vpk.read_entry_bytes(trm_entry)?;
            parse_dota_trm(&trm_raw).unwrap_or_default()
        }
        None => Vec::new(),
    };

    build_grid_nav_from_parsed(&gnv, &trees, camps, objectives, towers, lane_splines, zones)
}

fn build_grid_nav_from_parsed(
    gnv: &RawGridNavFile,
    trees: &[[i32; 2]],
    camps: &[NeutralCampAnchor],
    objectives: &[ObjectiveAnchor],
    towers: &[TowerAnchor],
    lane_splines: &[Vec<[f32; 2]>; 3],
    zones: &[TacticalZone],
) -> Result<GridNavData742a, String> {
    let w = gnv.width;
    let h = gnv.height;
    let total = w * h;
    let edge = gnv.edge_size;
    let ox = gnv.offset_x;
    let oy = gnv.offset_y;
    let mx = gnv.min_x;
    let my = gnv.min_y;

    let mut cells = vec![GRIDNAV_CELL_HARD_BLOCKED; total];
    for (cell, &f) in cells.iter_mut().zip(gnv.flags.iter()) {
        if (f & GNV_FLAG_TRAVERSABLE) != 0 && (f & (GNV_FLAG_BLOCKED | GNV_FLAG_HERO_BLOCKING)) == 0
        {
            *cell = GRIDNAV_CELL_WALKABLE;
        } else if (f & (GNV_FLAG_BLOCKED | GNV_FLAG_HERO_BLOCKING)) != 0 {
            *cell = GRIDNAV_CELL_HARD_BLOCKED;
        } else {
            *cell = GRIDNAV_CELL_CLIFF;
        }
    }

    // Overlay 7.42a static tree collision footprints (128x128 = 2x2 cells centered at tree origin)
    for &[tx, ty] in trees {
        let txf = tx as f32;
        let tyf = ty as f32;
        let gx_f = (txf - ox) / edge - mx as f32;
        let gy_f = (tyf - oy) / edge - my as f32;
        let x0 = (gx_f.floor() as isize).clamp(0, (w - 1) as isize) as usize;
        let x1 = (gx_f.ceil() as isize).clamp(0, (w - 1) as isize) as usize;
        let y0 = (gy_f.floor() as isize).clamp(0, (h - 1) as isize) as usize;
        let y1 = (gy_f.ceil() as isize).clamp(0, (h - 1) as isize) as usize;
        for gy in y0..=y1 {
            let wy = (gy as i32 + my) as f32 * edge + oy;
            if (wy - tyf).abs() > edge * 0.65 {
                continue;
            }
            for gx in x0..=x1 {
                let wx = (gx as i32 + mx) as f32 * edge + ox;
                if (wx - txf).abs() <= edge * 0.65 {
                    let idx = gy * w + gx;
                    if cells[idx] == GRIDNAV_CELL_WALKABLE {
                        cells[idx] = GRIDNAV_CELL_TREE;
                    }
                }
            }
        }
    }

    let cell_to_world = |gx: usize, gy: usize| -> [f32; 2] {
        [
            (gx as i32 + mx) as f32 * edge + ox,
            (gy as i32 + my) as f32 * edge + oy,
        ]
    };

    let snap_walkable = |wx: f32, wy: f32| -> Option<(usize, usize)> {
        let gx0 = ((wx - ox) / edge).round() as i32 - mx;
        let gy0 = ((wy - oy) / edge).round() as i32 - my;
        let mut best: Option<(i32, usize, usize)> = None;
        for r in 0..=8i32 {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs() != r && dy.abs() != r {
                        continue;
                    }
                    let gx = gx0 + dx;
                    let gy = gy0 + dy;
                    if gx >= 0 && gy >= 0 && (gx as usize) < w && (gy as usize) < h {
                        let idx = (gy as usize) * w + (gx as usize);
                        if cells[idx] == GRIDNAV_CELL_WALKABLE {
                            let d2 = dx * dx + dy * dy;
                            if best.map(|b| d2 < b.0).unwrap_or(true) {
                                best = Some((d2, gx as usize, gy as usize));
                            }
                        }
                    }
                }
            }
            if let Some((_, bx, by)) = best {
                return Some((bx, by));
            }
        }
        None
    };

    let mut anchors_world: Vec<[f32; 2]> = Vec::with_capacity(140);
    let mut anchor_cells: Vec<usize> = Vec::with_capacity(140);
    let mut push_anchor = |pt: [f32; 2], min_sep: f32| {
        if anchors_world.len() >= 160 {
            return;
        }
        let Some((gx, gy)) = snap_walkable(pt[0], pt[1]) else {
            return;
        };
        let snapped = cell_to_world(gx, gy);
        if min_sep > 0.0
            && anchors_world.iter().any(|a| {
                let dx = a[0] - snapped[0];
                let dy = a[1] - snapped[1];
                dx * dx + dy * dy < min_sep * min_sep
            })
        {
            return;
        }
        let cidx = gy * w + gx;
        if anchor_cells.contains(&cidx) {
            return;
        }
        anchors_world.push(snapped);
        anchor_cells.push(cidx);
    };

    // 1. Every neutral camp (never deduped away so camp queries hit an exact anchor)
    for c in camps {
        push_anchor([c.world_x, c.world_y], 0.0);
    }
    // 2. Every tactical objective (Twin Gates, Runes, Lotus, Wisdom, Outposts, Roshan, Tormentor)
    for o in objectives {
        push_anchor([o.world_x, o.world_y], 140.0);
    }
    // 3. Towers
    for t in towers {
        push_anchor([t.world_x, t.world_y], 220.0);
    }
    // 4. Evenly spaced samples along all 3 lane creep splines (~1250u step)
    for spline in lane_splines {
        let mut carry = 0.0f32;
        for seg in spline.windows(2) {
            let dx = seg[1][0] - seg[0][0];
            let dy = seg[1][1] - seg[0][1];
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1.0 {
                continue;
            }
            let mut s = carry;
            while s <= len {
                let t = s / len;
                push_anchor([seg[0][0] + dx * t, seg[0][1] + dy * t], 520.0);
                s += 1250.0;
            }
            carry = s - len;
        }
        if let Some(&last) = spline.last() {
            push_anchor(last, 520.0);
        }
    }
    // 5. All 29 tactical zone hubs
    for z in zones {
        push_anchor(z.center_world, 520.0);
    }

    let n = anchors_world.len();
    let mut cell_zone = vec![0u8; total];
    for gy in 0..h {
        let wy = (gy as i32 + my) as f32 * edge + oy;
        for gx in 0..w {
            let idx = gy * w + gx;
            if cells[idx] != GRIDNAV_CELL_HARD_BLOCKED {
                let wx = (gx as i32 + mx) as f32 * edge + ox;
                cell_zone[idx] = nearest_zone_id(zones, wx, wy).index() as u8;
            }
        }
    }

    let mut walk_dist_u16 = vec![u16::MAX; n * n];
    let mut blink_dist_u16 = vec![u16::MAX; n * n];
    let mut walk_corridor_zones = vec![0u32; n * n];

    let orth_walk = (edge * 10.0).round() as u32;
    let diag_walk = (edge * 14.142_136).round() as u32;
    const DIRS: [(isize, isize, bool); 8] = [
        (-1, 0, false),
        (1, 0, false),
        (0, -1, false),
        (0, 1, false),
        (-1, -1, true),
        (1, -1, true),
        (-1, 1, true),
        (1, 1, true),
    ];

    let mut dist = vec![u32::MAX; total];
    let mut parent = vec![u32::MAX; total];
    let mut heap: BinaryHeap<(Reverse<u32>, u32)> = BinaryHeap::with_capacity(4096);

    for s in 0..n {
        let src = anchor_cells[s];

        // --- Pass A: Exact 7.42a Walking Shortest Path (cliffs + trees blocked, no corner-cutting) ---
        dist.fill(u32::MAX);
        parent.fill(u32::MAX);
        heap.clear();
        dist[src] = 0;
        heap.push((Reverse(0), src as u32));

        while let Some((Reverse(d), u_u32)) = heap.pop() {
            let u = u_u32 as usize;
            if d > dist[u] {
                continue;
            }
            let ux = (u % w) as isize;
            let uy = (u / w) as isize;
            for &(dx, dy, is_diag) in &DIRS {
                let nx = ux + dx;
                let ny = uy + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let v = (ny as usize) * w + (nx as usize);
                if cells[v] != GRIDNAV_CELL_WALKABLE {
                    continue;
                }
                if is_diag {
                    let c1 = (uy as usize) * w + (nx as usize);
                    let c2 = (ny as usize) * w + (ux as usize);
                    if cells[c1] != GRIDNAV_CELL_WALKABLE || cells[c2] != GRIDNAV_CELL_WALKABLE {
                        continue;
                    }
                }
                let step = if is_diag { diag_walk } else { orth_walk };
                let nd = d.saturating_add(step);
                if nd < dist[v] {
                    dist[v] = nd;
                    parent[v] = u as u32;
                    heap.push((Reverse(nd), v as u32));
                }
            }
        }

        for t in 0..n {
            let dst = anchor_cells[t];
            let d_tenths = dist[dst];
            if d_tenths < u32::MAX {
                let world_u = ((d_tenths + 5) / 10).min((u16::MAX - 1) as u32) as u16;
                walk_dist_u16[s * n + t] = world_u;
                // Trace real walking shortest-path zone corridor bitmask
                let mut mask = 0u32;
                let mut cur = dst;
                let mut guard = 0usize;
                while cur != src && guard < 4096 {
                    let zi = cell_zone[cur] as usize;
                    if zi < TacticalZoneId::COUNT {
                        mask |= 1u32 << zi;
                    }
                    let p = parent[cur];
                    if p == u32::MAX {
                        break;
                    }
                    cur = p as usize;
                    guard += 1;
                }
                let src_zi = cell_zone[src] as usize;
                if src_zi < TacticalZoneId::COUNT {
                    mask |= 1u32 << src_zi;
                }
                walk_corridor_zones[s * n + t] = mask;
            }
        }

        // --- Pass B: Terrain-Crossing / Blink Shortest Path (allows cliff/tree hops, blocks border void) ---
        dist.fill(u32::MAX);
        heap.clear();
        dist[src] = 0;
        heap.push((Reverse(0), src as u32));

        while let Some((Reverse(d), u_u32)) = heap.pop() {
            let u = u_u32 as usize;
            if d > dist[u] {
                continue;
            }
            let ux = (u % w) as isize;
            let uy = (u / w) as isize;
            for &(dx, dy, is_diag) in &DIRS {
                let nx = ux + dx;
                let ny = uy + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let v = (ny as usize) * w + (nx as usize);
                let mult = match cells[v] {
                    GRIDNAV_CELL_WALKABLE => 10u32,
                    GRIDNAV_CELL_TREE => 20u32,
                    GRIDNAV_CELL_CLIFF => 23u32,
                    _ => continue, // HardBlocked outer map border remains impassable
                };
                let base_step = if is_diag { diag_walk } else { orth_walk };
                let step = (base_step * mult) / 10;
                let nd = d.saturating_add(step);
                if nd < dist[v] {
                    dist[v] = nd;
                    heap.push((Reverse(nd), v as u32));
                }
            }
        }

        for t in 0..n {
            let dst = anchor_cells[t];
            let d_tenths = dist[dst];
            let walk_u = walk_dist_u16[s * n + t];
            if d_tenths < u32::MAX {
                let blink_u = ((d_tenths + 5) / 10).min((u16::MAX - 1) as u32) as u16;
                blink_dist_u16[s * n + t] = blink_u.min(walk_u);
            } else {
                blink_dist_u16[s * n + t] = walk_u;
            }
        }
    }

    Ok(GridNavData742a {
        patch: TARGET_DOTA_PATCH.to_string(),
        edge_size: edge,
        offset_x: ox,
        offset_y: oy,
        width: w as u32,
        height: h as u32,
        min_x: mx,
        min_y: my,
        tree_count: trees.len() as u32,
        cells_2bit_b64: GridNavData742a::pack_cells_2bit(&cells),
        anchors_world,
        walk_dist_b64: GridNavData742a::pack_u16_le(&walk_dist_u16),
        blink_dist_b64: GridNavData742a::pack_u16_le(&blink_dist_u16),
        walk_corridor_zones_b64: GridNavData742a::pack_u32_le(&walk_corridor_zones),
    })
}

/// Extracts exact 7.42a hero base move speeds (`hero_id -> ms`) from `scripts/npc/heroes/*.txt`.
pub fn extract_742a_hero_move_speeds_from_vpk(pak: &VpkArchive) -> HashMap<u32, f32> {
    let mut default_ms = 300.0f32;
    if let Ok(base_txt) = pak.read_text("txt", "scripts/npc/heroes", "npc_dota_hero_base") {
        for raw_line in base_txt.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if let Some((k, v)) = parse_kv1_pair(line) {
                if k == "MovementSpeed" {
                    if let Ok(ms) = v.parse::<f32>() {
                        default_ms = ms;
                        break;
                    }
                }
            }
        }
    }

    let mut out = HashMap::new();
    for ent in pak.entries() {
        if ent.ext != "txt"
            || ent.path != "scripts/npc/heroes"
            || !ent.name.starts_with("npc_dota_hero_")
            || ent.name == "npc_dota_hero_base"
        {
            continue;
        }
        let Ok(bytes) = pak.read_entry_bytes(ent) else {
            continue;
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut hero_id: Option<u32> = None;
        let mut ms: Option<f32> = None;
        for raw_line in text.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if let Some((k, v)) = parse_kv1_pair(line) {
                match k {
                    "HeroID" if hero_id.is_none() => {
                        hero_id = v.parse::<u32>().ok().filter(|&id| id > 0);
                    }
                    "MovementSpeed" if ms.is_none() => {
                        ms = v.parse::<f32>().ok();
                    }
                    _ => {}
                }
            }
            if hero_id.is_some() && ms.is_some() {
                break;
            }
        }
        if let Some(id) = hero_id {
            out.insert(id, ms.unwrap_or(default_ms));
        }
    }
    out
}

fn nearest_zone_id(zones: &[TacticalZone], wx: f32, wy: f32) -> TacticalZoneId {
    let mut best = TacticalZoneId::MidRiver;
    let mut best_d2 = f32::MAX;
    for z in zones {
        let dx = wx - z.center_world[0];
        let dy = wy - z.center_world[1];
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best = z.id;
        }
    }
    best
}

fn build_lane_splines(
    corners: &HashMap<String, ([f32; 2], Option<String>)>,
) -> Result<[Vec<[f32; 2]>; 3], String> {
    let follow_chain = |start_candidates: &[&str]| -> Vec<[f32; 2]> {
        for &start in start_candidates {
            if let Some((pt, next)) = corners.get(start) {
                let mut pts = vec![*pt];
                let mut cur_next = next.clone();
                let mut visited = HashSet::new();
                visited.insert(start.to_string());
                while let Some(nk) = cur_next {
                    if !visited.insert(nk.clone()) {
                        break;
                    }
                    if let Some((np, nn)) = corners.get(&nk) {
                        pts.push(*np);
                        cur_next = nn.clone();
                    } else {
                        break;
                    }
                }
                if pts.len() >= 4 {
                    return pts;
                }
            }
        }
        Vec::new()
    };

    let mut top = follow_chain(&[
        "lane_top_goodguys_melee_spawner",
        "path_corner_goodguys_top_1",
        "lane_top_pathcorner_goodguys_1",
    ]);
    let mut mid = follow_chain(&[
        "lane_mid_goodguys_melee_spawner",
        "path_corner_goodguys_mid_1",
        "lane_mid_pathcorner_goodguys_1",
    ]);
    let mut bot = follow_chain(&[
        "lane_bot_goodguys_melee_spawner",
        "path_corner_goodguys_bot_1",
        "lane_bot_pathcorner_goodguys_1",
    ]);

    // Alternate 7.42a path_corner naming is resolved from the same extracted entity set.
    for (lane_key, target) in [("top", &mut top), ("mid", &mut mid), ("bot", &mut bot)] {
        if target.len() < 4 {
            // Try discovering any goodguys lane start corner dynamically
            let mut starts: Vec<&String> = corners
                .keys()
                .filter(|k| {
                    let l = k.to_ascii_lowercase();
                    l.contains(lane_key) && l.contains("good") && l.ends_with("_1")
                })
                .collect();
            starts.sort();
            for st in starts {
                let chain = follow_chain(&[st.as_str()]);
                if chain.len() > target.len() {
                    *target = chain;
                }
            }
        }
        if target.len() < 4 {
            return Err(format!(
                "7.42a {lane_key} lane path_corner spline 不完整，无法计算兵线到达时间"
            ));
        }
    }

    Ok([top, mid, bot])
}

fn avg_pts(pts: &[[f32; 2]]) -> Option<[f32; 2]> {
    if pts.is_empty() {
        return None;
    }
    let (sx, sy) = pts
        .iter()
        .fold((0.0f32, 0.0f32), |(ax, ay), p| (ax + p[0], ay + p[1]));
    let n = pts.len() as f32;
    Some([sx / n, sy / n])
}

fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

/// Derives all 29 fine-grained tactical micro-zone centers, radii, and symmetric adjacency edges
/// purely from extracted 7.42a towers, camps, objectives, fountains, and lane splines
/// (zero hardcoded legacy coordinates).
fn build_29_zones_from_742a_anchors(
    overview: &MapOverviewBounds,
    towers: &[TowerAnchor],
    camps: &[NeutralCampAnchor],
    objectives: &[ObjectiveAnchor],
    lane_splines: &[Vec<[f32; 2]>; 3],
    radiant_fountain: Option<[f32; 2]>,
    dire_fountain: Option<[f32; 2]>,
) -> Result<Vec<TacticalZone>, String> {
    let find_tower = |side: Side, lane: u8, tier: u8| -> Result<[f32; 2], String> {
        towers
            .iter()
            .find(|t| t.side == side && t.lane == lane && t.tier == tier)
            .map(|t| [t.world_x, t.world_y])
            .ok_or_else(|| format!("7.42a 地图缺少 {:?} lane={} T{} 塔楼", side, lane, tier))
    };
    let mid_of =
        |a: [f32; 2], b: [f32; 2]| -> [f32; 2] { [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5] };

    // Core references must come from actual 7.42a map entities.
    let rad_base = radiant_fountain.ok_or_else(|| "7.42a 地图缺少天辉泉水实体".to_string())?;
    let dire_base = dire_fountain.ok_or_else(|| "7.42a 地图缺少夜魇泉水实体".to_string())?;
    let rad_mid_t1 = find_tower(Side::Radiant, 1, 1)?;
    let rad_mid_t2 = find_tower(Side::Radiant, 1, 2)?;
    let dire_mid_t1 = find_tower(Side::Dire, 1, 1)?;
    let dire_mid_t2 = find_tower(Side::Dire, 1, 2)?;
    let rad_bot_t1 = find_tower(Side::Radiant, 2, 1)?;
    let rad_bot_t2 = find_tower(Side::Radiant, 2, 2)?;
    let rad_top_t1 = find_tower(Side::Radiant, 0, 1)?;
    let rad_top_t2 = find_tower(Side::Radiant, 0, 2)?;
    let dire_top_t1 = find_tower(Side::Dire, 0, 1)?;
    let dire_top_t2 = find_tower(Side::Dire, 0, 2)?;
    let dire_bot_t1 = find_tower(Side::Dire, 2, 1)?;
    let dire_bot_t2 = find_tower(Side::Dire, 2, 2)?;

    let mid_river = mid_of(rad_mid_t1, dire_mid_t1);
    let rad_mid_lane = mid_of(rad_mid_t1, rad_mid_t2);
    let dire_mid_lane = mid_of(dire_mid_t1, dire_mid_t2);

    // Objective anchors (Roshan pits, Power/Bounty Runes, Wisdom Shrines, Outposts, Tormentors, Twin Gates)
    let rosh_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "roshan_pit")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    let power_rune_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "power_rune")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    let bounty_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "bounty_rune")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    let wisdom_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "wisdom_shrine")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    let outpost_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "outpost")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    let gate_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "twin_gate")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    let torm_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "tormentor")
        .map(|o| [o.world_x, o.world_y])
        .collect();
    let lotus_pts: Vec<[f32; 2]> = objectives
        .iter()
        .filter(|o| o.kind == "lotus_pool")
        .map(|o| [o.world_x, o.world_y])
        .collect();

    let top_rosh = rosh_pts
        .iter()
        .copied()
        .find(|p| p[1] > p[0])
        .ok_or_else(|| "7.42a 地图缺少上肉山坑实体".to_string())?;
    let bot_rosh = rosh_pts
        .iter()
        .copied()
        .find(|p| p[0] >= p[1])
        .ok_or_else(|| "7.42a 地图缺少下肉山坑实体".to_string())?;

    let top_power_rune = power_rune_pts
        .iter()
        .copied()
        .find(|p| p[1] > 0.0)
        .ok_or_else(|| "7.42a 地图缺少上符点实体".to_string())?;
    let bot_power_rune = power_rune_pts
        .iter()
        .copied()
        .find(|p| p[1] < 0.0)
        .ok_or_else(|| "7.42a 地图缺少下符点实体".to_string())?;

    let rad_bounty = bounty_pts
        .iter()
        .copied()
        .find(|p| p[1] < 0.0)
        .ok_or_else(|| "7.42a 地图缺少天辉赏金符实体".to_string())?;
    let dire_bounty = bounty_pts
        .iter()
        .copied()
        .find(|p| p[1] > 0.0)
        .ok_or_else(|| "7.42a 地图缺少夜魇赏金符实体".to_string())?;

    let rad_wisdom = wisdom_pts
        .iter()
        .copied()
        .find(|p| p[0] < 0.0)
        .ok_or_else(|| "7.42a 地图缺少天辉智慧神龛实体".to_string())?;
    let dire_wisdom = wisdom_pts
        .iter()
        .copied()
        .find(|p| p[0] > 0.0)
        .ok_or_else(|| "7.42a 地图缺少夜魇智慧神龛实体".to_string())?;

    let north_gate = gate_pts
        .iter()
        .copied()
        .find(|p| p[1] > 0.0)
        .ok_or_else(|| "7.42a 地图缺少北侧 Twin Gate 实体".to_string())?;
    let south_gate = gate_pts
        .iter()
        .copied()
        .find(|p| p[1] < 0.0)
        .ok_or_else(|| "7.42a 地图缺少南侧 Twin Gate 实体".to_string())?;

    let top_left_corner: Vec<[f32; 2]> = torm_pts
        .iter()
        .chain(lotus_pts.iter())
        .copied()
        .filter(|p| p[0] < 0.0 && p[1] > 0.0)
        .collect();
    let bot_right_corner: Vec<[f32; 2]> = torm_pts
        .iter()
        .chain(lotus_pts.iter())
        .copied()
        .filter(|p| p[0] > 0.0 && p[1] < 0.0)
        .collect();
    let dire_torm = avg_pts(&top_left_corner)
        .ok_or_else(|| "7.42a 地图缺少西北魔方 / 莲花池实体".to_string())?;
    let rad_torm = avg_pts(&bot_right_corner)
        .ok_or_else(|| "7.42a 地图缺少东南魔方 / 莲花池实体".to_string())?;

    // Ancient camps + Triangle Outposts anchor Radiant & Dire Triangles
    let mut rad_tri_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| c.base_tier == CampTier::Ancient && c.world_x < 0.0 && c.world_y < 1500.0)
        .map(|c| [c.world_x, c.world_y])
        .collect();
    if let Some(&op) = outpost_pts.iter().find(|p| p[0] < 0.0) {
        rad_tri_pts.push(op);
    }
    let mut dire_tri_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| c.base_tier == CampTier::Ancient && c.world_x > 0.0 && c.world_y > -1500.0)
        .map(|c| [c.world_x, c.world_y])
        .collect();
    if let Some(&op) = outpost_pts.iter().find(|p| p[0] > 0.0) {
        dire_tri_pts.push(op);
    }
    let rad_triangle =
        avg_pts(&rad_tri_pts).ok_or_else(|| "7.42a 地图缺少天辉远古营地实体".to_string())?;
    let dire_triangle =
        avg_pts(&dire_tri_pts).ok_or_else(|| "7.42a 地图缺少夜魇远古营地实体".to_string())?;

    // Split Main Jungle into Inner (base-side) and Front (bounty-rune-side) micro-zones
    let rad_main_all: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| {
            matches!(c.origin, CampOrigin::RadiantHome)
                && c.world_x > rad_base[0] + 1500.0
                && c.world_y < mid_river[1] - 500.0
                && c.world_y > rad_bot_t1[1] + 500.0
        })
        .map(|c| [c.world_x, c.world_y])
        .collect();
    let rad_inner_pts: Vec<[f32; 2]> = rad_main_all
        .iter()
        .copied()
        .filter(|p| p[0] < rad_bounty[0] - 800.0)
        .collect();
    let mut rad_front_pts: Vec<[f32; 2]> = rad_main_all
        .iter()
        .copied()
        .filter(|p| p[0] >= rad_bounty[0] - 800.0)
        .collect();
    rad_front_pts.push(rad_bounty);

    let dire_main_all: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| {
            matches!(c.origin, CampOrigin::DireHome)
                && c.world_x < dire_base[0] - 1500.0
                && c.world_y > mid_river[1] + 500.0
                && c.world_y < dire_top_t1[1] - 500.0
        })
        .map(|c| [c.world_x, c.world_y])
        .collect();
    let dire_inner_pts: Vec<[f32; 2]> = dire_main_all
        .iter()
        .copied()
        .filter(|p| p[0] > dire_bounty[0] + 800.0)
        .collect();
    let mut dire_front_pts: Vec<[f32; 2]> = dire_main_all
        .iter()
        .copied()
        .filter(|p| p[0] <= dire_bounty[0] + 800.0)
        .collect();
    dire_front_pts.push(dire_bounty);

    let rad_main_jungle =
        avg_pts(&rad_inner_pts).ok_or_else(|| "7.42a 地图缺少天辉内野区营地实体".to_string())?;
    let rad_main_front =
        avg_pts(&rad_front_pts).ok_or_else(|| "7.42a 地图缺少天辉前野区营地实体".to_string())?;
    let dire_main_jungle =
        avg_pts(&dire_inner_pts).ok_or_else(|| "7.42a 地图缺少夜魇内野区营地实体".to_string())?;
    let dire_main_front =
        avg_pts(&dire_front_pts).ok_or_else(|| "7.42a 地图缺少夜魇前野区营地实体".to_string())?;

    // Safe-lane back jungle pockets behind Radiant Bot T2 & Dire Top T2
    let mut rad_safe_back_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| {
            matches!(c.origin, CampOrigin::RadiantHome)
                && c.world_y < rad_bot_t2[1] - 400.0
                && c.world_x < south_gate[0] - 1000.0
        })
        .map(|c| [c.world_x, c.world_y])
        .collect();
    rad_safe_back_pts.push(rad_bot_t2);
    let mut dire_safe_back_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| {
            matches!(c.origin, CampOrigin::DireHome)
                && c.world_y > dire_top_t2[1] + 400.0
                && c.world_x > north_gate[0] + 1000.0
        })
        .map(|c| [c.world_x, c.world_y])
        .collect();
    dire_safe_back_pts.push(dire_top_t2);
    let rad_safe_back =
        avg_pts(&rad_safe_back_pts).ok_or_else(|| "7.42a 地图缺少天辉下后野实体".to_string())?;
    let dire_safe_back =
        avg_pts(&dire_safe_back_pts).ok_or_else(|| "7.42a 地图缺少夜魇上后野实体".to_string())?;

    let rad_safe_outer = mid_of(south_gate, rad_bot_t1);
    let dire_safe_outer = mid_of(north_gate, dire_top_t1);

    // Offlane corridor (T1-T2) vs far outer Wisdom-Shrine edge camps
    let rad_off_lane = mid_of(rad_top_t1, rad_top_t2);
    let dire_off_lane = mid_of(dire_bot_t1, dire_bot_t2);

    let mut rad_off_outer_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| {
            matches!(c.origin, CampOrigin::RadiantHome) && c.world_x < rad_top_t2[0] - 800.0
        })
        .map(|c| [c.world_x, c.world_y])
        .collect();
    rad_off_outer_pts.push(rad_wisdom);
    let mut dire_off_outer_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| matches!(c.origin, CampOrigin::DireHome) && c.world_x > dire_bot_t2[0] + 800.0)
        .map(|c| [c.world_x, c.world_y])
        .collect();
    dire_off_outer_pts.push(dire_wisdom);
    let rad_off_outer =
        avg_pts(&rad_off_outer_pts).ok_or_else(|| "7.42a 地图缺少天辉西外野实体".to_string())?;
    let dire_off_outer =
        avg_pts(&dire_off_outer_pts).ok_or_else(|| "7.42a 地图缺少夜魇东外野实体".to_string())?;

    let top_lane_mid = lane_splines[0]
        .get(lane_splines[0].len() / 2)
        .copied()
        .ok_or_else(|| "7.42a 上路 path_corner spline 缺少中心采样点".to_string())?;
    let bot_lane_mid = lane_splines[2]
        .get(lane_splines[2].len() / 2)
        .copied()
        .ok_or_else(|| "7.42a 下路 path_corner spline 缺少中心采样点".to_string())?;

    // Upper-west & lower-east flooded stream clusters (7.41+/7.42a amphibian camps)
    let upper_flooded_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| matches!(c.origin, CampOrigin::Flooded { .. }) && c.world_y > 0.0)
        .map(|c| [c.world_x, c.world_y])
        .collect();
    let lower_flooded_pts: Vec<[f32; 2]> = camps
        .iter()
        .filter(|c| matches!(c.origin, CampOrigin::Flooded { .. }) && c.world_y < 0.0)
        .map(|c| [c.world_x, c.world_y])
        .collect();
    let river_flooded_mid =
        avg_pts(&upper_flooded_pts).ok_or_else(|| "7.42a 地图缺少上河两栖营地实体".to_string())?;
    let river_flooded_bot =
        avg_pts(&lower_flooded_pts).ok_or_else(|| "7.42a 地图缺少下河两栖营地实体".to_string())?;

    let centers: [(TacticalZoneId, [f32; 2], f32, Option<Side>); TacticalZoneId::COUNT] = [
        (TacticalZoneId::RadiantBase, rad_base, 2100.0, None),
        (TacticalZoneId::RadiantMidLane, rad_mid_lane, 1450.0, None),
        (
            TacticalZoneId::RadiantMainJungle,
            rad_main_jungle,
            1550.0,
            None,
        ),
        (
            TacticalZoneId::RadiantMainFront,
            rad_main_front,
            1550.0,
            None,
        ),
        (TacticalZoneId::RadiantSafeBack, rad_safe_back, 1550.0, None),
        (
            TacticalZoneId::RadiantSafeOuter,
            rad_safe_outer,
            1600.0,
            Some(Side::Radiant),
        ),
        (TacticalZoneId::RadiantTriangle, rad_triangle, 1550.0, None),
        (TacticalZoneId::RadiantOffLane, rad_off_lane, 1450.0, None),
        (TacticalZoneId::RadiantOffOuter, rad_off_outer, 1550.0, None),
        (TacticalZoneId::RadiantTormentor, rad_torm, 1500.0, None),
        (TacticalZoneId::DireBase, dire_base, 2100.0, None),
        (TacticalZoneId::DireMidLane, dire_mid_lane, 1450.0, None),
        (
            TacticalZoneId::DireMainJungle,
            dire_main_jungle,
            1550.0,
            None,
        ),
        (TacticalZoneId::DireMainFront, dire_main_front, 1550.0, None),
        (TacticalZoneId::DireSafeBack, dire_safe_back, 1550.0, None),
        (
            TacticalZoneId::DireSafeOuter,
            dire_safe_outer,
            1600.0,
            Some(Side::Dire),
        ),
        (TacticalZoneId::DireTriangle, dire_triangle, 1550.0, None),
        (TacticalZoneId::DireOffLane, dire_off_lane, 1450.0, None),
        (TacticalZoneId::DireOffOuter, dire_off_outer, 1550.0, None),
        (TacticalZoneId::DireTormentor, dire_torm, 1500.0, None),
        (TacticalZoneId::TopRiverRoshan, top_rosh, 1450.0, None),
        (TacticalZoneId::TopPowerRune, top_power_rune, 1350.0, None),
        (TacticalZoneId::MidRiver, mid_river, 1350.0, None),
        (TacticalZoneId::BotPowerRune, bot_power_rune, 1350.0, None),
        (TacticalZoneId::BotRiverRoshan, bot_rosh, 1450.0, None),
        (TacticalZoneId::TopLaneMidpoint, top_lane_mid, 1550.0, None),
        (TacticalZoneId::BotLaneMidpoint, bot_lane_mid, 1550.0, None),
        (
            TacticalZoneId::RiverFloodedMid,
            river_flooded_mid,
            1450.0,
            None,
        ),
        (
            TacticalZoneId::RiverFloodedBot,
            river_flooded_bot,
            1450.0,
            None,
        ),
    ];

    // Symmetric 29-zone walking corridors (+ Twin Gate 3.0s cross-map teleport edge)
    const WALK_PAIRS: &[(TacticalZoneId, TacticalZoneId)] = &[
        // Radiant internal & river entrances
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantMidLane),
        (
            TacticalZoneId::RadiantBase,
            TacticalZoneId::RadiantMainJungle,
        ),
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantSafeBack),
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantTriangle),
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantOffLane),
        (TacticalZoneId::RadiantBase, TacticalZoneId::RadiantOffOuter),
        (
            TacticalZoneId::RadiantMidLane,
            TacticalZoneId::RadiantMainJungle,
        ),
        (
            TacticalZoneId::RadiantMidLane,
            TacticalZoneId::RadiantTriangle,
        ),
        (TacticalZoneId::RadiantMidLane, TacticalZoneId::TopPowerRune),
        (TacticalZoneId::RadiantMidLane, TacticalZoneId::MidRiver),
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
            TacticalZoneId::RadiantSafeBack,
        ),
        (
            TacticalZoneId::RadiantMainFront,
            TacticalZoneId::RadiantSafeOuter,
        ),
        (
            TacticalZoneId::RadiantMainFront,
            TacticalZoneId::BotPowerRune,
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
            TacticalZoneId::RadiantSafeOuter,
            TacticalZoneId::BotLaneMidpoint,
        ),
        (
            TacticalZoneId::RadiantSafeOuter,
            TacticalZoneId::RiverFloodedBot,
        ),
        (
            TacticalZoneId::RadiantSafeOuter,
            TacticalZoneId::RadiantTormentor,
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
            TacticalZoneId::TopRiverRoshan,
        ),
        (
            TacticalZoneId::RadiantOffLane,
            TacticalZoneId::RiverFloodedMid,
        ),
        (
            TacticalZoneId::RadiantOffLane,
            TacticalZoneId::TopLaneMidpoint,
        ),
        (
            TacticalZoneId::RadiantOffLane,
            TacticalZoneId::DireTormentor,
        ),
        (
            TacticalZoneId::RadiantOffOuter,
            TacticalZoneId::DireTormentor,
        ),
        (
            TacticalZoneId::RadiantTormentor,
            TacticalZoneId::BotLaneMidpoint,
        ),
        (
            TacticalZoneId::RadiantTormentor,
            TacticalZoneId::DireOffLane,
        ),
        (
            TacticalZoneId::RadiantTormentor,
            TacticalZoneId::DireOffOuter,
        ),
        // Dire internal & river entrances (exact mirror)
        (TacticalZoneId::DireBase, TacticalZoneId::DireMidLane),
        (TacticalZoneId::DireBase, TacticalZoneId::DireMainJungle),
        (TacticalZoneId::DireBase, TacticalZoneId::DireSafeBack),
        (TacticalZoneId::DireBase, TacticalZoneId::DireTriangle),
        (TacticalZoneId::DireBase, TacticalZoneId::DireOffLane),
        (TacticalZoneId::DireBase, TacticalZoneId::DireOffOuter),
        (TacticalZoneId::DireMidLane, TacticalZoneId::DireMainJungle),
        (TacticalZoneId::DireMidLane, TacticalZoneId::DireTriangle),
        (TacticalZoneId::DireMidLane, TacticalZoneId::TopPowerRune),
        (TacticalZoneId::DireMidLane, TacticalZoneId::MidRiver),
        (TacticalZoneId::DireMidLane, TacticalZoneId::BotPowerRune),
        (
            TacticalZoneId::DireMainJungle,
            TacticalZoneId::DireMainFront,
        ),
        (TacticalZoneId::DireMainJungle, TacticalZoneId::DireSafeBack),
        (TacticalZoneId::DireMainJungle, TacticalZoneId::TopPowerRune),
        (TacticalZoneId::DireMainFront, TacticalZoneId::DireSafeBack),
        (TacticalZoneId::DireMainFront, TacticalZoneId::DireSafeOuter),
        (TacticalZoneId::DireMainFront, TacticalZoneId::TopPowerRune),
        (
            TacticalZoneId::DireMainFront,
            TacticalZoneId::TopRiverRoshan,
        ),
        (
            TacticalZoneId::DireMainFront,
            TacticalZoneId::RiverFloodedMid,
        ),
        (TacticalZoneId::DireSafeBack, TacticalZoneId::DireSafeOuter),
        (
            TacticalZoneId::DireSafeOuter,
            TacticalZoneId::TopLaneMidpoint,
        ),
        (
            TacticalZoneId::DireSafeOuter,
            TacticalZoneId::RiverFloodedMid,
        ),
        (TacticalZoneId::DireSafeOuter, TacticalZoneId::DireTormentor),
        (TacticalZoneId::DireTriangle, TacticalZoneId::DireOffLane),
        (TacticalZoneId::DireTriangle, TacticalZoneId::BotPowerRune),
        (TacticalZoneId::DireTriangle, TacticalZoneId::BotRiverRoshan),
        (TacticalZoneId::DireOffLane, TacticalZoneId::DireOffOuter),
        (TacticalZoneId::DireOffLane, TacticalZoneId::BotRiverRoshan),
        (TacticalZoneId::DireOffLane, TacticalZoneId::RiverFloodedBot),
        (TacticalZoneId::DireOffLane, TacticalZoneId::BotLaneMidpoint),
        (
            TacticalZoneId::DireTormentor,
            TacticalZoneId::TopLaneMidpoint,
        ),
        // Neutral river & flooded stream spine
        (TacticalZoneId::TopRiverRoshan, TacticalZoneId::TopPowerRune),
        (
            TacticalZoneId::TopRiverRoshan,
            TacticalZoneId::RiverFloodedMid,
        ),
        (
            TacticalZoneId::TopRiverRoshan,
            TacticalZoneId::TopLaneMidpoint,
        ),
        (TacticalZoneId::TopPowerRune, TacticalZoneId::MidRiver),
        (TacticalZoneId::MidRiver, TacticalZoneId::BotPowerRune),
        (TacticalZoneId::BotPowerRune, TacticalZoneId::BotRiverRoshan),
        (
            TacticalZoneId::BotRiverRoshan,
            TacticalZoneId::RiverFloodedBot,
        ),
        (
            TacticalZoneId::BotRiverRoshan,
            TacticalZoneId::BotLaneMidpoint,
        ),
        (
            TacticalZoneId::RiverFloodedMid,
            TacticalZoneId::TopLaneMidpoint,
        ),
        (
            TacticalZoneId::RiverFloodedBot,
            TacticalZoneId::BotLaneMidpoint,
        ),
    ];

    let mut zones: Vec<TacticalZone> = centers
        .iter()
        .map(|&(id, center_world, radius_world, dead_for)| TacticalZone {
            id,
            zh_name: id.zh_name().to_string(),
            owner_side: id.owner_side(),
            center_world,
            center_uv: overview.world_to_uv(center_world[0], center_world[1]),
            radius_world,
            tower_names: Vec::new(),
            camp_indices: Vec::new(),
            is_dead_lane_for: dead_for,
            edges: Vec::new(),
        })
        .collect();

    for &(a, b) in WALK_PAIRS {
        let d = dist2d(zones[a.index()].center_world, zones[b.index()].center_world).max(600.0);
        zones[a.index()].edges.push(ZoneEdge {
            to: b,
            walk_distance: d,
            via_twin_gate: false,
            twin_gate_channel_sec: 0.0,
        });
        zones[b.index()].edges.push(ZoneEdge {
            to: a,
            walk_distance: d,
            via_twin_gate: false,
            twin_gate_channel_sec: 0.0,
        });
    }

    // Add bidirectional Twin Gate 3.0s teleport link between North (DireSafeOuter) and South (RadiantSafeOuter)
    for (from, to) in [
        (
            TacticalZoneId::DireSafeOuter,
            TacticalZoneId::RadiantSafeOuter,
        ),
        (
            TacticalZoneId::RadiantSafeOuter,
            TacticalZoneId::DireSafeOuter,
        ),
    ] {
        zones[from.index()].edges.push(ZoneEdge {
            to,
            walk_distance: 400.0,
            via_twin_gate: true,
            twin_gate_channel_sec: 3.0,
        });
    }

    Ok(zones)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overview_txt_parses_742a_bounds_and_roundtrips_coords() {
        let sample = r#"
dota
{
    material materials/overviews/dota.vmat
    simple_material materials/overviews/dota_minimal.vmat
    pos_x -9472
    pos_y 9472
    scale 18.500
}
"#;
        let bounds = parse_overview_txt(sample).expect("parse overview");
        assert_eq!(bounds.patch, TARGET_DOTA_PATCH);
        assert!((bounds.world_span() - 18944.0).abs() < 1e-3);

        let uv_center = bounds.world_to_uv(0.0, 0.0);
        assert!((uv_center[0] - 0.5).abs() < 1e-4);
        assert!((uv_center[1] - 0.5).abs() < 1e-4);

        let rt = bounds.uv_to_world(0.25, 0.75);
        let uv2 = bounds.world_to_uv(rt[0], rt[1]);
        assert!((uv2[0] - 0.25).abs() < 1e-4);
        assert!((uv2[1] - 0.75).abs() < 1e-4);
    }

    #[test]
    fn patch_validation_rejects_legacy_versions() {
        let legacy = MapOverviewBounds {
            patch: "7.41".to_string(),
            pos_x: -9472.0,
            pos_y: 9472.0,
            scale: 18.5,
            overview_res: 1024.0,
        };
        assert!(legacy.validate_patch().is_err());
    }

    #[test]
    fn neutral_bounty_scaling_follows_742_alternating_rule() {
        let camp = NeutralCampAnchor {
            entity_name: "test_flooded".to_string(),
            world_x: 0.0,
            world_y: 0.0,
            uv: [0.5, 0.5],
            base_tier: CampTier::Medium,
            origin: CampOrigin::Flooded {
                max_tier: CampTier::Ancient,
            },
            zone_id: TacticalZoneId::RiverFloodedMid,
            base_expected_gold: 80.0,
            base_expected_xp: 120.0,
            avg_creep_count: 3.0,
            pull_second: 54,
        };
        assert_eq!(camp.effective_tier(0), CampTier::Medium);
        assert_eq!(camp.effective_tier(900), CampTier::Large);
        assert_eq!(camp.effective_tier(1800), CampTier::Ancient);
        assert_eq!(camp.effective_tier(3600), CampTier::Ancient);

        let (g0, x0) = camp.expected_bounty_at(0, 3.0);
        let (g1, x1) = camp.expected_bounty_at(450, 3.0);
        // 1 cycle (7:30): alternating +1 min / +1 max => +0.5 avg gold * 3 = +1.5 gold; +4 XP * 3 = +12 XP
        assert!((g1 - g0 - 1.5).abs() < 1e-3);
        assert!((x1 - x0 - 12.0).abs() < 1e-3);
    }

    #[test]
    fn murmur2_matches_known_source2_string_token_behavior() {
        assert_eq!(murmur2_token("classname"), murmur2_token("CLASSNAME"));
        assert_ne!(murmur2_token("classname"), murmur2_token("origin"));
        assert_eq!(murmur2_token(""), 0);
    }

    #[test]
    #[ignore = "reads locally installed Dota 2 7.42a VPKs (read-only)"]
    fn extracts_real_local_742a_map_geometry() {
        let geom = load_or_extract_map_geometry(true).expect("extract real 7.42a map");
        assert_eq!(geom.patch, "7.42a");
        println!(
            "7.42a Map Extracted: overview=({}, {}, scale={}) towers={} (outer={}) camps={} objectives={} splines=[{},{},{}]",
            geom.overview.pos_x,
            geom.overview.pos_y,
            geom.overview.scale,
            geom.towers.len(),
            geom.outer_towers().len(),
            geom.camps.len(),
            geom.objectives.len(),
            geom.lane_splines[0].len(),
            geom.lane_splines[1].len(),
            geom.lane_splines[2].len(),
        );
        for z in &geom.zones {
            println!(
                "  Zone {:2} {:<10} center=({:6.0},{:6.0}) uv=({:.3},{:.3}) towers={} camps={} edges={}",
                z.id.index(),
                z.zh_name,
                z.center_world[0],
                z.center_world[1],
                z.center_uv[0],
                z.center_uv[1],
                z.tower_names.len(),
                z.camp_indices.len(),
                z.edges.len(),
            );
        }
        assert!(geom.towers.len() >= 18, "expected >= 18 towers");
        assert_eq!(
            geom.outer_towers().len(),
            12,
            "expected 12 outer T1/T2 towers"
        );
        assert!(geom.camps.len() >= 24, "expected >= 24 neutral camps");
        assert_eq!(geom.zones.len(), TacticalZoneId::COUNT);
        assert!(
            geom.hero_move_speeds.len() >= 120,
            "expected >= 120 7.42a hero move speeds, got {}",
            geom.hero_move_speeds.len()
        );
        // Verify Radiant & Dire Home Jungle camps received real parsed 7.42a npc_units.txt bounties
        let rad_med = geom
            .camps
            .iter()
            .find(|c| c.base_tier == CampTier::Medium && c.origin == CampOrigin::RadiantHome)
            .expect("radiant medium camp");
        let dire_med = geom
            .camps
            .iter()
            .find(|c| c.base_tier == CampTier::Medium && c.origin == CampOrigin::DireHome)
            .expect("dire medium camp");
        println!(
            "7.42a Home Jungle Med Bounties: Radiant=({:.1}g, {:.1}xp, {:.2} creeps) vs Dire=({:.1}g, {:.1}xp, {:.2} creeps)",
            rad_med.base_expected_gold,
            rad_med.base_expected_xp,
            rad_med.avg_creep_count,
            dire_med.base_expected_gold,
            dire_med.base_expected_xp,
            dire_med.avg_creep_count,
        );
        assert!(
            (rad_med.base_expected_gold - dire_med.base_expected_gold).abs() > 0.5
                || (rad_med.base_expected_xp - dire_med.base_expected_xp).abs() > 0.5,
            "Radiant and Dire 7.42a Home Jungle medium pools should reflect distinct parsed npc_units.txt bounties"
        );
    }

    #[test]
    fn kv1_neutral_bounty_parser_handles_quoted_slashes_and_742_units() {
        let sample = r#"
// Header comment with { fake brace
"DOTAUnits"
{
    "Version" "1"
    "npc_dota_other"
    {
        "Model" "models/foo//bar/{baz}.vmdl"
        "Creature"
        {
            "AttachWearables" { "1" { "ItemDef" "123" } }
        }
    }
    "npc_dota_neutral_radigull"
    {
        "BountyXP"          "68"
        "BountyGoldMin"     "38"
        "BountyGoldMax"     "44"
    }
    "npc_dota_neutral_odobenus_frostmage"
    {
        "BountyXP"          "62"
        "BountyGoldMin"     "34"
        "BountyGoldMax"     "40"
    }
}
"#;
        let parsed = parse_neutral_bounties_from_npc_units(sample);
        let rad = parsed.get("npc_dota_neutral_radigull").expect("radigull");
        assert!((rad.gold_min - 38.0).abs() < 1e-3);
        assert!((rad.gold_max - 44.0).abs() < 1e-3);
        assert!((rad.xp - 68.0).abs() < 1e-3);
        let odo = parsed
            .get("npc_dota_neutral_odobenus_frostmage")
            .expect("odobenus");
        assert!((odo.xp - 62.0).abs() < 1e-3);
    }

    #[test]
    fn parses_source2_gnv_and_trm_and_computes_real_detour_apsp() {
        // Synthetic 16x16 grid with a central cliff+tree barrier having a gap at y=14
        let w = 16usize;
        let h = 16usize;
        let mut gnv_bytes = Vec::with_capacity(32 + w * h);
        gnv_bytes.extend_from_slice(&DOTA_GNV_MAGIC.to_le_bytes());
        gnv_bytes.extend_from_slice(&64.0f32.to_le_bytes());
        gnv_bytes.extend_from_slice(&32.0f32.to_le_bytes());
        gnv_bytes.extend_from_slice(&32.0f32.to_le_bytes());
        gnv_bytes.extend_from_slice(&(w as i32).to_le_bytes());
        gnv_bytes.extend_from_slice(&(h as i32).to_le_bytes());
        gnv_bytes.extend_from_slice(&0i32.to_le_bytes());
        gnv_bytes.extend_from_slice(&0i32.to_le_bytes());
        for y in 0..h {
            for x in 0..w {
                let flag = if x == 8 && y < 13 {
                    0x10u8 // WardBlocking cliff wall
                } else {
                    GNV_FLAG_TRAVERSABLE
                };
                gnv_bytes.push(flag);
            }
        }
        let parsed_gnv = parse_dota_gnv(&gnv_bytes).expect("parse synthetic gnv");
        assert_eq!(parsed_gnv.width, 16);
        assert_eq!(parsed_gnv.height, 16);

        // Build synthetic trmp v1 file with 1 tree at (x=512, y=832) -> blocks y=12..13 at x=7..8
        let mut trm_bytes = Vec::new();
        trm_bytes.extend_from_slice(b"trmp");
        trm_bytes.extend_from_slice(&1u32.to_le_bytes());
        trm_bytes.extend_from_slice(&20u32.to_le_bytes());
        trm_bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 layer
        trm_bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 tree
        trm_bytes.push(0u8); // empty layer string ""
        trm_bytes.extend_from_slice(&512i32.to_le_bytes());
        trm_bytes.extend_from_slice(&832i32.to_le_bytes());
        trm_bytes.extend_from_slice(&0u32.to_le_bytes());
        let parsed_trees = parse_dota_trm(&trm_bytes).expect("parse synthetic trm");
        assert_eq!(parsed_trees, vec![[512, 832]]);

        let zones: Vec<TacticalZone> = TacticalZoneId::ALL
            .iter()
            .map(|&id| TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: [512.0, 512.0],
                center_uv: [0.5, 0.5],
                radius_world: 1000.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges: Vec::new(),
            })
            .collect();
        let camps = vec![
            NeutralCampAnchor {
                entity_name: "camp_left".to_string(),
                world_x: 3.0 * 64.0 + 32.0,
                world_y: 2.0 * 64.0 + 32.0,
                uv: [0.2, 0.2],
                base_tier: CampTier::Large,
                origin: CampOrigin::RadiantHome,
                zone_id: TacticalZoneId::RadiantMainJungle,
                base_expected_gold: 90.0,
                base_expected_xp: 120.0,
                avg_creep_count: 3.0,
                pull_second: 54,
            },
            NeutralCampAnchor {
                entity_name: "camp_right".to_string(),
                world_x: 12.0 * 64.0 + 32.0,
                world_y: 2.0 * 64.0 + 32.0,
                uv: [0.8, 0.2],
                base_tier: CampTier::Ancient,
                origin: CampOrigin::Ancient,
                zone_id: TacticalZoneId::RadiantTriangle,
                base_expected_gold: 160.0,
                base_expected_xp: 220.0,
                avg_creep_count: 3.0,
                pull_second: 53,
            },
        ];
        let gn = build_grid_nav_from_parsed(
            &parsed_gnv,
            &parsed_trees,
            &camps,
            &[],
            &[],
            &[Vec::new(), Vec::new(), Vec::new()],
            &zones,
        )
        .expect("build synthetic gridnav");
        let n = gn.anchors_world.len();
        let walk = GridNavData742a::unpack_u16_le(&gn.walk_dist_b64, n * n).unwrap();
        let blink = GridNavData742a::unpack_u16_le(&gn.blink_dist_b64, n * n).unwrap();
        let w_01 = walk[1] as f32;
        let b_01 = blink[1] as f32;
        let euclid = 9.0 * 64.0;
        assert!(
            w_01 > euclid * 2.0,
            "walking must detour around cliff+tree barrier: walk={w_01}, euclid={euclid}"
        );
        assert!(
            b_01 < w_01 * 0.65,
            "blink/terrain-crossing must hop cliff much faster than walking: blink={b_01}, walk={w_01}"
        );
    }

    #[test]
    fn local_742a_vpk_extracts_real_gridnav_if_installed() {
        let Some(dota_dir) = vpk::find_dota_dir() else {
            return;
        };
        let geom = load_or_extract_map_geometry_from_dir(&dota_dir, true)
            .expect("extract real 7.42a map geometry with GridNav");
        let gn = geom
            .grid_nav
            .as_ref()
            .expect("7.42a MapGeometry742a must populate real GridNavData742a");
        assert_eq!(gn.patch, TARGET_DOTA_PATCH);
        assert!(gn.width >= 256 && gn.height >= 256);
        assert!(
            gn.tree_count >= 1500,
            "expected >=1500 trees from maps/dota.trm"
        );
        assert!(gn.anchors_world.len() >= geom.camps.len());
        let n = gn.anchors_world.len();
        let walk = GridNavData742a::unpack_u16_le(&gn.walk_dist_b64, n * n).unwrap();
        let reachable_camps = (1..geom.camps.len())
            .filter(|&j| walk[j] < u16::MAX)
            .count();
        assert_eq!(
            reachable_camps,
            geom.camps.len() - 1,
            "all 7.42a neutral camps must be mutually reachable on GridNav"
        );
    }
}
