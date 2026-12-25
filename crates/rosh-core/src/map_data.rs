//! Pure Dota 2 `7.42a` static map geometry, 29-zone tactical micro-graph types, and `7.42a`
//! neutral/lane bounty scaling rules (runtime-decoupled from VPK extraction and filesystem cache).

use crate::types::{Side, TARGET_DOTA_PATCH};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapOverviewBounds {
    pub patch: String,
    pub pos_x: f32,
    pub pos_y: f32,
    pub scale: f32,
    pub overview_res: f32,
}

impl MapOverviewBounds {
    pub fn validate_patch(&self) -> Result<(), String> {
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "地图投影版本不匹配: 期望 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        if self.scale <= 0.0 || self.overview_res <= 0.0 {
            return Err("地图投影参数无效".to_string());
        }
        Ok(())
    }

    pub fn world_span(&self) -> f32 {
        self.scale * self.overview_res
    }

    /// Valve `hud_reborn.vcss_c`: `#minimap` (260px) overflows `#minimap_block` (244px) with bezel.
    /// Empirically verified across all 12 outer towers on live 4K `7.42a` Dota 2 (<1px error).
    pub const MINIMAP_BLOCK_INNER_SCALE: f32 = 516.0 / 488.0;
    pub const MINIMAP_BLOCK_OFFSET_U: f32 = -22.0 / 488.0;
    pub const MINIMAP_BLOCK_OFFSET_V: f32 = -24.0 / 488.0;

    /// Projects raw `dota.txt` overview UV `[0..1]` into visible `#minimap_block` screen UV `[0..1]`.
    pub fn overview_uv_to_block_uv(u_ov: f32, v_ov: f32) -> [f32; 2] {
        [
            Self::MINIMAP_BLOCK_OFFSET_U + u_ov * Self::MINIMAP_BLOCK_INNER_SCALE,
            Self::MINIMAP_BLOCK_OFFSET_V + v_ov * Self::MINIMAP_BLOCK_INNER_SCALE,
        ]
    }

    /// Projects visible `#minimap_block` screen UV `[0..1]` back into raw `dota.txt` overview UV `[0..1]`.
    pub fn block_uv_to_overview_uv(u_blk: f32, v_blk: f32) -> [f32; 2] {
        [
            ((u_blk - Self::MINIMAP_BLOCK_OFFSET_U) / Self::MINIMAP_BLOCK_INNER_SCALE)
                .clamp(0.0, 1.0),
            ((v_blk - Self::MINIMAP_BLOCK_OFFSET_V) / Self::MINIMAP_BLOCK_INNER_SCALE)
                .clamp(0.0, 1.0),
        ]
    }

    /// Converts Dota 2 world coordinates `(world_x, world_y)` into normalized minimap UV `[0..1, 0..1]`
    /// (origin top-left, V pointing down, matching screen pixels).
    pub fn world_to_uv(&self, world_x: f32, world_y: f32) -> [f32; 2] {
        let span = self.world_span().max(1.0);
        let u = ((world_x - self.pos_x) / span).clamp(0.0, 1.0);
        let v = ((self.pos_y - world_y) / span).clamp(0.0, 1.0);
        [u, v]
    }

    /// Converts normalized minimap UV `[0..1, 0..1]` back into Dota 2 world coordinates.
    pub fn uv_to_world(&self, u: f32, v: f32) -> [f32; 2] {
        let span = self.world_span();
        [self.pos_x + u * span, self.pos_y - v * span]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TacticalZoneId {
    RadiantBase = 0,
    RadiantMidLane = 1,
    RadiantMainJungle = 2,
    RadiantMainFront = 3,
    RadiantSafeBack = 4,
    RadiantSafeOuter = 5,
    RadiantTriangle = 6,
    RadiantOffLane = 7,
    RadiantOffOuter = 8,
    RadiantTormentor = 9,
    DireBase = 10,
    DireMidLane = 11,
    DireMainJungle = 12,
    DireMainFront = 13,
    DireSafeBack = 14,
    DireSafeOuter = 15,
    DireTriangle = 16,
    DireOffLane = 17,
    DireOffOuter = 18,
    DireTormentor = 19,
    TopRiverRoshan = 20,
    TopPowerRune = 21,
    MidRiver = 22,
    BotPowerRune = 23,
    BotRiverRoshan = 24,
    TopLaneMidpoint = 25,
    BotLaneMidpoint = 26,
    RiverFloodedMid = 27,
    RiverFloodedBot = 28,
}

impl TacticalZoneId {
    pub const COUNT: usize = 29;
    pub const ALL: [TacticalZoneId; Self::COUNT] = [
        Self::RadiantBase,
        Self::RadiantMidLane,
        Self::RadiantMainJungle,
        Self::RadiantMainFront,
        Self::RadiantSafeBack,
        Self::RadiantSafeOuter,
        Self::RadiantTriangle,
        Self::RadiantOffLane,
        Self::RadiantOffOuter,
        Self::RadiantTormentor,
        Self::DireBase,
        Self::DireMidLane,
        Self::DireMainJungle,
        Self::DireMainFront,
        Self::DireSafeBack,
        Self::DireSafeOuter,
        Self::DireTriangle,
        Self::DireOffLane,
        Self::DireOffOuter,
        Self::DireTormentor,
        Self::TopRiverRoshan,
        Self::TopPowerRune,
        Self::MidRiver,
        Self::BotPowerRune,
        Self::BotRiverRoshan,
        Self::TopLaneMidpoint,
        Self::BotLaneMidpoint,
        Self::RiverFloodedMid,
        Self::RiverFloodedBot,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(idx: usize) -> Option<Self> {
        Self::ALL.get(idx).copied()
    }

    pub fn zh_name(self) -> &'static str {
        match self {
            Self::RadiantBase => "天辉高地",
            Self::RadiantMidLane => "天辉中路",
            Self::RadiantMainJungle => "天辉内野",
            Self::RadiantMainFront => "天辉前野",
            Self::RadiantSafeBack => "天辉下后野",
            Self::RadiantSafeOuter => "天辉下外野",
            Self::RadiantTriangle => "天辉三角区",
            Self::RadiantOffLane => "天辉上路",
            Self::RadiantOffOuter => "天辉西外野",
            Self::RadiantTormentor => "天辉东南角",
            Self::DireBase => "夜魇高地",
            Self::DireMidLane => "夜魇中路",
            Self::DireMainJungle => "夜魇内野",
            Self::DireMainFront => "夜魇前野",
            Self::DireSafeBack => "夜魇上后野",
            Self::DireSafeOuter => "夜魇上外野",
            Self::DireTriangle => "夜魇三角区",
            Self::DireOffLane => "夜魇下路",
            Self::DireOffOuter => "夜魇东外野",
            Self::DireTormentor => "夜魇西北角",
            Self::TopRiverRoshan => "上肉山河道",
            Self::TopPowerRune => "上符点河道",
            Self::MidRiver => "中路河道",
            Self::BotPowerRune => "下符点河道",
            Self::BotRiverRoshan => "下肉山河道",
            Self::TopLaneMidpoint => "上路交战线",
            Self::BotLaneMidpoint => "下路交战线",
            Self::RiverFloodedMid => "上河两栖野",
            Self::RiverFloodedBot => "下河两栖野",
        }
    }

    pub fn owner_side(self) -> Option<Side> {
        match self {
            Self::RadiantBase
            | Self::RadiantMidLane
            | Self::RadiantMainJungle
            | Self::RadiantMainFront
            | Self::RadiantSafeBack
            | Self::RadiantSafeOuter
            | Self::RadiantTriangle
            | Self::RadiantOffLane
            | Self::RadiantOffOuter
            | Self::RadiantTormentor => Some(Side::Radiant),
            Self::DireBase
            | Self::DireMidLane
            | Self::DireMainJungle
            | Self::DireMainFront
            | Self::DireSafeBack
            | Self::DireSafeOuter
            | Self::DireTriangle
            | Self::DireOffLane
            | Self::DireOffOuter
            | Self::DireTormentor => Some(Side::Dire),
            _ => None,
        }
    }

    pub fn is_base(self) -> bool {
        matches!(self, Self::RadiantBase | Self::DireBase)
    }

    pub fn is_main_jungle(self) -> bool {
        matches!(
            self,
            Self::RadiantMainJungle
                | Self::RadiantMainFront
                | Self::RadiantSafeBack
                | Self::DireMainJungle
                | Self::DireMainFront
                | Self::DireSafeBack
        )
    }

    pub fn is_contested_river(self) -> bool {
        matches!(
            self,
            Self::TopRiverRoshan
                | Self::TopPowerRune
                | Self::MidRiver
                | Self::BotPowerRune
                | Self::BotRiverRoshan
        )
    }

    pub fn is_river_or_mid(self) -> bool {
        self.is_contested_river() || matches!(self, Self::RadiantMidLane | Self::DireMidLane)
    }

    pub fn is_outer_lane(self) -> bool {
        matches!(
            self,
            Self::RadiantSafeOuter
                | Self::RadiantOffLane
                | Self::RadiantOffOuter
                | Self::DireSafeOuter
                | Self::DireOffLane
                | Self::DireOffOuter
                | Self::TopLaneMidpoint
                | Self::BotLaneMidpoint
        )
    }

    pub fn is_flooded_river(self) -> bool {
        matches!(self, Self::RiverFloodedMid | Self::RiverFloodedBot)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CampTier {
    Small,
    Medium,
    Large,
    Ancient,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CampOrigin {
    RadiantHome,
    DireHome,
    Flooded { max_tier: CampTier },
    Ancient,
}

fn default_avg_creep_count() -> f32 {
    3.0
}

fn default_pull_second() -> u8 {
    54
}

pub const MAP_GEOMETRY_SCHEMA_VERSION: u32 = 4;

/// GridNav cell state packed 2 bits per cell (`maps/dota.gnv` + `maps/dota.trm`).
pub const GRIDNAV_CELL_HARD_BLOCKED: u8 = 0;
pub const GRIDNAV_CELL_WALKABLE: u8 = 1;
pub const GRIDNAV_CELL_TREE: u8 = 2;
pub const GRIDNAV_CELL_CLIFF: u8 = 3;

/// Compact `7.42a` Dota 2 GridNav (`maps/dota.gnv` + `maps/dota.trm`) walkability grid and
/// precomputed All-Pairs Shortest Path (APSP) navigation tables.
///
/// Sourced exclusively from the local installed `7.42a` `maps/dota.vpk` (Valve Source 2
/// `GridNavFile` magic `0xFADEBEAD` + `trmp` tree map).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridNavData742a {
    pub patch: String,
    pub edge_size: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub width: u32,
    pub height: u32,
    pub min_x: i32,
    pub min_y: i32,
    pub tree_count: u32,
    /// Base64 of 2-bit packed terrain states (`width * height` cells, 4 cells/byte LSB-first).
    pub cells_2bit_b64: String,
    /// Canonical walkable navigation anchor world positions (camps, objectives, towers,
    /// lane spline samples, zone hubs).
    pub anchors_world: Vec<[f32; 2]>,
    /// Base64 of little-endian `u16` `N x N` exact real walking distances (world units; `u16::MAX` = unreachable).
    pub walk_dist_b64: String,
    /// Base64 of little-endian `u16` `N x N` terrain-crossing / blink distances (world units).
    pub blink_dist_b64: String,
    /// Base64 of little-endian `u32` `N x N` bitmask (`0..29` = `TacticalZoneId`) of tactical zones
    /// traversed along the exact GridNav walking shortest path between anchors.
    pub walk_corridor_zones_b64: String,
}

impl GridNavData742a {
    pub fn validate_patch(&self) -> Result<(), String> {
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "GridNav 版本不匹配: 要求 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        if self.width == 0 || self.height == 0 || self.edge_size <= 0.0 {
            return Err("GridNav 维度或边长无效".to_string());
        }
        Ok(())
    }

    pub fn pack_cells_2bit(cells: &[u8]) -> String {
        let mut packed = Vec::with_capacity(cells.len().div_ceil(4));
        for chunk in cells.chunks(4) {
            let mut b = 0u8;
            for (i, &c) in chunk.iter().enumerate() {
                b |= (c & 0x03) << (i * 2);
            }
            packed.push(b);
        }
        encode_base64(&packed)
    }

    pub fn unpack_cells_2bit(&self) -> Option<Vec<u8>> {
        let total = (self.width as usize).checked_mul(self.height as usize)?;
        let raw = decode_base64(&self.cells_2bit_b64)?;
        if raw.len() < total.div_ceil(4) {
            return None;
        }
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let byte = raw[i >> 2];
            out.push((byte >> ((i & 3) * 2)) & 0x03);
        }
        Some(out)
    }

    pub fn pack_u16_le(vals: &[u16]) -> String {
        let mut buf = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        encode_base64(&buf)
    }

    pub fn unpack_u16_le(b64: &str, expected_len: usize) -> Option<Vec<u16>> {
        let raw = decode_base64(b64)?;
        if raw.len() != expected_len.checked_mul(2)? {
            return None;
        }
        let mut out = Vec::with_capacity(expected_len);
        for pair in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([pair[0], pair[1]]));
        }
        Some(out)
    }

    pub fn pack_u32_le(vals: &[u32]) -> String {
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        encode_base64(&buf)
    }

    pub fn unpack_u32_le(b64: &str, expected_len: usize) -> Option<Vec<u32>> {
        let raw = decode_base64(b64)?;
        if raw.len() != expected_len.checked_mul(4)? {
            return None;
        }
        let mut out = Vec::with_capacity(expected_len);
        for quad in raw.chunks_exact(4) {
            out.push(u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
        }
        Some(out)
    }
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeutralCampAnchor {
    pub entity_name: String,
    pub world_x: f32,
    pub world_y: f32,
    pub uv: [f32; 2],
    pub base_tier: CampTier,
    pub origin: CampOrigin,
    pub zone_id: TacticalZoneId,
    /// 0-minute expected camp gold derived from 7.42a `npc_units.txt` Home Jungle rosters.
    pub base_expected_gold: f32,
    /// 0-minute expected camp XP derived from 7.42a `npc_units.txt` Home Jungle rosters.
    pub base_expected_xp: f32,
    /// Average creep count per spawn in 7.42a (used for per-cycle bounty scaling).
    #[serde(default = "default_avg_creep_count")]
    pub avg_creep_count: f32,
    /// Recommended stack-pull start second within the minute (53..=55).
    #[serde(default = "default_pull_second")]
    pub pull_second: u8,
}

impl NeutralCampAnchor {
    /// Computes effective 7.42a camp tier at `clock_secs`, accounting for Flooded camp evolution
    /// (every 15 minutes up to camp-specific `max_tier`).
    pub fn effective_tier(&self, clock_secs: i32) -> CampTier {
        match self.origin {
            CampOrigin::Flooded { max_tier } => {
                let upgrades = (clock_secs.max(0) / 900) as usize; // 15:00 / 30:00 evolution steps
                let base_rank = tier_rank(self.base_tier);
                let cap_rank = tier_rank(max_tier);
                rank_to_tier((base_rank + upgrades).min(cap_rank))
            }
            _ => self.base_tier,
        }
    }

    /// Computes 7.42a scaled gold & XP bounty at `clock_secs`.
    /// 7.42 invariant: neutral bounty upgrades every 7:30 by alternating +1 min and +1 max
    /// (+0.5 mean gold per creep per cycle) and +4 XP per cycle.
    pub fn expected_bounty_at(&self, clock_secs: i32, avg_creeps_in_camp: f32) -> (f32, f32) {
        let cycles = (clock_secs.max(0) / 450) as f32; // every 7:30
        let tier_mult = match (self.base_tier, self.effective_tier(clock_secs)) {
            (a, b) if a == b => 1.0,
            (CampTier::Small, CampTier::Medium) => 1.38,
            (CampTier::Small, CampTier::Large) => 1.75,
            (CampTier::Medium, CampTier::Large) => 1.32,
            (CampTier::Medium, CampTier::Ancient) => 2.10,
            (CampTier::Large, CampTier::Ancient) => 1.65,
            _ => 1.25,
        };
        // Alternating +1 min / +1 max per upgrade cycle => +0.5 avg gold per creep per cycle.
        let gold_bonus = cycles * 0.5 * avg_creeps_in_camp;
        let xp_bonus = cycles * 4.0 * avg_creeps_in_camp;
        (
            self.base_expected_gold * tier_mult + gold_bonus,
            self.base_expected_xp * tier_mult + xp_bonus,
        )
    }
}

fn tier_rank(t: CampTier) -> usize {
    match t {
        CampTier::Small => 0,
        CampTier::Medium => 1,
        CampTier::Large => 2,
        CampTier::Ancient => 3,
    }
}

fn rank_to_tier(r: usize) -> CampTier {
    match r {
        0 => CampTier::Small,
        1 => CampTier::Medium,
        2 => CampTier::Large,
        _ => CampTier::Ancient,
    }
}

/// 7.42a lane creep wave expected gold (4+ creeps + flagbearer every 2nd wave; melee & flagbearer scale every 7:30).
pub fn lane_wave_expected_gold_742a(clock_secs: i32) -> f32 {
    let cycles = (clock_secs.max(0) / 450) as f32;
    let extra_melee = if clock_secs >= 2700 {
        3.0
    } else if clock_secs >= 1800 {
        2.0
    } else if clock_secs >= 900 {
        1.0
    } else {
        0.0
    };
    let melee_cnt = 3.0 + extra_melee;
    let melee_gold = 36.5 + cycles * 1.0;
    // In 7.42a the 7:30 neutral-style lane bounty upgrade applies to melee creeps and the
    // flagbearer bonus. Ranged creep bounty stays at its current value and must not be given a
    // second, independent scaling curve.
    let ranged_gold = 47.5;
    // Flagbearer spawns every odd minute from 2:00 onward (50% of waves) and grants its team-wide
    // 1500 AoE bonus. The half-wave average follows the melee bounty upgrade.
    let flagbearer_avg_bonus = if clock_secs >= 120 {
        0.5 * (melee_gold * 0.9)
    } else {
        0.0
    };
    melee_cnt * melee_gold + ranged_gold + flagbearer_avg_bonus
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TowerAnchor {
    pub entity_name: String,
    pub side: Side,
    /// 0 = top, 1 = mid, 2 = bot, 3 = ancient/tier4
    pub lane: u8,
    pub tier: u8,
    pub world_x: f32,
    pub world_y: f32,
    pub uv: [f32; 2],
    pub zone_id: TacticalZoneId,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectiveAnchor {
    pub kind: String,
    pub entity_name: String,
    pub world_x: f32,
    pub world_y: f32,
    pub uv: [f32; 2],
    pub zone_id: TacticalZoneId,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZoneEdge {
    pub to: TacticalZoneId,
    pub walk_distance: f32,
    pub via_twin_gate: bool,
    pub twin_gate_channel_sec: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TacticalZone {
    pub id: TacticalZoneId,
    pub zh_name: String,
    pub owner_side: Option<Side>,
    pub center_world: [f32; 2],
    pub center_uv: [f32; 2],
    pub radius_world: f32,
    pub tower_names: Vec<String>,
    pub camp_indices: Vec<usize>,
    pub is_dead_lane_for: Option<Side>,
    pub edges: Vec<ZoneEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapGeometry742a {
    pub patch: String,
    #[serde(default)]
    pub schema_version: u32,
    pub source_map_vpk_len: u64,
    pub source_map_vpk_mtime: u64,
    pub overview: MapOverviewBounds,
    pub towers: Vec<TowerAnchor>,
    pub camps: Vec<NeutralCampAnchor>,
    pub objectives: Vec<ObjectiveAnchor>,
    /// Lane creep path_corner polylines: [top, mid, bot] in world coordinates (Radiant -> Dire).
    pub lane_splines: [Vec<[f32; 2]>; 3],
    pub zones: Vec<TacticalZone>,
    /// Exact 7.42a hero base move speeds extracted from `scripts/npc/heroes/*.txt` (`hero_id -> ms`).
    #[serde(default)]
    pub hero_move_speeds: HashMap<u32, f32>,
    /// Native `7.42a` GridNav (`maps/dota.gnv` + `maps/dota.trm`) walkability & precomputed APSP.
    #[serde(default)]
    pub grid_nav: Option<GridNavData742a>,
}

impl MapGeometry742a {
    pub fn validate_patch(&self) -> Result<(), String> {
        if self.patch != TARGET_DOTA_PATCH {
            return Err(format!(
                "地图数据版本校验失败: 要求 {}, 实际 {}",
                TARGET_DOTA_PATCH, self.patch
            ));
        }
        self.overview.validate_patch()?;
        if let Some(ref gn) = self.grid_nav {
            gn.validate_patch()?;
        }
        if self.zones.len() != TacticalZoneId::COUNT {
            return Err(format!(
                "战术分区数量异常: 期望 {}, 实际 {}",
                TacticalZoneId::COUNT,
                self.zones.len()
            ));
        }
        Ok(())
    }

    /// Validates the minimum source coverage required by the live tactical models.
    pub fn validate_source_quality(&self) -> Result<(), String> {
        self.validate_patch()?;
        if self.towers.len() < 18 {
            return Err(format!(
                "7.42a 地图塔楼实体不完整: 至少需要 18 个, 实际 {}",
                self.towers.len()
            ));
        }
        for side in [Side::Radiant, Side::Dire] {
            for lane in 0..3u8 {
                for tier in 1..=2u8 {
                    if !self
                        .towers
                        .iter()
                        .any(|t| t.side == side && t.lane == lane && t.tier == tier)
                    {
                        return Err(format!(
                            "7.42a 地图缺少 {:?} lane={} T{} 塔楼实体",
                            side, lane, tier
                        ));
                    }
                }
            }
        }
        if self.camps.len() < 24 {
            return Err(format!(
                "7.42a 中立营地实体不完整: 至少需要 24 个, 实际 {}",
                self.camps.len()
            ));
        }
        if self.lane_splines.iter().any(|s| s.len() < 4) {
            return Err("7.42a lane path_corner spline 不完整，拒绝使用塔楼连线代替".to_string());
        }
        Ok(())
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let geom: Self =
            serde_json::from_str(text).map_err(|e| format!("解析 7.42a 地图 JSON 失败: {e}"))?;
        geom.validate_patch()?;
        Ok(geom)
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("读取地图文件 {} 失败: {e}", path.display()))?;
        let geom = Self::from_json_str(&text)?;
        geom.validate_source_quality()?;
        Ok(geom)
    }

    /// Maps any Dota 2 world position to its nearest tactical zone.
    pub fn locate_zone(&self, world_x: f32, world_y: f32) -> TacticalZoneId {
        let mut best_id = TacticalZoneId::MidRiver;
        let mut best_d2 = f32::MAX;
        for z in &self.zones {
            let dx = world_x - z.center_world[0];
            let dy = world_y - z.center_world[1];
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = z.id;
            }
        }
        best_id
    }

    /// Returns the 12 outer towers (Tier 1 & Tier 2 across top/mid/bot for both sides).
    pub fn outer_towers(&self) -> Vec<&TowerAnchor> {
        self.towers
            .iter()
            .filter(|t| t.tier == 1 || t.tier == 2)
            .collect()
    }
}
