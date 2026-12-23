//! Shared runtime-agnostic domain types for the `7.42a` tactical core.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Strictly enforced Dota 2 patch baseline for map geometry, neutral camps, and creep rules.
/// Legacy map/camp datasets from older patches must never be loaded or hardcoded.
pub const TARGET_DOTA_PATCH: &str = "7.42a";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Position {
    Safe = 1,
    Mid = 2,
    Off = 3,
    SoftSupport = 4,
    HardSupport = 5,
}

impl Position {
    pub const ALL: [Position; 5] = [
        Position::Safe,
        Position::Mid,
        Position::Off,
        Position::SoftSupport,
        Position::HardSupport,
    ];

    pub fn pos_id(self) -> u8 {
        self as u8
    }

    pub fn index(self) -> usize {
        (self as usize) - 1
    }

    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Position::Safe),
            1 => Some(Position::Mid),
            2 => Some(Position::Off),
            3 => Some(Position::SoftSupport),
            4 => Some(Position::HardSupport),
            _ => None,
        }
    }

    pub fn from_pos_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Position::Safe),
            2 => Some(Position::Mid),
            3 => Some(Position::Off),
            4 => Some(Position::SoftSupport),
            5 => Some(Position::HardSupport),
            _ => None,
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Position::Safe => "优势路",
            Position::Mid => "中路",
            Position::Off => "劣势路",
            Position::SoftSupport => "辅助",
            Position::HardSupport => "纯辅助",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Radiant,
    Dire,
}

impl Side {
    pub fn opposite(self) -> Self {
        match self {
            Side::Radiant => Side::Dire,
            Side::Dire => Side::Radiant,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TacticalHudMode {
    #[default]
    Farm,
    Hunt,
    Hidden,
}

/// Pure hero-name lookup abstraction so `rosh-core` has zero dependency on desktop `HeroDb`/images.
pub trait HeroNameResolver {
    fn hero_name(&self, hero_id: u32) -> String;
}

impl HeroNameResolver for HashMap<u32, String> {
    fn hero_name(&self, hero_id: u32) -> String {
        self.get(&hero_id)
            .cloned()
            .unwrap_or_else(|| format!("#{}", hero_id))
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FallbackHeroNames;

impl HeroNameResolver for FallbackHeroNames {
    fn hero_name(&self, hero_id: u32) -> String {
        format!("#{}", hero_id)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SelfLiveHeroState {
    /// Valve GSI's local hero ID, used to load the exact 7.42a base movement speed.
    pub hero_id: Option<u32>,
    pub level: u8,
    pub xpos: f32,
    pub ypos: f32,
    pub has_pos: bool,
    pub alive: bool,
    pub respawn_seconds: u16,
    pub health_percent: u8,
    pub mana_percent: u8,
    pub last_hits: u32,
    pub denies: u32,
    pub gpm: u32,
    pub xpm: u32,
    pub has_bkb: bool,
    pub has_dispel: bool,
    pub has_escape_item: bool,
    pub aghanims_scepter: bool,
    pub aghanims_shard: bool,
    pub tp_ready: bool,
    pub tp_cooldown: u16,
    pub ultimate_ready: bool,
    pub inventory_slugs: Vec<String>,
    /// Active learned ability levels (`ability_name -> level`), used for farming speed modeling.
    pub ability_levels: HashMap<String, u8>,
}

#[derive(Debug, Clone, Default)]
pub struct LiveMapClockState {
    pub clock_time: i32,
    pub paused: bool,
    pub daytime: bool,
    pub nightstalker_night: bool,
    pub roshan_state: String,
    pub radiant_ward_purchase_cd: u16,
    pub dire_ward_purchase_cd: u16,
    /// `building_entity_name -> (health, max_health)`. In live player mode Valve populates
    /// friendly buildings; in replay/spectator mode both teams are populated.
    pub building_hp: HashMap<String, (u32, u32)>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct SpectatorHeroTruth {
    pub hero_id: u32,
    pub side: Option<Side>,
    /// Visual team slot index `0..5` derived from Valve GSI `player0..player9`.
    pub slot_index: Option<u8>,
    pub xpos: f32,
    pub ypos: f32,
    pub alive: bool,
    pub level: u8,
    pub item_slugs: Vec<String>,
    /// True when Valve GSI marks this hero as the currently selected/focused unit in spectator mode.
    pub selected_unit: bool,
    /// Full live-hero state parsed from spectator GSI so the farming route planner can preview
    /// routes for the focused hero during Watch Live / Replay sessions without touching live play.
    pub live_state: SelfLiveHeroState,
}

/// Populated exclusively when Valve GSI sends spectator/replay payloads (`hero.team2`/`team3`).
/// Used by the offline Replay Ground-Truth Benchmark and optional spectator farming-route preview;
/// always empty in live player matches.
#[derive(Debug, Clone, Default)]
pub struct SpectatorGroundTruth {
    pub is_spectator_payload: bool,
    pub heroes: HashMap<u32, SpectatorHeroTruth>,
}

impl SpectatorGroundTruth {
    /// Returns the public hero IDs belonging to `side`, ordered by their visual top-bar slot.
    /// Does not expose any fog-of-war coordinates.
    pub fn team_hero_ids(&self, side: Side) -> Vec<u32> {
        if !self.is_spectator_payload {
            return Vec::new();
        }
        let mut members: Vec<(u8, u32)> = self
            .heroes
            .values()
            .filter(|h| h.side == Some(side) && h.hero_id > 0)
            .map(|h| (h.slot_index.unwrap_or(u8::MAX), h.hero_id))
            .collect();
        members.sort_by_key(|&(slot, hid)| (slot, hid));
        let mut out = Vec::with_capacity(5);
        for (_, hid) in members {
            if !out.contains(&hid) && out.len() < 5 {
                out.push(hid);
            }
        }
        out
    }

    /// Maps visual top-bar slots `0..5` to their public hero IDs on `side`.
    pub fn team_slot_ids(&self, side: Side) -> [Option<u32>; 5] {
        let mut slots = [None; 5];
        if !self.is_spectator_payload {
            return slots;
        }
        let mut overflow = Vec::new();
        let mut members: Vec<(Option<u8>, u32)> = self
            .heroes
            .values()
            .filter(|h| h.side == Some(side) && h.hero_id > 0)
            .map(|h| (h.slot_index, h.hero_id))
            .collect();
        members.sort_by_key(|&(slot, hid)| (slot.unwrap_or(u8::MAX), hid));
        for (slot_opt, hid) in members {
            if let Some(idx) = slot_opt.map(|s| s as usize).filter(|&i| i < 5) {
                if slots[idx].is_none() {
                    slots[idx] = Some(hid);
                    continue;
                }
            }
            overflow.push(hid);
        }
        for hid in overflow {
            if let Some(empty) = slots.iter_mut().find(|s| s.is_none()) {
                *empty = Some(hid);
            }
        }
        slots
    }

    /// Selects a hero to preview in Watch Live / Replay mode:
    /// 1. Explicit `selected_unit == true` hero (clicked or Player Perspective in Dota 2).
    /// 2. Alive hero nearest the minimap camera viewport box (with hysteresis on `prev_hero_id`).
    /// 3. Previously focused alive hero, or highest-farm alive core on `preferred_side`.
    pub fn resolve_preview_hero(
        &self,
        camera_world: Option<[f32; 2]>,
        preferred_side: Side,
        prev_hero_id: Option<u32>,
    ) -> Option<(u32, Side, SelfLiveHeroState)> {
        if !self.is_spectator_payload || self.heroes.is_empty() {
            return None;
        }
        let to_tuple = |h: &SpectatorHeroTruth| -> Option<(u32, Side, SelfLiveHeroState)> {
            let side = h.side?;
            if !h.live_state.has_pos {
                return None;
            }
            Some((h.hero_id, side, h.live_state.clone()))
        };

        // 1. Explicit spectator selection / Player Perspective
        let mut selected: Vec<&SpectatorHeroTruth> = self
            .heroes
            .values()
            .filter(|h| h.selected_unit && h.live_state.has_pos && h.side.is_some())
            .collect();
        selected.sort_by_key(|h| h.hero_id);
        if let Some(sel) = selected.first() {
            return to_tuple(sel);
        }

        // 2. Minimap camera viewport proximity (with hysteresis to avoid jitter when heroes cross)
        let dist2 = |a: [f32; 2], b: [f32; 2]| -> f32 {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            dx * dx + dy * dy
        };
        if let Some(cam) = camera_world {
            if let Some(prev_id) = prev_hero_id {
                if let Some(prev_h) = self.heroes.get(&prev_id) {
                    if prev_h.alive
                        && prev_h.live_state.has_pos
                        && dist2([prev_h.xpos, prev_h.ypos], cam) <= 2400.0 * 2400.0
                    {
                        if let Some(res) = to_tuple(prev_h) {
                            return Some(res);
                        }
                    }
                }
            }
            let closest = self
                .heroes
                .values()
                .filter(|h| h.alive && h.live_state.has_pos && h.side.is_some())
                .map(|h| (h, dist2([h.xpos, h.ypos], cam)))
                .filter(|(_, d2)| *d2 <= 2800.0 * 2800.0)
                .min_by(|a, b| {
                    a.1.total_cmp(&b.1)
                        .then_with(|| a.0.hero_id.cmp(&b.0.hero_id))
                });
            if let Some((h, _)) = closest {
                return to_tuple(h);
            }
        }

        // 3. Keep previous alive hero if camera panned away briefly
        if let Some(prev_id) = prev_hero_id {
            if let Some(prev_h) = self.heroes.get(&prev_id) {
                if prev_h.alive && prev_h.live_state.has_pos {
                    if let Some(res) = to_tuple(prev_h) {
                        return Some(res);
                    }
                }
            }
        }

        // 4. Highest-farm alive hero on preferred_side (or either team)
        let farm_rank = |h: &SpectatorHeroTruth| -> u32 {
            h.live_state
                .last_hits
                .saturating_mul(2)
                .saturating_add(h.live_state.gpm / 10)
                .saturating_add((h.level as u32).saturating_mul(8))
        };
        let pick_best = |side_filter: Option<Side>| -> Option<&SpectatorHeroTruth> {
            self.heroes
                .values()
                .filter(|h| {
                    h.alive
                        && h.live_state.has_pos
                        && h.side.is_some()
                        && side_filter.map(|sf| h.side == Some(sf)).unwrap_or(true)
                })
                .max_by(|a, b| {
                    farm_rank(a)
                        .cmp(&farm_rank(b))
                        .then_with(|| b.hero_id.cmp(&a.hero_id))
                })
        };
        pick_best(Some(preferred_side))
            .or_else(|| pick_best(None))
            .and_then(to_tuple)
    }
}
