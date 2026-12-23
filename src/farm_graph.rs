//! Node-level `7.42a` farming navigation graph with Twin Gate shortcuts and terrain detour costs.
//!
//! Built directly from extracted `MapGeometry742a` entities (zero legacy hardcoded coordinates).

use crate::config::Side;
use crate::hero_farm_profile::HeroFarmProfile;
use crate::map_data::{CampOrigin, CampTier, MapGeometry742a, ObjectiveAnchor, TacticalZoneId};
use std::collections::HashMap;

/// Channel + step-out duration for traversing the `7.42a` Twin Gate (seconds).
pub const TWIN_GATE_CHANNEL_SECS: f32 = 3.5;
/// Standard Town Portal Scroll channel duration to a surviving allied tower (seconds).
pub const TP_TOWER_CHANNEL_SECS: f32 = 3.0;
/// Outpost TP channel duration (seconds).
pub const TP_OUTPOST_CHANNEL_SECS: f32 = 4.0;

#[derive(Debug, Clone, Copy)]
pub struct TpEstimate {
    pub total_secs: f32,
    pub tower_world: [f32; 2],
    pub tower_uv: [f32; 2],
    pub opportunity_cost_gold: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct TravelEstimate {
    pub travel_secs: f32,
    pub via_twin_gate: bool,
    /// Optional Twin Gate `(entry_uv, exit_uv)` when `via_twin_gate` is true, for route drawing.
    pub gate_uvs: Option<([f32; 2], [f32; 2])>,
}

#[derive(Debug, Clone)]
pub struct TwinGatePair {
    pub a_world: [f32; 2],
    pub a_uv: [f32; 2],
    pub b_world: [f32; 2],
    pub b_uv: [f32; 2],
}

#[derive(Debug, Clone)]
pub struct FarmNavGraph {
    pub twin_gates: Option<TwinGatePair>,
    pub lotus_pools: Vec<ObjectiveAnchor>,
    pub wisdom_shrines: Vec<ObjectiveAnchor>,
    pub bounty_runes: Vec<ObjectiveAnchor>,
    /// Extracted `7.42a` Mid-river Power/Water Rune spawners (2:00/4:00 Water, 6:00+ Power).
    pub power_runes: Vec<ObjectiveAnchor>,
    /// Extracted `7.42a` Triangle Outpost anchors (valid allied TP destination).
    pub outposts: Vec<ObjectiveAnchor>,
}

impl FarmNavGraph {
    pub fn from_geometry(geom: &MapGeometry742a) -> Self {
        let gates: Vec<&ObjectiveAnchor> = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "twin_gate")
            .collect();
        let twin_gates = if gates.len() >= 2 {
            // Pair the two furthest twin_gate anchors (portal1 & portal2)
            let g0 = gates[0];
            let g1 = gates
                .iter()
                .skip(1)
                .max_by(|a, b| {
                    let da = dist2d([g0.world_x, g0.world_y], [a.world_x, a.world_y]);
                    let db = dist2d([g0.world_x, g0.world_y], [b.world_x, b.world_y]);
                    da.total_cmp(&db)
                })
                .copied()
                .unwrap_or(gates[1]);
            Some(TwinGatePair {
                a_world: [g0.world_x, g0.world_y],
                a_uv: g0.uv,
                b_world: [g1.world_x, g1.world_y],
                b_uv: g1.uv,
            })
        } else {
            None
        };

        let lotus_pools = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "lotus_pool")
            .cloned()
            .collect();
        let wisdom_shrines = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "wisdom_shrine")
            .cloned()
            .collect();
        let bounty_runes = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "bounty_rune")
            .cloned()
            .collect();
        let power_runes = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "power_rune")
            .cloned()
            .collect();
        let outposts = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "outpost")
            .cloned()
            .collect();

        Self {
            twin_gates,
            lotus_pools,
            wisdom_shrines,
            bounty_runes,
            power_runes,
            outposts,
        }
    }

    /// Evaluates teleporting (TP Scroll or Boots of Travel) to a surviving allied tower or
    /// triangle outpost near `to` (typically a large safe cross-map lane creep wave).
    /// Returns `None` unless TP is ready, `to` is far (> 4500u & > 15s walk), and TP saves >= 6s.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_tp_to_point(
        &self,
        geom: &MapGeometry742a,
        ally_side: Side,
        from: [f32; 2],
        to: [f32; 2],
        profile: &HeroFarmProfile,
        tower_alive: &HashMap<String, bool>,
        tp_ready: bool,
    ) -> Option<TpEstimate> {
        if !tp_ready {
            return None;
        }
        let direct_dist = dist2d(from, to);
        if direct_dist < 4500.0 {
            return None;
        }
        let direct_secs = self.walk_secs(from, to, profile);
        if direct_secs <= 15.0 {
            return None;
        }

        let mut best: Option<TpEstimate> = None;
        let opp_cost = if profile.has_travel_boots {
            44.0
        } else {
            118.0
        };

        for t in &geom.towers {
            if t.side != ally_side || t.tier > 3 {
                continue;
            }
            if !tower_alive.get(&t.entity_name).copied().unwrap_or(true) {
                continue;
            }
            let anchor = [t.world_x, t.world_y];
            // Never TP to a tower you are already standing next to
            if dist2d(from, anchor) < 2800.0 {
                continue;
            }
            let walk_after = dist2d(anchor, to);
            if walk_after > 2900.0 {
                continue;
            }
            let total_secs = TP_TOWER_CHANNEL_SECS + self.walk_secs(anchor, to, profile);
            if total_secs + 6.0 < direct_secs
                && best.map(|b| total_secs < b.total_secs).unwrap_or(true)
            {
                best = Some(TpEstimate {
                    total_secs,
                    tower_world: anchor,
                    tower_uv: t.uv,
                    opportunity_cost_gold: opp_cost,
                });
            }
        }

        for op in &self.outposts {
            if op.zone_id.owner_side() != Some(ally_side) {
                continue;
            }
            let anchor = [op.world_x, op.world_y];
            if dist2d(from, anchor) < 2800.0 {
                continue;
            }
            let walk_after = dist2d(anchor, to);
            if walk_after > 2600.0 {
                continue;
            }
            let total_secs = TP_OUTPOST_CHANNEL_SECS + self.walk_secs(anchor, to, profile);
            if total_secs + 6.0 < direct_secs
                && best.map(|b| total_secs < b.total_secs).unwrap_or(true)
            {
                best = Some(TpEstimate {
                    total_secs,
                    tower_world: anchor,
                    tower_uv: op.uv,
                    opportunity_cost_gold: opp_cost,
                });
            }
        }

        best
    }

    /// Computes realistic travel time between any two world positions, automatically considering
    /// jungle tree/cliff detours AND the `7.42a` Twin Gate cross-map shortcut when faster.
    pub fn estimate_travel(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        profile: &HeroFarmProfile,
    ) -> TravelEstimate {
        let direct_secs = self.walk_secs(from, to, profile);
        let mut best = TravelEstimate {
            travel_secs: direct_secs,
            via_twin_gate: false,
            gate_uvs: None,
        };

        if let Some(ref tg) = self.twin_gates {
            // Only consider Twin Gate for authentic sidelane-corner rotations when ALREADY near
            // the entry gate AND the target is near the exit gate (never pull from mid/main jungle).
            if direct_secs > 16.0 {
                let d_from_a = dist2d(from, tg.a_world);
                let d_to_b = dist2d(tg.b_world, to);
                if d_from_a <= 1850.0 && d_to_b <= 3200.0 {
                    let d_ab = self.walk_secs(from, tg.a_world, profile)
                        + TWIN_GATE_CHANNEL_SECS
                        + self.walk_secs(tg.b_world, to, profile);
                    if d_ab + 5.0 < best.travel_secs {
                        best = TravelEstimate {
                            travel_secs: d_ab,
                            via_twin_gate: true,
                            gate_uvs: Some((tg.a_uv, tg.b_uv)),
                        };
                    }
                }
                let d_from_b = dist2d(from, tg.b_world);
                let d_to_a = dist2d(tg.a_world, to);
                if d_from_b <= 1850.0 && d_to_a <= 3200.0 {
                    let d_ba = self.walk_secs(from, tg.b_world, profile)
                        + TWIN_GATE_CHANNEL_SECS
                        + self.walk_secs(tg.a_world, to, profile);
                    if d_ba + 5.0 < best.travel_secs {
                        best = TravelEstimate {
                            travel_secs: d_ba,
                            via_twin_gate: true,
                            gate_uvs: Some((tg.b_uv, tg.a_uv)),
                        };
                    }
                }
            }
        }
        best
    }

    fn walk_secs(&self, from: [f32; 2], to: [f32; 2], profile: &HeroFarmProfile) -> f32 {
        let d = dist2d(from, to);
        if d <= 120.0 {
            return 0.4;
        }
        let detour = if d > 420.0 {
            profile.terrain_detour_factor
        } else {
            1.04
        };
        // Crossing the main river diagonal (x + y changes sign across mid-map) incurs ramp detour
        let s1 = from[0] + from[1];
        let s2 = to[0] + to[1];
        let river_crossing = s1 * s2 < 0.0 && s1.abs() > 700.0 && s2.abs() > 700.0 && d > 1200.0;
        let river_penalty = if river_crossing {
            if profile.can_cross_terrain {
                90.0
            } else {
                280.0
            }
        } else {
            0.0
        };
        ((d * detour + river_penalty) / profile.effective_move_speed.max(250.0)).max(0.5)
    }
}

/// Concise Chinese short name for a neutral camp (`7.42a` zone + effective tier), e.g. `"三角远古"`.
pub fn camp_short_label(zone_id: TacticalZoneId, tier: CampTier, origin: CampOrigin) -> String {
    let tier_zh = match tier {
        CampTier::Small => "小野",
        CampTier::Medium => "中野",
        CampTier::Large => "大野",
        CampTier::Ancient => "远古",
    };
    if matches!(origin, CampOrigin::Flooded { .. }) {
        return format!("两栖{tier_zh}");
    }
    let area = match zone_id {
        TacticalZoneId::RadiantMainJungle | TacticalZoneId::DireMainJungle => "主野",
        TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle => "三角",
        TacticalZoneId::RadiantSafeOuter | TacticalZoneId::DireSafeOuter => "优外",
        TacticalZoneId::RadiantOffOuter | TacticalZoneId::DireOffOuter => "劣外",
        TacticalZoneId::RadiantTormentor | TacticalZoneId::DireTormentor => "魔方",
        TacticalZoneId::TopRiverRoshan | TacticalZoneId::BotRiverRoshan => "河道",
        TacticalZoneId::RiverFloodedMid => "两栖",
        TacticalZoneId::TopLaneMidpoint => "上路",
        TacticalZoneId::BotLaneMidpoint => "下路",
        _ => "野区",
    };
    format!("{area}{tier_zh}")
}

pub fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TARGET_DOTA_PATCH;
    use crate::gsi::SelfLiveHeroState;
    use crate::map_data::{MapOverviewBounds, TacticalZone, MAP_GEOMETRY_SCHEMA_VERSION};
    use std::collections::{HashMap, VecDeque};

    #[test]
    fn twin_gate_shortcut_beats_cross_map_walk_for_opposite_sidelanes() {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -9472.0,
            pos_y: 9472.0,
            scale: 18.5,
            overview_res: 1024.0,
        };
        let zones = TacticalZoneId::ALL
            .iter()
            .map(|&id| TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: [0.0, 0.0],
                center_uv: [0.5, 0.5],
                radius_world: 1800.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges: Vec::new(),
            })
            .collect();
        // Exact 7.42a Twin Gate anchors
        let objectives = vec![
            ObjectiveAnchor {
                kind: "twin_gate".to_string(),
                entity_name: "npc_dota_portal1".to_string(),
                world_x: -2828.6,
                world_y: 8462.5,
                uv: overview.world_to_uv(-2828.6, 8462.5),
                zone_id: TacticalZoneId::DireSafeOuter,
            },
            ObjectiveAnchor {
                kind: "twin_gate".to_string(),
                entity_name: "npc_dota_portal2".to_string(),
                world_x: 2802.0,
                world_y: -8448.8,
                uv: overview.world_to_uv(2802.0, -8448.8),
                zone_id: TacticalZoneId::RadiantSafeOuter,
            },
        ];
        let geom = MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers: Vec::new(),
            camps: Vec::new(),
            objectives,
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::new(),
        };
        let nav = FarmNavGraph::from_geometry(&geom);
        let hero = SelfLiveHeroState {
            level: 10,
            alive: true,
            inventory_slugs: vec!["power_treads".to_string()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(None, &geom, &hero, &VecDeque::new());

        // Radiant bot safelane camp -> Dire top safelane camp should take Twin Gate!
        let est = nav.estimate_travel([3400.0, -7800.0], [-3600.0, 7900.0], &profile);
        assert!(est.via_twin_gate, "expected Twin Gate cross-map shortcut");
        assert!(
            est.travel_secs < 16.0,
            "expected fast gate transit, got {:.1}s",
            est.travel_secs
        );

        // Nearby walk should NOT use Twin Gate
        let local = nav.estimate_travel([180.0, -5200.0], [-1450.0, -3350.0], &profile);
        assert!(!local.via_twin_gate);
    }
}
