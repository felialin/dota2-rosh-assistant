#!/usr/bin/env python3
"""Shared Dota 2 7.42a constants, map geometry loader, hero IDs, and GBDT export utilities.

Strictly enforces Dota 2 7.42a (`game_build >= 7045`, `"patch": "7.42a"`).
Zero external dependencies beyond stdlib + numpy; pure-Rust GbdtTree export parity matches
`crates/rosh-core/src/fog_model.rs::GbdtTree`.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TARGET_PATCH = "7.42a"
MIN_GAME_BUILD = 7045
N_ZONES = 29

# Single source of truth for the 10 pinned unseen 7.42a CI golden test matches.
SPLITS_PATH = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "splits_7.42a.json"


def _load_pinned_heldout_match_ids() -> frozenset[int]:
    data = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    if data.get("patch") != TARGET_PATCH:
        raise ValueError(
            f"splits_7.42a.json patch mismatch: expected {TARGET_PATCH}, got {data.get('patch')}"
        )
    ids = frozenset(int(x) for x in data["pinned_held_out_match_ids"])
    if not ids:
        raise ValueError("splits_7.42a.json has empty pinned_held_out_match_ids")
    return ids


PINNED_HELDOUT_MATCH_IDS = _load_pinned_heldout_match_ids()

# Canonical 58-dim zero-skew terminal value feature vector (all computable in <0.05ms in rosh-core)
FARM_VALUE_FEATURE_NAMES: List[str] = [
    # --- Clock & 7.42a cycle (0..5) ---
    "clock_norm",
    "secs_to_spawn_norm",
    "minute_phase_sin",
    "minute_phase_cos",
    "power_rune_urgency",
    # --- Causal hero state & 7.42a archetype priors (5..17) ---
    "hero_level_norm",
    "hero_level_vs_clock",
    "hero_hp_frac",
    "hero_base_ms_norm",
    "hero_arch_mult",
    "hero_can_cross_terrain",
    "hero_is_ancient_stack",
    "hero_is_terrain_mobility",
    "hero_is_tempo_mid",
    "hero_lh_per_min_norm",
    "hero_nw_per_min_norm",
    "hero_past60_gold_norm",
    # --- Side-symmetric map coordinates (17..23) ---
    "sym_x",
    "sym_y",
    "diag_depth",
    "wing_pos",
    "dist_own_base_norm",
    "dist_enemy_base_norm",
    # --- 7.42a local neutral camp availability & value potential (23..37) ---
    "avail_camp_gold_1200",
    "avail_camp_gold_1800",
    "avail_camp_gold_3000",
    "avail_camp_count_2400",
    "avail_large_ancient_gold_2400",
    "next_min_camp_gold_2400",
    "camp_gold_x_respawn_urgency",
    "dist_nearest_avail_camp_norm",
    "dist_nearest_ancient_norm",
    "avail_ancient_in_2200",
    "avail_flooded_gold_2400",
    "ally_side_camp_gold_2400",
    "enemy_side_camp_gold_2400",
    "ally_jungle_cleared_frac",
    # --- 7.42a lane wave & map objective geometry (37..46) ---
    "dist_nearest_lane_norm",
    "dist_safe_lane_norm",
    "dist_mid_lane_norm",
    "dist_off_lane_norm",
    "dist_nearest_enemy_wave_norm",
    "enemy_wave_creeps_2000",
    "enemy_wave_creeps_3200",
    "dist_nearest_twin_gate_norm",
    "dist_nearest_power_rune_norm",
    # --- Tactical zone semantics, map control, ally competition & threat (46..58) ---
    "zone_is_ally_side",
    "zone_is_enemy_side",
    "zone_is_triangle",
    "zone_is_main_jungle",
    "zone_is_river_or_mid",
    "zone_is_outer_lane",
    "ally_towers_alive_norm",
    "enemy_towers_alive_norm",
    "nearest_ally_tower_dist_norm",
    "ally_nearby_competition",
    "local_enemy_pressure",
    "heuristic_end_potential_norm",
]

# Indices for spatial-only / position-contrast diagnostics (excluding global hero farm pace)
SPATIAL_FEATURE_INDICES: List[int] = [
    i
    for i, name in enumerate(FARM_VALUE_FEATURE_NAMES)
    if name not in ("hero_lh_per_min_norm", "hero_nw_per_min_norm", "hero_past60_gold_norm")
]

# Exact copy of crates/rosh-core/src/hero_farm_profile.rs innate_mobility & hero_arch_mult
INNATE_MOBILITY_HERO_IDS = frozenset(
    {
        1, 9, 10, 12, 13, 16, 17, 39, 41, 44, 53, 61, 63, 65, 67, 93, 98, 105,
        106, 110, 114, 120, 123, 126, 128, 135, 136, 145,
    }
)
FLASH_FARM_HERO_IDS = frozenset({18, 46, 48, 72, 73, 82, 89, 94, 109})
AOE_FARM_HERO_IDS = frozenset(
    {
        2, 11, 12, 15, 16, 17, 19, 23, 25, 33, 34, 35, 36, 39, 42, 43, 49, 52,
        53, 55, 61, 64, 65, 77, 80, 90, 92, 97, 98, 99, 106, 113, 114, 120,
        126, 128, 137, 138, 145, 150, 155,
    }
)
SINGLE_TARGET_CARRY_IDS = frozenset(
    {1, 6, 8, 10, 41, 44, 54, 56, 59, 63, 67, 70, 81, 93, 95, 102}
)

# Exact parity with tools/replay_audit/src/core_replay_eval.rs + 7.42a heroes 150 (bex) & 155 (largo)
_HERO_ALIASES = {
    "nevermore": "shadowfiend",
    "windrunner": "windranger",
    "furion": "naturesprophet",
    "zuus": "zeus",
    "wisp": "io",
    "shredder": "timbersaw",
    "rattletrap": "clockwerk",
    "skeletonking": "wraithking",
    "obsidiandestroyer": "outworlddestroyer",
    "magnataur": "magnus",
    "lifestealer": "lifestealer",
    "doombringer": "doom",
    "treant": "treantprotector",
    "abyssalunderlord": "underlord",
    "centaur": "centaurwarrunner",
    "necrolyte": "necrophos",
    "bexandbogg": "bex",
}

_HERO_KEY_TO_ID: Dict[str, int] = {
    "antimage": 1, "axe": 2, "bane": 3, "bloodseeker": 4, "crystalmaiden": 5,
    "drowranger": 6, "earthshaker": 7, "juggernaut": 8, "mirana": 9, "morphling": 10,
    "shadowfiend": 11, "phantomlancer": 12, "puck": 13, "pudge": 14, "razor": 15,
    "sandking": 16, "stormspirit": 17, "sven": 18, "tiny": 19, "vengefulspirit": 20,
    "windranger": 21, "zeus": 22, "kunkka": 23, "lina": 25, "lion": 26,
    "shadowshaman": 27, "slardar": 28, "tidehunter": 29, "witchdoctor": 30, "lich": 31,
    "riki": 32, "enigma": 33, "tinker": 34, "sniper": 35, "necrophos": 36,
    "warlock": 37, "beastmaster": 38, "queenofpain": 39, "venomancer": 40,
    "facelessvoid": 41, "wraithking": 42, "deathprophet": 43, "phantomassassin": 44,
    "pugna": 45, "templarassassin": 46, "viper": 47, "luna": 48, "dragonknight": 49,
    "dazzle": 50, "clockwerk": 51, "leshrac": 52, "naturesprophet": 53, "lifestealer": 54,
    "darkseer": 55, "clinkz": 56, "omniknight": 57, "enchantress": 58, "huskar": 59,
    "nightstalker": 60, "broodmother": 61, "bountyhunter": 62, "weaver": 63, "jakiro": 64,
    "batrider": 65, "chen": 66, "spectre": 67, "ancientapparition": 68, "doom": 69,
    "ursa": 70, "spiritbreaker": 71, "gyrocopter": 72, "alchemist": 73, "invoker": 74,
    "silencer": 75, "outworlddestroyer": 76, "lycan": 77, "brewmaster": 78,
    "shadowdemon": 79, "lonedruid": 80, "chaosknight": 81, "meepo": 82,
    "treantprotector": 83, "ogremagi": 84, "undying": 85, "rubick": 86, "disruptor": 87,
    "nyxassassin": 88, "nagasiren": 89, "keeperofthelight": 90, "io": 91, "visage": 92,
    "slark": 93, "medusa": 94, "trollwarlord": 95, "centaurwarrunner": 96, "magnus": 97,
    "timbersaw": 98, "bristleback": 99, "tusk": 100, "skywrathmage": 101, "abaddon": 102,
    "eldertitan": 103, "legioncommander": 104, "techies": 105, "emberspirit": 106,
    "earthspirit": 107, "underlord": 108, "terrorblade": 109, "phoenix": 110,
    "oracle": 111, "winterwyvern": 112, "arcwarden": 113, "monkeyking": 114,
    "darkwillow": 119, "pangolier": 120, "grimstroke": 121, "hoodwink": 123,
    "voidspirit": 126, "snapfire": 128, "mars": 129, "ringmaster": 131,
    "dawnbreaker": 135, "marci": 136, "primalbeast": 137, "muerta": 138, "kez": 145,
    "bex": 150, "largo": 155,
}

HERO_ID_TO_KEY: Dict[int, str] = {v: k for k, v in _HERO_KEY_TO_ID.items()}

ZONE_ID_LIST: List[str] = [
    "RadiantBase", "RadiantMidLane", "RadiantMainJungle", "RadiantMainFront",
    "RadiantSafeBack", "RadiantSafeOuter", "RadiantTriangle", "RadiantOffLane",
    "RadiantOffOuter", "RadiantTormentor",
    "DireBase", "DireMidLane", "DireMainJungle", "DireMainFront",
    "DireSafeBack", "DireSafeOuter", "DireTriangle", "DireOffLane",
    "DireOffOuter", "DireTormentor",
    "TopRiverRoshan", "TopPowerRune", "MidRiver", "BotPowerRune", "BotRiverRoshan",
    "TopLaneMidpoint", "BotLaneMidpoint", "RiverFloodedMid", "RiverFloodedBot",
]
ZONE_ID_TO_IDX: Dict[str, int] = {z: i for i, z in enumerate(ZONE_ID_LIST)}
BASE_ZONE_SET = frozenset({0, 10})
TRIANGLE_ZONE_SET = frozenset({6, 16})
MAIN_JUNGLE_ZONE_SET = frozenset({2, 3, 4, 12, 13, 14})
RIVER_OR_MID_ZONE_SET = frozenset({1, 11, 20, 21, 22, 23, 24})
OUTER_LANE_ZONE_SET = frozenset({5, 7, 8, 15, 17, 18, 25, 26})
TIER_RANK = {"small": 0, "medium": 1, "large": 2, "ancient": 3}
RANK_TIER = ["small", "medium", "large", "ancient"]
TIER_HEURISTIC_WEIGHT = {"small": 3.0, "medium": 4.5, "large": 6.0, "ancient": 10.0}


def canonical_hero_key(raw: str) -> str:
    s = raw.strip().lower().replace("cdota_unit_hero_", "").replace("npc_dota_hero_", "")
    compact = "".join(ch for ch in s if ch.isalnum())
    return _HERO_ALIASES.get(compact, compact)


def replay_hero_id(raw: str) -> int:
    key = canonical_hero_key(raw)
    return _HERO_KEY_TO_ID.get(key, 0)


def hero_arch_mult(hero_id: int) -> float:
    if hero_id in FLASH_FARM_HERO_IDS:
        return 1.38
    if hero_id in AOE_FARM_HERO_IDS:
        return 1.20
    if hero_id in SINGLE_TARGET_CARRY_IDS:
        return 0.94
    return 1.00


def default_cache_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "dota2rosh" / "dota2-rosh-assistant" / "data" / "cache"


def default_geom_path() -> Path:
    return default_cache_dir() / "map_geometry_7.42a.json"


def load_hero_display_names() -> Dict[int, str]:
    """Loads localized 7.42a hero names from local cache if available, with fallback keys."""
    names = {hid: key for hid, key in HERO_ID_TO_KEY.items()}
    hp = default_cache_dir() / "heroes.json"
    if hp.exists():
        try:
            raw = json.loads(hp.read_text(encoding="utf-8"))
            rows = raw.get("heroes", []) if isinstance(raw, dict) else raw
            for r in rows:
                hid = r.get("id")
                loc = r.get("localized_name")
                if isinstance(hid, int) and isinstance(loc, str) and loc:
                    names[hid] = loc
        except Exception:
            pass
    return names


def load_pro_experts_roster(
    roster_path: Path = Path("tools/fog_model/pro_experts_roster.json"),
) -> Tuple[Dict[str, set[int]], Dict[int, Dict[str, Any]]]:
    raw = json.loads(roster_path.read_text(encoding="utf-8"))
    if raw.get("patch") != TARGET_PATCH:
        raise ValueError(f"Roster patch mismatch: expected {TARGET_PATCH}, got {raw.get('patch')!r}")
    archetypes: Dict[str, set[int]] = {}
    for k, ids in (raw.get("hero_archetypes") or {}).items():
        archetypes[k] = {int(x) for x in ids}
    experts_by_id: Dict[int, Dict[str, Any]] = {}
    for role_key, rows in (raw.get("roles") or {}).items():
        for row in rows:
            aid = int(row["account_id"])
            experts_by_id[aid] = {
                "account_id": aid,
                "name": str(row["name"]),
                "role": role_key,
                "tier": int(row.get("tier", 1)),
                "weight": float(row.get("weight", 3.0)),
            }
    return archetypes, experts_by_id


def hero_archetype_bucket(hero_id: int, archetypes: Dict[str, set[int]]) -> str:
    """Deterministic primary archetype bucket for evaluation slicing."""
    for bucket in ("illusion_multi", "ancient_stack", "terrain_mobility", "tempo_mid"):
        if hero_id in archetypes.get(bucket, set()):
            return bucket
    return "other"


def load_default_pos_rates(
    path: Path = Path("assets/default_pos_rates.json"),
) -> Dict[int, Tuple[float, float, float, float, float]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("patch") != TARGET_PATCH:
        raise ValueError(f"default_pos_rates patch mismatch: {raw.get('patch')!r}")
    rates_obj = raw.get("rates", raw)
    out: Dict[int, Tuple[float, float, float, float, float]] = {}
    for k, v in rates_obj.items():
        if k.isdigit() and isinstance(v, list) and len(v) >= 5:
            out[int(k)] = (float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]))
    return out


@dataclass
class Camp742a:
    idx: int
    entity_name: str
    world_x: float
    world_y: float
    base_tier: str
    is_flooded: bool
    flooded_max_tier: Optional[str]
    origin_side: Optional[int]  # 2=radiant, 3=dire, None=neutral/flooded/ancient
    zone_idx: int
    zone_owner_side: Optional[int]  # 2=radiant, 3=dire, None
    base_expected_gold: float
    base_expected_xp: float
    avg_creep_count: float

    def effective_tier(self, clock_secs: int) -> str:
        if self.is_flooded and self.flooded_max_tier is not None:
            upgrades = max(0, clock_secs) // 900
            r = min(TIER_RANK[self.base_tier] + upgrades, TIER_RANK[self.flooded_max_tier])
            return RANK_TIER[r]
        return self.base_tier

    def expected_gold_at(self, clock_secs: int) -> float:
        cycles = float(max(0, clock_secs) // 450)
        eff = self.effective_tier(clock_secs)
        if eff == self.base_tier:
            mult = 1.0
        else:
            pair = (self.base_tier, eff)
            mult = {
                ("small", "medium"): 1.38,
                ("small", "large"): 1.75,
                ("medium", "large"): 1.32,
                ("medium", "ancient"): 2.10,
                ("large", "ancient"): 1.65,
            }.get(pair, 1.25)
        # 7.42 invariant: alternating +1 min / +1 max per 7:30 cycle => +0.5 avg gold per creep
        return self.base_expected_gold * mult + cycles * 0.5 * self.avg_creep_count


class MapGeometry742a:
    """Fast pure-Python 7.42a geometry engine matching crates/rosh-core/src/map_data.rs."""

    def __init__(self, geom_path: Optional[Path] = None) -> None:
        path = geom_path or default_geom_path()
        if not path.exists():
            raise FileNotFoundError(
                f"7.42a map geometry cache not found at {path}. "
                "Pass --geom explicitly to a verified 7.42a map_geometry_7.42a.json."
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("patch") != TARGET_PATCH:
            raise ValueError(f"Map geometry patch mismatch: expected {TARGET_PATCH}, got {raw.get('patch')!r}")
        zones = raw.get("zones", [])
        if len(zones) != N_ZONES:
            raise ValueError(f"Expected {N_ZONES} zones in 7.42a geometry, got {len(zones)}")

        self.patch: str = TARGET_PATCH
        self.zone_centers = np.zeros((N_ZONES, 2), dtype=np.float32)
        self.zone_owner_team: List[Optional[int]] = [None] * N_ZONES
        for z in zones:
            zi = ZONE_ID_TO_IDX[z["id"]]
            self.zone_centers[zi, 0] = float(z["center_world"][0])
            self.zone_centers[zi, 1] = float(z["center_world"][1])
            owner = z.get("owner_side")
            self.zone_owner_team[zi] = 2 if owner == "radiant" else (3 if owner == "dire" else None)

        self.radiant_base = self.zone_centers[0].copy()
        self.dire_base = self.zone_centers[10].copy()

        self.camps: List[Camp742a] = []
        raw_camps = raw.get("camps", [])
        self.camp_xy = np.zeros((len(raw_camps), 2), dtype=np.float32)
        for i, c in enumerate(raw_camps):
            zi = ZONE_ID_TO_IDX[c["zone_id"]]
            orig = c.get("origin")
            is_flooded = isinstance(orig, dict) and "flooded" in orig
            max_tier = orig["flooded"]["max_tier"] if is_flooded else None
            origin_side = 2 if orig == "radiant_home" else (3 if orig == "dire_home" else None)
            camp = Camp742a(
                idx=i,
                entity_name=str(c["entity_name"]),
                world_x=float(c["world_x"]),
                world_y=float(c["world_y"]),
                base_tier=str(c["base_tier"]),
                is_flooded=is_flooded,
                flooded_max_tier=max_tier,
                origin_side=origin_side,
                zone_idx=zi,
                zone_owner_side=self.zone_owner_team[zi],
                base_expected_gold=float(c["base_expected_gold"]),
                base_expected_xp=float(c["base_expected_xp"]),
                avg_creep_count=float(c.get("avg_creep_count", 3.0)),
            )
            self.camps.append(camp)
            self.camp_xy[i, 0] = camp.world_x
            self.camp_xy[i, 1] = camp.world_y

        # Lane splines [top=0, mid=1, bot=2]
        self.lane_splines: List[np.ndarray] = [
            np.array(sp, dtype=np.float32) for sp in raw["lane_splines"]
        ]
        # Precompute spline segment start/end/len2 for fast vectorized point-to-polyline distance
        self._lane_segs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for sp in self.lane_splines:
            a = sp[:-1]
            b = sp[1:]
            ab = b - a
            ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-6)
            self._lane_segs.append((a, ab, ab2))

        self.twin_gates = np.array(
            [[float(o["world_x"]), float(o["world_y"])] for o in raw.get("objectives", []) if o.get("kind") == "twin_gate"],
            dtype=np.float32,
        )
        self.power_runes = np.array(
            [[float(o["world_x"]), float(o["world_y"])] for o in raw.get("objectives", []) if o.get("kind") == "power_rune"],
            dtype=np.float32,
        )
        self.hero_move_speeds: Dict[int, float] = {
            int(k): float(v) for k, v in (raw.get("hero_move_speeds") or {}).items() if str(k).isdigit()
        }

    def locate_zone(self, x: float, y: float) -> int:
        dx = self.zone_centers[:, 0] - x
        dy = self.zone_centers[:, 1] - y
        return int(np.argmin(dx * dx + dy * dy))

    def dist_to_lane(self, lane_idx: int, x: float, y: float) -> float:
        a, ab, ab2 = self._lane_segs[lane_idx]
        px = x - a[:, 0]
        py = y - a[:, 1]
        t = np.clip((px * ab[:, 0] + py * ab[:, 1]) / ab2, 0.0, 1.0)
        cx = a[:, 0] + t * ab[:, 0]
        cy = a[:, 1] + t * ab[:, 1]
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        return float(math.sqrt(float(np.min(d2))))

    def dists_to_all_lanes(self, x: float, y: float) -> Tuple[float, float, float]:
        return (
            self.dist_to_lane(0, x, y),
            self.dist_to_lane(1, x, y),
            self.dist_to_lane(2, x, y),
        )

    def nearest_camp_idx(self, x: float, y: float) -> Tuple[int, float]:
        dx = self.camp_xy[:, 0] - x
        dy = self.camp_xy[:, 1] - y
        d2 = dx * dx + dy * dy
        idx = int(np.argmin(d2))
        return idx, float(math.sqrt(float(d2[idx])))

    def heuristic_end_position_potential(
        self,
        x: float,
        y: float,
        ally_team: int,
        local_enemy_pressure: float,
        max_allowed_danger: float = 0.65,
    ) -> float:
        """Exact mirror of crates/rosh-core/src/farm_planner.rs::end_position_potential."""
        if local_enemy_pressure >= max_allowed_danger:
            return 0.0
        pot = 0.0
        for c in self.camps:
            if c.zone_owner_side != ally_team:
                continue
            d = math.hypot(x - c.world_x, y - c.world_y)
            if d <= 2400.0:
                prox = 1.0 - (d / 2400.0)
                pot += prox * TIER_HEURISTIC_WEIGHT[c.base_tier] * (1.0 - local_enemy_pressure)
        return min(pot, 24.0)


def flatten_lgb_tree(tree_node: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten LightGBM tree_structure into exact rosh-core::fog_model::GbdtNode JSON layout."""
    nodes: List[Dict[str, Any]] = []

    def visit(node: Dict[str, Any]) -> int:
        idx = len(nodes)
        if "leaf_value" in node:
            nodes.append({"f": -1, "v": round(float(node["leaf_value"]), 5)})
            return idx
        raw_t = float(node["threshold"])
        # Largest IEEE-754 float32 <= raw_t so `x_f32 <= thr_f32` matches `f64(x_f32) <= raw_t`
        # with zero branch flips across all float32 inputs (including sin(pi)=1.22e-16 vs 1e-35).
        t32 = np.float32(raw_t)
        if float(t32) > raw_t:
            t32 = np.nextafter(t32, np.float32(-np.inf))
        thr = float(t32)
        nodes.append({"f": int(node["split_feature"]), "v": thr, "l": 0, "r": 0})
        left_idx = visit(node["left_child"])
        right_idx = visit(node["right_child"])
        nodes[idx]["l"] = left_idx
        nodes[idx]["r"] = right_idx
        return idx

    visit(tree_node)
    return nodes


def eval_flattened_trees(
    trees: List[Dict[str, Any]],
    X: np.ndarray,
    base_score: float = 0.0,
) -> np.ndarray:
    """Evaluates flattened GbdtTree JSON exactly like rosh-core::fog_model::GbdtTree::eval."""
    X32 = np.asarray(X, dtype=np.float32)
    out = np.full(X32.shape[0], float(base_score), dtype=np.float64)
    for t in trees:
        nodes = t["nodes"]
        if not nodes:
            continue
        f_arr = np.array([n["f"] for n in nodes], dtype=np.int32)
        v_arr = np.array([n["v"] for n in nodes], dtype=np.float32)
        l_arr = np.array([n.get("l", 0) for n in nodes], dtype=np.int32)
        r_arr = np.array([n.get("r", 0) for n in nodes], dtype=np.int32)
        idx = np.zeros(X32.shape[0], dtype=np.int32)
        active = np.ones(X32.shape[0], dtype=bool)
        for _ in range(32):
            cur_f = f_arr[idx]
            leaf = cur_f < 0
            newly_done = active & leaf
            if np.any(newly_done):
                out[newly_done] += v_arr[idx[newly_done]]
                active[newly_done] = False
            if not np.any(active):
                break
            act_i = np.flatnonzero(active)
            act_idx = idx[act_i]
            vals = X32[act_i, f_arr[act_idx]]
            go_left = vals <= v_arr[act_idx]
            idx[act_i] = np.where(go_left, l_arr[act_idx], r_arr[act_idx])
    return out.astype(np.float32)
