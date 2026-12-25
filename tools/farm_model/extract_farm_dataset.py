#!/usr/bin/env python3
"""Extract & clean 7.42a Pos 1 / Pos 2 effective farming-window datasets from v4 replay JSONs.

Pipeline:
1. Scans `data/replay_audit_v4/*.json.gz` (strictly enforcing `game_build >= 7045`, `target_patch == "7.42a"`,
   `len(samples) >= 1000`, and strictly excluding the 10 pinned held-out CI golden matches).
2. Attributes real lane & neutral creep gold (`DotaCombatlogGold`, `gold_reason in {13, 14}`) to each
   hero via nearest-alive-hero proximity (`<= 1250u`) cross-checked with same-tick `DotaCombatlogDeath`
   (`attacker_team`, `last_hits`, `networth`), plus continuity stitching for remote illusion/summon kills.
3. Separates Pos 1 (Carry) vs Pos 2 (Mid) strictly using:
   - Ground-truth curated pro tags from `pro_experts_manifest_7.42a.json` (Tier 1 weight=3.0, Tier 2 weight=2.0),
   - Causal `0:00..4:30` lane spline observation + `default_pos_rates.json` priors + 15m CS rank for
     high-quantile fallback trajectories (weight=1.0).
4. Cleans effective farming windows (`6:00..30:00`, stride=10s):
   - Hero alive & healthy (`hp_frac >= 0.25`), unpaused,
   - Zero deaths in future 60s `[t, t+60]`,
   - Non-teamfight (`< 2` enemies within `1500u` at `t`, `< 3` enemies within `1800u` in `[t, t+30]`,
     `< 2` hero deaths within `2400u` in `[t-10, t+50]`, `< 250` hero-kill gold nearby in `[t, t+45]`),
   - Non-highground-defense / non-fountain-AFK,
   - Per-(role, hero) top 20-25% 15m/20m economy & low-death filter (`--econ-quantile 0.75`).
5. Tags and isolates `illusion_multi` heroes (`[12, 61, 82, 89, 109, 113]` aligned with
   `pro_experts_roster.json`) so single-body Pos 1 / Pos 2 training is never contaminated.
6. Writes compact `.npz` datasets + JSON extraction report (`"patch": "7.42a"`).
"""

from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import gzip
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common import (
    BASE_ZONE_SET,
    FARM_VALUE_FEATURE_NAMES,
    INNATE_MOBILITY_HERO_IDS,
    MAIN_JUNGLE_ZONE_SET,
    MIN_GAME_BUILD,
    OUTER_LANE_ZONE_SET,
    PINNED_HELDOUT_MATCH_IDS,
    RIVER_OR_MID_ZONE_SET,
    TARGET_PATCH,
    TRIANGLE_ZONE_SET,
    MapGeometry742a,
    default_geom_path,
    hero_arch_mult,
    hero_archetype_bucket,
    load_default_pos_rates,
    load_hero_display_names,
    load_pro_experts_roster,
    replay_hero_id,
)

# Worker globals (initialized once per spawned process on Windows)
_W_GEOM: Optional[MapGeometry742a] = None
_W_POS_RATES: Optional[Dict[int, Tuple[float, float, float, float, float]]] = None
_W_ARCHETYPES: Optional[Dict[str, set[int]]] = None
_W_EXPERTS_MANIFEST: Optional[Dict[str, Any]] = None
_W_MATCH_SOURCES: Optional[Dict[str, Any]] = None
_W_STRIDE: int = 10
_W_MIN_CLOCK: int = 360
_W_MAX_CLOCK: int = 1800
_W_HORIZON: int = 60


def _init_worker(
    geom_path_str: str,
    pos_rates_path_str: str,
    roster_path_str: str,
    experts_manifest: Dict[str, Any],
    match_sources: Dict[str, Any],
    stride: int,
    min_clock: int,
    max_clock: int,
    horizon: int,
) -> None:
    global _W_GEOM, _W_POS_RATES, _W_ARCHETYPES, _W_EXPERTS_MANIFEST, _W_MATCH_SOURCES
    global _W_STRIDE, _W_MIN_CLOCK, _W_MAX_CLOCK, _W_HORIZON
    _W_GEOM = MapGeometry742a(Path(geom_path_str))
    _W_POS_RATES = load_default_pos_rates(Path(pos_rates_path_str))
    _W_ARCHETYPES, _ = load_pro_experts_roster(Path(roster_path_str))
    _W_EXPERTS_MANIFEST = experts_manifest
    _W_MATCH_SOURCES = match_sources
    _W_STRIDE = stride
    _W_MIN_CLOCK = min_clock
    _W_MAX_CLOCK = max_clock
    _W_HORIZON = horizon


def _load_replay_json(path: Path) -> Dict[str, Any]:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _match_source_code(src_str: str) -> int:
    s = src_str.lower()
    if s == "pro_experts":
        return 3
    if s == "pro":
        return 2
    if s in ("pro_or_immortal", "immortal"):
        return 1
    return 0  # divine / public


def _nearest_sample_index(ticks: List[int], target_tick: int) -> int:
    idx = bisect.bisect_left(ticks, target_tick)
    if idx >= len(ticks):
        return len(ticks) - 1
    if idx > 0 and abs(ticks[idx - 1] - target_tick) < abs(ticks[idx] - target_tick):
        return idx - 1
    return idx


def _process_single_replay(path_str: str) -> Dict[str, Any]:
    """Worker: parse one 7.42a replay, attribute gold/NW, assign Pos 1/2, extract candidate windows."""
    assert _W_GEOM is not None and _W_POS_RATES is not None and _W_ARCHETYPES is not None
    assert _W_EXPERTS_MANIFEST is not None and _W_MATCH_SOURCES is not None

    path = Path(path_str)
    stem = path.name.removesuffix(".json.gz").removesuffix(".json")
    if not stem.isdigit():
        return {"status": "skip_name"}
    match_id = int(stem)
    if match_id in PINNED_HELDOUT_MATCH_IDS:
        return {"status": "skip_heldout", "match_id": match_id}

    try:
        data = _load_replay_json(path)
    except Exception as exc:
        return {"status": "error", "match_id": match_id, "detail": str(exc)}

    game_build = data.get("game_build")
    if not isinstance(game_build, int) or game_build < MIN_GAME_BUILD:
        return {"status": "skip_build", "match_id": match_id, "game_build": game_build}
    if data.get("target_patch") and data.get("target_patch") != TARGET_PATCH:
        return {"status": "skip_patch", "match_id": match_id}

    samples = data.get("samples") or []
    if len(samples) < 1000:
        return {"status": "skip_short", "match_id": match_id}

    resource_events = data.get("resource_events") or []
    if not resource_events:
        return {"status": "skip_no_events", "match_id": match_id}

    geom = _W_GEOM
    pos_rates = _W_POS_RATES
    archetypes = _W_ARCHETYPES
    illusion_set = archetypes.get("illusion_multi", set())
    ancient_set = archetypes.get("ancient_stack", set())
    mobility_set = archetypes.get("terrain_mobility", set())
    tempo_mid_set = archetypes.get("tempo_mid", set())

    # Build fast lookup over all samples by tick and by clock_secs (unpaused, clock >= 0)
    all_ticks: List[int] = [int(s["tick"]) for s in samples]
    clock_to_sample: Dict[int, Dict[str, Any]] = {}
    max_clock = -999
    for s in samples:
        if s.get("paused"):
            continue
        c = int(s.get("clock_secs", -999))
        if c >= 0:
            if c not in clock_to_sample:
                clock_to_sample[c] = s
            if c > max_clock:
                max_clock = c

    if max_clock < _W_MIN_CLOCK + _W_HORIZON + 60:
        return {"status": "skip_short_clock", "match_id": match_id}

    # Discover 10 heroes (keyed by (team, hero_id))
    # Scan a mid-game frame to get all 10 hero identities reliably
    ref_sample = clock_to_sample.get(min(600, max_clock)) or samples[len(samples) // 2]
    hero_keys: List[Tuple[int, int]] = []  # (team, hero_id)
    hero_team_map: Dict[int, List[Tuple[int, int]]] = {2: [], 3: []}
    for h in ref_sample.get("heroes", []):
        team = int(h.get("team", 0))
        hid = replay_hero_id(str(h.get("hero", "")))
        if team in (2, 3) and hid > 0:
            hk = (team, hid)
            if hk not in hero_keys:
                hero_keys.append(hk)
                hero_team_map[team].append(hk)

    if len(hero_team_map[2]) != 5 or len(hero_team_map[3]) != 5:
        # Fallback: scan several frames
        for clk in (120, 300, 900, 1200):
            s = clock_to_sample.get(clk)
            if not s:
                continue
            for h in s.get("heroes", []):
                team = int(h.get("team", 0))
                hid = replay_hero_id(str(h.get("hero", "")))
                if team in (2, 3) and hid > 0:
                    hk = (team, hid)
                    if hk not in hero_keys:
                        hero_keys.append(hk)
                        hero_team_map[team].append(hk)

    if len(hero_keys) < 10:
        return {"status": "skip_incomplete_roster", "match_id": match_id}

    # Index per-frame hero dicts for fast O(1) lookup by clock
    # Also track deaths (alive True->False), early lane presence [0..270s], and hero-death positions
    early_lane_secs: Dict[Tuple[int, int], List[float]] = {hk: [0.0, 0.0, 0.0] for hk in hero_keys}
    prev_alive: Dict[Tuple[int, int], bool] = {}
    death_clocks: Dict[Tuple[int, int], List[int]] = {hk: [] for hk in hero_keys}
    all_hero_deaths: List[Tuple[int, float, float, int]] = []  # (clock, x, y, victim_team)

    sorted_clocks = sorted(clock_to_sample.keys())
    for clk in sorted_clocks:
        s = clock_to_sample[clk]
        for h in s.get("heroes", []):
            team = int(h.get("team", 0))
            hid = replay_hero_id(str(h.get("hero", "")))
            hk = (team, hid)
            if hk not in death_clocks:
                continue
            alive = bool(h.get("alive", False))
            hx = float(h.get("x", 0.0))
            hy = float(h.get("y", 0.0))
            if prev_alive.get(hk, True) and not alive:
                death_clocks[hk].append(clk)
                all_hero_deaths.append((clk, hx, hy, team))
            prev_alive[hk] = alive

            if 0 <= clk <= 270 and alive:
                own_base = geom.radiant_base if team == 2 else geom.dire_base
                if math.hypot(hx - float(own_base[0]), hy - float(own_base[1])) > 2500.0:
                    d0, d1, d2 = geom.dists_to_all_lanes(hx, hy)
                    best_d = min(d0, d1, d2)
                    if best_d <= 1450.0:
                        lane_idx = 0 if d0 == best_d else (1 if d1 == best_d else 2)
                        early_lane_secs[hk][lane_idx] += 1.0

    # Index same-tick DotaCombatlogDeath (attacker_is_hero & !target_is_hero) for exact team/LH/NW
    deaths_by_tick: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ev in resource_events:
        if ev.get("event_type") == "DotaCombatlogDeath":
            if ev.get("attacker_is_hero") and not ev.get("target_is_hero"):
                deaths_by_tick[int(ev["tick"])].append(ev)

    # Pass 1: Direct gold attribution (reason 13=lane, 14=neutral) + hero kill gold (reason 12)
    # Also track neutral camp clear events (camp_idx -> sorted list of clear clocks)
    # Per hero: list of (clock, value, reason, is_remote)
    hero_gold_events: Dict[Tuple[int, int], List[Tuple[int, int, int, bool]]] = {hk: [] for hk in hero_keys}
    hero_kill_gold_events: Dict[Tuple[int, int], List[Tuple[int, int]]] = {hk: [] for hk in hero_keys}
    # Anchored (clock, lh, nw) observations for each hero from direct proximity matches
    hero_anchors: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {hk: [] for hk in hero_keys}
    pending_remote: List[Tuple[int, int, int, int, Optional[int], Optional[int], Optional[int]]] = []
    camp_clears: List[List[int]] = [[] for _ in range(len(geom.camps))]

    for ev in resource_events:
        if ev.get("event_type") != "DotaCombatlogGold":
            continue
        reason = ev.get("gold_reason")
        if reason not in (12, 13, 14):
            continue
        val = ev.get("value")
        gx = ev.get("location_x")
        gy = ev.get("location_y")
        if not isinstance(val, int) or gx is None or gy is None:
            continue
        if reason in (13, 14) and (val <= 0 or val > 400):
            continue
        if reason == 12 and (val <= 0 or val > 2500):
            continue

        ev_tick = int(ev["tick"])
        si = _nearest_sample_index(all_ticks, ev_tick)
        f = samples[si]
        if abs(int(f["tick"]) - ev_tick) > 90:
            continue
        clk = int(f.get("clock_secs", -999))
        if clk < 0:
            continue
        gx_f = float(gx)
        gy_f = float(gy)

        # Track neutral camp clears regardless of hero proximity (for exact camp availability state!)
        if reason == 14:
            cidx, cdist = geom.nearest_camp_idx(gx_f, gy_f)
            if cdist <= 750.0:
                camp_clears[cidx].append(clk)

        if reason == 12:
            # Hero kill gold -> attribute to nearest alive hero within 1800u for teamfight filtering
            best_d = 1e9
            best_hk: Optional[Tuple[int, int]] = None
            for h in f.get("heroes", []):
                if not h.get("alive"):
                    continue
                d = math.hypot(float(h["x"]) - gx_f, float(h["y"]) - gy_f)
                if d < best_d:
                    best_d = d
                    best_hk = (int(h["team"]), replay_hero_id(str(h["hero"])))
            if best_hk in hero_kill_gold_events and best_d <= 1800.0:
                hero_kill_gold_events[best_hk].append((clk, val))
            continue

        # Creep / neutral gold (reason 13 or 14)
        paired_deaths = deaths_by_tick.get(ev_tick)
        cand_teams: Optional[set[int]] = None
        paired_d: Optional[Dict[str, Any]] = None
        if paired_deaths:
            teams_here = {int(d["attacker_team"]) for d in paired_deaths if d.get("attacker_team") in (2, 3)}
            if teams_here:
                cand_teams = teams_here
            if len(paired_deaths) == 1:
                paired_d = paired_deaths[0]

        best_d = 1e9
        best_hk = None
        for h in f.get("heroes", []):
            if not h.get("alive"):
                continue
            ht = int(h.get("team", 0))
            if cand_teams is not None and ht not in cand_teams:
                continue
            d = math.hypot(float(h["x"]) - gx_f, float(h["y"]) - gy_f)
            if d < best_d:
                best_d = d
                best_hk = (ht, replay_hero_id(str(h["hero"])))

        if best_hk in hero_gold_events and best_d <= 1250.0:
            hero_gold_events[best_hk].append((clk, val, reason, False))
            # Match paired death on same team for exact LH/NW anchor
            if paired_deaths:
                chosen = paired_d
                if chosen is None:
                    same_team = [d for d in paired_deaths if d.get("attacker_team") == best_hk[0]]
                    if len(same_team) == 1:
                        chosen = same_team[0]
                if chosen is not None and chosen.get("last_hits") is not None and chosen.get("networth") is not None:
                    hero_anchors[best_hk].append((clk, int(chosen["last_hits"]), int(chosen["networth"])))
        else:
            # Save remote kill for LH/NW continuity stitching
            att_team = None
            lh_v = None
            nw_v = None
            if paired_d is not None:
                att_team = paired_d.get("attacker_team")
                lh_v = paired_d.get("last_hits")
                nw_v = paired_d.get("networth")
            if att_team in (2, 3) and isinstance(lh_v, int) and isinstance(nw_v, int):
                pending_remote.append((clk, val, reason, int(att_team), lh_v, nw_v, ev_tick))

    # Sort anchor curves & stitch remote kills (e.g. Manta/illusion/summon/global farm kills)
    anchor_clks: Dict[Tuple[int, int], List[int]] = {}
    for hk in hero_keys:
        hero_anchors[hk].sort(key=lambda x: x[0])
        anchor_clks[hk] = [x[0] for x in hero_anchors[hk]]

    for clk, val, reason, att_team, lh_v, nw_v, _ in pending_remote:
        best_hk = None
        best_err = 1e9
        for hk in hero_team_map[att_team]:
            anc = hero_anchors[hk]
            if not anc:
                continue
            clks = anchor_clks[hk]
            pos = bisect.bisect_left(clks, clk)
            # Check bracketing or nearest anchor within +-90s
            ok = False
            err = 1e9
            if 0 < pos < len(anc):
                c0, l0, n0 = anc[pos - 1]
                c1, l1, n1 = anc[pos]
                if (clk - c0) <= 120 and (c1 - clk) <= 120 and (l0 - 1) <= lh_v <= (l1 + 1):
                    frac = (clk - c0) / max(c1 - c0, 1)
                    pred_nw = n0 + frac * (n1 - n0)
                    nw_err = abs(nw_v - pred_nw)
                    if nw_err <= 1600.0:
                        ok = True
                        err = nw_err + abs(lh_v - (l0 + frac * (l1 - l0))) * 40.0
            if not ok:
                for p_try in (pos - 1, pos):
                    if 0 <= p_try < len(anc):
                        c0, l0, n0 = anc[p_try]
                        if abs(clk - c0) <= 60 and abs(lh_v - l0) <= 6 and abs(nw_v - n0) <= 1200:
                            e = abs(nw_v - n0) + abs(lh_v - l0) * 60.0
                            if e < err:
                                ok = True
                                err = e
            if ok and err < best_err:
                best_err = err
                best_hk = hk
        if best_hk is not None:
            hero_gold_events[best_hk].append((clk, val, reason, True))
            hero_anchors[best_hk].append((clk, lh_v, nw_v))

    # Re-sort per-hero gold, anchors, and camp clears
    for hk in hero_keys:
        hero_gold_events[hk].sort(key=lambda x: x[0])
        hero_kill_gold_events[hk].sort(key=lambda x: x[0])
        hero_anchors[hk].sort(key=lambda x: x[0])
        anchor_clks[hk] = [x[0] for x in hero_anchors[hk]]
    for cidx in range(len(camp_clears)):
        camp_clears[cidx].sort()

    def get_lh_nw_at(hk: Tuple[int, int], target_clk: int, max_gap: int = 120) -> Tuple[int, int]:
        anc = hero_anchors[hk]
        if not anc:
            return 0, 0
        clks = anchor_clks[hk]
        pos = bisect.bisect_right(clks, target_clk) - 1
        if pos >= 0 and (target_clk - anc[pos][0]) <= max_gap:
            return anc[pos][1], anc[pos][2]
        if pos + 1 < len(anc) and abs(anc[pos + 1][0] - target_clk) <= max_gap:
            return anc[pos + 1][1], anc[pos + 1][2]
        return (anc[pos][1], anc[pos][2]) if pos >= 0 else (0, 0)

    def get_causal_lh_nw_at(hk: Tuple[int, int], target_clk: int) -> Tuple[int, int]:
        """Strictly causal (last_hits, networth) observed at or before target_clk (zero lookahead)."""
        anc = hero_anchors[hk]
        if not anc:
            return 0, 0
        clks = anchor_clks[hk]
        pos = bisect.bisect_right(clks, target_clk) - 1
        return (anc[pos][1], anc[pos][2]) if pos >= 0 else (0, 0)

    # Precompute cumulative gold arrays per hero for O(log N) window sums
    gold_clks: Dict[Tuple[int, int], np.ndarray] = {}
    gold_pref_all: Dict[Tuple[int, int], np.ndarray] = {}
    gold_pref_lane: Dict[Tuple[int, int], np.ndarray] = {}
    gold_pref_neut: Dict[Tuple[int, int], np.ndarray] = {}
    gold_pref_rem: Dict[Tuple[int, int], np.ndarray] = {}
    gold_pref_cnt: Dict[Tuple[int, int], np.ndarray] = {}
    for hk in hero_keys:
        evs = hero_gold_events[hk]
        n = len(evs)
        gc = np.fromiter((e[0] for e in evs), dtype=np.int32, count=n)
        gv = np.fromiter((e[1] for e in evs), dtype=np.float32, count=n)
        gl = np.fromiter((e[1] if e[2] == 13 else 0.0 for e in evs), dtype=np.float32, count=n)
        gn = np.fromiter((e[1] if e[2] == 14 else 0.0 for e in evs), dtype=np.float32, count=n)
        gr = np.fromiter((e[1] if e[3] else 0.0 for e in evs), dtype=np.float32, count=n)
        gold_clks[hk] = gc
        gold_pref_all[hk] = np.concatenate(([0.0], np.cumsum(gv, dtype=np.float64)))
        gold_pref_lane[hk] = np.concatenate(([0.0], np.cumsum(gl, dtype=np.float64)))
        gold_pref_neut[hk] = np.concatenate(([0.0], np.cumsum(gn, dtype=np.float64)))
        gold_pref_rem[hk] = np.concatenate(([0.0], np.cumsum(gr, dtype=np.float64)))
        gold_pref_cnt[hk] = np.arange(n + 1, dtype=np.int32)

    def window_gold(hk: Tuple[int, int], c_lo: int, c_hi: int) -> Tuple[float, float, float, float, int]:
        """Returns (total, lane, neutral, remote, count) for events with c_lo < clock <= c_hi."""
        gc = gold_clks[hk]
        if gc.size == 0:
            return 0.0, 0.0, 0.0, 0.0, 0
        i0 = int(np.searchsorted(gc, c_lo, side="right"))
        i1 = int(np.searchsorted(gc, c_hi, side="right"))
        return (
            float(gold_pref_all[hk][i1] - gold_pref_all[hk][i0]),
            float(gold_pref_lane[hk][i1] - gold_pref_lane[hk][i0]),
            float(gold_pref_neut[hk][i1] - gold_pref_neut[hk][i0]),
            float(gold_pref_rem[hk][i1] - gold_pref_rem[hk][i0]),
            int(gold_pref_cnt[hk][i1] - gold_pref_cnt[hk][i0]),
        )

    # Determine match source & curated pro-expert tags
    ms_rec = _W_MATCH_SOURCES.get(str(match_id)) or {}
    match_src_str = str(ms_rec.get("source", "pro_or_immortal"))
    match_src_code = _match_source_code(match_src_str)
    exp_rec = (_W_EXPERTS_MANIFEST.get("matches") or {}).get(str(match_id))

    # Role assignment: dict[(team, role)] -> (hk, source_tier, weight, expert_name)
    assigned: Dict[Tuple[int, str], Tuple[Tuple[int, int], int, float, str]] = {}
    used_heroes: set[Tuple[int, int]] = set()

    if isinstance(exp_rec, dict):
        for etag in exp_rec.get("experts", []):
            role = str(etag.get("role", "")).lower()
            if role not in ("pos1", "pos2"):
                continue
            side_str = str(etag.get("side", "")).lower()
            team = 2 if side_str == "radiant" else (3 if side_str == "dire" else 0)
            hid = int(etag.get("hero_id", 0))
            hk = (team, hid)
            if hk in hero_gold_events and (team, role) not in assigned and hk not in used_heroes:
                tier = int(etag.get("tier", 1))
                w = float(etag.get("weight", 3.0 if tier == 1 else 2.0))
                src_tier = 3 if tier == 1 else 2
                assigned[(team, role)] = (hk, src_tier, w, str(etag.get("name", "")))
                used_heroes.add(hk)
                if match_src_code < 3:
                    match_src_code = 3

    # Infer remaining unfilled (team, pos1) and (team, pos2) slots causally from 0..4:30 lane + priors
    for team in (2, 3):
        safe_lane_idx = 2 if team == 2 else 0  # Radiant bot=2, Dire top=0
        mid_lane_idx = 1
        team_hks = [hk for hk in hero_team_map[team] if hk not in used_heroes]

        # 1. Pos 2 (Mid)
        if (team, "pos2") not in assigned and team_hks:
            best_mid_hk = None
            best_mid_score = -1e9
            for hk in team_hks:
                _, hid = hk
                mid_s = early_lane_secs[hk][mid_lane_idx]
                pr = pos_rates.get(hid, (0.2, 0.2, 0.2, 0.2, 0.2))
                lh15, _ = get_lh_nw_at(hk, 900)
                if mid_s < 85.0 or (pr[1] + pr[0]) < 0.08 or lh15 < 55:
                    continue
                score = mid_s + 130.0 * pr[1] + 0.5 * lh15
                if score > best_mid_score:
                    best_mid_score = score
                    best_mid_hk = hk
            if best_mid_hk is not None:
                assigned[(team, "pos2")] = (best_mid_hk, 1, 1.0, "")
                used_heroes.add(best_mid_hk)
                team_hks.remove(best_mid_hk)

        # 2. Pos 1 (Safe Carry)
        if (team, "pos1") not in assigned and team_hks:
            best_p1_hk = None
            best_p1_score = -1e9
            for hk in team_hks:
                _, hid = hk
                safe_s = early_lane_secs[hk][safe_lane_idx]
                pr = pos_rates.get(hid, (0.2, 0.2, 0.2, 0.2, 0.2))
                lh15, nw15 = get_lh_nw_at(hk, 900)
                if safe_s < 80.0 or lh15 < 65 or (pr[0] + pr[1] + pr[2]) < 0.15:
                    continue
                # Must be primary farmer in safelane (exclude Pos 5 support)
                score = safe_s + 160.0 * pr[0] + 1.5 * lh15 + 0.01 * nw15
                if score > best_p1_score:
                    best_p1_score = score
                    best_p1_hk = hk
            if best_p1_hk is not None:
                assigned[(team, "pos1")] = (best_p1_hk, 1, 1.0, "")
                used_heroes.add(best_p1_hk)

    # Helper: camp availability at clock `clk` (alive if no clear in `[minute_start, clk]`)
    def get_alive_camp_mask(clk: int) -> np.ndarray:
        mask = np.ones(len(geom.camps), dtype=bool)
        if clk < 60:
            mask[:] = False
            return mask
        min_start = (clk // 60) * 60
        for ci, clears in enumerate(camp_clears):
            if not clears:
                continue
            pos = bisect.bisect_left(clears, min_start)
            if pos < len(clears) and clears[pos] <= clk:
                mask[ci] = False
        return mask

    # Pre-index hero deaths by clock for fast teamfight proximity check
    all_hero_deaths.sort(key=lambda x: x[0])
    all_death_clks = [x[0] for x in all_hero_deaths]

    # Pre-cache hero kill gold timestamps per hero
    hk_kill_clks = {hk: [e[0] for e in hero_kill_gold_events[hk]] for hk in hero_keys}

    # Build candidate trajectories for each assigned (team, role)
    trajectories: List[Dict[str, Any]] = []
    filter_stats = Counter()

    for (team, role), (hk, src_tier, weight, expert_name) in assigned.items():
        _, hid = hk
        lh15, nw15 = get_lh_nw_at(hk, 900, max_gap=150)
        lh20, nw20 = get_lh_nw_at(hk, 1200, max_gap=150)
        farm_6_20, _, _, _, _ = window_gold(hk, 360, 1200)
        d_clks = death_clocks[hk]
        deaths_20m = bisect.bisect_right(d_clks, 1200)
        deaths_30m = bisect.bisect_right(d_clks, 1800)

        # Composite 15/20m economy score (normalized so 1.0 ~= strong 7.42a benchmark)
        if nw15 > 0 and nw20 > 0:
            econ_score = 0.5 * (nw15 / 7500.0) + 0.5 * (nw20 / 10500.0)
        elif nw15 > 0:
            econ_score = nw15 / 7500.0
        elif farm_6_20 > 0:
            econ_score = farm_6_20 / 5500.0
        else:
            econ_score = 0.0

        is_illusion = 1 if hid in illusion_set else 0
        side_sign = 1.0 if team == 2 else -1.0
        own_base = geom.radiant_base if team == 2 else geom.dire_base
        enemy_base = geom.dire_base if team == 2 else geom.radiant_base
        own_base_zone = 0 if team == 2 else 10
        safe_lane_idx = 2 if team == 2 else 0
        off_lane_idx = 0 if team == 2 else 2

        base_ms = geom.hero_move_speeds.get(hid, 305.0)
        arch_m = hero_arch_mult(hid)
        can_cross = 1.0 if hid in INNATE_MOBILITY_HERO_IDS else 0.0
        is_anc = 1.0 if hid in ancient_set else 0.0
        is_mob = 1.0 if hid in mobility_set else 0.0
        is_tmid = 1.0 if hid in tempo_mid_set else 0.0

        # Sample windows every _W_STRIDE seconds in [_W_MIN_CLOCK, min(_W_MAX_CLOCK, max_clock - _W_HORIZON - 30)]
        end_clk = min(_W_MAX_CLOCK, max_clock - _W_HORIZON - 30)
        X_rows: List[List[float]] = []
        y60_rows: List[float] = []
        y60_lane_rows: List[float] = []
        y60_neut_rows: List[float] = []
        y30_rows: List[float] = []
        rem_ratio_rows: List[float] = []
        clk_rows: List[int] = []
        zone_rows: List[int] = []
        next_zone_rows: List[int] = []

        for clk in range(_W_MIN_CLOCK, end_clk + 1, _W_STRIDE):
            f = clock_to_sample.get(clk)
            if f is None:
                continue
            filter_stats["cand_windows"] += 1

            # Locate target hero at clock `clk`
            self_h = None
            allies: List[Tuple[float, float]] = []
            enemies: List[Tuple[float, float]] = []
            for h in f.get("heroes", []):
                if not h.get("alive"):
                    continue
                ht = int(h.get("team", 0))
                h_id = replay_hero_id(str(h.get("hero", "")))
                hx = float(h["x"])
                hy = float(h["y"])
                if ht == team and h_id == hid:
                    self_h = h
                elif ht == team:
                    allies.append((hx, hy))
                elif ht in (2, 3):
                    enemies.append((hx, hy))

            if self_h is None:
                filter_stats["drop_dead_start"] += 1
                continue

            hp = float(self_h.get("health", 0.0))
            max_hp = max(float(self_h.get("max_health", 1.0)), 1.0)
            hp_frac = max(0.0, min(1.0, hp / max_hp))
            if hp_frac < 0.25:
                filter_stats["drop_low_hp"] += 1
                continue

            # Filter 1: Zero death in future 60s [clk, clk + 60]
            dp = bisect.bisect_left(d_clks, clk)
            if dp < len(d_clks) and d_clks[dp] <= clk + _W_HORIZON:
                filter_stats["drop_future_death"] += 1
                continue

            sx = float(self_h["x"])
            sy = float(self_h["y"])
            z_idx = geom.locate_zone(sx, sy)

            # Filter 2: Not in teamfight at start (>=2 enemies within 1500u)
            enemies_1500 = sum(1 for ex, ey in enemies if math.hypot(ex - sx, ey - sy) <= 1500.0)
            if enemies_1500 >= 2:
                filter_stats["drop_teamfight_start"] += 1
                continue

            # Filter 3: No nearby multi-hero deaths in [clk-10, clk+50]
            hd_lo = bisect.bisect_left(all_death_clks, clk - 10)
            hd_hi = bisect.bisect_right(all_death_clks, clk + 50)
            nearby_deaths = 0
            for di in range(hd_lo, hd_hi):
                _, dx_h, dy_h, _ = all_hero_deaths[di]
                if math.hypot(dx_h - sx, dy_h - sy) <= 2400.0:
                    nearby_deaths += 1
                    if nearby_deaths >= 2:
                        break
            if nearby_deaths >= 2:
                filter_stats["drop_teamfight_deaths"] += 1
                continue

            # Filter 4: No big hero-kill gold burst (teamfight participation) in [clk, clk+45]
            kg_c = hk_kill_clks[hk]
            k0 = bisect.bisect_right(kg_c, clk)
            k1 = bisect.bisect_right(kg_c, clk + 45)
            kill_gold_45 = sum(hero_kill_gold_events[hk][ki][1] for ki in range(k0, k1))
            if kill_gold_45 >= 250:
                filter_stats["drop_teamfight_killgold"] += 1
                continue

            # Filter 5: Check highground defense / fountain time / mid-window 3-enemy clash
            base_ticks = 0
            in_hg_defense = False
            tf_mid = False
            next_z_20 = z_idx
            end_sx, end_sy = sx, sy

            if z_idx == own_base_zone:
                # If any enemy near own base -> defending highground!
                if any(math.hypot(ex - float(own_base[0]), ey - float(own_base[1])) <= 3400.0 for ex, ey in enemies):
                    in_hg_defense = True

            if not in_hg_defense:
                for dt_chk in (5, 10, 15, 20, 25, 30, 40, 50, 60):
                    fs = clock_to_sample.get(clk + dt_chk)
                    if fs is None:
                        continue
                    cur_hx = None
                    cur_hy = None
                    en_pts: List[Tuple[float, float]] = []
                    for hh in fs.get("heroes", []):
                        if not hh.get("alive"):
                            continue
                        hht = int(hh.get("team", 0))
                        hhid = replay_hero_id(str(hh.get("hero", "")))
                        if hht == team and hhid == hid:
                            cur_hx = float(hh["x"])
                            cur_hy = float(hh["y"])
                        elif hht in (2, 3) and hht != team:
                            en_pts.append((float(hh["x"]), float(hh["y"])))
                    if cur_hx is None or cur_hy is None:
                        continue
                    if dt_chk == 20:
                        next_z_20 = geom.locate_zone(cur_hx, cur_hy)
                    if dt_chk == 60:
                        end_sx, end_sy = cur_hx, cur_hy
                    if geom.locate_zone(cur_hx, cur_hy) == own_base_zone:
                        base_ticks += 1
                    if dt_chk <= 30:
                        en_near = sum(1 for ex, ey in en_pts if math.hypot(ex - cur_hx, ey - cur_hy) <= 1800.0)
                        if en_near >= 3:
                            tf_mid = True
                            break

            if in_hg_defense or (z_idx == own_base_zone and base_ticks >= 2) or base_ticks >= 4:
                filter_stats["drop_base_hg"] += 1
                continue
            if tf_mid:
                filter_stats["drop_teamfight_mid"] += 1
                continue

            # Compute future 60s & 30s real creep+neutral net gold
            g60, g60_lane, g60_neut, g60_rem, cnt60 = window_gold(hk, clk, clk + _W_HORIZON)
            g30, _, _, _, _ = window_gold(hk, clk, clk + 30)

            # Drop pure AFK/DC windows (0 gold AND barely moved across 60s)
            if g60 <= 0.0 and math.hypot(end_sx - sx, end_sy - sy) < 400.0:
                filter_stats["drop_afk_zero"] += 1
                continue

            # Clip rare extreme anomalies (e.g., mega-stack + Alch) cleanly at 1600g/min
            g60_clamped = min(g60, 1600.0)
            rem_ratio = g60_rem / max(g60, 1.0)

            # -------- Build canonical 58-dim zero-skew feature vector (strictly causal <= clk) --------
            sec_of_min = clk % 60
            secs_to_spawn = (60 - sec_of_min) / 60.0
            phase = 2.0 * math.pi * (sec_of_min / 60.0)
            m_sin = math.sin(phase)
            m_cos = math.cos(phase)
            rune_urg = 1.0 if (clk >= 340 and ((clk % 120) >= 100 or (clk % 120) <= 10)) else 0.0

            lvl = float(self_h.get("level", 1))
            mins_now = max(clk / 60.0, 1.0)
            lvl_vs_clock = max(-2.0, min(2.0, (lvl - (1.0 + 0.58 * mins_now)) / 5.0))
            lh_now_i, nw_now_i = get_causal_lh_nw_at(hk, clk)
            lh_per_min_norm = min(2.0, (float(lh_now_i) / mins_now) / 12.0)
            nw_per_min_norm = min(2.0, (float(nw_now_i) / mins_now) / 700.0)
            past60_gold, _, _, _, _ = window_gold(hk, max(0, clk - 60), clk)
            past60_gold_norm = min(2.5, past60_gold / 600.0)

            sym_x = (side_sign * sx) / 8500.0
            sym_y = (side_sign * sy) / 8500.0
            diag_depth = 0.5 * (sym_x + sym_y)
            wing_pos = 0.5 * (sym_x - sym_y)
            d_own_base = min(1.5, math.hypot(sx - float(own_base[0]), sy - float(own_base[1])) / 14000.0)
            d_en_base = min(1.5, math.hypot(sx - float(enemy_base[0]), sy - float(enemy_base[1])) / 14000.0)

            # Camp availability & 7.42a scaled bounties
            alive_camps = get_alive_camp_mask(clk)
            dx_c = geom.camp_xy[:, 0] - sx
            dy_c = geom.camp_xy[:, 1] - sy
            dists_c = np.sqrt(dx_c * dx_c + dy_c * dy_c)

            avail_g_1200 = 0.0
            avail_g_1800 = 0.0
            avail_g_3000 = 0.0
            avail_cnt_2400 = 0.0
            avail_la_2400 = 0.0
            next_min_g_2400 = 0.0
            d_min_alive_camp = 9999.0
            d_min_ancient = 9999.0
            avail_anc_2200 = 0.0
            avail_flood_2400 = 0.0
            ally_camp_2400 = 0.0
            enemy_camp_2400 = 0.0
            ally_camps_total = 0
            ally_camps_cleared = 0

            for ci, camp in enumerate(geom.camps):
                dc = float(dists_c[ci])
                cg = camp.expected_gold_at(clk)
                eff_t = camp.effective_tier(clk)
                is_alive_c = bool(alive_camps[ci])
                if camp.zone_owner_side == team:
                    ally_camps_total += 1
                    if not is_alive_c:
                        ally_camps_cleared += 1
                if eff_t == "ancient":
                    if dc < d_min_ancient:
                        d_min_ancient = dc
                    if is_alive_c and dc <= 2200.0:
                        avail_anc_2200 = 1.0
                if dc <= 2400.0:
                    next_min_g_2400 += (1.0 - dc / 2400.0) * cg
                if is_alive_c:
                    if dc < d_min_alive_camp:
                        d_min_alive_camp = dc
                    if dc <= 1200.0:
                        avail_g_1200 += cg
                    if dc <= 1800.0:
                        avail_g_1800 += cg
                    if dc <= 3000.0:
                        avail_g_3000 += cg
                    if dc <= 2400.0:
                        avail_cnt_2400 += 1.0
                        if eff_t in ("large", "ancient"):
                            avail_la_2400 += cg
                        if camp.is_flooded:
                            avail_flood_2400 += cg
                        if camp.zone_owner_side == team:
                            ally_camp_2400 += cg
                        elif camp.zone_owner_side is not None:
                            enemy_camp_2400 += cg

            ally_cleared_frac = float(ally_camps_cleared) / max(ally_camps_total, 1)
            next_min_g_2400_norm = next_min_g_2400 / 400.0
            camp_respawn_urg = next_min_g_2400_norm * (1.0 - secs_to_spawn)

            # Lane splines & enemy lane creeps
            d_l0, d_l1, d_l2 = geom.dists_to_all_lanes(sx, sy)
            d_lanes = (d_l0, d_l1, d_l2)
            d_nearest_lane = min(1.5, min(d_lanes) / 3000.0)
            d_safe_lane = min(1.5, d_lanes[safe_lane_idx] / 6000.0)
            d_mid_lane = min(1.5, d_lanes[1] / 6000.0)
            d_off_lane = min(1.5, d_lanes[off_lane_idx] / 6000.0)

            d_min_en_creep = 9999.0
            en_creeps_2000 = 0
            en_creeps_3200 = 0
            for lc in f.get("lane_creeps", []):
                # Format: [team, x, y]
                if len(lc) >= 3 and int(lc[0]) != team:
                    dlc = math.hypot(float(lc[1]) - sx, float(lc[2]) - sy)
                    if dlc < d_min_en_creep:
                        d_min_en_creep = dlc
                    if dlc <= 2000.0:
                        en_creeps_2000 += 1
                    if dlc <= 3200.0:
                        en_creeps_3200 += 1

            d_twin_gate = 9999.0
            if geom.twin_gates.shape[0] > 0:
                tg_d = np.sqrt((geom.twin_gates[:, 0] - sx) ** 2 + (geom.twin_gates[:, 1] - sy) ** 2)
                d_twin_gate = float(np.min(tg_d))

            d_power_rune = 9999.0
            if geom.power_runes.shape[0] > 0:
                pr_d = np.sqrt((geom.power_runes[:, 0] - sx) ** 2 + (geom.power_runes[:, 1] - sy) ** 2)
                d_power_rune = float(np.min(pr_d))

            # Zone flags
            z_owner = geom.zone_owner_team[z_idx]
            z_is_ally = 1.0 if z_owner == team else 0.0
            z_is_enemy = 1.0 if (z_owner is not None and z_owner != team) else 0.0
            z_is_tri = 1.0 if z_idx in TRIANGLE_ZONE_SET else 0.0
            z_is_mj = 1.0 if z_idx in MAIN_JUNGLE_ZONE_SET else 0.0
            z_is_rm = 1.0 if z_idx in RIVER_OR_MID_ZONE_SET else 0.0
            z_is_ol = 1.0 if z_idx in OUTER_LANE_ZONE_SET else 0.0

            # Towers
            ally_tw = 0
            enemy_tw = 0
            d_nearest_ally_tw = 9999.0
            for tw in f.get("towers", []):
                if float(tw.get("health", 0.0)) <= 0.0:
                    continue
                tw_t = int(tw.get("team", 0))
                if tw_t == team:
                    ally_tw += 1
                    dt_w = math.hypot(float(tw["x"]) - sx, float(tw["y"]) - sy)
                    if dt_w < d_nearest_ally_tw:
                        d_nearest_ally_tw = dt_w
                elif tw_t in (2, 3):
                    enemy_tw += 1

            # Ally competition & causal enemy pressure proxy
            ally_comp = 0.0
            for ax, ay in allies:
                da = math.hypot(ax - sx, ay - sy)
                if da <= 2400.0:
                    ally_comp += 1.0 - (da / 2400.0)
            ally_comp = min(3.0, ally_comp)

            enemy_press = 0.0
            for ex, ey in enemies:
                de = math.hypot(ex - sx, ey - sy)
                if de <= 3600.0:
                    enemy_press += math.exp(-de / 1800.0)
            enemy_press = min(1.0, enemy_press)

            heur_pot = geom.heuristic_end_position_potential(sx, sy, team, enemy_press) / 24.0

            feats = [
                min(1.5, clk / 1800.0),
                secs_to_spawn,
                m_sin,
                m_cos,
                rune_urg,
                min(1.0, lvl / 25.0),
                lvl_vs_clock,
                hp_frac,
                max(0.0, min(1.5, (base_ms - 270.0) / 80.0)),
                arch_m,
                can_cross,
                is_anc,
                is_mob,
                is_tmid,
                lh_per_min_norm,
                nw_per_min_norm,
                past60_gold_norm,
                sym_x,
                sym_y,
                diag_depth,
                wing_pos,
                d_own_base,
                d_en_base,
                avail_g_1200 / 250.0,
                avail_g_1800 / 400.0,
                avail_g_3000 / 700.0,
                avail_cnt_2400 / 6.0,
                avail_la_2400 / 400.0,
                next_min_g_2400_norm,
                camp_respawn_urg,
                min(1.5, d_min_alive_camp / 3500.0),
                min(1.5, d_min_ancient / 5000.0),
                avail_anc_2200,
                avail_flood_2400 / 300.0,
                ally_camp_2400 / 500.0,
                enemy_camp_2400 / 500.0,
                ally_cleared_frac,
                d_nearest_lane,
                d_safe_lane,
                d_mid_lane,
                d_off_lane,
                min(1.5, d_min_en_creep / 4500.0),
                min(2.0, en_creeps_2000 / 6.0),
                min(2.0, en_creeps_3200 / 8.0),
                min(1.5, d_twin_gate / 6000.0),
                min(1.5, d_power_rune / 5000.0),
                z_is_ally,
                z_is_enemy,
                z_is_tri,
                z_is_mj,
                z_is_rm,
                z_is_ol,
                min(1.2, ally_tw / 11.0),
                min(1.2, enemy_tw / 11.0),
                min(1.5, d_nearest_ally_tw / 5000.0),
                ally_comp,
                enemy_press,
                heur_pot,
            ]
            assert len(feats) == len(FARM_VALUE_FEATURE_NAMES)
            X_rows.append(feats)
            y60_rows.append(g60_clamped)
            y60_lane_rows.append(min(g60_lane, 1200.0))
            y60_neut_rows.append(min(g60_neut, 1200.0))
            y30_rows.append(min(g30, 1000.0))
            rem_ratio_rows.append(rem_ratio)
            clk_rows.append(clk)
            zone_rows.append(z_idx)
            next_zone_rows.append(next_z_20)
            filter_stats["kept_pre_econ"] += 1

        if X_rows:
            trajectories.append(
                {
                    "match_id": match_id,
                    "game_build": game_build,
                    "team": team,
                    "role": role,
                    "hero_id": hid,
                    "source_tier": src_tier,
                    "match_source_code": match_src_code,
                    "weight": weight,
                    "expert_name": expert_name,
                    "is_illusion_multi": is_illusion,
                    "nw_15m": nw15,
                    "nw_20m": nw20,
                    "lh_15m": lh15,
                    "lh_20m": lh20,
                    "farm_6_20": farm_6_20,
                    "econ_score": econ_score,
                    "deaths_20m": deaths_20m,
                    "deaths_30m": deaths_30m,
                    "X": np.asarray(X_rows, dtype=np.float32),
                    "y_future60_gold": np.asarray(y60_rows, dtype=np.float32),
                    "y_future60_lane_gold": np.asarray(y60_lane_rows, dtype=np.float32),
                    "y_future60_neutral_gold": np.asarray(y60_neut_rows, dtype=np.float32),
                    "y_future30_gold": np.asarray(y30_rows, dtype=np.float32),
                    "remote_gold_ratio": np.asarray(rem_ratio_rows, dtype=np.float32),
                    "clock": np.asarray(clk_rows, dtype=np.int32),
                    "zone_idx": np.asarray(zone_rows, dtype=np.int16),
                    "next_zone_idx": np.asarray(next_zone_rows, dtype=np.int16),
                }
            )

    return {
        "status": "ok",
        "match_id": match_id,
        "game_build": game_build,
        "match_source_code": match_src_code,
        "trajectories": trajectories,
        "filter_stats": dict(filter_stats),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract & clean 7.42a Pos 1 / Pos 2 effective farming-window datasets."
    )
    parser.add_argument("--audit-dir", type=Path, default=Path("data/replay_audit_v4"))
    parser.add_argument("--geom", type=Path, default=None, help="Path to 7.42a map_geometry_7.42a.json")
    parser.add_argument("--roster", type=Path, default=Path("tools/fog_model/pro_experts_roster.json"))
    parser.add_argument("--pos-rates", type=Path, default=Path("assets/default_pos_rates.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("tools/farm_model/data"))
    parser.add_argument("--stride", type=int, default=10, help="Window sampling stride in seconds (default 10s).")
    parser.add_argument("--min-clock", type=int, default=360, help="Start of farming window (default 360s = 6:00).")
    parser.add_argument("--max-clock", type=int, default=1800, help="End of farming window (default 1800s = 30:00).")
    parser.add_argument("--horizon", type=int, default=60, help="Future net-gold horizon in seconds (default 60s).")
    parser.add_argument(
        "--econ-quantile",
        type=float,
        default=0.75,
        help="Same-hero 15/20m economy quantile threshold for non-whitelist trajectories (0.75 = top 25%%).",
    )
    parser.add_argument(
        "--max-deaths-20m",
        type=int,
        default=2,
        help="Max deaths by 20:00 for non-whitelist high-quantile trajectories (default 2).",
    )
    parser.add_argument(
        "--max-deaths-30m",
        type=int,
        default=5,
        help="Max deaths by 30:00 for non-whitelist high-quantile trajectories (default 5).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(2, min(8, (os.cpu_count() or 4) - 1)),
        help="Parallel replay parser worker processes.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on replay files for quick smoke test.")
    args = parser.parse_args()

    t0 = time.monotonic()
    geom_path = args.geom or default_geom_path()
    # Validate 7.42a geometry and roster in main process first
    _ = MapGeometry742a(geom_path)
    archetypes, _ = load_pro_experts_roster(args.roster)
    hero_names = load_hero_display_names()

    experts_manifest_path = args.audit_dir / "pro_experts_manifest_7.42a.json"
    experts_manifest = (
        json.loads(experts_manifest_path.read_text(encoding="utf-8"))
        if experts_manifest_path.exists()
        else {"patch": TARGET_PATCH, "matches": {}}
    )
    if experts_manifest.get("patch") != TARGET_PATCH:
        raise ValueError(f"pro_experts_manifest patch mismatch: {experts_manifest.get('patch')!r}")

    match_sources_path = args.audit_dir / "match_sources.json"
    match_sources = (
        json.loads(match_sources_path.read_text(encoding="utf-8"))
        if match_sources_path.exists()
        else {}
    )

    # Collect unique replay paths (.json.gz preferred over .json)
    by_stem: Dict[str, Path] = {}
    for p in sorted(args.audit_dir.glob("*.json")):
        stem = p.name.removesuffix(".json")
        if stem.isdigit():
            by_stem[stem] = p
    for p in sorted(args.audit_dir.glob("*.json.gz")):
        stem = p.name.removesuffix(".json.gz")
        if stem.isdigit():
            by_stem[stem] = p

    replay_paths = [str(by_stem[k]) for k in sorted(by_stem.keys())]
    if args.limit > 0:
        replay_paths = replay_paths[: args.limit]

    print(
        f"[EXTRACT] Scanning {len(replay_paths)} replay files in {args.audit_dir} "
        f"(patch={TARGET_PATCH}, build>={MIN_GAME_BUILD}, stride={args.stride}s, "
        f"window={args.min_clock}..{args.max_clock}s, econ_q={args.econ_quantile:.2f}, workers={args.workers})",
        flush=True,
    )

    status_counts: Counter[str] = Counter()
    global_filter_stats: Counter[str] = Counter()
    all_trajs: Dict[str, List[Dict[str, Any]]] = {"pos1": [], "pos2": []}
    verified_builds: Counter[int] = Counter()
    verified_matches_by_src: Counter[int] = Counter()

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(
            str(geom_path),
            str(args.pos_rates),
            str(args.roster),
            experts_manifest,
            match_sources,
            args.stride,
            args.min_clock,
            args.max_clock,
            args.horizon,
        ),
    ) as pool:
        done_n = 0
        for res in pool.map(_process_single_replay, replay_paths, chunksize=4):
            done_n += 1
            st = res.get("status", "unknown")
            status_counts[st] += 1
            if st == "ok":
                verified_builds[int(res["game_build"])] += 1
                verified_matches_by_src[int(res["match_source_code"])] += 1
                for k, v in (res.get("filter_stats") or {}).items():
                    global_filter_stats[k] += int(v)
                for tr in res.get("trajectories", []):
                    all_trajs[tr["role"]].append(tr)
            if done_n % 100 == 0 or done_n == len(replay_paths):
                print(
                    f"  [PROGRESS] {done_n}/{len(replay_paths)} files | "
                    f"pos1_trajs={len(all_trajs['pos1'])}, pos2_trajs={len(all_trajs['pos2'])} "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "patch": TARGET_PATCH,
        "min_game_build": MIN_GAME_BUILD,
        "feature_dim": len(FARM_VALUE_FEATURE_NAMES),
        "feature_names": FARM_VALUE_FEATURE_NAMES,
        "pinned_heldout_excluded": sorted(PINNED_HELDOUT_MATCH_IDS),
        "files_scanned": len(replay_paths),
        "status_counts": dict(status_counts),
        "verified_builds": {str(k): v for k, v in sorted(verified_builds.items())},
        "verified_matches_by_source": {
            "pro_experts": verified_matches_by_src[3],
            "pro": verified_matches_by_src[2],
            "pro_or_immortal": verified_matches_by_src[1],
            "divine_or_public": verified_matches_by_src[0],
        },
        "window_filter_counts": dict(global_filter_stats),
        "econ_quantile": args.econ_quantile,
        "max_deaths_20m": args.max_deaths_20m,
        "roles": {},
    }

    # Pass 2: Role-separated same-hero top-quantile economy & low-death filtering + NPZ export
    for role in ("pos1", "pos2"):
        trajs = all_trajs[role]
        by_hero_econs: Dict[int, List[float]] = defaultdict(list)
        all_econs: List[float] = []
        for tr in trajs:
            if tr["econ_score"] > 0.0:
                by_hero_econs[tr["hero_id"]].append(tr["econ_score"])
                all_econs.append(tr["econ_score"])

        role_p75 = float(np.quantile(all_econs, args.econ_quantile)) if all_econs else 0.0
        role_p40 = float(np.quantile(all_econs, 0.40)) if all_econs else 0.0
        hero_thresh: Dict[int, float] = {}
        for hid, vals in by_hero_econs.items():
            hq = float(np.quantile(vals, args.econ_quantile))
            # Empirical Bayes shrinkage toward role p75 when a hero has <6 observations
            alpha = min(1.0, len(vals) / 6.0)
            hero_thresh[hid] = alpha * hq + (1.0 - alpha) * role_p75

        kept_trajs: List[Dict[str, Any]] = []
        drop_reasons = Counter()
        for tr in trajs:
            hid = tr["hero_id"]
            src_tier = tr["source_tier"]
            thresh = hero_thresh.get(hid, role_p75)
            d20 = tr["deaths_20m"]
            d30 = tr["deaths_30m"]
            ec = tr["econ_score"]

            if src_tier >= 2:
                # Curated Tier 1 / Tier 2 pro expert: keep unless severe feed/stomp loss
                if d20 > 3:
                    drop_reasons["expert_high_deaths"] += 1
                    continue
                if ec > 0.0 and ec < role_p40 * 0.85:
                    drop_reasons["expert_stomp_low_econ"] += 1
                    continue
                tr["passed_strict_quantile"] = 1 if (ec >= thresh and d20 <= args.max_deaths_20m) else 0
                kept_trajs.append(tr)
            else:
                # Non-whitelist trajectory (other pro / immortal / divine): strict top 20-25% econ + low deaths
                if d20 > args.max_deaths_20m or d30 > args.max_deaths_30m:
                    drop_reasons["pool_high_deaths"] += 1
                    continue
                if ec < thresh:
                    drop_reasons["pool_below_quantile"] += 1
                    continue
                tr["passed_strict_quantile"] = 1
                kept_trajs.append(tr)

        if not kept_trajs:
            print(f"[WARN] Role {role} has 0 kept trajectories after filtering!", flush=True)
            report["roles"][role] = {"trajectories_total": len(trajs), "trajectories_kept": 0}
            continue

        # Concatenate arrays
        X = np.concatenate([t["X"] for t in kept_trajs], axis=0)
        y60 = np.concatenate([t["y_future60_gold"] for t in kept_trajs], axis=0)
        y60_lane = np.concatenate([t["y_future60_lane_gold"] for t in kept_trajs], axis=0)
        y60_neut = np.concatenate([t["y_future60_neutral_gold"] for t in kept_trajs], axis=0)
        y30 = np.concatenate([t["y_future30_gold"] for t in kept_trajs], axis=0)
        rem_ratio = np.concatenate([t["remote_gold_ratio"] for t in kept_trajs], axis=0)
        clocks = np.concatenate([t["clock"] for t in kept_trajs], axis=0)
        zones = np.concatenate([t["zone_idx"] for t in kept_trajs], axis=0)
        next_zones = np.concatenate([t["next_zone_idx"] for t in kept_trajs], axis=0)

        lens = [t["X"].shape[0] for t in kept_trajs]
        match_ids = np.concatenate([np.full(n, t["match_id"], dtype=np.int64) for n, t in zip(lens, kept_trajs)])
        hero_ids = np.concatenate([np.full(n, t["hero_id"], dtype=np.int32) for n, t in zip(lens, kept_trajs)])
        teams = np.concatenate([np.full(n, t["team"], dtype=np.int8) for n, t in zip(lens, kept_trajs)])
        source_tiers = np.concatenate([np.full(n, t["source_tier"], dtype=np.int8) for n, t in zip(lens, kept_trajs)])
        match_src_codes = np.concatenate(
            [np.full(n, t["match_source_code"], dtype=np.int8) for n, t in zip(lens, kept_trajs)]
        )
        weights = np.concatenate([np.full(n, t["weight"], dtype=np.float32) for n, t in zip(lens, kept_trajs)])
        is_illusion = np.concatenate(
            [np.full(n, t["is_illusion_multi"], dtype=np.int8) for n, t in zip(lens, kept_trajs)]
        )
        nw15_arr = np.concatenate([np.full(n, t["nw_15m"], dtype=np.int32) for n, t in zip(lens, kept_trajs)])
        nw20_arr = np.concatenate([np.full(n, t["nw_20m"], dtype=np.int32) for n, t in zip(lens, kept_trajs)])

        # Strict assertion: ZERO held-out leakage!
        overlap = set(int(m) for m in np.unique(match_ids)) & PINNED_HELDOUT_MATCH_IDS
        assert not overlap, f"CRITICAL LEAKAGE: held-out match_ids present in {role}: {overlap}"

        out_npz = args.out_dir / f"farm_dataset_{role}_{TARGET_PATCH}.npz"
        np.savez_compressed(
            out_npz,
            patch=np.array(TARGET_PATCH),
            role=np.array(role),
            feature_names=np.array(FARM_VALUE_FEATURE_NAMES),
            X=X,
            y_future60_gold=y60,
            y_future60_lane_gold=y60_lane,
            y_future60_neutral_gold=y60_neut,
            y_future30_gold=y30,
            remote_gold_ratio=rem_ratio,
            clock=clocks,
            zone_idx=zones,
            next_zone_idx=next_zones,
            match_id=match_ids,
            hero_id=hero_ids,
            team=teams,
            source_tier=source_tiers,
            match_source_code=match_src_codes,
            sample_weight=weights,
            is_illusion_multi=is_illusion,
            nw_15m=nw15_arr,
            nw_20m=nw20_arr,
        )

        # Compute rich role summary stats
        unique_matches = len(np.unique(match_ids))
        unique_heroes = len(np.unique(hero_ids))
        ill_mask = is_illusion == 1
        ill_windows = int(np.sum(ill_mask))
        single_windows = int(np.sum(~ill_mask))
        ill_ratio = ill_windows / max(len(y60), 1)
        expert_t1_win = int(np.sum(source_tiers == 3))
        expert_t2_win = int(np.sum(source_tiers == 2))
        pool_win = int(np.sum(source_tiers == 1))
        expert_matches = len(np.unique(match_ids[source_tiers >= 2]))
        pro_matches = len(np.unique(match_ids[match_src_codes >= 2]))

        arch_counts = Counter(hero_archetype_bucket(int(h), archetypes) for h in hero_ids)
        top_heroes = [
            {"hero_id": int(h), "name": hero_names.get(int(h), str(h)), "windows": int(c)}
            for h, c in Counter(int(h) for h in hero_ids).most_common(12)
        ]
        expert_counts = Counter(t["expert_name"] for t in kept_trajs if t["expert_name"])

        role_summary = {
            "npz_path": str(out_npz),
            "trajectories_candidate": len(trajs),
            "trajectories_kept": len(kept_trajs),
            "drop_reasons": dict(drop_reasons),
            "unique_matches": unique_matches,
            "pro_expert_matches": expert_matches,
            "pro_tournament_matches": pro_matches,
            "unique_heroes": unique_heroes,
            "total_windows": int(len(y60)),
            "single_body_windows": single_windows,
            "illusion_multi_windows": ill_windows,
            "illusion_multi_ratio": round(ill_ratio, 4),
            "windows_by_weight_tier": {
                "tier1_3x": expert_t1_win,
                "tier2_2x": expert_t2_win,
                "high_quantile_pool_1x": pool_win,
            },
            "archetype_window_counts": dict(arch_counts),
            "y_future60_gold_mean_single": round(float(np.mean(y60[~ill_mask])), 2) if single_windows else 0.0,
            "y_future60_gold_std_single": round(float(np.std(y60[~ill_mask])), 2) if single_windows else 0.0,
            "y_future60_gold_mean_illusion": round(float(np.mean(y60[ill_mask])), 2) if ill_windows else 0.0,
            "remote_gold_ratio_single": round(float(np.mean(rem_ratio[~ill_mask])), 4) if single_windows else 0.0,
            "remote_gold_ratio_illusion": round(float(np.mean(rem_ratio[ill_mask])), 4) if ill_windows else 0.0,
            "role_econ_p75": round(role_p75, 4),
            "top_experts_trajs": dict(expert_counts.most_common(15)),
            "top_heroes_windows": top_heroes,
        }
        report["roles"][role] = role_summary

        print(
            f"\n[{role.upper()}] Saved {out_npz} ({out_npz.stat().st_size / 1024:.1f} KB)\n"
            f"  Matches: {unique_matches} (pro_experts={expert_matches}, pro_tourney={pro_matches}) | Heroes: {unique_heroes}\n"
            f"  Trajs: {len(kept_trajs)}/{len(trajs)} kept | Windows: {len(y60):,} "
            f"(single={single_windows:,}, illusion_multi={ill_windows:,} [{ill_ratio*100:.2f}%])\n"
            f"  Weights: T1(3x)={expert_t1_win:,}, T2(2x)={expert_t2_win:,}, Pool(1x)={pool_win:,}\n"
            f"  y_future60_gold (single): mean={role_summary['y_future60_gold_mean_single']:.1f} "
            f"std={role_summary['y_future60_gold_std_single']:.1f} | "
            f"illusion mean={role_summary['y_future60_gold_mean_illusion']:.1f} "
            f"(remote_ratio single={role_summary['remote_gold_ratio_single']:.3f} vs "
            f"illusion={role_summary['remote_gold_ratio_illusion']:.3f})",
            flush=True,
        )

    report_path = args.out_dir / f"extract_report_{TARGET_PATCH}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Extraction report -> {report_path} (elapsed={time.monotonic() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
