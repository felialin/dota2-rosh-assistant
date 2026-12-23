#!/usr/bin/env python3
"""
Offline Dota 2 7.42a Static Meta Snapshot Builder (Zero-Scraper Data Layer).

Sources (100% Official APIs, zero HTML/DOM scraping):
  1. Official STRATZ GraphQL API (`https://api.stratz.com/graphql`) when
     `STRATZ_API_TOKEN` is provided (primary high-volume bracket/position stats).
  2. Official OpenDota Public API (`https://api.opendota.com/api/...`) +
     Valve Official Datafeed (`https://www.dota2.com/datafeed/...`) — works with
     ZERO API keys as a complete standalone pipeline or as a supplement/fallback.

Outputs a compact `< 2 MB` static JSON snapshot (`meta_snapshot_7.42a.json`) containing:
  - Strict patch provenance (`"patch": "7.42a"`)
  - Per-bracket hero stats, base Log-Odds, Pos 1..5 rates & qualification bitmasks
  - Full N*(N-1)/2 upper-triangular Bayesian-smoothed Log-Odds Synergy (`with`)
    and antisymmetric Counter (`vs`) matrices in milli-logits (`i16`)
  - Per-hero x viable-position item build timing quantiles (p25/p50/p75 min),
    buy rates, Empirical Bayes winrate lift, starting sets, lategame items,
    T1-T4 neutral items, and enemy-matchup item surge deltas.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
DEFAULT_PATCH = "7.42a"
MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024  # Strict < 2 MB client budget

OPENDOTA_BASE = "https://api.opendota.com/api"
STRATZ_GQL_URL = "https://api.stratz.com/graphql"
VALVE_HERO_FEED = "https://www.dota2.com/datafeed/herolist?language=schinese"
VALVE_ITEM_FEED = "https://www.dota2.com/datafeed/itemlist?language=schinese"

# Empirical Bayes hyperparameters
PRIOR_HERO_STRENGTH = 20.0   # Pseudo-games pulling base hero WR toward 0.50
PRIOR_PAIR_STRENGTH = 45.0   # Pseudo-games pulling pair WR toward null Log-Odds
PRIOR_ITEM_STRENGTH = 18.0   # Pseudo-games pulling item WR lift toward 0.0
MAX_ABS_MILLI_LOGIT = 1500   # +/- 1.500 log-odds clamp (prevents extreme outliers)

# Bracket definitions for OpenDota public_matches (`avg_rank_tier`)
# OpenDota rank_tier: 10s=Herald, 20s=Guardian, 30s=Crusader, 40s=Archon,
#                     50s=Legend, 60s=Ancient, 70s=Divine, 80s=Immortal.
BRACKET_SPECS: Dict[str, Dict[str, Any]] = {
    "DIVINE": {
        "min_rank": 70,
        "max_rank": 100,
        "hero_stats_keys": [("7_pick", "7_win"), ("8_pick", "8_win")],
        "stratz_brackets": ["DIVINE_IMMORTAL"],
    },
    "ANCIENT": {
        "min_rank": 60,
        "max_rank": 69,
        "hero_stats_keys": [("6_pick", "6_win")],
        "stratz_brackets": ["ANCIENT"],
    },
    "ALL": {
        "min_rank": 10,
        "max_rank": 100,
        "hero_stats_keys": [("pub_pick", "pub_win")],
        "stratz_brackets": [
            "HERALD_GUARDIAN",
            "CRUSADER_ARCHON",
            "LEGEND_ANCIENT",
            "DIVINE_IMMORTAL",
        ],
    },
}

# Item slug normalization matching src/builds.rs::normalize_item_slug
ITEM_SLUG_ALIASES: Dict[str, str] = {
    "manta_style": "manta",
    "bkb": "black_king_bar",
    "linkens_sphere": "sphere",
    "eye_of_skadi": "skadi",
    "scythe_of_vyse": "sheepstick",
    "aghanims_scepter": "ultimate_scepter",
    "aghanims_blessing": "ultimate_scepter_2",
    "skull_basher": "basher",
    "battle_fury": "bfury",
    "assault_cuirass": "assault",
    "heart_of_tarrasque": "heart",
    "daedalus": "greater_crit",
    "crystalys": "lesser_crit",
    "pipe_of_insight": "pipe",
    "euls_scepter": "cyclone",
    "euls_scepter_of_divinity": "cyclone",
    "shadow_blade": "invis_sword",
    "orchid_malevolence": "orchid",
    "gleipnir": "gungir",
    "refresher_orb": "refresher",
    "parasma": "devastator",
    "khanda": "angels_demise",
    "blink_dagger": "blink",
    "ghost_scepter": "ghost",
    "boots_of_travel": "travel_boots",
    "boots_of_travel_2": "travel_boots_2",
    "armlet_of_mordiggian": "armlet",
    "vladmirs_offering": "vladmir",
    "drums_of_endurance": "ancient_janggo",
    "drum_of_endurance": "ancient_janggo",
    "divine_rapier": "rapier",
    "gem_of_true_sight": "gem",
    "boots_of_speed": "boots",
    "iron_branch": "branches",
}

SKIP_TIMELINE_ITEMS = {
    "tango", "clarity", "flask", "enchanted_mango", "faerie_fire", "branches",
    "slippers", "mantle", "gauntlets", "circlet", "iron_branch", "quelling_blade",
    "stout_shield", "tpscroll", "ward_observer", "ward_sentry", "ward_dispenser",
    "smoke_of_deceit", "dust", "blood_grenade", "blight_stone", "orb_of_frost",
    "orb_of_venom", "boots", "gloves", "boots_of_elves", "robe", "belt_of_strength",
    "band_of_elvenskin", "blade_of_alacrity", "ogre_axe", "staff_of_wizardry",
    "mithril_hammer", "broadsword", "claymore", "javelin", "chainmail",
    "helm_of_iron_will", "platemail", "quarterstaff", "sage_mask",
    "ring_of_protection", "ring_of_regen", "ring_of_health", "void_stone",
    "energy_booster", "vitality_booster", "point_booster", "diadem",
    "tiara_of_selemene", "cornucopia", "fluffy_hat", "sobi_mask", "cloak",
    "blitz_knuckles", "voodoo_mask", "shadow_amulet", "wind_lace", "crown",
    "talisman_of_evasion", "eagle", "reaver", "mystic_staff", "ultimate_orb",
    "demon_edge", "relic", "hyperstone", "gem", "cheese", "famango",
    "great_famango", "greater_famango", "refresher_shard", "magic_stick",
    "orb_of_blight", "aegis", "aghanims_shard_roshan", "courier", "flying_courier",
    "ring_of_tarrasque", "broadsword", "blades_of_attack", "infused_raindrop",
    "ring_of_basilius", "headdress", "buckler", "lifesteal", "morbid_mask",
    "oblivion_staff", "pers", "soul_booster",
}

BOOT_ITEMS = {
    "power_treads", "phase_boots", "arcane_boots", "tranquil_boots",
    "travel_boots", "travel_boots_2", "guardian_greaves", "boots_of_bearing",
}

EARLY_TRINKET_ITEMS = {
    "magic_wand", "bottle", "null_talisman", "wraith_band", "bracer",
    "soul_ring", "orb_of_corrosion", "falcon_blade", "urn_of_shadows",
    "hand_of_midas",
}

SUPPORT_PREFERRED_ITEMS = {
    "arcane_boots", "tranquil_boots", "glimmer_cape", "force_staff",
    "solar_crest", "pavise", "aether_lens", "ghost", "blink", "cyclone",
    "spirit_vessel", "urn_of_shadows", "lotus_orb", "guardian_greaves",
    "boots_of_bearing", "ancient_janggo", "vladmir", "pipe", "mekansm",
    "holy_locket", "rod_of_atos", "gungir", "sheepstick", "aeon_disk",
    "wind_waker", "ethereal_blade", "aghanims_shard", "ultimate_scepter",
    "magic_wand", "boots_of_bearing", "crimson_guard", "shivas_guard",
}

CARRY_ONLY_ITEMS = {
    "bfury", "mjollnir", "maelstrom", "manta", "butterfly", "skadi", "satanic",
    "greater_crit", "monkey_king_bar", "desolator", "abyssal_blade", "basher",
    "mask_of_madness", "dragon_lance", "hurricane_pike", "diffusal_blade",
    "disperser", "echo_sabre", "harpoon", "radiance", "silver_edge", "armlet",
    "sange_and_yasha", "kaya_and_sange", "yasha_and_kaya", "rapier", "nullifier",
    "bloodthorn", "devastator", "angels_demise", "moon_shard",
}

REACTIVE_COUNTER_ITEMS = {
    "black_king_bar", "sphere", "manta", "cyclone", "disperser", "lotus_orb",
    "glimmer_cape", "force_staff", "ghost", "orchid", "bloodthorn", "sheepstick",
    "gungir", "monkey_king_bar", "silver_edge", "skadi", "shivas_guard",
    "spirit_vessel", "nullifier", "heavens_halberd", "pipe", "crimson_guard",
    "eternal_shroud", "mage_slayer", "mjollnir", "aeon_disk", "butterfly",
    "blade_mail", "blink", "hurricane_pike", "satanic", "solar_crest",
}


# =============================================================================
# Core Bayesian Log-Odds & Quantile Math (Pure, Deterministic, Unit-Tested)
# =============================================================================

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def logit(p: float) -> float:
    p_c = clamp(p, 1e-6, 1.0 - 1e-6)
    return math.log(p_c / (1.0 - p_c))


def empirical_bayes_base_logit(
    games: float,
    wins: float,
    prior_strength: float = PRIOR_HERO_STRENGTH,
    prior_p: float = 0.5,
) -> float:
    """Empirical Bayes smoothed base log-odds for a single hero."""
    if games <= 0.0:
        return logit(prior_p)
    p_hat = (wins + prior_strength * prior_p) / (games + prior_strength)
    return logit(p_hat)


def empirical_bayes_synergy_log_odds(
    theta_i: float,
    theta_j: float,
    games: float,
    wins: float,
    prior_strength: float = PRIOR_PAIR_STRENGTH,
) -> float:
    """
    Bayesian-smoothed Log-Odds synergy delta Delta_with(i, j):
      p0    = sigmoid(theta_i + theta_j)
      p_hat = (wins + K * p0) / (games + K)
      delta = logit(p_hat) - (theta_i + theta_j)

    Properties:
      - Exactly 0.0 when games == 0 (safe zero-sample shrinkage).
      - Symmetric: Delta_with(i, j) == Delta_with(j, i).
    """
    if games <= 0.0:
        return 0.0
    null_logit = theta_i + theta_j
    p0 = sigmoid(null_logit)
    p_hat = (wins + prior_strength * p0) / (games + prior_strength)
    return logit(p_hat) - null_logit


def empirical_bayes_counter_log_odds(
    theta_i: float,
    theta_j: float,
    games: float,
    wins_i: float,
    prior_strength: float = PRIOR_PAIR_STRENGTH,
) -> float:
    """
    Bayesian-smoothed Log-Odds counter delta Delta_vs(i, j) (i's advantage over j):
      p0    = sigmoid(theta_i - theta_j)
      p_hat = (wins_i + K * p0) / (games + K)
      delta = logit(p_hat) - (theta_i - theta_j)

    Properties:
      - Exactly 0.0 when games == 0.
      - Strictly antisymmetric: Delta_vs(j, i) == -Delta_vs(i, j).
    """
    if games <= 0.0:
        return 0.0
    null_logit = theta_i - theta_j
    p0 = sigmoid(null_logit)
    p_hat = (wins_i + prior_strength * p0) / (games + prior_strength)
    return logit(p_hat) - null_logit


def quantize_milli_logit(delta: float) -> int:
    v = int(round(delta * 1000.0))
    return max(-MAX_ABS_MILLI_LOGIT, min(MAX_ABS_MILLI_LOGIT, v))


def upper_triangle_index(i: int, j: int, n: int) -> int:
    """Maps 0 <= i < j < n to flat upper-triangle index in 0 .. n*(n-1)//2 - 1."""
    assert 0 <= i < j < n, f"invalid triangle indices ({i}, {j}) for n={n}"
    return i * n - (i * (i + 1)) // 2 + (j - i - 1)


def weighted_quantiles(
    samples: Sequence[Tuple[float, float]],
    probs: Sequence[float] = (0.25, 0.50, 0.75),
) -> Tuple[float, ...]:
    """
    Computes exact piecewise-linear weighted quantiles from (value, weight) pairs.
    Guarantees monotonic non-decreasing output (p25 <= p50 <= p75).
    """
    clean = sorted((float(v), float(w)) for v, w in samples if w > 0.0 and math.isfinite(v))
    if not clean:
        return tuple(0.0 for _ in probs)
    total = sum(w for _, w in clean)
    if total <= 0.0:
        return tuple(clean[0][0] for _ in probs)

    # Collapse identical values
    merged: List[Tuple[float, float]] = []
    for v, w in clean:
        if merged and abs(merged[-1][0] - v) < 1e-9:
            merged[-1] = (merged[-1][0], merged[-1][1] + w)
        else:
            merged.append((v, w))

    if len(merged) == 1:
        return tuple(merged[0][0] for _ in probs)

    # Midpoint cumulative weights for unbiased quantile interpolation
    cums: List[Tuple[float, float]] = []
    acc = 0.0
    for v, w in merged:
        mid = (acc + 0.5 * w) / total
        cums.append((mid, v))
        acc += w

    out: List[float] = []
    for p in probs:
        if p <= cums[0][0]:
            out.append(cums[0][1])
            continue
        if p >= cums[-1][0]:
            out.append(cums[-1][1])
            continue
        val = cums[-1][1]
        for idx in range(len(cums) - 1):
            c0, v0 = cums[idx]
            c1, v1 = cums[idx + 1]
            if c0 <= p <= c1:
                t = (p - c0) / max(c1 - c0, 1e-12)
                val = v0 + t * (v1 - v0)
                break
        out.append(val)
    return tuple(out)


def normalize_item_slug(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("item_"):
        s = s[5:]
    return ITEM_SLUG_ALIASES.get(s, s)


def is_major_or_boot_item(slug: str) -> bool:
    if not slug or slug.startswith("recipe_"):
        return False
    return slug not in SKIP_TIMELINE_ITEMS


def empirical_bayes_wr_lift_pct(
    item_games: float,
    item_wins: float,
    base_wr: float,
    prior_strength: float = PRIOR_ITEM_STRENGTH,
) -> float:
    """Empirical Bayes shrunk winrate lift in percentage points (e.g. +4.2)."""
    if item_games <= 0.0:
        return 0.0
    p0 = clamp(base_wr, 0.25, 0.75)
    p_hat = (item_wins + prior_strength * p0) / (item_games + prior_strength)
    return (p_hat - p0) * 100.0


# =============================================================================
# HTTP Helpers with Retry & Rate-Limit Etiquette
# =============================================================================

class ApiClient:
    def __init__(
        self,
        opendota_key: Optional[str] = None,
        stratz_token: Optional[str] = None,
        timeout: float = 30.0,
        max_retries: int = 4,
    ) -> None:
        self.opendota_key = (opendota_key or "").strip() or None
        self.stratz_token = (stratz_token or "").strip() or None
        self.timeout = timeout
        self.max_retries = max_retries
        self._od_lock = threading.Lock()
        self._od_next_ts = 0.0

    def _pace_opendota(self) -> None:
        min_gap = 0.12 if self.opendota_key else 1.08
        with self._od_lock:
            now = time.monotonic()
            wait = self._od_next_ts - now
            if wait > 0:
                self._od_next_ts += min_gap
            else:
                self._od_next_ts = now + min_gap
                wait = 0.0
        if wait > 0:
            time.sleep(wait)

    def get_json(
        self,
        url: str,
        params: Optional[Dict[str, str]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        q = dict(params or {})
        is_opendota = url.startswith(OPENDOTA_BASE)
        if self.opendota_key and is_opendota and "api_key" not in q:
            q["api_key"] = self.opendota_key
        full_url = url
        if q:
            sep = "&" if "?" in full_url else "?"
            full_url = f"{full_url}{sep}{urllib.parse.urlencode(q)}"
        req_headers = {"User-Agent": "dota2-rosh-assistant-snapshot/1.0"}
        if headers:
            req_headers.update(headers)

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            if is_opendota:
                self._pace_opendota()
            try:
                req = urllib.request.Request(full_url, headers=req_headers, method="GET")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 429:
                    retry_after = e.headers.get("Retry-After")
                    sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else (2.5 * (attempt + 1))
                    time.sleep(min(sleep_s, 30.0))
                    continue
                if e.code >= 500:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
            except Exception as e:
                last_err = e
                time.sleep(1.2 * (attempt + 1))
        raise RuntimeError(f"GET {url} failed after {self.max_retries} retries: {last_err}")

    def post_graphql(self, query: str, variables: Optional[Dict[str, Any]] = None) -> Any:
        if not self.stratz_token:
            raise RuntimeError("STRATZ_API_TOKEN is not configured")
        payload = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.stratz_token}",
            "User-Agent": "STRATZ_API",
        }
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    STRATZ_GQL_URL, data=payload, headers=req_headers, method="POST"
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict) and data.get("errors"):
                    raise RuntimeError(f"STRATZ GraphQL error: {data['errors'][:2]}")
                return data.get("data", {})
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 429:
                    time.sleep(min(3.0 * (attempt + 1), 30.0))
                    continue
                if e.code >= 500:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"STRATZ GraphQL failed after retries: {last_err}")

    def explorer_sql(self, sql: str) -> List[Dict[str, Any]]:
        # OpenDota /explorer has a stricter burst limit than regular REST endpoints.
        if not self.opendota_key:
            time.sleep(1.5)
        data = self.get_json(f"{OPENDOTA_BASE}/explorer", params={"sql": sql})
        if isinstance(data, dict) and data.get("err"):
            raise RuntimeError(f"OpenDota Explorer SQL error: {data['err']}")
        return list(data.get("rows") or [])


# =============================================================================
# Valve Official Item & Patch Metadata
# =============================================================================

def fetch_valve_item_catalog(client: ApiClient) -> Tuple[Dict[int, str], set[str]]:
    """Returns (item_id -> normalized_slug, set_of_valid_742a_slugs) from Valve official feed."""
    feed = client.get_json(VALVE_ITEM_FEED)
    rows = feed.get("result", {}).get("data", {}).get("itemabilities", [])
    id_to_slug: Dict[int, str] = {}
    valid_slugs: set[str] = set()
    for row in rows:
        iid = int(row.get("id", 0))
        name = str(row.get("name", ""))
        if not name or name.startswith("item_recipe_"):
            continue
        slug = normalize_item_slug(name)
        if iid > 0 and slug:
            id_to_slug[iid] = slug
            valid_slugs.add(slug)
    return id_to_slug, valid_slugs


def resolve_patch_start_ts(client: ApiClient, target_patch: str) -> int:
    """
    Resolves the exact Unix timestamp when `target_patch` (e.g. '7.42a' -> major '7.42')
    was released from OpenDota `/api/constants/patch`. Strictly refuses legacy patches.
    """
    major = target_patch.rstrip("abcdefghijklmnopqrstuvwxyz")
    patches = client.get_json(f"{OPENDOTA_BASE}/constants/patch")
    for row in reversed(patches):
        name = str(row.get("name", ""))
        if name == target_patch or name == major:
            iso = str(row.get("date", ""))
            ts = int(dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())
            return ts
    raise RuntimeError(
        f"Target patch {target_patch!r} (major {major!r}) not found in OpenDota /constants/patch"
    )


# =============================================================================
# Source A: STRATZ Official GraphQL Collector (when STRATZ_API_TOKEN is set)
# =============================================================================

STRATZ_MATCHUP_QUERY = """
query RoshMetaMatchUp($heroId: Short!, $brackets: [BracketBasicEnum]) {
  heroStats {
    matchUp(heroId: $heroId, bracketBasicIds: $brackets, take: 150) {
      heroId
      vs { heroId2 matchCount winCount }
      with { heroId2 matchCount winCount }
    }
  }
}
"""

STRATZ_HERO_POS_QUERY = """
query RoshMetaHeroPos($brackets: [BracketBasicEnum]) {
  heroStats {
    stats(bracketBasicIds: $brackets, groupByPosition: true) {
      heroId
      position
      matchCount
      winCount
    }
  }
}
"""

STRATZ_ITEMS_QUERY = """
query RoshMetaHeroItems($heroId: Short!, $brackets: [BracketBasicEnum], $positions: [MatchPlayerPositionType]) {
  heroStats {
    itemStartingPurchase(heroId: $heroId, bracketBasicIds: $brackets, positionIds: $positions) {
      itemId matchCount winCount
    }
    itemBootPurchase(heroId: $heroId, bracketBasicIds: $brackets, positionIds: $positions) {
      itemId matchCount winCount
    }
    itemFullPurchase(heroId: $heroId, bracketBasicIds: $brackets, positionIds: $positions) {
      itemId time matchCount winCount
    }
    itemNeutral(heroId: $heroId, bracketBasicIds: $brackets, positionIds: $positions) {
      itemId tier matchCount winCount
    }
  }
}
"""

STRATZ_POS_ENUMS = {
    1: "POSITION_1",
    2: "POSITION_2",
    3: "POSITION_3",
    4: "POSITION_4",
    5: "POSITION_5",
}


def parse_stratz_pos_enum(val: Any) -> Optional[int]:
    s = str(val or "").upper()
    for p, label in STRATZ_POS_ENUMS.items():
        if s == label or s == str(p):
            return p
    return None


def collect_stratz_bracket_data(
    client: ApiClient,
    bracket: str,
    hero_ids: Sequence[int],
    item_id_to_slug: Dict[int, str],
) -> Dict[str, Any]:
    """
    Collects hero position stats, full synergy/counter pair counts, and per-hero
    item timing histograms from STRATZ Official GraphQL API for one bracket.
    """
    brackets_enum = BRACKET_SPECS[bracket]["stratz_brackets"]
    pos_counts: Dict[int, List[int]] = {h: [0, 0, 0, 0, 0] for h in hero_ids}
    pos_wins: Dict[int, List[int]] = {h: [0, 0, 0, 0, 0] for h in hero_ids}
    hero_games: Dict[int, int] = defaultdict(int)
    hero_wins: Dict[int, int] = defaultdict(int)

    stats_data = client.post_graphql(STRATZ_HERO_POS_QUERY, {"brackets": brackets_enum})
    for row in stats_data.get("heroStats", {}).get("stats") or []:
        hid = int(row.get("heroId") or 0)
        pos = parse_stratz_pos_enum(row.get("position"))
        mc = int(row.get("matchCount") or 0)
        wc = int(row.get("winCount") or 0)
        if hid in pos_counts and pos is not None:
            pos_counts[hid][pos - 1] += mc
            pos_wins[hid][pos - 1] += wc
            hero_games[hid] += mc
            hero_wins[hid] += wc

    with_pairs: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])
    vs_pairs: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0])

    for hid in hero_ids:
        mu = client.post_graphql(
            STRATZ_MATCHUP_QUERY, {"heroId": hid, "brackets": brackets_enum}
        )
        entries = mu.get("heroStats", {}).get("matchUp") or []
        for entry in entries:
            for w_row in entry.get("with") or []:
                h2 = int(w_row.get("heroId2") or 0)
                if h2 <= hid:
                    continue
                with_pairs[(hid, h2)][0] += int(w_row.get("matchCount") or 0)
                with_pairs[(hid, h2)][1] += int(w_row.get("winCount") or 0)
            for v_row in entry.get("vs") or []:
                h2 = int(v_row.get("heroId2") or 0)
                if h2 <= hid:
                    continue
                vs_pairs[(hid, h2)][0] += int(v_row.get("matchCount") or 0)
                vs_pairs[(hid, h2)][1] += int(v_row.get("winCount") or 0)
        time.sleep(0.06)

    # Item builds for primary bracket (DIVINE) using viable hero+position pairs
    item_builds: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if bracket == "DIVINE":
        for hid in hero_ids:
            tot = sum(pos_counts[hid])
            if tot <= 0:
                continue
            for pos in range(1, 6):
                rate = pos_counts[hid][pos - 1] / tot
                if rate < 0.08:
                    continue
                p_games = pos_counts[hid][pos - 1]
                p_wins = pos_wins[hid][pos - 1]
                base_wr = (p_wins + 10.0) / (p_games + 20.0)
                res = client.post_graphql(
                    STRATZ_ITEMS_QUERY,
                    {
                        "heroId": hid,
                        "brackets": brackets_enum,
                        "positions": [STRATZ_POS_ENUMS[pos]],
                    },
                )
                hs = res.get("heroStats", {}) or {}
                item_builds[(hid, pos)] = _summarize_stratz_hero_items(
                    hs, p_games, base_wr, item_id_to_slug
                )
                time.sleep(0.06)

    return {
        "hero_games": dict(hero_games),
        "hero_wins": dict(hero_wins),
        "pos_counts": pos_counts,
        "pos_wins": pos_wins,
        "with_pairs": {k: tuple(v) for k, v in with_pairs.items()},
        "vs_pairs": {k: tuple(v) for k, v in vs_pairs.items()},
        "item_builds": item_builds,
        "sample_matches": sum(hero_games.values()) // 10,
    }


def _summarize_stratz_hero_items(
    hs: Dict[str, Any],
    pos_games: int,
    base_wr: float,
    item_id_to_slug: Dict[int, str],
) -> Dict[str, Any]:
    # Full purchases grouped by slug -> list of (minute, games, wins)
    by_slug: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    for row in hs.get("itemFullPurchase") or []:
        slug = item_id_to_slug.get(int(row.get("itemId") or 0), "")
        if not slug or not is_major_or_boot_item(slug):
            continue
        t_min = float(row.get("time") or 0)
        mc = float(row.get("matchCount") or 0)
        wc = float(row.get("winCount") or 0)
        if mc > 0 and 0 <= t_min <= 90:
            by_slug[slug].append((t_min, mc, wc))

    denom = max(float(pos_games), 1.0)
    items_out: List[Dict[str, Any]] = []
    for slug, hist in by_slug.items():
        tot_g = sum(g for _, g, _ in hist)
        tot_w = sum(w for _, _, w in hist)
        buy_pct = clamp((tot_g / denom) * 100.0, 0.1, 99.9)
        if buy_pct < 3.0 and slug not in BOOT_ITEMS:
            continue
        p25, p50, p75 = weighted_quantiles([(t, g) for t, g, _ in hist])
        lift = empirical_bayes_wr_lift_pct(tot_g, tot_w, base_wr)
        items_out.append({
            "s": slug,
            "b": int(round(buy_pct * 10.0)),
            "p25": int(clamp(round(p25), 1, 90)),
            "p50": int(clamp(round(p50), 1, 90)),
            "p75": int(clamp(round(p75), 1, 90)),
            "wr": int(clamp(round(lift * 10.0), -250, 250)),
            "c": buy_pct >= 32.0 or (slug in BOOT_ITEMS and buy_pct >= 20.0),
        })
    items_out.sort(key=lambda x: (-int(x["c"]), -x["b"], x["p50"]))

    # Starting items
    start_rows = []
    for row in hs.get("itemStartingPurchase") or []:
        slug = item_id_to_slug.get(int(row.get("itemId") or 0), "")
        mc = int(row.get("matchCount") or 0)
        wc = int(row.get("winCount") or 0)
        if slug and mc > 0:
            start_rows.append((mc, wc, slug))
    start_rows.sort(reverse=True)
    starting = []
    if start_rows:
        top_slugs = [s for _, _, s in start_rows[:5]]
        tot_mc = start_rows[0][0]
        wr_pct = int(round((start_rows[0][1] / max(tot_mc, 1)) * 1000.0))
        starting.append({"i": top_slugs, "m": tot_mc, "wr": wr_pct})

    # Neutral items grouped by tier 1..4
    neutrals_by_tier: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    for row in hs.get("itemNeutral") or []:
        slug = item_id_to_slug.get(int(row.get("itemId") or 0), "")
        tier = int(row.get("tier") or 0)
        mc = int(row.get("matchCount") or 0)
        wc = int(row.get("winCount") or 0)
        if slug and 1 <= tier <= 4 and mc > 0:
            neutrals_by_tier[tier].append((mc, wc, slug))
    neutrals_out: Dict[str, List[Dict[str, Any]]] = {}
    for tier in range(1, 5):
        rows = sorted(neutrals_by_tier.get(tier, []), reverse=True)
        tier_tot = max(sum(r[0] for r in rows), 1)
        if rows:
            neutrals_out[f"T{tier}"] = [
                {
                    "s": slug,
                    "p": int(round((mc / tier_tot) * 1000.0)),
                    "wr": int(round((wc / max(mc, 1)) * 1000.0)),
                }
                for mc, wc, slug in rows[:3]
            ]

    lategame = [
        it["s"]
        for it in sorted(
            [x for x in items_out if x["s"] not in BOOT_ITEMS and x["p50"] >= 20],
            key=lambda x: (-x["b"] - max(x["wr"], 0) * 0.5),
        )[:6]
    ]
    return {
        "m": pos_games,
        "wr": int(round(base_wr * 1000.0)),
        "st": starting,
        "it": items_out[:18],
        "lg": lategame,
        "nt": neutrals_out,
        "vs": [],
    }


# =============================================================================
# Source B: OpenDota Official API Collector (Zero-Key Standalone Pipeline)
# =============================================================================

def fetch_opendota_public_pair_chunks(
    client: ApiClient,
    min_start_ts: int,
    days: int,
    chunk_hours: int,
    brackets: Sequence[str],
    now_ts: int,
) -> Dict[str, Dict[str, Any]]:
    """
    Aggregates real 7.42a 5v5 `public_matches` from OpenDota Explorer using
    fast `public_matches_start_time_idx`-backed time-window chunks.
    Computes per-bracket:
      - hero_games[hero_id], hero_wins[hero_id]
      - with_pairs[(h1, h2)] = (games, wins)  for h1 < h2
      - vs_pairs[(h1, h2)]   = (games, wins_of_h1) for h1 < h2
      - sample_matches
    """
    window_start = max(min_start_ts, now_ts - days * 86400)
    step_sec = max(1, chunk_hours) * 3600

    # Build time slices from newest backwards so we get freshest 7.42a matches first
    slices: List[Tuple[int, int]] = []
    t_end = now_ts
    while t_end > window_start:
        t_start = max(window_start, t_end - step_sec)
        if t_end - t_start >= 600:
            slices.append((t_start, t_end))
        t_end = t_start

    # Pre-initialize accumulators per bracket
    acc: Dict[str, Dict[str, Any]] = {}
    for b in brackets:
        acc[b] = {
            "hero_games": defaultdict(int),
            "hero_wins": defaultdict(int),
            "with_pairs": defaultdict(lambda: [0, 0]),
            "vs_pairs": defaultdict(lambda: [0, 0]),
            "sample_matches": 0,
        }

    # Build bracket classification SQL expression (bucketed into mutually exclusive tiers,
    # then rolled up into requested brackets cleanly in Python — 1 query per chunk for ALL brackets!)
    print(
        f"[opendota] scanning {len(slices)} time chunks ({chunk_hours}h each, "
        f"from {dt.datetime.fromtimestamp(window_start, dt.timezone.utc).strftime('%Y-%m-%d %H:%M')}Z)...",
        file=sys.stderr,
    )

    ok_chunks = 0
    for idx, (t0, t1) in enumerate(slices):
        # Single fast query per chunk:
        #   - 100% of DIVINE (>=70) and ANCIENT (60..69)
        #   - Exact 10% unbiased uniform sample (match_id % 10 = 0) across ALL ranks (>=10)
        # Tags: 'D' (Divine only), 'DS' (Divine & in ALL sample), 'A' (Ancient only),
        #       'AS' (Ancient & in ALL sample), 'S' (<60 & in ALL sample).
        want_all = "ALL" in acc
        min_rank_where = min(BRACKET_SPECS[b]["min_rank"] for b in brackets)
        tier_expr = (
            "CASE "
            "WHEN avg_rank_tier >= 70 AND (match_id % 10) = 0 THEN 'DS' "
            "WHEN avg_rank_tier >= 70 THEN 'D' "
            "WHEN avg_rank_tier >= 60 AND (match_id % 10) = 0 THEN 'AS' "
            "WHEN avg_rank_tier >= 60 THEN 'A' "
            "ELSE 'S' END"
        )
        rank_filter = (
            "AND avg_rank_tier >= 10 AND (avg_rank_tier >= 60 OR (match_id % 10) = 0)"
            if want_all
            else f"AND avg_rank_tier >= {min_rank_where}"
        )
        sql = f"""
        WITH m AS (
          SELECT radiant_win, radiant_team, dire_team, {tier_expr} AS tier
          FROM public_matches
          WHERE start_time >= {t0} AND start_time < {t1}
            {rank_filter}
            AND array_length(radiant_team, 1) = 5
            AND array_length(dire_team, 1) = 5
        ),
        match_cnt AS (
          SELECT tier, 'M' AS kind, 0 AS h1, 0 AS h2, COUNT(*) AS g, 0 AS w
          FROM m GROUP BY tier
        ),
        hero_cnt AS (
          SELECT tier, 'H' AS kind, h AS h1, 0 AS h2, COUNT(*) AS g,
                 SUM(CASE WHEN won THEN 1 ELSE 0 END) AS w
          FROM (
            SELECT tier, unnest(radiant_team) AS h, radiant_win AS won FROM m
            UNION ALL
            SELECT tier, unnest(dire_team) AS h, NOT radiant_win AS won FROM m
          ) u
          GROUP BY tier, h
        ),
        ally_pairs AS (
          SELECT tier, 'W' AS kind, a AS h1, b AS h2, COUNT(*) AS g,
                 SUM(CASE WHEN won THEN 1 ELSE 0 END) AS w
          FROM (
            SELECT tier, unnest(radiant_team) AS a, radiant_team AS t, radiant_win AS won FROM m
            UNION ALL
            SELECT tier, unnest(dire_team) AS a, dire_team AS t, NOT radiant_win AS won FROM m
          ) x, LATERAL unnest(x.t) AS b
          WHERE a < b
          GROUP BY tier, a, b
        ),
        enemy_pairs AS (
          SELECT tier, 'V' AS kind,
                 LEAST(r, d) AS h1,
                 GREATEST(r, d) AS h2,
                 COUNT(*) AS g,
                 SUM(CASE WHEN (r < d AND radiant_win) OR (r > d AND NOT radiant_win) THEN 1 ELSE 0 END) AS w
          FROM m, LATERAL unnest(radiant_team) AS r, LATERAL unnest(dire_team) AS d
          WHERE r <> d
          GROUP BY tier, LEAST(r, d), GREATEST(r, d)
        )
        SELECT * FROM match_cnt
        UNION ALL SELECT * FROM hero_cnt
        UNION ALL SELECT * FROM ally_pairs
        UNION ALL SELECT * FROM enemy_pairs
        """
        try:
            rows = client.explorer_sql(sql)
        except Exception as e:
            print(f"[opendota] chunk {idx + 1}/{len(slices)} skipped ({e})", file=sys.stderr)
            time.sleep(1.5)
            continue

        ok_chunks += 1
        for row in rows:
            tier = str(row.get("tier") or "")
            kind = row.get("kind")
            h1 = int(row.get("h1") or 0)
            h2 = int(row.get("h2") or 0)
            g = int(row.get("g") or 0)
            w = int(row.get("w") or 0)

            targets: List[str] = []
            if tier in ("D", "DS") and "DIVINE" in acc:
                targets.append("DIVINE")
            if tier in ("A", "AS") and "ANCIENT" in acc:
                targets.append("ANCIENT")
            if tier in ("DS", "AS", "S") and "ALL" in acc:
                targets.append("ALL")

            for b in targets:
                ba = acc[b]
                if kind == "M":
                    ba["sample_matches"] += g
                elif kind == "H":
                    ba["hero_games"][h1] += g
                    ba["hero_wins"][h1] += w
                elif kind == "W" and h1 < h2:
                    ba["with_pairs"][(h1, h2)][0] += g
                    ba["with_pairs"][(h1, h2)][1] += w
                elif kind == "V" and h1 < h2:
                    ba["vs_pairs"][(h1, h2)][0] += g
                    ba["vs_pairs"][(h1, h2)][1] += w

        if (idx + 1) % 6 == 0 or (idx + 1) == len(slices):
            div_m = acc.get("DIVINE", {}).get("sample_matches", 0)
            anc_m = acc.get("ANCIENT", {}).get("sample_matches", 0)
            all_m = acc.get("ALL", {}).get("sample_matches", 0)
            print(
                f"[opendota] chunk {idx + 1}/{len(slices)} ok ({ok_chunks} succeeded) "
                f"DIVINE={div_m}, ANCIENT={anc_m}, ALL(10% sample)={all_m}",
                file=sys.stderr,
            )

    # Convert inner lists to tuples
    out: Dict[str, Dict[str, Any]] = {}
    for b, ba in acc.items():
        out[b] = {
            "hero_games": dict(ba["hero_games"]),
            "hero_wins": dict(ba["hero_wins"]),
            "with_pairs": {k: (v[0], v[1]) for k, v in ba["with_pairs"].items()},
            "vs_pairs": {k: (v[0], v[1]) for k, v in ba["vs_pairs"].items()},
            "sample_matches": ba["sample_matches"],
        }
    return out


def fetch_opendota_742_parsed_builds(
    client: ApiClient,
    min_start_ts: int,
    item_id_to_slug: Dict[int, str],
    valid_slugs: set[str],
) -> Dict[str, Any]:
    """
    Fetches ALL parsed 7.42+ matches from OpenDota `matches` + `player_matches`
    (fast indexed query ~1-2s!) to extract:
      - Position-classified 7.42 play counts (`pos_counts`, `pos_wins`)
      - Position-specific item timing samples (`(hero_id, pos, slug) -> [(min, won)]`)
      - Starting items (`time <= 0`)
      - Lategame 6-slot items (`duration >= 2100`)
      - T1-T4 neutral items (`neutral_item_history` + `item_neutral`)
      - Matchup-specific enemy item purchase counts (`vs_item_counts`) for real surges!
    """
    sql = f"""
    SELECT
      m.match_id,
      m.duration,
      m.radiant_win,
      pm.player_slot,
      pm.hero_id,
      pm.lane_role,
      pm.gold_per_min,
      pm.item_0, pm.item_1, pm.item_2, pm.item_3, pm.item_4, pm.item_5,
      pm.item_neutral,
      pm.purchase_log,
      pm.neutral_item_history
    FROM matches m
    JOIN player_matches pm ON m.match_id = pm.match_id
    WHERE m.start_time >= {min_start_ts}
      AND m.duration >= 1200
      AND pm.purchase_log IS NOT NULL
    ORDER BY m.match_id DESC
    """
    print("[opendota] fetching 7.42 parsed pro/league matches...", file=sys.stderr)
    rows = client.explorer_sql(sql)
    print(f"[opendota] fetched {len(rows)} parsed player-match rows in 7.42+", file=sys.stderr)

    # Group by match_id -> team -> classify Pos 1..5 accurately within each 5-hero team
    by_match: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_match[int(r["match_id"])].append(r)

    pos_counts: Dict[int, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    pos_wins: Dict[int, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    # (hero_id, pos) -> slug -> [(min, won)]
    item_timings: Dict[Tuple[int, int], Dict[str, List[Tuple[float, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    starting_sets: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    starting_wins: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    lategame_counts: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    # (hero_id, pos) -> tier (1..4) -> slug -> [games, wins]
    neutral_counts: Dict[Tuple[int, int], Dict[int, Dict[str, List[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: [0, 0]))
    )
    # Enemy matchup surge tracking: (hero_id, pos, enemy_id) -> games
    vs_enemy_games: Counter = Counter()
    # (hero_id, pos, enemy_id, slug) -> [games, wins, sum_min]
    vs_enemy_items: Dict[Tuple[int, int, int, str], List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    for match_id, mrows in by_match.items():
        rad = [r for r in mrows if int(r.get("player_slot") or 0) < 128]
        dire = [r for r in mrows if int(r.get("player_slot") or 0) >= 128]
        if len(rad) != 5 or len(dire) != 5:
            continue
        rad_ids = [int(r["hero_id"]) for r in rad]
        dire_ids = [int(r["hero_id"]) for r in dire]

        for team_rows, enemy_ids, is_rad in ((rad, dire_ids, True), (dire, rad_ids, False)):
            assigned = _classify_team_positions(team_rows)
            for r, pos in assigned:
                hid = int(r["hero_id"])
                won = 1 if (is_rad == bool(r.get("radiant_win"))) else 0
                duration = int(r.get("duration") or 0)
                pos_counts[hid][pos - 1] += 1
                pos_wins[hid][pos - 1] += won

                for eid in enemy_ids:
                    vs_enemy_games[(hid, pos, eid)] += 1

                # Parse purchase_log: first completion time per normalized item
                first_time: Dict[str, int] = {}
                start_items: List[str] = []
                for entry in r.get("purchase_log") or []:
                    if not isinstance(entry, dict):
                        continue
                    raw_key = str(entry.get("key") or "")
                    slug = normalize_item_slug(raw_key)
                    if not slug or slug.startswith("recipe_"):
                        continue
                    if valid_slugs and slug not in valid_slugs:
                        continue
                    t_sec = int(entry.get("time") or 0)
                    if t_sec <= 0 and len(start_items) < 6:
                        if slug not in ("tpscroll", "ward_observer", "ward_sentry"):
                            start_items.append(slug)
                    if is_major_or_boot_item(slug) and t_sec >= 0:
                        if slug not in first_time or t_sec < first_time[slug]:
                            first_time[slug] = t_sec

                if start_items:
                    combo = tuple(sorted(start_items)[:6])
                    starting_sets[(hid, pos)][combo] += 1
                    starting_wins[(hid, pos)][combo] += won

                for slug, t_sec in first_time.items():
                    t_min = max(1.0, t_sec / 60.0)
                    item_timings[(hid, pos)][slug].append((t_min, won))
                    if slug in REACTIVE_COUNTER_ITEMS:
                        for eid in enemy_ids:
                            st = vs_enemy_items[(hid, pos, eid, slug)]
                            st[0] += 1.0
                            st[1] += float(won)
                            st[2] += t_min

                # Lategame 6-slot items in games >= 35m (2100s)
                if duration >= 2100:
                    for slot_k in ("item_0", "item_1", "item_2", "item_3", "item_4", "item_5"):
                        iid = int(r.get(slot_k) or 0)
                        slug = item_id_to_slug.get(iid, "")
                        if slug and is_major_or_boot_item(slug) and slug not in BOOT_ITEMS:
                            lategame_counts[(hid, pos)][slug] += 1

                # Neutral item history (7.42a tier timing windows)
                seen_neutral_tier: set[Tuple[int, str]] = set()
                for nh in r.get("neutral_item_history") or []:
                    if not isinstance(nh, dict):
                        continue
                    nslug = normalize_item_slug(str(nh.get("item_neutral") or ""))
                    if not nslug or (valid_slugs and nslug not in valid_slugs):
                        continue
                    t_sec = int(nh.get("time") or 0)
                    tier = 1 if t_sec < 900 else (2 if t_sec < 1500 else (3 if t_sec < 2100 else 4))
                    if (tier, nslug) not in seen_neutral_tier:
                        seen_neutral_tier.add((tier, nslug))
                        neutral_counts[(hid, pos)][tier][nslug][0] += 1
                        neutral_counts[(hid, pos)][tier][nslug][1] += won

    return {
        "parsed_matches": len(by_match),
        "pos_counts": dict(pos_counts),
        "pos_wins": dict(pos_wins),
        "item_timings": item_timings,
        "starting_sets": starting_sets,
        "starting_wins": starting_wins,
        "lategame_counts": lategame_counts,
        "neutral_counts": neutral_counts,
        "vs_enemy_games": vs_enemy_games,
        "vs_enemy_items": vs_enemy_items,
    }


def _classify_team_positions(team_rows: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], int]]:
    """
    Maps a 5-player team to Positions 1..5 using `lane_role` + `gold_per_min` ranking:
      - Mid (`lane_role == 2`, highest GPM if multiple) -> Pos 2
      - Safe (`lane_role == 1`): highest GPM -> Pos 1, lower GPM -> Pos 5
      - Off (`lane_role == 3`): highest GPM -> Pos 3, lower GPM -> Pos 4
      - Remaining unassigned players fill remaining slots sorted by GPM (cores get lower pos#).
    """
    assigned: Dict[int, Dict[str, Any]] = {}
    remaining = list(team_rows)

    def pick_best(pred, pos: int) -> None:
        cands = [r for r in remaining if pred(r)]
        if not cands:
            return
        best = max(cands, key=lambda r: int(r.get("gold_per_min") or 0))
        assigned[pos] = best
        remaining.remove(best)

    pick_best(lambda r: int(r.get("lane_role") or 0) == 2, 2)
    pick_best(lambda r: int(r.get("lane_role") or 0) == 1, 1)
    pick_best(lambda r: int(r.get("lane_role") or 0) == 3, 3)

    # Remaining two players are usually supports (Pos 4 offlane / Pos 5 safelane)
    pick_best(lambda r: int(r.get("lane_role") or 0) == 3, 4)
    pick_best(lambda r: int(r.get("lane_role") or 0) == 1, 5)

    # Fill any unmapped slots (e.g., missing lane_role or roaming) by GPM descending
    open_positions = [p for p in (1, 2, 3, 4, 5) if p not in assigned]
    remaining.sort(key=lambda r: int(r.get("gold_per_min") or 0), reverse=True)
    for p, r in zip(open_positions, remaining):
        assigned[p] = r

    return [(r, p) for p, r in assigned.items()]


def fetch_opendota_public_item_anchors(
    client: ApiClient,
    hero_ids: Sequence[int],
    item_id_to_slug: Dict[int, str],
    valid_slugs: set[str],
    skip_network: bool = False,
) -> Tuple[Dict[int, Dict[str, List[Tuple[float, float, float]]]], Dict[int, Dict[str, Dict[str, int]]]]:
    """
    Fetches broad public item timing histograms (`scenarios/itemTimings?hero_id=...`)
    and item popularity (`heroes/{id}/itemPopularity`) across all heroes to ensure
    every hero has full p25/p50/p75 quantiles even when 7.42 pro picks are sparse.
    """
    timings_by_hero: Dict[int, Dict[str, List[Tuple[float, float, float]]]] = {}
    pop_by_hero: Dict[int, Dict[str, Dict[str, int]]] = {}
    if skip_network:
        return timings_by_hero, pop_by_hero

    print(
        f"[opendota] fetching public itemTimings & itemPopularity anchors for {len(hero_ids)} heroes...",
        file=sys.stderr,
    )
    # Without an OpenDota API key, pace requests politely (~1.2 req/s -> ~2.5 min for 128 heroes?
    # Wait: OpenDota free tier allows 60 req/min = 1 req/s, bursty with 429 retry!
    # We fetch itemTimings & itemPopularity with controlled concurrency.)
    max_workers = 4 if client.opendota_key else 2

    def fetch_one(hid: int) -> Tuple[int, Dict[str, List[Tuple[float, float, float]]], Dict[str, Dict[str, int]]]:
        t_map: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
        p_map: Dict[str, Dict[str, int]] = {}
        try:
            t_rows = client.get_json(f"{OPENDOTA_BASE}/scenarios/itemTimings", {"hero_id": str(hid)})
            for row in t_rows or []:
                slug = normalize_item_slug(str(row.get("item") or ""))
                if not slug or not is_major_or_boot_item(slug):
                    continue
                if valid_slugs and slug not in valid_slugs:
                    continue
                t_sec = float(row.get("time") or 0)
                g = float(row.get("games") or 0)
                w = float(row.get("wins") or 0)
                if g > 0 and 60 <= t_sec <= 5400:
                    t_map[slug].append((t_sec / 60.0, g, w))
        except Exception:
            pass
        try:
            pop = client.get_json(f"{OPENDOTA_BASE}/heroes/{hid}/itemPopularity")
            for stage in ("start_game_items", "early_game_items", "mid_game_items", "late_game_items"):
                stage_out: Dict[str, int] = {}
                for raw_iid, cnt in (pop.get(stage) or {}).items():
                    try:
                        iid = int(raw_iid)
                    except ValueError:
                        continue
                    slug = item_id_to_slug.get(iid, "")
                    if slug and (not valid_slugs or slug in valid_slugs):
                        stage_out[slug] = stage_out.get(slug, 0) + int(cnt or 0)
                p_map[stage] = stage_out
        except Exception:
            pass
        return hid, dict(t_map), p_map

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(fetch_one, hid) for hid in hero_ids]
        for fut in concurrent.futures.as_completed(futures):
            hid, t_map, p_map = fut.result()
            timings_by_hero[hid] = t_map
            pop_by_hero[hid] = p_map
            done += 1
            if done % 25 == 0 or done == len(hero_ids):
                print(f"[opendota] item anchors {done}/{len(hero_ids)}", file=sys.stderr)
    return timings_by_hero, pop_by_hero


# =============================================================================
# Snapshot Assembly & Synthesis
# =============================================================================

def compute_pos_rates_and_qual(
    hero_ids: Sequence[int],
    parsed_pos_counts: Dict[int, List[int]],
    baseline_pos_rates: Dict[int, List[float]],
    hero_roles: Dict[int, List[str]],
) -> Tuple[Dict[int, List[float]], Dict[int, int]]:
    """
    Blends 7.42 observed position counts with baseline Divine position priors
    using Dirichlet smoothing, and derives a 5-bit qualification mask (`qual_mask`).
    """
    rates_out: Dict[int, List[float]] = {}
    qual_out: Dict[int, int] = {}

    for hid in hero_ids:
        obs = parsed_pos_counts.get(hid, [0, 0, 0, 0, 0])
        obs_tot = sum(obs)
        prior = baseline_pos_rates.get(hid)
        if prior is None or len(prior) != 5 or sum(prior) <= 0.0:
            prior = _heuristic_pos_prior(hero_roles.get(hid, []))

        # Prior weight = 12 pseudo-games so 7.42 meta shifts dominate once obs >= 15
        prior_w = 12.0
        blended = [obs[i] + prior_w * prior[i] for i in range(5)]
        s = sum(blended) or 1.0
        probs = [round(x / s, 4) for x in blended]
        # Renormalize rounding drift into max slot
        drift = round(1.0 - sum(probs), 4)
        max_idx = max(range(5), key=lambda i: probs[i])
        probs[max_idx] = round(max(0.0, probs[max_idx] + drift), 4)
        rates_out[hid] = probs

        # Qualified if position share >= 8% OR is the hero's top position
        mask = 0
        for i, p in enumerate(probs):
            if p >= 0.08 or i == max_idx:
                mask |= 1 << i
        qual_out[hid] = mask
    return rates_out, qual_out


def _heuristic_pos_prior(roles: Sequence[str]) -> List[float]:
    rset = {r.lower() for r in roles}
    is_carry = "carry" in rset
    is_sup = "support" in rset
    is_dur = "durable" in rset
    is_init = "initiator" in rset
    is_nuke = "nuker" in rset
    raw = [
        0.55 if is_carry and not is_sup else 0.08,
        0.35 if is_nuke and not is_sup else 0.14,
        0.40 if (is_dur or is_init) and not is_sup else 0.12,
        0.38 if is_sup else 0.08,
        0.45 if is_sup and not is_carry else 0.05,
    ]
    s = sum(raw) or 1.0
    return [x / s for x in raw]


def synthesize_opendota_builds(
    hero_ids: Sequence[int],
    pos_rates: Dict[int, List[float]],
    hero_base_wr: Dict[int, float],
    parsed: Dict[str, Any],
    anchor_timings: Dict[int, Dict[str, List[Tuple[float, float, float]]]],
    anchor_pop: Dict[int, Dict[str, Dict[str, int]]],
) -> Dict[str, Dict[str, Any]]:
    """
    Produces compact per-`(hero_id, pos)` build quantile records combining:
      1. Exact 7.42 parsed pro/league `(hero_id, pos)` purchases + timing quantiles
      2. OpenDota public `itemTimings` (weighted p25/p50/p75 + WR lift) & `itemPopularity`
         filtered by role affinity (support vs core) when 7.42 parsed sample is thin.
    """
    out: Dict[str, Dict[str, Any]] = {}
    parsed_pos_counts = parsed["pos_counts"]
    parsed_pos_wins = parsed["pos_wins"]
    parsed_timings = parsed["item_timings"]
    parsed_starting = parsed["starting_sets"]
    parsed_start_wins = parsed["starting_wins"]
    parsed_lategame = parsed["lategame_counts"]
    parsed_neutrals = parsed["neutral_counts"]
    vs_enemy_games = parsed["vs_enemy_games"]
    vs_enemy_items = parsed["vs_enemy_items"]

    for hid in hero_ids:
        rates = pos_rates.get(hid, [0.2] * 5)
        max_idx = max(range(5), key=lambda i: rates[i])
        base_wr = hero_base_wr.get(hid, 0.5)
        hero_t_anchor = anchor_timings.get(hid, {})
        hero_pop_anchor = anchor_pop.get(hid, {})

        # Compute global hero total games proxy from itemPopularity for buy_pct calibration
        pop_mid_late = Counter(hero_pop_anchor.get("mid_game_items", {}))
        pop_mid_late.update(hero_pop_anchor.get("late_game_items", {}))
        pop_early = Counter(hero_pop_anchor.get("early_game_items", {}))
        pop_start = Counter(hero_pop_anchor.get("start_game_items", {}))
        pop_peak = max(
            [1]
            + [v for k, v in pop_early.items() if k in BOOT_ITEMS or k == "magic_wand"]
            + [v for k, v in pop_mid_late.items() if is_major_or_boot_item(k)]
        )

        for pos in range(1, 6):
            rate = rates[pos - 1]
            p_games = parsed_pos_counts.get(hid, [0] * 5)[pos - 1]
            p_wins = parsed_pos_wins.get(hid, [0] * 5)[pos - 1]
            if rate < 0.08 and (pos - 1) != max_idx and p_games < 3:
                continue

            is_support = pos in (4, 5)
            pos_wr = (p_wins + 16.0 * base_wr) / (p_games + 16.0)
            key = (hid, pos)

            # Pool 7.42 parsed timings (high weight per game) + public itemTimings anchor
            slug_pool: set[str] = set(parsed_timings.get(key, {}).keys())
            for s in hero_t_anchor.keys():
                if _role_allows_anchor_item(s, is_support):
                    slug_pool.add(s)
            for s, cnt in pop_mid_late.most_common(20):
                if is_major_or_boot_item(s) and _role_allows_anchor_item(s, is_support):
                    slug_pool.add(s)
            for s, cnt in pop_early.most_common(12):
                if s in BOOT_ITEMS and _role_allows_anchor_item(s, is_support):
                    slug_pool.add(s)

            # Estimate anchor sample size cleanly
            anchor_max_g = max(
                [1.0]
                + [
                    sum(g for _, g, _ in hist)
                    for s, hist in hero_t_anchor.items()
                    if _role_allows_anchor_item(s, is_support)
                ]
            )

            # Adaptive blend weight: when 7.42 parsed sample >= 12 games, trust 7.42 strongly;
            # otherwise lean smoothly on public anchor.
            w_parsed = p_games / (p_games + 10.0)
            w_anchor = 1.0 - w_parsed

            items_list: List[Dict[str, Any]] = []
            buy_pct_by_slug: Dict[str, float] = {}
            p50_by_slug: Dict[str, float] = {}

            for slug in slug_pool:
                if not is_major_or_boot_item(slug) or slug in EARLY_TRINKET_ITEMS:
                    if slug not in ("magic_wand", "bottle", "hand_of_midas", "urn_of_shadows", "falcon_blade"):
                        continue

                p_samples = parsed_timings.get(key, {}).get(slug, [])
                p_cnt = len(p_samples)
                p_w = sum(w for _, w in p_samples)
                p_buy = (p_cnt / p_games * 100.0) if p_games > 0 else 0.0

                a_hist = hero_t_anchor.get(slug, []) if _role_allows_anchor_item(slug, is_support) else []
                a_cnt = sum(g for _, g, _ in a_hist)
                a_w = sum(w for _, _, w in a_hist)
                pop_c = pop_mid_late.get(slug, 0) + (pop_early.get(slug, 0) if slug in BOOT_ITEMS or slug in EARLY_TRINKET_ITEMS else 0)
                a_buy_timing = (a_cnt / anchor_max_g * 72.0) if a_cnt > 0 else 0.0
                a_buy_pop = (pop_c / max(pop_peak, 1) * 78.0) if pop_c > 0 else 0.0
                a_buy = max(a_buy_timing, a_buy_pop)

                buy_pct = clamp(w_parsed * p_buy + w_anchor * a_buy, 0.0, 99.0)
                if buy_pct < 4.5 and p_cnt < 2 and slug not in BOOT_ITEMS:
                    continue

                # Weighted timing distribution for exact p25/p50/p75 quantiles
                dist: List[Tuple[float, float]] = []
                for t_min, _ in p_samples:
                    dist.append((t_min, 3.0))  # 7.42 parsed games carry 3x weight per sample
                if a_hist:
                    # Normalize anchor total weight so large public counts don't drown rich 7.42 pro data
                    norm_scale = min(1.0, (12.0 / max(a_cnt, 1.0)) if p_cnt >= 4 else (40.0 / max(a_cnt, 1.0)))
                    for t_min, g, _ in a_hist:
                        dist.append((t_min, g * norm_scale))
                if not dist:
                    # Estimate from popularity bucket when timing histogram absent
                    est_min = 9.0 if slug in BOOT_ITEMS else (10.0 if slug in EARLY_TRINKET_ITEMS else 26.0)
                    dist = [(max(3.0, est_min - 3.0), 1.0), (est_min, 2.0), (est_min + 4.0, 1.0)]

                p25, p50, p75 = weighted_quantiles(dist)
                p25_i = int(clamp(round(p25), 1, 90))
                p50_i = int(clamp(round(p50), p25_i, 90))
                p75_i = int(clamp(round(p75), p50_i, 90))

                # Empirical Bayes winrate lift pooling 7.42 + public anchor
                lift_games = p_cnt * 2.0 + min(a_cnt, 250.0)
                lift_wins = p_w * 2.0 + (a_w / max(a_cnt, 1.0) * min(a_cnt, 250.0) if a_cnt > 0 else 0.0)
                lift = empirical_bayes_wr_lift_pct(lift_games, lift_wins, pos_wr)

                is_core = (
                    (slug in BOOT_ITEMS and buy_pct >= 24.0)
                    or (slug not in BOOT_ITEMS and slug not in EARLY_TRINKET_ITEMS and buy_pct >= 34.0 and p50_i <= 30)
                )
                buy_pct_by_slug[slug] = buy_pct
                p50_by_slug[slug] = float(p50_i)
                items_list.append({
                    "s": slug,
                    "b": int(round(buy_pct * 10.0)),
                    "p25": p25_i,
                    "p50": p50_i,
                    "p75": p75_i,
                    "wr": int(clamp(round(lift * 10.0), -250, 250)),
                    "c": is_core,
                })

            # Keep top 16 items: top boots + core progression + highest buy%/WR situational/late items
            boots = sorted([x for x in items_list if x["s"] in BOOT_ITEMS], key=lambda x: -x["b"])[:2]
            non_boots = [x for x in items_list if x["s"] not in BOOT_ITEMS]
            cores = sorted([x for x in non_boots if x["c"]], key=lambda x: (x["p50"], -x["b"]))[:5]
            core_slugs = {x["s"] for x in cores}
            others = sorted(
                [x for x in non_boots if x["s"] not in core_slugs],
                key=lambda x: -(x["b"] + max(x["wr"], 0) * 1.2),
            )[:11]
            final_items = boots + cores + others
            final_items.sort(key=lambda x: (-int(x["c"]), x["p50"], -x["b"]))

            # Starting item sets (prefer real 7.42 combos, fall back to itemPopularity start_game_items)
            starting_out: List[Dict[str, Any]] = []
            for combo, cnt in parsed_starting.get(key, Counter()).most_common(2):
                wins_c = parsed_start_wins.get(key, Counter()).get(combo, 0)
                starting_out.append({
                    "i": list(combo),
                    "m": int(cnt),
                    "wr": int(round((wins_c / max(cnt, 1)) * 1000.0)),
                })
            if not starting_out and pop_start:
                top_start = [
                    s for s, _ in pop_start.most_common(8)
                    if s not in ("ward_observer", "ward_sentry", "tpscroll")
                ][:5]
                if top_start:
                    starting_out.append({"i": top_start, "m": int(sum(pop_start.values()) // 5), "wr": int(round(pos_wr * 1000.0))})

            # Lategame 6-slot items
            lg_counter = Counter(parsed_lategame.get(key, {}))
            if sum(lg_counter.values()) < 6:
                for s, cnt in (hero_pop_anchor.get("late_game_items") or {}).items():
                    if is_major_or_boot_item(s) and s not in BOOT_ITEMS and _role_allows_anchor_item(s, is_support):
                        lg_counter[s] += max(1, cnt // 20)
            lategame_out = [s for s, _ in lg_counter.most_common(6)]

            # T1-T4 neutral items from real 7.42 parsed matches
            neutrals_out: Dict[str, List[Dict[str, Any]]] = {}
            nt_map = parsed_neutrals.get(key, {})
            for tier in range(1, 5):
                tier_items = nt_map.get(tier, {})
                if not tier_items:
                    continue
                tot_t = max(sum(v[0] for v in tier_items.values()), 1)
                ranked_t = sorted(tier_items.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:3]
                neutrals_out[f"T{tier}"] = [
                    {
                        "s": nslug,
                        "p": int(round((g / tot_t) * 1000.0)),
                        "wr": int(round((w / max(g, 1)) * 1000.0)),
                    }
                    for nslug, (g, w) in ranked_t
                ]

            # Matchup-specific enemy item surges from 7.42 parsed matches
            vs_surges_out: List[Dict[str, Any]] = []
            if p_games >= 6:
                cand_surges: List[Tuple[float, Dict[str, Any]]] = []
                for (shid, spos, eid, slug), (ig, iw, sum_min) in vs_enemy_items.items():
                    if shid != hid or spos != pos or ig < 2.0:
                        continue
                    eg = vs_enemy_games.get((hid, pos, eid), 0)
                    if eg < 3:
                        continue
                    vs_buy = (ig / eg) * 100.0
                    base_buy = buy_pct_by_slug.get(slug, 4.0)
                    shrink = eg / (eg + 4.0)
                    delta = (vs_buy - base_buy) * shrink
                    avg_m = int(clamp(round(sum_min / ig), 5, 65))
                    base_m = p50_by_slug.get(slug, 0.0)
                    delta_m = int(round((avg_m - base_m) * shrink)) if base_m > 0 else 0
                    if delta >= 9.0 or (delta_m <= -4 and vs_buy >= 30.0):
                        score = delta + max(-delta_m, 0) * 1.5
                        cand_surges.append((
                            score,
                            {
                                "e": eid,
                                "s": slug,
                                "b": int(round(vs_buy * 10.0)),
                                "m": avg_m,
                                "n": int(eg),
                                "wr": int(round((iw / max(ig, 1.0)) * 1000.0)),
                            },
                        ))
                cand_surges.sort(key=lambda x: -x[0])
                vs_surges_out = [row for _, row in cand_surges[:8]]

            out[f"{hid}:{pos}"] = {
                "m": int(p_games if p_games > 0 else round(anchor_max_g)),
                "wr": int(round(pos_wr * 1000.0)),
                "st": starting_out,
                "it": final_items,
                "lg": lategame_out,
                "nt": neutrals_out,
                "vs": vs_surges_out,
            }
    return out


def _role_allows_anchor_item(slug: str, is_support: bool) -> bool:
    if is_support:
        return slug not in CARRY_ONLY_ITEMS
    return True


def build_bracket_payload(
    hero_ids: Sequence[int],
    hero_games: Dict[int, int],
    hero_wins: Dict[int, int],
    pos_rates: Dict[int, List[float]],
    qual_masks: Dict[int, int],
    with_pairs: Dict[Tuple[int, int], Tuple[int, int]],
    vs_pairs: Dict[Tuple[int, int], Tuple[int, int]],
    sample_matches: int,
) -> Dict[str, Any]:
    """
    Encodes one bracket's hero table + full Bayesian Log-Odds synergy (`with_ml`)
    and counter (`vs_ml`) upper-triangular matrices.
    """
    n = len(hero_ids)
    tri_len = (n * (n - 1)) // 2
    idx_of = {hid: idx for idx, hid in enumerate(hero_ids)}

    base_logits: List[float] = []
    heroes_table: Dict[str, Any] = {}
    for hid in hero_ids:
        g = int(hero_games.get(hid, 0))
        w = int(hero_wins.get(hid, 0))
        theta = empirical_bayes_base_logit(float(g), float(w))
        base_logits.append(theta)
        pr = pos_rates.get(hid, [0.2] * 5)
        heroes_table[str(hid)] = {
            "g": g,
            "w": w,
            "l": quantize_milli_logit(theta),
            "p": [int(round(x * 1000.0)) for x in pr],
            "q": int(qual_masks.get(hid, 0b11111)),
        }

    with_ml = [0] * tri_len
    vs_ml = [0] * tri_len

    for (h1, h2), (g, w) in with_pairs.items():
        if h1 not in idx_of or h2 not in idx_of or h1 == h2:
            continue
        i, j = idx_of[h1], idx_of[h2]
        if i > j:
            i, j = j, i
        delta = empirical_bayes_synergy_log_odds(base_logits[i], base_logits[j], float(g), float(w))
        with_ml[upper_triangle_index(i, j, n)] = quantize_milli_logit(delta)

    for (h1, h2), (g, w1) in vs_pairs.items():
        if h1 not in idx_of or h2 not in idx_of or h1 == h2:
            continue
        i, j = idx_of[h1], idx_of[h2]
        if i < j:
            wins_i = float(w1)
        else:
            # Flip direction: (h2 vs h1) -> wins of smaller index is (g - w1)
            i, j = j, i
            wins_i = float(g - w1)
        delta = empirical_bayes_counter_log_odds(base_logits[i], base_logits[j], float(g), wins_i)
        vs_ml[upper_triangle_index(i, j, n)] = quantize_milli_logit(delta)

    return {
        "sample_matches": int(sample_matches),
        "heroes": heroes_table,
        "with_ml": with_ml,
        "vs_ml": vs_ml,
    }


def validate_snapshot(snapshot: Dict[str, Any], target_patch: str, max_bytes: int = MAX_SNAPSHOT_BYTES) -> int:
    """Validates patch invariant, matrix dimensions, quantile monotonicity, and < 2MB size budget."""
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Invalid schema_version: {snapshot.get('schema_version')}")
    if snapshot.get("patch") != target_patch:
        raise ValueError(f"Patch mismatch: expected {target_patch}, got {snapshot.get('patch')}")
    hero_ids = snapshot.get("hero_ids") or []
    if len(hero_ids) < 100 or hero_ids != sorted(set(hero_ids)):
        raise ValueError(f"hero_ids must be strictly sorted unique list with >=100 heroes, got {len(hero_ids)}")

    n = len(hero_ids)
    expected_tri = (n * (n - 1)) // 2
    brackets = snapshot.get("brackets") or {}
    if "DIVINE" not in brackets:
        raise ValueError("Snapshot missing required default bracket 'DIVINE'")
    for bname, bdata in brackets.items():
        if len(bdata.get("with_ml") or []) != expected_tri:
            raise ValueError(f"Bracket {bname} with_ml len != {expected_tri}")
        if len(bdata.get("vs_ml") or []) != expected_tri:
            raise ValueError(f"Bracket {bname} vs_ml len != {expected_tri}")
        for v in bdata["with_ml"]:
            if not isinstance(v, int) or abs(v) > MAX_ABS_MILLI_LOGIT:
                raise ValueError(f"Out-of-range synergy milli-logit: {v}")
        for v in bdata["vs_ml"]:
            if not isinstance(v, int) or abs(v) > MAX_ABS_MILLI_LOGIT:
                raise ValueError(f"Out-of-range counter milli-logit: {v}")

    builds = snapshot.get("builds") or {}
    if len(builds) < len(hero_ids):
        raise ValueError(f"Too few build entries: {len(builds)} < {len(hero_ids)}")
    for k, b in builds.items():
        for it in b.get("it") or []:
            if not (it["p25"] <= it["p50"] <= it["p75"]):
                raise ValueError(f"Non-monotonic quantiles in build {k} item {it['s']}: {it}")

    raw = json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > max_bytes:
        raise ValueError(f"Snapshot size {len(raw)} bytes exceeds limit {max_bytes} bytes")
    return len(raw)


def load_baseline_pos_rates(path: Optional[Path]) -> Dict[int, List[float]]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rates = data.get("rates") or {}
        out: Dict[int, List[float]] = {}
        for k, v in rates.items():
            if isinstance(v, list) and len(v) == 5:
                out[int(k)] = [float(x) for x in v]
        return out
    except Exception:
        return {}


def build_snapshot(args: argparse.Namespace) -> Dict[str, Any]:
    now_ts = int(time.time())
    client = ApiClient(
        opendota_key=os.environ.get("OPENDOTA_API_KEY"),
        stratz_token=os.environ.get("STRATZ_API_TOKEN"),
    )
    brackets = [b.strip().upper() for b in args.brackets.split(",") if b.strip().upper() in BRACKET_SPECS]
    if "DIVINE" not in brackets:
        brackets.insert(0, "DIVINE")

    # 1. Resolve exact 7.42 patch start timestamp & Valve 7.42a official item catalog
    patch_start_ts = resolve_patch_start_ts(client, args.patch)
    item_id_to_slug, valid_slugs = fetch_valve_item_catalog(client)
    print(
        f"[meta] patch={args.patch} start_ts={patch_start_ts} "
        f"({dt.datetime.fromtimestamp(patch_start_ts, dt.timezone.utc).strftime('%Y-%m-%d')}Z), "
        f"valve_items={len(valid_slugs)}",
        file=sys.stderr,
    )

    # 2. Fetch OpenDota heroStats (all current heroes + official bracket win/pick totals)
    hero_stats_rows = client.get_json(f"{OPENDOTA_BASE}/heroStats")
    hero_ids = sorted(int(r["id"]) for r in hero_stats_rows if int(r.get("id") or 0) > 0)
    hero_roles = {int(r["id"]): list(r.get("roles") or []) for r in hero_stats_rows}
    hero_stats_by_id = {int(r["id"]): r for r in hero_stats_rows}
    baseline_pos = load_baseline_pos_rates(Path(args.baseline_pos_rates) if args.baseline_pos_rates else None)

    use_stratz = (
        args.source in ("stratz", "hybrid")
        or (args.source == "auto" and bool(client.stratz_token))
    )
    source_used = "opendota_api"

    bracket_payloads: Dict[str, Any] = {}
    builds_payload: Dict[str, Any] = {}
    total_sample_matches = 0
    final_divine_pos_rates: Dict[int, List[float]] = {}

    if use_stratz and client.stratz_token:
        try:
            print("[stratz] collecting official STRATZ GraphQL meta snapshot...", file=sys.stderr)
            for b in brackets:
                sdata = collect_stratz_bracket_data(client, b, hero_ids, item_id_to_slug)
                pos_rates, qual_masks = compute_pos_rates_and_qual(
                    hero_ids, sdata["pos_counts"], baseline_pos, hero_roles
                )
                if b == "DIVINE":
                    final_divine_pos_rates = pos_rates
                    for (hid, pos), rec in sdata["item_builds"].items():
                        builds_payload[f"{hid}:{pos}"] = rec
                bracket_payloads[b] = build_bracket_payload(
                    hero_ids,
                    sdata["hero_games"],
                    sdata["hero_wins"],
                    pos_rates,
                    qual_masks,
                    sdata["with_pairs"],
                    sdata["vs_pairs"],
                    sdata["sample_matches"],
                )
                total_sample_matches = max(total_sample_matches, sdata["sample_matches"])
            source_used = "stratz_graphql"
        except Exception as e:
            if args.source == "stratz":
                raise
            print(f"[stratz] GraphQL unavailable ({e}); falling back to OpenDota official API", file=sys.stderr)
            bracket_payloads.clear()
            builds_payload.clear()

    # OpenDota official API pipeline (standalone or hybrid fallback)
    if not bracket_payloads:
        pub_data = fetch_opendota_public_pair_chunks(
            client=client,
            min_start_ts=patch_start_ts,
            days=args.days,
            chunk_hours=args.chunk_hours,
            brackets=brackets,
            now_ts=now_ts,
        )
        parsed_742 = fetch_opendota_742_parsed_builds(
            client=client,
            min_start_ts=patch_start_ts,
            item_id_to_slug=item_id_to_slug,
            valid_slugs=valid_slugs,
        )
        pos_rates, qual_masks = compute_pos_rates_and_qual(
            hero_ids, parsed_742["pos_counts"], baseline_pos, hero_roles
        )
        final_divine_pos_rates = pos_rates

        anchor_timings, anchor_pop = fetch_opendota_public_item_anchors(
            client=client,
            hero_ids=hero_ids,
            item_id_to_slug=item_id_to_slug,
            valid_slugs=valid_slugs,
            skip_network=args.skip_item_anchors,
        )

        divine_base_wr: Dict[int, float] = {}
        for b in brackets:
            bpub = pub_data[b]
            # Merge chunked 7.42 public_matches hero totals with /api/heroStats bracket totals
            h_games: Dict[int, int] = {}
            h_wins: Dict[int, int] = {}
            for hid in hero_ids:
                g = bpub["hero_games"].get(hid, 0)
                w = bpub["hero_wins"].get(hid, 0)
                if g < 50:
                    row = hero_stats_by_id.get(hid, {})
                    for pk, wk in BRACKET_SPECS[b]["hero_stats_keys"]:
                        g += int(row.get(pk) or 0)
                        w += int(row.get(wk) or 0)
                h_games[hid] = g
                h_wins[hid] = w
                if b == "DIVINE":
                    divine_base_wr[hid] = (w + 10.0) / (g + 20.0)

            bracket_payloads[b] = build_bracket_payload(
                hero_ids,
                h_games,
                h_wins,
                pos_rates,
                qual_masks,
                bpub["with_pairs"],
                bpub["vs_pairs"],
                bpub["sample_matches"],
            )
            total_sample_matches = max(total_sample_matches, bpub["sample_matches"])

        builds_payload = synthesize_opendota_builds(
            hero_ids=hero_ids,
            pos_rates=pos_rates,
            hero_base_wr=divine_base_wr,
            parsed=parsed_742,
            anchor_timings=anchor_timings,
            anchor_pop=anchor_pop,
        )
        source_used = "opendota_api"

    snapshot: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "patch": args.patch,
        "generated_at": now_ts,
        "patch_start_ts": patch_start_ts,
        "source": source_used,
        "sample_matches": int(total_sample_matches),
        "prior_k": int(PRIOR_PAIR_STRENGTH),
        "hero_ids": hero_ids,
        "brackets": bracket_payloads,
        "builds": builds_payload,
    }

    byte_size = validate_snapshot(snapshot, args.patch, args.max_bytes)
    print(
        f"[meta] snapshot validated: patch={args.patch} source={source_used} "
        f"heroes={len(hero_ids)} brackets={list(bracket_payloads.keys())} "
        f"builds={len(builds_payload)} size={byte_size:,} bytes ({byte_size / 1024:.1f} KB)",
        file=sys.stderr,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compact_bytes = json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_path.write_bytes(compact_bytes)

    if args.write_gz:
        gz_path = out_path.with_suffix(out_path.suffix + ".gz")
        with gzip.open(gz_path, "wb", compresslevel=9) as f:
            f.write(compact_bytes)
        sha_path = out_path.with_suffix(out_path.suffix + ".sha256")
        digest = hashlib.sha256(compact_bytes).hexdigest()
        sha_path.write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")
        print(
            f"[meta] wrote {gz_path} ({gz_path.stat().st_size / 1024:.1f} KB) and {sha_path}",
            file=sys.stderr,
        )

    if args.pos_rates_out and final_divine_pos_rates:
        pr_path = Path(args.pos_rates_out)
        pr_payload = {
            "fetched_at": now_ts,
            "patch": args.patch,
            "bracket": "DIVINE",
            "rates": {str(hid): vals for hid, vals in final_divine_pos_rates.items()},
        }
        pr_path.write_text(
            json.dumps(pr_payload, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[meta] updated {pr_path}", file=sys.stderr)

    return snapshot


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Dota 2 7.42a offline static meta snapshot (< 2MB).")
    p.add_argument("--patch", default=DEFAULT_PATCH, help="Target Dota 2 patch (strictly validated)")
    p.add_argument(
        "--source",
        choices=("auto", "stratz", "opendota", "hybrid"),
        default="auto",
        help="API source: auto (STRATZ GraphQL if token else OpenDota), stratz, opendota, hybrid",
    )
    p.add_argument("--brackets", default="DIVINE,ANCIENT,ALL", help="Comma-separated brackets to include")
    p.add_argument("--days", type=int, default=7, help="Lookback days (clamped to >= patch start)")
    p.add_argument("--chunk-hours", type=int, default=3, help="OpenDota public_matches chunk window (hours)")
    p.add_argument("--out", default="assets/meta_snapshot_7.42a.json", help="Output JSON snapshot path")
    p.add_argument(
        "--baseline-pos-rates",
        default="assets/default_pos_rates.json",
        help="Optional existing pos_rates prior JSON",
    )
    p.add_argument(
        "--pos-rates-out",
        default="",
        help="Optional path to refresh assets/default_pos_rates.json",
    )
    p.add_argument("--write-gz", action="store_true", help="Also emit .json.gz and .sha256 for CDN/Release")
    p.add_argument("--max-bytes", type=int, default=MAX_SNAPSHOT_BYTES, help="Hard max JSON size in bytes")
    p.add_argument(
        "--skip-item-anchors",
        action="store_true",
        help="Skip per-hero public itemTimings/itemPopularity HTTP calls (fast smoke mode)",
    )
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    build_snapshot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
