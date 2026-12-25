#!/usr/bin/env python3
"""Sync verified 7.42a OpenDota /api/proMatches provenance into match_sources.json and audit manifests.

Read-only against OpenDota public API (/api/proMatches) and local v4 .json.gz headers; strictly
preserves pro_experts tags, excludes the 10 pinned CI held-out matches from pro_experts_manifest,
and backfills exact game_build (>= 7045) for every curated pro-expert match.
"""

from __future__ import annotations

import gzip
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Set

from common import MIN_GAME_BUILD, PINNED_HELDOUT_MATCH_IDS, TARGET_PATCH

OPENDOTA_PRO_URL = "https://api.opendota.com/api/proMatches"
USER_AGENT = "dota2-rosh-assistant-farm-c1/1.0 (7.42a research)"
_BUILD_RE = re.compile(r'"game_build"\s*:\s*(\d+)')


def fetch_recent_pro_match_ids(min_match_id: int = 9_153_500_000, max_pages: int = 10) -> Set[int]:
    pro_ids: Set[int] = set()
    cursor = None
    for page in range(max_pages):
        url = OPENDOTA_PRO_URL if cursor is None else f"{OPENDOTA_PRO_URL}?less_than_match_id={cursor}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            rows = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(rows, list) or not rows:
            break
        min_seen = None
        for r in rows:
            mid = r.get("match_id")
            if isinstance(mid, int):
                min_seen = mid if min_seen is None else min(min_seen, mid)
                if mid >= min_match_id:
                    pro_ids.add(mid)
        if min_seen is None or min_seen <= min_match_id:
            break
        cursor = min_seen
        time.sleep(1.3)
    return pro_ids


def read_game_build(path: Path) -> int | None:
    try:
        if path.name.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                head = fh.read(1024)
        else:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                head = fh.read(1024)
        m = _BUILD_RE.search(head)
        return int(m.group(1)) if m else None
    except OSError:
        return None


def main() -> int:
    audit_dir = Path("data/replay_audit_v4")
    ms_path = audit_dir / "match_sources.json"
    exp_path = audit_dir / "pro_experts_manifest_7.42a.json"

    match_sources: Dict[str, Any] = json.loads(ms_path.read_text(encoding="utf-8")) if ms_path.exists() else {}
    experts_manifest: Dict[str, Any] = (
        json.loads(exp_path.read_text(encoding="utf-8"))
        if exp_path.exists()
        else {"patch": TARGET_PATCH, "matches": {}}
    )

    print("[SYNC] Fetching OpenDota /api/proMatches back to match_id >= 9,153,500,000...", flush=True)
    pro_ids = fetch_recent_pro_match_ids(min_match_id=9_153_500_000, max_pages=10)
    print(f"[SYNC] OpenDota returned {len(pro_ids)} proMatches in 7.42a match_id window.", flush=True)

    # Ensure pinned held-out matches are never in pro_experts_manifest
    removed_ho = 0
    for ho in PINNED_HELDOUT_MATCH_IDS:
        if experts_manifest.get("matches", {}).pop(str(ho), None) is not None:
            removed_ho += 1

    # Upgrade legacy "pro_or_immortal" entries that are verified official proMatches -> "pro"
    upgraded = 0
    exp_matches = experts_manifest.get("matches", {})
    for mid_str, rec in list(match_sources.items()):
        if not mid_str.isdigit() or not isinstance(rec, dict):
            continue
        mid = int(mid_str)
        if mid_str in exp_matches and rec.get("source") != "pro_experts":
            rec["source"] = "pro_experts"
        elif mid in pro_ids and rec.get("source") == "pro_or_immortal":
            rec["source"] = "pro"
            upgraded += 1

    # Backfill game_build into pro_experts_manifest & audit counts
    pos1_exp_mids: Set[int] = set()
    pos2_exp_mids: Set[int] = set()
    for mid_str, rec in list(exp_matches.items()):
        p = audit_dir / f"{mid_str}.json.gz"
        if not p.exists():
            p = audit_dir / f"{mid_str}.json"
        if not p.exists():
            # Remove stale manifest entry if replay file doesn't exist
            exp_matches.pop(mid_str, None)
            continue
        gb = read_game_build(p)
        if gb is None or gb < MIN_GAME_BUILD:
            exp_matches.pop(mid_str, None)
            continue
        rec["game_build"] = gb
        roles = {str(e.get("role", "")).lower() for e in rec.get("experts", [])}
        if "pos1" in roles:
            pos1_exp_mids.add(int(mid_str))
        if "pos2" in roles:
            pos2_exp_mids.add(int(mid_str))

    # Write atomically
    tmp_ms = ms_path.with_suffix(".json.part")
    tmp_ms.write_text(json.dumps(match_sources, indent=2, sort_keys=True), encoding="utf-8")
    tmp_ms.replace(ms_path)

    tmp_exp = exp_path.with_suffix(".json.part")
    tmp_exp.write_text(json.dumps(experts_manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    tmp_exp.replace(exp_path)

    src_counts = Counter(
        (v.get("source") if isinstance(v, dict) else str(v))
        for k, v in match_sources.items()
        if k.isdigit() and int(k) not in PINNED_HELDOUT_MATCH_IDS
    )
    print(
        f"[SYNC] Upgraded {upgraded} existing pro_or_immortal -> pro | removed held-out from manifest={removed_ho}\n"
        f"[SYNC] Non-heldout match_sources breakdown: {dict(src_counts)}\n"
        f"[SYNC] Curated pro_experts_manifest verified 7.42a matches: total={len(exp_matches)} "
        f"(pos1={len(pos1_exp_mids)}, pos2={len(pos2_exp_mids)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
