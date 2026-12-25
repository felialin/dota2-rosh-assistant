#!/usr/bin/env python3
"""Prepare compact zero-leakage target/role manifests for Rust `rosh-replay-audit` export commands,
and convert Rust-exported zero-skew CSV features back into `.npz` datasets for C2 retraining.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from common import FARM_VALUE_FEATURE_NAMES, PINNED_HELDOUT_MATCH_IDS, TARGET_PATCH


def cmd_prepare(args: argparse.Namespace) -> int:
    split_path = args.artifacts_dir / f"split_manifest_{TARGET_PATCH}.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert split.get("patch") == TARGET_PATCH

    all_split_mids: set[int] = set()
    for role in ("pos1", "pos2"):
        rinfo = split["roles"][role]
        all_split_mids.update(int(x) for x in rinfo["train_match_ids"])
        all_split_mids.update(int(x) for x in rinfo["val_match_ids"])
        all_split_mids.update(int(x) for x in rinfo["test_match_ids"])

    overlap = all_split_mids & PINNED_HELDOUT_MATCH_IDS
    assert not overlap, f"CRITICAL: held-out leakage in split manifest: {overlap}"

    targets_by_match: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    roles_by_match: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    total_rows = 0

    for role in ("pos1", "pos2"):
        npz = np.load(args.data_dir / f"farm_dataset_{role}_{TARGET_PATCH}.npz", allow_pickle=False)
        assert str(npz["patch"].item()) == TARGET_PATCH
        mids = npz["match_id"].astype(np.int64)
        teams = npz["team"].astype(np.int8)
        hids = npz["hero_id"].astype(np.int32)
        clks = npz["clock"].astype(np.int32)
        y60 = npz["y_future60_gold"].astype(np.float32)
        y60l = npz["y_future60_lane_gold"].astype(np.float32)
        y60n = npz["y_future60_neutral_gold"].astype(np.float32)
        y30 = npz["y_future30_gold"].astype(np.float32)
        tiers = npz["source_tier"].astype(np.int8)
        srcs = npz["match_source_code"].astype(np.int8)
        w = npz["sample_weight"].astype(np.float32)
        ill = npz["is_illusion_multi"].astype(np.int8)
        rem = npz["remote_gold_ratio"].astype(np.float32)
        nz = npz["next_zone_idx"].astype(np.int16)
        nw15 = npz["nw_15m"].astype(np.int32)
        nw20 = npz["nw_20m"].astype(np.int32)

        for i in range(len(mids)):
            mid = int(mids[i])
            if mid in PINNED_HELDOUT_MATCH_IDS:
                raise RuntimeError(f"CRITICAL: held-out match {mid} found in {role} npz!")
            ms = str(mid)
            team = int(teams[i])
            hid = int(hids[i])
            rk = f"{team}:{role}"
            if rk not in roles_by_match[ms]:
                roles_by_match[ms][rk] = {
                    "team": team,
                    "role": role,
                    "hero_id": hid,
                    "source_tier": int(tiers[i]),
                    "match_source_code": int(srcs[i]),
                    "sample_weight": round(float(w[i]), 3),
                    "is_illusion_multi": int(ill[i]),
                    "nw_15m": int(nw15[i]),
                    "nw_20m": int(nw20[i]),
                }
            targets_by_match[ms].append(
                {
                    "r": 1 if role == "pos1" else 2,
                    "t": team,
                    "h": hid,
                    "c": int(clks[i]),
                    "y60": round(float(y60[i]), 2),
                    "y60l": round(float(y60l[i]), 2),
                    "y60n": round(float(y60n[i]), 2),
                    "y30": round(float(y30[i]), 2),
                    "tier": int(tiers[i]),
                    "src": int(srcs[i]),
                    "w": round(float(w[i]), 3),
                    "ill": int(ill[i]),
                    "rem": round(float(rem[i]), 4),
                    "nz": int(nz[i]),
                    "nw15": int(nw15[i]),
                    "nw20": int(nw20[i]),
                }
            )
            total_rows += 1

    # Also keep role manifest restricted to unique split matches for LTR / eval-farm-pro
    roles_out = {
        "patch": TARGET_PATCH,
        "pinned_heldout_excluded": sorted(PINNED_HELDOUT_MATCH_IDS),
        "matches": {
            ms: list(rmap.values())
            for ms, rmap in sorted(roles_by_match.items())
            if int(ms) not in PINNED_HELDOUT_MATCH_IDS
        },
    }
    targets_out = {
        "patch": TARGET_PATCH,
        "pinned_heldout_excluded": sorted(PINNED_HELDOUT_MATCH_IDS),
        "feature_names": FARM_VALUE_FEATURE_NAMES,
        "matches": dict(sorted(targets_by_match.items())),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tp = args.out_dir / f"rust_export_targets_{TARGET_PATCH}.json"
    rp = args.out_dir / f"rust_role_manifest_{TARGET_PATCH}.json"
    tp.write_text(json.dumps(targets_out, separators=(",", ":")), encoding="utf-8")
    rp.write_text(json.dumps(roles_out, separators=(",", ":")), encoding="utf-8")
    print(
        f"[OK] Prepared {len(targets_by_match)} matches ({total_rows:,} windows) -> {tp} ({tp.stat().st_size/1024:.1f} KB) & {rp}",
        flush=True,
    )
    return 0


def cmd_csv_to_npz(args: argparse.Namespace) -> int:
    rows_by_role: Dict[str, List[List[float]]] = {"pos1": [], "pos2": []}
    meta_by_role: Dict[str, Dict[str, List[Any]]] = {
        role: defaultdict(list) for role in ("pos1", "pos2")
    }
    with open(args.csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        for fn in FARM_VALUE_FEATURE_NAMES:
            if fn not in header:
                raise ValueError(f"Missing feature column {fn!r} in {args.csv_path}")
        for rec in reader:
            role = "pos1" if int(rec["role_code"]) == 1 else "pos2"
            mid = int(rec["match_id"])
            if mid in PINNED_HELDOUT_MATCH_IDS:
                raise RuntimeError(f"CRITICAL: held-out match {mid} found in exported CSV!")
            rows_by_role[role].append([float(rec[fn]) for fn in FARM_VALUE_FEATURE_NAMES])
            m = meta_by_role[role]
            m["match_id"].append(mid)
            m["team"].append(int(rec["team"]))
            m["hero_id"].append(int(rec["hero_id"]))
            m["clock"].append(int(rec["clock"]))
            m["zone_idx"].append(int(rec["zone_idx"]))
            m["next_zone_idx"].append(int(rec["next_zone_idx"]))
            m["y_future60_gold"].append(float(rec["y60"]))
            m["y_future60_lane_gold"].append(float(rec["y60_lane"]))
            m["y_future60_neutral_gold"].append(float(rec["y60_neut"]))
            m["y_future30_gold"].append(float(rec["y30"]))
            m["source_tier"].append(int(rec["source_tier"]))
            m["match_source_code"].append(int(rec["match_source_code"]))
            m["sample_weight"].append(float(rec["sample_weight"]))
            m["is_illusion_multi"].append(int(rec["is_illusion_multi"]))
            m["remote_gold_ratio"].append(float(rec["remote_gold_ratio"]))
            m["nw_15m"].append(int(rec["nw_15m"]))
            m["nw_20m"].append(int(rec["nw_20m"]))

    for role in ("pos1", "pos2"):
        X = np.asarray(rows_by_role[role], dtype=np.float32)
        m = meta_by_role[role]
        out_npz = args.out_dir / f"farm_dataset_{role}_zeroskew_{TARGET_PATCH}.npz"
        np.savez_compressed(
            out_npz,
            patch=np.array(TARGET_PATCH),
            role=np.array(role),
            feature_names=np.array(FARM_VALUE_FEATURE_NAMES),
            X=X,
            y_future60_gold=np.asarray(m["y_future60_gold"], dtype=np.float32),
            y_future60_lane_gold=np.asarray(m["y_future60_lane_gold"], dtype=np.float32),
            y_future60_neutral_gold=np.asarray(m["y_future60_neutral_gold"], dtype=np.float32),
            y_future30_gold=np.asarray(m["y_future30_gold"], dtype=np.float32),
            remote_gold_ratio=np.asarray(m["remote_gold_ratio"], dtype=np.float32),
            clock=np.asarray(m["clock"], dtype=np.int32),
            zone_idx=np.asarray(m["zone_idx"], dtype=np.int16),
            next_zone_idx=np.asarray(m["next_zone_idx"], dtype=np.int16),
            match_id=np.asarray(m["match_id"], dtype=np.int64),
            hero_id=np.asarray(m["hero_id"], dtype=np.int32),
            team=np.asarray(m["team"], dtype=np.int8),
            source_tier=np.asarray(m["source_tier"], dtype=np.int8),
            match_source_code=np.asarray(m["match_source_code"], dtype=np.int8),
            sample_weight=np.asarray(m["sample_weight"], dtype=np.float32),
            is_illusion_multi=np.asarray(m["is_illusion_multi"], dtype=np.int8),
            nw_15m=np.asarray(m["nw_15m"], dtype=np.int32),
            nw_20m=np.asarray(m["nw_20m"], dtype=np.int32),
        )
        print(
            f"[OK] {role.upper()} zero-skew NPZ: {out_npz} ({len(X):,} rows, "
            f"{len(set(m['match_id']))} matches, {out_npz.stat().st_size/1024:.1f} KB)",
            flush=True,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--data-dir", type=Path, default=Path("tools/farm_model/data"))
    p1.add_argument("--artifacts-dir", type=Path, default=Path("tools/farm_model/artifacts"))
    p1.add_argument("--out-dir", type=Path, default=Path("tools/farm_model/data"))
    p2 = sub.add_parser("csv-to-npz")
    p2.add_argument("csv_path", type=Path)
    p2.add_argument("--out-dir", type=Path, default=Path("tools/farm_model/data"))
    args = parser.parse_args()
    if args.cmd == "prepare":
        return cmd_prepare(args)
    return cmd_csv_to_npz(args)


if __name__ == "__main__":
    raise SystemExit(main())
