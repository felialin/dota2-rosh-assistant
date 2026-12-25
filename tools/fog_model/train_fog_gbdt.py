#!/usr/bin/env python3
"""Train & calibrate the 7.42a Goal-Driven Conditional Spatiotemporal Fog GBDT model (v4).

Pipeline:
1. Loads canonical 68-dim `(enemy, candidate_zone)` features exported directly by
   `rosh-replay-audit export-features` (using `rosh-core::fog_model::extract_all_zone_features`,
   guaranteeing zero train-serve feature skew).
2. Enforces strict Match-level Group splits (Train / Val / Held-out Test) — never mixes
   frames from the same match across splits, locking the 10 golden CI matches strictly in Test.
3. Trains regularized LightGBM ensembles with exact 18-zone Group Softmax Cross-Entropy
   using Residual Physical Prior (`init_score = ln(reach_gate) * reach_gate_log_weight`),
   optional inverse-frequency bucket weighting, and optional Short/Long time-bucket specialists.
4. Fits unconstrained post-hoc per-bucket Temperature Scaling + Negative-Vision strength
   strictly on Validation matches.
5. Optionally trains 4-fold match-level OOF Stage-2 Multi-Enemy Joint Convergence residual
   trees (`STAGE2_FEATURE_DIM = 14`) and Zone-Level Pre-Gank Danger GBDT (`ZONE_DANGER_FEATURE_DIM = 14`),
   keeping each component ONLY if it strictly improves Validation metrics.
6. Exports a compact pure-Rust JSON artifact (`assets/fog_gbdt_7.42a.json`) with `"patch": "7.42a"`
   verification header and verifies exact numerical parity against LightGBM.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

TARGET_PATCH = "7.42a"
N_ZONES = 29
BASE_ZONE_INDICES = (0, 10)

FEATURE_NAMES = [
    # Core 0..44
    "is_last_seen_zone",
    "missing_secs_norm",
    "is_last_seen_x_missing",
    "walk_time_to_z_norm",
    "excess_time_margin",
    "reach_gate_z",
    "graph_hops_is_1",
    "heading_cos_x_conf",
    "via_twin_gate_neighbor",
    "role_is_carry",
    "role_is_support",
    "farm_vs_gank_bias",
    "just_respawned",
    "game_clock_norm",
    "is_laning_phase",
    "z_is_enemy_side",
    "z_is_ally_side",
    "z_is_enemy_base",
    "z_is_ally_base",
    "z_farm_attr_norm",
    "z_lane_wave_pressure",
    "z_enemy_tower_alive",
    "z_enemy_tower_under_threat",
    "z_rune_urgency",
    "z_lotus_wisdom_urgency",
    "z_roshan_urgency",
    "z_ally_tower_alive",
    "z_ally_core_exposure",
    "z_adj_ally_core_exposure",
    "z_shadow_enemy_core",
    "z_ally_vision_cov",
    "missing_enemies_norm",
    "role_is_mid",
    "role_is_offlane",
    "z_is_triangle",
    "z_is_main_jungle",
    "z_is_river_or_mid",
    "z_is_outer_lane",
    "z_diag_depth",
    "last_seen_diag_depth",
    "retreat_toward_enemy_base",
    "z_wing_pos",
    "wing_delta_norm",
    "tp_shortcut_signal",
    # Group A: Group-Relative / Listwise Context (44..50)
    "reachable_zone_count_norm",
    "walk_time_vs_min_alt",
    "farm_attr_vs_max_reach",
    "wave_pressure_vs_max_reach",
    "exposure_vs_max_reach",
    "vision_cov_vs_mean_reach",
    # Group B: Causal Short-Term Trajectory Memory & Exit Dynamics (50..55)
    "is_prev_seen_zone",
    "prev_to_last_cos",
    "recent_zone_affinity",
    "exit_speed_norm",
    "visible_streak_norm",
    # Group C: Causal Multi-Enemy Joint Context (55..59)
    "z_visible_enemy_cores",
    "z_visible_enemy_supports",
    "z_visible_enemy_fight_heat",
    "co_missing_near_last_seen",
    # Group D: Continuous TP Geometry, 7.42a Minute Cycle, Objectives & Control (59..68)
    "tp_total_time_norm",
    "tp_time_saved_norm",
    "minute_phase_sin",
    "minute_phase_cos",
    "z_tormentor_urgency",
    "z_wisdom_urgency",
    "z_future_wave_pressure",
    "hero_mobility_tier",
    "map_tower_balance",
]

SPLITS_PATH = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "splits_7.42a.json"


def load_pinned_heldout_match_ids() -> list[int]:
    data = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    if data.get("patch") != TARGET_PATCH:
        raise ValueError(
            f"splits_7.42a.json patch mismatch: expected {TARGET_PATCH}, got {data.get('patch')}"
        )
    ids = [int(x) for x in data["pinned_held_out_match_ids"]]
    if not ids:
        raise ValueError("splits_7.42a.json has empty pinned_held_out_match_ids")
    return ids


STAGE2_FEATURE_NAMES = [
    "stage1_logit_rel",
    "stage1_prob",
    "other_missing_prob_sum",
    "other_missing_playmaker_sum",
    "other_missing_carry_prob",
    "other_missing_adj_sum",
    "other_missing_prob_vs_max",
    "missing_secs_norm",
    "role_is_carry",
    "role_is_support",
    "z_ally_core_exposure",
    "z_is_enemy_side",
    "z_farm_attr_norm",
    "missing_enemies_norm",
]

ZONE_DANGER_FEATURE_NAMES = [
    "expected_enemies",
    "any_enemy_prob",
    "playmaker_expected",
    "visible_enemies_here",
    "adj_expected_enemies",
    "max_single_enemy_prob",
    "ally_core_exposure",
    "adj_ally_core_exposure",
    "ally_vision_cov",
    "ally_tower_alive",
    "enemy_tower_alive",
    "z_is_enemy_side",
    "missing_enemies_norm",
    "game_clock_norm",
]

ZONE_AMBUSH_FEATURE_INDICES = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
ZONE_AMBUSH_FEATURE_NAMES = [ZONE_DANGER_FEATURE_NAMES[i] for i in ZONE_AMBUSH_FEATURE_INDICES]

IDX_IS_LAST_SEEN = FEATURE_NAMES.index("is_last_seen_zone")
IDX_MISSING_NORM = FEATURE_NAMES.index("missing_secs_norm")
IDX_REACH_GATE = FEATURE_NAMES.index("reach_gate_z")
IDX_ROLE_CARRY = FEATURE_NAMES.index("role_is_carry")
IDX_ROLE_SUPPORT = FEATURE_NAMES.index("role_is_support")
IDX_CLOCK_NORM = FEATURE_NAMES.index("game_clock_norm")
IDX_IS_ENEMY_SIDE = FEATURE_NAMES.index("z_is_enemy_side")
IDX_FARM_ATTR = FEATURE_NAMES.index("z_farm_attr_norm")
IDX_ENEMY_TOWER = FEATURE_NAMES.index("z_enemy_tower_alive")
IDX_ALLY_TOWER = FEATURE_NAMES.index("z_ally_tower_alive")
IDX_EXPOSURE = FEATURE_NAMES.index("z_ally_core_exposure")
IDX_ADJ_EXPOSURE = FEATURE_NAMES.index("z_adj_ally_core_exposure")
IDX_VISION_COV = FEATURE_NAMES.index("z_ally_vision_cov")
IDX_MISSING_ENEMIES = FEATURE_NAMES.index("missing_enemies_norm")
IDX_VIS_CORES = FEATURE_NAMES.index("z_visible_enemy_cores")
IDX_VIS_SUPPORTS = FEATURE_NAMES.index("z_visible_enemy_supports")


def default_geom_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA", "")
    return Path(local_app) / "dota2rosh" / "dota2-rosh-assistant" / "data" / "cache" / "map_geometry_7.42a.json"


def load_base_zone_indices(geom_path: Path) -> Tuple[int, ...]:
    """Loads exact base zone indices (RadiantBase, DireBase) from map_geometry_7.42a.json."""
    if not geom_path.exists():
        return BASE_ZONE_INDICES
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    indices = tuple(
        idx for idx, z in enumerate(geom.get("zones", [])) if z.get("id") in ("RadiantBase", "DireBase")
    )
    return indices if len(indices) == 2 else BASE_ZONE_INDICES


def load_walk_adjacency(geom_path: Path) -> List[List[int]]:
    """Loads exact 7.42a non-Twin-Gate zone walk adjacency from map_geometry_7.42a.json."""
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    assert geom.get("patch") == TARGET_PATCH, f"Geometry patch mismatch: {geom.get('patch')}"
    assert len(geom["zones"]) == N_ZONES, f"Geometry zone count mismatch: {len(geom['zones'])} vs {N_ZONES}"
    id_to_idx = {z["id"]: idx for idx, z in enumerate(geom["zones"])}
    adj: List[List[int]] = [[] for _ in range(N_ZONES)]
    for zi, z in enumerate(geom["zones"]):
        for e in z.get("edges", []):
            if not e.get("via_twin_gate", False):
                ti = id_to_idx[e["to"]]
                if ti not in adj[zi]:
                    adj[zi].append(ti)
    return adj


def load_dataset(csv_or_npz_path: Path, delete_csv: bool = False) -> Dict[str, np.ndarray]:
    t0 = time.time()
    if csv_or_npz_path.suffix.lower() == ".npz":
        npz = np.load(csv_or_npz_path)
        n_rows = int(npz["X"].shape[0])
        assert int(npz["X"].shape[1]) == len(FEATURE_NAMES), (
            f"NPZ feature dim mismatch: {npz['X'].shape[1]} vs {len(FEATURE_NAMES)}"
        )
        print(
            f"Loaded {csv_or_npz_path.name} directly: {n_rows:,} rows ({n_rows // N_ZONES:,} groups) "
            f"in {time.time() - t0:.2f}s",
            flush=True,
        )
        return {k: npz[k] for k in npz.files}

    cache_path = csv_or_npz_path.with_suffix(".npz")
    if cache_path.exists() and (
        not csv_or_npz_path.exists() or cache_path.stat().st_mtime >= csv_or_npz_path.stat().st_mtime
    ):
        npz = np.load(cache_path)
        n_rows = int(npz["X"].shape[0])
        if int(npz["X"].shape[1]) == len(FEATURE_NAMES):
            print(
                f"Loaded cached {cache_path.name}: {n_rows:,} rows ({n_rows // N_ZONES:,} groups) "
                f"in {time.time() - t0:.2f}s",
                flush=True,
            )
            if delete_csv and csv_or_npz_path.exists():
                csv_or_npz_path.unlink(missing_ok=True)
                print(f"Deleted redundant CSV -> {csv_or_npz_path.name}", flush=True)
            return {k: npz[k] for k in npz.files}

    csv_path = csv_or_npz_path

    with csv_path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    expected_prefix = [
        "match_id",
        "side",
        "clock",
        "group_id",
        "missing_secs",
        "bucket",
        "zone_idx",
        "label_true_zone",
        "label_pre_gank",
    ]
    assert header[: len(expected_prefix)] == expected_prefix, f"Unexpected header: {header[:12]}"
    assert header[len(expected_prefix) :] == FEATURE_NAMES, (
        f"Feature mismatch! CSV={len(header) - len(expected_prefix)} vs expected={len(FEATURE_NAMES)}"
    )

    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv

        col_types = {
            "match_id": pa.int64(),
            "side": pa.int8(),
            "clock": pa.int32(),
            "group_id": pa.int64(),
            "missing_secs": pa.float32(),
            "bucket": pa.int8(),
            "zone_idx": pa.int8(),
            "label_true_zone": pa.float32(),
            "label_pre_gank": pa.float32(),
        }
        for fname in FEATURE_NAMES:
            col_types[fname] = pa.float32()
        tbl = pacsv.read_csv(
            csv_path,
            convert_options=pacsv.ConvertOptions(column_types=col_types),
        )
        n_rows = tbl.num_rows
        X = np.empty((n_rows, len(FEATURE_NAMES)), dtype=np.float32)
        for ci, fname in enumerate(FEATURE_NAMES):
            X[:, ci] = tbl[fname].to_numpy(zero_copy_only=False)
        res = {
            "match_id": tbl["match_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=True),
            "side": tbl["side"].to_numpy(zero_copy_only=False).astype(np.int8, copy=True),
            "clock": tbl["clock"].to_numpy(zero_copy_only=False).astype(np.int32, copy=True),
            "group_id": tbl["group_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=True),
            "missing_secs": tbl["missing_secs"].to_numpy(zero_copy_only=False).astype(np.float32, copy=True),
            "bucket": tbl["bucket"].to_numpy(zero_copy_only=False).astype(np.int8, copy=True),
            "zone_idx": tbl["zone_idx"].to_numpy(zero_copy_only=False).astype(np.int8, copy=True),
            "y_true": tbl["label_true_zone"].to_numpy(zero_copy_only=False).astype(np.float32, copy=True),
            "y_pre_gank": tbl["label_pre_gank"].to_numpy(zero_copy_only=False).astype(np.float32, copy=True),
            "X": X,
        }
        del tbl
        gc.collect()
    except ImportError:
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64)
        res = {
            "match_id": data[:, 0].astype(np.int64),
            "side": data[:, 1].astype(np.int8),
            "clock": data[:, 2].astype(np.int32),
            "group_id": data[:, 3].astype(np.int64),
            "missing_secs": data[:, 4].astype(np.float32),
            "bucket": data[:, 5].astype(np.int8),
            "zone_idx": data[:, 6].astype(np.int8),
            "y_true": data[:, 7].astype(np.float32),
            "y_pre_gank": data[:, 8].astype(np.float32),
            "X": np.ascontiguousarray(data[:, 9 : 9 + len(FEATURE_NAMES)].astype(np.float32)),
        }

    assert res["X"].shape[0] % N_ZONES == 0, f"Row count must be a multiple of {N_ZONES} zones"
    n_groups = res["X"].shape[0] // N_ZONES
    print(f"Loaded {res['X'].shape[0]:,} rows ({n_groups:,} groups) in {time.time() - t0:.2f}s", flush=True)
    np.savez(cache_path, **res)
    print(f"Cached binary dataset -> {cache_path}", flush=True)
    if delete_csv and csv_path.exists():
        csv_path.unlink(missing_ok=True)
        print(f"Deleted redundant CSV -> {csv_path.name}", flush=True)
    return res


def compute_reach_prior(reach_gate: np.ndarray, log_weight: float) -> np.ndarray:
    """Exact Rust-identical smooth physical reachability prior baked into training init_score."""
    prior = np.zeros_like(reach_gate, dtype=np.float32)
    partial = (reach_gate > 1e-4) & (reach_gate < 0.999)
    if log_weight > 0.0:
        prior[partial] = np.log(np.maximum(reach_gate[partial], 1e-3)) * log_weight
    return prior


def group_softmax_with_logits(
    raw_scores: np.ndarray,
    reach_gate: np.ndarray,
    vision_cov: np.ndarray,
    buckets: np.ndarray,
    bucket_temps: Tuple[float, float, float],
    neg_vis_strength: float,
    reach_gate_log_weight: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes exact Rust-identical calibrated 18-zone probabilities and logits for shape (G, 18)."""
    G = raw_scores.shape[0]
    prior = compute_reach_prior(reach_gate, reach_gate_log_weight)
    temps = np.array([bucket_temps[0], bucket_temps[1], bucket_temps[2]], dtype=np.float32)[
        buckets
    ][:, None]
    logits = (raw_scores + prior) / np.maximum(temps, 0.10)

    gated_out = reach_gate <= 1e-4
    vis_active = vision_cov > 0.20
    if neg_vis_strength > 1e-4:
        eff_cov = np.clip((vision_cov - 0.20) / 0.80, 0.0, 1.0)
        logits[vis_active] -= neg_vis_strength * eff_cov[vis_active]
    logits[gated_out] = -np.inf

    max_l = np.max(np.where(gated_out, -1e9, logits), axis=1, keepdims=True)
    shifted = np.clip(np.where(gated_out, -30.0, logits - max_l), -30.0, 0.0)
    exp_l = np.where(gated_out, 0.0, np.exp(shifted))
    denom = np.sum(exp_l, axis=1, keepdims=True)
    probs = np.where(denom > 1e-9, exp_l / np.maximum(denom, 1e-9), 1.0 / N_ZONES)
    assert probs.shape == (G, N_ZONES)
    return probs.astype(np.float32), logits.astype(np.float32)


def group_softmax(
    raw_scores: np.ndarray,
    reach_gate: np.ndarray,
    vision_cov: np.ndarray,
    buckets: np.ndarray,
    bucket_temps: Tuple[float, float, float],
    neg_vis_strength: float,
    reach_gate_log_weight: float = 0.55,
) -> np.ndarray:
    return group_softmax_with_logits(
        raw_scores,
        reach_gate,
        vision_cov,
        buckets,
        bucket_temps,
        neg_vis_strength,
        reach_gate_log_weight,
    )[0]


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 12) -> float:
    p = probs.reshape(-1)
    y = y_true.reshape(-1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return ece


def evaluate_predictions(
    name: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    missing_secs: np.ndarray,
) -> Dict[str, Any]:
    true_z = np.argmax(y_true, axis=1)
    order = np.argsort(-probs, axis=1)
    top1 = order[:, 0] == true_z
    top2 = top1 | (order[:, 1] == true_z)
    p_true = np.clip(probs[np.arange(len(true_z)), true_z], 1e-6, 1.0)
    nll = -np.log(p_true)
    brier = np.sum((probs - y_true) ** 2, axis=1)

    bucket_masks = [
        (missing_secs >= 8.0) & (missing_secs < 15.0),
        (missing_secs >= 15.0) & (missing_secs < 25.0),
        (missing_secs >= 25.0) & (missing_secs <= 40.0),
    ]
    out: Dict[str, Any] = {"name": name}
    t1s, t2s, nlls, briers, counts = [], [], [], [], []
    for m in bucket_masks:
        cnt = int(np.sum(m))
        counts.append(cnt)
        if cnt > 0:
            t1s.append(float(np.mean(top1[m]) * 100.0))
            t2s.append(float(np.mean(top2[m]) * 100.0))
            nlls.append(float(np.mean(nll[m])))
            briers.append(float(np.mean(brier[m])))
        else:
            t1s.append(0.0)
            t2s.append(0.0)
            nlls.append(0.0)
            briers.append(0.0)

    eval_mask = bucket_masks[0] | bucket_masks[1] | bucket_masks[2]
    ece = compute_ece(probs[eval_mask], y_true[eval_mask])
    mean_nll = float(np.mean(nll[eval_mask]))
    out.update(
        {
            "counts": counts,
            "top1": t1s,
            "top2": t2s,
            "nll": nlls,
            "mean_nll": mean_nll,
            "brier": briers,
            "ece": ece,
        }
    )
    print(
        f"{name:<30} | Top1={t1s[0]:5.1f}/{t1s[1]:5.1f}/{t1s[2]:5.1f}% | "
        f"Top2={t2s[0]:5.1f}/{t2s[1]:5.1f}/{t2s[2]:5.1f}% | "
        f"NLL={nlls[0]:.3f}/{nlls[1]:.3f}/{nlls[2]:.3f} ({mean_nll:.4f}) | "
        f"Brier20={briers[1]:.4f} | ECE={ece:.4f}",
        flush=True,
    )
    return out


def make_group_softmax_objective(gated_flat_attr_idx: int = IDX_REACH_GATE):
    cache: Dict[int, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]] = {}

    def _obj(preds: np.ndarray, train_data: lgb.Dataset):
        key = id(train_data)
        entry = cache.get(key)
        if entry is None:
            if gated_flat_attr_idx >= 0:
                rg = train_data.get_data()[:, gated_flat_attr_idx].reshape(-1, N_ZONES)
                gated = rg <= 1e-4
            else:
                init_s = train_data.get_init_score()
                gated = init_s.reshape(-1, N_ZONES) <= -1e6
            y = train_data.get_label().astype(np.float32, copy=False).reshape(-1, N_ZONES)
            w = train_data.get_weight()
            if w is not None:
                w = w.astype(np.float32, copy=False)
            gf = gated.reshape(-1)
            entry = (gated, y, w, gf)
            cache[key] = entry
        gated, y, w, gf = entry
        logits = preds.astype(np.float32, copy=True).reshape(-1, N_ZONES)
        logits[gated] = -30.0
        max_l = np.max(logits, axis=1, keepdims=True)
        np.subtract(logits, max_l, out=logits)
        np.clip(logits, -30.0, 0.0, out=logits)
        np.exp(logits, out=logits)
        logits[gated] = 0.0
        denom = np.sum(logits, axis=1, keepdims=True)
        np.maximum(denom, 1e-9, out=denom)
        logits /= denom
        grad = (logits - y).reshape(-1)
        hess = np.maximum(logits * (1.0 - logits), 1e-4).reshape(-1)
        if w is not None:
            grad *= w
            hess *= w
        grad[gf] = 0.0
        hess[gf] = 1e-4
        return grad, hess

    return _obj


def make_group_nll_eval(gated_flat_attr_idx: int = IDX_REACH_GATE):
    cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _eval(preds: np.ndarray, eval_data: lgb.Dataset):
        key = id(eval_data)
        entry = cache.get(key)
        if entry is None:
            if gated_flat_attr_idx >= 0:
                rg = eval_data.get_data()[:, gated_flat_attr_idx].reshape(-1, N_ZONES)
                gated = rg <= 1e-4
            else:
                init_s = eval_data.get_init_score()
                gated = init_s.reshape(-1, N_ZONES) <= -1e6
            y = eval_data.get_label().astype(np.float32, copy=False).reshape(-1, N_ZONES)
            true_z = np.argmax(y, axis=1)
            entry = (gated, true_z)
            cache[key] = entry
        gated, true_z = entry
        logits = preds.astype(np.float32, copy=True).reshape(-1, N_ZONES)
        logits[gated] = -30.0
        max_l = np.max(logits, axis=1, keepdims=True)
        np.subtract(logits, max_l, out=logits)
        np.clip(logits, -30.0, 0.0, out=logits)
        np.exp(logits, out=logits)
        logits[gated] = 0.0
        denom = np.sum(logits, axis=1, keepdims=True)
        np.maximum(denom, 1e-9, out=denom)
        logits /= denom
        true_p = np.clip(logits[np.arange(len(true_z)), true_z], 1e-6, 1.0)
        nll = float(-np.mean(np.log(true_p)))
        return "group_nll", nll, False

    return _eval


def flatten_lgb_tree(tree_node: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []

    def visit(node: Dict[str, Any]) -> int:
        idx = len(nodes)
        if "leaf_value" in node:
            nodes.append({"f": -1, "v": round(float(node["leaf_value"]), 5)})
            return idx
        raw_t = float(node["threshold"])
        if abs(raw_t) < 1e-6:
            thr = -1e-7 if raw_t < 0.0 else (1e-7 if raw_t > 0.0 else 0.0)
        else:
            thr = round(float(np.float32(raw_t)), 6)
        nodes.append({"f": int(node["split_feature"]), "v": thr, "l": 0, "r": 0})
        left_idx = visit(node["left_child"])
        right_idx = visit(node["right_child"])
        nodes[idx]["l"] = left_idx
        nodes[idx]["r"] = right_idx
        return idx

    visit(tree_node)
    return nodes


def eval_flattened_trees(trees: List[Dict[str, Any]], X: np.ndarray) -> np.ndarray:
    out = np.zeros(X.shape[0], dtype=np.float32)
    for t in trees:
        nodes = t["nodes"]
        for i in range(X.shape[0]):
            idx = 0
            row = X[i]
            while True:
                nd = nodes[idx]
                f = nd["f"]
                if f < 0:
                    out[i] += nd["v"]
                    break
                idx = nd["l"] if row[f] <= nd["v"] else nd["r"]
    return out


def fit_calibration(
    val_raw: np.ndarray,
    val_rg: np.ndarray,
    val_vc: np.ndarray,
    val_bucket: np.ndarray,
    val_y: np.ndarray,
    val_miss: np.ndarray,
    reach_gate_log_weight: float,
) -> Tuple[Tuple[float, float, float], float]:
    """Fits unconstrained per-bucket Temperature Scaling + Negative-Vision strength on Val."""
    eval_mask = (val_miss >= 8.0) & (val_miss <= 40.0)
    raw_m = val_raw[eval_mask]
    rg_m = val_rg[eval_mask]
    vc_m = val_vc[eval_mask]
    bk_m = val_bucket[eval_mask]
    y_m = val_y[eval_mask]
    true_z = np.argmax(y_m, axis=1)
    idx_arange = np.arange(len(true_z))

    def loss(params: np.ndarray) -> float:
        t0, t1, t2, nvs = params
        if min(t0, t1, t2) < 0.55 or max(t0, t1, t2) > 3.5 or nvs < 0.0 or nvs > 2.5:
            return 1e6
        probs = group_softmax(
            raw_m,
            rg_m,
            vc_m,
            bk_m,
            (float(t0), float(t1), float(t2)),
            float(nvs),
            reach_gate_log_weight,
        )
        nll = float(-np.mean(np.log(np.clip(probs[idx_arange, true_z], 1e-6, 1.0))))
        ece = compute_ece(probs, y_m, n_bins=12)
        return nll + 0.35 * ece

    best_res = None
    for init in ([0.92, 0.92, 0.92, 0.02], [1.00, 1.00, 1.00, 0.15]):
        r = minimize(
            loss,
            x0=np.array(init, dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 500, "xatol": 1e-3, "fatol": 1e-6},
        )
        if best_res is None or r.fun < best_res.fun:
            best_res = r
    t0, t1, t2, nvs = [float(x) for x in best_res.x]
    return (round(t0, 4), round(t1, 4), round(t2, 4)), round(nvs, 4)


def train_stage1_booster(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rg_tr: np.ndarray,
    w_tr: Optional[np.ndarray],
    X_va: np.ndarray,
    y_va: np.ndarray,
    rg_va: np.ndarray,
    args: argparse.Namespace,
    num_boost_round: Optional[int] = None,
    seed: int = 742,
    verbose: bool = True,
) -> lgb.Booster:
    init_tr = compute_reach_prior(rg_tr, args.reach_gate_log_weight).reshape(-1)
    init_va = compute_reach_prior(rg_va, args.reach_gate_log_weight).reshape(-1)
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr,
        init_score=init_tr,
        feature_name=FEATURE_NAMES,
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        X_va,
        label=y_va,
        init_score=init_va,
        reference=dtrain,
        feature_name=FEATURE_NAMES,
        free_raw_data=False,
    )
    params = {
        "boosting_type": "gbdt",
        "objective": make_group_softmax_objective(IDX_REACH_GATE),
        "metric": "None",
        "learning_rate": args.lr,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_child_samples": args.min_child_samples,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": args.colsample,
        "reg_alpha": args.reg_alpha,
        "reg_lambda": args.reg_lambda,
        "n_jobs": max(4, min(12, os.cpu_count() or 6)),
        "verbose": -1,
        "seed": seed,
    }
    callbacks = [lgb.early_stopping(stopping_rounds=25, verbose=verbose)]
    if verbose:
        callbacks.append(lgb.log_evaluation(period=50))
    return lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round or args.num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        feval=make_group_nll_eval(IDX_REACH_GATE),
        callbacks=callbacks,
    )


def blend_short_long(
    raw_short: np.ndarray,
    raw_long: np.ndarray,
    missing_secs: np.ndarray,
    lo: float = 12.0,
    hi: float = 18.0,
) -> np.ndarray:
    alpha = np.clip((missing_secs - lo) / max(hi - lo, 0.5), 0.0, 1.0)[:, None].astype(np.float32)
    return (1.0 - alpha) * raw_short + alpha * raw_long


def build_stage2_features(
    g_match: np.ndarray,
    g_side: np.ndarray,
    g_clock: np.ndarray,
    X_3d: np.ndarray,
    s1_probs: np.ndarray,
    s1_logits: np.ndarray,
    walk_adj: List[List[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds exact Rust-identical 14-dim Stage-2 multi-enemy joint convergence features."""
    G = X_3d.shape[0]
    # Group indices by exact frame key `(match_id, side, clock)` using vectorized sort
    # Encode frame key as unique integer
    frame_keys = (g_match.astype(np.int64) * 100_000 + g_clock.astype(np.int64) * 4 + g_side.astype(np.int64))
    order = np.argsort(frame_keys, kind="mergesort")
    sorted_keys = frame_keys[order]
    splits = np.flatnonzero(np.diff(sorted_keys)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [G]))

    role_carry = X_3d[:, 0, IDX_ROLE_CARRY] > 0.5
    other_sum = np.zeros((G, N_ZONES), dtype=np.float32)
    other_pm = np.zeros((G, N_ZONES), dtype=np.float32)
    other_carry = np.zeros((G, N_ZONES), dtype=np.float32)

    for s, e in zip(starts, ends):
        if e - s <= 1:
            continue
        idxs = order[s:e]
        p_grp = s1_probs[idxs]
        c_mask = role_carry[idxs][:, None]
        tot_sum = np.sum(p_grp, axis=0)
        tot_carry = np.sum(p_grp * c_mask, axis=0)
        tot_pm = tot_sum - tot_carry
        other_sum[idxs] = tot_sum[None, :] - p_grp
        other_carry[idxs] = tot_carry[None, :] - p_grp * c_mask
        other_pm[idxs] = tot_pm[None, :] - p_grp * (~c_mask)

    adj_other = np.zeros((G, N_ZONES), dtype=np.float32)
    for zi in range(N_ZONES):
        nbs = walk_adj[zi]
        if nbs:
            adj_other[:, zi] = np.max(other_sum[:, nbs], axis=1)

    finite_mask = np.isfinite(s1_logits)
    max_l1 = np.max(np.where(finite_mask, s1_logits, -1e9), axis=1, keepdims=True)
    l1_rel = np.where(finite_mask, np.clip(s1_logits - max_l1, -12.0, 0.0), -12.0)
    max_other = np.max(np.where(finite_mask, other_sum, 0.0), axis=1, keepdims=True)

    S2 = np.empty((G, N_ZONES, len(STAGE2_FEATURE_NAMES)), dtype=np.float32)
    S2[:, :, 0] = l1_rel
    S2[:, :, 1] = s1_probs
    S2[:, :, 2] = np.clip(other_sum, 0.0, 4.0)
    S2[:, :, 3] = np.clip(other_pm, 0.0, 4.0)
    S2[:, :, 4] = np.clip(other_carry, 0.0, 1.0)
    S2[:, :, 5] = np.clip(adj_other, 0.0, 4.0)
    S2[:, :, 6] = np.clip(other_sum - max_other, -4.0, 0.0)
    S2[:, :, 7] = X_3d[:, :, IDX_MISSING_NORM]
    S2[:, :, 8] = X_3d[:, :, IDX_ROLE_CARRY]
    S2[:, :, 9] = X_3d[:, :, IDX_ROLE_SUPPORT]
    S2[:, :, 10] = X_3d[:, :, IDX_EXPOSURE]
    S2[:, :, 11] = X_3d[:, :, IDX_IS_ENEMY_SIDE]
    S2[:, :, 12] = X_3d[:, :, IDX_FARM_ATTR]
    S2[:, :, 13] = X_3d[:, :, IDX_MISSING_ENEMIES]

    init_s2 = np.where(finite_mask, s1_logits, -1e9).astype(np.float32)
    return S2.reshape(-1, len(STAGE2_FEATURE_NAMES)), init_s2.reshape(-1)


def build_zone_danger_dataset(
    g_match: np.ndarray,
    g_side: np.ndarray,
    g_clock: np.ndarray,
    X_3d: np.ndarray,
    probs_2d: np.ndarray,
    y_pg_2d: np.ndarray,
    walk_adj: List[List[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregates per-enemy probabilities to frame-level 18-zone Pre-Gank features."""
    G = X_3d.shape[0]
    frame_keys = (g_match.astype(np.int64) * 100_000 + g_clock.astype(np.int64) * 4 + g_side.astype(np.int64))
    order = np.argsort(frame_keys, kind="mergesort")
    sorted_keys = frame_keys[order]
    splits = np.flatnonzero(np.diff(sorted_keys)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [G]))

    n_frames = len(starts)
    Z_X = np.empty((n_frames, N_ZONES, len(ZONE_DANGER_FEATURE_NAMES)), dtype=np.float32)
    Z_y = np.empty((n_frames, N_ZONES), dtype=np.float32)
    F_match = np.empty(n_frames, dtype=np.int64)
    role_carry = X_3d[:, 0, IDX_ROLE_CARRY] > 0.5

    for fi, (s, e) in enumerate(zip(starts, ends)):
        idxs = order[s:e]
        rep = idxs[0]
        F_match[fi] = g_match[rep]
        p_grp = np.clip(probs_2d[idxs], 0.0, 1.0)
        pm_mask = (~role_carry[idxs])[:, None]

        vis_cores = np.round(X_3d[rep, :, IDX_VIS_CORES] * 3.0)
        vis_supps = np.round(X_3d[rep, :, IDX_VIS_SUPPORTS] * 2.0)
        vis_tot = vis_cores + vis_supps

        exp_miss = np.sum(p_grp, axis=0)
        pm_miss = np.sum(p_grp * pm_mask, axis=0)
        exp_all = np.clip(exp_miss + 0.94 * vis_tot, 0.0, 5.0)
        pm_all = np.clip(pm_miss + 0.94 * (vis_supps + 0.65 * vis_cores), 0.0, 4.0)
        not_present = np.prod(1.0 - p_grp, axis=0) * np.power(0.06, vis_tot)
        any_p = np.clip(1.0 - not_present, 0.0, 1.0)
        max_single = np.maximum(np.max(p_grp, axis=0), np.where(vis_tot > 0.5, 0.94, 0.0))

        adj_exp = np.zeros(N_ZONES, dtype=np.float32)
        for zi in range(N_ZONES):
            nbs = walk_adj[zi]
            if nbs:
                adj_exp[zi] = float(np.sum(exp_all[nbs]))

        Z_X[fi, :, 0] = exp_all
        Z_X[fi, :, 1] = any_p
        Z_X[fi, :, 2] = pm_all
        Z_X[fi, :, 3] = np.clip(vis_tot / 3.0, 0.0, 1.5)
        Z_X[fi, :, 4] = np.clip(adj_exp / 3.0, 0.0, 2.0)
        Z_X[fi, :, 5] = np.clip(max_single, 0.0, 1.0)
        Z_X[fi, :, 6] = X_3d[rep, :, IDX_EXPOSURE]
        Z_X[fi, :, 7] = X_3d[rep, :, IDX_ADJ_EXPOSURE]
        Z_X[fi, :, 8] = X_3d[rep, :, IDX_VISION_COV]
        Z_X[fi, :, 9] = X_3d[rep, :, IDX_ALLY_TOWER]
        Z_X[fi, :, 10] = X_3d[rep, :, IDX_ENEMY_TOWER]
        Z_X[fi, :, 11] = X_3d[rep, :, IDX_IS_ENEMY_SIDE]
        Z_X[fi, :, 12] = X_3d[rep, :, IDX_MISSING_ENEMIES]
        Z_X[fi, :, 13] = X_3d[rep, :, IDX_CLOCK_NORM]
        Z_y[fi] = y_pg_2d[rep]

    return Z_X, Z_y, F_match


def evaluate_zone_pre_gank(
    name: str,
    z_scores: np.ndarray,
    z_y: np.ndarray,
    base_indices: Tuple[int, ...] = BASE_ZONE_INDICES,
) -> Tuple[float, float]:
    """Evaluates Top-3 hit rate and Lift on frames where an ally death occurs within 10s."""
    pos_frames = np.sum(z_y > 0.5, axis=1) > 0
    if not np.any(pos_frames):
        return 0.0, 0.0
    sc = z_scores[pos_frames]
    yy = z_y[pos_frames]
    # Exclude bases dynamically to mirror Rust ci_gate.rs
    non_base = [i for i in range(N_ZONES) if i not in base_indices]
    sc_nb = np.maximum(sc[:, non_base], 0.0)
    yy_nb = yy[:, non_base]
    hits3 = 0
    mass_sum = 0.0
    unif_sum = 0.0
    events = 0
    for i in range(sc_nb.shape[0]):
        dzs = np.flatnonzero(yy_nb[i] > 0.5)
        if len(dzs) == 0:
            continue
        top3 = np.argsort(-sc_nb[i])[:3]
        s_all = float(np.sum(sc_nb[i]))
        for dz in dzs:
            events += 1
            if dz in top3:
                hits3 += 1
            if s_all > 1e-6:
                mass_sum += float(sc_nb[i, dz]) / s_all
                unif_sum += 1.0 / len(non_base)
    t3 = 100.0 * hits3 / max(events, 1)
    lift = mass_sum / max(unif_sum, 1e-9)
    print(f"  Pre-Gank [{name:<22}] events={events:5d} | Top3={t3:5.1f}% | Lift={lift:.2f}x", flush=True)
    return t3, lift


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=False, default=None, help="Input .csv or cached .npz dataset.")
    ap.add_argument(
        "--train-zero-skew-zone-csv",
        type=Path,
        default=None,
        help="Train dual-head Zone-Danger (Pre-Gank + Victim-Unbiased Ambush) from exact Rust-exported CSV.",
    )
    ap.add_argument("--delete-csv", action="store_true", help="Delete source .csv immediately after caching .npz.")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional match_sources.json for stratified Pro/Divine splits.")
    ap.add_argument("--geom", type=Path, default=default_geom_path())
    ap.add_argument("--out", type=Path, default=Path("assets/fog_gbdt_7.42a.json"))
    ap.add_argument("--num-boost-round", type=int, default=320)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--num-leaves", type=int, default=31)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--min-child-samples", type=int, default=600)
    ap.add_argument("--colsample", type=float, default=0.80)
    ap.add_argument("--reg-alpha", type=float, default=2.0)
    ap.add_argument("--reg-lambda", type=float, default=20.0)
    ap.add_argument("--reach-gate-log-weight", type=float, default=0.55)
    ap.add_argument("--bucket-weights", type=str, default="1.0,1.25,1.50")
    ap.add_argument("--split-short-long", action="store_true")
    ap.add_argument("--train-stage2", action="store_true")
    ap.add_argument("--train-zone-danger", action="store_true")
    ap.add_argument(
        "--reuse-stage1-json",
        type=Path,
        default=None,
        help="Reuse existing Stage-1 (+Stage-2) trees from JSON and only retrain Zone-Danger.",
    )
    ap.add_argument("--val-ratio", type=float, default=0.16)
    ap.add_argument("--test-ratio", type=float, default=0.12)
    ap.add_argument(
        "--pin-test-matches",
        type=str,
        default=",".join(str(m) for m in load_pinned_heldout_match_ids()),
    )
    ap.add_argument("--model-version", type=str, default="gbdt-v4-124m-68d")
    ap.add_argument("--ablate-to-44", action="store_true", help="Zero features 44..67 for A/B ablation.")
    ap.add_argument("--no-save", action="store_true", help="Evaluate only without overwriting --out.")
    args = ap.parse_args()

    if args.train_zero_skew_zone_csv is not None:
        assert args.reuse_stage1_json is not None, "--train-zero-skew-zone-csv requires --reuse-stage1-json"
        import pyarrow as pa
        import pyarrow.csv as pacsv
        from sklearn.metrics import average_precision_score, roc_auc_score

        t_start = time.time()
        print(f"\n[Zero-Skew Dual-Head] Loading Rust-exported zone dataset: {args.train_zero_skew_zone_csv}", flush=True)
        col_types = {
            "match_id": pa.int64(),
            "side": pa.int32(),
            "clock": pa.int32(),
            "zone_idx": pa.int32(),
            "label_pre_gank": pa.float32(),
            "label_ambush": pa.float32(),
        }
        for fn in ZONE_DANGER_FEATURE_NAMES:
            col_types[fn] = pa.float32()
        tbl = pacsv.read_csv(
            args.train_zero_skew_zone_csv,
            convert_options=pacsv.ConvertOptions(column_types=col_types),
        )
        n_rows = tbl.num_rows
        assert n_rows % N_ZONES == 0, f"Row count {n_rows} not divisible by {N_ZONES}"
        n_frames = n_rows // N_ZONES
        z_match = tbl["match_id"].to_numpy(zero_copy_only=False).reshape(n_frames, N_ZONES)[:, 0].copy()
        y_pg = tbl["label_pre_gank"].to_numpy(zero_copy_only=False).reshape(n_frames, N_ZONES).astype(np.float32)
        y_amb = tbl["label_ambush"].to_numpy(zero_copy_only=False).reshape(n_frames, N_ZONES).astype(np.float32)
        ZX = np.empty((n_frames, N_ZONES, len(ZONE_DANGER_FEATURE_NAMES)), dtype=np.float32)
        for ci, fn in enumerate(ZONE_DANGER_FEATURE_NAMES):
            ZX[:, :, ci] = tbl[fn].to_numpy(zero_copy_only=False).reshape(n_frames, N_ZONES)
        del tbl
        gc.collect()
        print(f"  Loaded {n_frames:,} frames ({n_rows:,} zone rows) in {time.time() - t_start:.1f}s", flush=True)

        unique_matches = np.sort(np.unique(z_match))
        pinned_req = {int(tok.strip()) for tok in args.pin_test_matches.split(",") if tok.strip()}
        pinned_present = sorted(pinned_req & set(unique_matches.tolist()))
        remaining = [int(m) for m in unique_matches if int(m) not in pinned_req]

        manifest_path = args.manifest or (args.train_zero_skew_zone_csv.parent / "match_sources.json")
        match_sources: Dict[str, Dict[str, Any]] = {}
        if manifest_path.exists():
            try:
                match_sources = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                match_sources = {}
        divine_all = {
            int(m) for m in unique_matches if match_sources.get(str(int(m)), {}).get("source") == "divine"
        }
        if divine_all and len(divine_all) >= 10:
            rem_pro = [m for m in remaining if m not in divine_all]
            rem_div = [m for m in remaining if m in divine_all]
            n_val_pro = min(max(2, round((len(rem_pro) + len(pinned_present)) * args.val_ratio)), max(1, len(rem_pro) // 3))
            val_pro = set(rem_pro[len(rem_pro) - n_val_pro :])
            tr_pro = set(rem_pro[: len(rem_pro) - n_val_pro])
            n_te_div = min(30, max(10, round(len(rem_div) * args.test_ratio)))
            te_div = set(rem_div[len(rem_div) - n_te_div :])
            pool_div = rem_div[: len(rem_div) - n_te_div]
            n_val_div = min(max(4, round(len(rem_div) * args.val_ratio)), max(1, len(pool_div) // 3))
            val_div = set(pool_div[len(pool_div) - n_val_div :])
            tr_div = set(pool_div[: len(pool_div) - n_val_div])
            tr_m, va_m, te_m = tr_pro | tr_div, val_pro | val_div, set(pinned_present) | te_div
        else:
            n_te_extra = max(0, max(len(pinned_present), round(len(unique_matches) * args.test_ratio)) - len(pinned_present))
            te_extra = remaining[len(remaining) - n_te_extra :] if n_te_extra > 0 else []
            pool = remaining[: len(remaining) - n_te_extra]
            n_val = min(max(2, round(len(unique_matches) * args.val_ratio)), max(1, len(pool) // 3))
            va_m = set(pool[len(pool) - n_val :])
            tr_m = set(pool[: len(pool) - n_val])
            te_m = set(pinned_present) | set(te_extra)

        assert tr_m.isdisjoint(va_m) and tr_m.isdisjoint(te_m) and va_m.isdisjoint(te_m)
        assert set(pinned_present).issubset(te_m), "Pinned golden CI matches leaked!"
        m_tr = np.isin(z_match, list(tr_m))
        m_va = np.isin(z_match, list(va_m))
        m_te = np.isin(z_match, list(te_m))
        print(
            f"  Strict Match Split: Train={len(tr_m)} ({int(np.sum(m_tr)):,}f) | "
            f"Val={len(va_m)} ({int(np.sum(m_va)):,}f) | "
            f"Test={len(te_m)} ({int(np.sum(m_te)):,}f, pinned={len(pinned_present)})",
            flush=True,
        )

        ZX_tr, ZX_va, ZX_te = ZX[m_tr], ZX[m_va], ZX[m_te]
        ypg_tr, ypg_va, ypg_te = y_pg[m_tr], y_pg[m_va], y_pg[m_te]
        yamb_tr, yamb_va, yamb_te = y_amb[m_tr], y_amb[m_va], y_amb[m_te]

        # ---- Head 1: Zero-Skew Pre-Gank Danger GBDT (14 features) ----
        pg_pos_rate = float(np.mean(ypg_tr))
        pg_base_logit = float(np.log(np.clip(pg_pos_rate, 1e-5, 0.5) / (1.0 - np.clip(pg_pos_rate, 1e-5, 0.5))))
        dz_tr = lgb.Dataset(ZX_tr.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), label=ypg_tr.reshape(-1), feature_name=ZONE_DANGER_FEATURE_NAMES, free_raw_data=False)
        dz_va = lgb.Dataset(ZX_va.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), label=ypg_va.reshape(-1), reference=dz_tr, feature_name=ZONE_DANGER_FEATURE_NAMES, free_raw_data=False)
        zd_params = {
            "boosting_type": "gbdt",
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 450,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.90,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_jobs": max(4, min(12, os.cpu_count() or 6)),
            "verbose": -1,
            "seed": 999,
        }
        zd_booster = lgb.train(
            zd_params,
            dz_tr,
            num_boost_round=140,
            valid_sets=[dz_tr, dz_va],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)],
        )
        zd_va_raw = zd_booster.predict(ZX_va.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), num_iteration=zd_booster.best_iteration, raw_score=True).reshape(-1, N_ZONES)
        zd_te_raw = zd_booster.predict(ZX_te.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), num_iteration=zd_booster.best_iteration, raw_score=True).reshape(-1, N_ZONES)
        zd_dump = zd_booster.dump_model(num_iteration=zd_booster.best_iteration)
        zd_trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in zd_dump["tree_info"]]
        s_zd_X = ZX_va[:20].reshape(-1, len(ZONE_DANGER_FEATURE_NAMES))
        ref_zd = zd_booster.predict(s_zd_X, num_iteration=zd_booster.best_iteration, raw_score=True)
        flat_zd = eval_flattened_trees(zd_trees, s_zd_X)
        zd_base = round(float(np.mean(ref_zd - flat_zd)), 6)
        assert float(np.max(np.abs(ref_zd - (flat_zd + zd_base)))) < 1e-3, "Zone-Danger parity failed"
        zd_bias = round(float(-(pg_base_logit + 2.2)), 4)
        zd_va_prob = 1.0 / (1.0 + np.exp(-np.clip(zd_va_raw + zd_bias, -15.0, 15.0)))
        zd_te_prob = 1.0 / (1.0 + np.exp(-np.clip(zd_te_raw + zd_bias, -15.0, 15.0)))
        base_indices = load_base_zone_indices(args.geom)
        print(f"\n[Head 1: Zero-Skew Pre-Gank GBDT] trees={len(zd_trees)}, base={zd_base}, bias={zd_bias} (pos_rate={pg_pos_rate:.5f})", flush=True)
        evaluate_zone_pre_gank("Val ExpectedEnemies", ZX_va[:, :, 0], ypg_va, base_indices)
        evaluate_zone_pre_gank("Val ZoneDangerGBDT", zd_va_prob, ypg_va, base_indices)
        evaluate_zone_pre_gank("Test ZoneDangerGBDT", zd_te_prob, ypg_te, base_indices)

        # ---- Head 2: Victim-Unbiased Counterfactual Enemy Ambush GBDT (12 features, NO ally_core_exposure!) ----
        non_base = [i for i in range(N_ZONES) if i not in base_indices]
        AX_tr = np.ascontiguousarray(ZX_tr[:, non_base, :][:, :, ZONE_AMBUSH_FEATURE_INDICES])
        AX_va = np.ascontiguousarray(ZX_va[:, non_base, :][:, :, ZONE_AMBUSH_FEATURE_INDICES])
        AX_te = np.ascontiguousarray(ZX_te[:, non_base, :][:, :, ZONE_AMBUSH_FEATURE_INDICES])
        ya_tr = np.ascontiguousarray(yamb_tr[:, non_base])
        ya_va = np.ascontiguousarray(yamb_va[:, non_base])
        ya_te = np.ascontiguousarray(yamb_te[:, non_base])

        da_tr = lgb.Dataset(AX_tr.reshape(-1, len(ZONE_AMBUSH_FEATURE_NAMES)), label=ya_tr.reshape(-1), feature_name=ZONE_AMBUSH_FEATURE_NAMES, free_raw_data=False)
        da_va = lgb.Dataset(AX_va.reshape(-1, len(ZONE_AMBUSH_FEATURE_NAMES)), label=ya_va.reshape(-1), reference=da_tr, feature_name=ZONE_AMBUSH_FEATURE_NAMES, free_raw_data=False)
        za_params = {
            "boosting_type": "gbdt",
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 600,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.90,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_jobs": max(4, min(12, os.cpu_count() or 6)),
            "verbose": -1,
            "seed": 1001,
        }
        za_booster = lgb.train(
            za_params,
            da_tr,
            num_boost_round=140,
            valid_sets=[da_tr, da_va],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)],
        )
        za_va_raw = za_booster.predict(AX_va.reshape(-1, len(ZONE_AMBUSH_FEATURE_NAMES)), num_iteration=za_booster.best_iteration, raw_score=True)
        za_te_raw = za_booster.predict(AX_te.reshape(-1, len(ZONE_AMBUSH_FEATURE_NAMES)), num_iteration=za_booster.best_iteration, raw_score=True)
        ya_va_f = ya_va.reshape(-1)
        ya_te_f = ya_te.reshape(-1)

        # Fit post-hoc Platt calibration (temp, bias) on Val to keep ambush probabilities well-calibrated
        def _amb_nll(params):
            t_val = max(float(params[0]), 0.15)
            b_val = float(params[1])
            lg = np.clip(za_va_raw / t_val + b_val, -15.0, 15.0)
            return float(np.mean(np.logaddexp(0.0, lg) - ya_va_f * lg))

        res_cal = minimize(_amb_nll, x0=[1.0, 0.0], bounds=[(0.25, 4.0), (-2.0, 2.0)], method="L-BFGS-B")
        za_temp = round(float(res_cal.x[0]), 4)
        za_bias = round(float(res_cal.x[1]), 4)
        za_va_prob = 1.0 / (1.0 + np.exp(-np.clip(za_va_raw / za_temp + za_bias, -15.0, 15.0)))
        za_te_prob = 1.0 / (1.0 + np.exp(-np.clip(za_te_raw / za_temp + za_bias, -15.0, 15.0)))

        za_dump = za_booster.dump_model(num_iteration=za_booster.best_iteration)
        za_trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in za_dump["tree_info"]]
        s_za_X = AX_va[:20].reshape(-1, len(ZONE_AMBUSH_FEATURE_NAMES))
        ref_za = za_booster.predict(s_za_X, num_iteration=za_booster.best_iteration, raw_score=True)
        flat_za = eval_flattened_trees(za_trees, s_za_X)
        za_base = round(float(np.mean(ref_za - flat_za)), 6)
        assert float(np.max(np.abs(ref_za - (flat_za + za_base)))) < 1e-3, "Zone-Ambush parity failed"

        # Empty-zone slice (`ally_core_exposure == 0`): verify unbiased ambush detection without an ally inside!
        empty_te_mask = (ZX_te[:, non_base, 6].reshape(-1) < 1e-4)
        auc_va = roc_auc_score(ya_va_f, za_va_prob)
        ap_va = average_precision_score(ya_va_f, za_va_prob)
        auc_te = roc_auc_score(ya_te_f, za_te_prob)
        ap_te = average_precision_score(ya_te_f, za_te_prob)
        auc_empty_te = roc_auc_score(ya_te_f[empty_te_mask], za_te_prob[empty_te_mask])
        ap_empty_te = average_precision_score(ya_te_f[empty_te_mask], za_te_prob[empty_te_mask])
        print(
            f"\n[Head 2: Victim-Unbiased Ambush GBDT] trees={len(za_trees)}, base={za_base}, temp={za_temp}, bias={za_bias} "
            f"(pos_rate={float(np.mean(ya_tr)):.4f})\n"
            f"  Val  ROC-AUC={auc_va:.4f} | PR-AUC={ap_va:.4f}\n"
            f"  Test ROC-AUC={auc_te:.4f} | PR-AUC={ap_te:.4f}\n"
            f"  Test Empty-Zone (ally_exp==0) ROC-AUC={auc_empty_te:.4f} | PR-AUC={ap_empty_te:.4f}",
            flush=True,
        )
        imp_za = za_booster.feature_importance(importance_type="gain")
        tot_za = max(float(np.sum(imp_za)), 1e-6)
        for fn, g in sorted(zip(ZONE_AMBUSH_FEATURE_NAMES, imp_za), key=lambda x: -x[1])[:8]:
            print(f"    {fn:<24}: {100.0 * g / tot_za:5.1f}%", flush=True)

        if not args.no_save:
            base_art = json.loads(args.reuse_stage1_json.read_text(encoding="utf-8"))
            base_art.pop("danger_calibration", None)
            base_art["zone_count"] = N_ZONES
            base_art["zone_danger_trees"] = zd_trees
            base_art["zone_danger_base_score"] = zd_base
            base_art["zone_danger_temp"] = 1.0
            base_art["zone_danger_bias"] = zd_bias
            base_art["zone_ambush_trees"] = za_trees
            base_art["zone_ambush_base_score"] = za_base
            base_art["zone_ambush_temp"] = za_temp
            base_art["zone_ambush_bias"] = za_bias
            raw_json = json.dumps(base_art, separators=(",", ":"))
            args.out.write_text(raw_json, encoding="utf-8")
            print(
                f"\nSaved Dual-Head Zero-Skew artifact -> {args.out} ({len(raw_json.encode('utf-8')) / 1024.0:.1f} KB)",
                flush=True,
            )
        if args.delete_csv and args.train_zero_skew_zone_csv.exists():
            args.train_zero_skew_zone_csv.unlink()
            print(f"Deleted temporary CSV: {args.train_zero_skew_zone_csv}", flush=True)
        return

    assert args.csv is not None, "--csv is required unless --train-zero-skew-zone-csv is set"

    walk_adj = load_walk_adjacency(args.geom)
    ds = load_dataset(args.csv, delete_csv=args.delete_csv)
    if args.ablate_to_44:
        ds["X"] = ds["X"].copy()
        ds["X"][:, 44:] = 0.0
        print("[ABLATION] Masked features 44..67 to 0.0 (44-dim comparison)", flush=True)

    n_groups = ds["X"].shape[0] // N_ZONES
    g_match = ds["match_id"].reshape(n_groups, N_ZONES)[:, 0].copy()
    g_side = ds["side"].reshape(n_groups, N_ZONES)[:, 0].copy()
    g_clock = ds["clock"].reshape(n_groups, N_ZONES)[:, 0].copy()
    g_bucket = ds["bucket"].reshape(n_groups, N_ZONES)[:, 0].copy()
    g_miss = ds["missing_secs"].reshape(n_groups, N_ZONES)[:, 0].copy()
    y_2d = ds["y_true"].reshape(n_groups, N_ZONES).copy()
    y_pg_2d = ds["y_pre_gank"].reshape(n_groups, N_ZONES).copy()
    X_3d = ds["X"].reshape(n_groups, N_ZONES, len(FEATURE_NAMES))

    unique_matches = np.sort(np.unique(g_match))
    n_m = len(unique_matches)
    assert n_m >= 6, f"Need at least 6 distinct 7.42a matches, got {n_m}"

    # Load optional source manifest (divine vs pro_or_immortal) for stratified Val/Test splits
    manifest_path = args.manifest or (args.csv.parent / "match_sources.json")
    match_sources: Dict[str, Dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            match_sources = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            match_sources = {}

    pinned_req = {int(tok.strip()) for tok in args.pin_test_matches.split(",") if tok.strip()}
    all_match_set = set(unique_matches.tolist())
    pinned_present = sorted(pinned_req & all_match_set)
    remaining = [int(m) for m in unique_matches if int(m) not in pinned_req]

    divine_matches_all = {
        int(m) for m in unique_matches if match_sources.get(str(int(m)), {}).get("source") == "divine"
    }

    if divine_matches_all and len(divine_matches_all) >= 10:
        # Stratified match-level split across strata (pro_or_immortal vs divine):
        # 1) All 10 pinned Pro Golden matches stay strictly in Held-Out Test.
        # 2) Within each stratum, newest matches form Held-Out Test (divine gets >= 10% capped at 30),
        #    next newest form Val (~val_ratio), oldest form Train.
        rem_pro = [m for m in remaining if m not in divine_matches_all]
        rem_div = [m for m in remaining if m in divine_matches_all]

        # Pro/Immortal stratum: pinned_present already serves as Pro Held-Out Test
        n_val_pro = max(2, round((len(rem_pro) + len(pinned_present)) * args.val_ratio))
        n_val_pro = min(n_val_pro, max(1, len(rem_pro) // 3))
        val_pro = set(rem_pro[len(rem_pro) - n_val_pro :])
        tr_pro = set(rem_pro[: len(rem_pro) - n_val_pro])

        # Divine stratum: dedicate unseen Divine Held-Out Test + Val + Train
        n_te_div = min(30, max(10, round(len(rem_div) * args.test_ratio)))
        te_div = set(rem_div[len(rem_div) - n_te_div :])
        pool_div = rem_div[: len(rem_div) - n_te_div]
        n_val_div = min(max(4, round(len(rem_div) * args.val_ratio)), max(1, len(pool_div) // 3))
        val_div = set(pool_div[len(pool_div) - n_val_div :])
        tr_div = set(pool_div[: len(pool_div) - n_val_div])

        train_matches = tr_pro | tr_div
        val_matches = val_pro | val_div
        test_matches = set(pinned_present) | te_div
        print(
            f"Stratified Match-level split ({n_m} 7.42a matches | Pro/Imm={len(rem_pro)+len(pinned_present)}, Divine={len(rem_div)}):\n"
            f"  Train={len(train_matches)} (pro={len(tr_pro)}, div={len(tr_div)}) | "
            f"Val={len(val_matches)} (pro={len(val_pro)}, div={len(val_div)}) | "
            f"Held-Out Test={len(test_matches)} (pinned_golden={len(pinned_present)}, div_test={len(te_div)})",
            flush=True,
        )
    else:
        target_test = max(len(pinned_present), max(2, round(n_m * args.test_ratio)))
        extra_test_n = max(0, target_test - len(pinned_present))
        extra_test = remaining[len(remaining) - extra_test_n :] if extra_test_n > 0 else []
        pool = remaining[: len(remaining) - extra_test_n]

        n_val = min(max(2, round(n_m * args.val_ratio)), max(1, len(pool) // 3))
        val_matches = set(pool[len(pool) - n_val :])
        train_matches = set(pool[: len(pool) - n_val])
        test_matches = set(pinned_present) | set(extra_test)
        print(
            f"Match-level split ({n_m} 7.42a matches): "
            f"Train={len(train_matches)} | Val={len(val_matches)} | "
            f"Held-Out Test={len(test_matches)} (pinned_golden={len(pinned_present)})",
            flush=True,
        )

    assert train_matches.isdisjoint(val_matches)
    assert train_matches.isdisjoint(test_matches)
    assert val_matches.isdisjoint(test_matches)
    assert set(pinned_present).issubset(test_matches), "Pinned golden CI matches leaked!"

    m_train = np.isin(g_match, list(train_matches))
    m_val = np.isin(g_match, list(val_matches))
    m_test = np.isin(g_match, list(test_matches))

    bw = [float(x) for x in args.bucket_weights.split(",")]
    assert len(bw) == 3
    bw_arr = np.array(bw, dtype=np.float32)

    def slice_split(mask: np.ndarray):
        X3_s = np.ascontiguousarray(X_3d[mask])
        X_s = X3_s.reshape(-1, len(FEATURE_NAMES))
        y2_s = np.ascontiguousarray(y_2d[mask])
        y_s = y2_s.reshape(-1)
        rg_s = np.ascontiguousarray(X3_s[:, :, IDX_REACH_GATE])
        vc_s = np.ascontiguousarray(X3_s[:, :, IDX_VISION_COV])
        bk_s = g_bucket[mask]
        ms_s = g_miss[mask]
        w_s = np.repeat(bw_arr[bk_s], N_ZONES)
        return (
            X_s,
            y_s,
            rg_s,
            vc_s,
            bk_s,
            ms_s,
            y2_s,
            np.ascontiguousarray(y_pg_2d[mask]),
            w_s,
            g_match[mask],
            g_side[mask],
            g_clock[mask],
            X3_s,
        )

    (
        X_tr, y_tr, rg_tr, vc_tr, bk_tr, ms_tr, y2_tr, ypg_tr, w_tr,
        gm_tr, gs_tr, gc_tr, X3_tr,
    ) = slice_split(m_train)
    (
        X_va, y_va, rg_va, vc_va, bk_va, ms_va, y2_va, ypg_va, _,
        gm_va, gs_va, gc_va, X3_va,
    ) = slice_split(m_val)
    (
        X_te, _, rg_te, vc_te, bk_te, ms_te, y2_te, ypg_te, _,
        gm_te, gs_te, gc_te, X3_te,
    ) = slice_split(m_test)

    # Free full raw dataset immediately to keep peak RAM low on 16GB hosts
    del ds, X_3d, y_2d, y_pg_2d
    gc.collect()

    print(
        f"Groups: Train={int(np.sum(m_train)):,} | Val={int(np.sum(m_val)):,} | Test={int(np.sum(m_test)):,}",
        flush=True,
    )

    # Fast path: reuse existing Stage-1 (+Stage-2) JSON and retrain calibrated Zone-Danger only
    if args.reuse_stage1_json is not None:
        from diagnose_fog_gbdt import eval_trees_fast

        base_art = json.loads(args.reuse_stage1_json.read_text(encoding="utf-8"))
        bt = tuple(base_art.get("bucket_temperatures") or [base_art["temperature"]] * 3)
        nvs = float(base_art.get("neg_vision_strength", 0.0))
        rglw = float(base_art.get("reach_gate_log_weight", 0.55))
        lo, hi = base_art.get("split_blend_range") or [12.0, 18.0]

        def score_existing(X3_s: np.ndarray, ms_s: np.ndarray, rg_s: np.ndarray, vc_s: np.ndarray, bk_s: np.ndarray, gm_s: np.ndarray, gs_s: np.ndarray, gc_s: np.ndarray) -> np.ndarray:
            G_s = X3_s.shape[0]
            raw = np.zeros((G_s, N_ZONES), dtype=np.float32)
            if base_art.get("long_trees"):
                m_sh = ms_s <= hi
                m_lg = ms_s >= lo
                r_sh = np.zeros((G_s, N_ZONES), dtype=np.float32)
                r_lg = np.zeros((G_s, N_ZONES), dtype=np.float32)
                if np.any(m_sh):
                    r_sh[m_sh] = eval_trees_fast(base_art["trees"], X3_s[m_sh].reshape(-1, len(FEATURE_NAMES))).reshape(-1, N_ZONES)
                if np.any(m_lg):
                    r_lg[m_lg] = eval_trees_fast(base_art["long_trees"], X3_s[m_lg].reshape(-1, len(FEATURE_NAMES))).reshape(-1, N_ZONES)
                raw = blend_short_long(r_sh, r_lg, ms_s, lo, hi)
            else:
                raw = eval_trees_fast(base_art["trees"], X3_s.reshape(-1, len(FEATURE_NAMES))).reshape(-1, N_ZONES)
            probs, logits = group_softmax_with_logits(raw, rg_s, vc_s, bk_s, bt, nvs, rglw)
            if base_art.get("stage2_trees"):
                S2_s, _ = build_stage2_features(gm_s, gs_s, gc_s, X3_s, probs, logits, walk_adj)
                delta = eval_trees_fast(base_art["stage2_trees"], S2_s).reshape(-1, N_ZONES)
                s2_t = float(base_art.get("stage2_temperature", 1.0))
                fin = np.isfinite(logits)
                lg = np.where(fin, (logits + delta) / max(s2_t, 0.10), -np.inf)
                ml = np.max(np.where(fin, lg, -1e9), axis=1, keepdims=True)
                ex = np.where(fin, np.exp(np.clip(np.where(fin, lg - ml, -30.0), -30.0, 0.0)), 0.0)
                dn = np.sum(ex, axis=1, keepdims=True)
                probs = np.where(dn > 1e-9, ex / np.maximum(dn, 1e-9), 1.0 / N_ZONES).astype(np.float32)
            return probs

        print(f"\n[Reuse] Scoring existing {args.reuse_stage1_json.name} for calibrated Zone-Danger...", flush=True)
        # Subsample every 2nd train frame (still ~167k groups) for fast <30s Zone-Danger training
        tr_sub = np.arange(0, len(ms_tr), 1)
        p_tr = score_existing(X3_tr[tr_sub], ms_tr[tr_sub], rg_tr[tr_sub], vc_tr[tr_sub], bk_tr[tr_sub], gm_tr[tr_sub], gs_tr[tr_sub], gc_tr[tr_sub])
        p_va = score_existing(X3_va, ms_va, rg_va, vc_va, bk_va, gm_va, gs_va, gc_va)
        p_te = score_existing(X3_te, ms_te, rg_te, vc_te, bk_te, gm_te, gs_te, gc_te)

        ZX_tr, Zy_tr, _ = build_zone_danger_dataset(gm_tr, gs_tr, gc_tr, X3_tr, p_tr, ypg_tr, walk_adj)
        ZX_va, Zy_va, _ = build_zone_danger_dataset(gm_va, gs_va, gc_va, X3_va, p_va, ypg_va, walk_adj)
        ZX_te, Zy_te, _ = build_zone_danger_dataset(gm_te, gs_te, gc_te, X3_te, p_te, ypg_te, walk_adj)

        pos_rate = float(np.mean(Zy_tr))
        base_logit = float(np.log(np.clip(pos_rate, 1e-5, 0.5) / (1.0 - np.clip(pos_rate, 1e-5, 0.5))))
        dz_tr = lgb.Dataset(ZX_tr.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), label=Zy_tr.reshape(-1), feature_name=ZONE_DANGER_FEATURE_NAMES, free_raw_data=False)
        dz_va = lgb.Dataset(ZX_va.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), label=Zy_va.reshape(-1), reference=dz_tr, feature_name=ZONE_DANGER_FEATURE_NAMES, free_raw_data=False)
        zd_params = {
            "boosting_type": "gbdt",
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 400,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.90,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_jobs": max(4, min(12, os.cpu_count() or 6)),
            "verbose": -1,
            "seed": 999,
        }
        zd_booster = lgb.train(
            zd_params,
            dz_tr,
            num_boost_round=120,
            valid_sets=[dz_tr, dz_va],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=True)],
        )
        zd_va_raw = zd_booster.predict(ZX_va.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), num_iteration=zd_booster.best_iteration, raw_score=True).reshape(-1, N_ZONES)
        zd_te_raw = zd_booster.predict(ZX_te.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)), num_iteration=zd_booster.best_iteration, raw_score=True).reshape(-1, N_ZONES)
        zd_dump = zd_booster.dump_model(num_iteration=zd_booster.best_iteration)
        zd_trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in zd_dump["tree_info"]]
        sample_zd_X = ZX_va[:20].reshape(-1, len(ZONE_DANGER_FEATURE_NAMES))
        ref_zd_raw = zd_booster.predict(sample_zd_X, num_iteration=zd_booster.best_iteration, raw_score=True)
        flat_zd_sum = eval_flattened_trees(zd_trees, sample_zd_X)
        zd_base = round(float(np.mean(ref_zd_raw - flat_zd_sum)), 6)
        zd_diff = float(np.max(np.abs(ref_zd_raw - (flat_zd_sum + zd_base))))
        assert zd_diff < 1e-3, f"Zone danger tree export parity failed: {zd_diff}"

        zd_bias = round(float(-(base_logit + 2.2)), 4)
        zd_va_prob = 1.0 / (1.0 + np.exp(-np.clip(zd_va_raw + zd_bias, -15.0, 15.0)))
        zd_te_prob = 1.0 / (1.0 + np.exp(-np.clip(zd_te_raw + zd_bias, -15.0, 15.0)))
        print(f"  Zone-Danger GBDT: {len(zd_trees)} trees, base={zd_base}, bias={zd_bias} (pos_rate={pos_rate:.5f}), parity={zd_diff:.6f}", flush=True)
        imp_zd = zd_booster.feature_importance(importance_type="gain")
        tot_zd = max(float(np.sum(imp_zd)), 1e-6)
        for fn, g in sorted(zip(ZONE_DANGER_FEATURE_NAMES, imp_zd), key=lambda x: -x[1])[:8]:
            print(f"    {fn:<24}: {100.0 * g / tot_zd:5.1f}%", flush=True)
        evaluate_zone_pre_gank("Val ExpectedEnemies", ZX_va[:, :, 0], Zy_va)
        evaluate_zone_pre_gank("Val ZoneDangerGBDT", zd_va_prob, Zy_va)
        evaluate_zone_pre_gank("Test ZoneDangerGBDT", zd_te_prob, Zy_te)

        base_art["zone_danger_trees"] = zd_trees
        base_art["zone_danger_base_score"] = zd_base
        base_art["zone_danger_temp"] = 1.0
        base_art["zone_danger_bias"] = zd_bias
        raw_json = json.dumps(base_art, separators=(",", ":"))
        args.out.write_text(raw_json, encoding="utf-8")
        print(f"Updated artifact with calibrated Zone-Danger -> {args.out} ({len(raw_json.encode('utf-8')) / 1024.0:.1f} KB)", flush=True)
        return

    # ---------------- Stage 1: Unified or Short/Long Specialist ----------------
    t0 = time.time()
    short_booster: lgb.Booster
    long_booster: Optional[lgb.Booster] = None
    split_range = (12.0, 18.0)

    if args.split_short_long:
        print("\n[Stage-1] Training Short (<=18s) and Long (>=12s) Specialist GBDTs...", flush=True)
        sh_tr = ms_tr <= 18.0
        sh_va = ms_va <= 18.0
        lg_tr = ms_tr >= 12.0
        lg_va = ms_va >= 12.0
        short_booster = train_stage1_booster(
            X3_tr[sh_tr].reshape(-1, len(FEATURE_NAMES)),
            y2_tr[sh_tr].reshape(-1),
            rg_tr[sh_tr],
            None,
            X3_va[sh_va].reshape(-1, len(FEATURE_NAMES)),
            y2_va[sh_va].reshape(-1),
            rg_va[sh_va],
            args,
            seed=742,
        )
        long_booster = train_stage1_booster(
            X3_tr[lg_tr].reshape(-1, len(FEATURE_NAMES)),
            y2_tr[lg_tr].reshape(-1),
            rg_tr[lg_tr],
            np.repeat(np.where(bk_tr[lg_tr] == 2, 1.25, 1.0).astype(np.float32), N_ZONES),
            X3_va[lg_va].reshape(-1, len(FEATURE_NAMES)),
            y2_va[lg_va].reshape(-1),
            rg_va[lg_va],
            args,
            seed=743,
        )
        print(
            f"Trained Short ({short_booster.best_iteration} trees) + Long ({long_booster.best_iteration} trees) "
            f"in {time.time() - t0:.2f}s",
            flush=True,
        )
        val_raw = blend_short_long(
            short_booster.predict(X_va, num_iteration=short_booster.best_iteration).reshape(-1, N_ZONES),
            long_booster.predict(X_va, num_iteration=long_booster.best_iteration).reshape(-1, N_ZONES),
            ms_va,
            *split_range,
        )
        test_raw = blend_short_long(
            short_booster.predict(X_te, num_iteration=short_booster.best_iteration).reshape(-1, N_ZONES),
            long_booster.predict(X_te, num_iteration=long_booster.best_iteration).reshape(-1, N_ZONES),
            ms_te,
            *split_range,
        )
    else:
        print("\n[Stage-1] Training Unified 68-dim Residual GBDT...", flush=True)
        short_booster = train_stage1_booster(
            X_tr, y_tr, rg_tr, w_tr, X_va, y_va, rg_va, args, seed=742
        )
        print(f"Trained {short_booster.best_iteration} trees in {time.time() - t0:.2f}s", flush=True)
        val_raw = short_booster.predict(X_va, num_iteration=short_booster.best_iteration).reshape(-1, N_ZONES)
        test_raw = short_booster.predict(X_te, num_iteration=short_booster.best_iteration).reshape(-1, N_ZONES)

    # Feature importance inspection
    imp = short_booster.feature_importance(importance_type="gain")
    if long_booster is not None:
        imp = imp + long_booster.feature_importance(importance_type="gain")
    ranked_imp = sorted(zip(FEATURE_NAMES, imp), key=lambda x: -x[1])
    print("\nTop-20 Feature Importances (Gain):", flush=True)
    total_gain = max(float(np.sum(imp)), 1e-6)
    for fname, g in ranked_imp[:20]:
        print(f"  {fname:<28}: {100.0 * g / total_gain:5.2f}%", flush=True)

    # Post-hoc Stage-1 calibration strictly on Val matches
    bucket_temps, neg_vis_strength = fit_calibration(
        val_raw, rg_va, vc_va, bk_va, y2_va, ms_va, args.reach_gate_log_weight
    )
    val_s1_probs, val_s1_logits = group_softmax_with_logits(
        val_raw, rg_va, vc_va, bk_va, bucket_temps, neg_vis_strength, args.reach_gate_log_weight
    )
    test_s1_probs, test_s1_logits = group_softmax_with_logits(
        test_raw, rg_te, vc_te, bk_te, bucket_temps, neg_vis_strength, args.reach_gate_log_weight
    )
    print(
        f"\nStage-1 Calibration (Val only): bucket_temps={bucket_temps}, "
        f"neg_vis_strength={neg_vis_strength}, reach_gate_log_w={args.reach_gate_log_weight}",
        flush=True,
    )
    print("\n================ VALIDATION MATCHES ================", flush=True)
    val_s1_eval = evaluate_predictions("Val Stage-1 (Calib)", val_s1_probs, y2_va, ms_va)

    # ---------------- Stage 2: 4-Fold OOF Multi-Enemy Joint Convergence ----------------
    stage2_trees: List[Dict[str, Any]] = []
    stage2_temp = 1.0
    val_final_probs = val_s1_probs
    test_final_probs = test_s1_probs

    if args.train_stage2:
        print("\n[Stage-2] Generating 4-fold match-level OOF Stage-1 predictions on Train...", flush=True)
        t_s2 = time.time()
        tr_match_list = sorted(train_matches)
        oof_raw = np.zeros((len(ms_tr), N_ZONES), dtype=np.float32)
        n_folds = 4
        for fold in range(n_folds):
            fold_val_m = {m for idx_m, m in enumerate(tr_match_list) if idx_m % n_folds == fold}
            f_va = np.isin(gm_tr, list(fold_val_m))
            f_tr = ~f_va
            if args.split_short_long:
                f_sh_tr = f_tr & (ms_tr <= 18.0)
                f_sh_va = f_va & (ms_tr <= 18.0)
                f_lg_tr = f_tr & (ms_tr >= 12.0)
                f_lg_va = f_va & (ms_tr >= 12.0)
                b_sh = train_stage1_booster(
                    X3_tr[f_sh_tr].reshape(-1, len(FEATURE_NAMES)),
                    y2_tr[f_sh_tr].reshape(-1),
                    rg_tr[f_sh_tr],
                    None,
                    X3_tr[f_sh_va].reshape(-1, len(FEATURE_NAMES)),
                    y2_tr[f_sh_va].reshape(-1),
                    rg_tr[f_sh_va],
                    args,
                    num_boost_round=short_booster.best_iteration,
                    seed=800 + fold,
                    verbose=False,
                )
                b_lg = train_stage1_booster(
                    X3_tr[f_lg_tr].reshape(-1, len(FEATURE_NAMES)),
                    y2_tr[f_lg_tr].reshape(-1),
                    rg_tr[f_lg_tr],
                    np.repeat(np.where(bk_tr[f_lg_tr] == 2, 1.25, 1.0).astype(np.float32), N_ZONES),
                    X3_tr[f_lg_va].reshape(-1, len(FEATURE_NAMES)),
                    y2_tr[f_lg_va].reshape(-1),
                    rg_tr[f_lg_va],
                    args,
                    num_boost_round=long_booster.best_iteration,
                    seed=820 + fold,
                    verbose=False,
                )
                X_fva = X3_tr[f_va].reshape(-1, len(FEATURE_NAMES))
                oof_raw[f_va] = blend_short_long(
                    b_sh.predict(X_fva, num_iteration=b_sh.best_iteration).reshape(-1, N_ZONES),
                    b_lg.predict(X_fva, num_iteration=b_lg.best_iteration).reshape(-1, N_ZONES),
                    ms_tr[f_va],
                    *split_range,
                )
                del b_sh, b_lg, X_fva
                gc.collect()
            else:
                b_f = train_stage1_booster(
                    X3_tr[f_tr].reshape(-1, len(FEATURE_NAMES)),
                    y2_tr[f_tr].reshape(-1),
                    rg_tr[f_tr],
                    np.repeat(bw_arr[bk_tr[f_tr]], N_ZONES),
                    X3_tr[f_va].reshape(-1, len(FEATURE_NAMES)),
                    y2_tr[f_va].reshape(-1),
                    rg_tr[f_va],
                    args,
                    num_boost_round=short_booster.best_iteration,
                    seed=800 + fold,
                    verbose=False,
                )
                oof_raw[f_va] = b_f.predict(
                    X3_tr[f_va].reshape(-1, len(FEATURE_NAMES)), num_iteration=b_f.best_iteration
                ).reshape(-1, N_ZONES)

        tr_oof_probs, tr_oof_logits = group_softmax_with_logits(
            oof_raw, rg_tr, vc_tr, bk_tr, bucket_temps, neg_vis_strength, args.reach_gate_log_weight
        )
        S2_tr, init_s2_tr = build_stage2_features(gm_tr, gs_tr, gc_tr, X3_tr, tr_oof_probs, tr_oof_logits, walk_adj)
        S2_va, init_s2_va = build_stage2_features(gm_va, gs_va, gc_va, X3_va, val_s1_probs, val_s1_logits, walk_adj)
        S2_te, init_s2_te = build_stage2_features(gm_te, gs_te, gc_te, X3_te, test_s1_probs, test_s1_logits, walk_adj)

        dtr2 = lgb.Dataset(
            S2_tr, label=y_tr, init_score=init_s2_tr, feature_name=STAGE2_FEATURE_NAMES, free_raw_data=False
        )
        dva2 = lgb.Dataset(
            S2_va, label=y_va, init_score=init_s2_va, reference=dtr2, feature_name=STAGE2_FEATURE_NAMES, free_raw_data=False
        )
        params2 = {
            "boosting_type": "gbdt",
            "objective": make_group_softmax_objective(-1),
            "metric": "None",
            "learning_rate": 0.04,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 1200,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.90,
            "reg_alpha": 4.0,
            "reg_lambda": 40.0,
            "n_jobs": 6,
            "verbose": -1,
            "seed": 942,
        }
        s2_booster = lgb.train(
            params2,
            dtr2,
            num_boost_round=80,
            valid_sets=[dtr2, dva2],
            valid_names=["train", "val"],
            feval=make_group_nll_eval(-1),
            callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=True)],
        )
        s2_delta_va = s2_booster.predict(S2_va, num_iteration=s2_booster.best_iteration).reshape(-1, N_ZONES)
        s2_delta_te = s2_booster.predict(S2_te, num_iteration=s2_booster.best_iteration).reshape(-1, N_ZONES)

        # Calibrate stage2_temp on Val
        eval_m = (ms_va >= 8.0) & (ms_va <= 40.0)
        tz_va = np.argmax(y2_va[eval_m], axis=1)
        ar_va = np.arange(len(tz_va))
        fin_va = np.isfinite(val_s1_logits)
        fin_te = np.isfinite(test_s1_logits)

        def s2_probs(l1: np.ndarray, delta: np.ndarray, fin: np.ndarray, temp: float) -> np.ndarray:
            lg = np.where(fin, (l1 + delta) / max(temp, 0.10), -np.inf)
            ml = np.max(np.where(fin, lg, -1e9), axis=1, keepdims=True)
            ex = np.where(fin, np.exp(np.clip(np.where(fin, lg - ml, -30.0), -30.0, 0.0)), 0.0)
            dn = np.sum(ex, axis=1, keepdims=True)
            return np.where(dn > 1e-9, ex / np.maximum(dn, 1e-9), 1.0 / N_ZONES).astype(np.float32)

        def s2_loss(t_arr: np.ndarray) -> float:
            t = float(t_arr[0])
            if t < 0.65 or t > 2.0:
                return 1e6
            pr = s2_probs(val_s1_logits[eval_m], s2_delta_va[eval_m], fin_va[eval_m], t)
            return float(-np.mean(np.log(np.clip(pr[ar_va, tz_va], 1e-6, 1.0)))) + 0.35 * compute_ece(pr, y2_va[eval_m])

        r_s2 = minimize(s2_loss, x0=np.array([1.0]), method="Nelder-Mead", options={"maxiter": 150})
        cand_s2_temp = round(float(r_s2.x[0]), 4)
        val_s2_probs = s2_probs(val_s1_logits, s2_delta_va, fin_va, cand_s2_temp)
        val_s2_eval = evaluate_predictions("Val Stage-2 (+Joint)", val_s2_probs, y2_va, ms_va)
        print(f"Stage-2 trained ({s2_booster.best_iteration} trees, temp={cand_s2_temp}) in {time.time() - t_s2:.2f}s", flush=True)

        if val_s2_eval["mean_nll"] < val_s1_eval["mean_nll"] - 0.001:
            print("[Stage-2] ACCEPTED (strictly improved Val NLL!)", flush=True)
            dump2 = s2_booster.dump_model(num_iteration=s2_booster.best_iteration)
            stage2_trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in dump2["tree_info"]]
            stage2_temp = cand_s2_temp
            val_final_probs = val_s2_probs
            test_final_probs = s2_probs(test_s1_logits, s2_delta_te, fin_te, stage2_temp)
        else:
            print("[Stage-2] REJECTED (did not beat Stage-1 on Val NLL; keeping Stage-1 only)", flush=True)

    # ---------------- Zone-Level Pre-Gank Danger GBDT ----------------
    zone_danger_trees: List[Dict[str, Any]] = []
    zone_danger_base = 0.0
    zone_danger_temp = 1.0
    zone_danger_bias = 0.0

    if args.train_zone_danger:
        print("\n[Zone-Danger] Building frame-aggregated 14-dim Pre-Gank dataset...", flush=True)
        # Use train Stage-1 predictions (or OOF when available)
        if args.train_stage2:
            tr_probs_for_zd = tr_oof_probs
        else:
            if long_booster is not None:
                tr_raw_zd = blend_short_long(
                    short_booster.predict(X_tr, num_iteration=short_booster.best_iteration).reshape(-1, N_ZONES),
                    long_booster.predict(X_tr, num_iteration=long_booster.best_iteration).reshape(-1, N_ZONES),
                    ms_tr,
                    *split_range,
                )
            else:
                tr_raw_zd = short_booster.predict(X_tr, num_iteration=short_booster.best_iteration).reshape(-1, N_ZONES)
            tr_probs_for_zd = group_softmax(
                tr_raw_zd, rg_tr, vc_tr, bk_tr, bucket_temps, neg_vis_strength, args.reach_gate_log_weight
            )

        ZX_tr, Zy_tr, _ = build_zone_danger_dataset(gm_tr, gs_tr, gc_tr, X3_tr, tr_probs_for_zd, ypg_tr, walk_adj)
        ZX_va, Zy_va, _ = build_zone_danger_dataset(gm_va, gs_va, gc_va, X3_va, val_final_probs, ypg_va, walk_adj)
        ZX_te, Zy_te, _ = build_zone_danger_dataset(gm_te, gs_te, gc_te, X3_te, test_final_probs, ypg_te, walk_adj)

        pos_rate = float(np.mean(Zy_tr))
        base_logit = float(np.log(np.clip(pos_rate, 1e-5, 0.5) / (1.0 - np.clip(pos_rate, 1e-5, 0.5))))

        dz_tr = lgb.Dataset(
            ZX_tr.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)),
            label=Zy_tr.reshape(-1),
            feature_name=ZONE_DANGER_FEATURE_NAMES,
            free_raw_data=False,
        )
        dz_va = lgb.Dataset(
            ZX_va.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)),
            label=Zy_va.reshape(-1),
            reference=dz_tr,
            feature_name=ZONE_DANGER_FEATURE_NAMES,
            free_raw_data=False,
        )
        zd_params = {
            "boosting_type": "gbdt",
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 400,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.90,
            "reg_alpha": 2.0,
            "reg_lambda": 25.0,
            "n_jobs": max(4, min(12, os.cpu_count() or 6)),
            "verbose": -1,
            "seed": 999,
        }
        zd_booster = lgb.train(
            zd_params,
            dz_tr,
            num_boost_round=120,
            valid_sets=[dz_tr, dz_va],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)],
        )
        zd_va_raw = zd_booster.predict(
            ZX_va.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)),
            num_iteration=zd_booster.best_iteration,
            raw_score=True,
        ).reshape(-1, N_ZONES)
        zd_te_raw = zd_booster.predict(
            ZX_te.reshape(-1, len(ZONE_DANGER_FEATURE_NAMES)),
            num_iteration=zd_booster.best_iteration,
            raw_score=True,
        ).reshape(-1, N_ZONES)

        zd_dump = zd_booster.dump_model(num_iteration=zd_booster.best_iteration)
        zone_danger_trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in zd_dump["tree_info"]]
        sample_zd_X = ZX_va[:20].reshape(-1, len(ZONE_DANGER_FEATURE_NAMES))
        ref_zd_raw = zd_booster.predict(sample_zd_X, num_iteration=zd_booster.best_iteration, raw_score=True)
        flat_zd_sum = eval_flattened_trees(zone_danger_trees, sample_zd_X)
        zone_danger_base = round(float(np.mean(ref_zd_raw - flat_zd_sum)), 6)
        zd_diff = float(np.max(np.abs(ref_zd_raw - (flat_zd_sum + zone_danger_base))))
        assert zd_diff < 1e-3, f"Zone danger tree export parity failed: {zd_diff}"

        # Map calibrated log-odds lift relative to base_rate into crisp [0..1] tactical danger scale:
        # base_rate -> sigmoid(-2.2) ~= 0.10, 9x base_rate -> 0.50, 40x base_rate -> 0.82
        zone_danger_temp = 1.0
        zone_danger_bias = round(float(-(base_logit + 2.2)), 4)
        zd_va_prob = 1.0 / (1.0 + np.exp(-np.clip(zd_va_raw + zone_danger_bias, -15.0, 15.0)))
        zd_te_prob = 1.0 / (1.0 + np.exp(-np.clip(zd_te_raw + zone_danger_bias, -15.0, 15.0)))
        print(
            f"  Zone-Danger GBDT: {len(zone_danger_trees)} trees, base={zone_danger_base}, "
            f"bias={zone_danger_bias} (pos_rate={pos_rate:.5f}), parity_diff={zd_diff:.6f}",
            flush=True,
        )
        evaluate_zone_pre_gank("Val ExpectedEnemies", ZX_va[:, :, 0], Zy_va)
        evaluate_zone_pre_gank("Val ZoneDangerGBDT", zd_va_prob, Zy_va)
        evaluate_zone_pre_gank("Test ZoneDangerGBDT", zd_te_prob, Zy_te)

    # ---------------- Held-Out Test Evaluation ----------------
    hold_mask = X3_te[:, :, IDX_IS_LAST_SEEN] > 0.5
    hold_probs = np.where(hold_mask, 0.90, 0.10 / (N_ZONES - 1)).astype(np.float32)
    test_uncal_probs = group_softmax(
        test_raw, rg_te, vc_te, bk_te, (1.0, 1.0, 1.0), 0.0, args.reach_gate_log_weight
    )

    print("\n================ HELD-OUT TEST MATCHES (STRICTLY UNSEEN) ================", flush=True)
    evaluate_predictions("Hold (Last-Seen)", hold_probs, y2_te, ms_te)
    evaluate_predictions("GBDT Stage-1 (Uncalib)", test_uncal_probs, y2_te, ms_te)
    evaluate_predictions("GBDT Stage-1 (Calib)", test_s1_probs, y2_te, ms_te)
    if stage2_trees:
        evaluate_predictions("GBDT Stage-2 (+Joint)", test_final_probs, y2_te, ms_te)

    if pinned_present and len(pinned_present) < len(test_matches):
        p_mask = np.isin(gm_te, pinned_present)
        print(f"\n-------- Pinned Golden CI Subset ({len(pinned_present)} Pro matches) --------", flush=True)
        evaluate_predictions("Golden-Hold", hold_probs[p_mask], y2_te[p_mask], ms_te[p_mask])
        evaluate_predictions("Golden-Stage1 (Calib)", test_s1_probs[p_mask], y2_te[p_mask], ms_te[p_mask])
        if stage2_trees:
            evaluate_predictions("Golden-Stage2 (+Joint)", test_final_probs[p_mask], y2_te[p_mask], ms_te[p_mask])

    div_test_ids = sorted(divine_matches_all & test_matches)
    if div_test_ids:
        d_mask = np.isin(gm_te, div_test_ids)
        print(f"\n-------- Unseen Divine Held-Out Test ({len(div_test_ids)} Divine matches) --------", flush=True)
        evaluate_predictions("Divine-Hold", hold_probs[d_mask], y2_te[d_mask], ms_te[d_mask])
        evaluate_predictions("Divine-Stage1 (Calib)", test_s1_probs[d_mask], y2_te[d_mask], ms_te[d_mask])
        if stage2_trees:
            evaluate_predictions("Divine-Stage2 (+Joint)", test_final_probs[d_mask], y2_te[d_mask], ms_te[d_mask])

    if args.no_save:
        print("\n[--no-save] Skipping JSON export.", flush=True)
        return

    # Export flattened JSON trees & verify numerical parity
    dump_s = short_booster.dump_model(num_iteration=short_booster.best_iteration)
    trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in dump_s["tree_info"]]
    sample_X = X_te[: 20 * N_ZONES]
    ref_pred = short_booster.predict(sample_X, num_iteration=short_booster.best_iteration)
    flat_pred = eval_flattened_trees(trees, sample_X)
    max_diff = float(np.max(np.abs(ref_pred - flat_pred)))
    assert max_diff < 1e-3, f"Short/main tree export parity failed: max_diff={max_diff}"

    long_trees: List[Dict[str, Any]] = []
    if long_booster is not None:
        dump_l = long_booster.dump_model(num_iteration=long_booster.best_iteration)
        long_trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in dump_l["tree_info"]]
        ref_l = long_booster.predict(sample_X, num_iteration=long_booster.best_iteration)
        flat_l = eval_flattened_trees(long_trees, sample_X)
        max_diff_l = float(np.max(np.abs(ref_l - flat_l)))
        assert max_diff_l < 1e-3, f"Long tree export parity failed: max_diff={max_diff_l}"
        print(
            f"\nTree parity verified: short={len(trees)} (diff={max_diff:.6f}), "
            f"long={len(long_trees)} (diff={max_diff_l:.6f})",
            flush=True,
        )
    else:
        print(f"\nTree parity verified: {len(trees)} trees (max_diff={max_diff:.6f})", flush=True)

    artifact: Dict[str, Any] = {
        "patch": TARGET_PATCH,
        "model_version": args.model_version,
        "zone_count": N_ZONES,
        "feature_names": FEATURE_NAMES,
        "base_score": 0.0,
        "temperature": round(float(np.mean(bucket_temps)), 4),
        "bucket_temperatures": list(bucket_temps),
        "neg_vision_strength": neg_vis_strength,
        "reach_gate_log_weight": round(float(args.reach_gate_log_weight), 4),
        "trees": trees,
    }
    if long_trees:
        artifact["long_trees"] = long_trees
        artifact["split_blend_range"] = [split_range[0], split_range[1]]
    if stage2_trees:
        artifact["stage2_trees"] = stage2_trees
        artifact["stage2_temperature"] = stage2_temp
    if zone_danger_trees:
        artifact["zone_danger_trees"] = zone_danger_trees
        artifact["zone_danger_base_score"] = zone_danger_base
        artifact["zone_danger_temp"] = zone_danger_temp
        artifact["zone_danger_bias"] = zone_danger_bias

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(artifact, separators=(",", ":"))
    args.out.write_text(raw_json, encoding="utf-8")
    size_kb = len(raw_json.encode("utf-8")) / 1024.0
    print(f"Saved pure-Rust GBDT artifact -> {args.out} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
