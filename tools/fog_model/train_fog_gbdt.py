#!/usr/bin/env python3
"""Train & calibrate the 7.42a Goal-Driven Conditional Spatiotemporal Fog GBDT model.

Pipeline:
1. Loads canonical 32-dim `(enemy, candidate_zone)` features exported directly by
   `rosh-replay-audit export-features` (using `rosh-core::fog_model::extract_zone_features`,
   guaranteeing zero train-serve feature skew).
2. Enforces strict Match-level Group splits (Train / Val / Held-out Test) — never mixes
   frames from the same match across splits.
3. Trains a regularized LightGBM ensemble with exact 18-zone Group Softmax Cross-Entropy
   objective so every tree directly optimizes calibrated 18-zone NLL.
4. Fits post-hoc per-bucket Temperature Scaling + Negative-Vision strength + Platt pre-gank
   danger calibration strictly on the Validation matches.
5. Evaluates strictly out-of-sample on Held-out Test matches against the `Hold (Last-Seen)`
   baseline (Top-1/Top-2, NLL, Brier, ECE) and exports a compact `< 500 KB` pure-Rust JSON
   artifact (`assets/fog_gbdt_7.42a.json`) with `"patch": "7.42a"` verification header.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

TARGET_PATCH = "7.42a"
N_ZONES = 18

FEATURE_NAMES = [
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
]

IDX_IS_LAST_SEEN = FEATURE_NAMES.index("is_last_seen_zone")
IDX_REACH_GATE = FEATURE_NAMES.index("reach_gate_z")
IDX_VISION_COV = FEATURE_NAMES.index("z_ally_vision_cov")
IDX_EXPOSURE = FEATURE_NAMES.index("z_ally_core_exposure")


def load_dataset(csv_path: Path) -> Dict[str, np.ndarray]:
    t0 = time.time()
    cache_path = csv_path.with_suffix(".npz")
    if cache_path.exists() and cache_path.stat().st_mtime >= csv_path.stat().st_mtime:
        npz = np.load(cache_path)
        n_rows = int(npz["X"].shape[0])
        if int(npz["X"].shape[1]) == len(FEATURE_NAMES):
            print(
                f"Loaded cached {cache_path.name}: {n_rows:,} rows ({n_rows // N_ZONES:,} groups) "
                f"in {time.time() - t0:.2f}s"
            )
            return {k: npz[k] for k in npz.files}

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
        f"Feature mismatch! CSV={header[len(expected_prefix):]} vs expected={FEATURE_NAMES}"
    )

    # Fast multi-threaded C++ SIMD CSV parser via pyarrow when available (2.8GB CSV -> ~3s)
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
        X = np.column_stack([tbl[fname].to_numpy(zero_copy_only=False) for fname in FEATURE_NAMES]).astype(
            np.float32, copy=False
        )
        res = {
            "match_id": tbl["match_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False),
            "side": tbl["side"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False),
            "clock": tbl["clock"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False),
            "group_id": tbl["group_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False),
            "missing_secs": tbl["missing_secs"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
            "bucket": tbl["bucket"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False),
            "zone_idx": tbl["zone_idx"].to_numpy(zero_copy_only=False).astype(np.int8, copy=False),
            "y_true": tbl["label_true_zone"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
            "y_pre_gank": tbl["label_pre_gank"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False),
            "X": np.ascontiguousarray(X),
        }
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

    assert res["X"].shape[0] % N_ZONES == 0, "Row count must be a multiple of 18 zones"
    n_groups = res["X"].shape[0] // N_ZONES
    print(f"Loaded {res['X'].shape[0]:,} rows ({n_groups:,} groups) in {time.time() - t0:.2f}s", flush=True)
    np.savez(cache_path, **res)
    print(f"Cached binary dataset -> {cache_path}", flush=True)
    return res


def group_softmax(
    raw_scores: np.ndarray,
    reach_gate: np.ndarray,
    vision_cov: np.ndarray,
    buckets: np.ndarray,
    bucket_temps: Tuple[float, float, float],
    neg_vis_strength: float,
) -> np.ndarray:
    """Computes exact Rust-identical calibrated 18-zone probabilities for shape (G, 18)."""
    G = raw_scores.shape[0]
    logits = raw_scores.copy()
    temps = np.array([bucket_temps[0], bucket_temps[1], bucket_temps[2]], dtype=np.float32)[
        buckets
    ][:, None]
    logits = logits / np.maximum(temps, 0.10)

    # Exact parity with Rust `FogGbdtModel::predict_zone_distribution`
    gated_out = reach_gate <= 1e-4
    partial = (~gated_out) & (reach_gate < 0.999)
    logits[partial] += np.log(np.maximum(reach_gate[partial], 1e-3)) * 0.55

    vis_active = vision_cov > 0.20
    eff_cov = np.clip((vision_cov - 0.20) / 0.80, 0.0, 1.0)
    logits[vis_active] -= neg_vis_strength * eff_cov[vis_active]
    logits[gated_out] = -1e9

    max_l = np.max(logits, axis=1, keepdims=True)
    shifted = np.clip(logits - max_l, -30.0, 0.0)
    exp_l = np.where(gated_out, 0.0, np.exp(shifted))
    denom = np.sum(exp_l, axis=1, keepdims=True)
    probs = np.where(denom > 1e-9, exp_l / np.maximum(denom, 1e-9), 1.0 / N_ZONES)
    assert probs.shape == (G, N_ZONES)
    return probs


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 12) -> float:
    """Expected Calibration Error across all (group, zone) predicted probabilities."""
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
    """Evaluates Top-1, Top-2, NLL, Brier, ECE across standard 10s (8-15), 20s (15-25), 30s (25-40)."""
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
    out.update(
        {
            "counts": counts,
            "top1": t1s,
            "top2": t2s,
            "nll": nlls,
            "brier": briers,
            "ece": ece,
        }
    )
    print(
        f"{name:<28} | Top1={t1s[0]:5.1f}/{t1s[1]:5.1f}/{t1s[2]:5.1f}% | "
        f"Top2={t2s[0]:5.1f}/{t2s[1]:5.1f}/{t2s[2]:5.1f}% | "
        f"NLL={nlls[0]:.3f}/{nlls[1]:.3f}/{nlls[2]:.3f} | "
        f"Brier20={briers[1]:.4f} | ECE={ece:.4f}"
    )
    return out


def group_softmax_objective(preds: np.ndarray, train_data: lgb.Dataset):
    """Exact 18-zone group softmax cross-entropy objective for LightGBM 4.x."""
    rg = train_data.get_data()[:, IDX_REACH_GATE].reshape(-1, N_ZONES)
    gated = rg <= 1e-4
    y = train_data.get_label().reshape(-1, N_ZONES)
    logits = preds.reshape(-1, N_ZONES).copy()
    logits[gated] = -30.0
    max_l = np.max(logits, axis=1, keepdims=True)
    exp_l = np.where(gated, 0.0, np.exp(np.clip(logits - max_l, -30.0, 0.0)))
    p = exp_l / np.maximum(np.sum(exp_l, axis=1, keepdims=True), 1e-9)
    grad = (p - y).reshape(-1)
    hess = np.maximum(p * (1.0 - p), 1e-4).reshape(-1)
    grad[gated.reshape(-1)] = 0.0
    hess[gated.reshape(-1)] = 1e-4
    return grad, hess


def group_nll_eval(preds: np.ndarray, eval_data: lgb.Dataset):
    rg = eval_data.get_data()[:, IDX_REACH_GATE].reshape(-1, N_ZONES)
    gated = rg <= 1e-4
    y = eval_data.get_label().reshape(-1, N_ZONES)
    logits = preds.reshape(-1, N_ZONES).copy()
    logits[gated] = -30.0
    max_l = np.max(logits, axis=1, keepdims=True)
    exp_l = np.where(gated, 0.0, np.exp(np.clip(logits - max_l, -30.0, 0.0)))
    p = exp_l / np.maximum(np.sum(exp_l, axis=1, keepdims=True), 1e-9)
    true_p = np.clip(np.sum(p * y, axis=1), 1e-6, 1.0)
    nll = float(-np.mean(np.log(true_p)))
    return "group_nll", nll, False


def flatten_lgb_tree(tree_node: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []

    def visit(node: Dict[str, Any]) -> int:
        idx = len(nodes)
        if "leaf_value" in node:
            nodes.append({"f": -1, "v": round(float(node["leaf_value"]), 6)})
            return idx
        # Preserve exact float32 threshold sign/magnitude (e.g. -1e-35 must NOT round to 0.0!)
        thr = float(np.float32(node["threshold"]))
        if thr == 0.0 and float(node["threshold"]) < 0.0:
            thr = -1e-7
        elif thr == 0.0 and float(node["threshold"]) > 0.0:
            thr = 1e-7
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
) -> Tuple[Tuple[float, float, float], float]:
    """Fits per-bucket Temperature Scaling + Negative-Vision strength on validation matches."""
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
        if min(t0, t1, t2) < 0.98 or max(t0, t1, t2) > 4.0 or nvs < 0.0 or nvs > 3.0:
            return 1e6
        probs = group_softmax(raw_m, rg_m, vc_m, bk_m, (float(t0), float(t1), float(t2)), float(nvs))
        nll = float(-np.mean(np.log(np.clip(probs[idx_arange, true_z], 1e-6, 1.0))))
        ece = compute_ece(probs, y_m, n_bins=12)
        reg = 0.005 * ((t0 - 1.0) ** 2 + (t1 - 1.0) ** 2 + (t2 - 1.0) ** 2)
        return nll + 0.5 * ece + reg

    res = minimize(
        loss,
        x0=np.array([1.02, 1.02, 1.02, 0.05], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-5},
    )
    t0, t1, t2, nvs = [float(x) for x in res.x]
    return (round(t0, 4), round(t1, 4), round(t2, 4)), round(nvs, 4)


def fit_danger_platt(
    probs: np.ndarray,
    exposure: np.ndarray,
    y_pre_gank: np.ndarray,
) -> Dict[str, float]:
    """Fits Platt logistic calibration for pre-gank danger probability on validation matches."""
    p_flat = probs.reshape(-1)
    exp_flat = exposure.reshape(-1)
    y_flat = y_pre_gank.reshape(-1)
    # Balance positive pre-gank events gently so slope reflects true conditional risk lift
    pos_w = min(20.0, max(1.0, float(np.sum(y_flat == 0)) / max(float(np.sum(y_flat == 1)), 1.0) * 0.15))
    weights = np.where(y_flat > 0.5, pos_w, 1.0)

    def nll_fn(params: np.ndarray) -> float:
        slope, intercept, exp_w = params
        z = np.clip(slope * p_flat + exp_w * exp_flat + intercept, -20.0, 20.0)
        q = 1.0 / (1.0 + np.exp(-z))
        loss = -(y_flat * np.log(np.clip(q, 1e-6, 1.0)) + (1.0 - y_flat) * np.log(np.clip(1.0 - q, 1e-6, 1.0)))
        reg = 0.01 * (slope ** 2 + exp_w ** 2)
        return float(np.sum(weights * loss) / np.sum(weights) + reg)

    res = minimize(nll_fn, x0=np.array([2.0, -2.5, 0.5]), method="BFGS")
    slope, intercept, exp_w = [float(x) for x in res.x]
    return {
        "slope": round(max(0.25, slope), 4),
        "intercept": round(intercept, 4),
        "exposure_weight": round(max(0.0, exp_w), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("assets/fog_gbdt_7.42a.json"))
    ap.add_argument("--num-boost-round", type=int, default=180)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--num-leaves", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.06)
    ap.add_argument("--min-child-samples", type=int, default=250)
    ap.add_argument("--reg-lambda", type=float, default=12.0)
    ap.add_argument("--val-ratio", type=float, default=0.20)
    ap.add_argument("--test-ratio", type=float, default=0.14)
    ap.add_argument(
        "--pin-test-matches",
        type=str,
        default="9162386948,9162672550,9162722117,9163277319,9163358442,9163360440,9163524088,9163567813,9163663819,9163695501",
        help="Comma-separated golden CI match IDs strictly locked into Held-Out Test (zero leakage).",
    )
    ap.add_argument("--model-version", type=str, default="gbdt-v1-goal-driven-calibrated")
    ap.add_argument(
        "--ablate-to-32",
        action="store_true",
        help="Zero out features 32..43 for apples-to-apples 32-dim vs 44-dim A/B ablation.",
    )
    args = ap.parse_args()

    ds = load_dataset(args.csv)
    if args.ablate_to_32 and ds["X"].shape[1] > 32:
        ds["X"] = ds["X"].copy()
        ds["X"][:, 32:] = 0.0
        print("[ABLATION] Masked features 32..43 to 0.0 (32-dim baseline comparison)")
    n_groups = ds["X"].shape[0] // N_ZONES
    g_match = ds["match_id"].reshape(n_groups, N_ZONES)[:, 0]
    g_bucket = ds["bucket"].reshape(n_groups, N_ZONES)[:, 0]
    g_miss = ds["missing_secs"].reshape(n_groups, N_ZONES)[:, 0]
    y_2d = ds["y_true"].reshape(n_groups, N_ZONES)
    y_pg_2d = ds["y_pre_gank"].reshape(n_groups, N_ZONES)
    X_3d = ds["X"].reshape(n_groups, N_ZONES, len(FEATURE_NAMES))

    unique_matches = np.sort(np.unique(g_match))
    n_m = len(unique_matches)
    assert n_m >= 6, f"Need at least 6 distinct 7.42a matches for Train/Val/Test split, got {n_m}"

    pinned_req = {
        int(tok.strip())
        for tok in args.pin_test_matches.split(",")
        if tok.strip()
    }
    all_match_set = set(unique_matches.tolist())
    pinned_present = sorted(pinned_req & all_match_set)
    remaining = [int(m) for m in unique_matches if int(m) not in pinned_req]

    # Strict zero-leakage match-level split:
    # 1) All pinned CI golden matches stay strictly in Held-Out Test.
    # 2) Top up Test to target size using chronologically newest remaining matches.
    # 3) Next newest matches form Val (for temperature + Platt calibration only).
    # 4) Remaining oldest matches form Train.
    target_test = max(len(pinned_present), max(2, round(n_m * args.test_ratio)))
    extra_test_n = max(0, target_test - len(pinned_present))
    extra_test = remaining[len(remaining) - extra_test_n :] if extra_test_n > 0 else []
    pool = remaining[: len(remaining) - extra_test_n]

    n_val = max(2, round(n_m * args.val_ratio))
    n_val = min(n_val, max(1, len(pool) // 3))
    val_matches = set(pool[len(pool) - n_val :])
    train_matches = set(pool[: len(pool) - n_val])
    test_matches = set(pinned_present) | set(extra_test)

    assert train_matches.isdisjoint(val_matches)
    assert train_matches.isdisjoint(test_matches)
    assert val_matches.isdisjoint(test_matches)
    assert set(pinned_present).issubset(test_matches), "Pinned golden CI matches leaked!"

    print(
        f"Match-level split ({n_m} 7.42a matches): "
        f"Train={len(train_matches)} | Val={len(val_matches)} | "
        f"Held-Out Test={len(test_matches)} (pinned_golden={pinned_present})"
    )
    print(f"  Val matches : {sorted(val_matches)}")
    print(f"  Test matches: {sorted(test_matches)}")

    m_train = np.isin(g_match, list(train_matches))
    m_val = np.isin(g_match, list(val_matches))
    m_test = np.isin(g_match, list(test_matches))

    def slice_split(mask: np.ndarray):
        X_s = X_3d[mask].reshape(-1, len(FEATURE_NAMES))
        y_s = y_2d[mask].reshape(-1)
        rg_s = X_3d[mask, :, IDX_REACH_GATE]
        vc_s = X_3d[mask, :, IDX_VISION_COV]
        return X_s, y_s, rg_s, vc_s, g_bucket[mask], g_miss[mask], y_2d[mask], y_pg_2d[mask], X_3d[mask, :, IDX_EXPOSURE]

    X_tr, y_tr, rg_tr, _, _, _, _, _, _ = slice_split(m_train)
    X_va, y_va, rg_va, vc_va, bk_va, ms_va, y2_va, ypg_va, exp_va = slice_split(m_val)
    X_te, _, rg_te, vc_te, bk_te, ms_te, y2_te, _, _ = slice_split(m_test)

    print(
        f"Groups: Train={int(np.sum(m_train)):,} | Val={int(np.sum(m_val)):,} | Test={int(np.sum(m_test)):,}"
    )

    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_NAMES, free_raw_data=False)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtrain, feature_name=FEATURE_NAMES, free_raw_data=False)

    params = {
        "boosting_type": "gbdt",
        "objective": group_softmax_objective,
        "metric": "None",
        "learning_rate": args.lr,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_child_samples": args.min_child_samples,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 2.0,
        "reg_lambda": args.reg_lambda,
        "n_jobs": 4,
        "verbose": -1,
        "seed": 742,
    }

    t0 = time.time()
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=args.num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        feval=group_nll_eval,
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=True)],
    )
    print(f"Trained {booster.best_iteration} trees in {time.time() - t0:.2f}s")

    # Feature importance inspection
    imp = booster.feature_importance(importance_type="gain")
    ranked_imp = sorted(zip(FEATURE_NAMES, imp), key=lambda x: -x[1])
    print("\nTop-15 Goal-Driven Feature Importances (Gain):")
    total_gain = max(float(np.sum(imp)), 1e-6)
    for fname, g in ranked_imp[:15]:
        print(f"  {fname:<28}: {100.0 * g / total_gain:5.1f}%")

    # Predictions
    val_raw = booster.predict(X_va, num_iteration=booster.best_iteration).reshape(-1, N_ZONES)
    test_raw = booster.predict(X_te, num_iteration=booster.best_iteration).reshape(-1, N_ZONES)

    # Fit post-hoc calibration strictly on Val matches
    bucket_temps, neg_vis_strength = fit_calibration(val_raw, rg_va, vc_va, bk_va, y2_va, ms_va)
    val_cal_probs = group_softmax(val_raw, rg_va, vc_va, bk_va, bucket_temps, neg_vis_strength)
    danger_cal = fit_danger_platt(val_cal_probs, exp_va, ypg_va)
    print(
        f"\nFitted Calibration (Val only): bucket_temps={bucket_temps}, "
        f"neg_vis_strength={neg_vis_strength}, danger_cal={danger_cal}"
    )

    # Evaluate on Held-Out Test matches
    # Hold baseline: put 0.90 on last_seen_zone, 0.10 spread on other zones
    hold_mask = X_3d[m_test, :, IDX_IS_LAST_SEEN] > 0.5
    hold_probs = np.where(hold_mask, 0.90, 0.10 / (N_ZONES - 1)).astype(np.float32)

    test_uncal_probs = group_softmax(test_raw, rg_te, vc_te, bk_te, (1.0, 1.0, 1.0), 0.0)
    test_cal_probs = group_softmax(test_raw, rg_te, vc_te, bk_te, bucket_temps, neg_vis_strength)

    print("\n================ HELD-OUT TEST MATCHES (STRICTLY UNSEEN) ================")
    evaluate_predictions("Hold (Last-Seen)", hold_probs, y2_te, ms_te)
    evaluate_predictions("GBDT (Uncalibrated)", test_uncal_probs, y2_te, ms_te)
    evaluate_predictions("GBDT (Calibrated + NegVis)", test_cal_probs, y2_te, ms_te)

    if pinned_present and len(pinned_present) < len(test_matches):
        te_match_ids = g_match[m_test]
        p_mask = np.isin(te_match_ids, pinned_present)
        print(f"\n-------- Pinned Golden CI Subset ({len(pinned_present)} matches) --------")
        evaluate_predictions("Golden-Hold", hold_probs[p_mask], y2_te[p_mask], ms_te[p_mask])
        evaluate_predictions(
            "Golden-GBDT (Calib)", test_cal_probs[p_mask], y2_te[p_mask], ms_te[p_mask]
        )

    # Export flattened JSON trees & verify numerical parity
    dump = booster.dump_model(num_iteration=booster.best_iteration)
    trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in dump["tree_info"]]
    sample_X = X_te[:360]
    ref_pred = booster.predict(sample_X, num_iteration=booster.best_iteration)
    flat_pred = eval_flattened_trees(trees, sample_X)
    max_diff = float(np.max(np.abs(ref_pred - flat_pred)))
    assert max_diff < 1e-3, f"Tree export parity failed: max_diff={max_diff}"
    print(f"\nTree export parity verified: {len(trees)} trees, max_diff={max_diff:.6f}")

    artifact = {
        "patch": TARGET_PATCH,
        "model_version": args.model_version,
        "feature_names": FEATURE_NAMES,
        "base_score": 0.0,
        "temperature": round(float(np.mean(bucket_temps)), 4),
        "bucket_temperatures": list(bucket_temps),
        "neg_vision_strength": neg_vis_strength,
        "danger_calibration": danger_cal,
        "trees": trees,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(artifact, separators=(",", ":"))
    args.out.write_text(raw_json, encoding="utf-8")
    size_kb = len(raw_json.encode("utf-8")) / 1024.0
    print(f"Saved pure-Rust GBDT artifact -> {args.out} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
