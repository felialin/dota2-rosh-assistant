#!/usr/bin/env python3
"""Train 7.42a Pos 1 & Pos 2 LightGBM Terminal Value GBDT models with strict match-level splits.

Key invariants:
- Strictly separates Pos 1 (`farm_dataset_pos1_7.42a.npz`) and Pos 2 (`farm_dataset_pos2_7.42a.npz`).
- Strictly isolates `illusion_multi` windows (`is_illusion_multi == 0` for single-body training).
- Strict Match-level Group Split (`match_id` disjoint across Train / Val / Test; 10 pinned CI
  held-out matches are forever excluded and asserted absent).
- Applies sample weights from curated pro experts (`Tier 1 = 3.0x`, `Tier 2 = 2.0x`, high-quantile
  fallback pool = `1.0x`).
- Exports compact pure-Rust-compatible `"patch": "7.42a"` JSON tree artifacts matching
  `rosh-core::fog_model::GbdtTree` and asserts exact numerical parity vs LightGBM.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr

from common import (
    FARM_VALUE_FEATURE_NAMES,
    PINNED_HELDOUT_MATCH_IDS,
    SPATIAL_FEATURE_INDICES,
    TARGET_PATCH,
    eval_flattened_trees,
    flatten_lgb_tree,
    load_pro_experts_roster,
)


def make_stratified_match_split(
    match_ids: np.ndarray,
    source_tiers: np.ndarray,
    match_src_codes: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 742,
) -> Tuple[set[int], set[int], set[int]]:
    """Deterministic match-level Train/Val/Test split stratified by match provenance tier.

    Ensures pro_experts and pro tournament matches are evenly represented in Val and unseen Test
    without ever leaking frames from the same match across splits.
    """
    unique_mids = np.unique(match_ids)
    # Assert zero pinned held-out leakage
    overlap = set(int(m) for m in unique_mids) & PINNED_HELDOUT_MATCH_IDS
    assert not overlap, f"CRITICAL: Pinned held-out match_ids found in dataset: {overlap}"

    # Group matches by highest provenance level present in that match
    strata: Dict[int, List[int]] = {3: [], 2: [], 1: [], 0: []}
    for mid in unique_mids:
        m_mask = match_ids == mid
        max_tier = int(np.max(source_tiers[m_mask]))
        max_src = int(np.max(match_src_codes[m_mask]))
        # Stratum 3: curated pro_expert match; 2: pro tournament; 1: pro_or_immortal; 0: divine pool
        key = 3 if max_tier >= 2 else max_src
        strata.setdefault(key, []).append(int(mid))

    rng = np.random.default_rng(seed)
    train_set: set[int] = set()
    val_set: set[int] = set()
    test_set: set[int] = set()

    for key in sorted(strata.keys(), reverse=True):
        mids = sorted(strata[key])
        if not mids:
            continue
        arr = np.array(mids, dtype=np.int64)
        rng.shuffle(arr)
        n = len(arr)
        if n <= 2:
            # Tiny stratum: keep in train/test carefully
            if n == 1:
                train_set.add(int(arr[0]))
            else:
                train_set.add(int(arr[0]))
                test_set.add(int(arr[1]))
            continue
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_test + n_val >= n:
            n_test = 1
            n_val = 1 if n >= 3 else 0
        test_set.update(int(x) for x in arr[:n_test])
        val_set.update(int(x) for x in arr[n_test : n_test + n_val])
        train_set.update(int(x) for x in arr[n_test + n_val :])

    assert not (train_set & val_set) and not (train_set & test_set) and not (val_set & test_set)
    return train_set, val_set, test_set


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if y_true.size == 0:
        return {"n": 0, "mae": 0.0, "rmse": 0.0, "r2": 0.0, "spearman": 0.0}
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-6 else 0.0
    if y_true.size >= 3 and np.std(y_pred) > 1e-6 and np.std(y_true) > 1e-6:
        rho = float(spearmanr(y_true, y_pred).statistic)
        if np.isnan(rho):
            rho = 0.0
    else:
        rho = 0.0
    return {
        "n": int(y_true.size),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "spearman": round(rho, 4),
    }


def train_role_model(
    role: str,
    npz_path: Path,
    out_dir: Path,
    illusion_ids: List[int],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    npz = np.load(npz_path, allow_pickle=False)
    patch_val = str(npz["patch"].item())
    if patch_val != TARGET_PATCH:
        raise ValueError(f"{npz_path} patch mismatch: {patch_val!r} != {TARGET_PATCH!r}")
    feat_names = [str(x) for x in npz["feature_names"].tolist()]
    assert feat_names == FARM_VALUE_FEATURE_NAMES, "Feature name mismatch vs common.FARM_VALUE_FEATURE_NAMES!"

    X_all = npz["X"].astype(np.float32)
    y_all = npz["y_future60_gold"].astype(np.float32)
    mids_all = npz["match_id"].astype(np.int64)
    tiers_all = npz["source_tier"].astype(np.int8)
    src_all = npz["match_source_code"].astype(np.int8)
    w_all = npz["sample_weight"].astype(np.float32)
    ill_all = npz["is_illusion_multi"].astype(np.int8)

    # Strictly isolate single-body samples for training & primary validation/testing
    single_mask = ill_all == 0
    X = X_all[single_mask]
    y = y_all[single_mask]
    mids = mids_all[single_mask]
    tiers = tiers_all[single_mask]
    srcs = src_all[single_mask]
    w = w_all[single_mask]

    if args.locked_split and args.locked_split.exists():
        locked = json.loads(args.locked_split.read_text(encoding="utf-8"))
        assert locked.get("patch") == TARGET_PATCH
        rinfo = locked["roles"][role]
        train_mids = set(int(x) for x in rinfo["train_match_ids"])
        val_mids = set(int(x) for x in rinfo["val_match_ids"])
        test_mids = set(int(x) for x in rinfo["test_match_ids"])
        all_used = train_mids | val_mids | test_mids
        assert not (all_used & PINNED_HELDOUT_MATCH_IDS), f"CRITICAL held-out leak in locked split for {role}"
        assert not (train_mids & val_mids) and not (train_mids & test_mids) and not (val_mids & test_mids)
    else:
        train_mids, val_mids, test_mids = make_stratified_match_split(
            match_ids=mids,
            source_tiers=tiers,
            match_src_codes=srcs,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed + (0 if role == "pos1" else 100),
        )

    tr_mask = np.isin(mids, list(train_mids))
    va_mask = np.isin(mids, list(val_mids))
    te_mask = np.isin(mids, list(test_mids))

    X_tr, y_tr, w_tr = X[tr_mask], y[tr_mask], w[tr_mask]
    X_va, y_va, w_va = X[va_mask], y[va_mask], w[va_mask]
    X_te, y_te = X[te_mask], y[te_mask]

    # Normalize train weights so mean(w_tr) == 1.0 (preserves exact 3x:2x:1x relative ratios
    # while keeping LightGBM min_child_samples / reg_lambda scale-invariant).
    w_tr_norm = w_tr / max(float(np.mean(w_tr)), 1e-6)
    w_va_norm = w_va / max(float(np.mean(w_va)), 1e-6)

    print(
        f"\n================ TRAIN {role.upper()} TERMINAL VALUE GBDT ({TARGET_PATCH}) ================\n"
        f"Single-body windows: train={len(y_tr):,} ({len(train_mids)}m), "
        f"val={len(y_va):,} ({len(val_mids)}m), test={len(y_te):,} ({len(test_mids)}m) | "
        f"isolated illusion_multi={int(np.sum(~single_mask)):,}\n"
        f"Train weights: T1(3x)={int(np.sum(tiers[tr_mask]==3)):,}, "
        f"T2(2x)={int(np.sum(tiers[tr_mask]==2)):,}, Pool(1x)={int(np.sum(tiers[tr_mask]==1)):,}",
        flush=True,
    )

    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr_norm,
        feature_name=FARM_VALUE_FEATURE_NAMES,
        params={"feature_pre_filter": False},
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        X_va,
        label=y_va,
        weight=w_va_norm,
        reference=dtrain,
        feature_name=FARM_VALUE_FEATURE_NAMES,
        params={"feature_pre_filter": False},
        free_raw_data=False,
    )

    # Select best regularized configuration strictly on match-level Val (zero Test peeking)
    candidates_cfg = [
        ("regression", 3, 7, 45.0, 120),
        ("regression", 4, 15, 45.0, 120),
        ("huber", 4, 15, 45.0, 120),
        ("regression", 4, 15, 30.0, 100),
    ]
    if args.objective != "auto":
        candidates_cfg = [
            (args.objective, args.max_depth, args.num_leaves, args.reg_lambda, args.min_child_samples),
        ]

    best_booster = None
    best_iter = 0
    best_params: Dict[str, Any] = {}
    best_val_key = (1e9, -1.0)
    best_va_metrics: Dict[str, float] = {}

    for obj_name, md, nl, rl, mcs in candidates_cfg:
        params = {
            "boosting_type": "gbdt",
            "objective": obj_name,
            "alpha": 180.0,
            "metric": ["l1", "rmse"],
            "learning_rate": args.lr,
            "num_leaves": nl,
            "max_depth": md,
            "min_child_samples": mcs,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": args.colsample,
            "reg_alpha": args.reg_alpha,
            "reg_lambda": rl,
            "n_jobs": max(2, min(8, os.cpu_count() or 4)),
            "verbose": -1,
            "seed": args.seed + (1 if role == "pos1" else 2),
        }
        b_try = lgb.train(
            params,
            dtrain,
            num_boost_round=args.num_boost_round,
            valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
        )
        it_try = int(b_try.best_iteration or args.num_boost_round)
        vp_try = b_try.predict(X_va, num_iteration=it_try).astype(np.float32)
        vm_try = compute_regression_metrics(y_va, vp_try)
        print(
            f"  [VAL-SELECT] obj={obj_name:<10s} depth={md} leaves={nl:2d} mcs={mcs:3d} l2={rl:.1f} iter={it_try:3d} -> "
            f"Val MAE={vm_try['mae']:.1f}g RMSE={vm_try['rmse']:.1f}g R2={vm_try['r2']:.4f} Rho={vm_try['spearman']:.4f}",
            flush=True,
        )
        # Prefer lower RMSE/MAE on match-level Val
        val_key = (vm_try["rmse"], vm_try["mae"])
        if best_booster is None or val_key < best_val_key:
            best_booster = b_try
            best_iter = it_try
            best_params = params
            best_val_key = val_key
            best_va_metrics = vm_try

    assert best_booster is not None
    booster = best_booster
    params = best_params
    va_metrics = best_va_metrics
    te_pred = booster.predict(X_te, num_iteration=best_iter).astype(np.float32)
    te_metrics = compute_regression_metrics(y_te, te_pred)
    print(
        f"[{role.upper()}] Selected obj={params['objective']} iter={best_iter} | "
        f"Val: MAE={va_metrics['mae']:.1f}g R2={va_metrics['r2']:.4f} Spearman={va_metrics['spearman']:.4f} | "
        f"Test: MAE={te_metrics['mae']:.1f}g R2={te_metrics['r2']:.4f} Spearman={te_metrics['spearman']:.4f}",
        flush=True,
    )

    # Also run 5-fold Match-Level OOF CV across all single-body matches using the selected
    # regularized hyperparameters (low-variance generalization diagnostic; zero match leakage).
    uniq_all = np.unique(mids)
    rng_cv = np.random.default_rng(args.seed + (11 if role == "pos1" else 22))
    shuffled_mids = uniq_all.copy()
    rng_cv.shuffle(shuffled_mids)
    folds = np.array_split(shuffled_mids, 5)
    oof_pred = np.zeros_like(y, dtype=np.float32)
    for fi in range(5):
        f_va_mids = folds[fi]
        f_va_m = np.isin(mids, f_va_mids)
        f_tr_m = ~f_va_m
        fw_tr = w[f_tr_m] / max(float(np.mean(w[f_tr_m])), 1e-6)
        fw_va = w[f_va_m] / max(float(np.mean(w[f_va_m])), 1e-6)
        fdtr = lgb.Dataset(X[f_tr_m], label=y[f_tr_m], weight=fw_tr, params={"feature_pre_filter": False}, free_raw_data=False)
        fdva = lgb.Dataset(X[f_va_m], label=y[f_va_m], weight=fw_va, reference=fdtr, params={"feature_pre_filter": False}, free_raw_data=False)
        fb = lgb.train(
            params,
            fdtr,
            num_boost_round=args.num_boost_round,
            valid_sets=[fdva],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
        )
        oof_pred[f_va_m] = fb.predict(X[f_va_m], num_iteration=fb.best_iteration).astype(np.float32)
    oof_metrics = compute_regression_metrics(y, oof_pred)
    oof_pro_m = srcs >= 2
    oof_pro_metrics = compute_regression_metrics(y[oof_pro_m], oof_pred[oof_pro_m])
    print(
        f"[{role.upper()} 5-Fold Match-OOF CV] All ({len(uniq_all)}m, n={len(y):,}): "
        f"MAE={oof_metrics['mae']:.1f}g R2={oof_metrics['r2']:.4f} Spearman={oof_metrics['spearman']:.4f} | "
        f"Pro-Only (n={int(np.sum(oof_pro_m)):,}): MAE={oof_pro_metrics['mae']:.1f}g "
        f"R2={oof_pro_metrics['r2']:.4f} Spearman={oof_pro_metrics['spearman']:.4f}",
        flush=True,
    )

    # Also train a spatial-only ablation (excluding past-60s gold & LH/min pace) to verify pure
    # spatial/map-state signal for C2 route-end comparison
    spatial_names = [FARM_VALUE_FEATURE_NAMES[i] for i in SPATIAL_FEATURE_INDICES]
    dtr_sp = lgb.Dataset(
        X_tr[:, SPATIAL_FEATURE_INDICES],
        label=y_tr,
        weight=w_tr_norm,
        feature_name=spatial_names,
        params={"feature_pre_filter": False},
        free_raw_data=False,
    )
    dva_sp = lgb.Dataset(
        X_va[:, SPATIAL_FEATURE_INDICES],
        label=y_va,
        weight=w_va_norm,
        reference=dtr_sp,
        feature_name=spatial_names,
        params={"feature_pre_filter": False},
        free_raw_data=False,
    )
    sp_booster = lgb.train(
        params,
        dtr_sp,
        num_boost_round=args.num_boost_round,
        valid_sets=[dva_sp],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    sp_iter = int(sp_booster.best_iteration or args.num_boost_round)
    sp_te_pred = sp_booster.predict(X_te[:, SPATIAL_FEATURE_INDICES], num_iteration=sp_iter).astype(np.float32)
    sp_te_metrics = compute_regression_metrics(y_te, sp_te_pred)
    print(
        f"[{role.upper()} Spatial-55d Ablation] iter={sp_iter} | "
        f"Test: MAE={sp_te_metrics['mae']:.1f}g R2={sp_te_metrics['r2']:.4f} Spearman={sp_te_metrics['spearman']:.4f}",
        flush=True,
    )

    # Flatten LightGBM trees into exact rosh-core::fog_model::GbdtTree JSON format & verify parity
    dump = booster.dump_model(num_iteration=best_iter)
    trees = [{"nodes": flatten_lgb_tree(t["tree_structure"])} for t in dump["tree_info"]]

    # LightGBM regression/huber embeds init_score in tree 0 leaves when no init_score is passed;
    # still verify exact offset via parity check on validation/test slice.
    check_X = X_te[: min(1000, len(X_te))]
    ref_pred = booster.predict(check_X, num_iteration=best_iter).astype(np.float64)
    flat_raw = eval_flattened_trees(trees, check_X, base_score=0.0).astype(np.float64)
    base_score = round(float(np.mean(ref_pred - flat_raw)), 5)
    flat_adj = flat_raw + base_score
    max_diff = float(np.max(np.abs(ref_pred - flat_adj)))
    assert max_diff < 0.05, f"Tree export parity failed for {role}: max_diff={max_diff:.5f}"

    # Compute gain feature importances
    gains = booster.feature_importance(importance_type="gain", iteration=best_iter)
    gain_total = float(np.sum(gains)) + 1e-9
    top_feats = sorted(
        [(FARM_VALUE_FEATURE_NAMES[i], round(float(gains[i] / gain_total), 4)) for i in range(len(FARM_VALUE_FEATURE_NAMES))],
        key=lambda kv: kv[1],
        reverse=True,
    )[:15]

    model_ver_tag = args.model_tag or "c1-v1-58d"
    artifact: Dict[str, Any] = {
        "schema_version": 1,
        "patch": TARGET_PATCH,
        "model_kind": "farm_terminal_value_gbdt",
        "model_version": f"farm-val-{role}-{model_ver_tag}",
        "role": role,
        "target": "future_60s_creep_neutral_gold",
        "target_unit": "gold",
        "horizon_secs": 60,
        "clock_window_secs": [360, 1800],
        "illusion_multi_isolated": True,
        "illusion_multi_hero_ids": sorted(illusion_ids),
        "feature_dim": len(FARM_VALUE_FEATURE_NAMES),
        "feature_names": FARM_VALUE_FEATURE_NAMES,
        "base_score": base_score,
        "output_clip_range": [0.0, 1400.0],
        "c2_integration_notes": {
            "rust_tree_struct": "rosh_core::fog_model::GbdtTree",
            "planner_hook": "FarmRoutePlanner::end_position_potential (delta-centered terminal value bonus)",
            "live_proxy_mapping": {
                "local_enemy_pressure": "TacticalEngine::zone_danger(end_zone)",
                "hero_lh_per_min_norm": "clamp((self_hero.last_hits / max(clock/60, 1)) / 12.0, 0, 2.0)",
                "hero_nw_per_min_norm": "clamp((self_hero.gpm) / 700.0, 0, 2.0) or net_worth / max(clock/60, 1) / 700.0",
                "hero_past60_gold_norm": "rolling 60s last_hits*45 / 600.0 (or self_hero.gpm/600.0 fallback)",
                "ally_jungle_cleared_frac": "CampStateTracker cleared ally-side camps / total ally-side camps",
            },
        },
        "training_summary": {
            "objective": params["objective"],
            "num_trees": len(trees),
            "train_matches": len(train_mids),
            "val_matches": len(val_mids),
            "test_matches": len(test_mids),
            "train_windows": int(len(y_tr)),
            "val_windows": int(len(y_va)),
            "test_windows": int(len(y_te)),
            "isolated_illusion_windows": int(np.sum(~single_mask)),
            "val_metrics": va_metrics,
            "test_metrics": te_metrics,
            "oof_5fold_cv_metrics": oof_metrics,
            "oof_5fold_cv_pro_only_metrics": oof_pro_metrics,
            "spatial_only_test_metrics": sp_te_metrics,
            "parity_max_abs_diff_gold": round(max_diff, 6),
            "top_features_gain_share": top_feats,
        },
        "trees": trees,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"farm_value_{role}{args.out_suffix}_{TARGET_PATCH}.json"
    raw_json = json.dumps(artifact, separators=(",", ":"))
    model_path.write_text(raw_json, encoding="utf-8")
    size_kb = len(raw_json.encode("utf-8")) / 1024.0
    print(
        f"[{role.upper()}] Saved {model_path} ({size_kb:.1f} KB, {len(trees)} trees, "
        f"parity_max_diff={max_diff:.6f}g, elapsed={time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    parity_rows = []
    n_par = min(16, len(X_te))
    for i in range(n_par):
        parity_rows.append(
            {
                "features": [float(v) for v in X_te[i]],
                "lgb_pred": round(float(te_pred[i]), 5),
                "flat_pred": round(
                    float(
                        np.clip(
                            eval_flattened_trees(trees, X_te[i : i + 1], base_score=base_score)[0],
                            0.0,
                            1400.0,
                        )
                    ),
                    5,
                ),
            }
        )

    return {
        "role": role,
        "model_path": str(model_path),
        "size_kb": round(size_kb, 1),
        "train_match_ids": sorted(train_mids),
        "val_match_ids": sorted(val_mids),
        "test_match_ids": sorted(test_mids),
        "val_metrics": va_metrics,
        "test_metrics": te_metrics,
        "spatial_only_test_metrics": sp_te_metrics,
        "top_features_gain_share": top_feats,
        "_parity_rows": parity_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train 7.42a Pos 1 & Pos 2 LightGBM Terminal Value models.")
    parser.add_argument("--data-dir", type=Path, default=Path("tools/farm_model/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("tools/farm_model/artifacts"))
    parser.add_argument("--roster", type=Path, default=Path("tools/fog_model/pro_experts_roster.json"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--objective", choices=("auto", "huber", "regression"), default="auto")
    parser.add_argument("--num-boost-round", type=int, default=320)
    parser.add_argument("--lr", type=float, default=0.045)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--num-leaves", type=int, default=23)
    parser.add_argument("--min-child-samples", type=int, default=80)
    parser.add_argument("--colsample", type=float, default=0.80)
    parser.add_argument("--reg-alpha", type=float, default=2.0)
    parser.add_argument("--reg-lambda", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=742)
    parser.add_argument("--data-suffix", type=str, default="", help="Optional suffix for input npz (e.g. _zeroskew).")
    parser.add_argument("--out-suffix", type=str, default="", help="Optional suffix for output model json.")
    parser.add_argument("--model-tag", type=str, default="", help="Optional model version tag.")
    parser.add_argument("--locked-split", type=Path, default=None, help="Reuse exact locked split_manifest_7.42a.json.")
    parser.add_argument("--export-parity", type=Path, default=None, help="Optional JSON path for Rust-vs-Python parity vectors.")
    args = parser.parse_args()

    archetypes, _ = load_pro_experts_roster(args.roster)
    illusion_ids = sorted(archetypes.get("illusion_multi", set()))

    splits_manifest: Dict[str, Any] = {
        "patch": TARGET_PATCH,
        "pinned_heldout_excluded": sorted(PINNED_HELDOUT_MATCH_IDS),
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "roles": {},
    }
    parity_fixture: Dict[str, Any] = {"patch": TARGET_PATCH, "roles": {}}

    for role in ("pos1", "pos2"):
        npz_path = args.data_dir / f"farm_dataset_{role}{args.data_suffix}_{TARGET_PATCH}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Dataset not found: {npz_path}. Run extract_farm_dataset.py first.")
        res = train_role_model(role, npz_path, args.out_dir, illusion_ids, args)
        parity_fixture["roles"][role] = res.pop("_parity_rows", [])
        splits_manifest["roles"][role] = res

    if args.export_parity is not None:
        args.export_parity.parent.mkdir(parents=True, exist_ok=True)
        args.export_parity.write_text(json.dumps(parity_fixture), encoding="utf-8")
        print(f"[DONE] Saved Rust-vs-Python parity fixture -> {args.export_parity}", flush=True)

    if args.locked_split is None:
        split_path = args.out_dir / f"split_manifest_{TARGET_PATCH}.json"
        split_path.write_text(json.dumps(splits_manifest, indent=2), encoding="utf-8")
        print(f"\n[DONE] Saved deterministic match-level split manifest -> {split_path}", flush=True)
    else:
        print(f"\n[DONE] Kept locked split manifest untouched ({args.locked_split})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
