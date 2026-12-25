#!/usr/bin/env python3
"""Offline evaluation of 7.42a Pos 1 & Pos 2 Terminal Value GBDT JSON models on unseen Test matches.

Evaluates the exported pure-Rust-compatible JSON artifacts directly (zero LightGBM dependency at
inference time), verifying:
- Overall strictly unseen Test set MAE / RMSE / R^2 / Pearson / Spearman Rank,
- Strictly unseen Pro-only Test slice (`pro_experts` + `pro` tournament matches),
- Within-clock-bucket (2-min slice) and Within-trajectory Spearman Rank correlation (measuring
  pure spatial/state ranking quality independent of match-time scaling),
- Comparison against Constant, Clock+Level linear, and existing Rust `heuristic_end_potential` baselines,
- Hero archetype bucket breakdown (`ancient_stack`, `terrain_mobility`, `tempo_mid`, `other`),
- Dedicated isolated `illusion_multi` (`[12, 61, 82, 89, 109, 113]`) generalization audit,
- Per-hero breakdown for top evaluated test heroes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr

from common import (
    FARM_VALUE_FEATURE_NAMES,
    PINNED_HELDOUT_MATCH_IDS,
    TARGET_PATCH,
    eval_flattened_trees,
    hero_archetype_bucket,
    load_hero_display_names,
    load_pro_experts_roster,
)

IDX_CLOCK = FARM_VALUE_FEATURE_NAMES.index("clock_norm")
IDX_LEVEL = FARM_VALUE_FEATURE_NAMES.index("hero_level_norm")
IDX_HEUR_POT = FARM_VALUE_FEATURE_NAMES.index("heuristic_end_potential_norm")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    n = int(y_true.size)
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "pearson": None, "spearman": None}
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-6 else 0.0
    if n >= 3 and np.std(y_pred) > 1e-4 and np.std(y_true) > 1e-4:
        pr = float(pearsonr(y_true, y_pred).statistic)
        sr = float(spearmanr(y_true, y_pred).statistic)
        if np.isnan(pr):
            pr = 0.0
        if np.isnan(sr):
            sr = 0.0
    else:
        pr, sr = 0.0, 0.0
    return {
        "n": n,
        "y_mean": round(float(np.mean(y_true)), 1),
        "pred_mean": round(float(np.mean(y_pred)), 1),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "pearson": round(pr, 4),
        "spearman": round(sr, 4),
    }


def within_clock_spearman(clocks: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, bucket_secs: int = 120) -> float:
    """Mean Spearman rank correlation inside each 2-minute game-clock bucket (removes clock-trend)."""
    buckets = clocks // bucket_secs
    rhos: List[float] = []
    weights: List[int] = []
    for b in np.unique(buckets):
        m = buckets == b
        if int(np.sum(m)) >= 12 and np.std(y_pred[m]) > 1e-5 and np.std(y_true[m]) > 1e-5:
            r = float(spearmanr(y_true[m], y_pred[m]).statistic)
            if not np.isnan(r):
                rhos.append(r)
                weights.append(int(np.sum(m)))
    if not rhos:
        return 0.0
    return round(float(np.average(rhos, weights=weights)), 4)


def within_trajectory_spearman(
    match_ids: np.ndarray,
    teams: np.ndarray,
    hero_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[float, int]:
    """Mean Spearman rank correlation across states within the SAME unseen (match, team, hero)."""
    groups: Dict[tuple[int, int, int], List[int]] = defaultdict(list)
    for i in range(len(y_true)):
        groups[(int(match_ids[i]), int(teams[i]), int(hero_ids[i]))].append(i)
    rhos: List[float] = []
    for idxs in groups.values():
        if len(idxs) < 10:
            continue
        yt = y_true[idxs]
        yp = y_pred[idxs]
        if np.std(yt) > 1e-5 and np.std(yp) > 1e-5:
            r = float(spearmanr(yt, yp).statistic)
            if not np.isnan(r):
                rhos.append(r)
    if not rhos:
        return 0.0, 0
    return round(float(np.mean(rhos)), 4), len(rhos)


def fit_simple_linear_baseline(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, col_indices: List[int]) -> np.ndarray:
    A_tr = np.column_stack([np.ones(len(X_tr), dtype=np.float64), X_tr[:, col_indices].astype(np.float64)])
    A_te = np.column_stack([np.ones(len(X_te), dtype=np.float64), X_te[:, col_indices].astype(np.float64)])
    coef, *_ = np.linalg.lstsq(A_tr, y_tr.astype(np.float64), rcond=None)
    return (A_te @ coef).astype(np.float32)


def evaluate_role(
    role: str,
    npz_path: Path,
    model_path: Path,
    split_info: Dict[str, Any],
    archetypes: Dict[str, set[int]],
    hero_names: Dict[int, str],
) -> Dict[str, Any]:
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    if artifact.get("patch") != TARGET_PATCH:
        raise ValueError(f"Model {model_path} patch mismatch: {artifact.get('patch')!r}")
    if artifact.get("feature_names") != FARM_VALUE_FEATURE_NAMES:
        raise ValueError(f"Model {model_path} feature_names mismatch!")

    npz = np.load(npz_path, allow_pickle=False)
    X_all = npz["X"].astype(np.float32)
    y_all = npz["y_future60_gold"].astype(np.float32)
    clks_all = npz["clock"].astype(np.int32)
    mids_all = npz["match_id"].astype(np.int64)
    hids_all = npz["hero_id"].astype(np.int32)
    teams_all = npz["team"].astype(np.int8)
    tiers_all = npz["source_tier"].astype(np.int8)
    srcs_all = npz["match_source_code"].astype(np.int8)
    ill_all = npz["is_illusion_multi"].astype(np.int8)
    rem_all = npz["remote_gold_ratio"].astype(np.float32)

    train_mids = set(int(x) for x in split_info["train_match_ids"])
    val_mids = set(int(x) for x in split_info["val_match_ids"])
    test_mids = set(int(x) for x in split_info["test_match_ids"])

    # Strict zero-leakage assertions
    assert not (train_mids & test_mids), f"{role}: train/test match_id overlap!"
    assert not (val_mids & test_mids), f"{role}: val/test match_id overlap!"
    assert not ((train_mids | val_mids | test_mids) & PINNED_HELDOUT_MATCH_IDS), f"{role}: held-out leakage!"

    single_mask = ill_all == 0
    tr_mask = single_mask & np.isin(mids_all, list(train_mids))
    te_mask = single_mask & np.isin(mids_all, list(test_mids))

    X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
    X_te, y_te = X_all[te_mask], y_all[te_mask]
    clks_te = clks_all[te_mask]
    mids_te = mids_all[te_mask]
    hids_te = hids_all[te_mask]
    teams_te = teams_all[te_mask]
    tiers_te = tiers_all[te_mask]
    srcs_te = srcs_all[te_mask]

    # Run pure-Rust-identical JSON tree evaluator
    clip_lo, clip_hi = artifact.get("output_clip_range", [0.0, 1400.0])
    pred_te = np.clip(
        eval_flattened_trees(artifact["trees"], X_te, base_score=float(artifact["base_score"])),
        clip_lo,
        clip_hi,
    )

    # Baselines on identical unseen test set
    mean_pred = np.full_like(y_te, float(np.mean(y_tr)))
    heur_pred = fit_simple_linear_baseline(X_tr, y_tr, X_te, [IDX_HEUR_POT])
    clk_lvl_pred = fit_simple_linear_baseline(X_tr, y_tr, X_te, [IDX_CLOCK, IDX_LEVEL])
    clk_lvl_heur_pred = fit_simple_linear_baseline(X_tr, y_tr, X_te, [IDX_CLOCK, IDX_LEVEL, IDX_HEUR_POT])

    overall_m = compute_metrics(y_te, pred_te)
    overall_m["within_2m_clock_spearman"] = within_clock_spearman(clks_te, y_te, pred_te)
    wt_rho, wt_cnt = within_trajectory_spearman(mids_te, teams_te, hids_te, y_te, pred_te)
    overall_m["within_trajectory_spearman"] = wt_rho
    overall_m["within_trajectory_count"] = wt_cnt

    # Strictly unseen Pro-only Test slice (pro_experts + pro tournament matches: src_code >= 2)
    pro_te_mask = srcs_te >= 2
    pro_m = compute_metrics(y_te[pro_te_mask], pred_te[pro_te_mask])
    if int(np.sum(pro_te_mask)) > 0:
        pro_m["unique_pro_test_matches"] = int(len(np.unique(mids_te[pro_te_mask])))
        pro_m["within_2m_clock_spearman"] = within_clock_spearman(
            clks_te[pro_te_mask], y_te[pro_te_mask], pred_te[pro_te_mask]
        )
        p_wt_rho, p_wt_cnt = within_trajectory_spearman(
            mids_te[pro_te_mask], teams_te[pro_te_mask], hids_te[pro_te_mask], y_te[pro_te_mask], pred_te[pro_te_mask]
        )
        pro_m["within_trajectory_spearman"] = p_wt_rho
        pro_m["within_trajectory_count"] = p_wt_cnt

    # Curated Pro-Expert unseen test slice (tiers >= 2)
    exp_te_mask = tiers_te >= 2
    exp_m = compute_metrics(y_te[exp_te_mask], pred_te[exp_te_mask])
    if int(np.sum(exp_te_mask)) > 0:
        exp_m["unique_expert_test_matches"] = int(len(np.unique(mids_te[exp_te_mask])))

    # Baselines summary
    baselines = {
        "constant_mean": compute_metrics(y_te, mean_pred),
        "rust_heuristic_end_potential_linear": {
            **compute_metrics(y_te, heur_pred),
            "within_2m_clock_spearman": within_clock_spearman(clks_te, y_te, heur_pred),
        },
        "clock_level_linear": {
            **compute_metrics(y_te, clk_lvl_pred),
            "within_2m_clock_spearman": within_clock_spearman(clks_te, y_te, clk_lvl_pred),
        },
        "clock_level_plus_heuristic": {
            **compute_metrics(y_te, clk_lvl_heur_pred),
            "within_2m_clock_spearman": within_clock_spearman(clks_te, y_te, clk_lvl_heur_pred),
        },
    }

    # Hero archetype buckets on unseen single-body Test
    bucket_metrics: Dict[str, Any] = {}
    te_buckets = np.array([hero_archetype_bucket(int(h), archetypes) for h in hids_te])
    for bname in ("ancient_stack", "terrain_mobility", "tempo_mid", "other"):
        bm = te_buckets == bname
        if int(np.sum(bm)) > 0:
            bm_res = compute_metrics(y_te[bm], pred_te[bm])
            bm_res["unique_heroes"] = int(len(np.unique(hids_te[bm])))
            bm_res["within_2m_clock_spearman"] = within_clock_spearman(clks_te[bm], y_te[bm], pred_te[bm])
            bucket_metrics[bname] = bm_res

    # Dedicated audit of isolated illusion_multi windows (evaluated OOD with single-body model)
    ill_mask = ill_all == 1
    ill_audit: Dict[str, Any] = {"n": int(np.sum(ill_mask))}
    if int(np.sum(ill_mask)) > 0:
        pred_ill = np.clip(
            eval_flattened_trees(artifact["trees"], X_all[ill_mask], base_score=float(artifact["base_score"])),
            clip_lo,
            clip_hi,
        )
        ill_audit = {
            **compute_metrics(y_all[ill_mask], pred_ill),
            "unique_matches": int(len(np.unique(mids_all[ill_mask]))),
            "unique_heroes": [hero_names.get(int(h), str(int(h))) for h in sorted(np.unique(hids_all[ill_mask]))],
            "mean_remote_gold_ratio": round(float(np.mean(rem_all[ill_mask])), 4),
            "single_body_mean_remote_gold_ratio": round(float(np.mean(rem_all[te_mask])), 4),
            "bias_pred_minus_true": round(float(np.mean(pred_ill - y_all[ill_mask])), 2),
        }

    # Per-hero breakdown (heroes with >= 15 unseen test windows)
    per_hero: List[Dict[str, Any]] = []
    for hid in sorted(np.unique(hids_te)):
        hm = hids_te == hid
        cnt = int(np.sum(hm))
        if cnt < 15:
            continue
        hm_res = compute_metrics(y_te[hm], pred_te[hm])
        hm_res["hero_id"] = int(hid)
        hm_res["name"] = hero_names.get(int(hid), str(int(hid)))
        hm_res["archetype"] = hero_archetype_bucket(int(hid), archetypes)
        hm_res["matches"] = int(len(np.unique(mids_te[hm])))
        per_hero.append(hm_res)
    per_hero.sort(key=lambda r: r["n"], reverse=True)

    # Print crisp console report
    print(f"\n==================== EVAL {role.upper()} (STRICTLY UNSEEN TEST) ====================", flush=True)
    print(
        f"Overall Unseen Test ({len(test_mids)} matches, n={overall_m['n']:,}): "
        f"MAE={overall_m['mae']:.1f}g | RMSE={overall_m['rmse']:.1f}g | "
        f"R2={overall_m['r2']:.4f} | Spearman={overall_m['spearman']:.4f} | "
        f"Within-2m-Clock Spearman={overall_m['within_2m_clock_spearman']:.4f} | "
        f"Within-Traj Spearman={overall_m['within_trajectory_spearman']:.4f} ({wt_cnt} trajs)",
        flush=True,
    )
    if pro_m["n"] > 0:
        print(
            f"Unseen Pro-Only Test ({pro_m['unique_pro_test_matches']} pro matches, n={pro_m['n']:,}): "
            f"MAE={pro_m['mae']:.1f}g | RMSE={pro_m['rmse']:.1f}g | "
            f"R2={pro_m['r2']:.4f} | Spearman={pro_m['spearman']:.4f} | "
            f"Within-2m-Clock Spearman={pro_m['within_2m_clock_spearman']:.4f}",
            flush=True,
        )
    if exp_m["n"] > 0:
        print(
            f"Unseen Curated Pro-Expert Test ({exp_m['unique_expert_test_matches']} expert matches, n={exp_m['n']:,}): "
            f"MAE={exp_m['mae']:.1f}g | R2={exp_m['r2']:.4f} | Spearman={exp_m['spearman']:.4f}",
            flush=True,
        )
    print("Baselines vs GBDT:", flush=True)
    for bname, bm in baselines.items():
        print(
            f"  {bname:<36s}: MAE={bm['mae']:6.1f}g | R2={bm['r2']:7.4f} | Spearman={bm['spearman']:.4f}",
            flush=True,
        )
    print("Hero Archetype Buckets (Unseen Test):", flush=True)
    for bname, bm in bucket_metrics.items():
        print(
            f"  {bname:<18s} (n={bm['n']:4d}, heroes={bm['unique_heroes']:2d}): "
            f"MAE={bm['mae']:6.1f}g | R2={bm['r2']:7.4f} | Spearman={bm['spearman']:.4f} | "
            f"2m-Clock-Rho={bm['within_2m_clock_spearman']:.4f}",
            flush=True,
        )
    if ill_audit["n"] > 0:
        print(
            f"Isolated illusion_multi OOD Audit (n={ill_audit['n']:,}, heroes={ill_audit['unique_heroes']}): "
            f"MAE={ill_audit['mae']:.1f}g | R2={ill_audit['r2']:.4f} | Spearman={ill_audit['spearman']:.4f} | "
            f"bias={ill_audit['bias_pred_minus_true']:+.1f}g | "
            f"remote_gold_ratio={ill_audit['mean_remote_gold_ratio']:.3f} vs single={ill_audit['single_body_mean_remote_gold_ratio']:.3f}",
            flush=True,
        )
    if per_hero:
        print("Top Unseen Test Heroes:", flush=True)
        for hr in per_hero[:10]:
            print(
                f"  {hr['name']:<18s} [{hr['archetype']:<16s}] (n={hr['n']:3d}, {hr['matches']}m): "
                f"mean={hr['y_mean']:5.1f}g | MAE={hr['mae']:5.1f}g | R2={hr['r2']:6.3f} | Rho={hr['spearman']:.3f}",
                flush=True,
            )

    return {
        "role": role,
        "model_path": str(model_path),
        "overall_unseen_test": overall_m,
        "pro_only_unseen_test": pro_m,
        "curated_pro_expert_unseen_test": exp_m,
        "baselines": baselines,
        "hero_archetype_buckets": bucket_metrics,
        "isolated_illusion_multi_audit": ill_audit,
        "top_heroes_unseen_test": per_hero[:20],
        "top_features_gain_share": artifact.get("training_summary", {}).get("top_features_gain_share", []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 7.42a Pos 1 & Pos 2 Terminal Value GBDT JSON models.")
    parser.add_argument("--data-dir", type=Path, default=Path("tools/farm_model/data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("tools/farm_model/artifacts"))
    parser.add_argument("--roster", type=Path, default=Path("tools/fog_model/pro_experts_roster.json"))
    args = parser.parse_args()

    split_path = args.artifacts_dir / f"split_manifest_{TARGET_PATCH}.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {split_path}. Run train_farm_value.py first.")
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    archetypes, _ = load_pro_experts_roster(args.roster)
    hero_names = load_hero_display_names()

    eval_report: Dict[str, Any] = {
        "patch": TARGET_PATCH,
        "pinned_heldout_excluded": sorted(PINNED_HELDOUT_MATCH_IDS),
        "roles": {},
    }

    for role in ("pos1", "pos2"):
        npz_path = args.data_dir / f"farm_dataset_{role}_{TARGET_PATCH}.npz"
        model_path = args.artifacts_dir / f"farm_value_{role}_{TARGET_PATCH}.json"
        eval_report["roles"][role] = evaluate_role(
            role=role,
            npz_path=npz_path,
            model_path=model_path,
            split_info=split_manifest["roles"][role],
            archetypes=archetypes,
            hero_names=hero_names,
        )

    out_path = args.artifacts_dir / f"eval_report_{TARGET_PATCH}.json"
    out_path.write_text(json.dumps(eval_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved evaluation report -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
