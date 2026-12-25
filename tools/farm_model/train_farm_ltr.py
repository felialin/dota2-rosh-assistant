#!/usr/bin/env python3
"""Stage C3: Learning-to-Rank calibration of the 9 physical FarmRoutePlanner weights.

Strict zero-leakage guarantees:
- Reuses locked match-level split `tools/farm_model/artifacts/split_manifest_7.42a.json`.
- Asserts ZERO overlap with the 10 pinned CI held-out matches (`9162386948..9163695501`).
- Fits ONLY 9 physically interpretable weights (no overfit magic constants) using weighted
  listwise softmax cross-entropy (Plackett-Luce / Bradley-Terry) matching the exact utility
  formula inside `crates/rosh-core/src/farm_planner.rs::solve_td_optw_route`:

    S(c; w) = (base_gross_surv
               + lane_bonus * lane_term
               + (camp_mult - 1) * camp_term
               + (rune_mult - 1) * rune_term
               - danger_mult * death_cost_p
               - tp_and_sustain_cost) * exp(-t_mid / tau)
              + alpha_c2 * v_delta_c2 * exp(-end_elapsed / tau)

- Also runs a LightGBM LambdaRank diagnostic model strictly as an offline upper-bound reference.
- Exports validated `"patch": "7.42a"` `assets/farm_planner_weights_7.42a.json` and
  `tools/farm_model/artifacts/ltr_report_7.42a.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

from common import PINNED_HELDOUT_MATCH_IDS, TARGET_PATCH

LGB_RANK_FEATURES = [
    "base_gross_surv",
    "death_cost_p",
    "tp_and_sustain_cost",
    "lane_term",
    "camp_term",
    "rune_term",
    "v_delta_c2",
    "heur_end_pot",
    "t_mid_secs",
    "end_elapsed_secs",
    "travel_secs",
    "wait_secs",
    "clear_secs",
    "p_die",
    "risk_score",
    "is_lane_wave",
    "is_tower_threat",
    "is_camp",
    "is_ancient",
    "is_stack",
    "is_rune",
    "is_obj",
    "via_tp",
    "via_twin_gate",
    "is_next_minute",
    "is_enemy_territory",
]


def load_role_queries(
    csv_path: Path,
) -> Dict[str, List[Dict[str, Any]]]:
    """Loads candidate CSV grouped by `(role, query_id)`."""
    by_role_q: Dict[str, Dict[int, List[Dict[str, float]]]] = {"pos1": defaultdict(list), "pos2": defaultdict(list)}
    meta_q: Dict[int, Tuple[str, int, int, float, int]] = {}

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mid = int(row["match_id"])
            if mid in PINNED_HELDOUT_MATCH_IDS:
                raise RuntimeError(f"CRITICAL LEAKAGE: held-out match {mid} found in LTR CSV!")
            role = "pos1" if int(row["role_code"]) == 1 else "pos2"
            qid = int(row["query_id"])
            rec = {
                "is_pos_exact": float(row["is_pos_exact"]),
                "is_pos_zone": float(row["is_pos_zone"]),
                "base_gross_surv": float(row["base_gross_surv"]),
                "death_cost_p": float(row["death_cost_p"]),
                "tp_and_sustain_cost": float(row["tp_and_sustain_cost"]),
                "lane_term": float(row["lane_term"]),
                "camp_term": float(row["camp_term"]),
                "rune_term": float(row["rune_term"]),
                "v_delta_c2": float(row["v_delta_c2"]),
                "heur_end_pot": float(row["heur_end_pot"]),
                "t_mid_secs": float(row["t_mid_secs"]),
                "end_elapsed_secs": float(row["end_elapsed_secs"]),
                "travel_secs": float(row["travel_secs"]),
                "wait_secs": float(row["wait_secs"]),
                "clear_secs": float(row["clear_secs"]),
                "p_die": float(row["p_die"]),
                "risk_score": float(row["risk_score"]),
                "is_lane_wave": float(row["is_lane_wave"]),
                "is_tower_threat": float(row["is_tower_threat"]),
                "is_camp": float(row["is_camp"]),
                "is_ancient": float(row["is_ancient"]),
                "is_stack": float(row["is_stack"]),
                "is_rune": float(row["is_rune"]),
                "is_obj": float(row["is_obj"]),
                "via_tp": float(row["via_tp"]),
                "via_twin_gate": float(row["via_twin_gate"]),
                "is_next_minute": float(row["is_next_minute"]),
                "is_enemy_territory": float(row["is_enemy_territory"]),
            }
            by_role_q[role][qid].append(rec)
            if qid not in meta_q:
                meta_q[qid] = (
                    role,
                    mid,
                    int(row["match_source_code"]),
                    float(row["sample_weight"]),
                    int(row["source_tier"]),
                )

    out: Dict[str, List[Dict[str, Any]]] = {"pos1": [], "pos2": []}
    for role in ("pos1", "pos2"):
        for qid in sorted(by_role_q[role].keys()):
            rows = by_role_q[role][qid]
            if len(rows) < 2:
                continue
            y_ex = np.array([r["is_pos_exact"] for r in rows], dtype=np.float32)
            if np.sum(y_ex) < 0.5:
                continue
            _, mid, src, w, tier = meta_q[qid]
            out[role].append(
                {
                    "qid": qid,
                    "match_id": mid,
                    "match_source_code": src,
                    "weight": w,
                    "source_tier": tier,
                    "y_exact": y_ex,
                    "y_zone": np.array([r["is_pos_zone"] for r in rows], dtype=np.float32),
                    "base_gross": np.array([r["base_gross_surv"] for r in rows], dtype=np.float64),
                    "death_p": np.array([r["death_cost_p"] for r in rows], dtype=np.float64),
                    "tp_sus": np.array([r["tp_and_sustain_cost"] for r in rows], dtype=np.float64),
                    "lane_term": np.array([r["lane_term"] for r in rows], dtype=np.float64),
                    "camp_term": np.array([r["camp_term"] for r in rows], dtype=np.float64),
                    "rune_term": np.array([r["rune_term"] for r in rows], dtype=np.float64),
                    "v_delta": np.array([r["v_delta_c2"] for r in rows], dtype=np.float64),
                    "heur_pot": np.array([r["heur_end_pot"] for r in rows], dtype=np.float64),
                    "t_mid": np.array([r["t_mid_secs"] for r in rows], dtype=np.float64),
                    "t_end": np.array([r["end_elapsed_secs"] for r in rows], dtype=np.float64),
                    "X_lgb": np.array([[r[k] for k in LGB_RANK_FEATURES] for r in rows], dtype=np.float32),
                }
            )
    return out


def pack_flat(queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Packs variable-length queries into contiguous flat arrays for ultra-fast vectorized NLL."""
    offsets = [0]
    for q in queries:
        offsets.append(offsets[-1] + len(q["y_exact"]))
    n_q = len(queries)
    n_rows = offsets[-1]
    q_idx = np.zeros(n_rows, dtype=np.int32)
    q_w = np.array([q["weight"] for q in queries], dtype=np.float64)
    q_w /= max(float(np.mean(q_w)), 1e-9)
    pos_idx = np.zeros(n_q, dtype=np.int32)
    for i, q in enumerate(queries):
        s, e = offsets[i], offsets[i + 1]
        q_idx[s:e] = i
        pos_idx[i] = s + int(np.argmax(q["y_exact"]))
    def cat(k: str) -> np.ndarray:
        return np.concatenate([q[k] for q in queries]) if queries else np.zeros(0, dtype=np.float64)
    return {
        "n_q": n_q,
        "offsets": np.array(offsets, dtype=np.int32),
        "q_idx": q_idx,
        "q_w": q_w,
        "pos_idx": pos_idx,
        "base_gross": cat("base_gross"),
        "death_p": cat("death_p"),
        "tp_sus": cat("tp_sus"),
        "lane_term": cat("lane_term"),
        "camp_term": cat("camp_term"),
        "rune_term": cat("rune_term"),
        "v_delta": cat("v_delta"),
        "heur_pot": cat("heur_pot"),
        "t_mid": cat("t_mid"),
        "t_end": cat("t_end"),
        "y_exact": cat("y_exact"),
        "y_zone": cat("y_zone"),
    }


def score_flat(pack: Dict[str, Any], params: np.ndarray, is_pos2: bool, use_heur_when_zero_c2: bool = False) -> np.ndarray:
    """params = [alpha_c2, lane_bonus, camp_mult, rune_mult, danger_mult, tau_secs, log_beta]"""
    alpha_c2, lane_bonus, camp_mult, rune_mult, danger_mult, tau, _ = params
    disc_mid = np.exp(-pack["t_mid"] / tau)
    disc_end = np.exp(-pack["t_end"] / tau)
    rune_eff = (rune_mult - 1.0) if is_pos2 else 0.0
    raw = (
        pack["base_gross"]
        + lane_bonus * pack["lane_term"]
        + (camp_mult - 1.0) * pack["camp_term"]
        + rune_eff * pack["rune_term"]
        - danger_mult * pack["death_p"]
        - pack["tp_sus"]
    ) * disc_mid
    if use_heur_when_zero_c2 and alpha_c2 <= 1e-6:
        return raw + pack["heur_pot"]
    term_bonus = np.clip(alpha_c2 * pack["v_delta"] * disc_end, -180.0, 180.0)
    return raw + term_bonus


def listwise_nll(pack: Dict[str, Any], scores: np.ndarray, beta: float) -> float:
    logits = beta * scores
    starts = pack["offsets"][:-1]
    q_idx = pack["q_idx"]
    m_q = np.maximum.reduceat(logits, starts)
    exp_shifted = np.exp(logits - m_q[q_idx])
    sum_exp = np.add.reduceat(exp_shifted, starts)
    lse = m_q + np.log(np.maximum(sum_exp, 1e-30))
    nll_q = lse - logits[pack["pos_idx"]]
    return float(np.mean(pack["q_w"] * nll_q))


def eval_ranking(queries: List[Dict[str, Any]], scores: np.ndarray) -> Dict[str, Any]:
    if not queries:
        return {"queries": 0, "top1_exact_pct": 0.0, "top2_exact_pct": 0.0, "top1_zone_pct": 0.0, "mrr": 0.0, "ndcg3": 0.0}
    offsets = [0]
    for q in queries:
        offsets.append(offsets[-1] + len(q["y_exact"]))
    t1_ex = 0
    t2_ex = 0
    t1_z = 0
    mrr_sum = 0.0
    ndcg3_sum = 0.0
    for i, q in enumerate(queries):
        s, e = offsets[i], offsets[i + 1]
        order = np.argsort(-scores[s:e], kind="mergesort")
        y_ex = q["y_exact"]
        y_z = q["y_zone"]
        if y_ex[order[0]] > 0.5:
            t1_ex += 1
        if np.any(y_ex[order[:2]] > 0.5):
            t2_ex += 1
        if y_z[order[0]] > 0.5:
            t1_z += 1
        pos_rank = int(np.argmax(y_ex[order])) + 1
        mrr_sum += 1.0 / pos_rank
        if pos_rank <= 3:
            ndcg3_sum += 1.0 / np.log2(pos_rank + 1.0)
    n = len(queries)
    return {
        "queries": n,
        "top1_exact_pct": round(100.0 * t1_ex / n, 2),
        "top2_exact_pct": round(100.0 * t2_ex / n, 2),
        "top1_zone_pct": round(100.0 * t1_z / n, 2),
        "mrr": round(mrr_sum / n, 4),
        "ndcg3": round(ndcg3_sum / n, 4),
    }


def fit_physical_role_weights(
    role: str,
    tr_q: List[Dict[str, Any]],
    va_q: List[Dict[str, Any]],
    te_q: List[Dict[str, Any]],
) -> Dict[str, Any]:
    is_pos2 = role == "pos2"
    p_tr = pack_flat(tr_q)
    p_va = pack_flat(va_q)
    p_te = pack_flat(te_q)

    # Prior center = physical baseline B
    # [alpha_c2, lane_bonus, camp_mult, rune_mult, danger_mult, tau_secs, log_beta]
    bounds = [
        (0.0, 1.25),   # alpha_c2
        (-30.0, 75.0), # lane_bonus
        (0.70, 1.40),  # camp_mult
        (0.60, 1.85) if is_pos2 else (1.0, 1.0),  # mid_rune_mult (Pos 2 only)
        (0.85, 1.90),  # danger_aversion_mult (never lower safety below 0.85!)
        (20.0, 80.0),  # time_discount_tau_secs (aligned with PlannerWeights::validate >= 20.0)
        (-8.0, -1.5),  # log_beta (softmax inverse temp in gold^-1)
    ]
    x0 = np.array([0.25, 0.0, 1.0, 1.0, 1.0, 35.0, -4.4], dtype=np.float64)

    # Select L2 shrinkage strength strictly on Val NLL (zero Test peeking!)
    best_res = None
    best_va_nll = 1e9
    best_reg = 0.0
    for reg in (0.0, 2e-4, 1e-3, 5e-3, 2e-2):
        def loss_fn(params: np.ndarray) -> float:
            beta = float(np.exp(params[6]))
            sc = score_flat(p_tr, params, is_pos2)
            nll = listwise_nll(p_tr, sc, beta)
            alpha_c2, lane_bonus, camp_mult, rune_mult, danger_mult, tau, _ = params
            pen = reg * (
                (alpha_c2 - 0.0) ** 2 * 1.0
                + (lane_bonus / 30.0) ** 2
                + ((camp_mult - 1.0) / 0.20) ** 2
                + ((rune_mult - 1.0) / 0.25) ** 2
                + ((danger_mult - 1.0) / 0.30) ** 2
                + ((tau - 45.0) / 20.0) ** 2
            )
            return nll + pen

        res = minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 160})
        beta_v = float(np.exp(res.x[6]))
        va_nll = listwise_nll(p_va, score_flat(p_va, res.x, is_pos2), beta_v)
        print(
            f"  [{role.upper()} VAL] reg={reg:.2f} alpha={res.x[0]:.3f} lane={res.x[1]:+.1f} "
            f"camp={res.x[2]:.3f} rune={res.x[3]:.3f} danger={res.x[4]:.3f} tau={res.x[5]:.1f} "
            f"-> Val NLL={va_nll:.4f}",
            flush=True,
        )
        if va_nll < best_va_nll:
            best_va_nll = va_nll
            best_res = res
            best_reg = reg

    assert best_res is not None
    wp = best_res.x

    # Baseline B (alpha=0 + heuristic pot), C2 Only (alpha=0.35), C2+C3 LTR on unseen Test
    base_p = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 45.0, wp[6]], dtype=np.float64)
    c2_p = np.array([0.35, 0.0, 1.0, 1.0, 1.0, 45.0, wp[6]], dtype=np.float64)

    m_base = eval_ranking(te_q, score_flat(p_te, base_p, is_pos2, use_heur_when_zero_c2=True))
    m_c2 = eval_ranking(te_q, score_flat(p_te, c2_p, is_pos2))
    m_ltr = eval_ranking(te_q, score_flat(p_te, wp, is_pos2))

    # Pro-Only Unseen Test slice
    pro_te_q = [q for q in te_q if q["match_source_code"] >= 2]
    p_pro_te = pack_flat(pro_te_q)
    m_base_pro = eval_ranking(pro_te_q, score_flat(p_pro_te, base_p, is_pos2, use_heur_when_zero_c2=True)) if pro_te_q else {}
    m_ltr_pro = eval_ranking(pro_te_q, score_flat(p_pro_te, wp, is_pos2)) if pro_te_q else {}

    # Diagnostic LightGBM LambdaRank (nonlinear upper bound reference ONLY; never deployed as magic black-box)
    X_tr = np.concatenate([q["X_lgb"] for q in tr_q], axis=0)
    y_tr = np.concatenate([q["y_exact"] for q in tr_q], axis=0).astype(np.int32)
    g_tr = [len(q["y_exact"]) for q in tr_q]
    w_tr = np.concatenate([np.full(len(q["y_exact"]), q["weight"], dtype=np.float32) for q in tr_q])
    w_tr /= max(float(np.mean(w_tr)), 1e-6)

    X_va = np.concatenate([q["X_lgb"] for q in va_q], axis=0)
    y_va = np.concatenate([q["y_exact"] for q in va_q], axis=0).astype(np.int32)
    g_va = [len(q["y_exact"]) for q in va_q]
    X_te = np.concatenate([q["X_lgb"] for q in te_q], axis=0)

    dtr = lgb.Dataset(X_tr, label=y_tr, group=g_tr, weight=w_tr, feature_name=LGB_RANK_FEATURES, free_raw_data=False)
    dva = lgb.Dataset(X_va, label=y_va, group=g_va, reference=dtr, free_raw_data=False)
    ranker = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 3],
            "learning_rate": 0.04,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 120,
            "colsample_bytree": 0.80,
            "reg_lambda": 30.0,
            "verbose": -1,
            "seed": 742,
        },
        dtr,
        num_boost_round=200,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    m_lgb = eval_ranking(te_q, ranker.predict(X_te, num_iteration=ranker.best_iteration))

    print(
        f"\n[{role.upper()} UNSEEN TEST RANKING] ({len(te_q)} queries, pro={len(pro_te_q)})\n"
        f"  B Baseline (heur)  : T1={m_base['top1_exact_pct']:5.1f}% T2={m_base['top2_exact_pct']:5.1f}% Z1={m_base['top1_zone_pct']:5.1f}% MRR={m_base['mrr']:.4f}\n"
        f"  C2 GBDT Only (0.35): T1={m_c2['top1_exact_pct']:5.1f}% T2={m_c2['top2_exact_pct']:5.1f}% Z1={m_c2['top1_zone_pct']:5.1f}% MRR={m_c2['mrr']:.4f}\n"
        f"  C2+C3 Phys LTR (9p): T1={m_ltr['top1_exact_pct']:5.1f}% T2={m_ltr['top2_exact_pct']:5.1f}% Z1={m_ltr['top1_zone_pct']:5.1f}% MRR={m_ltr['mrr']:.4f}\n"
        f"  LambdaRank (diag)  : T1={m_lgb['top1_exact_pct']:5.1f}% T2={m_lgb['top2_exact_pct']:5.1f}% Z1={m_lgb['top1_zone_pct']:5.1f}% MRR={m_lgb['mrr']:.4f}",
        flush=True,
    )

    return {
        "role": role,
        "selected_l2_reg": best_reg,
        "val_nll": round(best_va_nll, 4),
        "weights": {
            "alpha_c2": round(float(wp[0]), 4),
            "lane_wave_bonus": round(float(wp[1]), 2),
            "camp_gold_mult": round(float(wp[2]), 4),
            "mid_rune_mult": round(float(wp[3]), 4),
            "danger_aversion_mult": round(float(wp[4]), 4),
            "time_discount_tau_secs": round(float(wp[5]), 2),
            "softmax_beta": round(float(np.exp(wp[6])), 5),
        },
        "train_queries": len(tr_q),
        "val_queries": len(va_q),
        "test_queries": len(te_q),
        "unseen_test_metrics": {
            "B_Baseline_heuristic": m_base,
            "C2_GBDT_Only_0.35": m_c2,
            "C2_plus_C3_Physical_LTR": m_ltr,
            "LambdaRank_Diagnostic_Ceiling": m_lgb,
        },
        "pro_only_unseen_test_metrics": {
            "B_Baseline_heuristic": m_base_pro,
            "C2_plus_C3_Physical_LTR": m_ltr_pro,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate physical FarmRoutePlanner weights via LTR.")
    parser.add_argument("--ltr-csv", type=Path, default=Path("tools/farm_model/data/farm_ltr_candidates_7.42a.csv"))
    parser.add_argument("--split-manifest", type=Path, default=Path("tools/farm_model/artifacts/split_manifest_7.42a.json"))
    parser.add_argument("--out-weights", type=Path, default=Path("assets/farm_planner_weights_7.42a.json"))
    parser.add_argument("--out-report", type=Path, default=Path("tools/farm_model/artifacts/ltr_report_7.42a.json"))
    args = parser.parse_args()

    split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    if split.get("patch") != TARGET_PATCH:
        raise ValueError(f"Split manifest patch mismatch: {split.get('patch')!r}")

    all_q = load_role_queries(args.ltr_csv)
    role_reports: Dict[str, Any] = {}
    for role in ("pos1", "pos2"):
        rinfo = split["roles"][role]
        tr_m = set(int(x) for x in rinfo["train_match_ids"])
        va_m = set(int(x) for x in rinfo["val_match_ids"])
        te_m = set(int(x) for x in rinfo["test_match_ids"])
        assert not ((tr_m | va_m | te_m) & PINNED_HELDOUT_MATCH_IDS)
        tr_q = [q for q in all_q[role] if q["match_id"] in tr_m]
        va_q = [q for q in all_q[role] if q["match_id"] in va_m]
        te_q = [q for q in all_q[role] if q["match_id"] in te_m]
        print(
            f"\n=== C3 LTR CALIBRATION: {role.upper()} (train={len(tr_q)}q/{len(tr_m)}m, "
            f"val={len(va_q)}q/{len(va_m)}m, test={len(te_q)}q/{len(te_m)}m) ===",
            flush=True,
        )
        role_reports[role] = fit_physical_role_weights(role, tr_q, va_q, te_q)

    w1 = role_reports["pos1"]["weights"]
    w2 = role_reports["pos2"]["weights"]
    # Pool shared global physical scalars (danger_aversion_mult & tau) cleanly by weighted average
    # clamped within rosh-core PlannerWeights::validate() bounds
    n1 = max(role_reports["pos1"]["train_queries"], 1)
    n2 = max(role_reports["pos2"]["train_queries"], 1)
    danger_pooled = round(max(0.85, min(2.0, (n1 * w1["danger_aversion_mult"] + n2 * w2["danger_aversion_mult"]) / (n1 + n2))), 4)
    tau_pooled = round(max(20.0, min(90.0, (n1 * w1["time_discount_tau_secs"] + n2 * w2["time_discount_tau_secs"]) / (n1 + n2))), 2)

    weights_artifact = {
        "schema_version": 1,
        "patch": TARGET_PATCH,
        "calibration_stage": "c3_listwise_softmax_ltr_7.42a",
        "alpha_c2_pos1": round(max(0.0, min(1.5, w1["alpha_c2"])), 4),
        "alpha_c2_pos2": round(max(0.0, min(1.5, w2["alpha_c2"])), 4),
        "lane_wave_bonus_pos1": round(max(-40.0, min(80.0, w1["lane_wave_bonus"])), 2),
        "lane_wave_bonus_pos2": round(max(-40.0, min(80.0, w2["lane_wave_bonus"])), 2),
        "camp_gold_mult_pos1": round(max(0.65, min(1.45, w1["camp_gold_mult"])), 4),
        "camp_gold_mult_pos2": round(max(0.65, min(1.45, w2["camp_gold_mult"])), 4),
        "mid_rune_mult": round(max(0.50, min(2.00, w2["mid_rune_mult"])), 4),
        "danger_aversion_mult": danger_pooled,
        "time_discount_tau_secs": tau_pooled,
    }
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    args.out_weights.write_text(json.dumps(weights_artifact, indent=2) + "\n", encoding="utf-8")

    report = {
        "patch": TARGET_PATCH,
        "pinned_heldout_excluded": sorted(PINNED_HELDOUT_MATCH_IDS),
        "exported_weights": weights_artifact,
        "roles": role_reports,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved calibrated weights -> {args.out_weights}\n[DONE] Saved LTR report -> {args.out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
