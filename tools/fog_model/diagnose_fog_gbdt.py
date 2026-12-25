#!/usr/bin/env python3
"""Error-slicing diagnostic for the 7.42a Fog GBDT model (strictly on Validation split)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from train_fog_gbdt import (
    FEATURE_NAMES,
    N_ZONES,
    IDX_IS_LAST_SEEN,
    IDX_REACH_GATE,
    IDX_VISION_COV,
    blend_short_long,
    build_stage2_features,
    compute_ece,
    default_geom_path,
    group_softmax_with_logits,
    load_dataset,
    load_walk_adjacency,
)

SPLITS_PATH = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "splits_7.42a.json"


def _load_pinned_golden() -> set[int]:
    data = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    if data.get("patch") != "7.42a":
        raise ValueError(f"splits_7.42a.json patch mismatch: expected 7.42a, got {data.get('patch')}")
    ids = {int(x) for x in data["pinned_held_out_match_ids"]}
    if not ids:
        raise ValueError("splits_7.42a.json has empty pinned_held_out_match_ids")
    return ids


PINNED_GOLDEN = _load_pinned_golden()


def eval_trees_fast(trees: list[dict], X: np.ndarray) -> np.ndarray:
    """Fast branchless vectorized numpy tree evaluator (no per-step nonzero allocations)."""
    n = X.shape[0]
    if n == 0 or not trees:
        return np.zeros(n, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    rows = np.arange(n)
    for t in trees:
        nodes = t["nodes"]
        f_arr = np.array([nd["f"] for nd in nodes], dtype=np.int32)
        v_arr = np.array([nd["v"] for nd in nodes], dtype=np.float32)
        l_arr = np.array([nd.get("l", 0) for nd in nodes], dtype=np.int32)
        r_arr = np.array([nd.get("r", 0) for nd in nodes], dtype=np.int32)
        leaf_m = f_arr < 0
        f_safe = np.where(leaf_m, 0, f_arr)
        idx = np.zeros(n, dtype=np.int32)
        for _ in range(12):
            is_leaf = leaf_m[idx]
            if np.all(is_leaf):
                break
            x_val = X[rows, f_safe[idx]]
            nxt = np.where(x_val <= v_arr[idx], l_arr[idx], r_arr[idx])
            idx = np.where(is_leaf, idx, nxt)
        out += v_arr[idx]
    return out


def report_slice(label: str, mask: np.ndarray, probs: np.ndarray, y_true: np.ndarray) -> None:
    cnt = int(np.sum(mask))
    if cnt == 0:
        return
    p = probs[mask]
    y = y_true[mask]
    tz = np.argmax(y, axis=1)
    order = np.argsort(-p, axis=1)
    t1 = float(np.mean(order[:, 0] == tz) * 100.0)
    t2 = float(np.mean((order[:, 0] == tz) | (order[:, 1] == tz)) * 100.0)
    nll = float(-np.mean(np.log(np.clip(p[np.arange(cnt), tz], 1e-6, 1.0))))
    brier = float(np.mean(np.sum((p - y) ** 2, axis=1)))
    ece = compute_ece(p, y)
    print(f"  {label:<28} n={cnt:6d} | Top1={t1:5.1f}% | Top2={t2:5.1f}% | NLL={nll:.3f} | Brier={brier:.4f} | ECE={ece:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("data/replay_audit_v4/fog_features_7.42a_124m_v4.csv"))
    ap.add_argument("--geom", type=Path, default=default_geom_path())
    ap.add_argument("--model", type=Path, default=Path("assets/fog_gbdt_7.42a.json"))
    ap.add_argument("--val-ratio", type=float, default=0.16)
    ap.add_argument("--test-ratio", type=float, default=0.12)
    args = ap.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    walk_adj = load_walk_adjacency(args.geom)
    ds = load_dataset(args.csv)
    n_groups = ds["X"].shape[0] // N_ZONES
    g_match = ds["match_id"].reshape(n_groups, N_ZONES)[:, 0]
    g_side = ds["side"].reshape(n_groups, N_ZONES)[:, 0]
    g_clock = ds["clock"].reshape(n_groups, N_ZONES)[:, 0]
    g_bucket = ds["bucket"].reshape(n_groups, N_ZONES)[:, 0]
    g_miss = ds["missing_secs"].reshape(n_groups, N_ZONES)[:, 0]
    y_2d = ds["y_true"].reshape(n_groups, N_ZONES)
    X_3d = ds["X"].reshape(n_groups, N_ZONES, len(FEATURE_NAMES))

    unique_matches = np.sort(np.unique(g_match))
    n_m = len(unique_matches)
    manifest_path = args.csv.parent / "match_sources.json"
    match_sources = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    pinned_present = sorted(PINNED_GOLDEN & set(unique_matches.tolist()))
    remaining = [int(m) for m in unique_matches if int(m) not in PINNED_GOLDEN]
    divine_all = {int(m) for m in unique_matches if match_sources.get(str(int(m)), {}).get("source") == "divine"}
    if divine_all and len(divine_all) >= 10:
        rem_pro = [m for m in remaining if m not in divine_all]
        rem_div = [m for m in remaining if m in divine_all]
        n_val_pro = min(max(2, round((len(rem_pro) + len(pinned_present)) * args.val_ratio)), max(1, len(rem_pro) // 3))
        val_pro = set(rem_pro[len(rem_pro) - n_val_pro :])
        n_te_div = min(30, max(10, round(len(rem_div) * args.test_ratio)))
        pool_div = rem_div[: len(rem_div) - n_te_div]
        n_val_div = min(max(4, round(len(rem_div) * args.val_ratio)), max(1, len(pool_div) // 3))
        val_div = set(pool_div[len(pool_div) - n_val_div :])
        val_matches = val_pro | val_div
    else:
        target_test = max(len(pinned_present), max(2, round(n_m * args.test_ratio)))
        extra_test_n = max(0, target_test - len(pinned_present))
        pool = remaining[: len(remaining) - extra_test_n]
        n_val = min(max(2, round(n_m * args.val_ratio)), max(1, len(pool) // 3))
        val_matches = set(pool[len(pool) - n_val :])

    m_val_all = np.isin(g_match, list(val_matches))
    X_va_all = X_3d[m_val_all].reshape(-1, len(FEATURE_NAMES))
    ms_va_all = g_miss[m_val_all]
    bk_va_all = g_bucket[m_val_all]
    rg_all = X_3d[m_val_all, :, IDX_REACH_GATE]
    vc_all = X_3d[m_val_all, :, IDX_VISION_COV]

    base_s = float(model.get("base_score", 0.0))
    if model.get("long_trees"):
        lo, hi = model.get("split_blend_range") or [12.0, 18.0]
        G_va = X_3d[m_val_all].shape[0]
        raw_s = np.zeros((G_va, N_ZONES), dtype=np.float32)
        raw_l = np.zeros((G_va, N_ZONES), dtype=np.float32)
        m_sh = ms_va_all <= hi
        m_lg = ms_va_all >= lo
        if np.any(m_sh):
            raw_s[m_sh] = eval_trees_fast(model["trees"], X_3d[m_val_all][m_sh].reshape(-1, len(FEATURE_NAMES))).reshape(-1, N_ZONES) + base_s
        if np.any(m_lg):
            raw_l[m_lg] = eval_trees_fast(model["long_trees"], X_3d[m_val_all][m_lg].reshape(-1, len(FEATURE_NAMES))).reshape(-1, N_ZONES) + base_s
        raw_all = blend_short_long(raw_s, raw_l, ms_va_all, lo, hi)
    else:
        raw_all = eval_trees_fast(model["trees"], X_va_all).reshape(-1, N_ZONES) + base_s

    bt = tuple(model.get("bucket_temperatures") or [model["temperature"]] * 3)
    nvs = float(model.get("neg_vision_strength", 0.0))
    rglw = float(model.get("reach_gate_log_weight", 0.55))
    probs_all, logits_all = group_softmax_with_logits(raw_all, rg_all, vc_all, bk_va_all, bt, nvs, rglw)

    if model.get("stage2_trees"):
        S2_va, _ = build_stage2_features(
            g_match[m_val_all], g_side[m_val_all], g_clock[m_val_all],
            X_3d[m_val_all], probs_all, logits_all, walk_adj,
        )
        delta = eval_trees_fast(model["stage2_trees"], S2_va).reshape(-1, N_ZONES)
        s2_t = float(model.get("stage2_temperature", 1.0))
        fin = np.isfinite(logits_all)
        lg = np.where(fin, (logits_all + delta) / max(s2_t, 0.10), -np.inf)
        ml = np.max(np.where(fin, lg, -1e9), axis=1, keepdims=True)
        ex = np.where(fin, np.exp(np.clip(np.where(fin, lg - ml, -30.0), -30.0, 0.0)), 0.0)
        dn = np.sum(ex, axis=1, keepdims=True)
        probs_all = np.where(dn > 1e-9, ex / np.maximum(dn, 1e-9), 1.0 / N_ZONES).astype(np.float32)

    eval_mask = (ms_va_all >= 8.0) & (ms_va_all <= 40.0)
    probs = probs_all[eval_mask]
    y_va = y_2d[m_val_all][eval_mask]
    miss_va = ms_va_all[eval_mask]
    clk_va = g_clock[m_val_all][eval_mask]
    X3_va = X_3d[m_val_all][eval_mask]
    rg = rg_all[eval_mask]
    vc = vc_all[eval_mask]

    print(
        f"\n=== Validation Error Slicing ({len(val_matches)} matches, {len(probs):,} groups, "
        f"model={model['model_version']}) ==="
    )
    print(
        f"Temps={bt}, NegVis={nvs}, Trees={len(model['trees'])}, "
        f"Long={len(model.get('long_trees', []))}, Stage2={len(model.get('stage2_trees', []))}"
    )

    print("\n[1] By Missing Bucket:")
    report_slice("10s (8..15s)", (miss_va >= 8) & (miss_va < 15), probs, y_va)
    report_slice("20s (15..25s)", (miss_va >= 15) & (miss_va < 25), probs, y_va)
    report_slice("30s (25..40s)", (miss_va >= 25) & (miss_va <= 40), probs, y_va)

    print("\n[2] By Enemy Role:")
    for lbl, fname in [
        ("Pos 1 (Carry)", "role_is_carry"),
        ("Pos 2 (Mid)", "role_is_mid"),
        ("Pos 3 (Offlane)", "role_is_offlane"),
        ("Pos 4/5 (Support)", "role_is_support"),
    ]:
        report_slice(lbl, X3_va[:, 0, FEATURE_NAMES.index(fname)] > 0.5, probs, y_va)

    print("\n[3] By Game Phase:")
    report_slice("Laning (<8m)", clk_va < 480, probs, y_va)
    report_slice("Early-Mid (8..18m)", (clk_va >= 480) & (clk_va < 1080), probs, y_va)
    report_slice("Mid-Late (18..30m)", (clk_va >= 1080) & (clk_va < 1800), probs, y_va)
    report_slice("Late (>30m)", clk_va >= 1800, probs, y_va)

    print("\n[4] By Ground-Truth Movement Type:")
    tz = np.argmax(y_va, axis=1)
    ar = np.arange(len(tz))
    stayed = X3_va[ar, tz, IDX_IS_LAST_SEEN] > 0.5
    hop1 = X3_va[ar, tz, FEATURE_NAMES.index("graph_hops_is_1")] > 0.5
    tg = X3_va[ar, tz, FEATURE_NAMES.index("via_twin_gate_neighbor")] > 0.5
    tp = X3_va[ar, tz, FEATURE_NAMES.index("tp_shortcut_signal")] > 0.5
    resp = X3_va[:, 0, FEATURE_NAMES.index("just_respawned")] > 0.5
    gated_true = rg[ar, tz] <= 1e-4
    far_non_tp = (~stayed) & (~hop1) & (~tg) & (~tp)
    report_slice("Stayed in last_seen", stayed, probs, y_va)
    report_slice("Moved 1-hop neighbor", hop1, probs, y_va)
    report_slice("Moved via Twin Gate", tg, probs, y_va)
    report_slice("Moved via TP-shortcut", tp, probs, y_va)
    report_slice("Moved >=2 hops (walk)", far_non_tp, probs, y_va)
    report_slice("Just Respawned", resp, probs, y_va)
    print(f"  [!] True zone physically gated out (reach_gate<=1e-4): {int(np.sum(gated_true))} / {len(tz)} ({100.0*np.mean(gated_true):.2f}%)")
    report_slice("Cross-wing move (wd>0.6)", X3_va[ar, tz, FEATURE_NAMES.index("wing_delta_norm")] > 0.6, probs, y_va)


if __name__ == "__main__":
    main()
