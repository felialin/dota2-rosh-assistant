"""Visual Lab ③: Interactive single-file A/B visual diff workbench for 7.42a Minimap CV.

Compares two ONNX detector/encoder configurations frame-by-frame against a labeled
Dota 2 `7.42a` manifest (or unseen synthetic `7.42a` scenes via `self-test`) and emits
a self-contained interactive HTML report (`minimap_diff.html`, zero external CDN).

Reuses ONNX inference, Hungarian 1-to-1 roster assignment, scoring, hero lookup, and
7.42a FP landmark attribution directly from `benchmark_real.py`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from benchmark_real import (
    MapGeometry742a,
    OnnxMinimapRunner,
    TARGET_DOTA_PATCH,
    accumulate,
    classify_fp_peak,
    load_hero_name_lookup,
    new_bucket,
    score_predictions,
    summarize_bucket,
)
from synth import (
    IMG_SIZE,
    STRIDE,
    VpkAssetBank,
    default_data_dir,
    synthesize_minimap_scene,
)


DEFAULT_ENC_ONNX = Path("assets/models/icon_encoder.onnx")
DEFAULT_DET_ONNX = Path("assets/models/minimap_detector.onnx")


def _encode_png_data_uri(img_rgb_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb_u8, mode="RGB").save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _hero_label(hid: int, names_by_id: Dict[int, str]) -> str:
    return names_by_id.get(int(hid), f"Hero#{int(hid)}")


def _frame_prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / max(1, tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / max(1, tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else (1.0 if (tp == 0 and fp == 0 and fn == 0) else 0.0)
    return round(p * 100.0, 2), round(r * 100.0, 2), round(f1 * 100.0, 2)


def _analyze_side(
    runner: OnnxMinimapRunner,
    geom: MapGeometry742a,
    names_by_id: Dict[int, str],
    frame_rgb_f32: np.ndarray,
    backdrop_rgb: Optional[np.ndarray],
    gt_items: Sequence[Dict[str, Any]],
    roster: Sequence[int],
    simple_bg: bool,
    det_thresh: float,
    cos_thresh: float,
    joint_thresh: float,
    match_radius_px: float,
    residual_override_u8: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    peaks, preds, raw_out = runner.predict_frame_detailed(
        frame_rgb_f32,
        roster,
        simple_bg=simple_bg,
        det_thresh=det_thresh,
        cos_thresh=cos_thresh,
        joint_thresh=joint_thresh,
        residual_override_u8=residual_override_u8,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    sc = score_predictions(gt_items, peaks, preds, match_radius_px=match_radius_px)

    hm = 1.0 / (1.0 + np.exp(-np.clip(raw_out[0], -20.0, 20.0)))

    # 1. Raw detector peak matching (exact mirror of benchmark_real.score_predictions)
    used_gt_det: Dict[int, Tuple[int, float]] = {}
    det_peaks: List[Dict[str, Any]] = []
    for pi, (pcx, pcy, psz, ds) in enumerate(peaks):
        best_i = -1
        best_d = match_radius_px
        for gi, gt in enumerate(gt_items):
            if gi in used_gt_det:
                continue
            d = math.hypot(pcx - float(gt["cx"]), pcy - float(gt["cy"]))
            if d <= best_d:
                best_d = d
                best_i = gi
        if best_i >= 0:
            used_gt_det[best_i] = (pi, best_d)
            gt_obj = gt_items[best_i]
            hid = int(gt_obj["hero_id"])
            det_peaks.append(
                {
                    "cx": round(float(pcx), 2),
                    "cy": round(float(pcy), 2),
                    "icon_px": round(float(psz), 2),
                    "det_score": round(float(ds), 4),
                    "status": "tp",
                    "gt_idx": best_i,
                    "gt_hero_id": hid,
                    "gt_hero_name": _hero_label(hid, names_by_id),
                    "err_px": round(float(best_d), 2),
                }
            )
        else:
            cat, meta = classify_fp_peak(frame_rgb_f32, backdrop_rgb, geom, gt_items, pcx, pcy)
            det_peaks.append(
                {
                    "cx": round(float(pcx), 2),
                    "cy": round(float(pcy), 2),
                    "icon_px": round(float(psz), 2),
                    "det_score": round(float(ds), 4),
                    "status": "fp",
                    "category": cat,
                    "landmark": meta["landmark"],
                    "diff": meta["diff"],
                    "d_hero": meta["d_hero"],
                }
            )

    det_fn_list: List[Dict[str, Any]] = []
    for gi, gt in enumerate(gt_items):
        if gi in used_gt_det:
            continue
        hid = int(gt["hero_id"])
        gx, gy = float(gt["cx"]), float(gt["cy"])
        cell_x = int(np.clip(math.floor(gx / STRIDE), 0, hm.shape[1] - 1))
        cell_y = int(np.clip(math.floor(gy / STRIDE), 0, hm.shape[0] - 1))
        hm_3x3 = float(hm[max(0, cell_y - 1) : cell_y + 2, max(0, cell_x - 1) : cell_x + 2].max())
        det_fn_list.append(
            {
                "gt_idx": gi,
                "hero_id": hid,
                "hero_name": _hero_label(hid, names_by_id),
                "cx": round(gx, 2),
                "cy": round(gy, 2),
                "icon_px": round(float(gt.get("icon_px", 22.0)), 2),
                "occluded": bool(gt.get("occluded", False)),
                "hm_3x3": round(hm_3x3, 4),
                "reason": "low_hm" if hm_3x3 < det_thresh else "clump_merge_nms",
            }
        )

    assert sum(1 for p in det_peaks if p["status"] == "tp") == sc["det_tp"]
    assert sum(1 for p in det_peaks if p["status"] == "fp") == sc["det_fp"]
    assert len(det_fn_list) == sc["det_fn"]

    # 2. End-to-End Hero identity classification (exact parity with score_predictions)
    pred_by_hid = {int(p["hero_id"]): p for p in preds}
    gt_by_hid = {int(g["hero_id"]): g for g in gt_items}
    gt_idx_by_hid = {int(g["hero_id"]): gi for gi, g in enumerate(gt_items)}

    tp_hids = set()
    e2e_tp: List[Dict[str, Any]] = []
    for hid, gt in gt_by_hid.items():
        pr = pred_by_hid.get(hid)
        if pr is not None:
            d = math.hypot(float(pr["cx"]) - float(gt["cx"]), float(pr["cy"]) - float(gt["cy"]))
            if d <= match_radius_px:
                tp_hids.add(hid)
                e2e_tp.append(
                    {
                        "hero_id": hid,
                        "hero_name": _hero_label(hid, names_by_id),
                        "cx": round(float(pr["cx"]), 2),
                        "cy": round(float(pr["cy"]), 2),
                        "gt_cx": round(float(gt["cx"]), 2),
                        "gt_cy": round(float(gt["cy"]), 2),
                        "icon_px": round(float(pr["icon_px"]), 2),
                        "det_score": round(float(pr["det_score"]), 4),
                        "cos_sim": round(float(pr["cos_sim"]), 4),
                        "joint": round(float(pr["joint"]), 4),
                        "err_px": round(float(d), 2),
                        "occluded": bool(gt.get("occluded", False)),
                    }
                )

    e2e_fp: List[Dict[str, Any]] = []
    swap_by_gt_hid: Dict[int, Dict[str, Any]] = {}
    id_swap_count = 0
    misloc_count = 0
    spurious_count = 0
    for hid, pr in pred_by_hid.items():
        if hid in tp_hids:
            continue
        px, py = float(pr["cx"]), float(pr["cy"])
        # Check if this prediction landed on top of a DIFFERENT GT hero (ID错配)
        candidates: List[Tuple[int, float, int, Dict[str, Any]]] = []
        for g_hid, gt in gt_by_hid.items():
            if g_hid == hid:
                continue
            d = math.hypot(px - float(gt["cx"]), py - float(gt["cy"]))
            if d <= match_radius_px:
                # Prefer unmatched (FN) GT hero as swap target
                prio = 0 if g_hid not in tp_hids else 1
                candidates.append((prio, d, g_hid, gt))
        if candidates:
            candidates.sort(key=lambda t: (t[0], t[1]))
            _, d, g_hid, gt = candidates[0]
            id_swap_count += 1
            item = {
                "hero_id": hid,
                "hero_name": _hero_label(hid, names_by_id),
                "cx": round(px, 2),
                "cy": round(py, 2),
                "icon_px": round(float(pr["icon_px"]), 2),
                "det_score": round(float(pr["det_score"]), 4),
                "cos_sim": round(float(pr["cos_sim"]), 4),
                "joint": round(float(pr["joint"]), 4),
                "fp_kind": "id_mismatch",
                "gt_hero_id": g_hid,
                "gt_hero_name": _hero_label(g_hid, names_by_id),
                "gt_cx": round(float(gt["cx"]), 2),
                "gt_cy": round(float(gt["cy"]), 2),
                "err_px": round(float(d), 2),
                "occluded": bool(gt.get("occluded", False)),
            }
            e2e_fp.append(item)
            if g_hid not in swap_by_gt_hid or d < swap_by_gt_hid[g_hid]["err_px"]:
                swap_by_gt_hid[g_hid] = item
        elif hid in gt_by_hid:
            gt = gt_by_hid[hid]
            d = math.hypot(px - float(gt["cx"]), py - float(gt["cy"]))
            misloc_count += 1
            e2e_fp.append(
                {
                    "hero_id": hid,
                    "hero_name": _hero_label(hid, names_by_id),
                    "cx": round(px, 2),
                    "cy": round(py, 2),
                    "icon_px": round(float(pr["icon_px"]), 2),
                    "det_score": round(float(pr["det_score"]), 4),
                    "cos_sim": round(float(pr["cos_sim"]), 4),
                    "joint": round(float(pr["joint"]), 4),
                    "fp_kind": "misloc",
                    "gt_hero_id": hid,
                    "gt_hero_name": _hero_label(hid, names_by_id),
                    "gt_cx": round(float(gt["cx"]), 2),
                    "gt_cy": round(float(gt["cy"]), 2),
                    "err_px": round(float(d), 2),
                    "occluded": bool(gt.get("occluded", False)),
                }
            )
        else:
            spurious_count += 1
            cat, meta = classify_fp_peak(frame_rgb_f32, backdrop_rgb, geom, gt_items, px, py)
            e2e_fp.append(
                {
                    "hero_id": hid,
                    "hero_name": _hero_label(hid, names_by_id),
                    "cx": round(px, 2),
                    "cy": round(py, 2),
                    "icon_px": round(float(pr["icon_px"]), 2),
                    "det_score": round(float(pr["det_score"]), 4),
                    "cos_sim": round(float(pr["cos_sim"]), 4),
                    "joint": round(float(pr["joint"]), 4),
                    "fp_kind": "spurious",
                    "category": cat,
                    "landmark": meta["landmark"],
                    "d_hero": meta["d_hero"],
                    "diff": meta["diff"],
                    "err_px": None,
                }
            )

    e2e_fn: List[Dict[str, Any]] = []
    for hid, gt in gt_by_hid.items():
        if hid in tp_hids:
            continue
        gx, gy = float(gt["cx"]), float(gt["cy"])
        gi = gt_idx_by_hid[hid]
        cell_x = int(np.clip(math.floor(gx / STRIDE), 0, hm.shape[1] - 1))
        cell_y = int(np.clip(math.floor(gy / STRIDE), 0, hm.shape[0] - 1))
        hm_3x3 = float(hm[max(0, cell_y - 1) : cell_y + 2, max(0, cell_x - 1) : cell_x + 2].max())
        near_pk_d = 999.0
        near_pk_ds = 0.0
        if peaks:
            npk = min(peaks, key=lambda p: math.hypot(p[0] - gx, p[1] - gy))
            near_pk_d = math.hypot(npk[0] - gx, npk[1] - gy)
            near_pk_ds = float(npk[3])

        pr_same = pred_by_hid.get(hid)
        sw = swap_by_gt_hid.get(hid)
        misloc_d = None
        if sw is not None:
            reason = "id_mismatch"
        elif pr_same is not None:
            reason = "misloc"
            misloc_d = round(math.hypot(float(pr_same["cx"]) - gx, float(pr_same["cy"]) - gy), 2)
        elif gi in used_gt_det:
            reason = "det_hit_no_reid"
        elif hm_3x3 < det_thresh:
            reason = "low_hm"
        else:
            reason = "clump_merge_nms"

        e2e_fn.append(
            {
                "hero_id": hid,
                "hero_name": _hero_label(hid, names_by_id),
                "cx": round(gx, 2),
                "cy": round(gy, 2),
                "icon_px": round(float(gt.get("icon_px", 22.0)), 2),
                "occluded": bool(gt.get("occluded", False)),
                "reason": reason,
                "hm_3x3": round(hm_3x3, 4),
                "near_pk_d": round(near_pk_d, 2) if near_pk_d < 900 else None,
                "near_pk_ds": round(near_pk_ds, 4) if near_pk_d < 900 else None,
                "swap_pred_id": sw["hero_id"] if sw else None,
                "swap_pred_name": sw["hero_name"] if sw else None,
                "swap_cos": sw["cos_sim"] if sw else None,
                "swap_det": sw["det_score"] if sw else None,
                "misloc_d": misloc_d,
            }
        )

    assert len(e2e_tp) == sc["id_tp"], f"TP mismatch {len(e2e_tp)} vs {sc['id_tp']}"
    assert len(e2e_fn) == sc["id_fn"], f"FN mismatch {len(e2e_fn)} vs {sc['id_fn']}"
    assert len(e2e_fp) == sc["id_fp"], f"FP mismatch {len(e2e_fp)} vs {sc['id_fp']}"

    dp, dr, df1 = _frame_prf(sc["det_tp"], sc["det_fp"], sc["det_fn"])
    ip, ir, if1 = _frame_prf(sc["id_tp"], sc["id_fp"], sc["id_fn"])
    return {
        "score_raw": sc,
        "ms": round(ms, 2),
        "metrics": {
            "det_tp": sc["det_tp"],
            "det_fp": sc["det_fp"],
            "det_fn": sc["det_fn"],
            "det_p": dp,
            "det_r": dr,
            "det_f1": df1,
            "det_px_err": round(float(np.mean(sc["det_errs"])) if sc["det_errs"] else 0.0, 2),
            "id_tp": sc["id_tp"],
            "id_fp": sc["id_fp"],
            "id_fn": sc["id_fn"],
            "id_p": ip,
            "id_r": ir,
            "id_f1": if1,
            "id_px_err": round(float(np.mean(sc["id_errs"])) if sc["id_errs"] else 0.0, 2),
            "id_swaps": id_swap_count,
            "mislocs": misloc_count,
            "spurious_fps": spurious_count,
        },
        "e2e_tp": e2e_tp,
        "e2e_fn": e2e_fn,
        "e2e_fp": e2e_fp,
        "det_peaks": det_peaks,
        "det_fn": det_fn_list,
    }


def _pair_fp_lists(
    before_fps: Sequence[Dict[str, Any]],
    after_fps: Sequence[Dict[str, Any]],
    match_radius_px: float,
    require_same_hero: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns `(fixed_fp, new_fp, persistent_fp)` pairing nearby identical errors."""
    used_after = set()
    fixed: List[Dict[str, Any]] = []
    persistent: List[Dict[str, Any]] = []
    for bf in before_fps:
        best_j = -1
        best_d = match_radius_px
        for j, af in enumerate(after_fps):
            if j in used_after:
                continue
            if require_same_hero and bf.get("hero_id") != af.get("hero_id"):
                continue
            d = math.hypot(float(bf["cx"]) - float(af["cx"]), float(bf["cy"]) - float(af["cy"]))
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_after.add(best_j)
            persistent.append({"before": bf, "after": after_fps[best_j], "shift_px": round(best_d, 2)})
        else:
            fixed.append(bf)
    new_fps = [af for j, af in enumerate(after_fps) if j not in used_after]
    return fixed, new_fps, persistent


def _compute_frame_diff(
    before: Dict[str, Any],
    after: Dict[str, Any],
    match_radius_px: float,
) -> Dict[str, Any]:
    bm = before["metrics"]
    am = after["metrics"]

    delta_det_f1 = round(am["det_f1"] - bm["det_f1"], 2)
    delta_e2e_f1 = round(am["id_f1"] - bm["id_f1"], 2)
    delta_e2e_tp = am["id_tp"] - bm["id_tp"]
    delta_e2e_fp = am["id_fp"] - bm["id_fp"]
    delta_e2e_fn = am["id_fn"] - bm["id_fn"]
    delta_det_tp = am["det_tp"] - bm["det_tp"]
    delta_det_fp = am["det_fp"] - bm["det_fp"]
    delta_det_fn = am["det_fn"] - bm["det_fn"]

    if delta_e2e_f1 > 0.01:
        e2e_status = "improved"
    elif delta_e2e_f1 < -0.01:
        e2e_status = "regressed"
    else:
        e2e_status = "unchanged"

    if delta_det_f1 > 0.01:
        det_status = "improved"
    elif delta_det_f1 < -0.01:
        det_status = "regressed"
    else:
        det_status = "unchanged"

    det_changed = (
        abs(delta_det_f1) > 0.01
        or delta_det_tp != 0
        or delta_det_fp != 0
        or delta_det_fn != 0
    )
    e2e_changed = (
        e2e_status != "unchanged"
        or delta_e2e_tp != 0
        or delta_e2e_fp != 0
        or delta_e2e_fn != 0
        or am["id_swaps"] != bm["id_swaps"]
    )
    any_changed = e2e_changed or det_changed

    # E2E object-level diffs
    b_fn_map = {int(x["hero_id"]): x for x in before["e2e_fn"]}
    a_fn_map = {int(x["hero_id"]): x for x in after["e2e_fn"]}
    b_tp_map = {int(x["hero_id"]): x for x in before["e2e_tp"]}
    a_tp_map = {int(x["hero_id"]): x for x in after["e2e_tp"]}

    fixed_fn = [
        {"before": b_fn_map[h], "after": a_tp_map[h]}
        for h in sorted(b_fn_map)
        if h in a_tp_map
    ]
    new_fn = [
        {"before": b_tp_map[h], "after": a_fn_map[h]}
        for h in sorted(a_fn_map)
        if h in b_tp_map
    ]
    persistent_fn = [
        {"before": b_fn_map[h], "after": a_fn_map[h]}
        for h in sorted(b_fn_map)
        if h in a_fn_map
    ]

    fixed_fp, new_fp, persistent_fp = _pair_fp_lists(
        before["e2e_fp"], after["e2e_fp"], match_radius_px=match_radius_px, require_same_hero=True
    )

    # Raw detector peak diffs
    b_dfn_map = {int(x["gt_idx"]): x for x in before["det_fn"]}
    a_dfn_map = {int(x["gt_idx"]): x for x in after["det_fn"]}
    b_dtp_map = {int(p["gt_idx"]): p for p in before["det_peaks"] if p["status"] == "tp"}
    a_dtp_map = {int(p["gt_idx"]): p for p in after["det_peaks"] if p["status"] == "tp"}

    det_fixed_fn = [
        {"before": b_dfn_map[gi], "after": a_dtp_map[gi]}
        for gi in sorted(b_dfn_map)
        if gi in a_dtp_map
    ]
    det_new_fn = [
        {"before": b_dtp_map[gi], "after": a_dfn_map[gi]}
        for gi in sorted(a_dfn_map)
        if gi in b_dtp_map
    ]
    b_det_fps = [p for p in before["det_peaks"] if p["status"] == "fp"]
    a_det_fps = [p for p in after["det_peaks"] if p["status"] == "fp"]
    det_fixed_fp, det_new_fp, _ = _pair_fp_lists(
        b_det_fps, a_det_fps, match_radius_px=match_radius_px, require_same_hero=False
    )

    return {
        "delta_det_f1": delta_det_f1,
        "delta_e2e_f1": delta_e2e_f1,
        "delta_e2e_tp": delta_e2e_tp,
        "delta_e2e_fp": delta_e2e_fp,
        "delta_e2e_fn": delta_e2e_fn,
        "delta_det_tp": delta_det_tp,
        "delta_det_fp": delta_det_fp,
        "delta_det_fn": delta_det_fn,
        "e2e_status": e2e_status,
        "det_status": det_status,
        "e2e_changed": e2e_changed,
        "det_changed": det_changed,
        "any_changed": any_changed,
        "fixed_fn": fixed_fn,
        "new_fn": new_fn,
        "persistent_fn": persistent_fn,
        "fixed_fp": fixed_fp,
        "new_fp": new_fp,
        "persistent_fp": persistent_fp,
        "det_fixed_fn": det_fixed_fn,
        "det_new_fn": det_new_fn,
        "det_fixed_fp": det_fixed_fp,
        "det_new_fp": det_new_fp,
    }


def _default_sort_key(frame: Dict[str, Any]) -> Tuple[int, float, float, str]:
    d = frame["diff"]
    if d["e2e_status"] == "regressed":
        return (0, d["delta_e2e_f1"], d["delta_det_f1"], frame["image"])
    if d["e2e_status"] == "improved":
        return (1, -d["delta_e2e_f1"], -d["delta_det_f1"], frame["image"])
    if d["e2e_changed"]:
        return (2, -abs(d["delta_e2e_fp"] + d["delta_e2e_fn"]), d["delta_det_f1"], frame["image"])
    if d["det_status"] == "regressed":
        return (3, d["delta_det_f1"], 0.0, frame["image"])
    if d["det_status"] == "improved":
        return (4, -d["delta_det_f1"], 0.0, frame["image"])
    if d["det_changed"]:
        return (5, -abs(d["delta_det_fp"] + d["delta_det_fn"]), 0.0, frame["image"])
    return (6, 0.0, 0.0, frame["image"])


def _run_comparison(
    items: Sequence[Dict[str, Any]],
    before_runner: OnnxMinimapRunner,
    after_runner: OnnxMinimapRunner,
    geom: MapGeometry742a,
    names_by_id: Dict[int, str],
    before_label: str,
    after_label: str,
    before_det_path: str,
    after_det_path: str,
    before_enc_path: str,
    after_enc_path: str,
    manifest_label: str,
    before_cfg: Dict[str, float],
    after_cfg: Dict[str, float],
    match_radius_px: float,
) -> Dict[str, Any]:
    b_bucket = new_bucket()
    a_bucket = new_bucket()
    b_swaps = 0
    a_swaps = 0
    b_ms_total = 0.0
    a_ms_total = 0.0
    frames_out: List[Dict[str, Any]] = []
    tag_counter: Counter = Counter()

    for idx, item in enumerate(items):
        img_u8 = item["img_u8"]
        img_f32 = img_u8.astype(np.float32)
        gt_items = item["gt"]
        roster = item["roster"]
        simple_bg = bool(item.get("simple_bg", True))
        residual_override = item.get("residual_override_u8")
        tags = list(item.get("tags", []))
        for t in tags:
            tag_counter[t] += 1

        b_bd = None if residual_override is not None else before_runner.backdrop_256(simple_bg)
        a_bd = None if residual_override is not None else after_runner.backdrop_256(simple_bg)

        b_res = _analyze_side(
            before_runner,
            geom,
            names_by_id,
            img_f32,
            b_bd,
            gt_items,
            roster,
            simple_bg,
            before_cfg["det_thresh"],
            before_cfg["cos_thresh"],
            before_cfg["joint_thresh"],
            match_radius_px,
            residual_override_u8=residual_override,
        )
        a_res = _analyze_side(
            after_runner,
            geom,
            names_by_id,
            img_f32,
            a_bd,
            gt_items,
            roster,
            simple_bg,
            after_cfg["det_thresh"],
            after_cfg["cos_thresh"],
            after_cfg["joint_thresh"],
            match_radius_px,
            residual_override_u8=residual_override,
        )

        accumulate(b_bucket, b_res["score_raw"])
        accumulate(a_bucket, a_res["score_raw"])
        b_swaps += b_res["metrics"]["id_swaps"]
        a_swaps += a_res["metrics"]["id_swaps"]
        b_ms_total += b_res["ms"]
        a_ms_total += a_res["ms"]

        b_res.pop("score_raw", None)
        a_res.pop("score_raw", None)

        gt_enriched = [
            {
                "hero_id": int(g["hero_id"]),
                "hero_name": _hero_label(int(g["hero_id"]), names_by_id),
                "cx": round(float(g["cx"]), 2),
                "cy": round(float(g["cy"]), 2),
                "icon_px": round(float(g.get("icon_px", 22.0)), 2),
                "occluded": bool(g.get("occluded", False)),
            }
            for g in gt_items
        ]

        diff = _compute_frame_diff(b_res, a_res, match_radius_px=match_radius_px)
        frames_out.append(
            {
                "orig_index": idx,
                "image": item["image"],
                "resolution": item.get("resolution", "256x256"),
                "simple_bg": simple_bg,
                "verified": bool(item.get("verified", True)),
                "tags": tags,
                "gt_count": len(gt_enriched),
                "roster_count": len(roster),
                "img_data_uri": _encode_png_data_uri(img_u8),
                "gt": gt_enriched,
                "before": b_res,
                "after": a_res,
                "diff": diff,
            }
        )

    frames_out.sort(key=_default_sort_key)

    b_sum = summarize_bucket(b_bucket)
    a_sum = summarize_bucket(a_bucket)
    b_sum["det_tp"] = b_bucket["det_tp"]
    b_sum["det_fp"] = b_bucket["det_fp"]
    b_sum["det_fn"] = b_bucket["det_fn"]
    b_sum["id_tp"] = b_bucket["id_tp"]
    b_sum["id_fp"] = b_bucket["id_fp"]
    b_sum["id_fn"] = b_bucket["id_fn"]
    b_sum["id_swaps"] = b_swaps
    b_sum["avg_ms"] = round(b_ms_total / max(1, b_bucket["frames"]), 2)

    a_sum["det_tp"] = a_bucket["det_tp"]
    a_sum["det_fp"] = a_bucket["det_fp"]
    a_sum["det_fn"] = a_bucket["det_fn"]
    a_sum["id_tp"] = a_bucket["id_tp"]
    a_sum["id_fp"] = a_bucket["id_fp"]
    a_sum["id_fn"] = a_bucket["id_fn"]
    a_sum["id_swaps"] = a_swaps
    a_sum["avg_ms"] = round(a_ms_total / max(1, a_bucket["frames"]), 2)

    e2e_improved = sum(1 for f in frames_out if f["diff"]["e2e_status"] == "improved")
    e2e_regressed = sum(1 for f in frames_out if f["diff"]["e2e_status"] == "regressed")
    e2e_unchanged = len(frames_out) - e2e_improved - e2e_regressed

    det_improved = sum(1 for f in frames_out if f["diff"]["det_status"] == "improved")
    det_regressed = sum(1 for f in frames_out if f["diff"]["det_status"] == "regressed")
    det_unchanged = len(frames_out) - det_improved - det_regressed

    any_changed_cnt = sum(1 for f in frames_out if f["diff"]["any_changed"])

    total_fixed_fn = sum(len(f["diff"]["fixed_fn"]) for f in frames_out)
    total_new_fn = sum(len(f["diff"]["new_fn"]) for f in frames_out)
    total_fixed_fp = sum(len(f["diff"]["fixed_fp"]) for f in frames_out)
    total_new_fp = sum(len(f["diff"]["new_fp"]) for f in frames_out)
    total_det_fixed_fp = sum(len(f["diff"]["det_fixed_fp"]) for f in frames_out)
    total_det_new_fp = sum(len(f["diff"]["det_new_fp"]) for f in frames_out)

    return {
        "meta": {
            "patch": TARGET_DOTA_PATCH,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "manifest": manifest_label,
            "match_radius_px": match_radius_px,
            "img_size": IMG_SIZE,
            "before": {
                "label": before_label,
                "det_onnx": before_det_path,
                "enc_onnx": before_enc_path,
                **before_cfg,
            },
            "after": {
                "label": after_label,
                "det_onnx": after_det_path,
                "enc_onnx": after_enc_path,
                **after_cfg,
            },
            "tags": sorted(tag_counter.keys()),
        },
        "summary": {
            "frames": len(frames_out),
            "gt_total": sum(f["gt_count"] for f in frames_out),
            "before": b_sum,
            "after": a_sum,
            "delta": {
                "det_f1": round(a_sum["det_f1"] - b_sum["det_f1"], 2),
                "det_precision": round(a_sum["det_precision"] - b_sum["det_precision"], 2),
                "det_recall": round(a_sum["det_recall"] - b_sum["det_recall"], 2),
                "det_px_err": round(a_sum["det_px_err"] - b_sum["det_px_err"], 2),
                "e2e_f1": round(a_sum["e2e_f1"] - b_sum["e2e_f1"], 2),
                "e2e_precision": round(a_sum["e2e_precision"] - b_sum["e2e_precision"], 2),
                "e2e_recall": round(a_sum["e2e_recall"] - b_sum["e2e_recall"], 2),
                "e2e_px_err": round(a_sum["e2e_px_err"] - b_sum["e2e_px_err"], 2),
                "id_swaps": a_swaps - b_swaps,
            },
            "frame_counts": {
                "e2e_improved": e2e_improved,
                "e2e_regressed": e2e_regressed,
                "e2e_unchanged": e2e_unchanged,
                "det_improved": det_improved,
                "det_regressed": det_regressed,
                "det_unchanged": det_unchanged,
                "any_changed": any_changed_cnt,
            },
            "object_diffs": {
                "fixed_fn": total_fixed_fn,
                "new_fn": total_new_fn,
                "fixed_fp": total_fixed_fp,
                "new_fp": total_new_fp,
                "det_fixed_fp": total_det_fixed_fp,
                "det_new_fp": total_det_new_fp,
            },
        },
        "frames": frames_out,
    }


def _render_html(payload: Dict[str, Any]) -> str:
    # Escape closing script tags safely for embedded JSON
    safe_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)


def _print_summary(payload: Dict[str, Any], out_path: Path) -> None:
    s = payload["summary"]
    b = s["before"]
    a = s["after"]
    d = s["delta"]
    fc = s["frame_counts"]
    od = s["object_diffs"]
    bl = payload["meta"]["before"]["label"]
    al = payload["meta"]["after"]["label"]
    print(f"\n=== Visual Lab ③ Minimap CV A/B Diff ({TARGET_DOTA_PATCH}, {s['frames']} frames, {s['gt_total']} GT) ===")
    print(f"  BEFORE ({bl}): Det P={b['det_precision']:5.2f}% R={b['det_recall']:5.2f}% F1={b['det_f1']:5.2f}% (err={b['det_px_err']:.2f}px) | E2E P={b['e2e_precision']:5.2f}% R={b['e2e_recall']:5.2f}% F1={b['e2e_f1']:5.2f}% (err={b['e2e_px_err']:.2f}px, swaps={b['id_swaps']})")
    print(f"  AFTER  ({al}): Det P={a['det_precision']:5.2f}% R={a['det_recall']:5.2f}% F1={a['det_f1']:5.2f}% (err={a['det_px_err']:.2f}px) | E2E P={a['e2e_precision']:5.2f}% R={a['e2e_recall']:5.2f}% F1={a['e2e_f1']:5.2f}% (err={a['e2e_px_err']:.2f}px, swaps={a['id_swaps']})")
    print(f"  DELTA        : Det F1={d['det_f1']:+.2f}% (P={d['det_precision']:+.2f}%, R={d['det_recall']:+.2f}%) | E2E F1={d['e2e_f1']:+.2f}% (P={d['e2e_precision']:+.2f}%, R={d['e2e_recall']:+.2f}%, swaps={d['id_swaps']:+d})")
    print(f"  FRAMES       : E2E +{fc['e2e_improved']} improved / {fc['e2e_regressed']} regressed / {fc['e2e_unchanged']} unchanged | Det +{fc['det_improved']} / -{fc['det_regressed']} / ={fc['det_unchanged']} | Any changed={fc['any_changed']}")
    print(f"  OBJECT DIFFS : Fixed FN={od['fixed_fn']}, New FN={od['new_fn']}, Fixed FP={od['fixed_fp']}, New FP={od['new_fp']} | Det Fixed FP={od['det_fixed_fp']}, Det New FP={od['det_new_fp']}")
    print(f"  HTML REPORT  : {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB)")


def cmd_eval_diff(args: argparse.Namespace) -> int:
    manifest_path: Path = args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("patch") != TARGET_DOTA_PATCH:
        raise ValueError(
            f"Manifest patch mismatch: expected {TARGET_DOTA_PATCH}, got {manifest.get('patch')}"
        )

    base_dir = manifest_path.parent
    data_dir = default_data_dir()
    names_by_id, _ = load_hero_name_lookup(data_dir)
    geom = MapGeometry742a(data_dir)

    before_runner = OnnxMinimapRunner(args.before_det, args.before_enc, data_dir=data_dir)
    after_runner = OnnxMinimapRunner(args.after_det, args.after_enc, data_dir=data_dir)

    items: List[Dict[str, Any]] = []
    for entry in manifest.get("frames", []):
        if args.verified_only and not entry.get("verified", False):
            continue
        img_path = base_dir / entry["image"]
        if not img_path.exists():
            print(f"[WARN] Missing frame image: {img_path}", file=sys.stderr)
            continue
        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        gt = entry.get("annotations", [])
        roster = list(
            dict.fromkeys(
                int(h) for h in entry.get("enemy_ids", []) + entry.get("ally_ids", []) if int(h) > 0
            )
        )
        if not roster:
            roster = list(dict.fromkeys(int(a["hero_id"]) for a in gt))
        items.append(
            {
                "image": str(entry["image"]).replace("\\", "/"),
                "resolution": str(entry.get("resolution", f"{IMG_SIZE}x{IMG_SIZE}")),
                "simple_bg": bool(entry.get("simple_bg", True)),
                "verified": bool(entry.get("verified", False)),
                "tags": [str(t) for t in entry.get("tags", [])],
                "gt": gt,
                "roster": roster,
                "img_u8": np.asarray(img, dtype=np.uint8),
            }
        )

    if not items:
        raise ValueError(f"No valid frames loaded from manifest: {manifest_path}")

    before_cfg = {
        "det_thresh": float(args.before_det_thresh if args.before_det_thresh is not None else args.det_thresh),
        "cos_thresh": float(args.before_cos_thresh if args.before_cos_thresh is not None else args.cos_thresh),
        "joint_thresh": float(args.before_joint_thresh if args.before_joint_thresh is not None else args.joint_thresh),
    }
    after_cfg = {
        "det_thresh": float(args.after_det_thresh if args.after_det_thresh is not None else args.det_thresh),
        "cos_thresh": float(args.after_cos_thresh if args.after_cos_thresh is not None else args.cos_thresh),
        "joint_thresh": float(args.after_joint_thresh if args.after_joint_thresh is not None else args.joint_thresh),
    }

    payload = _run_comparison(
        items=items,
        before_runner=before_runner,
        after_runner=after_runner,
        geom=geom,
        names_by_id=names_by_id,
        before_label=args.before_label,
        after_label=args.after_label,
        before_det_path=str(args.before_det).replace("\\", "/"),
        after_det_path=str(args.after_det).replace("\\", "/"),
        before_enc_path=str(args.before_enc).replace("\\", "/"),
        after_enc_path=str(args.after_enc).replace("\\", "/"),
        manifest_label=str(manifest_path).replace("\\", "/"),
        before_cfg=before_cfg,
        after_cfg=after_cfg,
        match_radius_px=float(args.match_radius),
    )

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_render_html(payload), encoding="utf-8")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        slim = {
            "meta": payload["meta"],
            "summary": payload["summary"],
            "frames": [
                {
                    "image": f["image"],
                    "tags": f["tags"],
                    "before": f["before"]["metrics"],
                    "after": f["after"]["metrics"],
                    "diff": {
                        k: f["diff"][k]
                        for k in (
                            "delta_det_f1",
                            "delta_e2e_f1",
                            "delta_e2e_tp",
                            "delta_e2e_fp",
                            "delta_e2e_fn",
                            "delta_det_tp",
                            "delta_det_fp",
                            "delta_det_fn",
                            "e2e_status",
                            "det_status",
                            "any_changed",
                        )
                    },
                }
                for f in payload["frames"]
            ],
        }
        args.out_json.write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_summary(payload, out_path)
    return 0


def cmd_self_test(args: argparse.Namespace) -> int:
    data_dir = default_data_dir()
    names_by_id, _ = load_hero_name_lookup(data_dir)
    geom = MapGeometry742a(data_dir)
    bank = VpkAssetBank(heldout_count=16, seed=42)
    before_runner = OnnxMinimapRunner(args.det_onnx, args.enc_onnx, data_dir=data_dir)
    after_runner = before_runner
    rng = random.Random(2026)

    items: List[Dict[str, Any]] = []
    for i in range(args.scenes):
        frame_u8, bd_u8, _, _, _, placed = synthesize_minimap_scene(
            bank,
            bank.heldout_hero_ids,
            rng,
            allow_procedural_prob=0.0,
            min_heroes=4,
            max_heroes=10,
        )
        gt = [
            {
                "hero_id": p.hero_id,
                "cx": p.cx,
                "cy": p.cy,
                "icon_px": p.icon_px,
                "occluded": False,
            }
            for p in placed
        ]
        min_pair = min(
            (
                math.hypot(placed[a].cx - placed[b].cx, placed[a].cy - placed[b].cy)
                for a in range(len(placed))
                for b in range(a + 1, len(placed))
            ),
            default=999.0,
        )
        tags = ["synthetic", "unseen_hero", TARGET_DOTA_PATCH, "clump" if min_pair < 18.0 else "isolated"]
        items.append(
            {
                "image": f"synth_scene_{i:03d}.png",
                "resolution": f"{IMG_SIZE}x{IMG_SIZE}",
                "simple_bg": True,
                "verified": True,
                "tags": tags,
                "gt": gt,
                "roster": [p.hero_id for p in placed],
                "img_u8": frame_u8,
                "residual_override_u8": bd_u8,
            }
        )

    before_cfg = {
        "det_thresh": float(args.before_det_thresh),
        "cos_thresh": float(args.cos_thresh),
        "joint_thresh": float(args.joint_thresh),
    }
    after_cfg = {
        "det_thresh": float(args.after_det_thresh),
        "cos_thresh": float(args.cos_thresh),
        "joint_thresh": float(args.joint_thresh),
    }

    payload = _run_comparison(
        items=items,
        before_runner=before_runner,
        after_runner=after_runner,
        geom=geom,
        names_by_id=names_by_id,
        before_label=f"det_thresh={args.before_det_thresh:.3f}",
        after_label=f"det_thresh={args.after_det_thresh:.3f}",
        before_det_path=str(args.det_onnx).replace("\\", "/"),
        after_det_path=str(args.det_onnx).replace("\\", "/"),
        before_enc_path=str(args.enc_onnx).replace("\\", "/"),
        after_enc_path=str(args.enc_onnx).replace("\\", "/"),
        manifest_label=f"synthetic:{args.scenes}x7.42a_unseen_heroes",
        before_cfg=before_cfg,
        after_cfg=after_cfg,
        match_radius_px=float(args.match_radius),
    )

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_render_html(payload), encoding="utf-8")
    _print_summary(payload, out_path)
    return 0 if out_path.exists() and out_path.stat().st_size > 4096 and payload["summary"]["after"]["e2e_f1"] >= 60.0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visual Lab ③: Interactive single-file A/B visual diff workbench for Dota 2 7.42a Minimap CV."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval-diff", help="Run Before vs After ONNX comparison on a labeled 7.42a manifest")
    p_eval.add_argument("--manifest", type=Path, required=True)
    p_eval.add_argument("--before-det", type=Path, required=True)
    p_eval.add_argument("--after-det", type=Path, required=True)
    p_eval.add_argument("--before-enc", type=Path, default=DEFAULT_ENC_ONNX)
    p_eval.add_argument("--after-enc", type=Path, default=DEFAULT_ENC_ONNX)
    p_eval.add_argument("--before-label", type=str, default="BEFORE")
    p_eval.add_argument("--after-label", type=str, default="AFTER")
    p_eval.add_argument("--verified-only", action="store_true")
    p_eval.add_argument("--match-radius", type=float, default=7.0)
    p_eval.add_argument("--det-thresh", type=float, default=0.045)
    p_eval.add_argument("--cos-thresh", type=float, default=0.47)
    p_eval.add_argument("--joint-thresh", type=float, default=0.48)
    p_eval.add_argument("--before-det-thresh", type=float, default=None)
    p_eval.add_argument("--after-det-thresh", type=float, default=None)
    p_eval.add_argument("--before-cos-thresh", type=float, default=None)
    p_eval.add_argument("--after-cos-thresh", type=float, default=None)
    p_eval.add_argument("--before-joint-thresh", type=float, default=None)
    p_eval.add_argument("--after-joint-thresh", type=float, default=None)
    p_eval.add_argument("--out", type=Path, required=True)
    p_eval.add_argument("--out-json", type=Path, default=None)

    p_st = sub.add_parser("self-test", help="Verify end-to-end report generation on unseen synthetic 7.42a scenes")
    p_st.add_argument("--out", type=Path, required=True)
    p_st.add_argument("--scenes", type=int, default=12)
    p_st.add_argument("--det-onnx", type=Path, default=DEFAULT_DET_ONNX)
    p_st.add_argument("--enc-onnx", type=Path, default=DEFAULT_ENC_ONNX)
    p_st.add_argument("--before-det-thresh", type=float, default=0.020)
    p_st.add_argument("--after-det-thresh", type=float, default=0.045)
    p_st.add_argument("--cos-thresh", type=float, default=0.47)
    p_st.add_argument("--joint-thresh", type=float, default=0.48)
    p_st.add_argument("--match-radius", type=float, default=7.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "eval-diff":
        return cmd_eval_diff(args)
    return cmd_self_test(args)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Visual Lab ③ · Minimap CV A/B Diff (7.42a)</title>
<style>
  :root {
    --bg: #0b0f14;
    --bg-panel: #111720;
    --bg-card: #161e29;
    --bg-hover: #1c2736;
    --border: #253244;
    --text: #e6edf5;
    --muted: #8ea0b5;
    --gt: #22c55e;
    --tp: #38bdf8;
    --fn: #ef4444;
    --fp: #c084fc;
    --swap: #f59e0b;
    --det-fp: #fb923c;
    --det-tp: #94a3b8;
    --good: #34d399;
    --bad: #f87171;
    --mono: "Cascadia Code", "JetBrains Mono", Consolas, ui-monospace, monospace;
    --sans: "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.4;
    height: 100%;
  }
  .app {
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 16px;
    background: #0d131b;
    border-bottom: 1px solid var(--border);
  }
  .title-block { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .title-block h1 { margin: 0; font-size: 15px; font-weight: 600; letter-spacing: 0.2px; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-family: var(--mono);
    background: #1a2433;
    color: var(--muted);
    border: 1px solid var(--border);
  }
  .pill.patch { color: #fde68a; border-color: #785f24; background: #241d10; }
  .pill.before { color: #fca5a5; border-color: #6b2c2c; background: #241416; }
  .pill.after { color: #6ee7b7; border-color: #1f5c47; background: #10241d; }
  .meta-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 11px; color: var(--muted); font-family: var(--mono); }
  .mode-switch {
    display: inline-flex;
    background: #0b0f14;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px;
  }
  .mode-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-family: var(--sans);
    padding: 3px 9px;
    border-radius: 4px;
    cursor: pointer;
    font-weight: 600;
  }
  .mode-btn.active { background: #1f334b; color: #dbeafe; }

  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 8px;
    padding: 10px 16px;
    background: var(--bg);
    border-bottom: 1px solid var(--border);
  }
  .kpi {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
  }
  .kpi .k-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .k-main {
    margin-top: 3px;
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    display: flex;
    align-items: baseline;
    gap: 6px;
    flex-wrap: wrap;
  }
  .kpi .k-sub { margin-top: 2px; font-size: 11px; color: var(--muted); font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .arrow { color: var(--muted); font-weight: 400; font-size: 12px; }
  .delta { font-size: 11px; padding: 1px 5px; border-radius: 4px; font-family: var(--mono); font-weight: 600; }
  .delta.pos { color: #34d399; background: rgba(52, 211, 153, 0.14); }
  .delta.neg { color: #f87171; background: rgba(248, 113, 113, 0.16); }
  .delta.zero { color: var(--muted); background: rgba(142, 160, 181, 0.12); }

  .workspace {
    display: grid;
    grid-template-columns: 300px minmax(0, 1fr);
    flex: 1;
    min-height: 0;
  }
  @media (max-width: 980px) {
    .workspace { grid-template-columns: 1fr; }
    .sidebar { max-height: 280px; border-right: none; border-bottom: 1px solid var(--border); }
  }
  .sidebar {
    background: var(--bg-panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    max-height: calc(100vh - 132px);
    position: sticky;
    top: 0;
  }
  .sidebar-controls {
    padding: 10px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .filter-row { display: flex; flex-wrap: wrap; gap: 4px; }
  .fbtn {
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--muted);
    font-size: 11px;
    padding: 3px 7px;
    border-radius: 5px;
    cursor: pointer;
  }
  .fbtn:hover { background: var(--bg-hover); color: var(--text); }
  .fbtn.active { border-color: #38bdf8; color: #e0f2fe; background: rgba(56, 189, 248, 0.14); }
  .tag-row { display: flex; gap: 6px; align-items: center; }
  .tag-row select {
    flex: 1;
    background: var(--bg-card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 3px 6px;
    font-size: 11px;
  }
  .nav-count { font-size: 11px; color: var(--muted); font-family: var(--mono); }
  .frame-list {
    overflow-y: auto;
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex: 1;
  }
  .frame-item {
    border: 1px solid var(--border);
    background: var(--bg-card);
    border-radius: 6px;
    padding: 7px 9px;
    cursor: pointer;
    text-align: left;
    color: var(--text);
    display: flex;
    flex-direction: column;
    gap: 4px;
    border-left-width: 3px;
  }
  .frame-item:hover { background: var(--bg-hover); }
  .frame-item.active { border-color: #38bdf8; background: #1a2838; }
  .frame-item.status-regressed { border-left-color: var(--bad); }
  .frame-item.status-improved { border-left-color: var(--good); }
  .frame-item.status-det { border-left-color: var(--det-fp); }
  .frame-item.status-unchanged { border-left-color: #334155; }
  .fi-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .fi-name { font-family: var(--mono); font-size: 12px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .fi-badges { display: flex; flex-wrap: wrap; gap: 4px; font-family: var(--mono); font-size: 10px; font-variant-numeric: tabular-nums; }
  .mbadge { padding: 1px 4px; border-radius: 3px; background: #0f1620; color: var(--muted); border: 1px solid #253244; }
  .mbadge.good { color: #34d399; border-color: rgba(52, 211, 153, 0.35); background: rgba(52, 211, 153, 0.08); }
  .mbadge.bad { color: #f87171; border-color: rgba(248, 113, 113, 0.35); background: rgba(248, 113, 113, 0.1); }
  .mbadge.amber { color: #fdba74; border-color: rgba(251, 146, 60, 0.35); background: rgba(251, 146, 60, 0.08); }
  .fi-sub { font-size: 10px; color: var(--muted); display: flex; justify-content: space-between; gap: 4px; font-family: var(--mono); }

  .stage {
    padding: 12px 16px 24px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
  }
  .frame-title-block { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .frame-title { font-family: var(--mono); font-size: 13px; font-weight: 700; }
  .nav-btns { display: inline-flex; gap: 4px; }
  .btn {
    border: 1px solid var(--border);
    background: var(--bg-card);
    color: var(--text);
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 11px;
    cursor: pointer;
    font-family: var(--sans);
  }
  .btn:hover:not(:disabled) { background: var(--bg-hover); }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .layers-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 12px;
  }
  .layer-group { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .chk {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    color: var(--text);
    cursor: pointer;
    user-select: none;
  }
  .swatch { width: 9px; height: 9px; border-radius: 2px; display: inline-block; border: 1.5px solid transparent; }
  .swatch.gt { border-color: var(--gt); }
  .swatch.tp { border-radius: 50%; border-color: var(--tp); }
  .swatch.fn { border-color: var(--fn); border-style: dashed; }
  .swatch.fp { border-color: var(--fp); }
  .swatch.det-fp { border-radius: 50%; background: var(--det-fp); border-color: var(--det-fp); }
  .swatch.det-tp { border-radius: 50%; background: var(--det-tp); border-color: var(--det-tp); }
  .zoom-controls { display: inline-flex; align-items: center; gap: 5px; font-family: var(--mono); font-size: 11px; color: var(--muted); }

  .canvas-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 820px) {
    .canvas-grid { grid-template-columns: 1fr; }
  }
  .canvas-card {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .canvas-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    padding: 6px 10px;
    border-bottom: 1px solid var(--border);
    background: #0e141c;
    font-size: 11px;
    font-family: var(--mono);
    flex-wrap: wrap;
  }
  .canvas-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    max-height: 620px;
    background: #070a0e;
    overflow: hidden;
    cursor: crosshair;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }

  .tooltip {
    position: fixed;
    z-index: 9999;
    pointer-events: none;
    background: rgba(11, 16, 23, 0.96);
    border: 1px solid #3b4f68;
    border-radius: 6px;
    padding: 7px 9px;
    font-size: 11px;
    font-family: var(--mono);
    color: var(--text);
    max-width: 310px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
    display: none;
    line-height: 1.45;
  }
  .tt-title { font-weight: 700; margin-bottom: 2px; font-family: var(--sans); font-size: 12px; }
  .tt-row { display: flex; justify-content: space-between; gap: 10px; }
  .tt-k { color: var(--muted); }

  .diff-panel {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .diff-panel h2 {
    margin: 0 0 8px 0;
    font-size: 12px;
    font-weight: 700;
    color: #dbeafe;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .diff-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 8px;
  }
  .diff-bucket {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
    min-height: 70px;
  }
  .db-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 6px;
    padding-bottom: 4px;
    border-bottom: 1px solid var(--border);
  }
  .db-fixed-fn { color: var(--good); }
  .db-new-fn { color: var(--bad); }
  .db-fixed-fp { color: var(--tp); }
  .db-new-fp { color: var(--fp); }
  .db-list { display: flex; flex-direction: column; gap: 4px; max-height: 220px; overflow-y: auto; }
  .db-item {
    padding: 5px 6px;
    background: #101620;
    border: 1px solid #223042;
    border-radius: 4px;
    font-size: 11px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .db-item:hover { border-color: #38bdf8; background: #162232; }
  .db-item .di-top { display: flex; justify-content: space-between; gap: 6px; font-weight: 600; }
  .db-item .di-sub { font-family: var(--mono); font-size: 10px; color: var(--muted); }
  .db-empty { font-size: 11px; color: #64748b; font-style: italic; padding: 4px 2px; }

  details.extra-panel {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 12px;
  }
  details.extra-panel summary {
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    padding: 2px 0;
  }
  details.extra-panel[open] summary { margin-bottom: 8px; color: var(--text); }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="title-block">
      <h1>Visual Lab ③ · Minimap CV A/B 对比工作台</h1>
      <span class="pill patch" id="patchPill">7.42a</span>
      <span class="pill before" id="beforePill">BEFORE</span>
      <span style="color:var(--muted);font-size:11px;">vs</span>
      <span class="pill after" id="afterPill">AFTER</span>
    </div>
    <div class="meta-right">
      <div class="mode-switch" title="切换主视角：E2E 英雄身份 vs Det 检测峰值">
        <button class="mode-btn active" id="modeE2eBtn">E2E 英雄</button>
        <button class="mode-btn" id="modeDetBtn">Det 峰值</button>
      </div>
      <span id="metaInfo"></span>
      <span class="pill">快捷键 ← / →</span>
    </div>
  </header>

  <section class="kpi-strip" id="kpiStrip"></section>

  <div class="workspace">
    <aside class="sidebar">
      <div class="sidebar-controls">
        <div class="filter-row" id="filterRow">
          <button class="fbtn active" data-filter="all">全部</button>
          <button class="fbtn" data-filter="changed">仅变化</button>
          <button class="fbtn" data-filter="regressed">退化</button>
          <button class="fbtn" data-filter="improved">改善</button>
          <button class="fbtn" data-filter="det_changed">Det变化</button>
        </div>
        <div class="tag-row">
          <select id="tagSelect"><option value="">全部标签 (tags)</option></select>
          <span class="nav-count" id="navCount">0/0</span>
        </div>
      </div>
      <div class="frame-list" id="frameList"></div>
    </aside>

    <main class="stage">
      <div class="toolbar">
        <div class="frame-title-block">
          <div class="nav-btns">
            <button class="btn" id="prevBtn" title="上一帧 (←)">← 上一帧</button>
            <button class="btn" id="nextBtn" title="下一帧 (→)">下一帧 →</button>
          </div>
          <span class="frame-title" id="frameTitle">-</span>
          <span id="frameTags"></span>
        </div>
        <div class="meta-right" id="frameMetricsBanner"></div>
      </div>

      <div class="layers-bar">
        <div class="layer-group">
          <label class="chk"><input type="checkbox" id="chkGt" checked /><span class="swatch gt"></span>GT 绿框</label>
          <label class="chk"><input type="checkbox" id="chkTp" checked /><span class="swatch tp"></span>TP 蓝圈</label>
          <label class="chk"><input type="checkbox" id="chkFn" checked /><span class="swatch fn"></span>FN 红框/叉</label>
          <label class="chk"><input type="checkbox" id="chkFp" checked /><span class="swatch fp"></span>FP/错配 紫框</label>
          <label class="chk"><input type="checkbox" id="chkDetFp" /><span class="swatch det-fp"></span>Det原始FP</label>
          <label class="chk"><input type="checkbox" id="chkDetTp" /><span class="swatch det-tp"></span>Det原始TP</label>
          <label class="chk"><input type="checkbox" id="chkLinks" checked />误差连线</label>
          <label class="chk"><input type="checkbox" id="chkLabels" checked />文字标签</label>
        </div>
        <div class="zoom-controls">
          <button class="btn" id="zoomOutBtn">-</button>
          <span id="zoomLabel">100%</span>
          <button class="btn" id="zoomInBtn">+</button>
          <button class="btn" id="zoomResetBtn">重置视图</button>
          <label class="chk" style="margin-left:4px;"><input type="checkbox" id="chkCrisp" />像素锐化</label>
        </div>
      </div>

      <div class="canvas-grid">
        <section class="canvas-card">
          <div class="canvas-head">
            <span style="color:#fca5a5;font-weight:700;" id="leftHeadLabel">BEFORE</span>
            <span id="leftHeadStats" style="color:var(--muted);"></span>
          </div>
          <div class="canvas-wrap" id="wrapBefore"><canvas id="canvasBefore"></canvas></div>
        </section>
        <section class="canvas-card">
          <div class="canvas-head">
            <span style="color:#6ee7b7;font-weight:700;" id="rightHeadLabel">AFTER</span>
            <span id="rightHeadStats" style="color:var(--muted);"></span>
          </div>
          <div class="canvas-wrap" id="wrapAfter"><canvas id="canvasAfter"></canvas></div>
        </section>
      </div>

      <section class="diff-panel">
        <h2>
          <span>逐目标 Diff 清单（点击任意条目在双图定位高亮）</span>
          <span class="nav-count" id="diffSummaryLine"></span>
        </h2>
        <div class="diff-grid" id="e2eDiffGrid"></div>
      </section>

      <details class="extra-panel" id="detDiffDetails">
        <summary id="detDiffSummary">Detector 原始峰值 Diff（Fixed / New Det FP &amp; FN）</summary>
        <div class="diff-grid" id="detDiffGrid"></div>
      </details>

      <details class="extra-panel" id="persistDetails">
        <summary id="persistSummary">持续未变化误差（Persistent FN / Persistent FP）</summary>
        <div class="diff-grid" id="persistGrid"></div>
      </details>
    </main>
  </div>
</div>
<div class="tooltip" id="tooltip"></div>

<script id="payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
(() => {
  "use strict";
  const DATA = JSON.parse(document.getElementById("payload").textContent);
  const META = DATA.meta;
  const SUM = DATA.summary;
  const FRAMES = DATA.frames;
  const IMG_SIZE = META.img_size || 256;

  const state = {
    mode: "e2e", // "e2e" | "det"
    filter: "all",
    tag: "",
    filtered: FRAMES.map((_, i) => i),
    selectedFrameIdx: 0, // index into FRAMES
    zoom: 1,
    panX: 0, // in image coords (0..IMG_SIZE)
    panY: 0,
    cursor: null, // {x, y, side}
    highlight: null, // {x, y, expiresAt}
    layers: {
      gt: true,
      tp: true,
      fn: true,
      fp: true,
      detFp: false,
      detTp: false,
      links: true,
      labels: true,
      crisp: false,
    },
  };

  const imgCache = new Map();
  let rafPulseId = null;

  const el = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  function fmtDelta(v, unit = "%", invertGood = false) {
    const num = Number(v);
    const sign = num > 0 ? "+" : "";
    let cls = "zero";
    if (Math.abs(num) > 0.001) {
      const isGood = invertGood ? num < 0 : num > 0;
      cls = isGood ? "pos" : "neg";
    }
    return `<span class="delta ${cls}">${sign}${num.toFixed(unit === "" ? 0 : 2)}${unit}</span>`;
  }

  function fmtSignedInt(v) {
    const n = Number(v);
    if (n === 0) return "0";
    return n > 0 ? `+${n}` : `${n}`;
  }

  function initHeaderAndKpis() {
    el("patchPill").textContent = `Dota 2 ${META.patch}`;
    el("beforePill").textContent = `BEFORE: ${META.before.label}`;
    el("afterPill").textContent = `AFTER: ${META.after.label}`;
    el("leftHeadLabel").textContent = `BEFORE · ${META.before.label}`;
    el("rightHeadLabel").textContent = `AFTER · ${META.after.label}`;
    el("metaInfo").textContent = `r=${META.match_radius_px}px | det=${META.before.det_thresh}/${META.after.det_thresh} cos=${META.before.cos_thresh}/${META.after.cos_thresh} j=${META.before.joint_thresh}/${META.after.joint_thresh}`;

    const tagSelect = el("tagSelect");
    META.tags.forEach((t) => {
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = t;
      tagSelect.appendChild(opt);
    });

    const b = SUM.before;
    const a = SUM.after;
    const d = SUM.delta;
    const fc = SUM.frame_counts;
    const od = SUM.object_diffs;

    el("kpiStrip").innerHTML = `
      <div class="kpi">
        <div class="k-label">总帧数 / GT 目标</div>
        <div class="k-main">${SUM.frames} 帧 <span class="arrow">/</span> ${SUM.gt_total} GT</div>
        <div class="k-sub">平均推理 ${b.avg_ms.toFixed(1)} → ${a.avg_ms.toFixed(1)} ms/帧 · 变化 ${fc.any_changed} 帧</div>
      </div>
      <div class="kpi">
        <div class="k-label">总体 Det F1 (检测框)</div>
        <div class="k-main">${b.det_f1.toFixed(2)}% <span class="arrow">→</span> ${a.det_f1.toFixed(2)}% ${fmtDelta(d.det_f1)}</div>
        <div class="k-sub">P ${b.det_precision.toFixed(1)}→${a.det_precision.toFixed(1)}% · R ${b.det_recall.toFixed(1)}→${a.det_recall.toFixed(1)}% · err ${b.det_px_err.toFixed(2)}→${a.det_px_err.toFixed(2)}px</div>
      </div>
      <div class="kpi">
        <div class="k-label">总体 E2E F1 (英雄身份)</div>
        <div class="k-main">${b.e2e_f1.toFixed(2)}% <span class="arrow">→</span> ${a.e2e_f1.toFixed(2)}% ${fmtDelta(d.e2e_f1)}</div>
        <div class="k-sub">P ${b.e2e_precision.toFixed(1)}→${a.e2e_precision.toFixed(1)}% · R ${b.e2e_recall.toFixed(1)}→${a.e2e_recall.toFixed(1)}% · err ${b.e2e_px_err.toFixed(2)}→${a.e2e_px_err.toFixed(2)}px</div>
      </div>
      <div class="kpi">
        <div class="k-label">E2E 误报 / 漏检 / ID错配</div>
        <div class="k-main" style="font-size:13px;">FN ${b.id_fn}→${a.id_fn} · FP ${b.id_fp}→${a.id_fp} · SWAP ${b.id_swaps}→${a.id_swaps}</div>
        <div class="k-sub">FixFN ${od.fixed_fn} · NewFN ${od.new_fn} · FixFP ${od.fixed_fp} · NewFP ${od.new_fp}</div>
      </div>
      <div class="kpi">
        <div class="k-label">帧变化统计 (E2E / Det)</div>
        <div class="k-main" style="font-size:13px;">
          <span style="color:var(--good)">改善 ${fc.e2e_improved}</span>
          <span style="color:var(--bad)">退化 ${fc.e2e_regressed}</span>
          <span style="color:var(--muted)">无变 ${fc.e2e_unchanged}</span>
        </div>
        <div class="k-sub">Det: 改善 ${fc.det_improved} · 退化 ${fc.det_regressed} · 无变 ${fc.det_unchanged} (FixDetFP ${od.det_fixed_fp})</div>
      </div>
    `;
  }

  function applyFilters(keepSelection = true) {
    const prevIdx = state.selectedFrameIdx;
    state.filtered = [];
    for (let i = 0; i < FRAMES.length; i++) {
      const f = FRAMES[i];
      const d = f.diff;
      if (state.tag && !f.tags.includes(state.tag)) continue;
      if (state.filter === "changed" && !d.any_changed) continue;
      if (state.filter === "regressed") {
        const isReg = state.mode === "det" ? d.det_status === "regressed" : d.e2e_status === "regressed";
        if (!isReg) continue;
      }
      if (state.filter === "improved") {
        const isImp = state.mode === "det" ? d.det_status === "improved" : d.e2e_status === "improved";
        if (!isImp) continue;
      }
      if (state.filter === "det_changed" && !d.det_changed) continue;
      state.filtered.push(i);
    }

    if (keepSelection && state.filtered.includes(prevIdx)) {
      state.selectedFrameIdx = prevIdx;
    } else if (state.filtered.length > 0) {
      state.selectedFrameIdx = state.filtered[0];
    } else {
      state.selectedFrameIdx = -1;
    }
    renderSidebar();
    renderActiveFrame();
  }

  function renderSidebar() {
    el("navCount").textContent = `${state.filtered.length}/${FRAMES.length}`;
    const list = el("frameList");
    if (state.filtered.length === 0) {
      list.innerHTML = `<div class="db-empty" style="padding:12px;">当前筛选条件下无匹配帧</div>`;
      return;
    }
    const html = state.filtered.map((fi) => {
      const f = FRAMES[fi];
      const d = f.diff;
      const isAct = fi === state.selectedFrameIdx;
      const statusCls =
        state.mode === "det"
          ? d.det_status === "regressed"
            ? "status-regressed"
            : d.det_status === "improved"
            ? "status-improved"
            : "status-unchanged"
          : d.e2e_status === "regressed"
          ? "status-regressed"
          : d.e2e_status === "improved"
          ? "status-improved"
          : d.det_changed
          ? "status-det"
          : "status-unchanged";

      const tpCls = d.delta_e2e_tp > 0 ? "good" : d.delta_e2e_tp < 0 ? "bad" : "";
      const fpCls = d.delta_e2e_fp < 0 ? "good" : d.delta_e2e_fp > 0 ? "bad" : "";
      const fnCls = d.delta_e2e_fn < 0 ? "good" : d.delta_e2e_fp !== 0 && d.delta_e2e_fn === 0 ? "" : d.delta_e2e_fn > 0 ? "bad" : "";
      const detFpCls = d.delta_det_fp < 0 ? "good" : d.delta_det_fp > 0 ? "bad" : d.det_changed ? "amber" : "";

      const primaryDelta = state.mode === "det" ? fmtDelta(d.delta_det_f1) : fmtDelta(d.delta_e2e_f1);
      const shortName = f.image.split("/").pop();
      return `
        <button class="frame-item ${statusCls} ${isAct ? "active" : ""}" data-fi="${fi}">
          <div class="fi-top">
            <span class="fi-name" title="${esc(f.image)}">${esc(shortName)}</span>
            ${primaryDelta}
          </div>
          <div class="fi-badges">
            <span class="mbadge ${tpCls}">ΔTP ${fmtSignedInt(d.delta_e2e_tp)}</span>
            <span class="mbadge ${fpCls}">ΔFP ${fmtSignedInt(d.delta_e2e_fp)}</span>
            <span class="mbadge ${fnCls}">ΔFN ${fmtSignedInt(d.delta_e2e_fn)}</span>
            <span class="mbadge ${detFpCls}">DetΔFP ${fmtSignedInt(d.delta_det_fp)}</span>
          </div>
          <div class="fi-sub">
            <span>E2E ${f.before.metrics.id_f1.toFixed(0)}→${f.after.metrics.id_f1.toFixed(0)}%</span>
            <span>Det ${f.before.metrics.det_f1.toFixed(0)}→${f.after.metrics.det_f1.toFixed(0)}%</span>
          </div>
        </button>
      `;
    }).join("");
    list.innerHTML = html;
    list.querySelectorAll(".frame-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedFrameIdx = Number(btn.dataset.fi);
        renderSidebar();
        renderActiveFrame();
      });
    });
    const activeBtn = list.querySelector(".frame-item.active");
    if (activeBtn) activeBtn.scrollIntoView({ block: "nearest" });
  }

  function loadImage(dataUri) {
    if (imgCache.has(dataUri)) return imgCache.get(dataUri);
    const img = new Image();
    const rec = { img, loaded: false };
    img.onload = () => {
      rec.loaded = true;
      drawCanvases();
    };
    img.src = dataUri;
    imgCache.set(dataUri, rec);
    return rec;
  }

  function fmtReason(r) {
    const map = {
      id_mismatch: "ID错配",
      misloc: "定位偏移>r",
      det_hit_no_reid: "检出但Re-ID未过阈",
      low_hm: "热力图过低",
      clump_merge_nms: "拥挤合并/NMS抑制",
      spurious: "虚警/背景干扰",
    };
    return map[r] || r || "";
  }

  function fmtCat(c) {
    const map = {
      hero_clump_halo: "英雄光环/拥挤残影",
      tower_or_base: "防御塔/基地建筑",
      map_landmark: "地图地标(肉山/门/莲花)",
      ward_or_courier: "眼位/信使/符",
      spell_or_tp_effect: "技能/TP特效",
      lane_creep_overlap: "兵线重叠",
      camera_box_or_bg: "小地图框/背景",
    };
    return map[c] || c || "";
  }

  function renderDiffBuckets(f) {
    const d = f.diff;
    el("diffSummaryLine").textContent = `Fixed FN ${d.fixed_fn.length} · New FN ${d.new_fn.length} · Fixed FP ${d.fixed_fp.length} · New FP ${d.new_fp.length}`;

    const mkItem = (x, y, clsTop, title, right, sub) => `
      <div class="db-item" data-hx="${x}" data-hy="${y}">
        <div class="di-top">
          <span class="${clsTop}">${esc(title)}</span>
          <span style="font-family:var(--mono);font-size:10px;color:var(--muted);">${esc(right)}</span>
        </div>
        <div class="di-sub">${esc(sub)}</div>
      </div>
    `;

    const fixedFnHtml = d.fixed_fn.length
      ? d.fixed_fn.map(({ before: b, after: a }) =>
          mkItem(
            a.gt_cx,
            a.gt_cy,
            "db-fixed-fn",
            `${a.hero_name} (#${a.hero_id})`,
            `err ${a.err_px.toFixed(1)}px`,
            `原原因: ${fmtReason(b.reason)} | 现 d=${a.det_score.toFixed(3)} c=${a.cos_sim.toFixed(3)} (${a.cx.toFixed(0)},${a.cy.toFixed(0)})`
          )
        ).join("")
      : `<div class="db-empty">无新增命中</div>`;

    const newFnHtml = d.new_fn.length
      ? d.new_fn.map(({ before: b, after: a }) =>
          mkItem(
            a.cx,
            a.cy,
            "db-new-fn",
            `${a.hero_name} (#${a.hero_id})`,
            `原err ${b.err_px.toFixed(1)}px`,
            `新原因: ${fmtReason(a.reason)}${a.swap_pred_name ? ` → 错配 ${a.swap_pred_name}` : ""} | hm=${a.hm_3x3.toFixed(3)} (${a.cx.toFixed(0)},${a.cy.toFixed(0)})`
          )
        ).join("")
      : `<div class="db-empty">无新增漏检</div>`;

    const fixedFpHtml = d.fixed_fp.length
      ? d.fixed_fp.map((fp) => {
          const kind = fp.fp_kind === "id_mismatch"
            ? `ID错配 vs ${fp.gt_hero_name}(#${fp.gt_hero_id})`
            : fp.fp_kind === "misloc"
            ? `偏移 ${fp.err_px.toFixed(1)}px`
            : fmtCat(fp.category);
          return mkItem(
            fp.cx,
            fp.cy,
            "db-fixed-fp",
            `${fp.hero_name} (#${fp.hero_id})`,
            kind,
            `BEFORE d=${fp.det_score.toFixed(3)} c=${fp.cos_sim.toFixed(3)} (${fp.cx.toFixed(0)},${fp.cy.toFixed(0)})${fp.landmark ? ` @${fp.landmark}` : ""}`
          );
        }).join("")
      : `<div class="db-empty">无消除误报</div>`;

    const newFpHtml = d.new_fp.length
      ? d.new_fp.map((fp) => {
          const kind = fp.fp_kind === "id_mismatch"
            ? `ID错配 vs ${fp.gt_hero_name}(#${fp.gt_hero_id})`
            : fp.fp_kind === "misloc"
            ? `偏移 ${fp.err_px.toFixed(1)}px`
            : fmtCat(fp.category);
          return mkItem(
            fp.cx,
            fp.cy,
            "db-new-fp",
            `${fp.hero_name} (#${fp.hero_id})`,
            kind,
            `AFTER d=${fp.det_score.toFixed(3)} c=${fp.cos_sim.toFixed(3)} (${fp.cx.toFixed(0)},${fp.cy.toFixed(0)})${fp.landmark ? ` @${fp.landmark}` : ""}`
          );
        }).join("")
      : `<div class="db-empty">无新增误报</div>`;

    el("e2eDiffGrid").innerHTML = `
      <div class="diff-bucket"><div class="db-head"><span class="db-fixed-fn">新增命中 (Fixed FN)</span><span>${d.fixed_fn.length}</span></div><div class="db-list">${fixedFnHtml}</div></div>
      <div class="diff-bucket"><div class="db-head"><span class="db-new-fn">新增漏检 (New FN)</span><span>${d.new_fn.length}</span></div><div class="db-list">${newFnHtml}</div></div>
      <div class="diff-bucket"><div class="db-head"><span class="db-fixed-fp">消除误报 (Fixed FP)</span><span>${d.fixed_fp.length}</span></div><div class="db-list">${fixedFpHtml}</div></div>
      <div class="diff-bucket"><div class="db-head"><span class="db-new-fp">新增误报 (New FP)</span><span>${d.new_fp.length}</span></div><div class="db-list">${newFpHtml}</div></div>
    `;

    // Detector raw peak diff panel
    el("detDiffSummary").textContent = `Detector 原始峰值 Diff · FixedFN ${d.det_fixed_fn.length} · NewFN ${d.det_new_fn.length} · FixedFP ${d.det_fixed_fp.length} · NewFP ${d.det_new_fp.length}`;
    const detFixFn = d.det_fixed_fn.length
      ? d.det_fixed_fn.map(({ before: b, after: a }) =>
          mkItem(a.cx, a.cy, "db-fixed-fn", `${a.gt_hero_name} (#${a.gt_hero_id})`, `err ${a.err_px.toFixed(1)}px`, `原hm=${b.hm_3x3.toFixed(3)} → 现d=${a.det_score.toFixed(3)}`)
        ).join("")
      : `<div class="db-empty">无</div>`;
    const detNewFn = d.det_new_fn.length
      ? d.det_new_fn.map(({ after: a }) =>
          mkItem(a.cx, a.cy, "db-new-fn", `${a.hero_name} (#${a.hero_id})`, fmtReason(a.reason), `hm=${a.hm_3x3.toFixed(3)} (${a.cx.toFixed(0)},${a.cy.toFixed(0)})`)
        ).join("")
      : `<div class="db-empty">无</div>`;
    const detFixFp = d.det_fixed_fp.length
      ? d.det_fixed_fp.map((p) =>
          mkItem(p.cx, p.cy, "db-fixed-fp", fmtCat(p.category), `d=${p.det_score.toFixed(3)}`, `@${p.landmark} (${p.cx.toFixed(0)},${p.cy.toFixed(0)})`)
        ).join("")
      : `<div class="db-empty">无</div>`;
    const detNewFp = d.det_new_fp.length
      ? d.det_new_fp.map((p) =>
          mkItem(p.cx, p.cy, "db-new-fp", fmtCat(p.category), `d=${p.det_score.toFixed(3)}`, `@${p.landmark} (${p.cx.toFixed(0)},${p.cy.toFixed(0)})`)
        ).join("")
      : `<div class="db-empty">无</div>`;
    el("detDiffGrid").innerHTML = `
      <div class="diff-bucket"><div class="db-head"><span class="db-fixed-fn">Det 新增命中</span><span>${d.det_fixed_fn.length}</span></div><div class="db-list">${detFixFn}</div></div>
      <div class="diff-bucket"><div class="db-head"><span class="db-new-fn">Det 新增漏检</span><span>${d.det_new_fn.length}</span></div><div class="db-list">${detNewFn}</div></div>
      <div class="diff-bucket"><div class="db-head"><span class="db-fixed-fp">Det 消除误报</span><span>${d.det_fixed_fp.length}</span></div><div class="db-list">${detFixFp}</div></div>
      <div class="diff-bucket"><div class="db-head"><span class="db-new-fp">Det 新增误报</span><span>${d.det_new_fp.length}</span></div><div class="db-list">${detNewFp}</div></div>
    `;

    // Persistent errors
    el("persistSummary").textContent = `持续未变化误差 · Persistent FN ${d.persistent_fn.length} · Persistent FP ${d.persistent_fp.length}`;
    const pFnHtml = d.persistent_fn.length
      ? d.persistent_fn.map(({ before: b, after: a }) =>
          mkItem(a.cx, a.cy, "db-new-fn", `${a.hero_name} (#${a.hero_id})`, `(${a.cx.toFixed(0)},${a.cy.toFixed(0)})`, `B: ${fmtReason(b.reason)} | A: ${fmtReason(a.reason)}`)
        ).join("")
      : `<div class="db-empty">无持续漏检</div>`;
    const pFpHtml = d.persistent_fp.length
      ? d.persistent_fp.map(({ before: b, after: a }) =>
          mkItem(a.cx, a.cy, "db-new-fp", `${a.hero_name} (#${a.hero_id})`, `(${a.cx.toFixed(0)},${a.cy.toFixed(0)})`, `B d=${b.det_score.toFixed(2)} c=${b.cos_sim.toFixed(2)} | A d=${a.det_score.toFixed(2)} c=${a.cos_sim.toFixed(2)}`)
        ).join("")
      : `<div class="db-empty">无持续误报</div>`;
    el("persistGrid").innerHTML = `
      <div class="diff-bucket"><div class="db-head"><span class="db-new-fn">持续漏检 (Persistent FN)</span><span>${d.persistent_fn.length}</span></div><div class="db-list">${pFnHtml}</div></div>
      <div class="diff-bucket"><div class="db-head"><span class="db-new-fp">持续误报 (Persistent FP)</span><span>${d.persistent_fp.length}</span></div><div class="db-list">${pFpHtml}</div></div>
    `;

    // Wire click-to-highlight
    document.querySelectorAll(".db-item[data-hx]").forEach((node) => {
      node.addEventListener("click", () => {
        const hx = Number(node.dataset.hx);
        const hy = Number(node.dataset.hy);
        if (state.zoom > 1) {
          const viewSpan = IMG_SIZE / state.zoom;
          state.panX = Math.max(0, Math.min(IMG_SIZE - viewSpan, hx - viewSpan / 2));
          state.panY = Math.max(0, Math.min(IMG_SIZE - viewSpan, hy - viewSpan / 2));
        }
        state.highlight = { x: hx, y: hy, expiresAt: performance.now() + 1800 };
        startPulseLoop();
      });
    });
  }

  function startPulseLoop() {
    if (rafPulseId !== null) return;
    const step = () => {
      drawCanvases();
      if (state.highlight && performance.now() < state.highlight.expiresAt) {
        rafPulseId = requestAnimationFrame(step);
      } else {
        state.highlight = null;
        rafPulseId = null;
        drawCanvases();
      }
    };
    rafPulseId = requestAnimationFrame(step);
  }

  function renderActiveFrame() {
    const pos = state.filtered.indexOf(state.selectedFrameIdx);
    el("prevBtn").disabled = pos <= 0;
    el("nextBtn").disabled = pos < 0 || pos >= state.filtered.length - 1;

    if (state.selectedFrameIdx < 0) {
      el("frameTitle").textContent = "无匹配帧";
      el("frameTags").innerHTML = "";
      el("frameMetricsBanner").innerHTML = "";
      el("leftHeadStats").textContent = "";
      el("rightHeadStats").textContent = "";
      el("e2eDiffGrid").innerHTML = "";
      drawCanvases();
      return;
    }

    const f = FRAMES[state.selectedFrameIdx];
    const bm = f.before.metrics;
    const am = f.after.metrics;
    const d = f.diff;

    el("frameTitle").textContent = f.image;
    el("frameTags").innerHTML = f.tags.map((t) => `<span class="pill" style="margin-right:3px;">${esc(t)}</span>`).join("");
    el("frameMetricsBanner").innerHTML = `
      E2E ${bm.id_f1.toFixed(1)}→${am.id_f1.toFixed(1)}% ${fmtDelta(d.delta_e2e_f1)}
      <span style="margin:0 4px;color:var(--border);">|</span>
      Det ${bm.det_f1.toFixed(1)}→${am.det_f1.toFixed(1)}% ${fmtDelta(d.delta_det_f1)}
    `;
    el("leftHeadStats").textContent = `E2E F1 ${bm.id_f1.toFixed(1)}% (TP ${bm.id_tp} FN ${bm.id_fn} FP ${bm.id_fp} SWAP ${bm.id_swaps}) | Det F1 ${bm.det_f1.toFixed(1)}% (FP ${bm.det_fp})`;
    el("rightHeadStats").textContent = `E2E F1 ${am.id_f1.toFixed(1)}% (TP ${am.id_tp} FN ${am.id_fn} FP ${am.id_fp} SWAP ${am.id_swaps}) | Det F1 ${am.det_f1.toFixed(1)}% (FP ${am.det_fp})`;

    loadImage(f.img_data_uri);
    renderDiffBuckets(f);
    drawCanvases();
  }

  function clampPan() {
    const viewSpan = IMG_SIZE / state.zoom;
    state.panX = Math.max(0, Math.min(IMG_SIZE - viewSpan, state.panX));
    state.panY = Math.max(0, Math.min(IMG_SIZE - viewSpan, state.panY));
  }

  function imgToCanvas(ix, iy, width, height) {
    const scaleX = (width / IMG_SIZE) * state.zoom;
    const scaleY = (height / IMG_SIZE) * state.zoom;
    return {
      x: (ix - state.panX) * scaleX,
      y: (iy - state.panY) * scaleY,
      sx: scaleX,
      sy: scaleY,
    };
  }

  function canvasToImg(cx, cy, width, height) {
    const scaleX = (width / IMG_SIZE) * state.zoom;
    const scaleY = (height / IMG_SIZE) * state.zoom;
    return {
      x: state.panX + cx / scaleX,
      y: state.panY + cy / scaleY,
    };
  }

  function drawLabelPill(ctx, text, x, y, fg, bg = "rgba(9,13,19,0.82)") {
    ctx.font = "600 10px 'Cascadia Code', Consolas, monospace";
    const m = ctx.measureText(text);
    const padX = 3;
    const w = m.width + padX * 2;
    const h = 13;
    const bx = Math.max(1, Math.min(ctx.canvas.clientWidth - w - 1, x));
    const by = Math.max(1, Math.min(ctx.canvas.clientHeight - h - 1, y));
    ctx.fillStyle = bg;
    ctx.fillRect(bx, by, w, h);
    ctx.fillStyle = fg;
    ctx.fillText(text, bx + padX, by + 10);
  }

  function drawOneCanvas(canvas, sideKey) {
    const wrap = canvas.parentElement;
    const cw = Math.max(100, wrap.clientWidth);
    const ch = Math.max(100, wrap.clientHeight);
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#070a0e";
    ctx.fillRect(0, 0, cw, ch);

    if (state.selectedFrameIdx < 0) return;
    const f = FRAMES[state.selectedFrameIdx];
    const side = f[sideKey];
    const imgRec = loadImage(f.img_data_uri);
    const viewSpan = IMG_SIZE / state.zoom;

    ctx.imageSmoothingEnabled = !state.layers.crisp;
    if (imgRec.loaded) {
      ctx.drawImage(imgRec.img, state.panX, state.panY, viewSpan, viewSpan, 0, 0, cw, ch);
    }

    const ptScale = (cw / IMG_SIZE) * state.zoom;

    // 1. Optional raw detector peaks layer (under or over depending on mode)
    if (state.layers.detTp) {
      for (const pk of side.det_peaks) {
        if (pk.status !== "tp") continue;
        const p = imgToCanvas(pk.cx, pk.cy, cw, ch);
        ctx.beginPath();
        ctx.arc(p.x, p.y, Math.max(3, 2.2 * ptScale), 0, Math.PI * 2);
        ctx.fillStyle = "rgba(148, 163, 184, 0.75)";
        ctx.fill();
      }
    }
    if (state.layers.detFp) {
      for (const pk of side.det_peaks) {
        if (pk.status !== "fp") continue;
        const p = imgToCanvas(pk.cx, pk.cy, cw, ch);
        const r = Math.max(5, 4.2 * ptScale);
        ctx.save();
        ctx.strokeStyle = "#fb923c";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.moveTo(p.x, p.y - r);
        ctx.lineTo(p.x + r, p.y);
        ctx.lineTo(p.x, p.y + r);
        ctx.lineTo(p.x - r, p.y);
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
        if (state.layers.labels && state.mode === "det") {
          drawLabelPill(ctx, `d=${pk.det_score.toFixed(2)}`, p.x + r + 2, p.y - 6, "#fdba74");
        }
      }
    }

    // 2. GT green boxes
    if (state.layers.gt) {
      for (const gt of f.gt) {
        const p = imgToCanvas(gt.cx, gt.cy, cw, ch);
        const half = Math.max(8, (gt.icon_px * 0.48) * ptScale);
        ctx.save();
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 1.8;
        ctx.strokeRect(p.x - half, p.y - half, half * 2, half * 2);
        ctx.restore();
      }
    }

    // 3. Error vector lines
    if (state.layers.links) {
      ctx.save();
      ctx.lineWidth = 1.3;
      for (const tp of side.e2e_tp) {
        const a = imgToCanvas(tp.cx, tp.cy, cw, ch);
        const b = imgToCanvas(tp.gt_cx, tp.gt_cy, cw, ch);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.8)";
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
      for (const fp of side.e2e_fp) {
        if (fp.gt_cx == null) continue;
        const a = imgToCanvas(fp.cx, fp.cy, cw, ch);
        const b = imgToCanvas(fp.gt_cx, fp.gt_cy, cw, ch);
        ctx.strokeStyle = fp.fp_kind === "id_mismatch" ? "rgba(245, 158, 11, 0.9)" : "rgba(192, 132, 252, 0.8)";
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();
    }

    // 4. FN red dashed box + X
    if (state.layers.fn) {
      const fnList = state.mode === "det" ? side.det_fn : side.e2e_fn;
      for (const fn of fnList) {
        const p = imgToCanvas(fn.cx, fn.cy, cw, ch);
        const half = Math.max(9, (fn.icon_px * 0.56) * ptScale);
        ctx.save();
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 2.0;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(p.x - half, p.y - half, half * 2, half * 2);
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(p.x - half * 0.65, p.y - half * 0.65);
        ctx.lineTo(p.x + half * 0.65, p.y + half * 0.65);
        ctx.moveTo(p.x + half * 0.65, p.y - half * 0.65);
        ctx.lineTo(p.x - half * 0.65, p.y + half * 0.65);
        ctx.stroke();
        ctx.restore();
        if (state.layers.labels) {
          const txt = fn.swap_pred_id ? `FN:${fn.hero_name}→${fn.swap_pred_name}` : `FN:${fn.hero_name}`;
          drawLabelPill(ctx, txt, p.x - half, p.y - half - 14, "#fca5a5", "rgba(55,14,18,0.88)");
        }
      }
    }

    // 5. TP blue circles
    if (state.layers.tp) {
      for (const tp of side.e2e_tp) {
        const p = imgToCanvas(tp.cx, tp.cy, cw, ch);
        const r = Math.max(7, (tp.icon_px * 0.44) * ptScale);
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        if (state.layers.labels) {
          const lbl = `d=${tp.det_score.toFixed(2)} c=${tp.cos_sim.toFixed(2)}`;
          drawLabelPill(ctx, lbl, p.x - r, p.y + r + 2, "#bae6fd", "rgba(9,25,38,0.86)");
        }
      }
    }

    // 6. FP / ID mismatch purple boxes
    if (state.layers.fp) {
      for (const fp of side.e2e_fp) {
        const p = imgToCanvas(fp.cx, fp.cy, cw, ch);
        const half = Math.max(9, (fp.icon_px * 0.50) * ptScale);
        const isSwap = fp.fp_kind === "id_mismatch";
        ctx.save();
        ctx.strokeStyle = isSwap ? "#e879f9" : "#c084fc";
        ctx.lineWidth = isSwap ? 2.4 : 2.0;
        ctx.strokeRect(p.x - half, p.y - half, half * 2, half * 2);
        ctx.restore();
        if (state.layers.labels) {
          const lbl = isSwap
            ? `错配:${fp.hero_name}≠${fp.gt_hero_name}`
            : `FP:${fp.hero_name}`;
          drawLabelPill(
            ctx,
            lbl,
            p.x - half,
            p.y + half + 2,
            isSwap ? "#fde68a" : "#e9d5ff",
            isSwap ? "rgba(62,24,78,0.9)" : "rgba(42,16,56,0.88)"
          );
        }
      }
    }

    // 7. Highlight pulse from diff list click
    if (state.highlight) {
      const rem = (state.highlight.expiresAt - performance.now()) / 1800;
      if (rem > 0) {
        const p = imgToCanvas(state.highlight.x, state.highlight.y, cw, ch);
        const pulse = 18 + Math.sin(performance.now() * 0.014) * 7;
        ctx.save();
        ctx.strokeStyle = `rgba(250, 204, 21, ${Math.min(1, rem * 1.3)})`;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(p.x, p.y, pulse, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }

    // 8. Synchronized crosshair
    if (state.cursor) {
      const p = imgToCanvas(state.cursor.x, state.cursor.y, cw, ch);
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(p.x, 0);
      ctx.lineTo(p.x, ch);
      ctx.moveTo(0, p.y);
      ctx.lineTo(cw, p.y);
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawCanvases() {
    drawOneCanvas(el("canvasBefore"), "before");
    drawOneCanvas(el("canvasAfter"), "after");
    el("zoomLabel").textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function findHoveredItems(f, sideKey, ix, iy) {
    const side = f[sideKey];
    const hitR = 11 / Math.max(1, state.zoom * 0.65);
    const hits = [];
    const check = (list, type, enabled) => {
      if (!enabled) return;
      for (const obj of list) {
        const d = Math.hypot(ix - obj.cx, iy - obj.cy);
        if (d <= hitR) hits.push({ d, type, obj });
      }
    };
    check(side.e2e_fp, "FP", state.layers.fp);
    check(side.e2e_tp, "TP", state.layers.tp);
    check(state.mode === "det" ? side.det_fn : side.e2e_fn, "FN", state.layers.fn);
    if (state.layers.detFp) {
      check(side.det_peaks.filter((p) => p.status === "fp"), "DET_FP", true);
    }
    if (state.layers.detTp) {
      check(side.det_peaks.filter((p) => p.status === "tp"), "DET_TP", true);
    }
    check(f.gt, "GT", state.layers.gt);
    hits.sort((a, b) => a.d - b.d);
    return hits.slice(0, 3);
  }

  function renderTooltip(hits, f, sideKey, clientX, clientY) {
    const tt = el("tooltip");
    if (!hits.length) {
      tt.style.display = "none";
      return;
    }
    const row = (k, v) => `<div class="tt-row"><span class="tt-k">${esc(k)}</span><span>${esc(v)}</span></div>`;
    const parts = hits.map(({ type, obj }) => {
      if (type === "TP") {
        return `<div style="margin-bottom:4px;">
          <div class="tt-title" style="color:var(--tp);">TP · ${esc(obj.hero_name)} (#${obj.hero_id})</div>
          ${row("coords", `(${obj.cx.toFixed(1)}, ${obj.cy.toFixed(1)})`)}
          ${row("err", `${obj.err_px.toFixed(2)} px`)}
          ${row("det / cos / joint", `${obj.det_score.toFixed(3)} / ${obj.cos_sim.toFixed(3)} / ${obj.joint.toFixed(3)}`)}
          ${row("occluded", obj.occluded ? "true" : "false")}
        </div>`;
      }
      if (type === "FP") {
        const title = obj.fp_kind === "id_mismatch"
          ? `ID错配 · 预测 ${obj.hero_name}(#${obj.hero_id}) vs GT ${obj.gt_hero_name}(#${obj.gt_hero_id})`
          : obj.fp_kind === "misloc"
          ? `FP(偏移) · ${obj.hero_name} (#${obj.hero_id})`
          : `FP(误检) · ${obj.hero_name} (#${obj.hero_id})`;
        return `<div style="margin-bottom:4px;">
          <div class="tt-title" style="color:${obj.fp_kind === "id_mismatch" ? "var(--swap)" : "var(--fp)"};">${esc(title)}</div>
          ${row("coords", `(${obj.cx.toFixed(1)}, ${obj.cy.toFixed(1)})`)}
          ${obj.err_px != null ? row("err vs GT", `${obj.err_px.toFixed(2)} px`) : ""}
          ${row("det / cos / joint", `${obj.det_score.toFixed(3)} / ${obj.cos_sim.toFixed(3)} / ${obj.joint.toFixed(3)}`)}
          ${obj.category ? row("归因", fmtCat(obj.category)) : ""}
          ${obj.landmark ? row("地标", obj.landmark) : ""}
        </div>`;
      }
      if (type === "FN") {
        return `<div style="margin-bottom:4px;">
          <div class="tt-title" style="color:var(--fn);">FN · ${esc(obj.hero_name)} (#${obj.hero_id})</div>
          ${row("GT coords", `(${obj.cx.toFixed(1)}, ${obj.cy.toFixed(1)})`)}
          ${row("reason", fmtReason(obj.reason))}
          ${row("hm_3x3", obj.hm_3x3.toFixed(3))}
          ${obj.swap_pred_name ? row("误判为", `${obj.swap_pred_name}(#${obj.swap_pred_id}) c=${obj.swap_cos.toFixed(2)}`) : ""}
          ${obj.near_pk_d != null ? row("最近峰值", `${obj.near_pk_d.toFixed(1)}px (d=${obj.near_pk_ds.toFixed(2)})`) : ""}
          ${row("occluded", obj.occluded ? "true" : "false")}
        </div>`;
      }
      if (type === "DET_FP") {
        return `<div style="margin-bottom:4px;">
          <div class="tt-title" style="color:var(--det-fp);">Det 原始误检峰值</div>
          ${row("coords", `(${obj.cx.toFixed(1)}, ${obj.cy.toFixed(1)})`)}
          ${row("det_score", obj.det_score.toFixed(4))}
          ${row("归因", fmtCat(obj.category))}
          ${row("地标", obj.landmark)}
          ${row("d_hero / diff", `${obj.d_hero.toFixed(1)}px / ${obj.diff.toFixed(1)}`)}
        </div>`;
      }
      if (type === "DET_TP") {
        return `<div style="margin-bottom:4px;">
          <div class="tt-title" style="color:var(--det-tp);">Det 命中 · ${esc(obj.gt_hero_name)} (#${obj.gt_hero_id})</div>
          ${row("err / det", `${obj.err_px.toFixed(2)}px / ${obj.det_score.toFixed(3)}`)}
        </div>`;
      }
      return `<div style="margin-bottom:4px;">
        <div class="tt-title" style="color:var(--gt);">GT · ${esc(obj.hero_name)} (#${obj.hero_id})</div>
        ${row("coords", `(${obj.cx.toFixed(1)}, ${obj.cy.toFixed(1)})`)}
        ${row("icon_px / occ", `${obj.icon_px.toFixed(1)} / ${obj.occluded ? "true" : "false"}`)}
      </div>`;
    }).join(`<hr style="border:none;border-top:1px solid #263447;margin:4px 0;">`);

    tt.innerHTML = `<div style="color:var(--muted);font-size:10px;margin-bottom:3px;">${sideKey.toUpperCase()} · ${esc(f.tags.join(", "))}</div>${parts}`;
    tt.style.display = "block";
    const left = Math.min(window.innerWidth - 325, clientX + 14);
    const top = Math.min(window.innerHeight - 200, clientY + 14);
    tt.style.left = `${Math.max(8, left)}px`;
    tt.style.top = `${Math.max(8, top)}px`;
  }

  function bindCanvasInteractions(canvas, sideKey) {
    let dragging = false;
    let startX = 0, startY = 0, origPanX = 0, origPanY = 0;

    canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || state.zoom <= 1) return;
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      origPanX = state.panX;
      origPanY = state.panY;
    });
    window.addEventListener("mouseup", () => { dragging = false; });

    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      if (dragging) {
        const scaleX = (rect.width / IMG_SIZE) * state.zoom;
        const scaleY = (rect.height / IMG_SIZE) * state.zoom;
        state.panX = origPanX - (e.clientX - startX) / scaleX;
        state.panY = origPanY - (e.clientY - startY) / scaleY;
        clampPan();
        drawCanvases();
        el("tooltip").style.display = "none";
        return;
      }
      const pt = canvasToImg(cx, cy, rect.width, rect.height);
      state.cursor = { x: pt.x, y: pt.y, side: sideKey };
      drawCanvases();
      if (state.selectedFrameIdx >= 0) {
        const f = FRAMES[state.selectedFrameIdx];
        const hits = findHoveredItems(f, sideKey, pt.x, pt.y);
        renderTooltip(hits, f, sideKey, e.clientX, e.clientY);
      }
    });

    canvas.addEventListener("mouseleave", () => {
      state.cursor = null;
      el("tooltip").style.display = "none";
      drawCanvases();
    });

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const beforePt = canvasToImg(cx, cy, rect.width, rect.height);
      const factor = e.deltaY < 0 ? 1.25 : 0.8;
      state.zoom = Math.max(1, Math.min(8, state.zoom * factor));
      const newSpan = IMG_SIZE / state.zoom;
      state.panX = beforePt.x - (cx / rect.width) * newSpan;
      state.panY = beforePt.y - (cy / rect.height) * newSpan;
      clampPan();
      drawCanvases();
    }, { passive: false });
  }

  function stepFrame(delta) {
    if (!state.filtered.length) return;
    const pos = state.filtered.indexOf(state.selectedFrameIdx);
    const nextPos = Math.max(0, Math.min(state.filtered.length - 1, (pos < 0 ? 0 : pos) + delta));
    state.selectedFrameIdx = state.filtered[nextPos];
    renderSidebar();
    renderActiveFrame();
  }

  function bindUi() {
    el("modeE2eBtn").addEventListener("click", () => {
      state.mode = "e2e";
      el("modeE2eBtn").classList.add("active");
      el("modeDetBtn").classList.remove("active");
      applyFilters(true);
    });
    el("modeDetBtn").addEventListener("click", () => {
      state.mode = "det";
      el("modeDetBtn").classList.add("active");
      el("modeE2eBtn").classList.remove("active");
      state.layers.detFp = true;
      el("chkDetFp").checked = true;
      el("detDiffDetails").open = true;
      applyFilters(true);
    });

    document.querySelectorAll("#filterRow .fbtn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#filterRow .fbtn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.filter = btn.dataset.filter;
        applyFilters(true);
      });
    });

    el("tagSelect").addEventListener("change", (e) => {
      state.tag = e.target.value;
      applyFilters(true);
    });

    el("prevBtn").addEventListener("click", () => stepFrame(-1));
    el("nextBtn").addEventListener("click", () => stepFrame(1));

    const bindChk = (id, key) => {
      el(id).addEventListener("change", (e) => {
        state.layers[key] = e.target.checked;
        drawCanvases();
      });
    };
    bindChk("chkGt", "gt");
    bindChk("chkTp", "tp");
    bindChk("chkFn", "fn");
    bindChk("chkFp", "fp");
    bindChk("chkDetFp", "detFp");
    bindChk("chkDetTp", "detTp");
    bindChk("chkLinks", "links");
    bindChk("chkLabels", "labels");
    bindChk("chkCrisp", "crisp");

    el("zoomInBtn").addEventListener("click", () => {
      const cx = state.panX + IMG_SIZE / state.zoom / 2;
      const cy = state.panY + IMG_SIZE / state.zoom / 2;
      state.zoom = Math.min(8, state.zoom * 1.5);
      state.panX = cx - IMG_SIZE / state.zoom / 2;
      state.panY = cy - IMG_SIZE / state.zoom / 2;
      clampPan();
      drawCanvases();
    });
    el("zoomOutBtn").addEventListener("click", () => {
      const cx = state.panX + IMG_SIZE / state.zoom / 2;
      const cy = state.panY + IMG_SIZE / state.zoom / 2;
      state.zoom = Math.max(1, state.zoom / 1.5);
      state.panX = cx - IMG_SIZE / state.zoom / 2;
      state.panY = cy - IMG_SIZE / state.zoom / 2;
      clampPan();
      drawCanvases();
    });
    el("zoomResetBtn").addEventListener("click", () => {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      drawCanvases();
    });

    bindCanvasInteractions(el("canvasBefore"), "before");
    bindCanvasInteractions(el("canvasAfter"), "after");

    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "ArrowLeft" || e.key === "ArrowUp" || e.key === "k") {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "j") {
        e.preventDefault();
        stepFrame(1);
      }
    });
    window.addEventListener("resize", () => drawCanvases());
  }

  initHeaderAndKpis();
  bindUi();
  applyFilters(false);
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
