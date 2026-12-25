"""Real-frame Sim-to-Real minimap CV regression benchmark & manifest bootstrapper.

Provides a repeatable evaluation harness for the embedded pure-Rust `tract-onnx`
minimap models (`assets/models/minimap_detector.onnx` + `icon_encoder.onnx`):

  1. `init-manifest`: bootstraps a JSON ground-truth manifest from frames captured by
     `capture_live_frames.py`, pre-filling ONNX pseudo-labels so annotating 30-50 real
     frames only requires quick coordinate/ID corrections.
  2. `eval`: runs exact Hungarian 1-to-1 end-to-end detection + zero-shot Siamese Re-ID
     against a labeled `manifest.json`, reporting overall & per-tag slice Precision /
     Recall / F1 / mean pixel error and worst failure cases, with optional `--min-f1`
     regression gating.
  3. `self-test`: verifies the entire ONNX runtime benchmark harness end-to-end on
     freshly synthesized 7.42a unseen-hero scenes using local VPK assets.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.optimize import linear_sum_assignment

from synth import (
    CROP_SIZE,
    IMG_SIZE,
    STRIDE,
    VpkAssetBank,
    composite_vpk_template_rgb,
    crop_overview_to_block,
    default_data_dir,
    extract_minimap_crop_rgb,
    overview_uv_to_block_uv,
    synthesize_minimap_scene,
)
from train import decode_detector_output


TARGET_DOTA_PATCH = "7.42a"


class MapGeometry742a:
    """7.42a static minimap geometry in 256x256 #minimap_block pixel space for D1 error attribution."""

    def __init__(self, data_dir: Path) -> None:
        self.towers: List[Tuple[float, float, bool]] = []
        self.camps: List[Tuple[float, float]] = []
        self.objectives: List[Tuple[str, float, float]] = []
        self.lane_pts: List[Tuple[float, float]] = []
        self.base_centers: List[Tuple[float, float]] = []

        geom_path = data_dir / "cache" / f"map_geometry_{TARGET_DOTA_PATCH}.json"
        if not geom_path.exists():
            return
        g = json.loads(geom_path.read_text(encoding="utf-8"))
        if g.get("patch") != TARGET_DOTA_PATCH:
            raise ValueError(
                f"Map geometry patch mismatch: expected {TARGET_DOTA_PATCH}, got {g.get('patch')}"
            )

        ov = g["overview"]
        pos_x = float(ov["pos_x"])
        pos_y = float(ov["pos_y"])
        span = float(ov["scale"]) * float(ov["overview_res"])

        rad_base_pts: List[Tuple[float, float]] = []
        dire_base_pts: List[Tuple[float, float]] = []
        for t in g.get("towers", []):
            u, v = t["uv"]
            bu, bv = overview_uv_to_block_uv(float(u), float(v))
            px, py = bu * IMG_SIZE, bv * IMG_SIZE
            is_rad = t.get("side") == "radiant"
            self.towers.append((px, py, is_rad))
            tier = int(t.get("tier", 0))
            if tier >= 3:
                (rad_base_pts if is_rad else dire_base_pts).append((px, py))

        # Derive Radiant / Dire base cluster centers directly from 7.42a T3/T4 tower coordinates
        for pts in (rad_base_pts, dire_base_pts):
            if pts:
                self.base_centers.append(
                    (
                        float(np.mean([p[0] for p in pts])),
                        float(np.mean([p[1] for p in pts])),
                    )
                )

        for c in g.get("camps", []):
            u, v = c["uv"]
            bu, bv = overview_uv_to_block_uv(float(u), float(v))
            self.camps.append((bu * IMG_SIZE, bv * IMG_SIZE))

        for obj in g.get("objectives", []):
            u, v = obj["uv"]
            bu, bv = overview_uv_to_block_uv(float(u), float(v))
            self.objectives.append((str(obj.get("kind", "")), bu * IMG_SIZE, bv * IMG_SIZE))

        for spline in g.get("lane_splines", []):
            for wx, wy in spline:
                u = max(0.0, min(1.0, (float(wx) - pos_x) / span))
                v = max(0.0, min(1.0, (pos_y - float(wy)) / span))
                bu, bv = overview_uv_to_block_uv(u, v)
                self.lane_pts.append((bu * IMG_SIZE, bv * IMG_SIZE))

    def nearest_info(self, x: float, y: float) -> Dict[str, Any]:
        d_tower = min((math.hypot(x - tx, y - ty) for tx, ty, _ in self.towers), default=999.0)
        d_camp = min((math.hypot(x - cx, y - cy) for cx, cy in self.camps), default=999.0)
        d_obj, obj_kind = min(
            ((math.hypot(x - ox, y - oy), k) for k, ox, oy in self.objectives),
            default=(999.0, ""),
        )
        d_lane = min((math.hypot(x - lx, y - ly) for lx, ly in self.lane_pts), default=999.0)
        d_base = min((math.hypot(x - bx, y - by) for bx, by in self.base_centers), default=999.0)
        return {
            "d_tower": d_tower,
            "d_camp": d_camp,
            "d_obj": d_obj,
            "obj_kind": obj_kind,
            "d_lane": d_lane,
            "d_base": d_base,
        }

    def describe_point(self, x: float, y: float) -> str:
        info = self.nearest_info(x, y)
        if info["d_obj"] <= 14.0:
            return f"{info['obj_kind']}({info['d_obj']:.0f}px)"
        if info["d_base"] <= 34.0:
            return f"base_buildings({info['d_base']:.0f}px)"
        if info["d_tower"] <= 12.0:
            return f"tower({info['d_tower']:.0f}px)"
        if info["d_camp"] <= 10.0:
            return f"neutral_camp({info['d_camp']:.0f}px)"
        if info["d_lane"] <= 12.0:
            return f"lane({info['d_lane']:.0f}px)"
        return "jungle/river"


class OnnxMinimapRunner:
    """Exact Python mirror of `src/minimap_nn.rs` inference + Hungarian assignment."""

    def __init__(
        self,
        det_onnx: Path = Path("assets/models/minimap_detector.onnx"),
        enc_onnx: Path = Path("assets/models/icon_encoder.onnx"),
        data_dir: Optional[Path] = None,
    ) -> None:
        self.data_dir = data_dir or default_data_dir()
        self.det_sess = ort.InferenceSession(str(det_onnx), providers=["CPUExecutionProvider"])
        self.enc_sess = ort.InferenceSession(str(enc_onnx), providers=["CPUExecutionProvider"])
        self._hero_embs_cache: Dict[int, np.ndarray] = {}
        self._bg_cache: Dict[bool, Optional[np.ndarray]] = {}

    def encode_crop(self, crop_chw: np.ndarray) -> np.ndarray:
        return self.enc_sess.run(["embedding"], {"input": crop_chw[None].astype(np.float32)})[0][0]

    def hero_embeddings(self, hero_id: int) -> Optional[np.ndarray]:
        if hero_id in self._hero_embs_cache:
            return self._hero_embs_cache[hero_id]
        paths = sorted((self.data_dir / "minimap_icons").glob(f"{hero_id}_*.png"))
        if not paths:
            return None
        embs = []
        for p in paths:
            tpl = composite_vpk_template_rgb(Image.open(p).convert("RGBA"), CROP_SIZE)
            embs.append(self.encode_crop(np.transpose(tpl, (2, 0, 1))))
        arr = np.stack(embs, axis=0)
        self._hero_embs_cache[hero_id] = arr
        return arr

    def backdrop_256(self, simple_bg: bool) -> Optional[np.ndarray]:
        if simple_bg in self._bg_cache:
            return self._bg_cache[simple_bg]
        fname = "map_overview_minimal_7.42a.png" if simple_bg else "map_overview_7.42a.png"
        p = self.data_dir / "cache" / fname
        if not p.exists():
            self._bg_cache[simple_bg] = None
            return None
        bg = crop_overview_to_block(Image.open(p).convert("RGB"), IMG_SIZE)
        arr = np.asarray(bg, dtype=np.float32)
        self._bg_cache[simple_bg] = arr
        return arr

    def predict_frame_detailed(
        self,
        frame_rgb_256: np.ndarray,
        roster_ids: Sequence[int],
        simple_bg: bool = True,
        det_thresh: float = 0.045,
        cos_thresh: float = 0.47,
        joint_thresh: float = 0.48,
        residual_override_u8: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[float, float, float, float]], List[Dict[str, Any]], np.ndarray]:
        """Returns `(raw_peaks, matched_heroes, raw_detector_output[4,64,64])`."""
        fr = frame_rgb_256.astype(np.float32)
        if residual_override_u8 is not None:
            res = residual_override_u8.astype(np.float32) / 255.0
        else:
            bd = self.backdrop_256(simple_bg)
            if bd is not None:
                res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0) / 255.0
            else:
                res = np.full_like(fr, 128.0 / 255.0)
        x = np.transpose(np.concatenate([fr / 255.0, res], axis=2), (2, 0, 1))[None].astype(np.float32)
        out = self.det_sess.run(["output"], {"input": x})[0][0]
        peaks = decode_detector_output(out, score_thresh=det_thresh, max_peaks=20, min_dist_px=5.8)

        valid_roster = [int(h) for h in roster_ids if int(h) > 0 and self.hero_embeddings(int(h)) is not None]
        if not peaks or not valid_roster:
            return peaks, [], out

        peak_embs = [
            self.encode_crop(np.transpose(extract_minimap_crop_rgb(fr, cx, cy, sz), (2, 0, 1)))
            for cx, cy, sz, _ in peaks
        ]

        sim_mat = np.full((len(peaks), len(valid_roster)), -1.0, dtype=np.float32)
        score_mat = np.full((len(peaks), len(valid_roster)), -1.0, dtype=np.float32)
        for pi, pe in enumerate(peak_embs):
            ds = peaks[pi][3]
            for ri, hid in enumerate(valid_roster):
                em = self.hero_embeddings(hid)
                assert em is not None
                c = float(np.max(em @ pe))
                sim_mat[pi, ri] = c
                score_mat[pi, ri] = 0.35 * ds + 0.65 * c

        rows, cols = linear_sum_assignment(-score_mat)
        matched: List[Dict[str, Any]] = []
        for r, c in zip(rows.tolist(), cols.tolist()):
            cos_sim = float(sim_mat[r, c])
            joint = float(score_mat[r, c])
            if cos_sim >= cos_thresh and joint >= joint_thresh:
                cx, cy, sz, ds = peaks[r]
                matched.append(
                    {
                        "hero_id": valid_roster[c],
                        "cx": round(float(cx), 2),
                        "cy": round(float(cy), 2),
                        "icon_px": round(float(sz), 2),
                        "det_score": round(float(ds), 4),
                        "cos_sim": round(cos_sim, 4),
                        "joint": round(joint, 4),
                    }
                )
        return peaks, matched, out

    def predict_frame(
        self,
        frame_rgb_256: np.ndarray,
        roster_ids: Sequence[int],
        simple_bg: bool = True,
        det_thresh: float = 0.045,
        cos_thresh: float = 0.47,
        joint_thresh: float = 0.48,
        residual_override_u8: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[float, float, float, float]], List[Dict[str, Any]]]:
        """Returns `(raw_peaks, matched_heroes)` matching Rust `match_roster_peaks`."""
        peaks, matched, _ = self.predict_frame_detailed(
            frame_rgb_256,
            roster_ids,
            simple_bg=simple_bg,
            det_thresh=det_thresh,
            cos_thresh=cos_thresh,
            joint_thresh=joint_thresh,
            residual_override_u8=residual_override_u8,
        )
        return peaks, matched


def load_hero_name_lookup(data_dir: Path) -> Tuple[Dict[int, str], Dict[str, int]]:
    by_id: Dict[int, str] = {}
    by_name: Dict[str, int] = {}
    hp = data_dir / "cache" / "heroes.json"
    if not hp.exists():
        return by_id, by_name
    raw = json.loads(hp.read_text(encoding="utf-8"))
    hlist = raw.get("heroes", raw) if isinstance(raw, dict) else raw
    if isinstance(hlist, dict):
        hlist = list(hlist.values())
    for h in hlist:
        if not isinstance(h, dict) or "id" not in h:
            continue
        hid = int(h["id"])
        label = str(h.get("zh_name") or h.get("localized_name") or hid)
        by_id[hid] = label
        for k in ("zh_name", "localized_name", "name"):
            v = h.get(k)
            if v:
                by_name[str(v).strip()] = hid
    return by_id, by_name


def cmd_init_manifest(args: argparse.Namespace) -> int:
    capture_dir: Path = args.dir
    meta_path = capture_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    data_dir = default_data_dir()
    _, by_name = load_hero_name_lookup(data_dir)

    enemy_ids = [int(x) for x in meta.get("enemy_ids", []) if int(x) > 0]
    if not enemy_ids:
        enemy_ids = [by_name[n] for n in meta.get("enemy_names", []) if n in by_name]
    ally_ids = [int(x) for x in meta.get("ally_ids", []) if int(x) > 0]
    if not ally_ids and args.allies:
        ally_ids = [by_name[s.strip()] for s in args.allies.split(",") if s.strip() in by_name]

    roster = list(dict.fromkeys(enemy_ids + ally_ids))
    simple_bg = bool(meta.get("simple_bg", True))
    res_tag = str(meta.get("resolution", args.resolution))
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    tags.append("simple_bg" if simple_bg else "standard_bg")
    if res_tag:
        tags.append(res_tag)
    tags = list(dict.fromkeys(tags))

    runner = OnnxMinimapRunner(args.det_onnx, args.enc_onnx, data_dir=data_dir)
    frame_paths = sorted((capture_dir / "frames").glob("t*_raw.png"))
    if not frame_paths:
        frame_paths = sorted(capture_dir.glob("*.png"))

    entries = []
    for fp in frame_paths:
        img = Image.open(fp).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        _, matched = runner.predict_frame(
            np.asarray(img, dtype=np.float32),
            roster,
            simple_bg=simple_bg,
            det_thresh=args.det_thresh,
            cos_thresh=args.cos_thresh,
            joint_thresh=args.joint_thresh,
        )
        entries.append(
            {
                "image": str(fp.relative_to(capture_dir)).replace("\\", "/"),
                "resolution": res_tag,
                "simple_bg": simple_bg,
                "tags": tags,
                "enemy_ids": enemy_ids,
                "ally_ids": ally_ids,
                "verified": False,
                "annotations": [
                    {
                        "hero_id": m["hero_id"],
                        "cx": m["cx"],
                        "cy": m["cy"],
                        "icon_px": m["icon_px"],
                        "occluded": False,
                    }
                    for m in matched
                ],
            }
        )

    out_path = args.out or (capture_dir / "manifest.json")
    manifest = {
        "patch": TARGET_DOTA_PATCH,
        "schema_version": 1,
        "notes": "Review and correct annotations (256x256 minimap coords), then set verified=true before running benchmark_real.py eval or finetune_real.py.",
        "frames": entries,
    }
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Bootstrapped manifest -> {out_path} ({len(entries)} frames, roster={len(roster)} heroes)")
    return 0


def score_predictions(
    gt_items: Sequence[Dict[str, Any]],
    peaks: Sequence[Tuple[float, float, float, float]],
    preds: Sequence[Dict[str, Any]],
    match_radius_px: float = 7.0,
) -> Dict[str, Any]:
    """Computes both class-agnostic detector metrics and end-to-end identity metrics."""
    # 1. Detector metrics
    used_gt_det = set()
    det_tp = 0
    det_fp = 0
    det_errs: List[float] = []
    for pcx, pcy, _, _ in peaks:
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
            used_gt_det.add(best_i)
            det_tp += 1
            det_errs.append(best_d)
        else:
            det_fp += 1
    det_fn = len(gt_items) - len(used_gt_det)

    # 2. End-to-end hero identity metrics
    pred_by_hid = {int(p["hero_id"]): p for p in preds}
    gt_by_hid = {int(g["hero_id"]): g for g in gt_items}
    id_tp = 0
    id_fp = 0
    id_fn = 0
    id_errs: List[float] = []
    failures: List[str] = []

    for hid, gt in gt_by_hid.items():
        pr = pred_by_hid.get(hid)
        if pr is not None:
            d = math.hypot(float(pr["cx"]) - float(gt["cx"]), float(pr["cy"]) - float(gt["cy"]))
            if d <= match_radius_px:
                id_tp += 1
                id_errs.append(d)
            else:
                id_fp += 1
                id_fn += 1
                failures.append(f"MISLOC hero={hid} pred=({pr['cx']:.0f},{pr['cy']:.0f}) gt=({gt['cx']:.0f},{gt['cy']:.0f}) d={d:.1f}px")
        else:
            id_fn += 1
            failures.append(f"FN hero={hid} gt=({gt['cx']:.0f},{gt['cy']:.0f})")

    for hid, pr in pred_by_hid.items():
        if hid not in gt_by_hid:
            id_fp += 1
            failures.append(f"FP hero={hid} pred=({pr['cx']:.0f},{pr['cy']:.0f}) cos={pr['cos_sim']:.2f}")

    return {
        "det_tp": det_tp,
        "det_fp": det_fp,
        "det_fn": det_fn,
        "det_errs": det_errs,
        "id_tp": id_tp,
        "id_fp": id_fp,
        "id_fn": id_fn,
        "id_errs": id_errs,
        "failures": failures,
    }


def summarize_bucket(stats: Dict[str, Any]) -> Dict[str, float]:
    def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-8, p + r)
        return p, r, f1

    dp, dr, df1 = prf(stats["det_tp"], stats["det_fp"], stats["det_fn"])
    ip, ir, if1 = prf(stats["id_tp"], stats["id_fp"], stats["id_fn"])
    return {
        "frames": stats["frames"],
        "det_precision": round(dp * 100.0, 2),
        "det_recall": round(dr * 100.0, 2),
        "det_f1": round(df1 * 100.0, 2),
        "det_px_err": round(float(np.mean(stats["det_errs"])) if stats["det_errs"] else 0.0, 2),
        "e2e_precision": round(ip * 100.0, 2),
        "e2e_recall": round(ir * 100.0, 2),
        "e2e_f1": round(if1 * 100.0, 2),
        "e2e_px_err": round(float(np.mean(stats["id_errs"])) if stats["id_errs"] else 0.0, 2),
    }


def new_bucket() -> Dict[str, Any]:
    return {
        "frames": 0,
        "det_tp": 0,
        "det_fp": 0,
        "det_fn": 0,
        "det_errs": [],
        "id_tp": 0,
        "id_fp": 0,
        "id_fn": 0,
        "id_errs": [],
    }


def accumulate(bucket: Dict[str, Any], s: Dict[str, Any]) -> None:
    bucket["frames"] += 1
    for k in ("det_tp", "det_fp", "det_fn", "id_tp", "id_fp", "id_fn"):
        bucket[k] += s[k]
    bucket["det_errs"].extend(s["det_errs"])
    bucket["id_errs"].extend(s["id_errs"])


def classify_fp_peak(
    frame_rgb: np.ndarray,
    backdrop_rgb: Optional[np.ndarray],
    geom: MapGeometry742a,
    gt_items: Sequence[Dict[str, Any]],
    pcx: float,
    pcy: float,
) -> Tuple[str, Dict[str, Any]]:
    """Attributes a detector false-positive peak to its 7.42a visual/geometric cause."""
    x0, x1 = max(0, int(round(pcx)) - 5), min(IMG_SIZE, int(round(pcx)) + 6)
    y0, y1 = max(0, int(round(pcy)) - 5), min(IMG_SIZE, int(round(pcy)) + 6)
    patch = frame_rgb[y0:y1, x0:x1]
    if patch.size == 0:
        return "camera_box_or_bg", {"d_hero": 999.0, "diff": 0.0, "landmark": "edge"}

    if backdrop_rgb is not None:
        bpatch = backdrop_rgb[y0:y1, x0:x1]
        diff = float(np.abs(patch - bpatch).mean())
    else:
        diff = 0.0

    r = patch[..., 0]
    g = patch[..., 1]
    b = patch[..., 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = (max_c - min_c) / np.maximum(1.0, max_c)
    bright_cyan_frac = float(np.mean((b >= 150.0) & (g >= 145.0) & (r <= 130.0)))
    bright_blue_purple_frac = float(np.mean((b >= 155.0) & ((b - r) >= 35.0) & (max_c >= 155.0)))
    bright_warm_glow_frac = float(np.mean((r >= 200.0) & (g >= 145.0) & (sat >= 0.35)))
    bright_white_frac = float(np.mean((r >= 175.0) & (g >= 175.0) & (b >= 175.0) & (sat <= 0.16)))
    green_eye_frac = float(np.mean((g >= 150.0) & ((g - b) >= 65.0) & (r >= 90.0)))
    team_red_frac = float(np.mean((r >= 165.0) & ((r - g) >= 75.0) & ((r - b) >= 65.0)))
    team_green_frac = float(np.mean((g >= 165.0) & ((g - r) >= 65.0) & ((g - b) >= 65.0)))
    team_color_frac = team_red_frac + team_green_frac

    d_hero = min(
        (math.hypot(pcx - float(gt["cx"]), pcy - float(gt["cy"])) for gt in gt_items),
        default=999.0,
    )
    info = geom.nearest_info(pcx, pcy)
    landmark = geom.describe_point(pcx, pcy)

    # Priority attribution matching D1 hard-negative taxonomy
    if d_hero < 16.0:
        # Check if bright spell/TP aura surrounds the hero or if it's arrow/clump bridge halo
        if (bright_cyan_frac >= 0.08 or bright_blue_purple_frac >= 0.12) and diff >= 35.0:
            cat = "spell_or_tp_effect"
        else:
            cat = "hero_clump_halo"
    elif info["d_base"] <= 34.0 and (team_color_frac >= 0.08 or bright_white_frac >= 0.05):
        cat = "tower_or_base"
    elif info["d_obj"] <= 11.5 and info["obj_kind"] in (
        "roshan_pit",
        "twin_gate",
        "lotus_pool",
        "outpost",
        "wisdom_shrine",
        "tormentor",
    ):
        cat = "map_landmark"
    elif info["d_obj"] <= 10.5 and info["obj_kind"] in ("power_rune", "bounty_rune"):
        cat = "ward_or_courier"
    elif (bright_cyan_frac >= 0.08 or bright_blue_purple_frac >= 0.10 or bright_warm_glow_frac >= 0.12) and diff >= 34.0:
        cat = "spell_or_tp_effect"
    elif green_eye_frac >= 0.07 or (bright_white_frac >= 0.08 and diff >= 35.0 and info["d_obj"] > 12.0):
        cat = "ward_or_courier"
    elif info["d_tower"] <= 9.5:
        cat = "tower_or_base"
    elif info["d_lane"] <= 12.0 and (team_color_frac >= 0.05 or diff >= 28.0):
        cat = "lane_creep_overlap"
    elif info["d_camp"] <= 8.5:
        cat = "map_landmark"
    elif diff >= 32.0 and (sat.mean() >= 0.22):
        cat = "ward_or_courier"
    else:
        cat = "camera_box_or_bg"

    meta = {
        "d_hero": round(d_hero, 1),
        "diff": round(diff, 1),
        "landmark": landmark,
    }
    return cat, meta


def new_instance_bucket() -> Dict[str, Any]:
    return {
        "gt_count": 0,
        "det_tp": 0,
        "e2e_tp": 0,
        "det_errs": [],
        "e2e_errs": [],
        "miss_low_hm": 0,
        "miss_clump_merge": 0,
        "miss_offset_reid": 0,
        "miss_misloc": 0,
    }


def summarize_instance_bucket(b: Dict[str, Any]) -> Dict[str, Any]:
    n = max(1, b["gt_count"])
    return {
        "gt_count": b["gt_count"],
        "det_recall": round(b["det_tp"] / n * 100.0, 2),
        "e2e_recall": round(b["e2e_tp"] / n * 100.0, 2),
        "det_px_err": round(float(np.mean(b["det_errs"])) if b["det_errs"] else 0.0, 2),
        "e2e_px_err": round(float(np.mean(b["e2e_errs"])) if b["e2e_errs"] else 0.0, 2),
        "miss_low_hm": b["miss_low_hm"],
        "miss_clump_merge": b["miss_clump_merge"],
        "miss_offset_reid": b["miss_offset_reid"],
        "miss_misloc": b["miss_misloc"],
    }


def analyze_frame_diagnostics(
    image_name: str,
    frame_rgb: np.ndarray,
    backdrop_rgb: Optional[np.ndarray],
    geom: MapGeometry742a,
    runner: OnnxMinimapRunner,
    gt_items: Sequence[Dict[str, Any]],
    peaks: Sequence[Tuple[float, float, float, float]],
    preds: Sequence[Dict[str, Any]],
    raw_out: np.ndarray,
    match_radius_px: float,
    det_thresh: float,
    instance_buckets: Dict[str, Dict[str, Any]],
    fp_records: List[Dict[str, Any]],
    miss_records: List[Dict[str, Any]],
) -> None:
    """Computes dota2-vis-style per-instance occlusion groups, miss root causes, and FP attribution."""
    hm = 1.0 / (1.0 + np.exp(-np.clip(raw_out[0], -20.0, 20.0)))

    # 1. Greedy peak-to-GT matching (exact mirror of score_predictions)
    used_gt_det: Dict[int, Tuple[int, float]] = {}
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
        else:
            cat, meta = classify_fp_peak(frame_rgb, backdrop_rgb, geom, gt_items, pcx, pcy)
            fp_records.append(
                {
                    "image": image_name,
                    "cx": round(float(pcx), 1),
                    "cy": round(float(pcy), 1),
                    "icon_px": round(float(psz), 1),
                    "det_score": round(float(ds), 4),
                    "category": cat,
                    **meta,
                }
            )

    # 2. Per-instance occlusion grouping & miss attribution
    pred_by_hid = {int(p["hero_id"]): p for p in preds}
    for gi, gt in enumerate(gt_items):
        hid = int(gt["hero_id"])
        gx, gy = float(gt["cx"]), float(gt["cy"])
        gsz = float(gt.get("icon_px", 22.0))
        occ = bool(gt.get("occluded", False))
        d_other = min(
            (math.hypot(gx - float(o["cx"]), gy - float(o["cy"])) for oi, o in enumerate(gt_items) if oi != gi),
            default=999.0,
        )
        info = geom.nearest_info(gx, gy)

        # Mutually exclusive primary occlusion group (dota2-vis style) + auxiliary slices
        if d_other < 15.0 or (occ and d_other < 26.0):
            primary_group = "tight_clump"
        elif not occ and d_other < 26.0:
            primary_group = "near_clump"
        elif occ:
            primary_group = "occluded_solo"
        else:
            primary_group = "isolated"

        slice_names = [primary_group]
        if occ:
            slice_names.append("occluded_gt")
        if info["d_lane"] <= 12.0:
            slice_names.append("lane_creep_zone")

        det_match = used_gt_det.get(gi)
        det_hit = det_match is not None
        pr = pred_by_hid.get(hid)
        e2e_d = math.hypot(float(pr["cx"]) - gx, float(pr["cy"]) - gy) if pr is not None else 999.0
        e2e_hit = pr is not None and e2e_d <= match_radius_px

        cell_x = int(np.clip(math.floor(gx / STRIDE), 0, hm.shape[1] - 1))
        cell_y = int(np.clip(math.floor(gy / STRIDE), 0, hm.shape[0] - 1))
        hm_3x3 = float(hm[max(0, cell_y - 1) : cell_y + 2, max(0, cell_x - 1) : cell_x + 2].max())

        root_cause = ""
        if not e2e_hit:
            if pr is not None and e2e_d > match_radius_px:
                root_cause = "misloc"
            elif det_hit:
                root_cause = "offset_or_reid"
            elif hm_3x3 < det_thresh:
                root_cause = "low_hm"
            else:
                root_cause = "clump_merge_nms"

        for sn in slice_names:
            b = instance_buckets[sn]
            b["gt_count"] += 1
            if det_hit:
                b["det_tp"] += 1
                b["det_errs"].append(det_match[1])
            if e2e_hit:
                b["e2e_tp"] += 1
                b["e2e_errs"].append(e2e_d)
            if root_cause == "low_hm":
                b["miss_low_hm"] += 1
            elif root_cause == "clump_merge_nms":
                b["miss_clump_merge"] += 1
            elif root_cause == "offset_or_reid":
                b["miss_offset_reid"] += 1
            elif root_cause == "misloc":
                b["miss_misloc"] += 1

        if not e2e_hit or not det_hit:
            if peaks:
                npk = min(peaks, key=lambda p: math.hypot(p[0] - gx, p[1] - gy))
                near_pk_d = math.hypot(npk[0] - gx, npk[1] - gy)
                near_pk_ds = float(npk[3])
                pk_sz = float(npk[2])
            else:
                npk = None
                near_pk_d, near_pk_ds, pk_sz = 999.0, 0.0, gsz

            em = runner.hero_embeddings(hid)
            gt_cos = -1.0
            pk_cos = -1.0
            if em is not None:
                gt_emb = runner.encode_crop(np.transpose(extract_minimap_crop_rgb(frame_rgb, gx, gy, gsz), (2, 0, 1)))
                gt_cos = float(np.max(em @ gt_emb))
                if npk is not None:
                    pk_emb = runner.encode_crop(
                        np.transpose(extract_minimap_crop_rgb(frame_rgb, npk[0], npk[1], pk_sz), (2, 0, 1))
                    )
                    pk_cos = float(np.max(em @ pk_emb))

            miss_records.append(
                {
                    "image": image_name,
                    "hero_id": hid,
                    "cx": round(gx, 1),
                    "cy": round(gy, 1),
                    "occluded": occ,
                    "d_other": round(d_other, 1),
                    "group": primary_group,
                    "hm_3x3": round(hm_3x3, 4),
                    "det_hit": det_hit,
                    "e2e_hit": e2e_hit,
                    "near_pk_d": round(near_pk_d, 1),
                    "near_pk_ds": round(near_pk_ds, 4),
                    "gt_cos": round(gt_cos, 3),
                    "pk_cos": round(pk_cos, 3),
                    "root_cause": root_cause or "det_miss_recovered",
                }
            )


def summarize_fp_diagnostics(
    fp_records: Sequence[Dict[str, Any]],
    n_frames: int,
    geom: MapGeometry742a,
) -> Dict[str, Any]:
    total = len(fp_records)
    by_cat_raw: Dict[str, List[float]] = defaultdict(list)
    grid_counts: Counter = Counter()
    for rec in fp_records:
        by_cat_raw[rec["category"]].append(float(rec["det_score"]))
        gx = int(rec["cx"] // 16) * 16 + 8
        gy = int(rec["cy"] // 16) * 16 + 8
        grid_counts[(gx, gy)] += 1

    by_category: Dict[str, Dict[str, Any]] = {}
    for cat, scores in sorted(by_cat_raw.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        by_category[cat] = {
            "count": len(scores),
            "share_pct": round(len(scores) / max(1, total) * 100.0, 1),
            "high_ge_015": sum(1 for s in scores if s >= 0.15),
            "high_ge_030": sum(1 for s in scores if s >= 0.30),
            "mean_ds": round(float(np.mean(scores)), 3),
            "max_ds": round(float(np.max(scores)), 3),
        }

    top_hotspots = [
        {
            "bin_center": [gx, gy],
            "count": cnt,
            "landmark": geom.describe_point(float(gx), float(gy)),
        }
        for (gx, gy), cnt in grid_counts.most_common(10)
    ]
    top_high_score = sorted(fp_records, key=lambda r: float(r["det_score"]), reverse=True)[:15]
    return {
        "total_fps": total,
        "fps_per_frame": round(total / max(1, n_frames), 2),
        "fps_ge_015": sum(1 for r in fp_records if float(r["det_score"]) >= 0.15),
        "fps_ge_030": sum(1 for r in fp_records if float(r["det_score"]) >= 0.30),
        "by_category": by_category,
        "top_spatial_hotspots": top_hotspots,
        "top_high_score_fps": top_high_score,
    }


def cmd_eval(args: argparse.Namespace) -> int:
    manifest_path: Path = args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("patch") != TARGET_DOTA_PATCH:
        raise ValueError(f"Manifest patch mismatch: expected {TARGET_DOTA_PATCH}, got {manifest.get('patch')}")

    base_dir = manifest_path.parent
    runner = OnnxMinimapRunner(args.det_onnx, args.enc_onnx)
    geom = MapGeometry742a(runner.data_dir)
    overall = new_bucket()
    by_tag: Dict[str, Dict[str, Any]] = defaultdict(new_bucket)
    instance_buckets: Dict[str, Dict[str, Any]] = defaultdict(new_instance_bucket)
    fp_records: List[Dict[str, Any]] = []
    miss_records: List[Dict[str, Any]] = []
    all_failures: List[Tuple[str, List[str]]] = []
    t0 = time.perf_counter()

    for entry in manifest.get("frames", []):
        if args.verified_only and not entry.get("verified", False):
            continue
        img_path = base_dir / entry["image"]
        if not img_path.exists():
            print(f"[WARN] Missing frame image: {img_path}", file=sys.stderr)
            continue
        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        img_arr = np.asarray(img, dtype=np.float32)
        roster = list(dict.fromkeys([int(h) for h in entry.get("enemy_ids", []) + entry.get("ally_ids", []) if int(h) > 0]))
        gt = entry.get("annotations", [])
        if not roster:
            roster = list(dict.fromkeys(int(a["hero_id"]) for a in gt))
        simple_bg = bool(entry.get("simple_bg", True))

        peaks, preds, raw_out = runner.predict_frame_detailed(
            img_arr,
            roster,
            simple_bg=simple_bg,
            det_thresh=args.det_thresh,
            cos_thresh=args.cos_thresh,
            joint_thresh=args.joint_thresh,
        )
        sc = score_predictions(gt, peaks, preds, match_radius_px=args.match_radius)
        accumulate(overall, sc)
        for tag in entry.get("tags", []):
            accumulate(by_tag[str(tag)], sc)
        if sc["failures"]:
            all_failures.append((entry["image"], sc["failures"]))

        analyze_frame_diagnostics(
            image_name=entry["image"],
            frame_rgb=img_arr,
            backdrop_rgb=runner.backdrop_256(simple_bg),
            geom=geom,
            runner=runner,
            gt_items=gt,
            peaks=peaks,
            preds=preds,
            raw_out=raw_out,
            match_radius_px=args.match_radius,
            det_thresh=args.det_thresh,
            instance_buckets=instance_buckets,
            fp_records=fp_records,
            miss_records=miss_records,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fp_diag = summarize_fp_diagnostics(fp_records, overall["frames"], geom)
    inst_slices = {k: summarize_instance_bucket(v) for k, v in sorted(instance_buckets.items())}

    report = {
        "patch": TARGET_DOTA_PATCH,
        "overall": summarize_bucket(overall),
        "avg_ms_per_frame": round(elapsed_ms / max(1, overall["frames"]), 2),
        "slices": {k: summarize_bucket(v) for k, v in sorted(by_tag.items())},
        "instance_slices": inst_slices,
        "fp_diagnostics": fp_diag,
        "miss_diagnostics": miss_records,
        "failure_samples": all_failures[:20],
    }

    ov = report["overall"]
    print(f"\n=== Real-Frame Minimap CV Benchmark ({ov['frames']} frames, {report['avg_ms_per_frame']} ms/frame) ===")
    print(
        f"  Detector : P={ov['det_precision']:5.1f}%  R={ov['det_recall']:5.1f}%  F1={ov['det_f1']:5.1f}%  err={ov['det_px_err']:.2f}px"
    )
    print(
        f"  E2E Hero : P={ov['e2e_precision']:5.1f}%  R={ov['e2e_recall']:5.1f}%  F1={ov['e2e_f1']:5.1f}%  err={ov['e2e_px_err']:.2f}px"
    )
    for tag, sl in report["slices"].items():
        print(
            f"  [{tag:14s}] n={sl['frames']:3d} | Det P={sl['det_precision']:5.1f}% R={sl['det_recall']:5.1f}% F1={sl['det_f1']:5.1f}% "
            f"| E2E P={sl['e2e_precision']:5.1f}% R={sl['e2e_recall']:5.1f}% F1={sl['e2e_f1']:5.1f}%"
        )

    print("\n--- D1 Instance Occlusion Slices (dota2-vis grouping) ---")
    for gname, isl in inst_slices.items():
        print(
            f"  ({gname:15s}) gt={isl['gt_count']:3d} | DetR={isl['det_recall']:5.1f}% (err={isl['det_px_err']:.2f}px) "
            f"| E2ER={isl['e2e_recall']:5.1f}% | misses[low_hm={isl['miss_low_hm']} merge={isl['miss_clump_merge']} "
            f"off/reid={isl['miss_offset_reid']} misloc={isl['miss_misloc']}]"
        )

    print(
        f"\n--- D1 Detector FP Attribution ({fp_diag['total_fps']} FPs = {fp_diag['fps_per_frame']:.1f}/frame | "
        f">=0.15: {fp_diag['fps_ge_015']}, >=0.30: {fp_diag['fps_ge_030']}) ---"
    )
    for cat, st in fp_diag["by_category"].items():
        print(
            f"  {cat:20s}: {st['count']:3d} ({st['share_pct']:4.1f}%) | >=0.15:{st['high_ge_015']:3d} "
            f">=0.30:{st['high_ge_030']:2d} | mean={st['mean_ds']:.3f} max={st['max_ds']:.3f}"
        )
    if args.diagnose:
        print("\n  Top Spatial FP Hotspots (16x16 bins):")
        for h in fp_diag["top_spatial_hotspots"][:8]:
            print(f"    bin={h['bin_center']} count={h['count']:2d} near={h['landmark']}")
        print("\n  Top High-Score FPs:")
        for r in fp_diag["top_high_score_fps"][:10]:
            print(
                f"    ds={r['det_score']:.3f} {r['image']} ({r['cx']:5.1f},{r['cy']:5.1f}) "
                f"cat={r['category']:18s} d_hero={r['d_hero']:4.1f} diff={r['diff']:4.1f} near={r['landmark']}"
            )
        if miss_records:
            print(f"\n  Detailed Miss Diagnostics ({len(miss_records)}):")
            for m in miss_records[:15]:
                print(
                    f"    {m['image']} hero={m['hero_id']:3d} ({m['cx']:5.1f},{m['cy']:5.1f}) grp={m['group']:12s} "
                    f"occ={str(m['occluded']):5s} d_nn={m['d_other']:4.1f} hm={m['hm_3x3']:.3f} "
                    f"pk_d={m['near_pk_d']:4.1f}(ds={m['near_pk_ds']:.2f}) gt_cos={m['gt_cos']:.2f} pk_cos={m['pk_cos']:.2f} cause={m['root_cause']}"
                )

    if all_failures:
        print(f"\nTop failure frames ({len(all_failures)} total):")
        for fname, fails in all_failures[:8]:
            print(f"  {fname}: " + " ; ".join(fails[:4]))

    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.min_f1 > 0.0 and ov["e2e_f1"] < args.min_f1:
        print(f"[FAIL] E2E F1 {ov['e2e_f1']:.2f}% < threshold {args.min_f1:.2f}%", file=sys.stderr)
        return 1
    return 0


def cmd_self_test(args: argparse.Namespace) -> int:
    bank = VpkAssetBank(heldout_count=16, seed=42)
    runner = OnnxMinimapRunner(args.det_onnx, args.enc_onnx)
    rng = random.Random(2026)
    overall = new_bucket()
    t0 = time.perf_counter()

    for _ in range(args.scenes):
        frame_u8, bd_u8, _, _, _, placed = synthesize_minimap_scene(
            bank, bank.heldout_hero_ids, rng, allow_procedural_prob=0.0, min_heroes=4, max_heroes=10
        )
        gt = [{"hero_id": p.hero_id, "cx": p.cx, "cy": p.cy, "icon_px": p.icon_px} for p in placed]
        roster = [p.hero_id for p in placed]
        peaks, preds = runner.predict_frame(
            frame_u8.astype(np.float32),
            roster,
            det_thresh=args.det_thresh,
            cos_thresh=args.cos_thresh,
            joint_thresh=args.joint_thresh,
            residual_override_u8=bd_u8,
        )
        accumulate(overall, score_predictions(gt, peaks, preds, match_radius_px=7.0))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ov = summarize_bucket(overall)
    print(
        f"[SELF-TEST] {ov['frames']} unseen-hero 7.42a scenes ({elapsed_ms / max(1, ov['frames']):.1f} ms/frame) | "
        f"Det P={ov['det_precision']:.1f}% R={ov['det_recall']:.1f}% F1={ov['det_f1']:.1f}% err={ov['det_px_err']:.2f}px | "
        f"E2E P={ov['e2e_precision']:.1f}% R={ov['e2e_recall']:.1f}% F1={ov['e2e_f1']:.1f}% err={ov['e2e_px_err']:.2f}px"
    )
    return 0 if ov["e2e_f1"] >= 70.0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-frame Dota 2 7.42a minimap ONNX benchmark harness")
    parser.add_argument("--det-onnx", type=Path, default=Path("assets/models/minimap_detector.onnx"))
    parser.add_argument("--enc-onnx", type=Path, default=Path("assets/models/icon_encoder.onnx"))
    parser.add_argument("--det-thresh", type=float, default=0.045)
    parser.add_argument("--cos-thresh", type=float, default=0.47)
    parser.add_argument("--joint-thresh", type=float, default=0.48)

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-manifest", help="Bootstrap manifest.json from captured frames")
    p_init.add_argument("--dir", type=Path, required=True)
    p_init.add_argument("--out", type=Path, default=None)
    p_init.add_argument("--allies", type=str, default="")
    p_init.add_argument("--resolution", type=str, default="3840x2160")
    p_init.add_argument("--tags", type=str, default="live")

    p_eval = sub.add_parser("eval", help="Evaluate ONNX models on a labeled real-frame manifest")
    p_eval.add_argument("--manifest", type=Path, required=True)
    p_eval.add_argument("--out-json", type=Path, default=None)
    p_eval.add_argument("--match-radius", type=float, default=7.0)
    p_eval.add_argument("--min-f1", type=float, default=0.0)
    p_eval.add_argument("--verified-only", action="store_true")
    p_eval.add_argument("--diagnose", action="store_true", help="Print detailed D1 FP hotspots & miss diagnostics")

    p_st = sub.add_parser("self-test", help="Verify ONNX benchmark harness on unseen 7.42a synthetic scenes")
    p_st.add_argument("--scenes", type=int, default=30)

    args = parser.parse_args()
    if args.cmd == "init-manifest":
        return cmd_init_manifest(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    return cmd_self_test(args)


if __name__ == "__main__":
    raise SystemExit(main())
