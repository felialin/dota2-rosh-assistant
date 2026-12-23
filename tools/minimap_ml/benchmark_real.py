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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.optimize import linear_sum_assignment

from synth import (
    CROP_SIZE,
    IMG_SIZE,
    VpkAssetBank,
    composite_vpk_template_rgb,
    crop_overview_to_block,
    default_data_dir,
    extract_minimap_crop_rgb,
    synthesize_minimap_scene,
)
from train import decode_detector_output


TARGET_DOTA_PATCH = "7.42a"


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
            return peaks, []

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


def cmd_eval(args: argparse.Namespace) -> int:
    manifest_path: Path = args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("patch") != TARGET_DOTA_PATCH:
        raise ValueError(f"Manifest patch mismatch: expected {TARGET_DOTA_PATCH}, got {manifest.get('patch')}")

    base_dir = manifest_path.parent
    runner = OnnxMinimapRunner(args.det_onnx, args.enc_onnx)
    overall = new_bucket()
    by_tag: Dict[str, Dict[str, Any]] = defaultdict(new_bucket)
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
        roster = list(dict.fromkeys([int(h) for h in entry.get("enemy_ids", []) + entry.get("ally_ids", []) if int(h) > 0]))
        gt = entry.get("annotations", [])
        if not roster:
            roster = list(dict.fromkeys(int(a["hero_id"]) for a in gt))

        peaks, preds = runner.predict_frame(
            np.asarray(img, dtype=np.float32),
            roster,
            simple_bg=bool(entry.get("simple_bg", True)),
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

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    report = {
        "patch": TARGET_DOTA_PATCH,
        "overall": summarize_bucket(overall),
        "avg_ms_per_frame": round(elapsed_ms / max(1, overall["frames"]), 2),
        "slices": {k: summarize_bucket(v) for k, v in sorted(by_tag.items())},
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
            f"  [{tag:14s}] n={sl['frames']:3d} | Det F1={sl['det_f1']:5.1f}% | E2E P={sl['e2e_precision']:5.1f}% R={sl['e2e_recall']:5.1f}% F1={sl['e2e_f1']:5.1f}%"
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
        f"Det F1={ov['det_f1']:.1f}% | E2E P={ov['e2e_precision']:.1f}% R={ov['e2e_recall']:.1f}% F1={ov['e2e_f1']:.1f}% err={ov['e2e_px_err']:.2f}px"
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
