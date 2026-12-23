"""Quick threshold sweep & failure-mode diagnostic for Option A models."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from models import MinimapDetectorNet, SiameseIconEncoder
from synth import VpkAssetBank
from train import build_val_scenes, decode_detector_output, evaluate_detector, evaluate_end_to_end


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = VpkAssetBank(heldout_count=16, seed=42)
    run_dir = Path("tools/minimap_ml/runs/v1")

    det = MinimapDetectorNet().to(dev)
    det.load_state_dict(torch.load(run_dir / "minimap_detector.pt", map_location=dev, weights_only=True))
    enc = SiameseIconEncoder().to(dev)
    enc.load_state_dict(torch.load(run_dir / "icon_encoder.pt", map_location=dev, weights_only=True))

    val_u = build_val_scenes(bank, bank.heldout_hero_ids, 200, 555)
    val_c = build_val_scenes(bank, bank.heldout_hero_ids, 200, 666, force_clump=True)

    print("=== Threshold Sweep (16 UNSEEN held-out heroes) ===")
    for dt in [0.10, 0.14, 0.18, 0.22, 0.26, 0.30]:
        m = evaluate_detector(det, val_u, dev, score_thresh=dt)
        e = evaluate_end_to_end(det, enc, bank, val_u, dev, score_thresh=dt, cos_thresh=0.45)
        ec = evaluate_end_to_end(det, enc, bank, val_c, dev, score_thresh=dt, cos_thresh=0.45)
        print(
            f"  dt={dt:.2f} | Det P={m['precision']*100:5.1f} R={m['recall']*100:5.1f} err={m['mean_px_err']:.2f}px "
            f"| E2E-Unseen P={e['e2e_precision']*100:5.1f} R={e['e2e_recall']*100:5.1f} F1={e['e2e_f1']*100:5.1f} "
            f"| Clump P={ec['e2e_precision']*100:5.1f} R={ec['e2e_recall']*100:5.1f} F1={ec['e2e_f1']*100:5.1f}"
        )

    # Breakdown of missed heroes at dt=0.14
    det.eval()
    miss_heavy_occ = 0
    miss_low_hm_iso = 0
    miss_nms_or_off = 0
    tot_gt = 0
    iso_gt = 0
    iso_hit = 0
    with torch.no_grad():
        for frame_u8, bd_u8, _, _, _, placed in val_u:
            x = np.concatenate([frame_u8, bd_u8], axis=2).astype(np.float32) / 255.0
            out = det(torch.from_numpy(np.transpose(x, (2, 0, 1))[None]).to(dev))[0].cpu().numpy()
            hm = 1.0 / (1.0 + np.exp(-np.clip(out[0], -20.0, 20.0)))
            preds = decode_detector_output(out, score_thresh=0.14, max_peaks=24, min_dist_px=5.5)
            for gi, gt in enumerate(placed):
                tot_gt += 1
                nearest_other = min(
                    (math.hypot(o.cx - gt.cx, o.cy - gt.cy) for oi, o in enumerate(placed) if oi != gi),
                    default=999.0,
                )
                is_iso = nearest_other >= gt.icon_px * 0.90
                if is_iso:
                    iso_gt += 1
                dmin = min((math.hypot(p[0] - gt.cx, p[1] - gt.cy) for p in preds), default=999.0)
                if dmin <= 6.5:
                    if is_iso:
                        iso_hit += 1
                    continue
                gx, gy = int(gt.cx / 4), int(gt.cy / 4)
                local_max = float(hm[max(0, gy - 1) : gy + 2, max(0, gx - 1) : gx + 2].max())
                if not is_iso:
                    miss_heavy_occ += 1
                elif local_max < 0.14:
                    miss_low_hm_iso += 1
                else:
                    miss_nms_or_off += 1

    print(
        f"\nBreakdown (dt=0.14, total GT={tot_gt}): "
        f"isolated recall={iso_hit}/{iso_gt} ({iso_hit/max(1,iso_gt)*100:.1f}%) | "
        f"misses: heavy_overlap={miss_heavy_occ}, isolated_low_hm={miss_low_hm_iso}, nms_or_offset={miss_nms_or_off}"
    )


if __name__ == "__main__":
    main()
