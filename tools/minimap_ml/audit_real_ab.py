"""Build annotated visual contact sheet + resolve hero IDs + inspect real live frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort

from synth import (
    composite_vpk_template_rgb,
    crop_overview_to_block,
    default_data_dir,
    extract_minimap_crop_rgb,
)
from train import decode_detector_output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build annotated contact sheet and run ONNX minimap scan on captured live frames."
    )
    parser.add_argument("--dir", type=Path, required=True, help="Directory with meta.json and frames/")
    parser.add_argument(
        "--allies",
        type=str,
        default="",
        help="Optional comma-separated ally hero names (Chinese or English) to resolve IDs.",
    )
    parser.add_argument(
        "--sheet-frames",
        type=str,
        default="0,8,14,18",
        help="Comma-separated 4 frame indices for the 2x2 visual contact sheet.",
    )
    parser.add_argument("--max-frames", type=int, default=20, help="Max frames to scan.")
    args = parser.parse_args()

    d = default_data_dir()
    hraw = json.loads((d / "cache" / "heroes.json").read_text(encoding="utf-8"))
    hlist = hraw["heroes"] if isinstance(hraw, dict) else hraw
    if isinstance(hlist, dict):
        hlist = list(hlist.values())

    by_zh = {}
    by_id = {}
    for h in hlist:
        if not isinstance(h, dict) or "id" not in h:
            continue
        hid = int(h["id"])
        zh = h.get("zh_name") or h.get("localized_name") or str(hid)
        by_id[hid] = zh
        for k in ("zh_name", "localized_name", "name"):
            v = h.get(k)
            if v:
                by_zh[str(v).strip()] = hid

    meta = json.loads((args.dir / "meta.json").read_text(encoding="utf-8"))
    enemy_ids = [by_zh.get(n, 0) for n in meta.get("enemy_names", [])]
    if not enemy_ids and meta.get("enemy_ids"):
        enemy_ids = [int(x) for x in meta["enemy_ids"] if int(x) > 0]
    print("Matched enemies:", list(zip(meta.get("enemy_names", []), enemy_ids)))
    ally_names = [s.strip() for s in args.allies.split(",") if s.strip()]
    if not ally_names and meta.get("ally_names"):
        ally_names = [str(s).strip() for s in meta["ally_names"] if str(s).strip()]
    for probe_name in ally_names:
        if probe_name in by_zh:
            print(f"  ally lookup {probe_name} -> {by_zh[probe_name]}")

    # Build 2x2 contact sheet of selected frames (clean raw + grid)
    sheet_indices = [int(tok.strip()) for tok in args.sheet_frames.split(",") if tok.strip()][:4]
    sheet = Image.new("RGB", (1024, 1024), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for k, idx in enumerate(sheet_indices):
        native_path = args.dir / f"frames/t{idx:03d}_native.png"
        raw_path = args.dir / f"frames/t{idx:03d}_raw.png"
        src_path = native_path if native_path.exists() else raw_path
        if not src_path.exists():
            continue
        im = (
            Image.open(src_path)
            .convert("RGB")
            .resize((512, 512), Image.Resampling.BILINEAR)
        )
        ox = (k % 2) * 512
        oy = (k // 2) * 512
        sheet.paste(im, (ox, oy))
        for g in (128, 256, 384):
            draw.line([(ox + g, oy), (ox + g, oy + 512)], fill=(95, 95, 95), width=1)
            draw.line([(ox, oy + g), (ox + 512, oy + g)], fill=(95, 95, 95), width=1)
        draw.rectangle([(ox + 4, oy + 4), (ox + 115, oy + 24)], fill=(0, 0, 0))
        draw.text((ox + 8, oy + 8), f"Frame t{idx:03d}", fill=(255, 255, 0))
    sheet.save(args.dir / "sheet_4frames.png")

    # Run ONNX specifically with the resolved enemies
    det_s = ort.InferenceSession("assets/models/minimap_detector.onnx", providers=["CPUExecutionProvider"])
    enc_s = ort.InferenceSession("assets/models/icon_encoder.onnx", providers=["CPUExecutionProvider"])

    def enc_img(chw: np.ndarray) -> np.ndarray:
        return enc_s.run(["embedding"], {"input": chw[None].astype(np.float32)})[0][0]

    enemy_embs = {}
    for hid in enemy_ids:
        if hid <= 0:
            continue
        paths = sorted((d / "minimap_icons").glob(f"{hid}_*.png"))
        if paths:
            embs = [enc_img(np.transpose(composite_vpk_template_rgb(Image.open(p).convert("RGBA")), (2, 0, 1))) for p in paths]
            enemy_embs[hid] = np.stack(embs, axis=0)
    print("Loaded enemy VPK templates:", {h: len(v) for h, v in enemy_embs.items()})

    bg_min = np.asarray(
        crop_overview_to_block(Image.open(d / "cache" / "map_overview_minimal_7.42a.png").convert("RGB"), 256),
        dtype=np.float32,
    )

    frame_paths = sorted((args.dir / "frames").glob("t*_raw.png"))[: args.max_frames]
    print(f"\n=== ONNX {len(enemy_embs)}-Enemy Scan across {len(frame_paths)} REAL frames ===")
    for fpath in frame_paths:
        fr = np.asarray(
            Image.open(fpath).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        res = np.clip(127.5 + 0.5 * (fr - bg_min), 0, 255) / 255.0
        x = np.transpose(np.concatenate([fr / 255.0, res], axis=2), (2, 0, 1))[None].astype(np.float32)
        out = det_s.run(["output"], {"input": x})[0][0]
        peaks = decode_detector_output(out, score_thresh=0.045, max_peaks=14, min_dist_px=5.8)
        hits = []
        for cx, cy, sz, ds in peaks:
            crop = np.transpose(extract_minimap_crop_rgb(fr, cx, cy, sz), (2, 0, 1))
            qe = enc_img(crop)
            best_h, best_c = 0, -1.0
            for eh, em in enemy_embs.items():
                c = float(np.max(em @ qe))
                if c > best_c:
                    best_c, best_h = c, eh
            joint = 0.35 * ds + 0.65 * best_c
            if best_c >= 0.44 and joint >= 0.48:
                hits.append(f"{by_id.get(best_h, best_h)}({best_h})@({cx:.0f},{cy:.0f})[d={ds:.2f},c={best_c:.2f},j={joint:.2f}]")
        print(f"  {fpath.stem} ({len(hits)} hits): " + (" | ".join(hits) if hits else "-"))


if __name__ == "__main__":
    main()
