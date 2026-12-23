"""Mixed Real + Synthetic hard-example fine-tuning for Option A minimap ONNX models.

Fine-tunes `MinimapDetectorNet` and/or `SiameseIconEncoder` starting from existing
synthetic checkpoints (`tools/minimap_ml/runs/v1/*.pt`) using:
  - Verified labeled real Dota 2 7.42a minimap frames (`manifest.json`)
  - 70% fresh synthetic VPK replay scenes (prevents catastrophic forgetting on unseen heroes)

Exports verified `tract-onnx`-compatible ONNX files directly when `--export-dir` is given.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from eval_and_export import export_model
from models import MinimapDetectorNet, SiameseIconEncoder
from synth import (
    CROP_SIZE,
    HEATMAP_SIZE,
    IMG_SIZE,
    STRIDE,
    VpkAssetBank,
    crop_overview_to_block,
    default_data_dir,
    extract_minimap_crop_rgb,
    synthesize_minimap_scene,
)
from train import build_val_scenes, detector_loss, evaluate_end_to_end


TARGET_DOTA_PATCH = "7.42a"


def build_centernet_targets(
    annotations: List[Dict[str, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encodes real frame hero center annotations into exact CenterNet [1/3/1, 64, 64] targets."""
    hm = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    reg = np.zeros((3, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    mask = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)

    ys, xs = np.mgrid[0:HEATMAP_SIZE, 0:HEATMAP_SIZE].astype(np.float32)
    for ann in annotations:
        cx = float(ann["cx"])
        cy = float(ann["cy"])
        sz = float(ann.get("icon_px", 21.5))
        gx_f = cx / STRIDE
        gy_f = cy / STRIDE
        gx = int(np.clip(math.floor(gx_f), 0, HEATMAP_SIZE - 1))
        gy = int(np.clip(math.floor(gy_f), 0, HEATMAP_SIZE - 1))

        sigma = max(1.0, (sz / STRIDE) * 0.35)
        g = np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma * sigma))
        hm[0] = np.maximum(hm[0], g)
        hm[0, gy, gx] = 1.0

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny = gy + dy
                nx = gx + dx
                if 0 <= nx < HEATMAP_SIZE and 0 <= ny < HEATMAP_SIZE:
                    reg[0, ny, nx] = np.clip(gx_f - nx, -1.0, 2.0)
                    reg[1, ny, nx] = np.clip(gy_f - ny, -1.0, 2.0)
                    reg[2, ny, nx] = np.clip(sz / 40.0, 0.25, 0.98)
                    mask[0, ny, nx] = 1.0
    return hm, reg, mask


class MixedRealSynthDetectorDataset(Dataset):
    def __init__(
        self,
        bank: VpkAssetBank,
        real_records: List[Dict],
        length: int,
        real_prob: float = 0.30,
        seed: int = 742,
    ) -> None:
        self.bank = bank
        self.real_records = real_records
        self.length = length
        self.real_prob = real_prob
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + self.epoch * 999_983 + idx * 7919)
        if self.real_records and rng.random() < self.real_prob:
            rec = rng.choice(self.real_records)
            fr = rec["frame"].copy()
            bd = rec["backdrop"].copy()
            anns = rec["annotations"]

            # Gentle photometric + backdrop misalignment jitter matching live gameplay drift
            gain = rng.uniform(0.92, 1.08)
            fr = np.clip(fr * gain, 0.0, 255.0)
            dx = rng.randint(-3, 3)
            dy = rng.randint(-3, 3)
            bd = np.roll(np.roll(bd, dy, axis=0), dx, axis=1)
            res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0)
            x = np.concatenate([fr, res], axis=2).astype(np.float32) / 255.0
            hm, reg, mask = build_centernet_targets(anns)
            return (
                torch.from_numpy(np.transpose(x, (2, 0, 1))),
                torch.from_numpy(hm),
                torch.from_numpy(reg),
                torch.from_numpy(mask),
            )

        frame_u8, bd_u8, hm, reg, mask, _ = synthesize_minimap_scene(
            self.bank, self.bank.train_hero_ids, rng, allow_procedural_prob=0.10
        )
        x = np.concatenate([frame_u8, bd_u8], axis=2).astype(np.float32) / 255.0
        return (
            torch.from_numpy(np.transpose(x, (2, 0, 1))),
            torch.from_numpy(hm),
            torch.from_numpy(reg),
            torch.from_numpy(mask),
        )


def load_real_records(manifest_path: Path, verified_only: bool) -> List[Dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("patch") != TARGET_DOTA_PATCH:
        raise ValueError(f"Manifest patch must be {TARGET_DOTA_PATCH}")

    data_dir = default_data_dir()
    bg_min = crop_overview_to_block(
        Image.open(data_dir / "cache" / "map_overview_minimal_7.42a.png").convert("RGB"), IMG_SIZE
    )
    bg_std_path = data_dir / "cache" / "map_overview_7.42a.png"
    bg_std = (
        crop_overview_to_block(Image.open(bg_std_path).convert("RGB"), IMG_SIZE)
        if bg_std_path.exists()
        else bg_min
    )
    bg_min_arr = np.asarray(bg_min, dtype=np.float32)
    bg_std_arr = np.asarray(bg_std, dtype=np.float32)

    records: List[Dict] = []
    for entry in manifest.get("frames", []):
        if verified_only and not entry.get("verified", False):
            continue
        img_path = manifest_path.parent / entry["image"]
        if not img_path.exists():
            continue
        im = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        records.append(
            {
                "frame": np.asarray(im, dtype=np.float32),
                "backdrop": bg_min_arr if entry.get("simple_bg", True) else bg_std_arr,
                "annotations": entry.get("annotations", []),
            }
        )
    return records


def finetune_siamese_on_real(
    encoder: SiameseIconEncoder,
    bank: VpkAssetBank,
    real_records: List[Dict],
    device: torch.device,
    steps: int = 120,
    lr: float = 1e-4,
) -> None:
    """Contrastive InfoNCE fine-tuning aligning real minimap hero crops to canonical VPK icons."""
    samples: List[Tuple[int, np.ndarray]] = []
    for rec in real_records:
        fr = rec["frame"]
        for ann in rec["annotations"]:
            hid = int(ann["hero_id"])
            if hid not in bank.icons_by_hero:
                continue
            crop = np.transpose(
                extract_minimap_crop_rgb(fr, float(ann["cx"]), float(ann["cy"]), float(ann.get("icon_px", 21.5))),
                (2, 0, 1),
            )
            samples.append((hid, crop))
    if len(samples) < 8:
        print(f"[SKIP] Siamese real fine-tune needs >= 8 annotated crops, found {len(samples)}")
        return

    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    rng = random.Random(742)
    encoder.train()
    all_hids = list(bank.all_hero_ids)

    for step in range(1, steps + 1):
        batch = [rng.choice(samples) for _ in range(min(24, len(samples)))]
        q_crops = torch.from_numpy(np.stack([c for _, c in batch], axis=0)).to(device)
        pos_hids = [h for h, _ in batch]
        neg_hids = [h for h in rng.sample(all_hids, k=min(40, len(all_hids))) if h not in pos_hids][:24]
        gallery_hids = list(dict.fromkeys(pos_hids + neg_hids))
        hid_to_col = {h: i for i, h in enumerate(gallery_hids)}

        tpl_imgs = [
            np.transpose(rng.choice(bank.icons_by_hero[h]).template_rgb, (2, 0, 1))
            for h in gallery_hids
        ]
        tpl_t = torch.from_numpy(np.stack(tpl_imgs, axis=0)).to(device)
        q_emb = encoder(q_crops)
        g_emb = encoder(tpl_t)
        logits = (q_emb @ g_emb.T) * 18.0
        targets = torch.tensor([hid_to_col[h] for h in pos_hids], dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, targets)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == steps:
            print(f"  [Siamese FT step {step:3d}/{steps}] InfoNCE loss={loss.item():.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fine-tune minimap ONNX models on real + synthetic 7.42a frames")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--init-dir", type=Path, default=Path("tools/minimap_ml/runs/v1"))
    ap.add_argument("--out-dir", type=Path, default=Path("tools/minimap_ml/runs/v2_real"))
    ap.add_argument("--export-dir", type=Path, default=None, help="Optional dir (e.g. assets/models) for ONNX export")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--scenes-per-epoch", type=int, default=512)
    ap.add_argument("--real-prob", type=float, default=0.30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--verified-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = VpkAssetBank(heldout_count=16, seed=42)
    records = load_real_records(args.manifest, verified_only=args.verified_only)
    if not records:
        raise SystemExit("No real frames loaded from manifest; verify paths and --verified-only flag.")
    print(f"Loaded {len(records)} real 7.42a frames for mixed fine-tuning on {device}")

    det = MinimapDetectorNet().to(device)
    det.load_state_dict(torch.load(args.init_dir / "minimap_detector.pt", map_location=device, weights_only=True))
    enc = SiameseIconEncoder(emb_dim=64).to(device)
    enc.load_state_dict(torch.load(args.init_dir / "icon_encoder.pt", map_location=device, weights_only=True))

    val_unseen = build_val_scenes(bank, bank.heldout_hero_ids, n_scenes=120, seed=555)
    before = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.14, cos_thresh=0.45)
    print(f"Before FT (unseen synthetic): E2E F1={before['e2e_f1']*100:.1f}%")

    ds = MixedRealSynthDetectorDataset(bank, records, length=args.scenes_per_epoch, real_prob=args.real_prob)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(det.parameters(), lr=args.lr, weight_decay=1e-4)

    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        det.train()
        loss_sum = 0.0
        for x, hm, reg, mask in loader:
            x, hm, reg, mask = x.to(device), hm.to(device), reg.to(device), mask.to(device)
            loss, _ = detector_loss(det(x), hm, reg, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
        print(f"  [Detector FT ep {ep}/{args.epochs}] loss={loss_sum / max(1, len(loader)):.4f}")

    finetune_siamese_on_real(enc, bank, records, device, steps=120, lr=args.lr)

    after = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.14, cos_thresh=0.45)
    print(f"After  FT (unseen synthetic): E2E F1={after['e2e_f1']*100:.1f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(det.state_dict(), args.out_dir / "minimap_detector.pt")
    torch.save(enc.state_dict(), args.out_dir / "icon_encoder.pt")
    print(f"Saved fine-tuned checkpoints -> {args.out_dir}")

    if args.export_dir is not None:
        det_cpu = det.cpu().eval()
        enc_cpu = enc.cpu().eval()
        export_model(
            det_cpu,
            torch.rand(1, 6, IMG_SIZE, IMG_SIZE, dtype=torch.float32),
            args.export_dir / "minimap_detector.onnx",
            input_name="input",
            output_name="output",
        )
        export_model(
            enc_cpu,
            torch.rand(1, 3, CROP_SIZE, CROP_SIZE, dtype=torch.float32),
            args.export_dir / "icon_encoder.onnx",
            input_name="input",
            output_name="embedding",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
