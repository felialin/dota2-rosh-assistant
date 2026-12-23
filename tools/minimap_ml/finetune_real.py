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
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from eval_and_export import export_model
from models import MinimapDetectorNet, SiameseIconEncoder
from synth import (
    CROP_SIZE,
    DIRE_PLAYER_COLORS,
    HEATMAP_SIZE,
    IMG_SIZE,
    RAD_PLAYER_COLORS,
    STRIDE,
    TEAM_GREEN,
    TEAM_RED,
    VpkAssetBank,
    _draw_arrow_and_ring,
    _paste_rgba,
    crop_overview_to_block,
    default_data_dir,
    extract_minimap_crop_rgb,
    make_procedural_icon,
    synthesize_minimap_scene,
    synthesize_siamese_crop,
)
from train import build_val_scenes, decode_detector_output, detector_loss, evaluate_end_to_end


TARGET_DOTA_PATCH = "7.42a"


def _shift_rgb_clamped(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shifts an HxWx3 array by (dx, dy) with edge clamping (no wrap-around border artifacts)."""
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return arr[np.ix_(ys, xs)]


def build_centernet_targets(
    annotations: List[Dict[str, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encodes real frame hero center annotations into exact CenterNet [1/3/1, 64, 64] targets.

    Matches `synth.py::synthesize_minimap_scene` exactly (tight clump-separating Gaussian sigma,
    nearest-hero 3x3 offset ownership, and 1.0/0.35 center/neighbor regression weights).
    """
    hm = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    reg = np.zeros((3, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    mask = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    best_cell_dist = np.full((HEATMAP_SIZE, HEATMAP_SIZE), 1e9, dtype=np.float32)

    ys, xs = np.mgrid[0:HEATMAP_SIZE, 0:HEATMAP_SIZE].astype(np.float32)
    for ann in annotations:
        cx = float(ann["cx"])
        cy = float(ann["cy"])
        sz = float(ann.get("icon_px", 21.5))
        gx_f = cx / STRIDE
        gy_f = cy / STRIDE
        gx = int(np.clip(math.floor(gx_f), 0, HEATMAP_SIZE - 1))
        gy = int(np.clip(math.floor(gy_f), 0, HEATMAP_SIZE - 1))

        sigma = max(0.85, min(1.35, (sz / STRIDE) * 0.21))
        g = np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma * sigma))
        hm[0] = np.maximum(hm[0], g)
        hm[0, gy, gx] = 1.0

        for dy in (-1, 0, 1):
            ny = gy + dy
            if ny < 0 or ny >= HEATMAP_SIZE:
                continue
            for dx in (-1, 0, 1):
                nx = gx + dx
                if nx < 0 or nx >= HEATMAP_SIZE:
                    continue
                d2 = (gx_f - (nx + 0.5)) ** 2 + (gy_f - (ny + 0.5)) ** 2
                if d2 < best_cell_dist[ny, nx]:
                    best_cell_dist[ny, nx] = d2
                    reg[0, ny, nx] = np.clip(gx_f - nx, -1.0, 2.0)
                    reg[1, ny, nx] = np.clip(gy_f - ny, -1.0, 2.0)
                    reg[2, ny, nx] = np.clip(sz / 40.0, 0.25, 0.98)
                    mask[0, ny, nx] = 1.0 if (dx == 0 and dy == 0) else 0.35
    return hm, reg, mask


def synthesize_on_real_background(
    bank: VpkAssetBank,
    real_bg_rgb: np.ndarray,
    static_backdrop_rgb: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pastes random heroes from ALL training heroes (with realistic clumps, rings & arrows)
    onto a real temporal-median Dota 2 minimap background.

    Every real static landmark (Roshan head, towers, custom couriers, Lotus pools, Twin Gates,
    wards, neutral triangles) acts as a real-pixel hard negative, while hero identities and
    positions remain completely randomized so the detector cannot overfit to specific lanes/heroes.
    """
    gain = rng.uniform(0.90, 1.10)
    bg_img = Image.fromarray(np.clip(real_bg_rgb * gain, 0.0, 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(bg_img, "RGBA")

    n_heroes = rng.randint(2, 10)
    chosen = rng.sample(bank.train_hero_ids, k=min(n_heroes, len(bank.train_hero_ids)))
    # 75% standard 100-120% minimap icon scale (18.5-24.5px), 25% compact 80-95% scale (15.5-18.5px)
    base_icon_px = rng.uniform(18.5, 24.5) if rng.random() < 0.75 else rng.uniform(15.5, 18.5)
    do_clump = rng.random() < 0.60
    clump_anchor = (rng.uniform(34, IMG_SIZE - 34), rng.uniform(34, IMG_SIZE - 34)) if do_clump else None
    clump_n = rng.randint(2, min(4, len(chosen))) if do_clump else 0

    anns: List[Dict[str, float]] = []
    for idx, hid in enumerate(chosen):
        if rng.random() < 0.08:
            icon_rgba = make_procedural_icon(rng, 32)
        else:
            icon_rgba = rng.choice(bank.icons_by_hero[hid]).rgba
        icon_px = float(np.clip(base_icon_px * rng.uniform(0.92, 1.08), 15.5, 30.0))
        cx, cy = 128.0, 128.0
        for _ in range(30):
            if clump_anchor is not None and idx < clump_n:
                ang = rng.uniform(0.0, 2.0 * math.pi)
                dist = icon_px * rng.uniform(0.32, 0.88) if idx > 0 else 0.0
                cand_x = float(np.clip(clump_anchor[0] + math.cos(ang) * dist, 18.0, IMG_SIZE - 18.0))
                cand_y = float(np.clip(clump_anchor[1] + math.sin(ang) * dist, 18.0, IMG_SIZE - 18.0))
            else:
                cand_x = rng.uniform(18.0, IMG_SIZE - 18.0)
                cand_y = rng.uniform(18.0, IMG_SIZE - 18.0)
            if all(math.hypot(cand_x - a["cx"], cand_y - a["cy"]) >= 6.8 for a in anns):
                cx, cy = cand_x, cand_y
                break
        is_rad = idx < (len(chosen) + 1) // 2
        if rng.random() < 0.72:
            col = TEAM_GREEN if is_rad else TEAM_RED
        else:
            col = rng.choice(RAD_PLAYER_COLORS if is_rad else DIRE_PLAYER_COLORS)
        if rng.random() < 0.90:
            _draw_arrow_and_ring(draw, cx, cy, icon_px, col, rng, draw_arrow=(rng.random() < 0.85))
        alpha_mult = rng.uniform(0.50, 0.82) if rng.random() < 0.14 else 1.0
        _paste_rgba(bg_img, icon_rgba, cx, cy, icon_px, rng, alpha_mult=alpha_mult)
        anns.append({"hero_id": hid, "cx": cx, "cy": cy, "icon_px": icon_px})

    if rng.random() < 0.75:
        cw = rng.uniform(30, 54)
        ch = cw * rng.uniform(0.55, 0.68)
        if anns and rng.random() < 0.38:
            tgt = rng.choice(anns)
            bx0 = max(2.0, min(IMG_SIZE - cw - 2.0, tgt["cx"] - rng.uniform(0.15, 0.85) * cw))
            by0 = max(2.0, min(IMG_SIZE - ch - 2.0, tgt["cy"] - (0.0 if rng.random() < 0.5 else ch) + rng.uniform(-3.0, 3.0)))
        else:
            bx0 = rng.uniform(2.0, IMG_SIZE - cw - 2.0)
            by0 = rng.uniform(2.0, IMG_SIZE - ch - 2.0)
        wval = rng.randint(220, 255)
        draw.rectangle(
            (bx0, by0, bx0 + cw, by0 + ch),
            outline=(wval, wval, wval, rng.randint(195, 255)),
            width=rng.choice([1, 1, 2]),
        )

    fr = np.asarray(bg_img.convert("RGB"), dtype=np.float32)
    dx = rng.randint(-4, 4)
    dy = rng.randint(-4, 4)
    bd = _shift_rgb_clamped(static_backdrop_rgb, dx, dy)
    if rng.random() < 0.15:
        res = np.full_like(fr, 128.0)
    else:
        res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0)
    x = np.concatenate([fr, res], axis=2).astype(np.float32) / 255.0
    hm, reg, mask = build_centernet_targets(anns)
    return np.transpose(x, (2, 0, 1)), hm, reg, mask, fr


class MixedRealSynthDetectorDataset(Dataset):
    def __init__(
        self,
        bank: VpkAssetBank,
        real_records: List[Dict],
        real_backgrounds: List[Tuple[np.ndarray, np.ndarray]],
        length: int,
        real_prob: float = 0.22,
        real_bg_paste_prob: float = 0.36,
        seed: int = 742,
    ) -> None:
        self.bank = bank
        self.real_records = real_records
        self.real_backgrounds = real_backgrounds
        self.length = length
        self.real_prob = real_prob
        self.real_bg_paste_prob = real_bg_paste_prob
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + self.epoch * 999_983 + idx * 7919)
        roll = rng.random()
        if self.real_records and roll < self.real_prob:
            rec = rng.choice(self.real_records)
            fr = rec["frame"].copy()
            bd = rec["backdrop"].copy()
            anns = rec["annotations"]

            # Gentle photometric + backdrop misalignment jitter matching live gameplay drift
            gain = rng.uniform(0.92, 1.08)
            fr = np.clip(fr * gain, 0.0, 255.0)
            dx = rng.randint(-4, 4)
            dy = rng.randint(-4, 4)
            bd = _shift_rgb_clamped(bd, dx, dy)
            if rng.random() < 0.12:
                res = np.full_like(fr, 128.0)
            else:
                res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0)
            x = np.concatenate([fr, res], axis=2).astype(np.float32) / 255.0
            hm, reg, mask = build_centernet_targets(anns)
            return (
                torch.from_numpy(np.transpose(x, (2, 0, 1))),
                torch.from_numpy(hm),
                torch.from_numpy(reg),
                torch.from_numpy(mask),
            )

        if self.real_backgrounds and roll < (self.real_prob + self.real_bg_paste_prob):
            real_bg, static_bd = rng.choice(self.real_backgrounds)
            x, hm, reg, mask, _ = synthesize_on_real_background(self.bank, real_bg, static_bd, rng)
            return (
                torch.from_numpy(x),
                torch.from_numpy(hm),
                torch.from_numpy(reg),
                torch.from_numpy(mask),
            )

        frame_u8, bd_u8, hm, reg, mask, _ = synthesize_minimap_scene(
            self.bank, self.bank.train_hero_ids, rng, allow_procedural_prob=0.12
        )
        x = np.concatenate([frame_u8, bd_u8], axis=2).astype(np.float32) / 255.0
        return (
            torch.from_numpy(np.transpose(x, (2, 0, 1))),
            torch.from_numpy(hm),
            torch.from_numpy(reg),
            torch.from_numpy(mask),
        )


def load_real_backgrounds(bg_dir: Path | None, simple_bg: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
    if bg_dir is None or not bg_dir.exists():
        return []
    data_dir = default_data_dir()
    bd_name = "map_overview_minimal_7.42a.png" if simple_bg else "map_overview_7.42a.png"
    static_bd = np.asarray(
        crop_overview_to_block(Image.open(data_dir / "cache" / bd_name).convert("RGB"), IMG_SIZE),
        dtype=np.float32,
    )
    out = []
    for p in sorted(bg_dir.glob("*.png")):
        im = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        out.append((np.asarray(im, dtype=np.float32), static_bd))
    return out


@torch.no_grad()
def evaluate_real_records(
    det: MinimapDetectorNet,
    enc: SiameseIconEncoder,
    bank: VpkAssetBank,
    real_records: List[Dict],
    device: torch.device,
    det_thresh: float = 0.045,
    cos_thresh: float = 0.47,
    joint_thresh: float = 0.48,
) -> Dict[str, float]:
    from scipy.optimize import linear_sum_assignment

    det.eval()
    enc.eval()
    emb_by_hero: Dict[int, np.ndarray] = {}
    for hid, assets in bank.icons_by_hero.items():
        tb = torch.from_numpy(np.stack([np.transpose(a.template_rgb, (2, 0, 1)) for a in assets], axis=0)).to(device)
        emb_by_hero[hid] = enc(tb).cpu().numpy()

    det_tp = det_fp = det_fn = 0
    id_tp = id_fp = id_fn = 0
    for rec in real_records:
        fr = rec["frame"]
        bd = rec["backdrop"]
        anns = rec["annotations"]
        roster = rec.get("roster") or list(dict.fromkeys(int(a["hero_id"]) for a in anns))
        res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0)
        x = np.concatenate([fr, res], axis=2).astype(np.float32) / 255.0
        out = det(torch.from_numpy(np.transpose(x, (2, 0, 1))[None]).to(device))[0].cpu().numpy()
        # Exact Rust `MinimapTracker` parity: max_peaks=14, clamped crop scale, 0.25/0.75 Hungarian weight
        peaks = decode_detector_output(out, score_thresh=det_thresh, max_peaks=14, min_dist_px=5.8)

        used = set()
        for pcx, pcy, _, _ in peaks:
            bi, bd_px = -1, 7.0
            for gi, gt in enumerate(anns):
                if gi in used:
                    continue
                d = math.hypot(pcx - float(gt["cx"]), pcy - float(gt["cy"]))
                if d <= bd_px:
                    bd_px, bi = d, gi
            if bi >= 0:
                used.add(bi)
                det_tp += 1
            else:
                det_fp += 1
        det_fn += len(anns) - len(used)

        if not peaks or not roster:
            id_fn += len(anns)
            continue
        ref_px = IMG_SIZE * 0.0833
        crops = [
            np.transpose(
                extract_minimap_crop_rgb(fr, cx, cy, max(ref_px * 0.76, min(ref_px * 1.06, sz))),
                (2, 0, 1),
            )
            for cx, cy, sz, _ in peaks
        ]
        q_embs = enc(torch.from_numpy(np.stack(crops, axis=0)).to(device)).cpu().numpy()
        w_mat = np.full((len(peaks), len(roster)), -1.0, dtype=np.float32)
        for pi in range(len(peaks)):
            ds = peaks[pi][3]
            for ri, hid in enumerate(roster):
                if hid in emb_by_hero:
                    c = float(np.max(emb_by_hero[hid] @ q_embs[pi]))
                    joint = 0.35 * ds + 0.65 * c
                    if c >= cos_thresh and joint >= joint_thresh:
                        w_mat[pi, ri] = 0.25 * ds + 0.75 * c
        rows, cols = linear_sum_assignment(-w_mat)
        preds = {}
        for r, c in zip(rows.tolist(), cols.tolist()):
            if w_mat[r, c] >= 0.30:
                preds[roster[c]] = (peaks[r][0], peaks[r][1])
        gt_map = {int(g["hero_id"]): (float(g["cx"]), float(g["cy"])) for g in anns}
        for hid, (gx, gy) in gt_map.items():
            if hid in preds and math.hypot(preds[hid][0] - gx, preds[hid][1] - gy) <= 7.0:
                id_tp += 1
            elif hid in preds:
                id_fp += 1
                id_fn += 1
            else:
                id_fn += 1
        for hid in preds:
            if hid not in gt_map:
                id_fp += 1

    dp = det_tp / max(1, det_tp + det_fp)
    dr = det_tp / max(1, det_tp + det_fn)
    df1 = 2 * dp * dr / max(1e-8, dp + dr)
    ip = id_tp / max(1, id_tp + id_fp)
    ir = id_tp / max(1, id_tp + id_fn)
    if1 = 2 * ip * ir / max(1e-8, ip + ir)
    return {"det_p": dp, "det_r": dr, "det_f1": df1, "e2e_p": ip, "e2e_r": ir, "e2e_f1": if1}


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
        roster = list(dict.fromkeys([int(h) for h in entry.get("enemy_ids", []) + entry.get("ally_ids", []) if int(h) > 0]))
        records.append(
            {
                "frame": np.asarray(im, dtype=np.float32),
                "backdrop": bg_min_arr if entry.get("simple_bg", True) else bg_std_arr,
                "annotations": entry.get("annotations", []),
                "roster": roster,
            }
        )
    return records


def finetune_siamese_on_real(
    encoder: SiameseIconEncoder,
    bank: VpkAssetBank,
    real_records: List[Dict],
    device: torch.device,
    steps: int = 80,
    lr: float = 3e-5,
) -> None:
    """Anti-forgetting mixed InfoNCE fine-tuning (75% synthetic across all train heroes + 25% real crops)."""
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
    train_hids = list(bank.train_hero_ids)
    occluders = [a for h in train_hids for a in bank.icons_by_hero[h]]

    for step in range(1, steps + 1):
        real_batch = [rng.choice(samples) for _ in range(min(8, len(samples)))]
        synth_hids = rng.sample(train_hids, k=min(24, len(train_hids)))
        synth_batch = []
        for h in synth_hids:
            asset = rng.choice(bank.icons_by_hero[h])
            _, scrop = synthesize_siamese_crop(bank, asset, occluders, rng)
            synth_batch.append((h, scrop))

        mixed = real_batch + synth_batch
        q_crops = torch.from_numpy(np.stack([c for _, c in mixed], axis=0)).to(device)
        pos_hids = [h for h, _ in mixed]
        neg_hids = [h for h in rng.sample(train_hids, k=min(48, len(train_hids))) if h not in pos_hids][:20]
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
        if step % 20 == 0 or step == steps:
            print(f"  [Siamese Mixed FT step {step:3d}/{steps}] InfoNCE loss={loss.item():.4f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fine-tune minimap ONNX models on real + synthetic 7.42a frames")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--val-manifest", type=Path, default=None, help="Optional strictly unseen real validation manifest")
    ap.add_argument("--real-bg-dir", type=Path, default=None, help="Optional dir of clean temporal-median real minimap backgrounds")
    ap.add_argument("--init-dir", type=Path, default=Path("tools/minimap_ml/runs/v1"))
    ap.add_argument("--out-dir", type=Path, default=Path("tools/minimap_ml/runs/v2_real"))
    ap.add_argument("--export-dir", type=Path, default=None, help="Optional dir (e.g. assets/models) for ONNX export")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--scenes-per-epoch", type=int, default=768)
    ap.add_argument("--real-prob", type=float, default=0.22)
    ap.add_argument("--real-bg-paste-prob", type=float, default=0.36)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--det-only", action="store_true", help="Freeze zero-shot Siamese encoder and fine-tune detector only")
    ap.add_argument("--verified-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = VpkAssetBank(heldout_count=16, seed=42)
    records = load_real_records(args.manifest, verified_only=args.verified_only)
    if not records:
        raise SystemExit("No real frames loaded from manifest; verify paths and --verified-only flag.")
    val_records = load_real_records(args.val_manifest, verified_only=args.verified_only) if args.val_manifest else []
    real_bgs = load_real_backgrounds(args.real_bg_dir, simple_bg=True)
    print(
        f"Loaded {len(records)} train real frames, {len(val_records)} unseen val real frames, "
        f"{len(real_bgs)} clean real backgrounds on {device}",
        flush=True,
    )

    det = MinimapDetectorNet().to(device)
    det.load_state_dict(torch.load(args.init_dir / "minimap_detector.pt", map_location=device, weights_only=True))
    enc = SiameseIconEncoder(emb_dim=64).to(device)
    enc.load_state_dict(torch.load(args.init_dir / "icon_encoder.pt", map_location=device, weights_only=True))

    val_unseen = build_val_scenes(bank, bank.heldout_hero_ids, n_scenes=120, seed=555)
    before_syn = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.14, cos_thresh=0.45)
    print(f"Before FT | Unseen-Synth E2E F1={before_syn['e2e_f1']*100:.1f}%", end="", flush=True)
    if val_records:
        before_real = evaluate_real_records(det, enc, bank, val_records, device)
        print(
            f" | Unseen-Real Det F1={before_real['det_f1']*100:.1f}% (P={before_real['det_p']*100:.1f}% R={before_real['det_r']*100:.1f}%) "
            f"E2E F1={before_real['e2e_f1']*100:.1f}% (P={before_real['e2e_p']*100:.1f}% R={before_real['e2e_r']*100:.1f}%)",
            flush=True,
        )
    else:
        print(flush=True)

    ds = MixedRealSynthDetectorDataset(
        bank,
        records,
        real_bgs,
        length=args.scenes_per_epoch,
        real_prob=args.real_prob,
        real_bg_paste_prob=args.real_bg_paste_prob,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(det.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)

    best_score = -1.0
    best_det_state = {k: v.detach().cpu().clone() for k, v in det.state_dict().items()}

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
        sched.step()

        syn_m = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.14, cos_thresh=0.45)
        msg = f"  [Ep {ep:2d}/{args.epochs}] loss={loss_sum / max(1, len(loader)):.4f} | Unseen-Synth E2E F1={syn_m['e2e_f1']*100:.1f}%"
        if val_records:
            rm = evaluate_real_records(det, enc, bank, val_records, device)
            msg += (
                f" | Unseen-Real Det F1={rm['det_f1']*100:.1f}% (P={rm['det_p']*100:.1f}% R={rm['det_r']*100:.1f}%) "
                f"E2E F1={rm['e2e_f1']*100:.1f}% (P={rm['e2e_p']*100:.1f}% R={rm['e2e_r']*100:.1f}%)"
            )
            score = 0.45 * rm["e2e_f1"] + 0.30 * rm["det_f1"] + 0.25 * syn_m["e2e_f1"]
        else:
            score = syn_m["e2e_f1"]
        if score > best_score:
            best_score = score
            best_det_state = {k: v.detach().cpu().clone() for k, v in det.state_dict().items()}
            msg += " *"
        print(msg, flush=True)

    det.load_state_dict({k: v.to(device) for k, v in best_det_state.items()})

    if not args.det_only:
        finetune_siamese_on_real(enc, bank, records, device, steps=80, lr=3e-5)

    after_syn = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.14, cos_thresh=0.45)
    print(f"After  FT | Unseen-Synth E2E F1={after_syn['e2e_f1']*100:.1f}%", end="", flush=True)
    if val_records:
        after_real = evaluate_real_records(det, enc, bank, val_records, device)
        print(
            f" | Unseen-Real Det F1={after_real['det_f1']*100:.1f}% (P={after_real['det_p']*100:.1f}% R={after_real['det_r']*100:.1f}%) "
            f"E2E F1={after_real['e2e_f1']*100:.1f}% (P={after_real['e2e_p']*100:.1f}% R={after_real['e2e_r']*100:.1f}%)",
            flush=True,
        )
    else:
        print(flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(det.state_dict(), args.out_dir / "minimap_detector.pt")
    torch.save(enc.state_dict(), args.out_dir / "icon_encoder.pt")
    print(f"Saved fine-tuned checkpoints -> {args.out_dir}", flush=True)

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
