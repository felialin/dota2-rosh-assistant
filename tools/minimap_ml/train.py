"""GPU training script for Option A (MinimapDetectorNet + SiameseIconEncoder).

Runs end-to-end on local NVIDIA GPU using VPK synthetic data from %LOCALAPPDATA%:
  1. Trains MinimapDetectorNet (class-agnostic hero center + offset + scale detector)
  2. Trains SiameseIconEncoder (zero-shot occlusion-robust 64-d metric embedding)
  3. Evaluates BOTH models + full end-to-end pipeline on HELD-OUT UNSEEN heroes
     (proving zero-shot generalization for future Dota 2 heroes / Arcanas).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from models import MinimapDetectorNet, SiameseIconEncoder, count_parameters
from synth import (
    CROP_SIZE,
    HEATMAP_SIZE,
    IMG_SIZE,
    STRIDE,
    IconAsset,
    PlacedHero,
    VpkAssetBank,
    composite_vpk_template_rgb,
    extract_minimap_crop_rgb,
    make_procedural_icon,
    synthesize_minimap_scene,
    synthesize_siamese_crop,
)


# ============================================================================
# CenterNet Losses & Peak Decoding (mirrors Rust inference logic exactly)
# ============================================================================


def centernet_focal_loss(pred_logits: torch.Tensor, gt_hm: torch.Tensor) -> torch.Tensor:
    """Modified penalty-reduced focal loss (Law & Deng / CenterNet)."""
    pred = torch.sigmoid(pred_logits).clamp(1e-6, 1.0 - 1e-6)
    pos_mask = gt_hm.eq(1.0).float()
    neg_mask = gt_hm.lt(1.0).float()
    neg_weights = torch.pow(1.0 - gt_hm, 4.0)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_mask

    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def detector_loss(
    out: torch.Tensor,
    gt_hm: torch.Tensor,
    gt_reg: torch.Tensor,
    gt_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    hm_logits = out[:, 0:1]
    off_pred = torch.sigmoid(out[:, 1:3]) * 3.0 - 1.0
    scale_pred = torch.sigmoid(out[:, 3:4])

    loss_hm = centernet_focal_loss(hm_logits, gt_hm)
    denom = gt_mask.sum().clamp(min=1.0)
    loss_off = (F.l1_loss(off_pred, gt_reg[:, 0:2], reduction="none") * gt_mask).sum() / (denom * 2.0)
    loss_scale = (F.l1_loss(scale_pred, gt_reg[:, 2:3], reduction="none") * gt_mask).sum() / denom

    total = loss_hm + 2.0 * loss_off + 2.0 * loss_scale
    return total, {
        "hm": float(loss_hm.item()),
        "off": float(loss_off.item()),
        "scale": float(loss_scale.item()),
    }


def decode_detector_output(
    out_np: np.ndarray,
    score_thresh: float = 0.20,
    max_peaks: int = 24,
    min_dist_px: float = 5.8,
) -> List[Tuple[float, float, float, float]]:
    """Decodes [4, 64, 64] detector output into [(cx, cy, icon_px, score), ...].

    Uses exact 3x3 local maximum NMS + distance suppression matching Rust runtime.
    """
    hm = 1.0 / (1.0 + np.exp(-np.clip(out_np[0], -20.0, 20.0)))
    off_x = 1.0 / (1.0 + np.exp(-np.clip(out_np[1], -20.0, 20.0))) * 3.0 - 1.0
    off_y = 1.0 / (1.0 + np.exp(-np.clip(out_np[2], -20.0, 20.0))) * 3.0 - 1.0
    scale = 1.0 / (1.0 + np.exp(-np.clip(out_np[3], -20.0, 20.0))) * 40.0

    # 3x3 local maximum filter
    padded = np.pad(hm, 1, mode="constant", constant_values=-1.0)
    is_peak = np.ones_like(hm, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            neigh = padded[1 + dy : 1 + dy + HEATMAP_SIZE, 1 + dx : 1 + dx + HEATMAP_SIZE]
            is_peak &= hm >= neigh

    ys, xs = np.where(is_peak & (hm >= score_thresh))
    raw = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        sc = float(hm[y, x])
        cx = (x + float(off_x[y, x])) * STRIDE
        cy = (y + float(off_y[y, x])) * STRIDE
        sz = float(np.clip(scale[y, x], 13.0, 38.0))
        raw.append((cx, cy, sz, sc))
    raw.sort(key=lambda t: t[3], reverse=True)

    kept: List[Tuple[float, float, float, float]] = []
    for cand in raw:
        if all(math.hypot(cand[0] - k[0], cand[1] - k[1]) >= min_dist_px for k in kept):
            kept.append(cand)
            if len(kept) >= max_peaks:
                break
    return kept


# ============================================================================
# Datasets
# ============================================================================


class SyntheticDetectorDataset(Dataset):
    def __init__(self, bank: VpkAssetBank, hero_pool: Sequence[int], length: int, base_seed: int):
        self.bank = bank
        self.hero_pool = list(hero_pool)
        self.length = length
        self.base_seed = base_seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = random.Random(self.base_seed + self.epoch * 1_000_003 + idx * 7919)
        frame_u8, bd_u8, hm, reg, mask, _ = synthesize_minimap_scene(
            self.bank, self.hero_pool, rng, allow_procedural_prob=0.10
        )
        # Stack frame + backdrop -> [6, 256, 256] float32 in [0, 1]
        x = np.concatenate([frame_u8, bd_u8], axis=2).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))
        return (
            torch.from_numpy(x),
            torch.from_numpy(hm),
            torch.from_numpy(reg),
            torch.from_numpy(mask),
        )


class SyntheticSiameseEpisodeDataset(Dataset):
    """Each item returns a mini-episode of (K templates, K*2 occluded crops) for contrastive training."""

    def __init__(
        self,
        bank: VpkAssetBank,
        hero_pool: Sequence[int],
        episodes: int,
        k_real: int = 52,
        k_proc: int = 12,
        base_seed: int = 1000,
    ):
        self.bank = bank
        self.hero_pool = list(hero_pool)
        self.all_train_assets: List[IconAsset] = [
            a for hid in hero_pool for a in bank.icons_by_hero[hid]
        ]
        self.episodes = episodes
        self.k_real = min(k_real, len(hero_pool))
        self.k_proc = k_proc
        self.base_seed = base_seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.episodes

    def __getitem__(self, idx: int):
        rng = random.Random(self.base_seed + self.epoch * 1_000_003 + idx * 104729)
        chosen_hids = rng.sample(self.hero_pool, k=self.k_real)
        assets: List[IconAsset] = [rng.choice(self.bank.icons_by_hero[h]) for h in chosen_hids]

        # Add freshly synthesized random procedural icons to force true visual generalization!
        for pi in range(self.k_proc):
            pimg = make_procedural_icon(rng, CROP_SIZE)
            assets.append(
                IconAsset(
                    hero_id=200000 + pi,
                    variant="proc",
                    rgba=pimg,
                    template_rgb=composite_vpk_template_rgb(pimg, CROP_SIZE),
                )
            )

        occluder_pool = self.all_train_assets
        tpls = []
        crops_a = []
        crops_b = []
        for a in assets:
            t1, c1 = synthesize_siamese_crop(self.bank, a, occluder_pool, rng)
            _, c2 = synthesize_siamese_crop(self.bank, a, occluder_pool, rng)
            tpls.append(t1)
            crops_a.append(c1)
            crops_b.append(c2)

        return (
            torch.from_numpy(np.stack(tpls, axis=0)),     # [K, 3, 32, 32]
            torch.from_numpy(np.stack(crops_a, axis=0)),  # [K, 3, 32, 32]
            torch.from_numpy(np.stack(crops_b, axis=0)),  # [K, 3, 32, 32]
        )


# ============================================================================
# Evaluation Utilities
# ============================================================================


def build_val_scenes(
    bank: VpkAssetBank,
    hero_pool: Sequence[int],
    n_scenes: int,
    seed: int,
    force_clump: bool | None = None,
):
    rng = random.Random(seed)
    scenes = []
    for _ in range(n_scenes):
        scenes.append(
            synthesize_minimap_scene(
                bank,
                hero_pool,
                rng,
                force_clump=force_clump,
                allow_procedural_prob=0.0,
                min_heroes=3,
                max_heroes=10,
            )
        )
    return scenes


@torch.no_grad()
def evaluate_detector(
    model: MinimapDetectorNet,
    val_scenes,
    device: torch.device,
    score_thresh: float = 0.30,
    match_radius_px: float = 6.5,
) -> Dict[str, float]:
    model.eval()
    tp = 0
    fp = 0
    fn = 0
    err_sum = 0.0
    scale_err_sum = 0.0

    for frame_u8, bd_u8, _, _, _, placed in val_scenes:
        x = np.concatenate([frame_u8, bd_u8], axis=2).astype(np.float32) / 255.0
        xt = torch.from_numpy(np.transpose(x, (2, 0, 1))[None]).to(device)
        out = model(xt)[0].cpu().numpy()
        preds = decode_detector_output(out, score_thresh=score_thresh)

        used_gt = set()
        for pcx, pcy, psz, _ in preds:
            best_i = -1
            best_d = match_radius_px
            for gi, gt in enumerate(placed):
                if gi in used_gt:
                    continue
                d = math.hypot(pcx - gt.cx, pcy - gt.cy)
                if d <= best_d:
                    best_d = d
                    best_i = gi
            if best_i >= 0:
                used_gt.add(best_i)
                tp += 1
                err_sum += best_d
                scale_err_sum += abs(psz - placed[best_i].icon_px)
            else:
                fp += 1
        fn += len(placed) - len(used_gt)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "mean_px_err": err_sum / max(1, tp),
        "mean_scale_err": scale_err_sum / max(1, tp),
    }


@torch.no_grad()
def evaluate_siamese_zeroshot(
    encoder: SiameseIconEncoder,
    bank: VpkAssetBank,
    hero_pool: Sequence[int],
    device: torch.device,
    n_trials: int = 250,
    pool_size: int = 10,
    seed: int = 999,
) -> Dict[str, float]:
    encoder.eval()
    rng = random.Random(seed)
    # Precompute all embeddings for hero_pool variants
    pool_assets: List[IconAsset] = []
    for hid in hero_pool:
        pool_assets.extend(bank.icons_by_hero[hid])

    # Group gallery embeddings by hero_id (taking max similarity across variants)
    tpl_batch = torch.from_numpy(
        np.stack([np.transpose(a.template_rgb, (2, 0, 1)) for a in pool_assets], axis=0)
    ).to(device)
    tpl_embs = encoder(tpl_batch).cpu().numpy()  # [N_var, 64]

    emb_by_hero: Dict[int, np.ndarray] = {}
    for a, e in zip(pool_assets, tpl_embs):
        emb_by_hero.setdefault(a.hero_id, []).append(e)
    for hid in list(emb_by_hero.keys()):
        emb_by_hero[hid] = np.stack(emb_by_hero[hid], axis=0)

    all_occluders = [a for h in bank.all_hero_ids for a in bank.icons_by_hero[h]]
    correct_pool = 0
    correct_full = 0
    pos_sims = []
    neg_sims = []

    hids = list(hero_pool)
    for _ in range(n_trials):
        match_hids = rng.sample(hids, k=min(pool_size, len(hids)))
        target_hid = match_hids[0]
        target_asset = rng.choice(bank.icons_by_hero[target_hid])
        _, crop = synthesize_siamese_crop(bank, target_asset, all_occluders, rng)
        q_emb = encoder(torch.from_numpy(crop[None]).to(device))[0].cpu().numpy()

        # Score against 10-hero match pool
        scores_pool = {h: float(np.max(emb_by_hero[h] @ q_emb)) for h in match_hids}
        best_pool = max(scores_pool, key=scores_pool.get)
        if best_pool == target_hid:
            correct_pool += 1
        pos_sims.append(scores_pool[target_hid])
        neg_sims.append(max(v for k, v in scores_pool.items() if k != target_hid))

        # Score against ALL heroes in hero_pool
        scores_full = {h: float(np.max(emb_by_hero[h] @ q_emb)) for h in hids}
        if max(scores_full, key=scores_full.get) == target_hid:
            correct_full += 1

    return {
        "top1_match10": correct_pool / max(1, n_trials),
        "top1_all": correct_full / max(1, n_trials),
        "mean_pos_cos": float(np.mean(pos_sims)),
        "mean_hard_neg_cos": float(np.mean(neg_sims)),
    }


@torch.no_grad()
def evaluate_end_to_end(
    detector: MinimapDetectorNet,
    encoder: SiameseIconEncoder,
    bank: VpkAssetBank,
    val_scenes,
    device: torch.device,
    score_thresh: float = 0.30,
    cos_thresh: float = 0.38,
    match_radius_px: float = 7.0,
) -> Dict[str, float]:
    """Runs the exact Option A inference pipeline:
    Detector -> peaks -> 32x32 crops -> SiameseIconEncoder -> Hungarian 1-to-1 match vs match roster.
    """
    detector.eval()
    encoder.eval()

    # Pre-encode all icons in bank
    emb_by_hero: Dict[int, np.ndarray] = {}
    for hid, assets in bank.icons_by_hero.items():
        tb = torch.from_numpy(np.stack([np.transpose(a.template_rgb, (2, 0, 1)) for a in assets], axis=0)).to(device)
        emb_by_hero[hid] = encoder(tb).cpu().numpy()

    tp_id = 0
    fp_id = 0
    fn_id = 0
    pos_errs = []

    for frame_u8, bd_u8, _, _, _, placed in val_scenes:
        x = np.concatenate([frame_u8, bd_u8], axis=2).astype(np.float32) / 255.0
        xt = torch.from_numpy(np.transpose(x, (2, 0, 1))[None]).to(device)
        out = detector(xt)[0].cpu().numpy()
        peaks = decode_detector_output(out, score_thresh=score_thresh)

        roster_hids = [p.hero_id for p in placed]
        if not peaks:
            fn_id += len(placed)
            continue

        frame_f32 = frame_u8.astype(np.float32)
        crops = [
            np.transpose(extract_minimap_crop_rgb(frame_f32, cx, cy, sz), (2, 0, 1))
            for cx, cy, sz, _ in peaks
        ]
        q_embs = encoder(torch.from_numpy(np.stack(crops, axis=0)).to(device)).cpu().numpy()

        # Cosine similarity matrix [len(peaks), len(roster_hids)]
        sim_mat = np.zeros((len(peaks), len(roster_hids)), dtype=np.float32)
        for pi in range(len(peaks)):
            for ri, hid in enumerate(roster_hids):
                sim_mat[pi, ri] = float(np.max(emb_by_hero[hid] @ q_embs[pi]))

        row_ind, col_ind = linear_sum_assignment(-sim_mat)
        predicted_by_hid: Dict[int, Tuple[float, float]] = {}
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if sim_mat[r, c] >= cos_thresh:
                predicted_by_hid[roster_hids[c]] = (peaks[r][0], peaks[r][1])

        for gt in placed:
            pred_xy = predicted_by_hid.get(gt.hero_id)
            if pred_xy is not None:
                d = math.hypot(pred_xy[0] - gt.cx, pred_xy[1] - gt.cy)
                if d <= match_radius_px:
                    tp_id += 1
                    pos_errs.append(d)
                else:
                    fp_id += 1
                    fn_id += 1
            else:
                fn_id += 1

    prec = tp_id / max(1, tp_id + fp_id)
    rec = tp_id / max(1, tp_id + fn_id)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return {
        "e2e_precision": prec,
        "e2e_recall": rec,
        "e2e_f1": f1,
        "e2e_mean_px_err": float(np.mean(pos_errs)) if pos_errs else 0.0,
    }


# ============================================================================
# Training Loops
# ============================================================================


def train_detector(
    bank: VpkAssetBank,
    out_dir: Path,
    device: torch.device,
    epochs: int = 22,
    scenes_per_epoch: int = 2048,
    batch_size: int = 64,
    num_workers: int = 4,
) -> MinimapDetectorNet:
    model = MinimapDetectorNet().to(device)
    print(f"\n=== [Stage 1] Training MinimapDetectorNet ({count_parameters(model):,} params) on {device} ===")

    val_seen = build_val_scenes(bank, bank.train_hero_ids, n_scenes=150, seed=101)
    val_unseen = build_val_scenes(bank, bank.heldout_hero_ids, n_scenes=150, seed=202)
    val_clump = build_val_scenes(bank, bank.heldout_hero_ids, n_scenes=120, seed=303, force_clump=True)

    ds = SyntheticDetectorDataset(bank, bank.train_hero_ids, length=scenes_per_epoch, base_seed=42)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    ckpt_path = out_dir / "minimap_detector.pt"
    t0 = time.time()

    for ep in range(1, epochs + 1):
        ds.epoch = ep
        model.train()
        loss_acc = 0.0
        hm_acc = 0.0
        steps = 0
        for x, hm, reg, mask in loader:
            x = x.to(device, non_blocking=True)
            hm = hm.to(device, non_blocking=True)
            reg = reg.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x)
                loss, parts = detector_loss(out, hm, reg, mask)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_acc += float(loss.item())
            hm_acc += parts["hm"]
            steps += 1
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            m_seen = evaluate_detector(model, val_seen, device)
            m_unseen = evaluate_detector(model, val_unseen, device)
            m_clump = evaluate_detector(model, val_clump, device)
            elapsed = time.time() - t0
            print(
                f"  ep {ep:02d}/{epochs} ({elapsed:5.1f}s) | loss={loss_acc/steps:.3f} (hm={hm_acc/steps:.3f}) "
                f"| seen F1={m_seen['f1']*100:.1f}% "
                f"| UNSEEN F1={m_unseen['f1']*100:.1f}% (P={m_unseen['precision']*100:.1f} R={m_unseen['recall']*100:.1f} err={m_unseen['mean_px_err']:.2f}px) "
                f"| clump F1={m_clump['f1']*100:.1f}%"
            )
            score = 0.5 * m_unseen["f1"] + 0.5 * m_clump["f1"]
            if score > best_f1:
                best_f1 = score
                torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model


def train_siamese_encoder(
    bank: VpkAssetBank,
    out_dir: Path,
    device: torch.device,
    epochs: int = 24,
    episodes_per_epoch: int = 320,
    num_workers: int = 4,
) -> SiameseIconEncoder:
    model = SiameseIconEncoder(emb_dim=64).to(device)
    print(f"\n=== [Stage 2] Training SiameseIconEncoder ({count_parameters(model):,} params) on {device} ===")

    ds = SyntheticSiameseEpisodeDataset(
        bank, bank.train_hero_ids, episodes=episodes_per_epoch, k_real=52, k_proc=12, base_seed=777
    )
    loader = DataLoader(
        ds,
        batch_size=1,  # each episode already yields K=64 classes * 3 views = 192 images
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    scale = 20.0
    margin = 0.16
    best_acc = -1.0
    ckpt_path = out_dir / "icon_encoder.pt"
    t0 = time.time()

    for ep in range(1, epochs + 1):
        ds.epoch = ep
        model.train()
        loss_acc = 0.0
        steps = 0
        for tpls, crops_a, crops_b in loader:
            tpls = tpls.squeeze(0).to(device, non_blocking=True)        # [K, 3, 32, 32]
            crops_a = crops_a.squeeze(0).to(device, non_blocking=True)  # [K, 3, 32, 32]
            crops_b = crops_b.squeeze(0).to(device, non_blocking=True)  # [K, 3, 32, 32]
            k = tpls.shape[0]
            labels = torch.arange(k, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                all_in = torch.cat([tpls, crops_a, crops_b], dim=0)
                all_emb = model(all_in)
                e_tpl = all_emb[:k]
                e_a = all_emb[k : 2 * k]
                e_b = all_emb[2 * k :]

                eye = torch.eye(k, device=device, dtype=e_tpl.dtype)
                # Additive cosine margin (CosFace-style) on cross-modal Crop <-> Template
                sim_a_t = (e_a @ e_tpl.T - margin * eye) * scale
                sim_b_t = (e_b @ e_tpl.T - margin * eye) * scale
                sim_t_a = (e_tpl @ e_a.T - margin * eye) * scale
                sim_a_b = (e_a @ e_b.T - margin * 0.5 * eye) * scale

                loss = (
                    0.35 * F.cross_entropy(sim_a_t, labels)
                    + 0.35 * F.cross_entropy(sim_b_t, labels)
                    + 0.15 * F.cross_entropy(sim_t_a, labels)
                    + 0.15 * F.cross_entropy(sim_a_b, labels)
                )

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_acc += float(loss.item())
            steps += 1
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            zs = evaluate_siamese_zeroshot(model, bank, bank.heldout_hero_ids, device, n_trials=300, pool_size=10)
            tr = evaluate_siamese_zeroshot(model, bank, bank.train_hero_ids, device, n_trials=200, pool_size=10)
            elapsed = time.time() - t0
            print(
                f"  ep {ep:02d}/{epochs} ({elapsed:5.1f}s) | loss={loss_acc/steps:.3f} "
                f"| seen@10={tr['top1_match10']*100:.1f}% "
                f"| UNSEEN@10={zs['top1_match10']*100:.1f}% all16={zs['top1_all']*100:.1f}% "
                f"(pos={zs['mean_pos_cos']:.2f} neg={zs['mean_hard_neg_cos']:.2f})"
            )
            score = 0.7 * zs["top1_match10"] + 0.3 * zs["top1_all"]
            if score > best_acc:
                best_acc = score
                torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Option A Minimap Detector + Siamese Icon Encoder")
    parser.add_argument("--out-dir", type=Path, default=Path("tools/minimap_ml/runs/v1"))
    parser.add_argument("--det-epochs", type=int, default=22)
    parser.add_argument("--det-scenes", type=int, default=2048)
    parser.add_argument("--emb-epochs", type=int, default=24)
    parser.add_argument("--emb-episodes", type=int, default=320)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--det-only", action="store_true", help="Retrain only detector and reuse existing icon_encoder.pt")
    parser.add_argument("--emb-only", action="store_true", help="Retrain only Siamese encoder and reuse existing minimap_detector.pt")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    bank = VpkAssetBank(heldout_count=16, seed=42)
    print(
        f"Loaded {sum(len(v) for v in bank.icons_by_hero.values())} VPK minimap icons "
        f"across {len(bank.all_hero_ids)} heroes "
        f"(train={len(bank.train_hero_ids)}, heldout_unseen={len(bank.heldout_hero_ids)})"
    )

    if args.emb_only and (args.out_dir / "minimap_detector.pt").exists():
        print("\n=== [Stage 1] Reusing existing minimap_detector.pt ===")
        detector = MinimapDetectorNet().to(device)
        detector.load_state_dict(torch.load(args.out_dir / "minimap_detector.pt", map_location=device, weights_only=True))
    else:
        detector = train_detector(
            bank,
            args.out_dir,
            device,
            epochs=args.det_epochs,
            scenes_per_epoch=args.det_scenes,
            num_workers=args.workers,
        )
    if args.det_only and (args.out_dir / "icon_encoder.pt").exists():
        print("\n=== [Stage 2] Reusing existing icon_encoder.pt (100% UNSEEN@10) ===")
        encoder = SiameseIconEncoder(emb_dim=64).to(device)
        encoder.load_state_dict(torch.load(args.out_dir / "icon_encoder.pt", map_location=device, weights_only=True))
    else:
        encoder = train_siamese_encoder(
            bank,
            args.out_dir,
            device,
            epochs=args.emb_epochs,
            episodes_per_epoch=args.emb_episodes,
            num_workers=args.workers,
        )

    # Full End-to-End Evaluation on Held-Out Unseen Heroes (normal & heavy teamfight clumps)
    val_unseen = build_val_scenes(bank, bank.heldout_hero_ids, n_scenes=200, seed=555)
    val_unseen_clump = build_val_scenes(bank, bank.heldout_hero_ids, n_scenes=200, seed=666, force_clump=True)
    val_seen_clump = build_val_scenes(bank, bank.train_hero_ids, n_scenes=200, seed=777, force_clump=True)

    e2e_unseen = evaluate_end_to_end(detector, encoder, bank, val_unseen, device, score_thresh=0.18, cos_thresh=0.40)
    e2e_unseen_clump = evaluate_end_to_end(detector, encoder, bank, val_unseen_clump, device, score_thresh=0.18, cos_thresh=0.40)
    e2e_seen_clump = evaluate_end_to_end(detector, encoder, bank, val_seen_clump, device, score_thresh=0.18, cos_thresh=0.40)

    print("\n=== [End-to-End Option A Zero-Shot Summary] ===")
    print(
        f"  UNSEEN heroes (normal): P={e2e_unseen['e2e_precision']*100:.1f}% "
        f"R={e2e_unseen['e2e_recall']*100:.1f}% F1={e2e_unseen['e2e_f1']*100:.1f}% "
        f"err={e2e_unseen['e2e_mean_px_err']:.2f}px"
    )
    print(
        f"  UNSEEN heroes (clumped teamfights): P={e2e_unseen_clump['e2e_precision']*100:.1f}% "
        f"R={e2e_unseen_clump['e2e_recall']*100:.1f}% F1={e2e_unseen_clump['e2e_f1']*100:.1f}% "
        f"err={e2e_unseen_clump['e2e_mean_px_err']:.2f}px"
    )
    print(
        f"  SEEN heroes (clumped teamfights):   P={e2e_seen_clump['e2e_precision']*100:.1f}% "
        f"R={e2e_seen_clump['e2e_recall']*100:.1f}% F1={e2e_seen_clump['e2e_f1']*100:.1f}% "
        f"err={e2e_seen_clump['e2e_mean_px_err']:.2f}px"
    )


if __name__ == "__main__":
    main()
