"""Mixed Real + Synthetic hard-example fine-tuning for Option A minimap ONNX models.

Fine-tunes `MinimapDetectorNet` (and optionally `SiameseIconEncoder`) starting from an
existing checkpoint (`tools/minimap_ml/runs/v4_det_only/*.pt` or `v1/*.pt`) using:
  - Verified labeled real Dota 2 7.42a minimap frames (`manifest_train.json`) with
    joint sub-pixel translation jitter and safe out-of-GT hard-negative clutter
  - Smear-free hero-masked train-only 7.42a real backgrounds + clean real backgrounds
    with targeted D1 hard-negative clutter (spell/TP glows, observer/sentry wards,
    custom courier sprites, power/bounty runes, dense lane creep clashes) and heavy
    teamfight multi-hero semi-occlusion clumps
  - Fresh synthetic 7.42a VPK replay scenes (prevents catastrophic forgetting on unseen
    heroes and teaches base-building / landmark rejection across all map styles)
  - D2 Hard-Negative OHEM Focal Loss + Twin-Peak Valley Carving + Clump-Sharp Offset Loss

Exports verified `tract-onnx`-compatible ONNX files directly when `--export-dir` is given
(preserving frozen `icon_encoder.onnx` untouched under `--det-only`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from scipy.optimize import linear_sum_assignment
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
    _draw_courier_diamond,
    _paste_rgba,
    crop_overview_to_block,
    default_data_dir,
    extract_minimap_crop_rgb,
    make_procedural_icon,
    overview_uv_to_block_uv,
    synthesize_minimap_scene,
    synthesize_siamese_crop,
)
from train import build_val_scenes, decode_detector_output, evaluate_detector, evaluate_end_to_end


TARGET_DOTA_PATCH = "7.42a"


def _shift_rgb_clamped(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shifts an HxWx3 array by (dx, dy) with edge clamping (no wrap-around border artifacts)."""
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return arr[np.ix_(ys, xs)]


def _extract_static_742a_landmarks(bank: VpkAssetBank) -> Dict[str, Any]:
    """Precomputes 7.42a landmark pixel coordinates in 256x256 #minimap_block space."""
    landmarks: List[Tuple[float, float]] = []
    towers: List[Tuple[float, float, bool]] = []
    runes: List[Tuple[float, float]] = []
    lane_pts: List[Tuple[float, float]] = []

    for u, v, is_rad in bank.tower_uvs:
        bu, bv = overview_uv_to_block_uv(u, v)
        px, py = bu * IMG_SIZE, bv * IMG_SIZE
        if 4.0 <= px <= IMG_SIZE - 4.0 and 4.0 <= py <= IMG_SIZE - 4.0:
            towers.append((px, py, is_rad))
            landmarks.append((px, py))

    for u, v in bank.camp_uvs:
        bu, bv = overview_uv_to_block_uv(u, v)
        px, py = bu * IMG_SIZE, bv * IMG_SIZE
        if 4.0 <= px <= IMG_SIZE - 4.0 and 4.0 <= py <= IMG_SIZE - 4.0:
            landmarks.append((px, py))

    for kind, u, v in bank.objective_uvs:
        bu, bv = overview_uv_to_block_uv(u, v)
        px, py = bu * IMG_SIZE, bv * IMG_SIZE
        if 4.0 <= px <= IMG_SIZE - 4.0 and 4.0 <= py <= IMG_SIZE - 4.0:
            landmarks.append((px, py))
            if kind in ("power_rune", "bounty_rune"):
                runes.append((px, py))

    for sp in bank.lane_uvs:
        for u, v in sp:
            bu, bv = overview_uv_to_block_uv(u, v)
            px, py = bu * IMG_SIZE, bv * IMG_SIZE
            if 6.0 <= px <= IMG_SIZE - 6.0 and 6.0 <= py <= IMG_SIZE - 6.0:
                lane_pts.append((px, py))

    # Derive Radiant (bottom-left) and Dire (top-right) base cluster hotspots from 7.42a towers
    rad_base = [(x, y) for x, y, is_rad in towers if is_rad and x < 92.0 and y > 164.0]
    dire_base = [(x, y) for x, y, is_rad in towers if (not is_rad) and x > 164.0 and y < 92.0]
    base_clusters: List[Tuple[float, float, bool]] = []
    for pts, is_rad in ((rad_base, True), (dire_base, False)):
        if pts:
            bx = float(np.mean([p[0] for p in pts]))
            by = float(np.mean([p[1] for p in pts]))
            base_clusters.append((bx, by, is_rad))
            for ox, oy in ((-14, 14), (-6, 6), (0, 0), (8, -8), (-18, 22), (14, -14)):
                lx = float(np.clip(bx + ox, 8.0, IMG_SIZE - 8.0))
                ly = float(np.clip(by + oy, 8.0, IMG_SIZE - 8.0))
                landmarks.append((lx, ly))

    return {
        "landmarks": landmarks,
        "towers": towers,
        "runes": runes,
        "lane_pts": lane_pts,
        "base_clusters": base_clusters,
    }


def _draw_spell_or_tp_effect(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rng: random.Random,
    *,
    over_hero: bool = False,
) -> None:
    """Draws high-frequency Dota 2 minimap TP rings and teamfight spell effect glows."""
    kind = rng.choice(["tp_ring", "cyan_burst", "warm_aoe", "purple_pulse", "green_aura"])
    if kind == "tp_ring":
        r = rng.uniform(7.5, 16.5) if not over_hero else rng.uniform(9.5, 16.0)
        alpha_fill = rng.randint(28, 65) if over_hero else rng.randint(45, 95)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(65, 175, 255, alpha_fill), outline=(125, 225, 255, rng.randint(170, 240)), width=rng.choice([1, 2]))
        r2 = r * rng.uniform(0.55, 0.78)
        draw.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=(210, 245, 255, rng.randint(130, 210)), width=1)
    elif kind == "cyan_burst":
        r = rng.uniform(5.5, 13.0)
        a_out = rng.randint(35, 85) if over_hero else rng.randint(70, 145)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(45, 205, 235, a_out))
        r2 = r * 0.55
        draw.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), fill=(185, 250, 255, min(220, a_out + 55)))
    elif kind == "warm_aoe":
        r = rng.uniform(5.5, 12.5)
        a_out = rng.randint(35, 80) if over_hero else rng.randint(75, 150)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(250, 130, 35, a_out), outline=(255, 215, 90, rng.randint(150, 235)), width=rng.choice([1, 2]))
        r2 = r * 0.5
        draw.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), fill=(255, 235, 140, min(210, a_out + 45)))
    elif kind == "purple_pulse":
        r = rng.uniform(5.5, 12.0)
        a_out = rng.randint(35, 80) if over_hero else rng.randint(75, 145)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(175, 65, 235, a_out), outline=(235, 145, 255, rng.randint(150, 230)), width=1)
    else:
        r = rng.uniform(5.5, 11.5)
        a_out = rng.randint(35, 80) if over_hero else rng.randint(75, 140)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(85, 235, 95, a_out), outline=(195, 255, 135, rng.randint(150, 225)), width=1)


def _draw_ward_or_courier_hardneg(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rng: random.Random,
    kind: Optional[str] = None,
) -> None:
    """Draws realistic 4K 7.42a observer/sentry wards, custom courier sprites, and runes."""
    if kind is None:
        kind = rng.choice(["obs_ward", "sentry_ward", "custom_courier", "diamond_courier", "rune"])
    if kind == "obs_ward":
        rx = rng.uniform(4.6, 6.2)
        ry = rx * rng.uniform(0.62, 0.78)
        draw.ellipse((cx - rx - 1, cy - ry - 1, cx + rx + 1, cy + ry + 1), fill=(10, 16, 10, 215))
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(230, 240, 125, 235), outline=(42, 225, 58, 250), width=2)
        draw.ellipse((cx - 2.0, cy - 2.0, cx + 2.0, cy + 2.0), fill=(20, 105, 35, 245))
    elif kind == "sentry_ward":
        rx = rng.uniform(4.4, 5.8)
        ry = rx * rng.uniform(0.62, 0.78)
        draw.ellipse((cx - rx - 1, cy - ry - 1, cx + rx + 1, cy + ry + 1), fill=(10, 14, 22, 215))
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(175, 230, 255, 235), outline=(45, 150, 250, 250), width=2)
        draw.ellipse((cx - 1.8, cy - 1.8, cx + 1.8, cy + 1.8), fill=(25, 75, 170, 245))
    elif kind == "custom_courier":
        # Simulates real 4K custom courier/animal sprites (white/grey/brown/teal/penguin icons)
        r = rng.uniform(4.2, 6.6)
        palette = rng.choice([
            ((225, 228, 232, 240), (70, 76, 82, 235), (255, 255, 255, 235)),    # white/grey courier
            ((165, 125, 88, 240), (78, 52, 34, 235), (235, 210, 165, 235)),     # brown animal courier
            ((40, 44, 52, 240), (235, 238, 245, 240), (245, 175, 45, 235)),     # penguin-like courier
            ((95, 210, 235, 240), (35, 95, 125, 235), (235, 250, 255, 240)),    # cyan winged courier
            ((190, 95, 85, 240), (90, 35, 35, 235), (245, 210, 185, 235)),      # red/warm courier
        ])
        body, accent, hi = palette
        draw.ellipse((cx - r - 1.2, cy - r - 1.2, cx + r + 1.2, cy + r + 1.2), fill=(12, 14, 16, 210))
        draw.ellipse((cx - r, cy - r * 0.9, cx + r, cy + r * 0.9), fill=body)
        draw.ellipse((cx - r * 0.65, cy - r * 0.6, cx + r * 0.65, cy + r * 0.45), fill=accent)
        draw.ellipse((cx - r * 0.35, cy - r * 0.45, cx + r * 0.35, cy + r * 0.15), fill=hi)
    elif kind == "diamond_courier":
        _draw_courier_diamond(draw, cx, cy, rng.uniform(3.2, 4.8), is_ally=(rng.random() < 0.70))
    else:
        # Power / Bounty rune orb
        r = rng.uniform(3.4, 5.2)
        col = rng.choice([
            (70, 220, 250, 240),   # DD / Water / Arcane cyan
            (250, 195, 45, 240),   # Bounty / Illusion gold
            (235, 75, 55, 240),    # Haste red
            (195, 85, 245, 240),   # Arcane purple
            (75, 235, 105, 240),   # Regen green
        ])
        draw.ellipse((cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1), fill=(12, 14, 18, 220))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
        draw.ellipse((cx - r * 0.4, cy - r * 0.4, cx + r * 0.4, cy + r * 0.4), fill=(245, 250, 255, 210))


def _draw_dense_creep_clash(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rng: random.Random,
    mixed_teams: bool = True,
) -> None:
    """Draws a dense 7.42a lane creep wave clash (6-14 bright red/green dots + siege unit)."""
    n_dots = rng.randint(6, 13)
    ang = rng.uniform(0.0, math.pi)
    ux, uy = math.cos(ang), math.sin(ang)
    for k in range(n_dots):
        is_rad = (k % 2 == 0) if mixed_teams else (rng.random() < 0.5)
        col = TEAM_GREEN if is_rad else TEAM_RED
        side_off = (-3.5 if is_rad else 3.5) if mixed_teams else 0.0
        px = cx + ux * side_off + rng.uniform(-6.5, 6.5)
        py = cy + uy * side_off + rng.uniform(-6.5, 6.5)
        r = rng.uniform(1.6, 2.7)
        draw.ellipse((px - r, py - r, px + r, py + r), fill=(*col, 240), outline=(10, 12, 12, 165))


def _draw_base_buildings_synth(
    draw: ImageDraw.ImageDraw,
    static_info: Dict[str, Any],
    rng: random.Random,
) -> List[Tuple[float, float]]:
    """Draws 4K simple-bg Radiant & Dire Ancient/Barracks/Fountain clusters on pure synthetic maps."""
    pts: List[Tuple[float, float]] = []
    flip = rng.random() < 0.12
    for bx, by, is_rad in static_info.get("base_clusters", []):
        col = TEAM_GREEN if (is_rad ^ flip) else TEAM_RED
        # Ancient diamond/square
        anc_x = bx + (-12.0 if is_rad else 12.0)
        anc_y = by + (12.0 if is_rad else -12.0)
        s = rng.uniform(4.8, 6.4)
        draw.rectangle((anc_x - s, anc_y - s, anc_x + s, anc_y + s), fill=(*col, 245), outline=(10, 12, 12, 230), width=1)
        pts.append((anc_x, anc_y))
        # Barracks cluster
        for ox, oy in ((-16, -6), (-6, -14), (6, -12), (12, 4), (4, 14), (-12, 12)):
            rx = bx + ox * (0.9 if is_rad else -0.9)
            ry = by + oy * (0.9 if is_rad else -0.9)
            bs = rng.uniform(2.6, 3.8)
            draw.rectangle((rx - bs, ry - bs, rx + bs, ry + bs), fill=(*col, 238), outline=(10, 12, 12, 215))
            pts.append((rx, ry))
        # Fountain white house icon
        fx = float(np.clip(anc_x + (-18.0 if is_rad else 18.0), 10.0, IMG_SIZE - 10.0))
        fy = float(np.clip(anc_y + (16.0 if is_rad else -16.0), 10.0, IMG_SIZE - 10.0))
        draw.rectangle((fx - 3.5, fy - 2.5, fx + 3.5, fy + 3.5), fill=(228, 232, 236, 235), outline=(18, 20, 22, 210))
        draw.polygon([(fx - 4.5, fy - 2.0), (fx, fy - 6.0), (fx + 4.5, fy - 2.0)], fill=(235, 240, 245, 235))
        pts.append((fx, fy))
    return pts


def _draw_hard_negative_clutter(
    draw: ImageDraw.ImageDraw,
    static_info: Dict[str, Any],
    avoid_pts: Sequence[Tuple[float, float]],
    rng: random.Random,
    *,
    min_avoid_dist: float = 18.0,
    n_spells: Tuple[int, int] = (1, 3),
    n_wards_couriers: Tuple[int, int] = (2, 6),
    n_creep_clashes: Tuple[int, int] = (1, 4),
) -> List[Tuple[float, float]]:
    """Stamps targeted D1 hard-negative clutter strictly away from `avoid_pts` and returns their coords."""
    clutter: List[Tuple[float, float]] = []

    def is_clear(x: float, y: float, min_d: float = min_avoid_dist) -> bool:
        if not (10.0 <= x <= IMG_SIZE - 10.0 and 10.0 <= y <= IMG_SIZE - 10.0):
            return False
        return all(math.hypot(x - ax, y - ay) >= min_d for ax, ay in avoid_pts)

    # 1. Wards, custom couriers, and runes
    for _ in range(rng.randint(*n_wards_couriers)):
        if static_info["runes"] and rng.random() < 0.25:
            rx, ry = rng.choice(static_info["runes"])
            cx = rx + rng.uniform(-3.0, 3.0)
            cy = ry + rng.uniform(-3.0, 3.0)
            if is_clear(cx, cy, min_d=max(14.0, min_avoid_dist * 0.8)):
                _draw_ward_or_courier_hardneg(draw, cx, cy, rng, kind="rune")
                clutter.append((cx, cy))
                continue
        for _try in range(10):
            cx = rng.uniform(14.0, IMG_SIZE - 14.0)
            cy = rng.uniform(14.0, IMG_SIZE - 14.0)
            if is_clear(cx, cy):
                _draw_ward_or_courier_hardneg(draw, cx, cy, rng)
                clutter.append((cx, cy))
                break

    # 2. Standalone spell / TP glows
    for _ in range(rng.randint(*n_spells)):
        for _try in range(10):
            if static_info["towers"] and rng.random() < 0.45:
                tx, ty, _ = rng.choice(static_info["towers"])
                cx = tx + rng.uniform(-8.0, 8.0)
                cy = ty + rng.uniform(-8.0, 8.0)
            else:
                cx = rng.uniform(18.0, IMG_SIZE - 18.0)
                cy = rng.uniform(18.0, IMG_SIZE - 18.0)
            if is_clear(cx, cy):
                _draw_spell_or_tp_effect(draw, cx, cy, rng, over_hero=False)
                clutter.append((cx, cy))
                break

    # 3. Dense lane creep clashes along 7.42a lane splines
    lane_pts = static_info.get("lane_pts", [])
    if lane_pts:
        for _ in range(rng.randint(*n_creep_clashes)):
            for _try in range(10):
                lx, ly = rng.choice(lane_pts)
                cx = lx + rng.uniform(-5.0, 5.0)
                cy = ly + rng.uniform(-5.0, 5.0)
                if is_clear(cx, cy):
                    _draw_dense_creep_clash(draw, cx, cy, rng, mixed_teams=(rng.random() < 0.70))
                    clutter.append((cx, cy))
                    break

    return clutter


def build_centernet_targets(
    annotations: List[Dict[str, Any]],
    clutter_pts: Sequence[Tuple[float, float]] = (),
    valley_weight: float = 3.0,
    halo_weight: float = 1.75,
    clutter_weight: float = 2.4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encodes hero annotations into CenterNet targets PLUS D2 twin-peak valley & hard-negative maps.

    Returns:
      hm:         [1, 64, 64] adaptive clump-aware Gaussian target (valley-carved between close pairs)
      reg:        [3, 64, 64] signed 3x3 offset + normalized icon diameter
      reg_mask:   [1, 64, 64] offset/scale regression weight (higher on center & clumped/occluded heroes)
      pos_weight: [1, 64, 64] per-hero positive focal weight (boosted for occluded / tight-clump heroes)
      neg_weight: [1, 64, 64] per-cell negative penalty weight (boosted on valleys, hero halos, clutter)
    """
    hm = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    reg = np.zeros((3, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    reg_mask = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    pos_weight = np.ones((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    neg_weight = np.ones((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    best_cell_dist = np.full((HEATMAP_SIZE, HEATMAP_SIZE), 1e9, dtype=np.float32)

    ys, xs = np.mgrid[0:HEATMAP_SIZE, 0:HEATMAP_SIZE].astype(np.float32)
    n = len(annotations)
    coords = [(float(a["cx"]), float(a["cy"])) for a in annotations]
    grid_centers: List[Tuple[int, int]] = []
    nearest_dists: List[float] = []

    for i, (cx, cy) in enumerate(coords):
        d_nn = min((math.hypot(cx - coords[j][0], cy - coords[j][1]) for j in range(n) if j != i), default=999.0)
        nearest_dists.append(d_nn)
        gx = int(np.clip(math.floor(cx / STRIDE), 0, HEATMAP_SIZE - 1))
        gy = int(np.clip(math.floor(cy / STRIDE), 0, HEATMAP_SIZE - 1))
        grid_centers.append((gx, gy))

    exact_centers_set = set(grid_centers)

    for i, ann in enumerate(annotations):
        cx, cy = coords[i]
        sz = float(ann.get("icon_px", 21.5))
        occ = bool(ann.get("occluded", False))
        d_nn = nearest_dists[i]
        gx_f = cx / STRIDE
        gy_f = cy / STRIDE
        gx, gy = grid_centers[i]

        # Adaptive clump-aware sigma: tightens smoothly when heroes overlap so twin peaks stay separate
        sigma = max(0.80, min(1.22, (sz / STRIDE) * 0.195))
        if d_nn < 26.0:
            sigma = min(sigma, max(0.58, (d_nn / STRIDE) * 0.25))

        g = np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma * sigma))
        hm[0] = np.maximum(hm[0], g)
        hm[0, gy, gx] = 1.0

        # Boost positive focal & offset regression weight on hard occluded / clumped heroes
        is_hard_hero = occ or (d_nn < 22.0)
        pw = 1.85 if occ else (1.45 if d_nn < 22.0 else 1.0)
        pos_weight[0, gy, gx] = max(pos_weight[0, gy, gx], pw)
        reg_boost = 1.50 if is_hard_hero else 1.0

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
                    reg_mask[0, ny, nx] = (1.0 if (dx == 0 and dy == 0) else 0.25) * reg_boost

    # 1. Twin-peak valley carving between every pair of clumped heroes (6px..26px apart)
    if valley_weight > 1.0 and n >= 2:
        for i in range(n):
            x1, y1 = coords[i][0] / STRIDE, coords[i][1] / STRIDE
            for j in range(i + 1, n):
                dist_px = math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1])
                if not (6.0 <= dist_px <= 26.0):
                    continue
                x2, y2 = coords[j][0] / STRIDE, coords[j][1] / STRIDE
                vx, vy = x2 - x1, y2 - y1
                seg_len2 = max(1e-6, vx * vx + vy * vy)
                seg_len = math.sqrt(seg_len2)
                bx0 = max(0, int(math.floor(min(x1, x2))) - 1)
                bx1 = min(HEATMAP_SIZE - 1, int(math.ceil(max(x1, x2))) + 1)
                by0 = max(0, int(math.floor(min(y1, y2))) - 1)
                by1 = min(HEATMAP_SIZE - 1, int(math.ceil(max(y1, y2))) + 1)
                for cy_g in range(by0, by1 + 1):
                    for cx_g in range(bx0, bx1 + 1):
                        if (cx_g, cy_g) in exact_centers_set:
                            continue
                        t = ((cx_g - x1) * vx + (cy_g - y1) * vy) / seg_len2
                        if 0.22 <= t <= 0.78:
                            proj_x = x1 + t * vx
                            proj_y = y1 + t * vy
                            perp = math.hypot(cx_g - proj_x, cy_g - proj_y)
                            if perp <= 0.95 and seg_len >= 1.5:
                                # Carve valley so 3x3 NMS keeps BOTH peaks distinct
                                hm[0, cy_g, cx_g] = min(hm[0, cy_g, cx_g], 0.12)
                                neg_weight[0, cy_g, cx_g] = max(neg_weight[0, cy_g, cx_g], valley_weight)

    # 2. Hero arrow-tip / outer-ring halo suppression (2.05..4.3 cells around hero, away from other heroes)
    if halo_weight > 1.0 and n >= 1:
        min_d2_all = np.full((HEATMAP_SIZE, HEATMAP_SIZE), 1e9, dtype=np.float32)
        for gx, gy in grid_centers:
            d2 = (xs - gx) ** 2 + (ys - gy) ** 2
            np.minimum(min_d2_all, d2, out=min_d2_all)
        halo_ring = (min_d2_all >= 2.05 * 2.05) & (min_d2_all <= 4.3 * 4.3)
        neg_weight[0] = np.where(halo_ring, np.maximum(neg_weight[0], halo_weight), neg_weight[0])

    # 3. Hard-negative clutter & 7.42a static landmark suppression (strictly >= 2.2 cells from all heroes)
    if clutter_weight > 1.0 and clutter_pts:
        for hx, hy in clutter_pts:
            if any(math.hypot(hx - ax, hy - ay) < 9.5 for ax, ay in coords):
                continue
            cgx = int(np.clip(math.floor(hx / STRIDE), 0, HEATMAP_SIZE - 1))
            cgy = int(np.clip(math.floor(hy / STRIDE), 0, HEATMAP_SIZE - 1))
            for dy in (-1, 0, 1):
                ny = cgy + dy
                if ny < 0 or ny >= HEATMAP_SIZE:
                    continue
                for dx in (-1, 0, 1):
                    nx = cgx + dx
                    if nx < 0 or nx >= HEATMAP_SIZE:
                        continue
                    if (nx, ny) in exact_centers_set or hm[0, ny, nx] >= 0.25:
                        continue
                    neg_weight[0, ny, nx] = max(neg_weight[0, ny, nx], clutter_weight)

    return hm, reg, reg_mask, pos_weight, neg_weight


def hardneg_clump_detector_loss(
    out: torch.Tensor,
    gt_hm: torch.Tensor,
    gt_reg: torch.Tensor,
    gt_mask: torch.Tensor,
    pos_weight: torch.Tensor,
    neg_weight: torch.Tensor,
    *,
    hardneg_weight: float = 0.50,
    ohem_topk: int = 64,
    margin_thresh: float = 0.020,
    pos_alpha: float = 1.25,
    pos_bce_weight: float = 0.0,
    off_weight: float = 3.0,
    scale_weight: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """D2 Smooth C1 Hard-Negative OHEM Focal + Twin-Peak Valley + Sharp Offset Detector Loss."""
    hm_logits = out[:, 0:1]
    pred = torch.sigmoid(hm_logits).clamp(1e-6, 1.0 - 1e-6)
    off_pred = torch.sigmoid(out[:, 1:3]) * 3.0 - 1.0
    scale_pred = torch.sigmoid(out[:, 3:4])

    pos_mask = gt_hm.eq(1.0).float()
    neg_mask = gt_hm.lt(1.0).float()
    num_pos = pos_mask.sum().clamp(min=1.0)

    # 1. Penalty-reduced CenterNet focal loss (+ optional positive-confidence BCE calibration)
    neg_reduce = torch.pow(1.0 - gt_hm, 4.0)
    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_mask * pos_weight * pos_alpha
    pos_conf_bce = pos_bce_weight * F.softplus(-hm_logits) * pos_mask * pos_weight if pos_bce_weight > 0.0 else 0.0
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_reduce * neg_mask * neg_weight
    loss_focal = (pos_loss.sum() + (pos_conf_bce.sum() if pos_bce_weight > 0.0 else 0.0) + neg_loss.sum()) / num_pos

    # 2. Smooth C1 Hard-Negative OHEM + low-threshold margin suppression on strict non-target cells (gt_hm < 0.20).
    #    Smooth (-log(1-p) * p) + (-log(1-p) * relu(p - m)) avoids any step discontinuity around hero shoulders
    #    while pushing static landmarks, wards/couriers, spell glows, and clump valleys well below det_thresh=0.045.
    strict_neg = gt_hm.lt(0.20).float()
    neg_bce = F.softplus(hm_logits)
    hn_map = neg_bce * pred * neg_weight * strict_neg
    bsz = hn_map.shape[0]
    hn_flat = hn_map.reshape(bsz, -1)
    k = min(ohem_topk, hn_flat.shape[1])
    topk_vals, _ = torch.topk(hn_flat, k=k, dim=1)
    loss_ohem = topk_vals.sum() / num_pos

    excess = (pred - margin_thresh).clamp(min=0.0)
    loss_margin = (neg_bce * excess * neg_weight * strict_neg).sum() / num_pos
    loss_hn = hardneg_weight * (loss_ohem + 0.75 * loss_margin)

    # 3. Sharp sub-pixel offset + scale L1 loss
    denom = gt_mask.sum().clamp(min=1.0)
    loss_off = (F.l1_loss(off_pred, gt_reg[:, 0:2], reduction="none") * gt_mask).sum() / (denom * 2.0)
    loss_scale = (F.l1_loss(scale_pred, gt_reg[:, 2:3], reduction="none") * gt_mask).sum() / denom

    total = loss_focal + loss_hn + off_weight * loss_off + scale_weight * loss_scale
    return total, {
        "focal": float(loss_focal.item()),
        "hn": float(loss_hn.item()),
        "off": float(loss_off.item()),
        "scale": float(loss_scale.item()),
    }


def build_hero_masked_train_backgrounds(
    train_records: List[Dict[str, Any]],
    fallback_bgs: List[Tuple[np.ndarray, np.ndarray]],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Builds smear-free 7.42a real backgrounds strictly from manifest_train frames by masking GT heroes."""
    if len(train_records) < 4:
        return []

    normal_frames: List[np.ndarray] = []
    normal_masks: List[np.ndarray] = []
    static_bd = train_records[0]["backdrop"]
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]

    for rec in train_records:
        fr = rec["frame"]
        # Separate standard Radiant-green / Dire-red frames from spectator team-flipped frames (e.g. t002)
        bl = fr[185:235, 25:75]
        if float((bl[..., 1] - bl[..., 0]).mean()) < 0.0:
            continue
        valid = np.ones((IMG_SIZE, IMG_SIZE), dtype=bool)
        for ann in rec["annotations"]:
            cx, cy = float(ann["cx"]), float(ann["cy"])
            r = max(15.0, float(ann.get("icon_px", 22.0)) * 0.80)
            valid &= ((xx - cx) ** 2 + (yy - cy) ** 2) > (r * r)
        normal_frames.append(fr)
        normal_masks.append(valid)

    if len(normal_frames) < 4:
        return []

    stack = np.stack(normal_frames, axis=0)  # [N, H, W, 3]
    masks = np.stack(normal_masks, axis=0)   # [N, H, W]
    fallback_arr = fallback_bgs[0][0] if fallback_bgs else static_bd
    any_valid = masks.any(axis=0)
    # Replace all-masked pixels with fallback before nanmedian to avoid All-NaN RuntimeWarning
    safe_masks = np.where(any_valid[None, :, :], masks, True)
    safe_stack = np.where(any_valid[None, :, :, None], stack, fallback_arr[None, :, :, :])
    masked = np.where(safe_masks[..., None], safe_stack, np.nan)
    clean_bg = np.nanmedian(masked, axis=0).astype(np.float32)

    out = [(clean_bg, static_bd)]

    # Also create a team-color-swapped variant (simulating spectator team-flip frames like t002)
    swapped = clean_bg.copy()
    r_ch, g_ch, b_ch = swapped[..., 0], swapped[..., 1], swapped[..., 2]
    is_green_bldg = (g_ch > 135.0) & ((g_ch - r_ch) > 55.0) & ((g_ch - b_ch) > 45.0)
    is_red_bldg = (r_ch > 135.0) & ((r_ch - g_ch) > 55.0) & ((r_ch - b_ch) > 45.0)
    swapped_r = np.where(is_green_bldg, g_ch * 0.96, np.where(is_red_bldg, g_ch * 0.90, r_ch))
    swapped_g = np.where(is_green_bldg, r_ch * 0.90, np.where(is_red_bldg, r_ch * 0.96, g_ch))
    swapped[..., 0] = np.clip(swapped_r, 0.0, 255.0)
    swapped[..., 1] = np.clip(swapped_g, 0.0, 255.0)
    out.append((swapped, static_bd))
    return out


def synthesize_on_real_background(
    bank: VpkAssetBank,
    real_bg_rgb: np.ndarray,
    static_backdrop_rgb: np.ndarray,
    static_info: Dict[str, Any],
    rng: random.Random,
    *,
    valley_weight: float = 3.0,
    halo_weight: float = 1.75,
    clutter_weight: float = 2.4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pastes random training heroes onto a real 7.42a minimap background with targeted D1
    hard-negative clutter (spells, TP rings, wards, custom couriers, dense creep clashes)
    and multi-hero teamfight semi-occlusion clumps."""
    gain = rng.uniform(0.90, 1.10)
    tint = np.array([rng.uniform(0.96, 1.04), rng.uniform(0.96, 1.04), rng.uniform(0.96, 1.04)], dtype=np.float32)
    tx_bg = rng.randint(-4, 4)
    ty_bg = rng.randint(-4, 4)
    shifted_real_bg = _shift_rgb_clamped(real_bg_rgb, tx_bg, ty_bg)
    bg_img = Image.fromarray(
        np.clip(shifted_real_bg * gain * tint, 0.0, 255.0).astype(np.uint8), mode="RGB"
    ).convert("RGBA")
    draw = ImageDraw.Draw(bg_img, "RGBA")

    n_heroes = rng.randint(2, 10)
    chosen = rng.sample(bank.train_hero_ids, k=min(n_heroes, len(bank.train_hero_ids)))
    # 78% standard 4K 100-120% minimap icon scale (18.5-24.5px), 22% compact scale (15.5-18.5px)
    base_icon_px = rng.uniform(18.5, 24.5) if rng.random() < 0.78 else rng.uniform(15.5, 18.5)

    # Heavy teamfight clump emphasis (78% of scenes have 1-2 clumps of 2-5 heroes!)
    do_clump = rng.random() < 0.78 and len(chosen) >= 2
    clump_anchors: List[Tuple[float, float]] = []
    if do_clump:
        n_clumps = 1 if len(chosen) <= 5 else rng.randint(1, 2)
        for _ in range(n_clumps):
            if static_info["lane_pts"] and rng.random() < 0.55:
                lx, ly = rng.choice(static_info["lane_pts"])
                ax = float(np.clip(lx + rng.uniform(-14.0, 14.0), 26.0, IMG_SIZE - 26.0))
                ay = float(np.clip(ly + rng.uniform(-14.0, 14.0), 26.0, IMG_SIZE - 26.0))
            else:
                ax = rng.uniform(28.0, IMG_SIZE - 28.0)
                ay = rng.uniform(28.0, IMG_SIZE - 28.0)
            clump_anchors.append((ax, ay))
    clump_n = rng.randint(2, min(5, len(chosen))) if do_clump else 0

    # Place hero coordinates first so we can draw pre-hero clutter (creeps/wards) cleanly
    placed_meta: List[Dict[str, Any]] = []
    for idx, hid in enumerate(chosen):
        icon_px = float(np.clip(base_icon_px * rng.uniform(0.92, 1.08), 15.5, 29.0))
        cx, cy = 128.0, 128.0
        placed_ok = False
        for _ in range(35):
            if do_clump and idx < clump_n and clump_anchors:
                anchor = clump_anchors[idx % len(clump_anchors)]
                if idx < len(clump_anchors):
                    cand_x, cand_y = anchor
                else:
                    ang = rng.uniform(0.0, 2.0 * math.pi)
                    # Mix tight semi-occluding pairs (0.44..0.78x) and near-clump pairs (0.78..1.12x)
                    if rng.random() < 0.62:
                        dist = icon_px * rng.uniform(0.44, 0.78)
                    else:
                        dist = icon_px * rng.uniform(0.78, 1.12)
                    cand_x = float(np.clip(anchor[0] + math.cos(ang) * dist, 16.0, IMG_SIZE - 16.0))
                    cand_y = float(np.clip(anchor[1] + math.sin(ang) * dist, 16.0, IMG_SIZE - 16.0))
            else:
                cand_x = rng.uniform(16.0, IMG_SIZE - 16.0)
                cand_y = rng.uniform(16.0, IMG_SIZE - 16.0)
            if all(math.hypot(cand_x - a["cx"], cand_y - a["cy"]) >= 7.2 for a in placed_meta):
                cx, cy = cand_x, cand_y
                placed_ok = True
                break
        if not placed_ok:
            continue
        placed_meta.append({"hero_id": hid, "cx": cx, "cy": cy, "icon_px": icon_px, "occluded": False})

    # Pre-hero hard-negative clutter (wards, custom couriers, runes, standalone spells, creep clashes)
    hero_pts = [(a["cx"], a["cy"]) for a in placed_meta]
    clutter_pts = _draw_hard_negative_clutter(
        draw,
        static_info,
        avoid_pts=hero_pts,
        rng=rng,
        min_avoid_dist=18.0,
        n_spells=(1, 3),
        n_wards_couriers=(2, 6),
        n_creep_clashes=(2, 5),
    )

    # Include shifted real static 7.42a landmarks (Roshan, Twin Gates, Lotus, Base buildings, Towers, Camps)
    for lx, ly in static_info["landmarks"]:
        sx, sy = lx + tx_bg, ly + ty_bg
        if 4.0 <= sx <= IMG_SIZE - 4.0 and 4.0 <= sy <= IMG_SIZE - 4.0:
            clutter_pts.append((sx, sy))

    # Draw heroes (later heroes naturally semi-occlude earlier heroes in clumps!)
    anns: List[Dict[str, Any]] = []
    for idx, meta in enumerate(placed_meta):
        hid = meta["hero_id"]
        cx, cy, icon_px = meta["cx"], meta["cy"], meta["icon_px"]
        if rng.random() < 0.08:
            icon_rgba = make_procedural_icon(rng, 32)
        else:
            icon_rgba = rng.choice(bank.icons_by_hero[hid]).rgba

        # Optional dense lane creeps right behind/under a lane hero (simulating creep overlap!)
        if rng.random() < 0.28:
            _draw_dense_creep_clash(draw, cx + rng.uniform(-6.0, 6.0), cy + rng.uniform(-6.0, 6.0), rng, mixed_teams=True)

        is_rad = idx < (len(placed_meta) + 1) // 2
        if rng.random() < 0.72:
            col = TEAM_GREEN if is_rad else TEAM_RED
        else:
            col = rng.choice(RAD_PLAYER_COLORS if is_rad else DIRE_PLAYER_COLORS)
        if rng.random() < 0.84:
            _draw_arrow_and_ring(draw, cx, cy, icon_px, col, rng, draw_arrow=(rng.random() < 0.88))

        alpha_mult = rng.uniform(0.36, 0.78) if rng.random() < 0.24 else 1.0
        _paste_rgba(bg_img, icon_rgba, cx, cy, icon_px, rng, alpha_mult=alpha_mult)

        # Mark occluded if covered by a subsequent tight neighbor or semi-transparent
        covered_by_later = any(
            math.hypot(cx - placed_meta[j]["cx"], cy - placed_meta[j]["cy"]) < icon_px * 0.85
            for j in range(idx + 1, len(placed_meta))
        )
        meta["occluded"] = bool(covered_by_later or alpha_mult < 0.75)
        anns.append(meta)

    # Post-hero realistic occluders: glowing spell/TP ring on 1-2 heroes + white camera box
    if anns and rng.random() < 0.42:
        for tgt in rng.sample(anns, k=min(len(anns), rng.randint(1, 2))):
            _draw_spell_or_tp_effect(
                draw,
                tgt["cx"] + rng.uniform(-3.0, 3.0),
                tgt["cy"] + rng.uniform(-3.0, 3.0),
                rng,
                over_hero=True,
            )
            tgt["occluded"] = True

    if rng.random() < 0.82:
        cw = rng.uniform(30, 54)
        ch = cw * rng.uniform(0.55, 0.68)
        if anns and rng.random() < 0.40:
            tgt = rng.choice(anns)
            bx0 = max(2.0, min(IMG_SIZE - cw - 2.0, tgt["cx"] - rng.uniform(0.15, 0.85) * cw))
            by0 = max(2.0, min(IMG_SIZE - ch - 2.0, tgt["cy"] - (0.0 if rng.random() < 0.5 else ch) + rng.uniform(-3.0, 3.0)))
        else:
            bx0 = rng.uniform(2.0, IMG_SIZE - cw - 2.0)
            by0 = rng.uniform(2.0, IMG_SIZE - ch - 2.0)
        wval = rng.randint(215, 255)
        draw.rectangle(
            (bx0, by0, bx0 + cw, by0 + ch),
            outline=(wval, wval, wval, rng.randint(190, 255)),
            width=rng.choice([1, 1, 2]),
        )

    # Match 4K capture resampling blur (488 -> 288 -> 256) on 40% of real-bg scenes
    rgb_img = bg_img.convert("RGB")
    if rng.random() < 0.40:
        cap_sz = rng.choice([244, 288, 320])
        rgb_img = rgb_img.resize((cap_sz, cap_sz), Image.Resampling.BILINEAR).resize(
            (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
        )
    if rng.random() < 0.18:
        rgb_img = rgb_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.55)))

    fr = np.asarray(rgb_img, dtype=np.float32)
    dx = tx_bg + rng.randint(-4, 4)
    dy = ty_bg + rng.randint(-4, 4)
    bd = _shift_rgb_clamped(static_backdrop_rgb, dx, dy)
    if rng.random() < 0.14:
        res = np.full_like(fr, 128.0)
    else:
        res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0)
    x = np.concatenate([fr, res], axis=2).astype(np.float32) / 255.0
    hm, reg, mask, pw, nw = build_centernet_targets(
        anns,
        clutter_pts=clutter_pts,
        valley_weight=valley_weight,
        halo_weight=halo_weight,
        clutter_weight=clutter_weight,
    )
    return np.transpose(x, (2, 0, 1)), hm, reg, mask, pw, nw


class MixedRealSynthDetectorDataset(Dataset):
    def __init__(
        self,
        bank: VpkAssetBank,
        real_records: List[Dict[str, Any]],
        real_backgrounds: List[Tuple[np.ndarray, np.ndarray]],
        static_info: Dict[str, Any],
        length: int,
        real_prob: float = 0.22,
        real_bg_paste_prob: float = 0.40,
        valley_weight: float = 3.0,
        halo_weight: float = 1.75,
        clutter_weight: float = 2.4,
        seed: int = 742,
    ) -> None:
        self.bank = bank
        self.real_records = real_records
        self.real_backgrounds = real_backgrounds
        self.static_info = static_info
        self.length = length
        self.real_prob = real_prob
        self.real_bg_paste_prob = real_bg_paste_prob
        self.valley_weight = valley_weight
        self.halo_weight = halo_weight
        self.clutter_weight = clutter_weight
        self.seed = seed
        self.epoch = 0
        self._seen_counts: Dict[int, int] = {}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        # Worker-safe epoch counter so Windows persistent_workers always generates fresh scenes every epoch
        seen = self._seen_counts.get(idx, 0) + 1
        self._seen_counts[idx] = seen
        eff_epoch = max(self.epoch, seen)
        rng = random.Random(self.seed + eff_epoch * 999_983 + idx * 7919)
        roll = rng.random()

        # Branch 1: Verified real 7.42a train frames + joint sub-pixel shift + safe hard-negative clutter
        if self.real_records and roll < self.real_prob:
            rec = rng.choice(self.real_records)
            tx = rng.randint(-6, 6)
            ty = rng.randint(-6, 6)
            fr = _shift_rgb_clamped(rec["frame"], tx, ty).copy()
            bd = _shift_rgb_clamped(rec["backdrop"], tx + rng.randint(-4, 4), ty + rng.randint(-4, 4)).copy()

            anns: List[Dict[str, Any]] = []
            for a in rec["annotations"]:
                nx = float(a["cx"]) + tx
                ny = float(a["cy"]) + ty
                if 8.0 <= nx <= IMG_SIZE - 8.0 and 8.0 <= ny <= IMG_SIZE - 8.0:
                    anns.append({**a, "cx": nx, "cy": ny})

            clutter_pts: List[Tuple[float, float]] = []
            for lx, ly in self.static_info["landmarks"]:
                sx, sy = lx + tx, ly + ty
                if 4.0 <= sx <= IMG_SIZE - 4.0 and 4.0 <= sy <= IMG_SIZE - 4.0:
                    clutter_pts.append((sx, sy))

            # Stamp extra hard-negative clutter strictly >= 24px away from GT heroes on 45% of real frames
            if rng.random() < 0.45:
                fr_img = Image.fromarray(np.clip(fr, 0.0, 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
                draw = ImageDraw.Draw(fr_img, "RGBA")
                extra = _draw_hard_negative_clutter(
                    draw,
                    self.static_info,
                    avoid_pts=[(a["cx"], a["cy"]) for a in anns],
                    rng=rng,
                    min_avoid_dist=24.0,
                    n_spells=(1, 2),
                    n_wards_couriers=(1, 4),
                    n_creep_clashes=(0, 2),
                )
                clutter_pts.extend(extra)
                # 20% chance: subtle translucent spell/TP glow over 1 real hero to harden spell-overlap recall
                if anns and rng.random() < 0.20:
                    tgt = rng.choice(anns)
                    _draw_spell_or_tp_effect(draw, tgt["cx"], tgt["cy"], rng, over_hero=True)
                fr = np.asarray(fr_img.convert("RGB"), dtype=np.float32)

            gain = rng.uniform(0.90, 1.10)
            tint = np.array([rng.uniform(0.96, 1.04), rng.uniform(0.96, 1.04), rng.uniform(0.96, 1.04)], dtype=np.float32)
            fr = np.clip(fr * gain * tint, 0.0, 255.0)
            if rng.random() < 0.12:
                res = np.full_like(fr, 128.0)
            else:
                res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0)
            x = np.concatenate([fr, res], axis=2).astype(np.float32) / 255.0
            hm, reg, mask, pw, nw = build_centernet_targets(
                anns,
                clutter_pts=clutter_pts,
                valley_weight=self.valley_weight,
                halo_weight=self.halo_weight,
                clutter_weight=self.clutter_weight,
            )
            return (
                torch.from_numpy(np.transpose(x, (2, 0, 1))),
                torch.from_numpy(hm),
                torch.from_numpy(reg),
                torch.from_numpy(mask),
                torch.from_numpy(pw),
                torch.from_numpy(nw),
            )

        # Branch 2: Copy-paste all training heroes onto clean real 7.42a backgrounds + D1 hard negatives
        if self.real_backgrounds and roll < (self.real_prob + self.real_bg_paste_prob):
            real_bg, static_bd = rng.choice(self.real_backgrounds)
            x, hm, reg, mask, pw, nw = synthesize_on_real_background(
                self.bank,
                real_bg,
                static_bd,
                self.static_info,
                rng,
                valley_weight=self.valley_weight,
                halo_weight=self.halo_weight,
                clutter_weight=self.clutter_weight,
            )
            return (
                torch.from_numpy(x),
                torch.from_numpy(hm),
                torch.from_numpy(reg),
                torch.from_numpy(mask),
                torch.from_numpy(pw),
                torch.from_numpy(nw),
            )

        # Branch 3: Fresh synthetic 7.42a VPK scene + extra base buildings & D1 hard-negative clutter
        frame_u8, bd_u8, _, _, _, placed = synthesize_minimap_scene(
            self.bank, self.bank.train_hero_ids, rng, allow_procedural_prob=0.12
        )
        anns = [
            {"hero_id": p.hero_id, "cx": p.cx, "cy": p.cy, "icon_px": p.icon_px, "occluded": False}
            for p in placed
        ]
        clutter_pts = list(self.static_info["landmarks"])
        if rng.random() < 0.70:
            old_frame = frame_u8
            fr_img = Image.fromarray(old_frame, mode="RGB").convert("RGBA")
            draw = ImageDraw.Draw(fr_img, "RGBA")
            clutter_pts.extend(_draw_base_buildings_synth(draw, self.static_info, rng))
            clutter_pts.extend(
                _draw_hard_negative_clutter(
                    draw,
                    self.static_info,
                    avoid_pts=[(a["cx"], a["cy"]) for a in anns],
                    rng=rng,
                    min_avoid_dist=20.0,
                    n_spells=(1, 3),
                    n_wards_couriers=(1, 4),
                    n_creep_clashes=(1, 3),
                )
            )
            frame_u8 = np.asarray(fr_img.convert("RGB"), dtype=np.uint8)
            # Keep signed residual channels physically exact when backdrop is present (not neutral 128)
            if not (bd_u8.min() == 128 and bd_u8.max() == 128):
                delta = 0.5 * (frame_u8.astype(np.float32) - old_frame.astype(np.float32))
                bd_u8 = np.clip(bd_u8.astype(np.float32) + delta, 0.0, 255.0).astype(np.uint8)

        x = np.concatenate([frame_u8, bd_u8], axis=2).astype(np.float32) / 255.0
        hm, reg, mask, pw, nw = build_centernet_targets(
            anns,
            clutter_pts=clutter_pts,
            valley_weight=self.valley_weight,
            halo_weight=self.halo_weight,
            clutter_weight=self.clutter_weight,
        )
        return (
            torch.from_numpy(np.transpose(x, (2, 0, 1))),
            torch.from_numpy(hm),
            torch.from_numpy(reg),
            torch.from_numpy(mask),
            torch.from_numpy(pw),
            torch.from_numpy(nw),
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
    real_records: List[Dict[str, Any]],
    device: torch.device,
    det_thresh: float = 0.045,
    cos_thresh: float = 0.47,
    joint_thresh: float = 0.48,
) -> Dict[str, float]:
    """Exact mirror of `benchmark_real.py::eval` (max_peaks=20, 0.35/0.65 joint score) plus clump/occluded slices."""
    det.eval()
    enc.eval()
    emb_by_hero: Dict[int, np.ndarray] = {}
    for hid, assets in bank.icons_by_hero.items():
        tb = torch.from_numpy(np.stack([np.transpose(a.template_rgb, (2, 0, 1)) for a in assets], axis=0)).to(device)
        emb_by_hero[hid] = enc(tb).cpu().numpy()

    def empty_acc() -> Dict[str, Any]:
        return {"det_tp": 0, "det_fp": 0, "det_fn": 0, "id_tp": 0, "id_fp": 0, "id_fn": 0, "det_errs": []}

    tot = empty_acc()
    clump = empty_acc()
    occ = empty_acc()

    for rec in real_records:
        fr = rec["frame"]
        bd = rec["backdrop"]
        anns = rec["annotations"]
        tags = set(rec.get("tags", []))
        roster = rec.get("roster") or list(dict.fromkeys(int(a["hero_id"]) for a in anns))
        res = np.clip(127.5 + 0.5 * (fr - bd), 0.0, 255.0)
        x = np.concatenate([fr, res], axis=2).astype(np.float32) / 255.0
        out = det(torch.from_numpy(np.transpose(x, (2, 0, 1))[None]).to(device))[0].cpu().numpy()
        peaks = decode_detector_output(out, score_thresh=det_thresh, max_peaks=20, min_dist_px=5.8)

        used = set()
        f_det_tp = f_det_fp = 0
        f_det_errs: List[float] = []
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
                f_det_tp += 1
                f_det_errs.append(bd_px)
            else:
                f_det_fp += 1
        f_det_fn = len(anns) - len(used)

        f_id_tp = f_id_fp = f_id_fn = 0
        if not peaks or not roster:
            f_id_fn = len(anns)
        else:
            crops = [
                np.transpose(extract_minimap_crop_rgb(fr, cx, cy, sz), (2, 0, 1))
                for cx, cy, sz, _ in peaks
            ]
            q_embs = enc(torch.from_numpy(np.stack(crops, axis=0)).to(device)).cpu().numpy()
            sim_mat = np.full((len(peaks), len(roster)), -1.0, dtype=np.float32)
            score_mat = np.full((len(peaks), len(roster)), -1.0, dtype=np.float32)
            for pi in range(len(peaks)):
                ds = peaks[pi][3]
                for ri, hid in enumerate(roster):
                    if hid in emb_by_hero:
                        c = float(np.max(emb_by_hero[hid] @ q_embs[pi]))
                        sim_mat[pi, ri] = c
                        score_mat[pi, ri] = 0.35 * ds + 0.65 * c
            rows, cols = linear_sum_assignment(-score_mat)
            preds = {}
            for r, c in zip(rows.tolist(), cols.tolist()):
                if sim_mat[r, c] >= cos_thresh and score_mat[r, c] >= joint_thresh:
                    preds[roster[c]] = (peaks[r][0], peaks[r][1])
            gt_map = {int(g["hero_id"]): (float(g["cx"]), float(g["cy"])) for g in anns}
            for hid, (gx, gy) in gt_map.items():
                if hid in preds and math.hypot(preds[hid][0] - gx, preds[hid][1] - gy) <= 7.0:
                    f_id_tp += 1
                elif hid in preds:
                    f_id_fp += 1
                    f_id_fn += 1
                else:
                    f_id_fn += 1
            for hid in preds:
                if hid not in gt_map:
                    f_id_fp += 1

        for bucket, active in ((tot, True), (clump, "clump" in tags), (occ, "occluded" in tags)):
            if not active:
                continue
            bucket["det_tp"] += f_det_tp
            bucket["det_fp"] += f_det_fp
            bucket["det_fn"] += f_det_fn
            bucket["id_tp"] += f_id_tp
            bucket["id_fp"] += f_id_fp
            bucket["id_fn"] += f_id_fn
            bucket["det_errs"].extend(f_det_errs)

    def calc_prf(b: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
        dp = b["det_tp"] / max(1, b["det_tp"] + b["det_fp"])
        dr = b["det_tp"] / max(1, b["det_tp"] + b["det_fn"])
        df1 = 2 * dp * dr / max(1e-8, dp + dr)
        ip = b["id_tp"] / max(1, b["id_tp"] + b["id_fp"])
        ir = b["id_tp"] / max(1, b["id_tp"] + b["id_fn"])
        if1 = 2 * ip * ir / max(1e-8, ip + ir)
        return dp, dr, df1, ip, ir, if1

    dp, dr, df1, ip, ir, if1 = calc_prf(tot)
    _, _, _, _, _, clump_f1 = calc_prf(clump)
    _, _, _, _, _, occ_f1 = calc_prf(occ)
    return {
        "det_p": dp,
        "det_r": dr,
        "det_f1": df1,
        "det_err": float(np.mean(tot["det_errs"])) if tot["det_errs"] else 0.0,
        "e2e_p": ip,
        "e2e_r": ir,
        "e2e_f1": if1,
        "clump_f1": clump_f1,
        "occ_f1": occ_f1,
    }


def load_real_records(manifest_path: Path, verified_only: bool) -> List[Dict[str, Any]]:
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

    records: List[Dict[str, Any]] = []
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
                "image": entry["image"],
                "frame": np.asarray(im, dtype=np.float32),
                "backdrop": bg_min_arr if entry.get("simple_bg", True) else bg_std_arr,
                "annotations": entry.get("annotations", []),
                "roster": roster,
                "tags": entry.get("tags", []),
            }
        )
    return records


def finetune_siamese_on_real(
    encoder: SiameseIconEncoder,
    bank: VpkAssetBank,
    real_records: List[Dict[str, Any]],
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
    ap.add_argument("--init-dir", type=Path, default=Path("tools/minimap_ml/runs/v4_det_only"))
    ap.add_argument("--out-dir", type=Path, default=Path("tools/minimap_ml/runs/v5_hardneg_det_only"))
    ap.add_argument("--export-dir", type=Path, default=None, help="Optional dir (e.g. assets/models) for ONNX export")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--scenes-per-epoch", type=int, default=1024)
    ap.add_argument("--real-prob", type=float, default=0.22)
    ap.add_argument("--real-bg-paste-prob", type=float, default=0.40)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--hardneg-weight", type=float, default=0.50, help="D2 hard-negative OHEM + margin loss weight")
    ap.add_argument("--ohem-topk", type=int, default=64, help="Top-K hardest strict-negative cells per image")
    ap.add_argument("--margin-thresh", type=float, default=0.020, help="Low-threshold margin floor for strict negatives")
    ap.add_argument("--pos-alpha", type=float, default=1.25, help="Positive focal boost factor protecting occluded recall")
    ap.add_argument("--pos-bce-weight", type=float, default=0.0, help="Optional positive-confidence BCE calibrator weight")
    ap.add_argument("--valley-weight", type=float, default=3.0, help="D2 twin-peak valley carving weight for clumped pairs")
    ap.add_argument("--halo-weight", type=float, default=1.75, help="Negative weight on hero arrow-tip / ring halo")
    ap.add_argument("--clutter-weight", type=float, default=2.4, help="Negative weight on synthetic clutter & 7.42a landmarks")
    ap.add_argument("--off-weight", type=float, default=3.0, help="Sub-pixel offset regression loss weight")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    ap.add_argument("--seed", type=int, default=742)
    ap.add_argument("--det-only", action="store_true", help="Freeze zero-shot Siamese encoder and fine-tune detector only")
    ap.add_argument("--verified-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = VpkAssetBank(heldout_count=16, seed=42)
    static_info = _extract_static_742a_landmarks(bank)

    records = load_real_records(args.manifest, verified_only=args.verified_only)
    if not records:
        raise SystemExit("No real frames loaded from manifest; verify paths and --verified-only flag.")
    val_records = load_real_records(args.val_manifest, verified_only=args.verified_only) if args.val_manifest else []

    # Combine supplied clean backgrounds with smear-free hero-masked train-only backgrounds (zero val leakage!)
    real_bgs = load_real_backgrounds(args.real_bg_dir, simple_bg=True)
    masked_train_bgs = build_hero_masked_train_backgrounds(records, real_bgs)
    # Weight smear-free hero-masked train-only backgrounds slightly higher (2x) while retaining regime_a/b diversity
    combined_bgs = real_bgs + masked_train_bgs + masked_train_bgs[:1]

    print(
        f"Loaded {len(records)} train real frames, {len(val_records)} unseen val real frames, "
        f"{len(real_bgs)} clean dir bgs + {len(masked_train_bgs)} hero-masked train bgs on {device}",
        flush=True,
    )

    det = MinimapDetectorNet().to(device)
    det.load_state_dict(torch.load(args.init_dir / "minimap_detector.pt", map_location=device, weights_only=True))
    enc = SiameseIconEncoder(emb_dim=64).to(device)
    enc.load_state_dict(torch.load(args.init_dir / "icon_encoder.pt", map_location=device, weights_only=True))
    if args.det_only:
        for p in enc.parameters():
            p.requires_grad_(False)
        enc.eval()

    val_unseen = build_val_scenes(bank, bank.heldout_hero_ids, n_scenes=80, seed=555)
    before_syn_det = evaluate_detector(det, val_unseen, device, score_thresh=0.045)
    before_syn = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.045, cos_thresh=0.47)
    print(
        f"Before FT | Unseen-Synth(@0.045) Det P={before_syn_det['precision']*100:.1f}% R={before_syn_det['recall']*100:.1f}% "
        f"E2E F1={before_syn['e2e_f1']*100:.1f}%",
        end="",
        flush=True,
    )
    if val_records:
        before_real = evaluate_real_records(det, enc, bank, val_records, device)
        print(
            f" | Unseen-Real Det P={before_real['det_p']*100:.1f}% R={before_real['det_r']*100:.1f}% err={before_real['det_err']:.2f} "
            f"E2E F1={before_real['e2e_f1']*100:.1f}% (clump={before_real['clump_f1']*100:.1f}% occ={before_real['occ_f1']*100:.1f}%)",
            flush=True,
        )
    else:
        print(flush=True)

    ds = MixedRealSynthDetectorDataset(
        bank,
        records,
        combined_bgs,
        static_info,
        length=args.scenes_per_epoch,
        real_prob=args.real_prob,
        real_bg_paste_prob=args.real_bg_paste_prob,
        valley_weight=args.valley_weight,
        halo_weight=args.halo_weight,
        clutter_weight=args.clutter_weight,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=32,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )
    opt = torch.optim.AdamW(det.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.08)

    best_score = -1.0
    best_det_state = {k: v.detach().cpu().clone() for k, v in det.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        det.train()
        loss_sum = hn_sum = off_sum = 0.0
        for x, hm, reg, mask, pw, nw in loader:
            x = x.to(device, non_blocking=True)
            hm = hm.to(device, non_blocking=True)
            reg = reg.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            pw = pw.to(device, non_blocking=True)
            nw = nw.to(device, non_blocking=True)
            loss, parts = hardneg_clump_detector_loss(
                det(x),
                hm,
                reg,
                mask,
                pw,
                nw,
                hardneg_weight=args.hardneg_weight,
                ohem_topk=args.ohem_topk,
                margin_thresh=args.margin_thresh,
                pos_alpha=args.pos_alpha,
                pos_bce_weight=args.pos_bce_weight,
                off_weight=args.off_weight,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(det.parameters(), max_norm=5.0)
            opt.step()
            loss_sum += float(loss.item())
            hn_sum += parts["hn"]
            off_sum += parts["off"]
        sched.step()

        nb = max(1, len(loader))
        syn_det = evaluate_detector(det, val_unseen, device, score_thresh=0.045)
        syn_m = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.045, cos_thresh=0.47)
        msg = (
            f"  [Ep {ep:2d}/{args.epochs}] loss={loss_sum/nb:.3f} (hn={hn_sum/nb:.3f} off={off_sum/nb:.3f}) "
            f"| Syn DetP={syn_det['precision']*100:.1f}% E2E={syn_m['e2e_f1']*100:.1f}%"
        )
        if val_records:
            rm = evaluate_real_records(det, enc, bank, val_records, device)
            msg += (
                f" | Real DetP={rm['det_p']*100:.1f}% R={rm['det_r']*100:.1f}% err={rm['det_err']:.2f} "
                f"E2E={rm['e2e_f1']*100:.1f}% (clump={rm['clump_f1']*100:.1f}% occ={rm['occ_f1']*100:.1f}%)"
            )
            # Composite gate-aligned score: prioritize unseen-real E2E + clump/occ + det_f1 + unseen-synth E2E
            score = (
                0.42 * rm["e2e_f1"]
                + 0.18 * 0.5 * (rm["clump_f1"] + rm["occ_f1"])
                + 0.18 * rm["det_f1"]
                + 0.18 * syn_m["e2e_f1"]
                + 0.04 * syn_det["f1"]
            )
        else:
            score = 0.65 * syn_m["e2e_f1"] + 0.35 * syn_det["f1"]

        if score > best_score:
            best_score = score
            best_det_state = {k: v.detach().cpu().clone() for k, v in det.state_dict().items()}
            msg += " *"
        print(msg, flush=True)

    det.load_state_dict({k: v.to(device) for k, v in best_det_state.items()})

    if not args.det_only:
        finetune_siamese_on_real(enc, bank, records, device, steps=80, lr=3e-5)

    after_syn_det = evaluate_detector(det, val_unseen, device, score_thresh=0.045)
    after_syn = evaluate_end_to_end(det, enc, bank, val_unseen, device, score_thresh=0.045, cos_thresh=0.47)
    print(
        f"After  FT | Unseen-Synth(@0.045) Det P={after_syn_det['precision']*100:.1f}% R={after_syn_det['recall']*100:.1f}% "
        f"E2E F1={after_syn['e2e_f1']*100:.1f}%",
        end="",
        flush=True,
    )
    if val_records:
        after_real = evaluate_real_records(det, enc, bank, val_records, device)
        print(
            f" | Unseen-Real Det P={after_real['det_p']*100:.1f}% R={after_real['det_r']*100:.1f}% err={after_real['det_err']:.2f} "
            f"E2E F1={after_real['e2e_f1']*100:.1f}% (clump={after_real['clump_f1']*100:.1f}% occ={after_real['occ_f1']*100:.1f}%)",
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
        export_model(
            det_cpu,
            torch.rand(1, 6, IMG_SIZE, IMG_SIZE, dtype=torch.float32),
            args.export_dir / "minimap_detector.onnx",
            input_name="input",
            output_name="output",
        )
        enc_out = args.export_dir / "icon_encoder.onnx"
        if (not args.det_only) or (not enc_out.exists()):
            enc_cpu = enc.cpu().eval()
            export_model(
                enc_cpu,
                torch.rand(1, 3, CROP_SIZE, CROP_SIZE, dtype=torch.float32),
                enc_out,
                input_name="input",
                output_name="embedding",
            )
        else:
            print(f"[--det-only] Preserved frozen {enc_out} untouched.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
