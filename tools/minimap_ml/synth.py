"""High-fidelity Dota 2 7.42a VPK synthetic minimap generator.

Loads official extracted VPK assets directly from %LOCALAPPDATA%:
- minimap_icons/<hero_id>_<variant>.png (187 icons incl. Arcana/Persona)
- cache/map_overview_7.42a.png & map_overview_minimal_7.42a.png
- cache/map_geometry_7.42a.json (towers, camps, lane splines, overview bounds)

Generates both:
1. Full 256x256 minimap scenes (+ 3ch backdrop) with dense heatmaps/offsets/scales
   for training the class-agnostic center detector (including heavy 2-5 hero
   teamfight overlap, fog of war, creeps, towers, wards, pings, camera box,
   custom scale/resolution jitter, and terrain/simple-bg/missing-backdrop randomization).
2. Paired (clean VPK template, occluded/augmented live minimap crop) batches for
   training the Siamese Metric Icon Encoder — including procedural synthetic icons
   so unseen future heroes/Arcanas generalize zero-shot.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Exact Dota 2 Reborn #minimap_block overflow projection (matches src/map_data.rs)
MINIMAP_BLOCK_INNER_SCALE = 516.0 / 488.0
MINIMAP_BLOCK_OFFSET_U = -22.0 / 488.0
MINIMAP_BLOCK_OFFSET_V = -24.0 / 488.0

# Exact Dota 2 10-slot player RGB palettes (matches src/minimap_tracker.rs)
RAD_PLAYER_COLORS: List[Tuple[int, int, int]] = [
    (51, 117, 255),   # Blue
    (102, 255, 191),  # Teal
    (191, 0, 191),    # Purple
    (243, 240, 11),   # Yellow
    (255, 107, 0),    # Orange
]
DIRE_PLAYER_COLORS: List[Tuple[int, int, int]] = [
    (254, 134, 194),  # Pink
    (161, 180, 71),   # Olive
    (101, 217, 247),  # Light Blue
    (0, 131, 33),     # Dark Green
    (164, 105, 0),    # Brown
]
TEAM_GREEN = (42, 228, 66)
TEAM_RED = (232, 52, 46)

# Canonical neutral dark backdrop used when compositing reference VPK RGBA templates
CANONICAL_BG_RGB = np.array([28.0, 34.0, 36.0], dtype=np.float32)

IMG_SIZE = 256
HEATMAP_SIZE = 64
STRIDE = IMG_SIZE // HEATMAP_SIZE  # 4
CROP_SIZE = 32
CROP_SCALE_FACTOR = 1.25  # crop_px = icon_px * 1.25 so icon fills ~80% of 32x32


def default_data_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA", "")
    return Path(local) / "dota2rosh" / "dota2-rosh-assistant" / "data"


def overview_uv_to_block_uv(u_ov: float, v_ov: float) -> Tuple[float, float]:
    return (
        MINIMAP_BLOCK_OFFSET_U + u_ov * MINIMAP_BLOCK_INNER_SCALE,
        MINIMAP_BLOCK_OFFSET_V + v_ov * MINIMAP_BLOCK_INNER_SCALE,
    )


def crop_overview_to_block(img: Image.Image, out_size: int = IMG_SIZE) -> Image.Image:
    """Projects a raw overview PNG into #minimap_block screen space (exact match to Rust)."""
    w, h = img.size
    # block_uv in [0, 1] -> overview_uv = (blk - offset) / scale
    u0 = max(0.0, (0.0 - MINIMAP_BLOCK_OFFSET_U) / MINIMAP_BLOCK_INNER_SCALE)
    v0 = max(0.0, (0.0 - MINIMAP_BLOCK_OFFSET_V) / MINIMAP_BLOCK_INNER_SCALE)
    u1 = min(1.0, (1.0 - MINIMAP_BLOCK_OFFSET_U) / MINIMAP_BLOCK_INNER_SCALE)
    v1 = min(1.0, (1.0 - MINIMAP_BLOCK_OFFSET_V) / MINIMAP_BLOCK_INNER_SCALE)
    cropped = img.crop((u0 * w, v0 * h, u1 * w, v1 * h))
    return cropped.resize((out_size, out_size), Image.Resampling.BILINEAR)


def composite_vpk_template_rgb(rgba_img: Image.Image, out_size: int = CROP_SIZE) -> np.ndarray:
    """Renders an RGBA VPK hero icon cleanly onto canonical dark background at CROP_SIZE.

    Matches the exact preprocessing performed in Rust when building the per-match gallery.
    The icon occupies 80% of the CROP_SIZE box (matching CROP_SCALE_FACTOR = 1.25).
    """
    inner = max(8, int(round(out_size / CROP_SCALE_FACTOR)))  # 26 for 32
    resized = rgba_img.convert("RGBA").resize((inner, inner), Image.Resampling.BILINEAR)
    canvas = np.broadcast_to(CANONICAL_BG_RGB, (out_size, out_size, 3)).copy()
    arr = np.asarray(resized, dtype=np.float32)
    alpha = arr[..., 3:4] / 255.0
    rgb = arr[..., :3]
    pad = (out_size - inner) // 2
    bg_slice = canvas[pad : pad + inner, pad : pad + inner]
    canvas[pad : pad + inner, pad : pad + inner] = rgb * alpha + bg_slice * (1.0 - alpha)
    return (canvas / 255.0).astype(np.float32)  # HWC float32 in [0, 1]


def make_procedural_icon(rng: random.Random, size: int = 32) -> Image.Image:
    """Creates a random hero-like circular/emblem RGBA icon so the Siamese encoder learns
    true visual similarity rather than memorizing fixed hero IDs (crucial for zero-shot)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = size / 2.0
    cy = size / 2.0
    r = size * rng.uniform(0.36, 0.45)

    def rand_col(min_v: int = 35, max_v: int = 245) -> Tuple[int, int, int, int]:
        return (
            rng.randint(min_v, max_v),
            rng.randint(min_v, max_v),
            rng.randint(min_v, max_v),
            255,
        )

    base_col = rand_col(40, 230)
    # Outer head/silhouette (circle, rounded octagon, or shield)
    shape = rng.randint(0, 2)
    if shape == 0:
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=base_col)
    elif shape == 1:
        pts = [
            (cx, cy - r),
            (cx + r * 0.85, cy - r * 0.4),
            (cx + r * 0.7, cy + r * 0.8),
            (cx, cy + r),
            (cx - r * 0.7, cy + r * 0.8),
            (cx - r * 0.85, cy - r * 0.4),
        ]
        draw.polygon(pts, fill=base_col)
    else:
        draw.rounded_rectangle((cx - r * 0.9, cy - r * 0.95, cx + r * 0.9, cy + r * 0.95), radius=5, fill=base_col)

    # Split/band/helmet/eyes/accent features (symmetric or asymmetric)
    n_parts = rng.randint(2, 5)
    for _ in range(n_parts):
        col = rand_col(25, 250)
        kind = rng.randint(0, 3)
        if kind == 0:  # top helmet / hood band
            h_frac = rng.uniform(0.25, 0.55)
            draw.pieslice((cx - r, cy - r, cx + r, cy + r), 180, 360, fill=col)
            if rng.random() < 0.5:
                draw.rectangle((cx - r * 0.8, cy - r * h_frac, cx + r * 0.8, cy - r * 0.05), fill=col)
        elif kind == 1:  # symmetric eyes / horns / cheeks
            ex = rng.uniform(0.2, 0.45) * r
            ey = rng.uniform(-0.35, 0.35) * r
            er = rng.uniform(0.12, 0.28) * r
            draw.ellipse((cx - ex - er, cy + ey - er, cx - ex + er, cy + ey + er), fill=col)
            draw.ellipse((cx + ex - er, cy + ey - er, cx + ex + er, cy + ey + er), fill=col)
        elif kind == 2:  # diagonal slash / scarf / beard
            x0 = cx + rng.uniform(-r, r * 0.3)
            y0 = cy + rng.uniform(-r, r * 0.3)
            x1 = cx + rng.uniform(-r * 0.3, r)
            y1 = cy + rng.uniform(-r * 0.3, r)
            draw.line((x0, y0, x1, y1), fill=col, width=rng.randint(2, 5))
        else:  # center emblem / nose / mouth
            rx = rng.uniform(0.15, 0.45) * r
            ry = rng.uniform(0.12, 0.40) * r
            dy = rng.uniform(-0.3, 0.4) * r
            draw.ellipse((cx - rx, cy + dy - ry, cx + rx, cy + dy + ry), fill=col)

    # Clip softly inside circular silhouette mask so corners stay transparent
    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.ellipse((cx - r * 1.03, cy - r * 1.03, cx + r * 1.03, cy + r * 1.03), fill=255)
    orig_a = img.split()[3]
    combined_a = Image.fromarray(np.minimum(np.asarray(orig_a), np.asarray(mask)))
    img.putalpha(combined_a)
    return img


@dataclass
class IconAsset:
    hero_id: int
    variant: str
    rgba: Image.Image
    template_rgb: np.ndarray  # (32, 32, 3) float32 in [0, 1]


@dataclass
class PlacedHero:
    hero_id: int
    variant: str
    cx: float
    cy: float
    icon_px: float
    is_radiant: bool
    rgba: Image.Image
    template_rgb: np.ndarray


class VpkAssetBank:
    """Holds all extracted 7.42a minimap icons, map overviews, geometry, and train/val hero split."""

    def __init__(self, data_dir: Optional[Path] = None, heldout_count: int = 16, seed: int = 42):
        self.data_dir = data_dir or default_data_dir()
        icons_dir = self.data_dir / "minimap_icons"
        cache_dir = self.data_dir / "cache"

        if not icons_dir.exists():
            raise FileNotFoundError(f"minimap_icons directory not found: {icons_dir}")

        self.icons_by_hero: Dict[int, List[IconAsset]] = {}
        for p in sorted(icons_dir.glob("*.png")):
            stem = p.stem
            parts = stem.split("_", 1)
            if not parts[0].isdigit():
                continue
            hid = int(parts[0])
            variant = parts[1] if len(parts) > 1 else "base"
            rgba = Image.open(p).convert("RGBA")
            tpl = composite_vpk_template_rgb(rgba, CROP_SIZE)
            self.icons_by_hero.setdefault(hid, []).append(
                IconAsset(hero_id=hid, variant=variant, rgba=rgba, template_rgb=tpl)
            )

        all_hids = sorted(self.icons_by_hero.keys())
        if len(all_hids) < 30:
            raise RuntimeError(f"Expected >= 30 hero icons, found {len(all_hids)}")

        rng = random.Random(seed)
        shuffled = all_hids.copy()
        rng.shuffle(shuffled)
        self.heldout_hero_ids: List[int] = sorted(shuffled[:heldout_count])
        self.train_hero_ids: List[int] = sorted(shuffled[heldout_count:])
        self.all_hero_ids: List[int] = all_hids

        # Load overview backdrops (both full and #minimap_block projected) + cached numpy arrays
        std_path = cache_dir / "map_overview_7.42a.png"
        min_path = cache_dir / "map_overview_minimal_7.42a.png"
        self.bg_std_raw = Image.open(std_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        self.bg_min_raw = Image.open(min_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        self.bg_std_blk = crop_overview_to_block(Image.open(std_path).convert("RGB"), IMG_SIZE)
        self.bg_min_blk = crop_overview_to_block(Image.open(min_path).convert("RGB"), IMG_SIZE)
        self.bg_std_raw_u8 = np.asarray(self.bg_std_raw, dtype=np.uint8)
        self.bg_min_raw_u8 = np.asarray(self.bg_min_raw, dtype=np.uint8)
        self.bg_std_blk_u8 = np.asarray(self.bg_std_blk, dtype=np.uint8)
        self.bg_min_blk_u8 = np.asarray(self.bg_min_blk, dtype=np.uint8)

        # Load 7.42a geometry (towers, camps, objectives, lane splines)
        geom_path = cache_dir / "map_geometry_7.42a.json"
        self.tower_uvs: List[Tuple[float, float, bool]] = []
        self.camp_uvs: List[Tuple[float, float]] = []
        self.objective_uvs: List[Tuple[str, float, float]] = []
        self.lane_uvs: List[List[Tuple[float, float]]] = []
        if geom_path.exists():
            with open(geom_path, "r", encoding="utf-8") as f:
                g = json.load(f)
            ov = g["overview"]
            pos_x = float(ov["pos_x"])
            pos_y = float(ov["pos_y"])
            span = float(ov["scale"]) * float(ov["overview_res"])
            for t in g.get("towers", []):
                u, v = t["uv"]
                self.tower_uvs.append((float(u), float(v), t.get("side") == "radiant"))
            for c in g.get("camps", []):
                u, v = c["uv"]
                self.camp_uvs.append((float(u), float(v)))
            for obj in g.get("objectives", []):
                u, v = obj["uv"]
                self.objective_uvs.append((str(obj.get("kind", "")), float(u), float(v)))
            for spline in g.get("lane_splines", []):
                pts = []
                for wx, wy in spline:
                    u = max(0.0, min(1.0, (float(wx) - pos_x) / span))
                    v = max(0.0, min(1.0, (pos_y - float(wy)) / span))
                    pts.append((u, v))
                if pts:
                    self.lane_uvs.append(pts)


def _proj_uv(u: float, v: float, use_block: bool) -> Tuple[float, float]:
    if use_block:
        return overview_uv_to_block_uv(u, v)
    return (u, v)


_FOG_GRID = 64
_FOG_YY, _FOG_XX = np.mgrid[0:_FOG_GRID, 0:_FOG_GRID].astype(np.float32)


def _draw_fog_of_war(frame_arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Applies realistic Dota 2 fog-of-war darkening with lit circular vision patches (fast 64x64 grid)."""
    fog_factor = rng.uniform(0.45, 0.72)
    lit = np.zeros((_FOG_GRID, _FOG_GRID), dtype=np.float32)
    n_circles = rng.randint(6, 14)
    for _ in range(n_circles):
        cx = rng.uniform(3.0, _FOG_GRID - 3.0)
        cy = rng.uniform(3.0, _FOG_GRID - 3.0)
        rad = rng.uniform(4.0, 12.0)
        dist = np.sqrt((_FOG_XX - cx) ** 2 + (_FOG_YY - cy) ** 2)
        soft = np.clip((rad - dist) / 1.25, 0.0, 1.0)
        np.maximum(lit, soft, out=lit)
    mult_64 = fog_factor + (1.0 - fog_factor) * lit
    # Fast 4x bilinear-like repeat (or PIL bilinear on L channel) -> ~0.3ms total!
    mult_img = Image.fromarray((mult_64 * 255.0).astype(np.uint8), mode="L").resize(
        (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
    )
    mult = np.asarray(mult_img, dtype=np.float32) * (1.0 / 255.0)
    return np.clip(frame_arr * mult[..., None], 0.0, 255.0)


def _draw_arrow_and_ring(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    icon_px: float,
    color: Tuple[int, int, int],
    rng: random.Random,
    draw_arrow: bool,
) -> None:
    """Draws Dota 2 style minimap outer ring / directional arrow behind hero icon."""
    r = icon_px * rng.uniform(0.50, 0.62)
    # Dark outer halo shadow for readability
    draw.ellipse((cx - r - 1.2, cy - r - 1.2, cx + r + 1.2, cy + r + 1.2), fill=(10, 12, 14, 185))
    # Colored ring
    ring_w = max(1, int(round(icon_px * rng.uniform(0.08, 0.14))))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(*color, 235), width=ring_w)

    if draw_arrow:
        angle = rng.uniform(0.0, 2.0 * math.pi)
        tip_dist = icon_px * rng.uniform(0.68, 0.90)
        base_dist = icon_px * 0.42
        half_spread = rng.uniform(0.32, 0.46)
        p_tip = (cx + math.cos(angle) * tip_dist, cy + math.sin(angle) * tip_dist)
        p_l = (cx + math.cos(angle + half_spread) * base_dist, cy + math.sin(angle + half_spread) * base_dist)
        p_r = (cx + math.cos(angle - half_spread) * base_dist, cy + math.sin(angle - half_spread) * base_dist)
        draw.polygon([p_tip, p_l, p_r], fill=(*color, 245), outline=(12, 14, 16, 200))


def _paste_rgba(
    dst: Image.Image,
    src: Image.Image,
    cx: float,
    cy: float,
    size_px: float,
    rng: random.Random,
    alpha_mult: float = 1.0,
) -> None:
    sz = max(8, int(round(size_px)))
    interp = Image.Resampling.BILINEAR if rng.random() < 0.7 else Image.Resampling.BICUBIC
    scaled = src.resize((sz, sz), interp)
    if alpha_mult < 0.99:
        arr = np.asarray(scaled, dtype=np.float32).copy()
        arr[..., 3] = np.clip(arr[..., 3] * alpha_mult, 0.0, 255.0)
        scaled = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    x0 = int(round(cx - sz / 2.0))
    y0 = int(round(cy - sz / 2.0))
    dst.alpha_composite(scaled, (x0, y0))


def _draw_courier_diamond(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, is_ally: bool = True
) -> None:
    """Draws Dota 2's bright cyan/teal (or dark red) diamond courier icon."""
    col = (70, 232, 245, 240) if is_ally else (235, 72, 62, 235)
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    draw.polygon(pts, fill=col, outline=(12, 20, 24, 220))


def _draw_real_map_landmarks(
    draw: ImageDraw.ImageDraw, bank: VpkAssetBank, use_block: bool, rng: random.Random
) -> None:
    """Draws realistic Dota 2 7.42a static/dynamic map landmarks as hard negatives for the detector:
    Roshan crimson horned head, Twin Gate white U-portals, Lotus Pool white bowls, Outpost circles,
    Wisdom Shrines, Tormentors, and green Observer Ward eye icons."""
    rosh_pits = [(u, v) for k, u, v in bank.objective_uvs if k == "roshan_pit"]
    if rosh_pits:
        # Pick 1 active Roshan pit (top-left daytime or bot-right nighttime)
        ru, rv = rng.choice(rosh_pits)
        pu, pv = _proj_uv(ru, rv, use_block)
        rx, ry = pu * IMG_SIZE, pv * IMG_SIZE
        # Red horned demon mask icon (~11-14px wide)
        rr = rng.uniform(5.0, 6.8)
        draw.ellipse((rx - rr, ry - rr, rx + rr, ry + rr), fill=(175, 28, 28, 240), outline=(14, 10, 10, 235), width=2)
        draw.polygon([(rx - rr * 0.9, ry - rr * 0.2), (rx - rr * 1.15, ry - rr * 1.1), (rx - rr * 0.25, ry - rr * 0.7)], fill=(215, 52, 42, 240))
        draw.polygon([(rx + rr * 0.9, ry - rr * 0.2), (rx + rr * 1.15, ry - rr * 1.1), (rx + rr * 0.25, ry - rr * 0.7)], fill=(215, 52, 42, 240))
        draw.ellipse((rx - rr * 0.45, ry - rr * 0.15, rx - rr * 0.1, ry + rr * 0.15), fill=(250, 210, 120, 230))
        draw.ellipse((rx + rr * 0.1, ry - rr * 0.15, rx + rr * 0.45, ry + rr * 0.15), fill=(250, 210, 120, 230))

    for kind, u, v in bank.objective_uvs:
        pu, pv = _proj_uv(u, v, use_block)
        x, y = pu * IMG_SIZE, pv * IMG_SIZE
        if not (4 <= x <= IMG_SIZE - 4 and 4 <= y <= IMG_SIZE - 4):
            continue
        if kind == "twin_gate":
            # White U-shaped portal with bright orb
            r = rng.uniform(4.2, 5.8)
            draw.arc((x - r, y - r, x + r, y + r), 20, 160, fill=(235, 242, 250, 235), width=2)
            draw.ellipse((x - 2.2, y - 2.5, x + 2.2, y + 2.0), fill=(195, 235, 255, 235), outline=(20, 30, 40, 200))
        elif kind == "lotus_pool":
            # White lotus bowl icon
            r = rng.uniform(4.0, 5.5)
            draw.chord((x - r, y - r * 0.7, x + r, y + r * 0.9), 0, 180, fill=(225, 238, 242, 235), outline=(25, 35, 42, 210))
            draw.ellipse((x - r * 0.45, y - r * 0.65, x + r * 0.45, y + r * 0.1), fill=(248, 215, 235, 235))
        elif kind == "outpost":
            # Filled green or red capture circle
            r = rng.uniform(3.8, 5.2)
            col = TEAM_GREEN if rng.random() < 0.5 else TEAM_RED
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(*col, 220), outline=(14, 16, 18, 220), width=1)
        elif kind in ("wisdom_shrine", "tormentor"):
            r = rng.uniform(3.5, 5.0)
            col = (195, 130, 250, 225) if kind == "wisdom_shrine" else (240, 190, 60, 225)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=col, outline=(18, 18, 22, 215), width=1)

    # Also add 2-4 realistic green Observer Ward eye icons + 1-2 blue TP polygon outlines
    for _ in range(rng.randint(2, 5)):
        wx = rng.uniform(18, IMG_SIZE - 18)
        wy = rng.uniform(18, IMG_SIZE - 18)
        r = rng.uniform(4.0, 5.5)
        draw.ellipse((wx - r, wy - r * 0.65, wx + r, wy + r * 0.65), fill=(235, 230, 145, 230), outline=(35, 195, 55, 240), width=2)
        draw.ellipse((wx - 1.8, wy - 1.8, wx + 1.8, wy + 1.8), fill=(28, 120, 45, 240))

    if rng.random() < 0.45:
        tx = rng.uniform(24, IMG_SIZE - 24)
        ty = rng.uniform(24, IMG_SIZE - 24)
        tr = rng.uniform(10.0, 18.0)
        pts = [(tx + math.cos(k * math.pi / 3.0) * tr, ty + math.sin(k * math.pi / 3.0) * tr) for k in range(6)]
        draw.polygon(pts, outline=(120, 210, 255, 195), width=rng.choice([1, 2]))


def extract_minimap_crop_rgb(frame_rgb: np.ndarray, cx: float, cy: float, icon_px: float) -> np.ndarray:
    """Extracts a scale-normalized 32x32 RGB float32 [0,1] patch centered at (cx, cy).

    Uses bilinear sampling matching Rust's inference cropper exactly.
    """
    crop_span = max(10.0, icon_px * CROP_SCALE_FACTOR)
    half = crop_span * 0.5
    h, w, _ = frame_rgb.shape
    # Sample centers at (i + 0.5) / CROP_SIZE across [cx - half, cx + half]
    xs = cx - half + (np.arange(CROP_SIZE, dtype=np.float32) + 0.5) * (crop_span / CROP_SIZE)
    ys = cy - half + (np.arange(CROP_SIZE, dtype=np.float32) + 0.5) * (crop_span / CROP_SIZE)
    xs = np.clip(xs, 0.0, w - 1.001)
    ys = np.clip(ys, 0.0, h - 1.001)

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xs - x0)[None, :, None]
    fy = (ys - y0)[:, None, None]

    c00 = frame_rgb[y0[:, None], x0[None, :]]
    c10 = frame_rgb[y0[:, None], x1[None, :]]
    c01 = frame_rgb[y1[:, None], x0[None, :]]
    c11 = frame_rgb[y1[:, None], x1[None, :]]

    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    patch = top * (1.0 - fy) + bot * fy
    return (patch / 255.0).astype(np.float32)


def _draw_gaussian(heatmap: np.ndarray, cx: float, cy: float, sigma: float) -> None:
    h, w = heatmap.shape
    radius = max(2, int(math.ceil(3.0 * sigma)))
    x0 = max(0, int(math.floor(cx)) - radius)
    x1 = min(w - 1, int(math.ceil(cx)) + radius)
    y0 = max(0, int(math.floor(cy)) - radius)
    y1 = min(h - 1, int(math.ceil(cy)) + radius)
    if x1 < x0 or y1 < y0:
        return
    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
    heatmap[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(heatmap[y0 : y1 + 1, x0 : x1 + 1], g)


def synthesize_minimap_scene(
    bank: VpkAssetBank,
    hero_pool: Sequence[int],
    rng: random.Random,
    *,
    force_clump: Optional[bool] = None,
    allow_procedural_prob: float = 0.08,
    min_heroes: int = 1,
    max_heroes: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[PlacedHero]]:
    """Synthesizes one full 256x256 minimap frame + 256x256 backdrop + CenterNet targets.

    Returns:
      frame_rgb_u8: (256, 256, 3) uint8
      backdrop_rgb_u8: (256, 256, 3) uint8
      heatmap: (1, 64, 64) float32
      reg_target: (3, 64, 64) float32  -> [off_x, off_y, scale_norm]
      reg_mask: (1, 64, 64) float32    -> 1 at ground-truth center cells
      placed_heroes: list of PlacedHero
    """
    # 1. Choose background mode & projection
    bg_mode = rng.random()
    use_block = rng.random() < 0.78
    if bg_mode < 0.45:
        base_bg = bank.bg_std_blk if use_block else bank.bg_std_raw
        alt_bg = bank.bg_min_blk if use_block else bank.bg_min_raw
    elif bg_mode < 0.85:
        base_bg = bank.bg_min_blk if use_block else bank.bg_min_raw
        alt_bg = bank.bg_std_blk if use_block else bank.bg_std_raw
    else:
        # Flat/synthetic dark map background (also covers unit tests and custom dark maps)
        c = rng.randint(14, 46)
        flat = np.full((IMG_SIZE, IMG_SIZE, 3), [c, c + rng.randint(0, 8), c + rng.randint(0, 12)], dtype=np.uint8)
        noise = rng.randint(0, 4)
        if noise > 0:
            rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
            flat = np.clip(flat.astype(np.int16) + rng_np.integers(-noise, noise + 1, size=flat.shape), 0, 255).astype(np.uint8)
        base_bg = Image.fromarray(flat, mode="RGB")
        alt_bg = base_bg

    # Slight terrain color/brightness shift (handles custom Dota 2 terrains)
    bg_arr = np.asarray(base_bg, dtype=np.float32)
    if rng.random() < 0.65:
        gain = rng.uniform(0.82, 1.18)
        bias = rng.uniform(-10.0, 10.0)
        ch_tint = np.array([rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08)], dtype=np.float32)
        frame_arr = np.clip(bg_arr * gain * ch_tint + bias, 0.0, 255.0)
    else:
        frame_arr = bg_arr.copy()

    # Apply fog of war on 80% of real map backgrounds
    if bg_mode < 0.85 and rng.random() < 0.82:
        frame_arr = _draw_fog_of_war(frame_arr, rng)

    frame_rgba = Image.fromarray(frame_arr.astype(np.uint8), mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(frame_rgba, "RGBA")

    # 2. Draw realistic static/dynamic map clutter BEFORE heroes
    # 2a. Neutral camp icons
    if bg_mode < 0.85 and bank.camp_uvs and rng.random() < 0.85:
        for u, v in bank.camp_uvs:
            if rng.random() < 0.35:
                continue  # cleared camp
            pu, pv = _proj_uv(u, v, use_block)
            x, y = pu * IMG_SIZE, pv * IMG_SIZE
            if 4 <= x <= IMG_SIZE - 4 and 4 <= y <= IMG_SIZE - 4:
                r = rng.uniform(2.0, 3.2)
                col = rng.choice([(215, 165, 35, 220), (230, 140, 25, 220), (245, 200, 55, 210)])
                draw.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=col)

    # 2b. Outer & base towers
    if bg_mode < 0.85 and bank.tower_uvs and rng.random() < 0.90:
        for u, v, is_rad in bank.tower_uvs:
            if rng.random() < 0.25:
                continue  # destroyed tower
            pu, pv = _proj_uv(u, v, use_block)
            x, y = pu * IMG_SIZE, pv * IMG_SIZE
            if 4 <= x <= IMG_SIZE - 4 and 4 <= y <= IMG_SIZE - 4:
                col = TEAM_GREEN if is_rad else TEAM_RED
                s = rng.uniform(2.0, 3.2)
                draw.rectangle((x - s, y - s, x + s, y + s), fill=(*col, 240), outline=(10, 10, 10, 210))

    # 2c. Lane creep waves (clusters of small bright red/green dots)
    if bank.lane_uvs and rng.random() < 0.88:
        for spline in bank.lane_uvs:
            n_waves = rng.randint(1, 3)
            for _ in range(n_waves):
                t = rng.uniform(0.12, 0.88)
                idx = min(len(spline) - 1, int(t * (len(spline) - 1)))
                u, v = spline[idx]
                pu, pv = _proj_uv(u, v, use_block)
                wx, wy = pu * IMG_SIZE, pv * IMG_SIZE
                col = TEAM_GREEN if rng.random() < 0.5 else TEAM_RED
                for _ in range(rng.randint(3, 6)):
                    cx = wx + rng.uniform(-7.0, 7.0)
                    cy = wy + rng.uniform(-7.0, 7.0)
                    r = rng.uniform(1.3, 2.3)
                    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*col, 235))

    # 2d. Real Dota 2 7.42a static/dynamic landmarks (Roshan, Lotus, Twin Gate, Outpost, Wards, TP rings)
    if bg_mode < 0.85 and rng.random() < 0.90:
        _draw_real_map_landmarks(draw, bank, use_block, rng)
    if rng.random() < 0.80:
        for _ in range(rng.randint(2, 7)):
            wx = rng.uniform(12, IMG_SIZE - 12)
            wy = rng.uniform(12, IMG_SIZE - 12)
            if rng.random() < 0.45:
                _draw_courier_diamond(draw, wx, wy, rng.uniform(2.8, 4.2), is_ally=(rng.random() < 0.75))
            else:
                wcol = rng.choice([
                    (245, 220, 60, 230),  # observer ward
                    (70, 165, 250, 230),  # sentry ward
                    (90, 235, 215, 220),  # rune / lotus
                ])
                r = rng.uniform(1.8, 3.4)
                draw.ellipse((wx - r, wy - r, wx + r, wy + r), fill=wcol, outline=(12, 12, 12, 180))

    # 3. Sample heroes & positions (with realistic teamfight clumps!)
    n_heroes = rng.randint(min_heroes, min(max_heroes, len(hero_pool)))
    chosen_hids = rng.sample(list(hero_pool), k=n_heroes)

    # Consistent per-frame hero icon size (covers 70%-160% slider & 1080p/2K/4K/ExtraLarge)
    base_icon_px = rng.uniform(15.5, 32.0)
    simple_colors = rng.random() < 0.55
    draw_arrows = rng.random() < 0.80
    enemy_is_red = rng.random() < 0.85

    do_clump = force_clump if force_clump is not None else (rng.random() < 0.52 and n_heroes >= 3)
    clump_centers: List[Tuple[float, float]] = []
    if do_clump:
        n_clumps = 1 if n_heroes <= 5 else rng.randint(1, 2)
        for _ in range(n_clumps):
            clump_centers.append((rng.uniform(34, IMG_SIZE - 34), rng.uniform(34, IMG_SIZE - 34)))

    placed: List[PlacedHero] = []
    rad_slot = 0
    dire_slot = 0

    # Decide backdrop mode upfront so impossible (no-backdrop + dark bare icon in fog) noise is avoided
    bd_roll = rng.random()
    has_matching_bd = bd_roll < 0.72
    bare_prob = 0.40 if has_matching_bd else 0.15

    for i, hid in enumerate(chosen_hids):
        is_rad = (i % 2 == 0)
        # Optionally swap in a procedural unseen icon for small fraction of detector training
        if allow_procedural_prob > 0 and rng.random() < allow_procedural_prob:
            proc_img = make_procedural_icon(rng, 32)
            asset = IconAsset(
                hero_id=100000 + i,
                variant="proc",
                rgba=proc_img,
                template_rgb=composite_vpk_template_rgb(proc_img, CROP_SIZE),
            )
        else:
            asset = rng.choice(bank.icons_by_hero[hid])

        # Slight dynamic scaling jitter (like dota_minimap_hero_scalar when heroes cluster)
        icon_px = base_icon_px * rng.uniform(0.92, 1.06)
        margin = max(11.0, icon_px * 0.52)

        # Pick position: either in a teamfight clump or spread across the map
        cx, cy = 0.0, 0.0
        for _attempt in range(25):
            if do_clump and i < min(n_heroes, rng.randint(3, 6)) and clump_centers:
                fcx, fcy = rng.choice(clump_centers)
                ang = rng.uniform(0.0, 2.0 * math.pi)
                # Tight overlap (0.42x to 1.25x icon diameter)
                rad = icon_px * rng.uniform(0.42, 1.30)
                cand_x = max(margin, min(IMG_SIZE - margin, fcx + math.cos(ang) * rad))
                cand_y = max(margin, min(IMG_SIZE - margin, fcy + math.sin(ang) * rad))
            else:
                cand_x = rng.uniform(margin, IMG_SIZE - margin)
                cand_y = rng.uniform(margin, IMG_SIZE - margin)

            # Avoid identical pixel centers (keep >= 0.38 * icon_px separation so both centers are physically distinguishable)
            min_sep = max(6.5, icon_px * 0.38)
            if all(math.hypot(cand_x - p.cx, cand_y - p.cy) >= min_sep for p in placed):
                cx, cy = cand_x, cand_y
                break
        else:
            continue

        # Determine ring/arrow color
        if simple_colors:
            if enemy_is_red:
                col = TEAM_GREEN if is_rad else TEAM_RED
            else:
                col = TEAM_RED if is_rad else TEAM_GREEN
        else:
            if is_rad:
                col = RAD_PLAYER_COLORS[rad_slot % 5]
                rad_slot += 1
            else:
                col = DIRE_PLAYER_COLORS[dire_slot % 5]
                dire_slot += 1

        # Draw ring + arrow (40% bare icons when backdrop matches so dark heroes like AM/PA/Storm/SF
        # and `dota_minimap_primary_option 3` fire cleanly; 85% ringed when backdrop is absent/mismatched)
        if rng.random() >= bare_prob:
            _draw_arrow_and_ring(draw, cx, cy, icon_px, col, rng, draw_arrow=draw_arrows and rng.random() < 0.85)
        # 18% semi-transparent invisible / true-sight / spectator-faded heroes (e.g. Clinkz Skeleton Walk!)
        alpha_mult = rng.uniform(0.42, 0.74) if rng.random() < 0.18 else 1.0
        _paste_rgba(frame_rgba, asset.rgba, cx, cy, icon_px, rng, alpha_mult=alpha_mult)
        # 30% chance of a cyan courier diamond flying right next to / touching the hero icon
        if rng.random() < 0.30:
            ang = rng.uniform(0, 2 * math.pi)
            cdist = icon_px * rng.uniform(0.32, 0.62)
            _draw_courier_diamond(draw, cx + math.cos(ang) * cdist, cy + math.sin(ang) * cdist, rng.uniform(2.8, 4.2), is_ally=True)

        placed.append(
            PlacedHero(
                hero_id=asset.hero_id,
                variant=asset.variant,
                cx=cx,
                cy=cy,
                icon_px=icon_px,
                is_radiant=is_rad,
                rgba=asset.rgba,
                template_rgb=asset.template_rgb,
            )
        )

    # 4. Draw overlays AFTER heroes (camera box, pings, TP rings — realistically occluding icons!)
    if rng.random() < 0.88:
        bw = rng.uniform(34, 58)
        bh = bw * rng.uniform(0.55, 0.72)
        if placed and rng.random() < 0.35:
            # Deliberately align one camera-box border across a hero icon face!
            tgt = rng.choice(placed)
            bx0 = max(2.0, min(IMG_SIZE - bw - 2.0, tgt.cx - rng.uniform(0.15, 0.85) * bw))
            by0 = max(2.0, min(IMG_SIZE - bh - 2.0, tgt.cy - (0.0 if rng.random() < 0.5 else bh) + rng.uniform(-3.0, 3.0)))
        else:
            bx0 = rng.uniform(2, IMG_SIZE - bw - 2)
            by0 = rng.uniform(2, IMG_SIZE - bh - 2)
        wval = rng.randint(220, 255)
        draw.rectangle((bx0, by0, bx0 + bw, by0 + bh), outline=(wval, wval, wval, rng.randint(195, 255)), width=rng.choice([1, 1, 2]))

    if rng.random() < 0.45:
        for _ in range(rng.randint(1, 3)):
            px = rng.uniform(16, IMG_SIZE - 16)
            py = rng.uniform(16, IMG_SIZE - 16)
            pr = rng.uniform(6, 18)
            pcol = rng.choice([(255, 225, 50, 210), (255, 65, 55, 210), (80, 230, 255, 200)])
            draw.ellipse((px - pr, py - pr, px + pr, py + pr), outline=pcol, width=rng.choice([1, 2]))

    # 5. Simulate live capture resolution resampling + minor blur/noise
    frame_rgb = frame_rgba.convert("RGB")
    if rng.random() < 0.50:
        # Simulate capturing at 244px / 280px / 320px / 488px then resizing to 256px
        cap_sz = rng.choice([210, 244, 280, 325, 488])
        frame_rgb = frame_rgb.resize((cap_sz, cap_sz), Image.Resampling.BILINEAR).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    if rng.random() < 0.25:
        frame_rgb = frame_rgb.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.75)))

    frame_u8 = np.asarray(frame_rgb, dtype=np.uint8)
    if rng.random() < 0.35:
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        sigma = rng.uniform(1.5, 5.5)
        frame_u8 = np.clip(frame_u8.astype(np.float32) + rng_np.normal(0.0, sigma, size=frame_u8.shape), 0, 255).astype(np.uint8)

    # 6. Construct signed residual channels: 0.5 + 0.5 * (frame - backdrop) (or 0.5 when absent)
    if has_matching_bd:
        dx = rng.randint(-6, 6)
        dy = rng.randint(-6, 6)
        bd_arr = np.roll(np.roll(np.asarray(base_bg, dtype=np.uint8), dy, axis=0), dx, axis=1)
        if rng.random() < 0.35:
            bd_arr = np.clip(bd_arr.astype(np.float32) * rng.uniform(0.86, 1.14), 0, 255).astype(np.uint8)
        res_u8 = np.clip(127.5 + 0.5 * (frame_u8.astype(np.float32) - bd_arr.astype(np.float32)), 0, 255).astype(np.uint8)
    elif bd_roll < 0.85:
        bd_arr = np.asarray(alt_bg, dtype=np.uint8)
        res_u8 = np.clip(127.5 + 0.5 * (frame_u8.astype(np.float32) - bd_arr.astype(np.float32)), 0, 255).astype(np.uint8)
    else:
        # Missing backdrop -> neutral 0.5 residual (exact parity with Rust `backdrop: None`)
        res_u8 = np.full((IMG_SIZE, IMG_SIZE, 3), 128, dtype=np.uint8)

    # 7. Build CenterNet targets on 64x64 grid
    heatmap = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    reg_target = np.zeros((3, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    reg_mask = np.zeros((1, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)

    # Track closest hero distance per cell so 3x3 offset targets belong to nearest hero
    best_cell_dist = np.full((HEATMAP_SIZE, HEATMAP_SIZE), 1e9, dtype=np.float32)

    for p in placed:
        gx_f = p.cx / STRIDE
        gy_f = p.cy / STRIDE
        gx = int(max(0, min(HEATMAP_SIZE - 1, math.floor(gx_f))))
        gy = int(max(0, min(HEATMAP_SIZE - 1, math.floor(gy_f))))
        # Tight Gaussian sigma on 64x64 (stride=4) grid keeps clumped teamfight heroes separable
        sigma = max(0.85, min(1.35, (p.icon_px / STRIDE) * 0.21))
        _draw_gaussian(heatmap[0], float(gx), float(gy), sigma)
        # Supervise signed offset & scale across 3x3 neighborhood around (gx, gy)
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
                    reg_target[0, ny, nx] = max(-1.0, min(2.0, gx_f - nx))
                    reg_target[1, ny, nx] = max(-1.0, min(2.0, gy_f - ny))
                    reg_target[2, ny, nx] = min(0.98, p.icon_px / 40.0)
                    reg_mask[0, ny, nx] = 1.0 if (dx == 0 and dy == 0) else 0.35

    return frame_u8, res_u8, heatmap, reg_target, reg_mask, placed


def synthesize_siamese_crop(
    bank: VpkAssetBank,
    asset: IconAsset,
    occluder_assets: Sequence[IconAsset],
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast high-diversity generator for training SiameseIconEncoder directly on 32x32 crops.

    Simulates EVERY distortion a minimap crop experiences at inference time:
    - Random terrain/minimal/flat dark background + fog darkening
    - Random team/player ring & directional arrow
    - 0-2 overlapping neighbor hero icons (up to 45% occlusion!)
    - Random lane creep dots, white camera box line, ping arc
    - Random ±2.2px center misalignment (from detector error) & 0.84x-1.18x scale error
    - Random resolution downscale blur, brightness/contrast/gamma jitter, additive noise
    Returns:
      template_chw: (3, 32, 32) float32 [0, 1] (clean canonical VPK template)
      crop_chw:     (3, 32, 32) float32 [0, 1] (heavily distorted minimap crop)
    """
    canvas_sz = 64
    # 1. Sample random background crop from real 7.42a overviews or flat dark canvas
    bg_roll = rng.random()
    if bg_roll < 0.45:
        src_bg = bank.bg_std_blk_u8
    elif bg_roll < 0.82:
        src_bg = bank.bg_min_blk_u8
    else:
        src_bg = None

    if src_bg is not None:
        x0 = rng.randint(0, IMG_SIZE - canvas_sz)
        y0 = rng.randint(0, IMG_SIZE - canvas_sz)
        bg = src_bg[y0 : y0 + canvas_sz, x0 : x0 + canvas_sz].astype(np.float32)
        bg *= rng.uniform(0.42, 1.12)
        canvas_img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    else:
        c = rng.randint(14, 48)
        canvas_img = Image.new("RGBA", (canvas_sz, canvas_sz), (c, c + rng.randint(0, 8), c + rng.randint(0, 10), 255))

    draw = ImageDraw.Draw(canvas_img, "RGBA")
    cx = canvas_sz * 0.5
    cy = canvas_sz * 0.5
    icon_px = rng.uniform(16.0, 32.0)

    # 2. Optional ring + directional arrow
    if rng.random() < 0.85:
        if rng.random() < 0.55:
            col = rng.choice([TEAM_RED, TEAM_GREEN])
        else:
            col = rng.choice(RAD_PLAYER_COLORS + DIRE_PLAYER_COLORS)
        _draw_arrow_and_ring(draw, cx, cy, icon_px, col, rng, draw_arrow=rng.random() < 0.80)

    # 3. Optional background occluder (behind target icon)
    if occluder_assets and rng.random() < 0.35:
        occ = rng.choice(occluder_assets)
        ang = rng.uniform(0, 2 * math.pi)
        dist = icon_px * rng.uniform(0.55, 1.05)
        _paste_rgba(canvas_img, occ.rgba, cx + math.cos(ang) * dist, cy + math.sin(ang) * dist, icon_px * rng.uniform(0.9, 1.1), rng)

    # 4. Target hero icon: simulate Dota 2's real invisibility / True-Sight / spectator-fade shader!
    #    - 26% washed-out pale grey-blue tint (exact physics measured on live 4K Clinkz Skeleton Walk:
    #      desaturated, raised blue channel, reduced contrast std=34 vs 57)
    #    - 12% darker alpha fade (fog/shadow fade)
    invis_roll = rng.random()
    if invis_roll < 0.26:
        arr = np.asarray(asset.rgba, dtype=np.float32).copy()
        tint = np.array([
            rng.uniform(135.0, 185.0),
            rng.uniform(138.0, 182.0),
            rng.uniform(148.0, 200.0),
        ], dtype=np.float32)
        t = rng.uniform(0.28, 0.64)
        # Partially desaturate + blend toward pale blue-grey invisibility tint
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        desat = arr[..., :3] * rng.uniform(0.45, 0.85) + luma * (1.0 - rng.uniform(0.45, 0.85))
        arr[..., :3] = np.clip(desat * (1.0 - t) + tint * t, 0.0, 255.0)
        arr[..., 3] = np.clip(arr[..., 3] * rng.uniform(0.60, 0.92), 0.0, 255.0)
        washed_icon = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
        _paste_rgba(canvas_img, washed_icon, cx, cy, icon_px, rng, alpha_mult=1.0)
    elif invis_roll < 0.38:
        _paste_rgba(canvas_img, asset.rgba, cx, cy, icon_px, rng, alpha_mult=rng.uniform(0.42, 0.74))
    else:
        _paste_rgba(canvas_img, asset.rgba, cx, cy, icon_px, rng, alpha_mult=1.0)

    # 5. Optional foreground occluder (partially covering target icon — simulates teamfight!)
    if occluder_assets and rng.random() < 0.45:
        occ = rng.choice(occluder_assets)
        ang = rng.uniform(0, 2 * math.pi)
        # Keep >= 0.58 * icon_px offset so target face still has >= 55% visible pixels
        dist = icon_px * rng.uniform(0.58, 1.12)
        _paste_rgba(canvas_img, occ.rgba, cx + math.cos(ang) * dist, cy + math.sin(ang) * dist, icon_px * rng.uniform(0.9, 1.1), rng)

    # 6. Optional cyan courier diamond / green ward eye / creep dots / white camera box / blue TP ring
    if rng.random() < 0.35:
        ang = rng.uniform(0, 2 * math.pi)
        cdist = icon_px * rng.uniform(0.28, 0.58)
        _draw_courier_diamond(draw, cx + math.cos(ang) * cdist, cy + math.sin(ang) * cdist, rng.uniform(2.8, 4.4), is_ally=True)
    if rng.random() < 0.18:
        ang = rng.uniform(0, 2 * math.pi)
        wdist = icon_px * rng.uniform(0.38, 0.68)
        wx, wy = cx + math.cos(ang) * wdist, cy + math.sin(ang) * wdist
        draw.ellipse((wx - 4.5, wy - 3.0, wx + 4.5, wy + 3.0), fill=(235, 230, 145, 230), outline=(35, 195, 55, 240), width=2)
    if rng.random() < 0.35:
        for _ in range(rng.randint(1, 3)):
            dx = rng.uniform(-icon_px * 0.6, icon_px * 0.6)
            dy = rng.uniform(-icon_px * 0.6, icon_px * 0.6)
            r = rng.uniform(1.5, 2.5)
            ccol = rng.choice([TEAM_RED, TEAM_GREEN])
            draw.ellipse((cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r), fill=(*ccol, 235))
    if rng.random() < 0.25:
        # White camera box edge slicing across icon
        if rng.random() < 0.5:
            ly = cy + rng.uniform(-icon_px * 0.5, icon_px * 0.5)
            draw.line((0, ly, canvas_sz, ly), fill=(245, 245, 245, 220), width=rng.choice([1, 2]))
        else:
            lx = cx + rng.uniform(-icon_px * 0.5, icon_px * 0.5)
            draw.line((lx, 0, lx, canvas_sz), fill=(245, 245, 245, 220), width=rng.choice([1, 2]))

    rgb_img = canvas_img.convert("RGB")
    if rng.random() < 0.30:
        rgb_img = rgb_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.85)))

    rgb_arr = np.asarray(rgb_img, dtype=np.float32)

    # 7. Extract crop with simulated detector center & scale jitter!
    det_cx = cx + rng.uniform(-2.2, 2.2)
    det_cy = cy + rng.uniform(-2.2, 2.2)
    det_scale = icon_px * rng.uniform(0.86, 1.16)
    crop = extract_minimap_crop_rgb(rgb_arr, det_cx, det_cy, det_scale)

    # 8. Photometric jitter (contrast/brightness/gamma/noise)
    if rng.random() < 0.65:
        gain = rng.uniform(0.84, 1.18)
        bias = rng.uniform(-0.05, 0.05)
        crop = np.clip(crop * gain + bias, 0.0, 1.0)
    if rng.random() < 0.35:
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        crop = np.clip(crop + rng_np.normal(0.0, rng.uniform(0.008, 0.03), size=crop.shape), 0.0, 1.0).astype(np.float32)

    tpl_chw = np.transpose(asset.template_rgb, (2, 0, 1)).copy()
    crop_chw = np.transpose(crop, (2, 0, 1)).copy()
    return tpl_chw, crop_chw
