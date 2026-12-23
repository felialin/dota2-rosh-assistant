"""Non-intrusive, foreground-gated live Dota 2 minimap frame sampler for Sim-to-Real A/B audit.

- Strictly read-only Win32 GDI BitBlt (respects WDA_EXCLUDEFROMCAPTURE so the running R.O.S.H.
  overlay is completely invisible in captured frames).
- ONLY captures when the foreground window is strictly `Dota 2` (never captures desktop/browser/IDE).
- Captures N frames spaced by `--interval` seconds into `--out-dir` along with match metadata
  parsed from `%LOCALAPPDATA%/dota2rosh/dota2-rosh-assistant/data/{config.json,diagnostics.log}`.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import re
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image


# Win32 constants & structs
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
SM_CXSCREEN = 0
SM_CYSCREEN = 1
SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = wintypes.HDC
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.BitBlt.argtypes = [
    wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
]
gdi32.GetDIBits.argtypes = [
    wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
    ctypes.c_void_p, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
]
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]


def init_dpi() -> None:
    try:
        user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
    except Exception:
        pass


def is_dota2_foreground() -> bool:
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return False
    tbuf = ctypes.create_unicode_buffer(256)
    tlen = user32.GetWindowTextW(hwnd, tbuf, 256)
    title = tbuf.value[:tlen].strip().lower() if tlen > 0 else ""
    cbuf = ctypes.create_unicode_buffer(128)
    clen = user32.GetClassNameW(hwnd, cbuf, 128)
    cls = cbuf.value[:clen].strip().lower() if clen > 0 else ""
    return title == "dota 2" or (cls == "sdl_app" and title.startswith("dota"))


def primary_screen_size() -> Tuple[int, int]:
    return int(user32.GetSystemMetrics(SM_CXSCREEN)), int(user32.GetSystemMetrics(SM_CYSCREEN))


def capture_rect(x: int, y: int, w: int, h: int) -> Image.Image:
    hdc_screen = user32.GetDC(None)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    hbm = gdi32.CreateCompatibleBitmap(hdc_screen, w, h)
    old = gdi32.SelectObject(hdc_mem, hbm)
    try:
        gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, x, y, SRCCOPY)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        buf = (ctypes.c_ubyte * (w * h * 4))()
        gdi32.GetDIBits(hdc_mem, hbm, 0, h, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
        # BGRA -> RGB
        rgb = arr[:, :, [2, 1, 0]].copy()
        return Image.fromarray(rgb, mode="RGB")
    finally:
        gdi32.SelectObject(hdc_mem, old)
        gdi32.DeleteObject(hbm)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(None, hdc_screen)


def load_rosh_context() -> dict:
    data_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "dota2rosh" / "dota2-rosh-assistant" / "data"
    cfg_path = data_dir / "config.json"
    diag_path = data_dir / "diagnostics.log"
    heroes_path = data_dir / "cache" / "heroes.json"

    rect = {"x": 0.0, "y": 1.0 - 244.0 / 1080.0, "w": 244.0 / 1920.0, "h": 244.0 / 1080.0}
    simple_bg = True
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tac = cfg.get("tactical", {})
        if "minimap_rect" in tac:
            rect = tac["minimap_rect"]
        simple_bg = bool(tac.get("minimap_simple_bg", True))

    name_to_id = {}
    if heroes_path.exists():
        hdata = json.loads(heroes_path.read_text(encoding="utf-8"))
        # heroes.json may be list or dict with "heroes"
        items = hdata.get("heroes", hdata) if isinstance(hdata, dict) else hdata
        if isinstance(items, dict):
            items = list(items.values())
        for h in items:
            if not isinstance(h, dict):
                continue
            hid = int(h.get("id", 0))
            for k in ("zh_name", "localized_name", "name"):
                v = h.get(k)
                if v:
                    name_to_id[str(v).strip()] = hid

    ally_side = "radiant"
    enemy_names = []
    enemy_ids = []
    if diag_path.exists():
        for line in reversed(diag_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if "局内战术引擎已启动" in line or "GSI 同步观战/公开敌方阵容" in line:
                if "我方 Dire" in line:
                    ally_side = "dire"
                elif "我方 Radiant" in line:
                    ally_side = "radiant"
                m = re.search(r"\[([^\]]+)\]", line)
                if m:
                    names = [n.strip() for n in m.group(1).split("/") if n.strip()]
                    if len(names) >= 3:
                        enemy_names = names
                        enemy_ids = [name_to_id.get(n, 0) for n in names]
                        break

    return {
        "minimap_rect": rect,
        "simple_bg": simple_bg,
        "ally_side": ally_side,
        "enemy_names": enemy_names,
        "enemy_ids": enemy_ids,
    }


def load_map_refs_64() -> list[np.ndarray]:
    """Loads 64x64 grayscale 7.42a minimap references to detect when Dota 2 is actually in-match."""
    data_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "dota2rosh" / "dota2-rosh-assistant" / "data" / "cache"
    refs = []
    for fname in ("map_overview_minimal_7.42a.png", "map_overview_7.42a.png"):
        p = data_dir / fname
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        # Crop to Dota 2 #minimap_block inner region (~0.946 scale) matching live HUD
        w, h = im.size
        pad_x = int(round(w * (1.0 - 0.946) * 0.5))
        pad_y = int(round(h * (1.0 - 0.946) * 0.5))
        blk = im.crop((pad_x, pad_y, w - pad_x, h - pad_y)).resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(blk, dtype=np.float32)
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        gray -= gray.mean()
        n = float(np.linalg.norm(gray))
        if n > 1e-3:
            refs.append(gray / n)
    return refs


def looks_like_ingame_minimap(img_native: Image.Image, refs_64: list[np.ndarray]) -> Tuple[bool, float]:
    """Returns (is_ingame_map, max_zncc) so main menu / loading screen frames are skipped cleanly."""
    if not refs_64:
        return True, 1.0
    small = np.asarray(img_native.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    gray = 0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]
    std = float(gray.std())
    if std < 12.0:
        return False, 0.0
    gray -= gray.mean()
    n = float(np.linalg.norm(gray))
    if n <= 1e-3:
        return False, 0.0
    g = gray / n
    best = max(float(np.sum(g * r)) for r in refs_64)
    return best >= 0.34, best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument(
        "--wait-for-map",
        action="store_true",
        help="Skip main menu / loading screen frames until the 7.42a in-game minimap is visible.",
    )
    args = parser.parse_args()

    init_dpi()
    sw, sh = primary_screen_size()
    ctx = load_rosh_context()
    r = ctx["minimap_rect"]
    mx = int(round(r["x"] * sw))
    my = int(round(r["y"] * sh))
    mw = max(64, int(round(r["w"] * sw)))
    mh = max(64, int(round(r["h"] * sh)))

    frames_dir = args.out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ctx["screen_size"] = [sw, sh]
    ctx["resolution"] = f"{sw}x{sh}"
    ctx["minimap_px"] = [mx, my, mw, mh]
    refs_64 = load_map_refs_64() if args.wait_for_map else []

    print(
        f"WAITING_FOR_DOTA2 | screen={sw}x{sh} minimap=({mx},{my},{mw},{mh}) "
        f"wait_for_map={args.wait_for_map} refs={len(refs_64)}",
        flush=True,
    )

    captured = []
    t_start = time.time()
    last_cap = 0.0
    last_status = 0.0
    topbar_saved = False
    topbar_mid_saved = False

    while len(captured) < args.count and (time.time() - t_start) < args.timeout:
        if not is_dota2_foreground():
            time.sleep(0.25)
            continue
        now = time.time()
        if now - last_cap < args.interval:
            time.sleep(0.1)
            continue

        img_native = capture_rect(mx, my, mw, mh)
        if args.wait_for_map:
            ok_map, corr = looks_like_ingame_minimap(img_native, refs_64)
            if not ok_map:
                if now - last_status >= 5.0:
                    last_status = now
                    print(f"WAITING_FOR_MATCH_MAP (Dota 2 foreground, minimap corr={corr:.2f} < 0.34)", flush=True)
                time.sleep(0.4)
                continue

        last_cap = now
        idx = len(captured)
        # Save both native resolution and 288x288 (exact runtime capture scale)
        raw_name = f"t{idx:03d}_raw.png"
        nat_name = f"t{idx:03d}_native.png"
        img_native.save(frames_dir / nat_name)
        img_native.resize((288, 288), Image.Resampling.BILINEAR).save(frames_dir / raw_name)

        if not topbar_saved or (idx >= 5 and not topbar_mid_saved):
            # Capture top 5.5% center hero bar strictly from Dota 2 foreground to recover full 10-hero roster
            tx = int(round(0.18 * sw))
            tw = int(round(0.64 * sw))
            th = max(24, int(round(0.055 * sh)))
            fname = "topbar_strip.png" if not topbar_saved else "topbar_strip_mid.png"
            capture_rect(tx, 0, tw, th).save(args.out_dir / fname)
            if not topbar_saved:
                topbar_saved = True
            else:
                topbar_mid_saved = True

        captured.append({"index": idx, "ts": round(now, 2), "raw": raw_name, "native": nat_name})
        print(f"CAPTURED {len(captured)}/{args.count}: {raw_name}", flush=True)

    # Refresh roster from diagnostics.log at end in case match switched while capturing
    end_ctx = load_rosh_context()
    if end_ctx["enemy_ids"]:
        ctx["enemy_names"] = end_ctx["enemy_names"]
        ctx["enemy_ids"] = end_ctx["enemy_ids"]
        ctx["ally_side"] = end_ctx["ally_side"]
    ctx["captured"] = captured
    (args.out_dir / "meta.json").write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE captured={len(captured)}/{args.count} out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
