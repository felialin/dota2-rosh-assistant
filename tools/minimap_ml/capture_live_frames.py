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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--timeout", type=float, default=240.0)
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
    ctx["minimap_px"] = [mx, my, mw, mh]

    print(
        f"WAITING_FOR_DOTA2 | screen={sw}x{sh} minimap=({mx},{my},{mw},{mh}) "
        f"side={ctx['ally_side']} enemies={ctx['enemy_names']} ({ctx['enemy_ids']})",
        flush=True,
    )

    captured = []
    t_start = time.time()
    last_cap = 0.0
    topbar_saved = False

    while len(captured) < args.count and (time.time() - t_start) < args.timeout:
        if not is_dota2_foreground():
            time.sleep(0.25)
            continue
        now = time.time()
        if now - last_cap < args.interval:
            time.sleep(0.1)
            continue
        last_cap = now

        img_native = capture_rect(mx, my, mw, mh)
        idx = len(captured)
        # Save both native resolution and 288x288 (exact runtime capture scale)
        raw_name = f"t{idx:03d}_raw.png"
        nat_name = f"t{idx:03d}_native.png"
        img_native.save(frames_dir / nat_name)
        img_native.resize((288, 288), Image.Resampling.BILINEAR).save(frames_dir / raw_name)

        if not topbar_saved:
            # Capture top 5% center hero bar strictly from Dota 2 foreground to recover ally roster
            tx = int(round(0.20 * sw))
            tw = int(round(0.60 * sw))
            th = max(24, int(round(0.055 * sh)))
            capture_rect(tx, 0, tw, th).save(args.out_dir / "topbar_strip.png")
            topbar_saved = True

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
