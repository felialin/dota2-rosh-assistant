//! Pure native Win32 per-pixel alpha (`UpdateLayeredWindow` + GDI+) tactical minimap overlay.
//!
//! Why native `UpdateLayeredWindow` instead of a transparent WebView2 window?
//! 1. **100% guaranteed per-pixel transparency** on every Windows 10/11 build & GPU driver
//!    (`A = 0` pixels over the minimap are mathematically invisible; zero white-box / white-flash /
//!    `DwmEnableBlurBehindWindow` + `WS_EX_LAYERED` conflicts; zero 9px shadow frame offset).
//! 2. **Zero Chromium/WebView2 memory overhead during gameplay** (~1.5 MB DIB vs ~300 MB WebView2).
//! 3. **Exact 1:1 physical pixel alignment** with Dota 2's minimap + docked micro intel strip
//!    immediately above the minimap's top outer edge.
//! 4. **Native click-through**: `WS_EX_LAYERED | WS_EX_TRANSPARENT` when locked (default); when
//!    unlocked (`Ctrl+F6`), `WM_NCHITTEST` still returns `HTTRANSPARENT` over the entire minimap
//!    area so pings/TPs never get intercepted while the top strip cards & quick-item bar are clickable,
//!    and `WS_EX_NOACTIVATE` + `MA_NOACTIVATE` ensures Dota 2 never loses keyboard focus.
//! 5. **Zero CV feedback loop**: `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` hides the
//!    overlay completely from GDI `BitBlt` captures.

use crate::capture;
use crate::config::{AppConfig, TacticalHudMode};
use crate::farm_planner::{FarmRoutePlan, FarmStepKind};
use crate::map_data::MapOverviewBounds;
use crate::tactical_engine::{RiskLevel, TacticalSnapshotPayload, ZoneDecisionState};
use crate::vpk;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use windows::core::{w, HSTRING, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC, ScreenToClient,
    SelectObject, AC_SRC_ALPHA, AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION,
    DIB_RGB_COLORS, HGDIOBJ,
};
use windows::Win32::Graphics::GdiPlus::{
    FillModeAlternate, FontStyleBold, FontStyleRegular, GdipAddPathArc, GdipAddPathLine,
    GdipAddPathString, GdipClosePathFigure, GdipCreateBitmapFromScan0, GdipCreateFont,
    GdipCreateFontFamilyFromName, GdipCreatePath, GdipCreatePen1, GdipCreateSolidFill,
    GdipCreateStringFormat, GdipDeleteBrush, GdipDeleteFont, GdipDeleteFontFamily,
    GdipDeleteGraphics, GdipDeletePath, GdipDeletePen, GdipDeleteStringFormat, GdipDisposeImage,
    GdipDrawEllipse, GdipDrawImageRect, GdipDrawLine, GdipDrawPath, GdipDrawString,
    GdipFillEllipse, GdipFillPath, GdipGetImageGraphicsContext, GdipGraphicsClear,
    GdipSetInterpolationMode, GdipSetPenDashArray, GdipSetPenLineJoin, GdipSetPixelOffsetMode,
    GdipSetSmoothingMode, GdipSetStringFormatAlign, GdipSetStringFormatFlags,
    GdipSetStringFormatLineAlign, GdipSetStringFormatTrimming, GdipSetTextRenderingHint,
    GdiplusStartup, GdiplusStartupInput, GpBitmap, GpBrush, GpFont, GpFontFamily, GpGraphics,
    GpImage, GpPath, GpPen, GpSolidFill, GpStringFormat, InterpolationModeHighQualityBicubic,
    LineJoinRound, PixelFormatAlpha, PixelFormatGDI, PixelFormatPAlpha, PixelOffsetModeHighQuality,
    RectF, SmoothingModeAntiAlias, Status, StringAlignmentCenter, StringAlignmentFar,
    StringAlignmentNear, StringFormatFlagsNoWrap, StringTrimmingEllipsisCharacter,
    TextRenderingHintAntiAliasGridFit, UnitPixel,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GetWindowLongPtrW, GetWindowLongW,
    RegisterClassExW, SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowLongW, SetWindowPos,
    ShowWindow, UpdateLayeredWindow, GWLP_USERDATA, GWL_EXSTYLE, HCURSOR, HICON, HTCLIENT,
    HTTRANSPARENT, HWND_TOPMOST, MA_NOACTIVATE, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE,
    SWP_NOSIZE, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE, WM_ERASEBKGND,
    WM_LBUTTONDOWN, WM_MOUSEACTIVATE, WM_NCHITTEST, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

/// `PixelFormat32bppPARGB` from `gdipluspixelformats.h` (premultiplied 32-bit BGRA for `ULW_ALPHA`).
const PIXEL_FORMAT_32BPP_PARGB: i32 =
    (11 | (32 << 8) | PixelFormatAlpha | PixelFormatPAlpha | PixelFormatGDI) as i32;

const OVERLAY_CLASS_NAME: PCWSTR = w!("ROSH_TacticalOverlay_742a");

const QUICK_ITEMS: &[(&str, &str)] = &[
    ("blink", "跳刀"),
    ("orchid", "紫苑"),
    ("invis_sword", "隐刀"),
    ("black_king_bar", "BKB"),
    ("manta", "分身"),
    ("smoke_of_deceit", "雾"),
];

#[derive(Debug, Clone)]
pub enum TacticalOverlayAction {
    CycleMode,
    ManualToggleItem { hero_id: u32, slug: String },
    RedrawNeeded,
}

#[derive(Debug, Clone)]
enum HitAction {
    CycleMode,
    SelectEnemy(u32),
    ToggleItem { hero_id: u32, slug: &'static str },
    CloseQuickBar,
}

#[derive(Debug, Clone)]
struct HitRegion {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    action: HitAction,
}

impl HitRegion {
    fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }
}

struct SharedHitState {
    click_through: bool,
    selected_enemy_id: Option<u32>,
    regions: Vec<HitRegion>,
}

struct WndCallbackContext {
    hit_state: Arc<Mutex<SharedHitState>>,
    on_action: Box<dyn Fn(TacticalOverlayAction) + Send + 'static>,
}

#[derive(Debug, Clone, Copy)]
struct OverlayLayout {
    win_x: i32,
    win_y: i32,
    win_w: u32,
    win_h: u32,
    strip_h: u32,
    strip_box_h: u32,
    quick_bar_h: u32,
    gap: u32,
    map_w: u32,
    map_h: u32,
    ui_scale: f32,
}

impl OverlayLayout {
    fn from_config(cfg: &AppConfig) -> Self {
        let (screen_w, screen_h) = capture::primary_screen_size();
        let (mx, my, mw, mh) = cfg.tactical.minimap_rect.to_pixels(screen_w, screen_h);
        let map_w = mw.max(200);
        let map_h = mh.max(180);
        let ui_scale = (map_w as f32 / 244.0).clamp(0.95, 2.4);
        let strip_box_h = (68.0 * ui_scale).round() as u32;
        let quick_bar_h = (28.0 * ui_scale).round() as u32;
        let gap = (4.0 * ui_scale).round().max(3.0) as u32;
        let desired_strip_h = strip_box_h + quick_bar_h + gap * 3;
        let win_y = my.saturating_sub(desired_strip_h);
        let strip_h = my.saturating_sub(win_y);
        let win_w = map_w;
        let win_h = map_h + strip_h;
        Self {
            win_x: mx as i32,
            win_y: win_y as i32,
            win_w,
            win_h,
            strip_h,
            strip_box_h,
            quick_bar_h,
            gap,
            map_w,
            map_h,
            ui_scale,
        }
    }
}

fn ensure_gdiplus_started() -> bool {
    static TOKEN: OnceLock<Option<usize>> = OnceLock::new();
    TOKEN
        .get_or_init(|| unsafe {
            let mut token = 0usize;
            let input = GdiplusStartupInput {
                GdiplusVersion: 1,
                DebugEventCallback: 0,
                SuppressBackgroundThread: false.into(),
                SuppressExternalCodecs: false.into(),
            };
            let status = GdiplusStartup(&mut token, &input, std::ptr::null_mut());
            if status == Status(0) {
                Some(token)
            } else {
                None
            }
        })
        .is_some()
}

fn ensure_window_class_registered() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| unsafe {
        let hinst: HINSTANCE = GetModuleHandleW(None).unwrap_or_default().into();
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(overlay_wnd_proc),
            hInstance: hinst,
            hIcon: HICON::default(),
            hCursor: HCURSOR::default(),
            lpszClassName: OVERLAY_CLASS_NAME,
            ..Default::default()
        };
        RegisterClassExW(&wc);
    });
}

/// Pre-converted premultiplied BGRA hero minimap icon (32x32 + 36x36 softly blurred ghost).
struct CachedHeroIcon {
    w: i32,
    h: i32,
    alive_pargb: Vec<u8>,
    dead_pargb: Vec<u8>,
    ghost_w: i32,
    ghost_h: i32,
    ghost_pargb: Vec<u8>,
}

/// Applies one separable 3-tap `[1, 2, 1] / 4` Gaussian blur pass over premultiplied `[r, g, b, a]`.
fn blur_premul_rgba_pass(src: &[[f32; 4]], w: usize, h: usize) -> Vec<[f32; 4]> {
    let mut tmp = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let a = src[row + xm];
            let b = src[row + x];
            let c = src[row + xp];
            tmp[row + x] = [
                (a[0] + 2.0 * b[0] + c[0]) * 0.25,
                (a[1] + 2.0 * b[1] + c[1]) * 0.25,
                (a[2] + 2.0 * b[2] + c[2]) * 0.25,
                (a[3] + 2.0 * b[3] + c[3]) * 0.25,
            ];
        }
    }
    let mut dst = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let yc = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            let a = tmp[ym + x];
            let b = tmp[yc + x];
            let c = tmp[yp + x];
            dst[yc + x] = [
                (a[0] + 2.0 * b[0] + c[0]) * 0.25,
                (a[1] + 2.0 * b[1] + c[1]) * 0.25,
                (a[2] + 2.0 * b[2] + c[2]) * 0.25,
                (a[3] + 2.0 * b[3] + c[3]) * 0.25,
            ];
        }
    }
    dst
}

impl CachedHeroIcon {
    fn from_rgba_image(img: &image::RgbaImage) -> Option<Self> {
        let w = img.width() as i32;
        let h = img.height() as i32;
        if w <= 0 || h <= 0 {
            return None;
        }
        let raw = img.as_raw();
        let mut alive_pargb = vec![0u8; raw.len()];
        let mut dead_pargb = vec![0u8; raw.len()];
        for (i, &[r, g, b, a]) in raw.as_chunks::<4>().0.iter().enumerate() {
            let (r, g, b, a) = (r as u32, g as u32, b as u32, a as u32);
            let off = i * 4;
            // Premultiplied BGRA for PixelFormat32bppPARGB
            alive_pargb[off] = ((b * a + 127) / 255) as u8;
            alive_pargb[off + 1] = ((g * a + 127) / 255) as u8;
            alive_pargb[off + 2] = ((r * a + 127) / 255) as u8;
            alive_pargb[off + 3] = a as u8;

            // Dead variant: desaturated grayscale + 52% alpha
            let luma = ((299 * r + 587 * g + 114 * b) / 1000).min(255);
            let da = (a * 133 + 127) / 255;
            let dl = ((luma * da + 127) / 255) as u8;
            dead_pargb[off] = dl;
            dead_pargb[off + 1] = dl;
            dead_pargb[off + 2] = dl;
            dead_pargb[off + 3] = da as u8;
        }

        // Ghost variant ("虚化" last-seen minimap avatar):
        // 2px transparent pad -> 2-pass soft Gaussian blur -> partial desaturation + subtle fog
        // tint + semi-transparent alpha so it clearly reads as a vanished phantom rather than a
        // live Dota 2 minimap hero icon.
        const PAD: usize = 2;
        let gw = w as usize + PAD * 2;
        let gh = h as usize + PAD * 2;
        let mut premul = vec![[0.0f32; 4]; gw * gh];
        for y in 0..(h as usize) {
            for x in 0..(w as usize) {
                let src_off = (y * (w as usize) + x) * 4;
                let a = raw[src_off + 3] as f32 / 255.0;
                premul[(y + PAD) * gw + (x + PAD)] = [
                    raw[src_off] as f32 * a,
                    raw[src_off + 1] as f32 * a,
                    raw[src_off + 2] as f32 * a,
                    raw[src_off + 3] as f32,
                ];
            }
        }
        let pass1 = blur_premul_rgba_pass(&premul, gw, gh);
        let blurred = blur_premul_rgba_pass(&pass1, gw, gh);

        let mut ghost_pargb = vec![0u8; gw * gh * 4];
        let cx = (gw as f32 - 1.0) * 0.5;
        let cy = (gh as f32 - 1.0) * 0.5;
        let max_r = (gw.min(gh) as f32) * 0.5;
        for y in 0..gh {
            for x in 0..gw {
                let idx = y * gw + x;
                let [pr, pg, pb, pa] = blurred[idx];
                if pa < 1.0 {
                    continue;
                }
                let inv_a = 255.0 / pa;
                let ur = (pr * inv_a).clamp(0.0, 255.0);
                let ug = (pg * inv_a).clamp(0.0, 255.0);
                let ub = (pb * inv_a).clamp(0.0, 255.0);

                // Partial desaturation (50% color + 50% luma) + subtle ethereal mist veil
                let luma = 0.299 * ur + 0.587 * ug + 0.114 * ub;
                let gr = (ur * 0.50 + luma * 0.50) * 0.90 + 24.0;
                let gg = (ug * 0.50 + luma * 0.50) * 0.85 + 16.0;
                let gb = (ub * 0.50 + luma * 0.50) * 0.90 + 22.0;

                // Soft feathered radial fade near outer rim
                let dist_norm = (((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt()
                    / max_r.max(1.0))
                .clamp(0.0, 1.0);
                let edge_fade = if dist_norm > 0.72 {
                    (1.0 - (dist_norm - 0.72) / 0.28 * 0.45).clamp(0.55, 1.0)
                } else {
                    1.0
                };
                let ga = (pa * 0.80 * edge_fade).clamp(0.0, 255.0);
                let a_norm = ga / 255.0;

                let off = idx * 4;
                ghost_pargb[off] = (gb.clamp(0.0, 255.0) * a_norm).round() as u8;
                ghost_pargb[off + 1] = (gg.clamp(0.0, 255.0) * a_norm).round() as u8;
                ghost_pargb[off + 2] = (gr.clamp(0.0, 255.0) * a_norm).round() as u8;
                ghost_pargb[off + 3] = ga.round() as u8;
            }
        }

        Some(Self {
            w,
            h,
            alive_pargb,
            dead_pargb,
            ghost_w: gw as i32,
            ghost_h: gh as i32,
            ghost_pargb,
        })
    }

    fn load_from_path(path: &std::path::Path) -> Option<Self> {
        let img = image::open(path).ok()?.to_rgba8();
        Self::from_rgba_image(&img)
    }
}

/// Native Win32 per-pixel alpha layered tactical overlay window.
/// Owns its `HWND` and destroys it cleanly on `Drop`.
pub struct TacticalOverlayWindow {
    hwnd: HWND,
    layout: OverlayLayout,
    hit_state: Arc<Mutex<SharedHitState>>,
    ctx_ptr: *mut WndCallbackContext,
    visible: bool,
    last_render_sig: String,
    icon_cache: HashMap<u32, Option<CachedHeroIcon>>,
}

impl TacticalOverlayWindow {
    pub fn create<F>(cfg: &AppConfig, click_through: bool, on_action: F) -> Result<Self, String>
    where
        F: Fn(TacticalOverlayAction) + Send + 'static,
    {
        if !ensure_gdiplus_started() {
            return Err("GDI+ 初始化失败".to_string());
        }
        ensure_window_class_registered();

        let layout = OverlayLayout::from_config(cfg);
        let hit_state = Arc::new(Mutex::new(SharedHitState {
            click_through,
            selected_enemy_id: None,
            regions: Vec::new(),
        }));

        let mut ex_style = WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
        if click_through {
            ex_style |= WS_EX_TRANSPARENT;
        }

        let hinst: HINSTANCE = unsafe { GetModuleHandleW(None).unwrap_or_default().into() };
        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                OVERLAY_CLASS_NAME,
                w!("R.O.S.H. 局内战术叠加"),
                WS_POPUP,
                layout.win_x,
                layout.win_y,
                layout.win_w as i32,
                layout.win_h as i32,
                None,
                None,
                Some(hinst),
                None,
            )
        }
        .map_err(|e| format!("创建原生透明叠加窗口失败: {e}"))?;

        let ctx = Box::new(WndCallbackContext {
            hit_state: Arc::clone(&hit_state),
            on_action: Box::new(on_action),
        });
        let ctx_ptr = Box::into_raw(ctx);
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, ctx_ptr as isize);
            let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
        }

        Ok(Self {
            hwnd,
            layout,
            hit_state,
            ctx_ptr,
            visible: false,
            last_render_sig: String::new(),
            icon_cache: HashMap::new(),
        })
    }

    fn ensure_icons_cached(&mut self, snap: &TacticalSnapshotPayload) {
        let missing: Vec<u32> = snap
            .enemies
            .iter()
            .map(|e| e.hero_id)
            .filter(|id| *id > 0 && !self.icon_cache.contains_key(id))
            .collect();
        if missing.is_empty() {
            return;
        }
        let paths_map = vpk::load_minimap_icon_paths_for_heroes(&missing);
        for hid in missing {
            let loaded = paths_map.get(&hid).and_then(|paths| {
                // Prefer `{id}_base.png` over Arcana/Persona alt variants for consistent clarity
                let chosen = paths
                    .iter()
                    .find(|p| {
                        p.file_stem()
                            .and_then(|s| s.to_str())
                            .map(|s| s.ends_with("_base"))
                            .unwrap_or(false)
                    })
                    .or_else(|| paths.first())?;
                CachedHeroIcon::load_from_path(chosen)
            });
            self.icon_cache.insert(hid, loaded);
        }
    }

    pub fn set_click_through(&mut self, click_through: bool) {
        if let Ok(mut hs) = self.hit_state.lock() {
            hs.click_through = click_through;
            if click_through {
                hs.selected_enemy_id = None;
            }
        }
        unsafe {
            let cur = GetWindowLongW(self.hwnd, GWL_EXSTYLE) as u32;
            let mut next =
                cur | WS_EX_LAYERED.0 | WS_EX_TOPMOST.0 | WS_EX_TOOLWINDOW.0 | WS_EX_NOACTIVATE.0;
            if click_through {
                next |= WS_EX_TRANSPARENT.0;
            } else {
                next &= !WS_EX_TRANSPARENT.0;
            }
            if next != cur {
                let _ = SetWindowLongW(self.hwnd, GWL_EXSTYLE, next as i32);
                let _ = SetWindowPos(
                    self.hwnd,
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                );
            }
        }
        self.last_render_sig.clear();
    }

    pub fn set_visible(&mut self, show: bool) {
        unsafe {
            let _ = ShowWindow(self.hwnd, if show { SW_SHOWNOACTIVATE } else { SW_HIDE });
        }
        self.visible = show;
    }

    pub fn invalidate(&mut self) {
        self.last_render_sig.clear();
    }

    /// Renders `snap` into a 32-bit premultiplied BGRA DIBSection via GDI+ and atomically
    /// updates the layered window via `UpdateLayeredWindow`.
    pub fn render_snapshot(
        &mut self,
        snap: &TacticalSnapshotPayload,
        map_overlay_opacity: f32,
        force: bool,
    ) {
        let selected_enemy_id = self.hit_state.lock().ok().and_then(|hs| {
            if snap.click_through {
                None
            } else {
                hs.selected_enemy_id
            }
        });

        let sig = build_render_signature(snap, map_overlay_opacity, selected_enemy_id);
        if !force && sig == self.last_render_sig && self.visible {
            return;
        }
        self.last_render_sig = sig;
        self.ensure_icons_cached(snap);

        let w = self.layout.win_w as i32;
        let h = self.layout.win_h as i32;
        if w <= 0 || h <= 0 {
            return;
        }

        unsafe {
            let screen_dc = GetDC(None);
            if screen_dc.is_invalid() {
                return;
            }
            let mem_dc = CreateCompatibleDC(Some(screen_dc));
            if mem_dc.is_invalid() {
                let _ = ReleaseDC(None, screen_dc);
                return;
            }

            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w,
                    biHeight: -h, // top-down DIB
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };

            let mut bits_ptr: *mut c_void = std::ptr::null_mut();
            let Ok(hbmp) = CreateDIBSection(
                Some(screen_dc),
                &bmi,
                DIB_RGB_COLORS,
                &mut bits_ptr,
                None,
                0,
            ) else {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(None, screen_dc);
                return;
            };
            if hbmp.is_invalid() || bits_ptr.is_null() {
                let _ = DeleteDC(mem_dc);
                let _ = ReleaseDC(None, screen_dc);
                return;
            }

            let old_obj: HGDIOBJ = SelectObject(mem_dc, hbmp.into());

            let regions = render_into_pargb_buffer(
                bits_ptr as *mut u8,
                self.layout,
                snap,
                map_overlay_opacity,
                selected_enemy_id,
                &self.icon_cache,
            );
            if let Ok(mut hs) = self.hit_state.lock() {
                hs.click_through = snap.click_through;
                hs.regions = regions;
            }

            let pt_dst = POINT {
                x: self.layout.win_x,
                y: self.layout.win_y,
            };
            let sz_wnd = SIZE { cx: w, cy: h };
            let pt_src = POINT { x: 0, y: 0 };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };

            let _ = UpdateLayeredWindow(
                self.hwnd,
                Some(screen_dc),
                Some(&pt_dst),
                Some(&sz_wnd),
                Some(mem_dc),
                Some(&pt_src),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );

            // Re-affirm capture exclusion & topmost Z-order without activating
            let _ = SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE);
            if !self.visible {
                let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                self.visible = true;
            }
            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );

            SelectObject(mem_dc, old_obj);
            let _ = DeleteObject(hbmp.into());
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(None, screen_dc);
        }
    }
}

impl Drop for TacticalOverlayWindow {
    fn drop(&mut self) {
        unsafe {
            SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
            let _ = DestroyWindow(self.hwnd);
            if !self.ctx_ptr.is_null() {
                drop(Box::from_raw(self.ctx_ptr));
                self.ctx_ptr = std::ptr::null_mut();
            }
        }
    }
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WndCallbackContext;
    match msg {
        WM_ERASEBKGND => return LRESULT(1),
        WM_MOUSEACTIVATE => return LRESULT(MA_NOACTIVATE as isize),
        WM_NCHITTEST => {
            if ptr.is_null() {
                return LRESULT(HTTRANSPARENT as isize);
            }
            let ctx = &*ptr;
            let sx = (lparam.0 & 0xFFFF) as i16 as i32;
            let sy = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
            let mut pt = POINT { x: sx, y: sy };
            let _ = ScreenToClient(hwnd, &mut pt);
            if let Ok(hs) = ctx.hit_state.lock() {
                if hs.click_through {
                    return LRESULT(HTTRANSPARENT as isize);
                }
                let hit = hs
                    .regions
                    .iter()
                    .any(|r| r.contains(pt.x as f32, pt.y as f32));
                if hit {
                    return LRESULT(HTCLIENT as isize);
                }
            }
            return LRESULT(HTTRANSPARENT as isize);
        }
        WM_LBUTTONDOWN => {
            if !ptr.is_null() {
                let ctx = &*ptr;
                let lx = (lparam.0 & 0xFFFF) as i16 as f32;
                let ly = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
                let mut action_to_emit: Option<TacticalOverlayAction> = None;
                if let Ok(mut hs) = ctx.hit_state.lock() {
                    if !hs.click_through {
                        if let Some(hit) = hs.regions.iter().find(|r| r.contains(lx, ly)).cloned() {
                            match hit.action {
                                HitAction::CycleMode => {
                                    action_to_emit = Some(TacticalOverlayAction::CycleMode);
                                }
                                HitAction::SelectEnemy(hid) => {
                                    hs.selected_enemy_id = if hs.selected_enemy_id == Some(hid) {
                                        None
                                    } else {
                                        Some(hid)
                                    };
                                    action_to_emit = Some(TacticalOverlayAction::RedrawNeeded);
                                }
                                HitAction::ToggleItem { hero_id, slug } => {
                                    action_to_emit =
                                        Some(TacticalOverlayAction::ManualToggleItem {
                                            hero_id,
                                            slug: slug.to_string(),
                                        });
                                }
                                HitAction::CloseQuickBar => {
                                    hs.selected_enemy_id = None;
                                    action_to_emit = Some(TacticalOverlayAction::RedrawNeeded);
                                }
                            }
                        }
                    }
                }
                if let Some(act) = action_to_emit {
                    (ctx.on_action)(act);
                }
            }
            return LRESULT(0);
        }
        _ => {}
    }
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

fn build_render_signature(
    snap: &TacticalSnapshotPayload,
    opacity: f32,
    selected_enemy_id: Option<u32>,
) -> String {
    let mut s = serde_json::to_string(snap).unwrap_or_default();
    s.push_str(&format!("|{:.2}|{:?}", opacity, selected_enemy_id));
    s
}

// ============================================================================
// GDI+ Premultiplied ARGB Vector & HUD Renderer
// ============================================================================

#[inline]
const fn argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

#[inline]
fn scaled_alpha(base_alpha: u8, mul: f32) -> u8 {
    ((base_alpha as f32) * mul.clamp(0.15, 1.0))
        .round()
        .clamp(0.0, 255.0) as u8
}

fn make_rounded_rect_path(x: f32, y: f32, w: f32, h: f32, radius: f32) -> *mut GpPath {
    unsafe {
        let mut path: *mut GpPath = std::ptr::null_mut();
        if GdipCreatePath(FillModeAlternate, &mut path) != Status(0) || path.is_null() {
            return std::ptr::null_mut();
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.5);
        let d = r * 2.0;
        let _ = GdipAddPathArc(path, x, y, d, d, 180.0, 90.0);
        let _ = GdipAddPathArc(path, x + w - d, y, d, d, 270.0, 90.0);
        let _ = GdipAddPathArc(path, x + w - d, y + h - d, d, d, 0.0, 90.0);
        let _ = GdipAddPathArc(path, x, y + h - d, d, d, 90.0, 90.0);
        let _ = GdipClosePathFigure(path);
        path
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn fill_and_stroke_round_rect(
    g: *mut GpGraphics,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    fill_color: u32,
    stroke_color: Option<(u32, f32)>,
) {
    let path = make_rounded_rect_path(x, y, w, h, radius);
    if path.is_null() {
        return;
    }
    if (fill_color >> 24) > 0 {
        let mut brush: *mut GpSolidFill = std::ptr::null_mut();
        if GdipCreateSolidFill(fill_color, &mut brush) == Status(0) && !brush.is_null() {
            let _ = GdipFillPath(g, brush as *mut GpBrush, path);
            let _ = GdipDeleteBrush(brush as *mut GpBrush);
        }
    }
    if let Some((col, width)) = stroke_color {
        if (col >> 24) > 0 && width > 0.0 {
            let mut pen: *mut GpPen = std::ptr::null_mut();
            if GdipCreatePen1(col, width, UnitPixel, &mut pen) == Status(0) && !pen.is_null() {
                let _ = GdipDrawPath(g, pen, path);
                let _ = GdipDeletePen(pen);
            }
        }
    }
    let _ = GdipDeletePath(path);
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_text_rect(
    g: *mut GpGraphics,
    family: *const GpFontFamily,
    text: &str,
    size_px: f32,
    bold: bool,
    color: u32,
    rect: RectF,
    align: i32, // 0=near, 1=center, 2=far
) {
    if text.is_empty() || family.is_null() {
        return;
    }
    let mut font: *mut GpFont = std::ptr::null_mut();
    let style = if bold {
        FontStyleBold.0
    } else {
        FontStyleRegular.0
    };
    if GdipCreateFont(family, size_px.max(6.0), style, UnitPixel, &mut font) != Status(0)
        || font.is_null()
    {
        return;
    }
    let mut fmt: *mut GpStringFormat = std::ptr::null_mut();
    if GdipCreateStringFormat(StringFormatFlagsNoWrap.0, 0, &mut fmt) == Status(0) && !fmt.is_null()
    {
        let h_align = match align {
            1 => StringAlignmentCenter,
            2 => StringAlignmentFar,
            _ => StringAlignmentNear,
        };
        let _ = GdipSetStringFormatAlign(fmt, h_align);
        let _ = GdipSetStringFormatLineAlign(fmt, StringAlignmentCenter);
        let _ = GdipSetStringFormatTrimming(fmt, StringTrimmingEllipsisCharacter);
        let _ = GdipSetStringFormatFlags(fmt, StringFormatFlagsNoWrap.0);

        let mut brush: *mut GpSolidFill = std::ptr::null_mut();
        if GdipCreateSolidFill(color, &mut brush) == Status(0) && !brush.is_null() {
            let hstr = HSTRING::from(text);
            let _ = GdipDrawString(
                g,
                PCWSTR(hstr.as_ptr()),
                -1,
                font,
                &rect,
                fmt,
                brush as *mut GpBrush,
            );
            let _ = GdipDeleteBrush(brush as *mut GpBrush);
        }
        let _ = GdipDeleteStringFormat(fmt);
    }
    let _ = GdipDeleteFont(font);
}

/// Renders crisp black-outlined text directly over the transparent minimap (for "安全" / "危" / timers).
#[allow(clippy::too_many_arguments)]
unsafe fn draw_outlined_map_label(
    g: *mut GpGraphics,
    family: *const GpFontFamily,
    text: &str,
    size_px: f32,
    fill_color: u32,
    outline_color: u32,
    outline_width: f32,
    rect: RectF,
    align: i32,
) {
    if text.is_empty() || family.is_null() {
        return;
    }
    let mut path: *mut GpPath = std::ptr::null_mut();
    if GdipCreatePath(FillModeAlternate, &mut path) != Status(0) || path.is_null() {
        return;
    }
    let mut fmt: *mut GpStringFormat = std::ptr::null_mut();
    if GdipCreateStringFormat(StringFormatFlagsNoWrap.0, 0, &mut fmt) == Status(0) && !fmt.is_null()
    {
        let h_align = match align {
            1 => StringAlignmentCenter,
            2 => StringAlignmentFar,
            _ => StringAlignmentNear,
        };
        let _ = GdipSetStringFormatAlign(fmt, h_align);
        let _ = GdipSetStringFormatLineAlign(fmt, StringAlignmentCenter);

        let hstr = HSTRING::from(text);
        if GdipAddPathString(
            path,
            PCWSTR(hstr.as_ptr()),
            -1,
            family,
            FontStyleBold.0,
            size_px.max(8.0),
            &rect,
            fmt,
        ) == Status(0)
        {
            let mut pen: *mut GpPen = std::ptr::null_mut();
            if GdipCreatePen1(outline_color, outline_width.max(1.5), UnitPixel, &mut pen)
                == Status(0)
                && !pen.is_null()
            {
                let _ = GdipSetPenLineJoin(pen, LineJoinRound);
                let _ = GdipDrawPath(g, pen, path);
                let _ = GdipDeletePen(pen);
            }
            let mut brush: *mut GpSolidFill = std::ptr::null_mut();
            if GdipCreateSolidFill(fill_color, &mut brush) == Status(0) && !brush.is_null() {
                let _ = GdipFillPath(g, brush as *mut GpBrush, path);
                let _ = GdipDeleteBrush(brush as *mut GpBrush);
            }
        }
        let _ = GdipDeleteStringFormat(fmt);
    }
    let _ = GdipDeletePath(path);
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_ring(
    g: *mut GpGraphics,
    cx: f32,
    cy: f32,
    radius: f32,
    fill_color: u32,
    stroke_color: u32,
    stroke_width: f32,
    dash_pattern: Option<&[f32]>,
) {
    let x = cx - radius;
    let y = cy - radius;
    let d = radius * 2.0;

    if (fill_color >> 24) > 0 {
        let mut brush: *mut GpSolidFill = std::ptr::null_mut();
        if GdipCreateSolidFill(fill_color, &mut brush) == Status(0) && !brush.is_null() {
            let _ = GdipFillEllipse(g, brush as *mut GpBrush, x, y, d, d);
            let _ = GdipDeleteBrush(brush as *mut GpBrush);
        }
    }
    if (stroke_color >> 24) > 0 && stroke_width > 0.0 {
        let mut pen: *mut GpPen = std::ptr::null_mut();
        if GdipCreatePen1(stroke_color, stroke_width, UnitPixel, &mut pen) == Status(0)
            && !pen.is_null()
        {
            if let Some(dashes) = dash_pattern {
                let _ = GdipSetPenDashArray(pen, dashes.as_ptr(), dashes.len() as i32);
            }
            let _ = GdipDrawEllipse(g, pen, x, y, d, d);
            let _ = GdipDeletePen(pen);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_route_segment(
    g: *mut GpGraphics,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    color: u32,
    shadow_color: u32,
    width: f32,
    dash_pattern: Option<&[f32]>,
    draw_arrow: bool,
    arrow_scale: f32,
) {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 4.0 {
        return;
    }

    // Dark backing stroke for crisp legibility over bright/dark minimap terrain
    let mut shadow_pen: *mut GpPen = std::ptr::null_mut();
    if GdipCreatePen1(shadow_color, width + 1.8, UnitPixel, &mut shadow_pen) == Status(0)
        && !shadow_pen.is_null()
    {
        if let Some(dashes) = dash_pattern {
            let _ = GdipSetPenDashArray(shadow_pen, dashes.as_ptr(), dashes.len() as i32);
        }
        let _ = GdipDrawLine(g, shadow_pen, x1, y1, x2, y2);
        let _ = GdipDeletePen(shadow_pen);
    }

    let mut pen: *mut GpPen = std::ptr::null_mut();
    if GdipCreatePen1(color, width, UnitPixel, &mut pen) == Status(0) && !pen.is_null() {
        if let Some(dashes) = dash_pattern {
            let _ = GdipSetPenDashArray(pen, dashes.as_ptr(), dashes.len() as i32);
        }
        let _ = GdipDrawLine(g, pen, x1, y1, x2, y2);
        let _ = GdipDeletePen(pen);
    }

    // Compact directional arrowhead placed ~58% along the leg (clear of node badge)
    if draw_arrow && len >= 14.0 * arrow_scale.max(0.6) {
        let ux = dx / len;
        let uy = dy / len;
        let tip_x = x1 + dx * 0.58;
        let tip_y = y1 + dy * 0.58;
        let head_len = (5.8 * arrow_scale).clamp(4.2, 11.0);
        let half_w = (3.4 * arrow_scale).clamp(2.5, 6.5);
        let base_x = tip_x - ux * head_len;
        let base_y = tip_y - uy * head_len;
        let px = -uy * half_w;
        let py = ux * half_w;

        let mut path: *mut GpPath = std::ptr::null_mut();
        if GdipCreatePath(FillModeAlternate, &mut path) == Status(0) && !path.is_null() {
            let _ = GdipAddPathLine(path, tip_x, tip_y, base_x + px, base_y + py);
            let _ = GdipAddPathLine(path, base_x + px, base_y + py, base_x - px, base_y - py);
            let _ = GdipClosePathFigure(path);
            let mut brush: *mut GpSolidFill = std::ptr::null_mut();
            if GdipCreateSolidFill(color, &mut brush) == Status(0) && !brush.is_null() {
                let _ = GdipFillPath(g, brush as *mut GpBrush, path);
                let _ = GdipDeleteBrush(brush as *mut GpBrush);
            }
            let _ = GdipDeletePath(path);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_simulated_enemy_waves_on_minimap(
    g: *mut GpGraphics,
    waves: &[crate::lane_forecast::SimulatedEnemyWave],
    map_x0: f32,
    map_y0: f32,
    map_w: f32,
    map_h: f32,
    s: f32,
    alpha_mul: f32,
) {
    if waves.is_empty() {
        return;
    }
    let uv_to_px = |uv: [f32; 2]| -> (f32, f32) {
        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(uv[0], uv[1]);
        (
            map_x0 + bu.clamp(0.02, 0.98) * map_w,
            map_y0 + bv.clamp(0.02, 0.98) * map_h,
        )
    };
    let march_dash = [2.6f32, 2.4f32];
    let shadow_col = argb(scaled_alpha(135, alpha_mul), 8, 10, 18);

    for w in waves {
        if !w.is_clashing && w.march_path_uvs.len() >= 2 {
            // Subtle curved coral-amber march trajectory along the exact 7.42a lane spline
            let path_col = if w.is_flagbearer {
                argb(scaled_alpha(150, alpha_mul), 251, 191, 36)
            } else {
                argb(scaled_alpha(132, alpha_mul), 251, 146, 60)
            };
            let line_w = (1.3 * s).max(1.1);
            let mut pen: *mut GpPen = std::ptr::null_mut();
            if GdipCreatePen1(path_col, line_w, UnitPixel, &mut pen) == Status(0) && !pen.is_null()
            {
                let _ = GdipSetPenDashArray(pen, march_dash.as_ptr(), march_dash.len() as i32);
                let mut prev = uv_to_px(w.march_path_uvs[0]);
                for &pt_uv in &w.march_path_uvs[1..] {
                    let cur = uv_to_px(pt_uv);
                    let _ = GdipDrawLine(g, pen, prev.0, prev.1, cur.0, cur.1);
                    prev = cur;
                }
                let _ = GdipDeletePen(pen);
            }

            // Small directional chevron near the wave head showing march direction
            let p0 = uv_to_px(w.march_path_uvs[0]);
            let p1 = uv_to_px(w.march_path_uvs[1]);
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            let len = (dx * dx + dy * dy).sqrt();
            if len >= 4.0 {
                let ux = dx / len;
                let uy = dy / len;
                let head_d = (5.5 * s).clamp(4.0, 9.0);
                let tip_x = p0.0 + ux * head_d;
                let tip_y = p0.1 + uy * head_d;
                let back_x = p0.0 + ux * (head_d * 0.25);
                let back_y = p0.1 + uy * (head_d * 0.25);
                let px = -uy * (2.6 * s).clamp(2.0, 4.8);
                let py = ux * (2.6 * s).clamp(2.0, 4.8);
                let mut path: *mut GpPath = std::ptr::null_mut();
                if GdipCreatePath(FillModeAlternate, &mut path) == Status(0) && !path.is_null() {
                    let _ = GdipAddPathLine(path, tip_x, tip_y, back_x + px, back_y + py);
                    let _ =
                        GdipAddPathLine(path, back_x + px, back_y + py, back_x - px, back_y - py);
                    let _ = GdipClosePathFigure(path);
                    let mut brush: *mut GpSolidFill = std::ptr::null_mut();
                    if GdipCreateSolidFill(path_col, &mut brush) == Status(0) && !brush.is_null() {
                        let _ = GdipFillPath(g, brush as *mut GpBrush, path);
                        let _ = GdipDeleteBrush(brush as *mut GpBrush);
                    }
                    let _ = GdipDeletePath(path);
                }
            }

            // Faint small destination pip at `meet_uv` where this marching wave will clash/stop
            let (mx, my) = uv_to_px(w.meet_uv);
            draw_ring(
                g,
                mx,
                my,
                (2.2 * s).clamp(1.8, 4.2),
                argb(scaled_alpha(75, alpha_mul), 251, 146, 60),
                argb(scaled_alpha(140, alpha_mul), 253, 186, 116),
                (1.0 * s).max(0.9),
                None,
            );

            // Crisp glowing pip at the wave's live simulated position along the spline
            let (wx, wy) = uv_to_px(w.uv);
            let pip_r = (3.3 * s).clamp(2.6, 6.2);
            let fill_col = if w.is_flagbearer {
                argb(scaled_alpha(230, alpha_mul), 250, 204, 21)
            } else {
                argb(scaled_alpha(225, alpha_mul), 249, 115, 22)
            };
            let rim_col = if w.is_flagbearer {
                argb(scaled_alpha(245, alpha_mul), 254, 249, 195)
            } else {
                shadow_col
            };
            draw_ring(
                g,
                wx,
                wy,
                pip_r,
                fill_col,
                rim_col,
                (1.3 * s).max(1.1),
                None,
            );
        } else {
            // Active clashing wave: compact translucent amber ring
            let (wx, wy) = uv_to_px(w.uv);
            let r = (3.6 * s).clamp(2.8, 6.8);
            draw_ring(
                g,
                wx,
                wy,
                r,
                argb(scaled_alpha(65, alpha_mul), 251, 191, 36),
                argb(scaled_alpha(190, alpha_mul), 251, 191, 36),
                (1.2 * s).max(1.0),
                None,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_farm_route_on_minimap(
    g: *mut GpGraphics,
    family: *const GpFontFamily,
    route: &FarmRoutePlan,
    self_uv: Option<[f32; 2]>,
    map_x0: f32,
    map_y0: f32,
    map_w: f32,
    map_h: f32,
    s: f32,
    alpha_mul: f32,
    outline_col: u32,
    outline_w: f32,
) {
    let uv_to_px = |uv: [f32; 2]| -> (f32, f32) {
        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(uv[0], uv[1]);
        (
            map_x0 + bu.clamp(0.03, 0.97) * map_w,
            map_y0 + bv.clamp(0.03, 0.97) * map_h,
        )
    };

    let next_min_dash = [4.0f32, 2.5f32];
    let gate_dash = [2.2f32, 2.2f32];
    let seg_shadow = argb(scaled_alpha(195, alpha_mul), 6, 10, 18);

    // 1. Draw connecting legs first so numbered step badges stay crisp on top
    let mut prev_pt = self_uv.map(uv_to_px);
    for (idx, step) in route.steps.iter().take(5).enumerate() {
        let dst = uv_to_px(step.uv);
        let is_first = idx == 0;
        let seg_w = if is_first {
            (2.4 * s).max(2.0)
        } else {
            (1.7 * s).max(1.4)
        };
        let seg_alpha = if is_first {
            235
        } else if idx == 1 {
            195
        } else {
            155
        };
        let seg_col = if step.via_tp {
            argb(scaled_alpha(seg_alpha, alpha_mul), 192, 132, 252)
        } else if step.via_twin_gate {
            argb(scaled_alpha(seg_alpha, alpha_mul), 56, 189, 248)
        } else if step.is_next_minute {
            argb(
                scaled_alpha(seg_alpha.saturating_sub(25), alpha_mul),
                148,
                226,
                213,
            )
        } else if step.kind == FarmStepKind::LaneWave {
            argb(scaled_alpha(seg_alpha, alpha_mul), 251, 191, 36)
        } else if matches!(
            step.kind,
            FarmStepKind::AncientCamp | FarmStepKind::StackCamp
        ) {
            argb(scaled_alpha(seg_alpha, alpha_mul), 251, 146, 60)
        } else {
            argb(scaled_alpha(seg_alpha, alpha_mul), 52, 211, 153)
        };

        if let Some((px, py)) = prev_pt {
            if step.via_tp {
                let tp_col = argb(scaled_alpha(235, alpha_mul), 192, 132, 252);
                if let Some(t_uv) = step.tp_tower_uv {
                    let tp_pt = uv_to_px(t_uv);
                    draw_route_segment(
                        g,
                        px,
                        py,
                        tp_pt.0,
                        tp_pt.1,
                        argb(scaled_alpha(175, alpha_mul), 192, 132, 252),
                        seg_shadow,
                        (1.5 * s).max(1.2),
                        Some(&gate_dash),
                        true,
                        s,
                    );
                    let tr = (4.6 * s).max(3.8);
                    draw_ring(
                        g,
                        tp_pt.0,
                        tp_pt.1,
                        tr,
                        argb(scaled_alpha(105, alpha_mul), 88, 28, 135),
                        tp_col,
                        1.5 * s,
                        None,
                    );
                    draw_route_segment(
                        g, tp_pt.0, tp_pt.1, dst.0, dst.1, seg_col, seg_shadow, seg_w, None, true,
                        s,
                    );
                } else {
                    draw_route_segment(
                        g,
                        px,
                        py,
                        dst.0,
                        dst.1,
                        tp_col,
                        seg_shadow,
                        seg_w,
                        Some(&gate_dash),
                        true,
                        s,
                    );
                }
            } else if step.via_twin_gate {
                if let Some((g_in_uv, g_out_uv)) = step.twin_gate_uvs {
                    let g_in = uv_to_px(g_in_uv);
                    let g_out = uv_to_px(g_out_uv);
                    let gate_col = argb(scaled_alpha(230, alpha_mul), 56, 189, 248);
                    draw_route_segment(
                        g, px, py, g_in.0, g_in.1, gate_col, seg_shadow, seg_w, None, true, s,
                    );
                    draw_route_segment(
                        g,
                        g_in.0,
                        g_in.1,
                        g_out.0,
                        g_out.1,
                        argb(scaled_alpha(150, alpha_mul), 56, 189, 248),
                        seg_shadow,
                        (1.2 * s).max(1.0),
                        Some(&gate_dash),
                        false,
                        s,
                    );
                    draw_route_segment(
                        g, g_out.0, g_out.1, dst.0, dst.1, seg_col, seg_shadow, seg_w, None, true,
                        s,
                    );
                    let gr = (4.2 * s).max(3.5);
                    draw_ring(
                        g,
                        g_in.0,
                        g_in.1,
                        gr,
                        argb(scaled_alpha(95, alpha_mul), 14, 116, 144),
                        gate_col,
                        1.4 * s,
                        None,
                    );
                    draw_ring(
                        g,
                        g_out.0,
                        g_out.1,
                        gr,
                        argb(scaled_alpha(95, alpha_mul), 14, 116, 144),
                        gate_col,
                        1.4 * s,
                        None,
                    );
                } else {
                    draw_route_segment(
                        g,
                        px,
                        py,
                        dst.0,
                        dst.1,
                        seg_col,
                        seg_shadow,
                        seg_w,
                        Some(&gate_dash),
                        true,
                        s,
                    );
                }
            } else {
                let dash = if step.is_next_minute {
                    Some(&next_min_dash[..])
                } else {
                    None
                };
                draw_route_segment(
                    g, px, py, dst.0, dst.1, seg_col, seg_shadow, seg_w, dash, true, s,
                );
            }
        }
        prev_pt = Some(dst);
    }

    // 2. Draw numbered step badges `1 -> 2 -> 3 -> 4 -> 5`
    for (idx, step) in route.steps.iter().take(5).enumerate() {
        let (cx, cy) = uv_to_px(step.uv);
        let is_first = idx == 0;
        let r = if is_first {
            (6.8 * s).clamp(5.5, 14.0)
        } else {
            (5.5 * s).clamp(4.5, 11.5)
        };
        let (stroke_rgb, num_rgb) = match step.kind {
            FarmStepKind::LaneWave => ((251, 191, 36), (254, 243, 199)),
            FarmStepKind::NeutralCamp => ((52, 211, 153), (209, 250, 229)),
            FarmStepKind::AncientCamp => ((251, 146, 60), (255, 237, 213)),
            FarmStepKind::StackCamp => ((245, 158, 11), (254, 240, 138)),
            FarmStepKind::Objective => ((56, 189, 248), (224, 242, 254)),
        };
        let fill_a = if step.is_next_minute { 175 } else { 225 };
        let stroke_a = if is_first {
            250
        } else if step.is_next_minute {
            190
        } else {
            228
        };
        let badge_dash = if step.is_next_minute {
            Some(&[2.4f32, 1.8f32][..])
        } else {
            None
        };
        draw_ring(
            g,
            cx,
            cy,
            r,
            argb(scaled_alpha(fill_a, alpha_mul), 10, 15, 26),
            argb(
                scaled_alpha(stroke_a, alpha_mul),
                stroke_rgb.0,
                stroke_rgb.1,
                stroke_rgb.2,
            ),
            if is_first {
                (2.0 * s).max(1.6)
            } else {
                (1.5 * s).max(1.2)
            },
            badge_dash,
        );

        let num_str = step.step_index.to_string();
        draw_text_rect(
            g,
            family,
            &num_str,
            if is_first { 8.6 * s } else { 7.4 * s },
            true,
            argb(
                scaled_alpha(252, alpha_mul),
                num_rgb.0,
                num_rgb.1,
                num_rgb.2,
            ),
            RectF {
                X: cx - r,
                Y: cy - r,
                Width: r * 2.0,
                Height: r * 2.0,
            },
            1,
        );

        // Crisp micro-tag on Step 1 (or any Stack step) so the player reads intent at a glance
        let micro_tag: Option<String> = if is_first {
            if let Some(pull_s) = step.stack_second {
                Some(format!("屯:{pull_s}"))
            } else if step.via_tp {
                if step.label_zh.starts_with("TP") {
                    Some(step.label_zh.clone())
                } else {
                    Some(format!("TP→{}", step.label_zh))
                }
            } else if step.via_twin_gate {
                Some(format!("门→{}", step.label_zh))
            } else {
                Some(step.label_zh.clone())
            }
        } else {
            step.stack_second.map(|pull_s| format!("屯:{pull_s}"))
        };

        if let Some(tag) = micro_tag {
            let lbl_sz = (8.8 * s).max(8.5);
            let lbl_w =
                ((tag.chars().count() as f32) * 8.4 * s + 10.0 * s).clamp(32.0 * s, 86.0 * s);
            let lbl_h = lbl_sz * 1.32;
            let lbl_x =
                (cx - lbl_w * 0.5).clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
            let lbl_y = if cy - r - lbl_h >= map_y0 + 1.0 {
                cy - r - lbl_h
            } else {
                (cy + r + 1.0).min(map_y0 + map_h - lbl_h)
            };
            draw_outlined_map_label(
                g,
                family,
                &tag,
                lbl_sz,
                argb(
                    scaled_alpha(248, alpha_mul),
                    num_rgb.0,
                    num_rgb.1,
                    num_rgb.2,
                ),
                outline_col,
                outline_w * 0.85,
                RectF {
                    X: lbl_x,
                    Y: lbl_y,
                    Width: lbl_w,
                    Height: lbl_h,
                },
                1,
            );
        }
    }
}

unsafe fn create_ui_font_family() -> *mut GpFontFamily {
    for name in [
        w!("Microsoft YaHei UI"),
        w!("Microsoft YaHei"),
        w!("Segoe UI"),
    ] {
        let mut fam: *mut GpFontFamily = std::ptr::null_mut();
        if GdipCreateFontFamilyFromName(name, std::ptr::null_mut(), &mut fam) == Status(0)
            && !fam.is_null()
        {
            return fam;
        }
    }
    std::ptr::null_mut()
}

unsafe fn draw_cached_icon(
    g: *mut GpGraphics,
    icon: &CachedHeroIcon,
    alive: bool,
    x: f32,
    y: f32,
    size: f32,
) {
    let bytes = if alive {
        &icon.alive_pargb
    } else {
        &icon.dead_pargb
    };
    let mut ibmp: *mut GpBitmap = std::ptr::null_mut();
    if GdipCreateBitmapFromScan0(
        icon.w,
        icon.h,
        icon.w * 4,
        PIXEL_FORMAT_32BPP_PARGB,
        Some(bytes.as_ptr()),
        &mut ibmp,
    ) == Status(0)
        && !ibmp.is_null()
    {
        let _ = GdipSetInterpolationMode(g, InterpolationModeHighQualityBicubic);
        let _ = GdipDrawImageRect(g, ibmp as *mut GpImage, x, y, size, size);
        let _ = GdipDisposeImage(ibmp as *mut GpImage);
    }
}

/// Draws the pre-blurred semi-transparent ghosted hero avatar centered at `(cx, cy)` with extra
/// dynamic opacity scaling `alpha_scale` (`0.2..=1.0`) for staleness fade & overlay opacity.
unsafe fn draw_ghosted_hero_icon(
    g: *mut GpGraphics,
    icon: &CachedHeroIcon,
    cx: f32,
    cy: f32,
    face_size: f32,
    alpha_scale: f32,
) {
    let mul = alpha_scale.clamp(0.15, 1.0);
    let mut scaled = Vec::with_capacity(icon.ghost_pargb.len());
    for &b in &icon.ghost_pargb {
        scaled.push(((b as f32) * mul).round().clamp(0.0, 255.0) as u8);
    }
    let draw_w = face_size * (icon.ghost_w as f32 / icon.w.max(1) as f32);
    let draw_h = face_size * (icon.ghost_h as f32 / icon.h.max(1) as f32);
    let mut ibmp: *mut GpBitmap = std::ptr::null_mut();
    if GdipCreateBitmapFromScan0(
        icon.ghost_w,
        icon.ghost_h,
        icon.ghost_w * 4,
        PIXEL_FORMAT_32BPP_PARGB,
        Some(scaled.as_ptr()),
        &mut ibmp,
    ) == Status(0)
        && !ibmp.is_null()
    {
        let _ = GdipSetInterpolationMode(g, InterpolationModeHighQualityBicubic);
        let _ = GdipDrawImageRect(
            g,
            ibmp as *mut GpImage,
            cx - draw_w * 0.5,
            cy - draw_h * 0.5,
            draw_w,
            draw_h,
        );
        let _ = GdipDisposeImage(ibmp as *mut GpImage);
    }
}

/// Core pure-buffer renderer (also unit-tested directly without creating an OS window!).
fn render_into_pargb_buffer(
    buf_ptr: *mut u8,
    layout: OverlayLayout,
    snap: &TacticalSnapshotPayload,
    map_overlay_opacity: f32,
    selected_enemy_id: Option<u32>,
    icon_cache: &HashMap<u32, Option<CachedHeroIcon>>,
) -> Vec<HitRegion> {
    let mut regions = Vec::new();
    let w = layout.win_w as i32;
    let h = layout.win_h as i32;
    let stride = w * 4;
    let s = layout.ui_scale;
    let alpha_mul = map_overlay_opacity.clamp(0.2, 1.0);

    unsafe {
        let mut bmp: *mut GpBitmap = std::ptr::null_mut();
        if GdipCreateBitmapFromScan0(
            w,
            h,
            stride,
            PIXEL_FORMAT_32BPP_PARGB,
            Some(buf_ptr as *const u8),
            &mut bmp,
        ) != Status(0)
            || bmp.is_null()
        {
            return regions;
        }

        let mut g: *mut GpGraphics = std::ptr::null_mut();
        if GdipGetImageGraphicsContext(bmp as *mut GpImage, &mut g) != Status(0) || g.is_null() {
            let _ = GdipDisposeImage(bmp as *mut GpImage);
            return regions;
        }

        // 1. Clear ENTIRE canvas to 100% transparent (A=0, R=0, G=0, B=0)
        let _ = GdipGraphicsClear(g, 0x0000_0000);
        let _ = GdipSetSmoothingMode(g, SmoothingModeAntiAlias);
        let _ = GdipSetTextRenderingHint(g, TextRenderingHintAntiAliasGridFit);
        let _ = GdipSetPixelOffsetMode(g, PixelOffsetModeHighQuality);

        let family = create_ui_font_family();

        // ====================================================================
        // 2. Top Edge Compact Intel Strip (docked immediately ABOVE minimap)
        // ====================================================================
        if layout.strip_h >= 40 {
            let pad = (3.0 * s).round();
            let box_w = (layout.win_w as f32 - pad * 2.0).max(120.0);
            let box_h = (layout.strip_box_h as f32).min((layout.strip_h as f32) - pad);
            let box_x = pad;
            let box_y = (layout.strip_h as f32 - box_h - layout.gap as f32).max(0.0);

            let unlocked = !snap.click_through;
            let (bg_col, border_col) = if snap.smoke_risk == RiskLevel::Critical {
                (argb(232, 42, 10, 16), argb(240, 239, 68, 68))
            } else if unlocked {
                (argb(226, 9, 14, 24), argb(235, 56, 189, 248))
            } else if snap.smoke_risk == RiskLevel::Danger {
                (argb(220, 26, 16, 10), argb(220, 245, 158, 11))
            } else {
                (argb(208, 9, 13, 21), argb(95, 148, 163, 184))
            };

            fill_and_stroke_round_rect(
                g,
                box_x,
                box_y,
                box_w,
                box_h,
                5.5 * s,
                bg_col,
                Some((border_col, (1.1 * s).max(1.0))),
            );

            // --- Optional Quick-Toggle Item Bar (ONLY when unlocked + enemy clicked) ---
            if unlocked {
                if let Some(sel_id) = selected_enemy_id {
                    if let Some(enemy) = snap.enemies.iter().find(|e| e.hero_id == sel_id) {
                        let qb_h = layout.quick_bar_h as f32;
                        let qb_y = (box_y - qb_h - layout.gap as f32).max(1.0);
                        if qb_y + qb_h <= box_y {
                            fill_and_stroke_round_rect(
                                g,
                                box_x,
                                qb_y,
                                box_w,
                                qb_h,
                                4.5 * s,
                                argb(242, 15, 23, 42),
                                Some((argb(210, 56, 189, 248), (1.0 * s).max(1.0))),
                            );

                            let confirmed: Vec<&str> = enemy
                                .item_badges
                                .iter()
                                .filter(|b| b.state == "confirmed")
                                .map(|b| b.slug.as_str())
                                .collect();

                            let inner_pad = 4.0 * s;
                            let close_w = 18.0 * s;
                            let btn_gap = 2.5 * s;
                            let btn_h = (qb_h - 6.0 * s).max(14.0);
                            let btn_y = qb_y + (qb_h - btn_h) * 0.5;
                            let mut start_x = box_x + inner_pad;
                            if let Some(Some(ic)) = icon_cache.get(&sel_id) {
                                let ic_sz = (qb_h - 6.0 * s).clamp(14.0 * s, 22.0 * s);
                                let ic_y = qb_y + (qb_h - ic_sz) * 0.5;
                                draw_cached_icon(g, ic, enemy.alive, start_x, ic_y, ic_sz);
                                start_x += ic_sz + 3.5 * s;
                            }
                            let avail_w =
                                (box_x + box_w - inner_pad - close_w - btn_gap - start_x).max(80.0);
                            let btn_w = (avail_w - btn_gap * (QUICK_ITEMS.len() as f32 - 1.0))
                                / (QUICK_ITEMS.len() as f32);

                            for (idx, &(slug, label)) in QUICK_ITEMS.iter().enumerate() {
                                let bx = start_x + idx as f32 * (btn_w + btn_gap);
                                let is_act = confirmed.contains(&slug);
                                let (bfill, bstroke, btxt) = if is_act {
                                    (
                                        argb(220, 185, 28, 28),
                                        argb(245, 248, 113, 113),
                                        argb(255, 255, 255, 255),
                                    )
                                } else {
                                    (
                                        argb(225, 30, 41, 59),
                                        argb(120, 148, 163, 184),
                                        argb(240, 226, 232, 240),
                                    )
                                };
                                fill_and_stroke_round_rect(
                                    g,
                                    bx,
                                    btn_y,
                                    btn_w,
                                    btn_h,
                                    3.0 * s,
                                    bfill,
                                    Some((bstroke, 1.0)),
                                );
                                draw_text_rect(
                                    g,
                                    family,
                                    label,
                                    9.0 * s,
                                    is_act,
                                    btxt,
                                    RectF {
                                        X: bx,
                                        Y: btn_y,
                                        Width: btn_w,
                                        Height: btn_h,
                                    },
                                    1,
                                );
                                regions.push(HitRegion {
                                    x: bx,
                                    y: btn_y,
                                    w: btn_w,
                                    h: btn_h,
                                    action: HitAction::ToggleItem {
                                        hero_id: sel_id,
                                        slug,
                                    },
                                });
                            }

                            // Close "×" button
                            let cx_btn = box_x + box_w - inner_pad - close_w;
                            fill_and_stroke_round_rect(
                                g,
                                cx_btn,
                                btn_y,
                                close_w,
                                btn_h,
                                3.0 * s,
                                argb(220, 30, 41, 59),
                                Some((argb(120, 148, 163, 184), 1.0)),
                            );
                            draw_text_rect(
                                g,
                                family,
                                "×",
                                10.5 * s,
                                true,
                                argb(240, 226, 232, 240),
                                RectF {
                                    X: cx_btn,
                                    Y: btn_y,
                                    Width: close_w,
                                    Height: btn_h,
                                },
                                1,
                            );
                            regions.push(HitRegion {
                                x: cx_btn,
                                y: btn_y,
                                w: close_w,
                                h: btn_h,
                                action: HitAction::CloseQuickBar,
                            });
                        }
                    }
                }
            }

            // --- Strip Row 1: Mode Pill + Optional Smoke Alert + Summary + Lock Hint ---
            let pad_x = 5.0 * s;
            let pad_y = 3.5 * s;
            let row1_h = (box_h * 0.36).max(16.0 * s);
            let row1_y = box_y + pad_y;
            let mut cur_x = box_x + pad_x;

            let (mode_txt, mode_bg, mode_bd, mode_fg) = match snap.mode {
                TacticalHudMode::Hunt => (
                    "进攻",
                    argb(85, 245, 158, 11),
                    argb(210, 251, 191, 36),
                    argb(255, 253, 230, 138),
                ),
                _ => (
                    "发育",
                    argb(85, 16, 185, 129),
                    argb(210, 52, 211, 153),
                    argb(255, 110, 231, 183),
                ),
            };
            let pill_w = 30.0 * s;
            let pill_h = (row1_h - 2.0 * s).max(13.0 * s);
            let pill_y = row1_y + (row1_h - pill_h) * 0.5;
            fill_and_stroke_round_rect(
                g,
                cur_x,
                pill_y,
                pill_w,
                pill_h,
                3.5 * s,
                mode_bg,
                Some((mode_bd, 1.0)),
            );
            draw_text_rect(
                g,
                family,
                mode_txt,
                9.2 * s,
                true,
                mode_fg,
                RectF {
                    X: cur_x,
                    Y: pill_y,
                    Width: pill_w,
                    Height: pill_h,
                },
                1,
            );
            regions.push(HitRegion {
                x: cur_x,
                y: pill_y,
                w: pill_w,
                h: pill_h,
                action: HitAction::CycleMode,
            });
            cur_x += pill_w + 4.0 * s;

            let has_smoke_alert = !snap.global_alerts.is_empty()
                && matches!(snap.smoke_risk, RiskLevel::Critical | RiskLevel::Danger);
            if has_smoke_alert {
                let alert_txt = if snap.smoke_risk == RiskLevel::Critical {
                    "⚠高危雾"
                } else {
                    "⚠疑开雾"
                };
                let aw = 46.0 * s;
                fill_and_stroke_round_rect(
                    g,
                    cur_x,
                    pill_y,
                    aw,
                    pill_h,
                    3.5 * s,
                    argb(232, 220, 38, 38),
                    None,
                );
                draw_text_rect(
                    g,
                    family,
                    alert_txt,
                    8.8 * s,
                    true,
                    argb(255, 255, 255, 255),
                    RectF {
                        X: cur_x,
                        Y: pill_y,
                        Width: aw,
                        Height: pill_h,
                    },
                    1,
                );
                cur_x += aw + 4.0 * s;
            }

            let right_w = if unlocked { 36.0 * s } else { 22.0 * s };
            let right_x = box_x + box_w - pad_x - right_w;
            if unlocked {
                draw_text_rect(
                    g,
                    family,
                    "已解锁",
                    8.5 * s,
                    true,
                    argb(245, 56, 189, 248),
                    RectF {
                        X: right_x,
                        Y: row1_y,
                        Width: right_w,
                        Height: row1_h,
                    },
                    2,
                );
            } else {
                draw_text_rect(
                    g,
                    family,
                    "F6",
                    8.0 * s,
                    false,
                    argb(135, 148, 163, 184),
                    RectF {
                        X: right_x,
                        Y: row1_y,
                        Width: right_w,
                        Height: row1_h,
                    },
                    2,
                );
            }

            let summary_w = (right_x - cur_x - 3.0 * s).max(20.0);
            let summary_str = if has_smoke_alert {
                snap.global_alerts[0].detail.as_str()
            } else if !snap.summary_line.is_empty() {
                snap.summary_line.as_str()
            } else {
                "7.42a 局内态势监控中"
            };
            draw_text_rect(
                g,
                family,
                summary_str,
                9.5 * s,
                false,
                argb(242, 226, 232, 240),
                RectF {
                    X: cur_x,
                    Y: row1_y,
                    Width: summary_w,
                    Height: row1_h,
                },
                0,
            );

            // --- Strip Row 2: 5 Ultra-Compact Enemy Cards ---
            let row2_y = row1_y + row1_h + 2.5 * s;
            let row2_h = (box_y + box_h - pad_y - row2_y).max(20.0 * s);
            let card_gap = 3.0 * s;
            let cols = 5usize;
            let card_w = (box_w - pad_x * 2.0 - card_gap * (cols as f32 - 1.0)) / (cols as f32);

            for (i, enemy) in snap.enemies.iter().take(5).enumerate() {
                let cx = box_x + pad_x + i as f32 * (card_w + card_gap);
                let is_selected = unlocked && selected_enemy_id == Some(enemy.hero_id);
                let card_bg = if !enemy.alive {
                    argb(120, 15, 20, 32)
                } else if is_selected {
                    argb(225, 22, 46, 74)
                } else {
                    argb(198, 22, 30, 46)
                };
                let card_bd = if is_selected {
                    argb(245, 56, 189, 248)
                } else if enemy.needs_inspect {
                    argb(220, 251, 191, 36)
                } else if enemy.alive && !enemy.visible_now && enemy.missing_secs >= 8 {
                    argb(185, 239, 68, 68)
                } else {
                    argb(85, 100, 116, 139)
                };

                fill_and_stroke_round_rect(
                    g,
                    cx,
                    row2_y,
                    card_w,
                    row2_h,
                    3.5 * s,
                    card_bg,
                    Some((card_bd, 1.0)),
                );

                // Top sub-row: Hero minimap icon (crisp, zero truncation!) + status timer
                let sub1_h = row2_h * 0.56;
                let (timer_txt, timer_col) = if !enemy.alive {
                    ("亡".to_string(), argb(175, 148, 163, 184))
                } else if enemy.visible_now {
                    ("见".to_string(), argb(250, 74, 222, 128))
                } else if !enemy.ever_seen {
                    ("未见".to_string(), argb(190, 148, 163, 184))
                } else {
                    (format!("{}s", enemy.missing_secs), argb(250, 248, 113, 113))
                };

                if let Some(Some(icon)) = icon_cache.get(&enemy.hero_id) {
                    let icon_sz = (sub1_h - 1.5 * s).clamp(13.0 * s, 20.0 * s);
                    let ix = cx + 2.5 * s;
                    let iy = row2_y + (sub1_h - icon_sz) * 0.5 + 0.5 * s;
                    draw_cached_icon(g, icon, enemy.alive, ix, iy, icon_sz);

                    let tx = ix + icon_sz + 1.5 * s;
                    let tw = (cx + card_w - 2.0 * s - tx).max(14.0 * s);
                    draw_text_rect(
                        g,
                        family,
                        &timer_txt,
                        8.4 * s,
                        true,
                        timer_col,
                        RectF {
                            X: tx,
                            Y: row2_y + 1.0 * s,
                            Width: tw,
                            Height: sub1_h,
                        },
                        2,
                    );
                } else {
                    // Fallback to short text only if minimap icon is unavailable on disk
                    let timer_w = 19.0 * s;
                    let name_col = if enemy.alive {
                        argb(245, 248, 250, 252)
                    } else {
                        argb(135, 148, 163, 184)
                    };
                    draw_text_rect(
                        g,
                        family,
                        &enemy.hero_name,
                        8.5 * s,
                        true,
                        name_col,
                        RectF {
                            X: cx + 2.5 * s,
                            Y: row2_y + 1.0 * s,
                            Width: (card_w - timer_w - 3.5 * s).max(12.0),
                            Height: sub1_h,
                        },
                        0,
                    );
                    draw_text_rect(
                        g,
                        family,
                        &timer_txt,
                        8.0 * s,
                        true,
                        timer_col,
                        RectF {
                            X: cx + card_w - timer_w - 2.0 * s,
                            Y: row2_y + 1.0 * s,
                            Width: timer_w,
                            Height: sub1_h,
                        },
                        2,
                    );
                }

                // Bottom sub-row: optional `查` + up to 2 compact item badges
                let sub2_y = row2_y + sub1_h;
                let sub2_h = (row2_h - sub1_h - 2.0 * s).max(9.0 * s);
                let mut bx = cx + 2.5 * s;
                let max_bx = cx + card_w - 2.0 * s;

                if enemy.needs_inspect {
                    let iw = 13.0 * s;
                    if bx + iw <= max_bx {
                        fill_and_stroke_round_rect(
                            g,
                            bx,
                            sub2_y + 1.0 * s,
                            iw,
                            (sub2_h - 1.5 * s).max(8.0 * s),
                            2.0 * s,
                            argb(235, 245, 158, 11),
                            None,
                        );
                        draw_text_rect(
                            g,
                            family,
                            "查",
                            7.4 * s,
                            true,
                            argb(255, 17, 24, 39),
                            RectF {
                                X: bx,
                                Y: sub2_y + 0.5 * s,
                                Width: iw,
                                Height: sub2_h,
                            },
                            1,
                        );
                        bx += iw + 2.0 * s;
                    }
                }

                for badge in enemy.item_badges.iter().take(2) {
                    let suf = match badge.state.as_str() {
                        "confirmed" => "✓",
                        "omen" => "⏳",
                        _ => "?",
                    };
                    let lbl = format!("{}{}", badge.zh_short, suf);
                    let bw = ((lbl.chars().count() as f32) * 6.8 * s + 4.0 * s).min(max_bx - bx);
                    if bw < 11.0 * s {
                        break;
                    }
                    let (bfill, bstroke, bfg) = match badge.state.as_str() {
                        "confirmed" => (
                            argb(120, 239, 68, 68),
                            argb(200, 248, 113, 113),
                            argb(255, 254, 202, 202),
                        ),
                        "omen" => (
                            argb(90, 245, 158, 11),
                            argb(195, 251, 191, 36),
                            argb(255, 253, 230, 138),
                        ),
                        _ => (
                            argb(55, 148, 163, 184),
                            argb(120, 148, 163, 184),
                            argb(225, 203, 213, 225),
                        ),
                    };
                    fill_and_stroke_round_rect(
                        g,
                        bx,
                        sub2_y + 1.0 * s,
                        bw,
                        (sub2_h - 1.5 * s).max(8.0 * s),
                        2.0 * s,
                        bfill,
                        Some((bstroke, 0.85)),
                    );
                    draw_text_rect(
                        g,
                        family,
                        &lbl,
                        7.2 * s,
                        badge.state == "confirmed",
                        bfg,
                        RectF {
                            X: bx,
                            Y: sub2_y + 0.5 * s,
                            Width: bw,
                            Height: sub2_h,
                        },
                        1,
                    );
                    bx += bw + 2.0 * s;
                }

                regions.push(HitRegion {
                    x: cx,
                    y: row2_y,
                    w: card_w,
                    h: row2_h,
                    action: HitAction::SelectEnemy(enemy.hero_id),
                });
            }
        }

        // ====================================================================
        // 3. Bottom 1:1 Minimap-Coincident Transparent Vector Overlay
        //    (Background remains 100% untouched ARGB(0,0,0,0)!)
        // ====================================================================
        let map_x0 = 0.0f32;
        let map_y0 = layout.strip_h as f32;
        let map_w = layout.map_w as f32;
        let map_h = layout.map_h as f32;

        let zones_by_id: HashMap<_, &ZoneDecisionState> =
            snap.zones.iter().map(|z| (z.zone_id, z)).collect();

        let ring_stroke = (2.1 * s).max(1.8);
        let label_size = (10.5 * s).max(10.0);
        let outline_w = (2.2 * s).max(1.8);
        let outline_col = argb(235, 6, 10, 18);

        match snap.mode {
            TacticalHudMode::Farm => {
                // Draw deterministic 7.42a enemy waves marching down from enemy highground first
                // so numbered route steps remain crisp on top.
                draw_simulated_enemy_waves_on_minimap(
                    g,
                    &snap.simulated_enemy_waves,
                    map_x0,
                    map_y0,
                    map_w,
                    map_h,
                    s,
                    alpha_mul,
                );
                // Upgrade broad green "安全" circles into the concrete 1->2->3->4 farming route
                // whenever a live route is planned; fall back to Top 2 Safe Farm rings otherwise
                // (e.g. while dead / pre-horn / before first GSI hero position).
                if let Some(route) = snap.farm_route.as_ref().filter(|r| !r.steps.is_empty()) {
                    draw_farm_route_on_minimap(
                        g,
                        family,
                        route,
                        snap.self_uv,
                        map_x0,
                        map_y0,
                        map_w,
                        map_h,
                        s,
                        alpha_mul,
                        outline_col,
                        outline_w,
                    );
                } else {
                    // Fallback: Top 2 Safe Farm Zones (hollow emerald outline + whisper-faint tint)
                    for zid in snap.top_safe_farm.iter().take(2) {
                        let Some(z) = zones_by_id.get(zid) else {
                            continue;
                        };
                        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(
                            z.center_uv[0],
                            z.center_uv[1],
                        );
                        let cx = map_x0 + bu.clamp(0.04, 0.96) * map_w;
                        let cy = map_y0 + bv.clamp(0.04, 0.96) * map_h;
                        let r = (z.radius_uv * map_w * 0.78).clamp(11.0 * s, 23.0 * s);
                        draw_ring(
                            g,
                            cx,
                            cy,
                            r,
                            argb(scaled_alpha(22, alpha_mul), 34, 197, 94),
                            argb(scaled_alpha(228, alpha_mul), 74, 222, 128),
                            ring_stroke,
                            None,
                        );
                        let lbl_h = label_size * 1.35;
                        let lbl_y = (cy - r - lbl_h).max(map_y0 + 1.0);
                        draw_outlined_map_label(
                            g,
                            family,
                            "安全",
                            label_size,
                            argb(scaled_alpha(248, alpha_mul), 134, 239, 172),
                            outline_col,
                            outline_w,
                            RectF {
                                X: (cx - 24.0 * s).max(map_x0),
                                Y: lbl_y,
                                Width: 48.0 * s,
                                Height: lbl_h,
                            },
                            1,
                        );
                    }
                }

                // Always keep Top 2 Critical/Danger Zones ("危") dashed crimson outline & smoke alerts!
                let danger_dash = [4.0f32, 2.2f32];
                for zid in snap.top_danger_zones.iter().take(2) {
                    let Some(z) = zones_by_id.get(zid) else {
                        continue;
                    };
                    let [bu, bv] =
                        MapOverviewBounds::overview_uv_to_block_uv(z.center_uv[0], z.center_uv[1]);
                    let cx = map_x0 + bu.clamp(0.04, 0.96) * map_w;
                    let cy = map_y0 + bv.clamp(0.04, 0.96) * map_h;
                    let r = (z.radius_uv * map_w * 0.82).clamp(12.0 * s, 24.0 * s);
                    draw_ring(
                        g,
                        cx,
                        cy,
                        r,
                        argb(scaled_alpha(26, alpha_mul), 239, 68, 68),
                        argb(scaled_alpha(238, alpha_mul), 248, 113, 113),
                        ring_stroke,
                        Some(&danger_dash),
                    );
                    let lbl_h = label_size * 1.35;
                    let lbl_y = (cy - r - lbl_h).max(map_y0 + 1.0);
                    draw_outlined_map_label(
                        g,
                        family,
                        "危",
                        label_size,
                        argb(scaled_alpha(250, alpha_mul), 252, 165, 165),
                        outline_col,
                        outline_w,
                        RectF {
                            X: (cx - 18.0 * s).max(map_x0),
                            Y: lbl_y,
                            Width: 36.0 * s,
                            Height: lbl_h,
                        },
                        1,
                    );
                }
            }
            TacticalHudMode::Hunt => {
                // Top 2 Hunt Targets: dashed amber/orange reticle ring + probability label
                let hunt_dash = [3.5f32, 2.0f32];
                for target in snap.hunt_targets.iter().take(2) {
                    let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(
                        target.primary_uv[0],
                        target.primary_uv[1],
                    );
                    let cx = map_x0 + bu.clamp(0.05, 0.95) * map_w;
                    let cy = map_y0 + bv.clamp(0.05, 0.95) * map_h;
                    let r = 16.0 * s;
                    let stroke_col = if target.counter_gank_risk == RiskLevel::Safe {
                        argb(scaled_alpha(242, alpha_mul), 251, 191, 36)
                    } else {
                        argb(scaled_alpha(234, alpha_mul), 249, 115, 22)
                    };
                    draw_ring(
                        g,
                        cx,
                        cy,
                        r,
                        argb(scaled_alpha(20, alpha_mul), 245, 158, 11),
                        stroke_col,
                        ring_stroke,
                        Some(&hunt_dash),
                    );
                    // NEVER print a fog-prediction "XX%" on a hero who is currently visible in
                    // our vision (or only occluded for 1-2s)! Only true fog predictions (>=3s)
                    // show a percentage.
                    let lbl = if target.visible_now || target.missing_secs < 3 {
                        format!("抓·{}", target.hero_name)
                    } else {
                        let pct = (target.primary_prob * 100.0).round() as i32;
                        format!("{} {}%", target.hero_name, pct)
                    };
                    let lbl_w = 88.0 * s;
                    let lbl_h = label_size * 1.35;
                    let lbl_x = (cx - lbl_w * 0.5).clamp(map_x0, (map_x0 + map_w - lbl_w).max(0.0));
                    let lbl_y = (cy - r - lbl_h).max(map_y0 + 1.0);
                    draw_outlined_map_label(
                        g,
                        family,
                        &lbl,
                        label_size * 0.94,
                        argb(scaled_alpha(250, alpha_mul), 253, 230, 138),
                        outline_col,
                        outline_w,
                        RectF {
                            X: lbl_x,
                            Y: lbl_y,
                            Width: lbl_w,
                            Height: lbl_h,
                        },
                        1,
                    );
                }
            }
            TacticalHudMode::Hidden => {}
        }

        // Fog-only ghosted last-seen hero avatars:
        // Shows a softly blurred, semi-transparent enemy hero icon at the EXACT minimap spot
        // where each missing alive enemy was last seen (`last_seen_uv`).
        // NEVER double-draws over currently visible Dota 2 minimap heroes, dead enemies, or
        // enemies who have never been spotted yet.
        if snap.mode != TacticalHudMode::Hidden {
            let ghost_sz = (map_w * 0.080).clamp(17.0, 42.0);
            let ghost_r = ghost_sz * 0.50;
            let edge_pad = ghost_r + 2.0 * s;

            let mut ghost_entries: Vec<(&crate::tactical_engine::EnemyCardSummary, f32, f32)> =
                Vec::new();
            for enemy in &snap.enemies {
                if !enemy.alive || enemy.visible_now || !enemy.ever_seen {
                    continue;
                }
                let Some(last_uv) = enemy.last_seen_uv else {
                    continue;
                };
                let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(last_uv[0], last_uv[1]);
                let gx = (map_x0 + bu.clamp(0.03, 0.97) * map_w)
                    .clamp(map_x0 + edge_pad, (map_x0 + map_w - edge_pad).max(map_x0));
                let gy = (map_y0 + bv.clamp(0.03, 0.97) * map_h)
                    .clamp(map_y0 + edge_pad, (map_y0 + map_h - edge_pad).max(map_y0));
                ghost_entries.push((enemy, gx, gy));
            }

            // Gently separate overlapping ghosts (e.g. a duo that vanished together or two
            // heroes freshly respawned in fountain) while keeping unclustered ghosts exact.
            let min_sep = ghost_sz * 0.76;
            let mut placed: Vec<(f32, f32)> =
                ghost_entries.iter().map(|&(_, gx, gy)| (gx, gy)).collect();
            for i in 0..placed.len() {
                for j in (i + 1)..placed.len() {
                    let dx = placed[j].0 - placed[i].0;
                    let dy = placed[j].1 - placed[i].1;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist < min_sep {
                        let push = (min_sep - dist) * 0.52;
                        let (ux, uy) = if dist > 0.5 {
                            (dx / dist, dy / dist)
                        } else {
                            let ang = (i as f32) * 1.25 + 0.4;
                            (ang.cos(), ang.sin())
                        };
                        placed[i].0 = (placed[i].0 - ux * push)
                            .clamp(map_x0 + edge_pad, (map_x0 + map_w - edge_pad).max(map_x0));
                        placed[i].1 = (placed[i].1 - uy * push)
                            .clamp(map_y0 + edge_pad, (map_y0 + map_h - edge_pad).max(map_y0));
                        placed[j].0 = (placed[j].0 + ux * push)
                            .clamp(map_x0 + edge_pad, (map_x0 + map_w - edge_pad).max(map_x0));
                        placed[j].1 = (placed[j].1 + uy * push)
                            .clamp(map_y0 + edge_pad, (map_y0 + map_h - edge_pad).max(map_y0));
                    }
                }
            }

            let ghost_dash = [2.6f32, 2.0f32];
            for ((enemy, _, _), (gx, gy)) in ghost_entries.into_iter().zip(placed) {
                // Keep missing heroes' ghosted last-seen avatars persistently clear until their
                // next confirmed appearance (only a subtle gentle tint shift after 20s, never
                // fading away into invisibility!).
                let age_fade = (1.0
                    - ((enemy.missing_secs.saturating_sub(20)) as f32 / 140.0) * 0.14)
                    .clamp(0.86, 1.0);
                let ghost_alpha = (alpha_mul * age_fade).clamp(0.58, 0.96);

                // Subtle dark translucent disc + dashed crimson ghost halo so it can never be
                // mistaken for a solid live Dota 2 minimap icon.
                // When an enemy JUST vanished (`missing_secs <= 6`, e.g., flashed on a Watcher or
                // wave clear), add a thin bright amber outer attention ring so the fleeting info
                // catches the player's eye immediately!
                let is_fresh_ghost = enemy.missing_secs <= 6;
                if is_fresh_ghost {
                    let fresh_fade = (1.0 - (enemy.missing_secs as f32 / 7.5)).clamp(0.32, 1.0);
                    draw_ring(
                        g,
                        gx,
                        gy,
                        ghost_r + 2.3 * s,
                        0,
                        argb(scaled_alpha(232, ghost_alpha * fresh_fade), 251, 191, 36),
                        (1.45 * s).max(1.2),
                        None,
                    );
                }
                draw_ring(
                    g,
                    gx,
                    gy,
                    ghost_r,
                    argb(scaled_alpha(86, ghost_alpha), 8, 12, 22),
                    if is_fresh_ghost {
                        argb(scaled_alpha(222, ghost_alpha), 251, 191, 36)
                    } else {
                        argb(scaled_alpha(196, ghost_alpha), 248, 113, 113)
                    },
                    (1.35 * s).max(1.2),
                    Some(&ghost_dash),
                );

                // Compact pre-disappearance directional chevron on the outer ghost rim (first 18s)
                // showing the captured minimap arrow / exit heading in screen coordinates `(hx, -hy)`.
                if enemy.missing_secs <= 18 && enemy.last_facing_confidence >= 0.30 {
                    if let Some([hx_w, hy_w]) = enemy.last_facing_world {
                        let norm = (hx_w * hx_w + hy_w * hy_w).sqrt();
                        if norm > 1e-4 {
                            let ux = hx_w / norm;
                            let uy = -hy_w / norm; // Dota 2 world +y (North) -> screen -y (Up)
                            let dir_fade = if enemy.missing_secs <= 12 {
                                1.0
                            } else {
                                (1.0 - (enemy.missing_secs - 12) as f32 / 8.0).clamp(0.45, 1.0)
                            };
                            let chev_alpha = (ghost_alpha * dir_fade).clamp(0.35, 0.98);
                            let head_len = (5.2 * s).clamp(4.0, 9.5);
                            let half_w = (3.4 * s).clamp(2.5, 6.0);
                            let r_base = ghost_r + 0.4 * s;
                            let base_x = gx + ux * r_base;
                            let base_y = gy + uy * r_base;
                            let tip_x = gx + ux * (r_base + head_len);
                            let tip_y = gy + uy * (r_base + head_len);
                            let px = -uy * half_w;
                            let py = ux * half_w;

                            let mut path: *mut GpPath = std::ptr::null_mut();
                            if GdipCreatePath(FillModeAlternate, &mut path) == Status(0)
                                && !path.is_null()
                            {
                                let _ =
                                    GdipAddPathLine(path, tip_x, tip_y, base_x + px, base_y + py);
                                let _ = GdipAddPathLine(
                                    path,
                                    base_x + px,
                                    base_y + py,
                                    base_x - px,
                                    base_y - py,
                                );
                                let _ = GdipClosePathFigure(path);

                                let mut out_pen: *mut GpPen = std::ptr::null_mut();
                                if GdipCreatePen1(
                                    argb(scaled_alpha(230, chev_alpha), 6, 10, 18),
                                    (1.6 * s).max(1.3),
                                    UnitPixel,
                                    &mut out_pen,
                                ) == Status(0)
                                    && !out_pen.is_null()
                                {
                                    let _ = GdipDrawPath(g, out_pen, path);
                                    let _ = GdipDeletePen(out_pen);
                                }
                                let mut brush: *mut GpSolidFill = std::ptr::null_mut();
                                if GdipCreateSolidFill(
                                    argb(scaled_alpha(245, chev_alpha), 251, 191, 36),
                                    &mut brush,
                                ) == Status(0)
                                    && !brush.is_null()
                                {
                                    let _ = GdipFillPath(g, brush as *mut GpBrush, path);
                                    let _ = GdipDeleteBrush(brush as *mut GpBrush);
                                }
                                let _ = GdipDeletePath(path);
                            }
                        }
                    }
                }

                if let Some(Some(icon)) = icon_cache.get(&enemy.hero_id) {
                    draw_ghosted_hero_icon(g, icon, gx, gy, ghost_sz, ghost_alpha);
                } else {
                    let short: String = enemy.hero_name.chars().take(2).collect();
                    draw_text_rect(
                        g,
                        family,
                        &short,
                        (7.6 * s).max(7.5),
                        true,
                        argb(scaled_alpha(220, ghost_alpha), 254, 202, 202),
                        RectF {
                            X: gx - ghost_r,
                            Y: gy - ghost_r,
                            Width: ghost_sz,
                            Height: ghost_sz,
                        },
                        1,
                    );
                }

                // Compact missing-time badge tucked cleanly below (or above near bottom edge).
                // Show "刚" right when a brief flash vanishes (`0s`), then `1s..` onward.
                let lbl = if enemy.missing_secs == 0 {
                    "刚".to_string()
                } else {
                    format!("{}s", enemy.missing_secs)
                };
                let lbl_sz = (8.2 * s).max(8.0);
                let lbl_w = 34.0 * s;
                let lbl_h = lbl_sz * 1.28;
                let lbl_x = (gx - lbl_w * 0.5)
                    .clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
                let lbl_y = if gy + ghost_r + lbl_h <= map_y0 + map_h - 1.0 {
                    gy + ghost_r - 1.0 * s
                } else {
                    (gy - ghost_r - lbl_h + 1.0 * s).max(map_y0 + 1.0)
                };
                let lbl_col = if is_fresh_ghost {
                    argb(scaled_alpha(248, ghost_alpha), 254, 240, 138)
                } else {
                    argb(scaled_alpha(236, ghost_alpha), 254, 202, 202)
                };
                draw_outlined_map_label(
                    g,
                    family,
                    &lbl,
                    lbl_sz,
                    lbl_col,
                    outline_col,
                    (1.6 * s).max(1.3),
                    RectF {
                        X: lbl_x,
                        Y: lbl_y,
                        Width: lbl_w,
                        Height: lbl_h,
                    },
                    1,
                );
            }
        }

        if !family.is_null() {
            let _ = GdipDeleteFontFamily(family);
        }
        let _ = GdipDeleteGraphics(g);
        let _ = GdipDisposeImage(bmp as *mut GpImage);
    }

    regions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Side, TARGET_DOTA_PATCH};
    use crate::map_data::TacticalZoneId;
    use crate::tactical_engine::{EnemyCardSummary, EnemyItemBadge};

    #[test]
    fn render_overlay_pixels_preserves_transparent_minimap_background() {
        assert!(ensure_gdiplus_started());
        let layout = OverlayLayout {
            win_x: 0,
            win_y: 1470,
            win_w: 488,
            win_h: 690,
            strip_h: 202,
            strip_box_h: 128,
            quick_bar_h: 56,
            gap: 8,
            map_w: 488,
            map_h: 488,
            ui_scale: 2.0,
        };
        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 720,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: false,
            ally_side: Side::Radiant,
            self_uv: Some([0.3, 0.7]),
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: vec![
                ZoneDecisionState {
                    zone_id: TacticalZoneId::RadiantMainJungle,
                    zh_name: "天辉下野".to_string(),
                    center_uv: [0.35, 0.72],
                    radius_uv: 0.11,
                    danger_score: 0.12,
                    farm_yield_score: 0.85,
                    farm_rec_score: 0.80,
                    risk_level: RiskLevel::Safe,
                    expected_enemies: 0.1,
                    top_threat_hero: None,
                    has_ally_tower: true,
                    has_ally_vision: true,
                    reason_short: "安全".to_string(),
                },
                ZoneDecisionState {
                    zone_id: TacticalZoneId::DireTriangle,
                    zh_name: "夜魇三角".to_string(),
                    center_uv: [0.68, 0.34],
                    radius_uv: 0.11,
                    danger_score: 0.82,
                    farm_yield_score: 0.70,
                    farm_rec_score: 0.10,
                    risk_level: RiskLevel::Critical,
                    expected_enemies: 1.8,
                    top_threat_hero: Some(2),
                    has_ally_tower: false,
                    has_ally_vision: false,
                    reason_short: "高危".to_string(),
                },
            ],
            top_safe_farm: vec![TacticalZoneId::RadiantMainJungle],
            top_danger_zones: vec![TacticalZoneId::DireTriangle],
            hunt_targets: Vec::new(),
            enemies: vec![EnemyCardSummary {
                hero_id: 2,
                hero_name: "斧王".to_string(),
                assigned_pos: 3,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 14,
                last_seen_uv: Some([0.65, 0.35]),
                last_facing_world: Some([-0.707, -0.707]),
                last_facing_confidence: 0.80,
                predicted_zone: TacticalZoneId::DireTriangle,
                predicted_uv: [0.66, 0.36],
                predicted_prob: 0.58,
                needs_inspect: true,
                inspect_hint: Some("查".to_string()),
                item_badges: vec![EnemyItemBadge {
                    slug: "blink".to_string(),
                    zh_short: "跳".to_string(),
                    state: "confirmed".to_string(),
                }],
            }],
            summary_line: "安全发育: 天辉下野 · 警惕: 夜魇三角".to_string(),
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
        };

        let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([220, 60, 40, 255]));
        icons.insert(2, CachedHeroIcon::from_rgba_image(&synth_icon));

        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let regions =
            render_into_pargb_buffer(buf.as_mut_ptr(), layout, &snap, 0.75, Some(2), &icons);

        // 1. Verify hit regions for mode pill, enemy card, quick-toggle items, and close button
        assert!(
            regions.len() >= 9,
            "expected >=9 hit regions, got {}",
            regions.len()
        );

        // 2. Verify minimap area is >90% completely transparent (A == 0), zero white box!
        let mut map_total = 0usize;
        let mut map_transparent = 0usize;
        let mut map_drawn = 0usize;
        for y in layout.strip_h..layout.win_h {
            for x in 0..layout.win_w {
                let idx = ((y * layout.win_w + x) * 4) as usize;
                let a = buf[idx + 3];
                map_total += 1;
                if a == 0 {
                    map_transparent += 1;
                } else {
                    map_drawn += 1;
                }
            }
        }
        let transparent_ratio = map_transparent as f32 / map_total as f32;
        assert!(
            transparent_ratio > 0.90,
            "minimap overlay must stay >90% transparent, got {:.2}%",
            transparent_ratio * 100.0
        );
        assert!(
            map_drawn > 500,
            "expected vector rings/labels drawn on minimap, got {map_drawn} px"
        );
    }

    #[test]
    fn render_farm_route_overlay_draws_route_and_keeps_minimap_mostly_transparent() {
        assert!(ensure_gdiplus_started());
        let layout = OverlayLayout {
            win_x: 0,
            win_y: 1470,
            win_w: 488,
            win_h: 690,
            strip_h: 202,
            strip_box_h: 128,
            quick_bar_h: 56,
            gap: 8,
            map_w: 488,
            map_h: 488,
            ui_scale: 2.0,
        };
        let route = FarmRoutePlan {
            patch: TARGET_DOTA_PATCH.to_string(),
            minute_bucket: 15,
            secs_left_in_minute: 34,
            planned_at_clock: 926,
            total_expected_gold: 615,
            total_expected_xp: 980,
            steps: vec![
                crate::farm_planner::FarmRouteStep {
                    step_index: 1,
                    kind: FarmStepKind::LaneWave,
                    node_key: "lane:2:900".to_string(),
                    label_zh: "下路兵线".to_string(),
                    world_pos: [600.0, -6100.0],
                    uv: [0.53, 0.82],
                    zone_id: TacticalZoneId::RadiantMainJungle,
                    eta_secs: 4.5,
                    clear_secs: 4.0,
                    is_next_minute: false,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    expected_gold: 215.0,
                    expected_xp: 297.0,
                    risk_score: 0.14,
                    stack_second: None,
                },
                crate::farm_planner::FarmRouteStep {
                    step_index: 2,
                    kind: FarmStepKind::NeutralCamp,
                    node_key: "camp:5".to_string(),
                    label_zh: "主野大野".to_string(),
                    world_pos: [-1450.0, -3350.0],
                    uv: [0.42, 0.68],
                    zone_id: TacticalZoneId::RadiantMainJungle,
                    eta_secs: 15.0,
                    clear_secs: 5.5,
                    is_next_minute: false,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    expected_gold: 95.0,
                    expected_xp: 150.0,
                    risk_score: 0.15,
                    stack_second: None,
                },
                crate::farm_planner::FarmRouteStep {
                    step_index: 3,
                    kind: FarmStepKind::AncientCamp,
                    node_key: "camp_next:7".to_string(),
                    label_zh: "三角远古".to_string(),
                    world_pos: [-5024.0, -96.0],
                    uv: [0.23, 0.50],
                    zone_id: TacticalZoneId::RadiantTriangle,
                    eta_secs: 36.0,
                    clear_secs: 7.5,
                    is_next_minute: true,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    expected_gold: 165.0,
                    expected_xp: 314.0,
                    risk_score: 0.12,
                    stack_second: None,
                },
            ],
            summary_short: "剩34s +615g · 下路兵线→主野大野→三角远古".to_string(),
            replan_reason: "初始化路线".to_string(),
            role_style: crate::hero_farm_profile::FarmRoleStyle::SafeCarry,
        };
        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 926,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: Some([0.48, 0.78]),
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: vec![ZoneDecisionState {
                zone_id: TacticalZoneId::DireTriangle,
                zh_name: "夜魇三角".to_string(),
                center_uv: [0.73, 0.50],
                radius_uv: 0.11,
                danger_score: 0.80,
                farm_yield_score: 0.70,
                farm_rec_score: 0.0,
                risk_level: RiskLevel::Critical,
                expected_enemies: 1.5,
                top_threat_hero: None,
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "高危".to_string(),
            }],
            top_safe_farm: Vec::new(),
            top_danger_zones: vec![TacticalZoneId::DireTriangle],
            hunt_targets: Vec::new(),
            enemies: Vec::new(),
            summary_line: "剩34s +615g · 下路兵线→主野大野→三角远古 · 禁:夜魇三角".to_string(),
            farm_route: Some(route),
            simulated_enemy_waves: vec![crate::lane_forecast::SimulatedEnemyWave {
                lane: 1,
                wave_spawn_clock: 900,
                progress_rad_to_dire: 0.72,
                stop_progress_rad_to_dire: 0.48,
                world_pos: [1800.0, 1600.0],
                uv: [0.60, 0.41],
                meet_uv: [0.49, 0.51],
                march_path_uvs: vec![[0.60, 0.41], [0.55, 0.46], [0.49, 0.51]],
                eta_to_meet_secs: 12.0,
                is_clashing: false,
                is_flagbearer: true,
                is_simulated_fog: true,
            }],
        };

        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ =
            render_into_pargb_buffer(buf.as_mut_ptr(), layout, &snap, 0.78, None, &HashMap::new());

        let mut map_total = 0usize;
        let mut map_transparent = 0usize;
        let mut map_drawn = 0usize;
        for y in layout.strip_h..layout.win_h {
            for x in 0..layout.win_w {
                let a = buf[((y * layout.win_w + x) * 4 + 3) as usize];
                map_total += 1;
                if a == 0 {
                    map_transparent += 1;
                } else {
                    map_drawn += 1;
                }
            }
        }
        let transparent_ratio = map_transparent as f32 / map_total as f32;
        assert!(
            transparent_ratio > 0.88,
            "farm route overlay must keep >88% minimap transparent, got {:.2}%",
            transparent_ratio * 100.0
        );
        assert!(
            map_drawn > 1200,
            "expected route polyline, badges, and danger ring drawn, got {map_drawn} px"
        );
    }

    #[test]
    fn render_ghost_avatar_at_last_seen_uv_and_skips_visible_or_dead_enemies() {
        assert!(ensure_gdiplus_started());
        let layout = OverlayLayout {
            win_x: 0,
            win_y: 1470,
            win_w: 488,
            win_h: 690,
            strip_h: 202,
            strip_box_h: 128,
            quick_bar_h: 56,
            gap: 8,
            map_w: 488,
            map_h: 488,
            ui_scale: 2.0,
        };
        let last_uv = [0.28f32, 0.30f32];
        let pred_uv = [0.76f32, 0.76f32];
        let vis_uv = [0.74f32, 0.26f32];
        let dead_uv = [0.26f32, 0.74f32];

        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 800,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: None,
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: Vec::new(),
            top_safe_farm: Vec::new(),
            top_danger_zones: Vec::new(),
            hunt_targets: Vec::new(),
            enemies: vec![
                EnemyCardSummary {
                    hero_id: 2,
                    hero_name: "斧王".to_string(),
                    assigned_pos: 3,
                    alive: true,
                    visible_now: false,
                    ever_seen: true,
                    missing_secs: 14,
                    last_seen_uv: Some(last_uv),
                    last_facing_world: Some([0.0, 1.0]),
                    last_facing_confidence: 0.85,
                    predicted_zone: TacticalZoneId::DireTriangle,
                    predicted_uv: pred_uv,
                    predicted_prob: 0.65,
                    needs_inspect: false,
                    inspect_hint: None,
                    item_badges: Vec::new(),
                },
                EnemyCardSummary {
                    hero_id: 17,
                    hero_name: "蓝猫".to_string(),
                    assigned_pos: 2,
                    alive: true,
                    visible_now: true,
                    ever_seen: true,
                    missing_secs: 0,
                    last_seen_uv: Some(vis_uv),
                    last_facing_world: None,
                    last_facing_confidence: 0.0,
                    predicted_zone: TacticalZoneId::MidRiver,
                    predicted_uv: vis_uv,
                    predicted_prob: 1.0,
                    needs_inspect: false,
                    inspect_hint: None,
                    item_badges: Vec::new(),
                },
                EnemyCardSummary {
                    hero_id: 26,
                    hero_name: "莱恩".to_string(),
                    assigned_pos: 5,
                    alive: false,
                    visible_now: false,
                    ever_seen: true,
                    missing_secs: 0,
                    last_seen_uv: Some(dead_uv),
                    last_facing_world: None,
                    last_facing_confidence: 0.0,
                    predicted_zone: TacticalZoneId::DireBase,
                    predicted_uv: dead_uv,
                    predicted_prob: 0.0,
                    needs_inspect: false,
                    inspect_hint: None,
                    item_badges: Vec::new(),
                },
            ],
            summary_line: "测试虚化头像".to_string(),
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
        };

        let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let mut synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 0]));
        for y in 4..28u32 {
            for x in 4..28u32 {
                synth_icon.put_pixel(x, y, image::Rgba([225, 70, 50, 255]));
            }
        }
        icons.insert(2, CachedHeroIcon::from_rgba_image(&synth_icon));
        icons.insert(17, CachedHeroIcon::from_rgba_image(&synth_icon));
        icons.insert(26, CachedHeroIcon::from_rgba_image(&synth_icon));

        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer(buf.as_mut_ptr(), layout, &snap, 0.80, None, &icons);

        let sample_box = |uv: [f32; 2]| -> (usize, u8) {
            let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(uv[0], uv[1]);
            let cx = (bu * layout.map_w as f32).round() as i32;
            let cy = layout.strip_h as i32 + (bv * layout.map_h as f32).round() as i32;
            let mut non_zero = 0usize;
            let mut max_a = 0u8;
            for dy in -18..=18 {
                for dx in -18..=18 {
                    let x = (cx + dx).clamp(0, layout.win_w as i32 - 1) as u32;
                    let y = (cy + dy).clamp(layout.strip_h as i32, layout.win_h as i32 - 1) as u32;
                    let a = buf[((y * layout.win_w + x) * 4 + 3) as usize];
                    if a > 0 {
                        non_zero += 1;
                        if a > max_a {
                            max_a = a;
                        }
                    }
                }
            }
            (non_zero, max_a)
        };

        let (ghost_px, ghost_max_a) = sample_box(last_uv);
        assert!(
            ghost_px > 400,
            "expected ghosted hero avatar rendered at last_seen_uv, got {ghost_px} px"
        );
        assert!(
            ghost_max_a > 40 && ghost_max_a < 235,
            "ghost avatar must remain semi-transparent/faded, got max_a={ghost_max_a}"
        );

        let (pred_px, _) = sample_box(pred_uv);
        assert_eq!(
            pred_px, 0,
            "ghost must anchor to last_seen_uv, not predicted_uv"
        );
        let (vis_px, _) = sample_box(vis_uv);
        assert_eq!(
            vis_px, 0,
            "must NOT draw ghost over a currently visible enemy"
        );
        let (dead_px, _) = sample_box(dead_uv);
        assert_eq!(dead_px, 0, "must NOT draw ghost for a dead enemy");
    }

    #[test]
    fn render_fresh_zero_sec_flash_ghost_immediately_with_amber_highlight_ring() {
        assert!(ensure_gdiplus_started());
        let layout = OverlayLayout {
            win_x: 0,
            win_y: 1470,
            win_w: 488,
            win_h: 690,
            strip_h: 202,
            strip_box_h: 128,
            quick_bar_h: 56,
            gap: 8,
            map_w: 488,
            map_h: 488,
            ui_scale: 2.0,
        };
        let flash_uv = [0.68f32, 0.32f32];
        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 622,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: None,
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: Vec::new(),
            top_safe_farm: Vec::new(),
            top_danger_zones: Vec::new(),
            hunt_targets: Vec::new(),
            enemies: vec![EnemyCardSummary {
                hero_id: 75,
                hero_name: "沉默术士".to_string(),
                assigned_pos: 5,
                alive: true,
                visible_now: false,
                ever_seen: true,
                missing_secs: 0,
                last_seen_uv: Some(flash_uv),
                last_facing_world: Some([0.0, -1.0]),
                last_facing_confidence: 0.72,
                predicted_zone: TacticalZoneId::DireTriangle,
                predicted_uv: flash_uv,
                predicted_prob: 0.85,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            }],
            summary_line: "瞬间露头虚影测试".to_string(),
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
        };

        let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let mut synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 0]));
        for y in 4..28u32 {
            for x in 4..28u32 {
                synth_icon.put_pixel(x, y, image::Rgba([160, 120, 210, 255]));
            }
        }
        icons.insert(75, CachedHeroIcon::from_rgba_image(&synth_icon));

        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer(buf.as_mut_ptr(), layout, &snap, 0.80, None, &icons);

        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(flash_uv[0], flash_uv[1]);
        let cx = (bu * layout.map_w as f32).round() as i32;
        let cy = layout.strip_h as i32 + (bv * layout.map_h as f32).round() as i32;
        let mut amber_ring_px = 0usize;
        for dy in -28..=28 {
            for dx in -28..=28 {
                let d = ((dx * dx + dy * dy) as f32).sqrt();
                if (20.0..=27.0).contains(&d) {
                    let x = (cx + dx).clamp(0, layout.win_w as i32 - 1) as u32;
                    let y = (cy + dy).clamp(layout.strip_h as i32, layout.win_h as i32 - 1) as u32;
                    let off = ((y * layout.win_w + x) * 4) as usize;
                    let (b, g, r, a) = (buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
                    if a > 40 && r > b.saturating_add(40) && g > b.saturating_add(25) {
                        amber_ring_px += 1;
                    }
                }
            }
        }
        assert!(
            amber_ring_px > 40,
            "fresh 0s flash ghost must display warm amber attention ring, got {amber_ring_px} px"
        );
    }
}
