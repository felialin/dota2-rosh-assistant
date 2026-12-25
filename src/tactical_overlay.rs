//! Hardware-composited Direct2D 1.1 + DirectComposition + DirectWrite tactical minimap overlay.
//!
//! Architecture & UX highlights (visual-only, zero audio):
//! 1. **Zero CPU rasterization & zero `UpdateLayeredWindow` DWM stall**: renders directly on the GPU
//!    into a premultiplied-alpha DXGI Flip-Sequential swapchain (`DXGI_ALPHA_MODE_PREMULTIPLIED`)
//!    bound to a `WS_EX_NOREDIRECTIONBITMAP` popup window via `IDCompositionDevice`.
//! 2. **Crisp 2K/4K HiDPI DirectWrite typography & GPU anti-aliasing**: razor-sharp step badges,
//!    dashed trajectories, and radial-gradient beacons with zero ClearType alpha-fringing.
//! 3. **Quiet safe-state visual de-noising**: near-transparent when safe; highlights ONLY
//!    Short-Horizon **Step 1** (silent radial breathing beacon + bold cased arrow + micro-action),
//!    **Step 2** (clean follow-up), **Next-Minute Anchor** (hollow dashed diamond `⇢`), and
//!    calibrated high-confidence danger zones.
//! 4. **Zero CV feedback loop & kernel-level cross-process click-through**: `WDA_EXCLUDEFROMCAPTURE`
//!    excludes the overlay from screen capture. The DirectComposition visual `HWND` permanently carries
//!    `WS_EX_NOREDIRECTIONBITMAP | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` (on Win32,
//!    `WS_EX_TRANSPARENT` requires `WS_EX_LAYERED` for cross-process mouse pass-through), so the
//!    Dota 2 minimap can NEVER be blocked even while unlocked. When unlocked (`Ctrl+F6`), a separate
//!    invisible hit-catcher `HWND` scoped strictly to the top strip (`y < strip_h`, clipped via
//!    `SetWindowRgn` to active buttons) handles strip clicks without overlapping the minimap.

use crate::capture;
use crate::config::{AppConfig, TacticalHudMode};
use crate::farm_planner::{FarmRoutePlan, FarmStepKind};
use crate::map_data::MapOverviewBounds;
use crate::tactical_engine::{
    RiskLevel, TacticalSnapshotPayload, ThreatTrackKind, ZoneDecisionState,
    ZONE_RISK_CAUTION_MIN, ZONE_RISK_CRITICAL_MIN, ZONE_RISK_DANGER_MIN,
};
use crate::vpk;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use windows::core::{w, Interface, PCWSTR};
use windows::Win32::Foundation::{HINSTANCE, HMODULE, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_FIGURE_BEGIN_FILLED, D2D1_FIGURE_END_CLOSED,
    D2D1_GRADIENT_STOP, D2D1_PIXEL_FORMAT, D2D_RECT_F, D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1Bitmap, ID2D1Bitmap1, ID2D1Device, ID2D1DeviceContext, ID2D1Factory1,
    ID2D1StrokeStyle, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
    D2D1_BITMAP_OPTIONS_TARGET, D2D1_BITMAP_PROPERTIES1, D2D1_BUFFER_PRECISION_8BPC_UNORM,
    D2D1_CAP_STYLE_ROUND, D2D1_COLOR_INTERPOLATION_MODE_STRAIGHT, D2D1_COLOR_SPACE_SRGB,
    D2D1_DASH_STYLE_CUSTOM, D2D1_DEVICE_CONTEXT_OPTIONS_NONE, D2D1_DRAW_TEXT_OPTIONS_CLIP,
    D2D1_ELLIPSE, D2D1_EXTEND_MODE_CLAMP, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_INTERPOLATION_MODE_LINEAR, D2D1_LINE_JOIN_ROUND, D2D1_RADIAL_GRADIENT_BRUSH_PROPERTIES,
    D2D1_ROUNDED_RECT, D2D1_STROKE_STYLE_PROPERTIES1, D2D1_STROKE_TRANSFORM_TYPE_NORMAL,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_10_0, D3D_FEATURE_LEVEL_10_1,
    D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    D3D11_SDK_VERSION,
};
use windows::Win32::Graphics::DirectComposition::{
    DCompositionCreateDevice, IDCompositionDevice, IDCompositionTarget, IDCompositionVisual,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, DWRITE_FACTORY_TYPE_SHARED,
    DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_BOLD,
    DWRITE_FONT_WEIGHT_REGULAR, DWRITE_MEASURING_MODE_NATURAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING,
    DWRITE_TRIMMING, DWRITE_TRIMMING_GRANULARITY_CHARACTER, DWRITE_WORD_WRAPPING_NO_WRAP,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_PREMULTIPLIED, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    IDXGIDevice, IDXGIFactory2, IDXGISurface, IDXGISwapChain1, DXGI_PRESENT, DXGI_SCALING_STRETCH,
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL, DXGI_USAGE_RENDER_TARGET_OUTPUT,
};
use windows::Win32::Graphics::Gdi::{
    CombineRgn, CreateRectRgn, DeleteObject, ScreenToClient, SetWindowRgn, RGN_OR,
};
use windows::Win32::System::Com::{CoInitializeEx, COINIT_APARTMENTTHREADED};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GetWindowLongPtrW, RegisterClassExW,
    SetWindowDisplayAffinity, SetWindowLongPtrW, SetWindowPos, ShowWindow, GWLP_USERDATA, HCURSOR,
    HICON, HTCLIENT, HTTRANSPARENT, HWND_TOPMOST, MA_NOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE,
    SWP_NOSIZE, SW_HIDE, SW_SHOWNOACTIVATE, WDA_EXCLUDEFROMCAPTURE, WM_ERASEBKGND, WM_LBUTTONDOWN,
    WM_MOUSEACTIVATE, WM_NCHITTEST, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows_numerics::Vector2;

const OVERLAY_CLASS_NAME: PCWSTR = w!("ROSH_TacticalOverlay_D2D_742a");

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
        let mon = capture::active_monitor_info();
        let (mx, my, mw, mh) = cfg.tactical.minimap_rect.to_pixels(mon.width, mon.height);
        let map_w = mw.max(200);
        let map_h = mh.max(180);
        let ui_scale = (map_w as f32 / 244.0).clamp(0.95, 2.4);
        let strip_box_h = (68.0 * ui_scale).round() as u32;
        let quick_bar_h = (28.0 * ui_scale).round() as u32;
        let gap = (4.0 * ui_scale).round().max(3.0) as u32;
        let desired_strip_h = strip_box_h + quick_bar_h + gap * 3;
        let win_y_rel = my.saturating_sub(desired_strip_h);
        let strip_h = my.saturating_sub(win_y_rel);
        let win_w = map_w;
        let win_h = map_h + strip_h;
        Self {
            win_x: mon.x + mx as i32,
            win_y: mon.y + win_y_rel as i32,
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

// ============================================================================
// CPU Pre-Converted Premultiplied BGRA Hero Icons -> GPU VRAM Bitmaps
// ============================================================================

/// Pre-converted premultiplied BGRA hero minimap icon (32x32 + 36x36 softly blurred ghost).
struct CachedHeroIcon {
    w: u32,
    h: u32,
    alive_pargb: Vec<u8>,
    dead_pargb: Vec<u8>,
    ghost_w: u32,
    ghost_h: u32,
    ghost_pargb: Vec<u8>,
}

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
        let w = img.width();
        let h = img.height();
        if w == 0 || h == 0 {
            return None;
        }
        let raw = img.as_raw();
        let mut alive_pargb = vec![0u8; raw.len()];
        let mut dead_pargb = vec![0u8; raw.len()];
        for (i, &[r, g, b, a]) in raw.as_chunks::<4>().0.iter().enumerate() {
            let (r, g, b, a) = (r as u32, g as u32, b as u32, a as u32);
            let off = i * 4;
            alive_pargb[off] = ((b * a + 127) / 255) as u8;
            alive_pargb[off + 1] = ((g * a + 127) / 255) as u8;
            alive_pargb[off + 2] = ((r * a + 127) / 255) as u8;
            alive_pargb[off + 3] = a as u8;

            let luma = ((299 * r + 587 * g + 114 * b) / 1000).min(255);
            let da = (a * 133 + 127) / 255;
            let dl = ((luma * da + 127) / 255) as u8;
            dead_pargb[off] = dl;
            dead_pargb[off + 1] = dl;
            dead_pargb[off + 2] = dl;
            dead_pargb[off + 3] = da as u8;
        }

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

                let luma = 0.299 * ur + 0.587 * ug + 0.114 * ub;
                let gr = (ur * 0.50 + luma * 0.50) * 0.90 + 24.0;
                let gg = (ug * 0.50 + luma * 0.50) * 0.85 + 16.0;
                let gb = (ub * 0.50 + luma * 0.50) * 0.90 + 22.0;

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
            ghost_w: gw as u32,
            ghost_h: gh as u32,
            ghost_pargb,
        })
    }

    fn load_from_path(path: &std::path::Path) -> Option<Self> {
        let img = image::open(path).ok()?.to_rgba8();
        Self::from_rgba_image(&img)
    }
}

/// GPU VRAM cached hero bitmaps (uploaded once per hero to avoid per-frame CPU->GPU copies).
struct GpuHeroBitmaps {
    alive: ID2D1Bitmap,
    dead: ID2D1Bitmap,
    ghost: ID2D1Bitmap,
}

impl GpuHeroBitmaps {
    unsafe fn upload(ctx: &ID2D1DeviceContext, src: &CachedHeroIcon) -> Option<Self> {
        let props = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            ..Default::default()
        };
        let alive: ID2D1Bitmap = ctx
            .CreateBitmap(
                D2D_SIZE_U {
                    width: src.w,
                    height: src.h,
                },
                Some(src.alive_pargb.as_ptr() as *const _),
                src.w * 4,
                &props,
            )
            .ok()?
            .into();
        let dead: ID2D1Bitmap = ctx
            .CreateBitmap(
                D2D_SIZE_U {
                    width: src.w,
                    height: src.h,
                },
                Some(src.dead_pargb.as_ptr() as *const _),
                src.w * 4,
                &props,
            )
            .ok()?
            .into();
        let ghost: ID2D1Bitmap = ctx
            .CreateBitmap(
                D2D_SIZE_U {
                    width: src.ghost_w,
                    height: src.ghost_h,
                },
                Some(src.ghost_pargb.as_ptr() as *const _),
                src.ghost_w * 4,
                &props,
            )
            .ok()?
            .into();
        Some(Self { alive, dead, ghost })
    }
}

// ============================================================================
// Direct2D 1.1 + DirectComposition Hardware Compositor
// ============================================================================

struct D2dStrokeCache {
    solid_round: ID2D1StrokeStyle,
    dash_danger: ID2D1StrokeStyle,
    dash_next_min: ID2D1StrokeStyle,
    dash_gate: ID2D1StrokeStyle,
    dash_ghost: ID2D1StrokeStyle,
    dash_hunt: ID2D1StrokeStyle,
}

impl D2dStrokeCache {
    unsafe fn new(factory: &ID2D1Factory1) -> Result<Self, String> {
        let mk = |dashes: Option<&[f32]>| -> Result<ID2D1StrokeStyle, String> {
            let props = D2D1_STROKE_STYLE_PROPERTIES1 {
                startCap: D2D1_CAP_STYLE_ROUND,
                endCap: D2D1_CAP_STYLE_ROUND,
                dashCap: D2D1_CAP_STYLE_ROUND,
                lineJoin: D2D1_LINE_JOIN_ROUND,
                miterLimit: 4.0,
                dashStyle: if dashes.is_some() {
                    D2D1_DASH_STYLE_CUSTOM
                } else {
                    Default::default()
                },
                dashOffset: 0.0,
                transformType: D2D1_STROKE_TRANSFORM_TYPE_NORMAL,
            };
            factory
                .CreateStrokeStyle(&props, dashes)
                .map(Into::into)
                .map_err(|e| format!("CreateStrokeStyle 失败: {e}"))
        };
        Ok(Self {
            solid_round: mk(None)?,
            dash_danger: mk(Some(&[3.6, 2.4]))?,
            dash_next_min: mk(Some(&[3.8, 2.6]))?,
            dash_gate: mk(Some(&[2.2, 2.2]))?,
            dash_ghost: mk(Some(&[2.4, 2.0]))?,
            dash_hunt: mk(Some(&[3.5, 2.0]))?,
        })
    }
}

struct D2dResources {
    d3d_device: ID3D11Device,
    #[cfg_attr(not(test), allow(dead_code))]
    d3d_ctx: ID3D11DeviceContext,
    d2d_factory: ID2D1Factory1,
    _d2d_device: ID2D1Device,
    d2d_ctx: ID2D1DeviceContext,
    dwrite_factory: IDWriteFactory,
    strokes: D2dStrokeCache,
    text_formats: HashMap<(u16, bool, u8), IDWriteTextFormat>,
    gpu_icons: HashMap<u32, GpuHeroBitmaps>,
    risk_cloud_bmp: Option<ID2D1Bitmap>,
}

impl D2dResources {
    unsafe fn new(prefer_hardware: bool) -> Result<Self, String> {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let feature_levels = [
            D3D_FEATURE_LEVEL_11_1,
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_10_0,
        ];
        let mut d3d_device: Option<ID3D11Device> = None;
        let mut d3d_ctx: Option<ID3D11DeviceContext> = None;

        let drivers = if prefer_hardware {
            [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP]
        } else {
            [D3D_DRIVER_TYPE_WARP, D3D_DRIVER_TYPE_HARDWARE]
        };

        let mut created = false;
        for drv in drivers {
            if D3D11CreateDevice(
                None,
                drv,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut d3d_device),
                None,
                Some(&mut d3d_ctx),
            )
            .is_ok()
            {
                created = true;
                break;
            }
        }
        if !created {
            return Err("D3D11CreateDevice 初始化失败".to_string());
        }
        let d3d_device = d3d_device.ok_or("D3D11Device 为空")?;
        let d3d_ctx = d3d_ctx.ok_or("D3D11DeviceContext 为空")?;
        let dxgi_device: IDXGIDevice = d3d_device
            .cast()
            .map_err(|e| format!("cast IDXGIDevice 失败: {e}"))?;

        let d2d_factory: ID2D1Factory1 = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)
            .map_err(|e| format!("D2D1CreateFactory 失败: {e}"))?;
        let d2d_device = d2d_factory
            .CreateDevice(&dxgi_device)
            .map_err(|e| format!("D2D1 CreateDevice 失败: {e}"))?;
        let d2d_ctx = d2d_device
            .CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)
            .map_err(|e| format!("D2D1 CreateDeviceContext 失败: {e}"))?;
        d2d_ctx.SetAntialiasMode(D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        d2d_ctx.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        d2d_ctx.SetDpi(96.0, 96.0);

        let dwrite_factory: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)
            .map_err(|e| format!("DWriteCreateFactory 失败: {e}"))?;
        let strokes = D2dStrokeCache::new(&d2d_factory)?;

        Ok(Self {
            d3d_device,
            d3d_ctx,
            d2d_factory,
            _d2d_device: d2d_device,
            d2d_ctx,
            dwrite_factory,
            strokes,
            text_formats: HashMap::new(),
            gpu_icons: HashMap::new(),
            risk_cloud_bmp: None,
        })
    }

    unsafe fn text_format(
        &mut self,
        size_px: f32,
        bold: bool,
        align: u8,
    ) -> Option<IDWriteTextFormat> {
        let key = ((size_px.clamp(6.0, 48.0) * 4.0).round() as u16, bold, align);
        if let Some(tf) = self.text_formats.get(&key) {
            return Some(tf.clone());
        }
        let weight = if bold {
            DWRITE_FONT_WEIGHT_BOLD
        } else {
            DWRITE_FONT_WEIGHT_REGULAR
        };
        let tf = self
            .dwrite_factory
            .CreateTextFormat(
                w!("Microsoft YaHei UI"),
                None,
                weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                size_px.clamp(6.0, 48.0),
                w!("zh-CN"),
            )
            .or_else(|_| {
                self.dwrite_factory.CreateTextFormat(
                    w!("Segoe UI"),
                    None,
                    weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size_px.clamp(6.0, 48.0),
                    w!("en-US"),
                )
            })
            .ok()?;

        let _ = tf.SetTextAlignment(match align {
            1 => DWRITE_TEXT_ALIGNMENT_CENTER,
            2 => DWRITE_TEXT_ALIGNMENT_TRAILING,
            _ => DWRITE_TEXT_ALIGNMENT_LEADING,
        });
        let _ = tf.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        let _ = tf.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        let trimming = DWRITE_TRIMMING {
            granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
            delimiter: 0,
            delimiterCount: 0,
        };
        if let Ok(ellipsis) = self.dwrite_factory.CreateEllipsisTrimmingSign(&tf) {
            let _ = tf.SetTrimming(&trimming, &ellipsis);
        }
        self.text_formats.insert(key, tf.clone());
        Some(tf)
    }

    unsafe fn sync_gpu_icons(&mut self, cpu_icons: &HashMap<u32, Option<CachedHeroIcon>>) {
        for (&hid, opt) in cpu_icons {
            if self.gpu_icons.contains_key(&hid) {
                continue;
            }
            if let Some(cpu_ic) = opt.as_ref() {
                if let Some(gpu_ic) = GpuHeroBitmaps::upload(&self.d2d_ctx, cpu_ic) {
                    self.gpu_icons.insert(hid, gpu_ic);
                }
            }
        }
    }

    /// Uploads a quantized 32x32 overview-UV threat risk field into a reusable GPU bitmap and
    /// renders it with hardware bilinear filtering aligned 1:1 to `#minimap_block`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_risk_field_cloud(
        &mut self,
        field_32: &[u8],
        map_x0: f32,
        map_y0: f32,
        map_w: f32,
        map_h: f32,
        alpha_mul: f32,
        pulse: f32,
    ) {
        if field_32.len() != 32 * 32 {
            return;
        }
        let mut pargb = [0u8; 32 * 32 * 4];
        let mut any_lit = false;
        for (i, &q) in field_32.iter().enumerate() {
            let v = q as f32 / 255.0;
            if v < 0.44 {
                continue;
            }
            any_lit = true;
            let (r, g, b, a) = if v >= ZONE_RISK_DANGER_MIN {
                let t = ((v - ZONE_RISK_DANGER_MIN) / (1.0 - ZONE_RISK_DANGER_MIN)).clamp(0.0, 1.0);
                let a_base = (0.12 + 0.14 * t + if v >= ZONE_RISK_CRITICAL_MIN { 0.05 * pulse } else { 0.0 })
                    * alpha_mul;
                (239.0f32, 68.0f32, 68.0f32, a_base.clamp(0.0, 0.34))
            } else {
                let t = ((v - 0.44) / (ZONE_RISK_DANGER_MIN - 0.44)).clamp(0.0, 1.0);
                let a_base = (0.04 + 0.08 * t) * alpha_mul;
                (245.0f32, 158.0f32, 11.0f32, a_base.clamp(0.0, 0.16))
            };
            let off = i * 4;
            pargb[off] = (b * a).round().clamp(0.0, 255.0) as u8;
            pargb[off + 1] = (g * a).round().clamp(0.0, 255.0) as u8;
            pargb[off + 2] = (r * a).round().clamp(0.0, 255.0) as u8;
            pargb[off + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        if !any_lit {
            return;
        }
        if self.risk_cloud_bmp.is_none() {
            let props = D2D1_BITMAP_PROPERTIES1 {
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                dpiX: 96.0,
                dpiY: 96.0,
                ..Default::default()
            };
            if let Ok(bmp) = self.d2d_ctx.CreateBitmap(
                D2D_SIZE_U {
                    width: 32,
                    height: 32,
                },
                Some(pargb.as_ptr() as *const _),
                32 * 4,
                &props,
            ) {
                self.risk_cloud_bmp = Some(bmp.into());
            }
        } else if let Some(bmp) = self.risk_cloud_bmp.as_ref() {
            let _ = bmp.CopyFromMemory(None, pargb.as_ptr() as *const _, 32 * 4);
        }

        if let Some(bmp) = self.risk_cloud_bmp.as_ref() {
            let clip_rect = d2d_rect(map_x0, map_y0, map_w, map_h);
            let dst_rect = d2d_rect(
                map_x0 + MapOverviewBounds::MINIMAP_BLOCK_OFFSET_U * map_w,
                map_y0 + MapOverviewBounds::MINIMAP_BLOCK_OFFSET_V * map_h,
                MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE * map_w,
                MapOverviewBounds::MINIMAP_BLOCK_INNER_SCALE * map_h,
            );
            self.d2d_ctx
                .PushAxisAlignedClip(&clip_rect, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
            self.d2d_ctx.DrawBitmap(
                bmp,
                Some(&dst_rect),
                1.0,
                D2D1_INTERPOLATION_MODE_LINEAR,
                None,
                None,
            );
            self.d2d_ctx.PopAxisAlignedClip();
        }
    }
}

struct D2dCompositor {
    res: D2dResources,
    swap_chain: IDXGISwapChain1,
    target_bitmap: ID2D1Bitmap1,
    dcomp_device: IDCompositionDevice,
    _dcomp_target: IDCompositionTarget,
    _dcomp_visual: IDCompositionVisual,
}

impl D2dCompositor {
    unsafe fn new(hwnd: HWND, width: u32, height: u32) -> Result<Self, String> {
        let res = D2dResources::new(true)?;
        let dxgi_device: IDXGIDevice = res
            .d3d_device
            .cast()
            .map_err(|e| format!("cast IDXGIDevice 失败: {e}"))?;
        let adapter = dxgi_device
            .GetAdapter()
            .map_err(|e| format!("GetAdapter 失败: {e}"))?;
        let dxgi_factory: IDXGIFactory2 = adapter
            .GetParent()
            .map_err(|e| format!("GetParent IDXGIFactory2 失败: {e}"))?;

        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width.max(1),
            Height: height.max(1),
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
            AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
            Flags: 0,
        };
        let swap_chain = dxgi_factory
            .CreateSwapChainForComposition(&dxgi_device, &desc, None)
            .map_err(|e| format!("CreateSwapChainForComposition 失败: {e}"))?;

        let backbuffer: IDXGISurface = swap_chain
            .GetBuffer(0)
            .map_err(|e| format!("GetBuffer(0) 失败: {e}"))?;
        let bmp_props = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
            ..Default::default()
        };
        let target_bitmap = res
            .d2d_ctx
            .CreateBitmapFromDxgiSurface(&backbuffer, Some(&bmp_props))
            .map_err(|e| format!("CreateBitmapFromDxgiSurface 失败: {e}"))?;
        res.d2d_ctx.SetTarget(&target_bitmap);

        let dcomp_device: IDCompositionDevice = DCompositionCreateDevice(&dxgi_device)
            .map_err(|e| format!("DCompositionCreateDevice 失败: {e}"))?;
        let dcomp_target = dcomp_device
            .CreateTargetForHwnd(hwnd, true)
            .map_err(|e| format!("DComp CreateTargetForHwnd 失败: {e}"))?;
        let dcomp_visual = dcomp_device
            .CreateVisual()
            .map_err(|e| format!("DComp CreateVisual 失败: {e}"))?;
        dcomp_visual
            .SetContent(&swap_chain)
            .map_err(|e| format!("DComp SetContent 失败: {e}"))?;
        dcomp_target
            .SetRoot(&dcomp_visual)
            .map_err(|e| format!("DComp SetRoot 失败: {e}"))?;
        dcomp_device
            .Commit()
            .map_err(|e| format!("DComp Commit 失败: {e}"))?;

        Ok(Self {
            res,
            swap_chain,
            target_bitmap,
            dcomp_device,
            _dcomp_target: dcomp_target,
            _dcomp_visual: dcomp_visual,
        })
    }
}

/// Native Win32 hardware-composited (Direct2D 1.1 + DirectComposition) tactical overlay window.
///
/// Uses a two-HWND split for bulletproof cross-process click-through:
/// - `hwnd`: DirectComposition visual surface with `WS_EX_NOREDIRECTIONBITMAP | WS_EX_LAYERED | WS_EX_TRANSPARENT`
///   permanently enabled, so Dota 2's minimap ALWAYS receives mouse clicks in both locked & unlocked modes.
/// - `strip_hit_hwnd`: invisible hit-catcher strictly bounded to the top strip (`y < strip_h`, 0px overlap
///   with the minimap) and clipped via `SetWindowRgn` to active buttons, shown ONLY when unlocked.
pub struct TacticalOverlayWindow {
    hwnd: HWND,
    strip_hit_hwnd: Option<HWND>,
    layout: OverlayLayout,
    hit_state: Arc<Mutex<SharedHitState>>,
    ctx_ptr: *mut WndCallbackContext,
    compositor: Option<D2dCompositor>,
    visible: bool,
    strip_hit_visible: bool,
    last_hit_rgn_rects: Vec<[i32; 4]>,
    last_render_sig: String,
    icon_cache: HashMap<u32, Option<CachedHeroIcon>>,
    created_at: Instant,
    last_present_at: Instant,
}

impl TacticalOverlayWindow {
    pub fn create<F>(cfg: &AppConfig, click_through: bool, on_action: F) -> Result<Self, String>
    where
        F: Fn(TacticalOverlayAction) + Send + 'static,
    {
        ensure_window_class_registered();

        let layout = OverlayLayout::from_config(cfg);
        let hit_state = Arc::new(Mutex::new(SharedHitState {
            click_through,
            selected_enemy_id: None,
            regions: Vec::new(),
        }));

        // CRITICAL Win32 rule: `WS_EX_TRANSPARENT` requires `WS_EX_LAYERED` for cross-process
        // click-through (e.g. passing clicks to Dota 2). Keeping it permanently on `hwnd` ensures
        // the DirectComposition visual layer NEVER intercepts minimap clicks.
        let visual_ex_style = WS_EX_NOREDIRECTIONBITMAP
            | WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_TOPMOST
            | WS_EX_TOOLWINDOW
            | WS_EX_NOACTIVATE;

        let hinst: HINSTANCE = unsafe { GetModuleHandleW(None).unwrap_or_default().into() };
        let hwnd = unsafe {
            CreateWindowExW(
                visual_ex_style,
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
        .map_err(|e| format!("创建 DirectComposition 透明叠加窗口失败: {e}"))?;

        // Invisible top-strip-only hit catcher (strictly above the minimap, 0px overlap).
        let strip_hit_hwnd = if layout.strip_h > 0 {
            let hit_ex_style =
                WS_EX_NOREDIRECTIONBITMAP | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            unsafe {
                CreateWindowExW(
                    hit_ex_style,
                    OVERLAY_CLASS_NAME,
                    w!("R.O.S.H. 战术顶栏交互层"),
                    WS_POPUP,
                    layout.win_x,
                    layout.win_y,
                    layout.win_w as i32,
                    layout.strip_h as i32,
                    None,
                    None,
                    Some(hinst),
                    None,
                )
            }
            .ok()
        } else {
            None
        };

        let ctx = Box::new(WndCallbackContext {
            hit_state: Arc::clone(&hit_state),
            on_action: Box::new(on_action),
        });
        let ctx_ptr = Box::into_raw(ctx);
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, ctx_ptr as isize);
            let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            if let Some(hit_hwnd) = strip_hit_hwnd {
                SetWindowLongPtrW(hit_hwnd, GWLP_USERDATA, ctx_ptr as isize);
                let _ = SetWindowDisplayAffinity(hit_hwnd, WDA_EXCLUDEFROMCAPTURE);
            }
        }

        let compositor = unsafe { D2dCompositor::new(hwnd, layout.win_w, layout.win_h)? };
        let now = Instant::now();

        Ok(Self {
            hwnd,
            strip_hit_hwnd,
            layout,
            hit_state,
            ctx_ptr,
            compositor: Some(compositor),
            visible: false,
            strip_hit_visible: false,
            last_hit_rgn_rects: Vec::new(),
            last_render_sig: String::new(),
            icon_cache: HashMap::new(),
            created_at: now,
            last_present_at: now,
        })
    }

    /// Synchronizes the invisible top-strip hit window (`y < strip_h`) so clicks on strip cards work
    /// when unlocked while keeping 100% of the minimap and empty padding click-through to Dota 2.
    fn sync_strip_hit_window(&mut self, click_through: bool, regions: &[HitRegion]) {
        let Some(hit_hwnd) = self.strip_hit_hwnd else {
            return;
        };
        let strip_h = self.layout.strip_h as i32;
        let win_w = self.layout.win_w as i32;

        let mut rects: Vec<[i32; 4]> = Vec::new();
        if self.visible && !click_through && strip_h > 0 {
            for r in regions {
                let x0 = (r.x.floor() as i32).clamp(0, win_w);
                let y0 = (r.y.floor() as i32).clamp(0, strip_h);
                let x1 = ((r.x + r.w).ceil() as i32).clamp(0, win_w);
                let y1 = ((r.y + r.h).ceil() as i32).clamp(0, strip_h);
                if x1 > x0 && y1 > y0 {
                    rects.push([x0, y0, x1, y1]);
                }
            }
        }

        unsafe {
            if rects.is_empty() {
                if self.strip_hit_visible {
                    let _ = ShowWindow(hit_hwnd, SW_HIDE);
                    self.strip_hit_visible = false;
                }
                return;
            }

            if rects != self.last_hit_rgn_rects {
                let combined = CreateRectRgn(0, 0, 0, 0);
                if !combined.is_invalid() {
                    for &[x0, y0, x1, y1] in &rects {
                        let part = CreateRectRgn(x0, y0, x1, y1);
                        if !part.is_invalid() {
                            let _ = CombineRgn(Some(combined), Some(combined), Some(part), RGN_OR);
                            let _ = DeleteObject(part.into());
                        }
                    }
                    // Windows takes ownership of `combined` on success (non-zero return).
                    if SetWindowRgn(hit_hwnd, Some(combined), false) == 0 {
                        let _ = DeleteObject(combined.into());
                    } else {
                        self.last_hit_rgn_rects = rects;
                    }
                }
            }

            if !self.strip_hit_visible {
                let _ = ShowWindow(hit_hwnd, SW_SHOWNOACTIVATE);
                self.strip_hit_visible = true;
            }
            let _ = SetWindowPos(
                hit_hwnd,
                Some(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
        }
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
        let cached_regions = if let Ok(mut hs) = self.hit_state.lock() {
            hs.click_through = click_through;
            if click_through {
                hs.selected_enemy_id = None;
            }
            hs.regions.clone()
        } else {
            Vec::new()
        };
        self.sync_strip_hit_window(click_through, &cached_regions);
        self.last_render_sig.clear();
    }

    pub fn set_visible(&mut self, show: bool) {
        unsafe {
            let _ = ShowWindow(self.hwnd, if show { SW_SHOWNOACTIVATE } else { SW_HIDE });
        }
        self.visible = show;
        let (click_through, cached_regions) = self
            .hit_state
            .lock()
            .map(|hs| (hs.click_through, hs.regions.clone()))
            .unwrap_or((true, Vec::new()));
        self.sync_strip_hit_window(click_through, &cached_regions);
    }

    pub fn invalidate(&mut self) {
        self.last_render_sig.clear();
    }

    /// Renders `snap` on the GPU via Direct2D 1.1 + DirectWrite and presents atomically through
    /// DirectComposition with zero CPU bitmap copies.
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

        let has_critical_danger = snap.threat_tracks.iter().any(|tr| {
            tr.confirmed
                && (tr.risk_level == RiskLevel::Critical || (tr.opacity > 0.02 && tr.opacity < 0.99))
        });
        let has_active_beacon = snap.mode != TacticalHudMode::Hidden
            && (snap
                .farm_route
                .as_ref()
                .is_some_and(|r| !r.steps.is_empty())
                || matches!(snap.smoke_risk, RiskLevel::Danger | RiskLevel::Critical)
                || snap.evacuating
                || has_critical_danger
                || snap
                    .enemies
                    .iter()
                    .any(|e| e.alive && !e.visible_now && e.ever_seen && e.missing_secs <= 6));

        let sig = build_render_signature(snap, map_overlay_opacity, selected_enemy_id);
        let now = Instant::now();
        let pulse_tick_due =
            has_active_beacon && now.duration_since(self.last_present_at).as_millis() >= 66;
        if !force && sig == self.last_render_sig && self.visible && !pulse_tick_due {
            return;
        }
        self.last_render_sig = sig;
        self.last_present_at = now;
        self.ensure_icons_cached(snap);

        if self.compositor.is_none() {
            self.compositor =
                unsafe { D2dCompositor::new(self.hwnd, self.layout.win_w, self.layout.win_h).ok() };
        }
        let Some(comp) = self.compositor.as_mut() else {
            return;
        };

        let elapsed = now.duration_since(self.created_at).as_secs_f32();
        let pulse = 0.5 + 0.5 * (elapsed * 3.2).sin();

        let mut device_lost = false;
        unsafe {
            comp.res.sync_gpu_icons(&self.icon_cache);
            comp.res.d2d_ctx.SetTarget(&comp.target_bitmap);
            comp.res.d2d_ctx.BeginDraw();
            let regions = draw_overlay_d2d(
                &mut comp.res,
                self.layout,
                snap,
                map_overlay_opacity,
                selected_enemy_id,
                pulse,
            );
            let end_res = comp.res.d2d_ctx.EndDraw(None, None);
            if end_res.is_err() {
                device_lost = true;
            } else {
                let present_hr = comp.swap_chain.Present(0, DXGI_PRESENT(0));
                if present_hr.is_err() || comp.dcomp_device.Commit().is_err() {
                    device_lost = true;
                }
            }

            let regions_for_sync = regions.clone();
            if let Ok(mut hs) = self.hit_state.lock() {
                hs.click_through = snap.click_through;
                hs.regions = regions;
            }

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
            self.sync_strip_hit_window(snap.click_through, &regions_for_sync);
        }

        if device_lost {
            // Auto-recover cleanly on GPU driver reset or monitor mode change
            self.compositor = None;
            self.last_render_sig.clear();
        }
    }
}

impl Drop for TacticalOverlayWindow {
    fn drop(&mut self) {
        self.compositor = None;
        unsafe {
            if let Some(hit_hwnd) = self.strip_hit_hwnd.take() {
                SetWindowLongPtrW(hit_hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(hit_hwnd);
            }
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
// Direct2D 1.1 Drawing Primitives (GPU Anti-Aliased + Radial Glow + DirectWrite)
// ============================================================================

#[inline]
fn rgba(r: u8, g: u8, b: u8, a: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: r as f32 / 255.0,
        g: g as f32 / 255.0,
        b: b as f32 / 255.0,
        a: a.clamp(0.0, 1.0),
    }
}

#[inline]
fn d2d_rect(x: f32, y: f32, w: f32, h: f32) -> D2D_RECT_F {
    D2D_RECT_F {
        left: x,
        top: y,
        right: x + w,
        bottom: y + h,
    }
}

#[inline]
fn pt(x: f32, y: f32) -> Vector2 {
    Vector2 { X: x, Y: y }
}

#[allow(clippy::too_many_arguments)]
unsafe fn fill_and_stroke_round_rect(
    ctx: &ID2D1DeviceContext,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    fill: D2D1_COLOR_F,
    stroke: Option<(D2D1_COLOR_F, f32)>,
) {
    let rr = D2D1_ROUNDED_RECT {
        rect: d2d_rect(x, y, w, h),
        radiusX: radius,
        radiusY: radius,
    };
    if fill.a > 0.002 {
        if let Ok(br) = ctx.CreateSolidColorBrush(&fill, None) {
            ctx.FillRoundedRectangle(&rr, &br);
        }
    }
    if let Some((sc, sw)) = stroke {
        if sc.a > 0.002 && sw > 0.0 {
            if let Ok(br) = ctx.CreateSolidColorBrush(&sc, None) {
                ctx.DrawRoundedRectangle(&rr, &br, sw, None);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_ring(
    ctx: &ID2D1DeviceContext,
    cx: f32,
    cy: f32,
    r: f32,
    fill: D2D1_COLOR_F,
    stroke: D2D1_COLOR_F,
    stroke_w: f32,
    stroke_style: Option<&ID2D1StrokeStyle>,
) {
    let ell = D2D1_ELLIPSE {
        point: pt(cx, cy),
        radiusX: r,
        radiusY: r,
    };
    if fill.a > 0.002 {
        if let Ok(br) = ctx.CreateSolidColorBrush(&fill, None) {
            ctx.FillEllipse(&ell, &br);
        }
    }
    if stroke.a > 0.002 && stroke_w > 0.0 {
        if let Ok(br) = ctx.CreateSolidColorBrush(&stroke, None) {
            ctx.DrawEllipse(&ell, &br, stroke_w, stroke_style);
        }
    }
}

/// GPU radial-gradient soft glow wash (used for Step 1 silent beacon & calibrated danger zones).
unsafe fn draw_radial_glow(
    ctx: &ID2D1DeviceContext,
    cx: f32,
    cy: f32,
    radius: f32,
    inner_col: D2D1_COLOR_F,
    mid_col: D2D1_COLOR_F,
) {
    if inner_col.a <= 0.002 || radius <= 1.0 {
        return;
    }
    let stops = [
        D2D1_GRADIENT_STOP {
            position: 0.0,
            color: inner_col,
        },
        D2D1_GRADIENT_STOP {
            position: 0.55,
            color: mid_col,
        },
        D2D1_GRADIENT_STOP {
            position: 1.0,
            color: D2D1_COLOR_F {
                r: mid_col.r,
                g: mid_col.g,
                b: mid_col.b,
                a: 0.0,
            },
        },
    ];
    let Ok(collection) = ctx.CreateGradientStopCollection(
        &stops,
        D2D1_COLOR_SPACE_SRGB,
        D2D1_COLOR_SPACE_SRGB,
        D2D1_BUFFER_PRECISION_8BPC_UNORM,
        D2D1_EXTEND_MODE_CLAMP,
        D2D1_COLOR_INTERPOLATION_MODE_STRAIGHT,
    ) else {
        return;
    };
    let props = D2D1_RADIAL_GRADIENT_BRUSH_PROPERTIES {
        center: pt(cx, cy),
        gradientOriginOffset: pt(0.0, 0.0),
        radiusX: radius,
        radiusY: radius,
    };
    if let Ok(br) = ctx.CreateRadialGradientBrush(&props, None, &collection) {
        let ell = D2D1_ELLIPSE {
            point: pt(cx, cy),
            radiusX: radius,
            radiusY: radius,
        };
        ctx.FillEllipse(&ell, &br);
    }
}

/// Draws a hollow dashed diamond marker for the Next-Minute Macro Anchor (`is_next_minute = true`),
/// visually unmistakable from immediate solid circular steps `1` and `2`.
#[allow(clippy::too_many_arguments)]
unsafe fn draw_diamond_anchor(
    res: &D2dResources,
    cx: f32,
    cy: f32,
    r: f32,
    fill: D2D1_COLOR_F,
    stroke: D2D1_COLOR_F,
    stroke_w: f32,
) {
    let Ok(geo) = res.d2d_factory.CreatePathGeometry() else {
        return;
    };
    let Ok(sink) = geo.Open() else {
        return;
    };
    sink.BeginFigure(pt(cx, cy - r), D2D1_FIGURE_BEGIN_FILLED);
    sink.AddLine(pt(cx + r, cy));
    sink.AddLine(pt(cx, cy + r));
    sink.AddLine(pt(cx - r, cy));
    sink.EndFigure(D2D1_FIGURE_END_CLOSED);
    if sink.Close().is_err() {
        return;
    }
    if fill.a > 0.002 {
        if let Ok(br) = res.d2d_ctx.CreateSolidColorBrush(&fill, None) {
            res.d2d_ctx.FillGeometry(&geo, &br, None);
        }
    }
    if stroke.a > 0.002 {
        if let Ok(br) = res.d2d_ctx.CreateSolidColorBrush(&stroke, None) {
            res.d2d_ctx
                .DrawGeometry(&geo, &br, stroke_w, Some(&res.strokes.dash_next_min));
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_text_rect(
    res: &mut D2dResources,
    text: &str,
    size_px: f32,
    bold: bool,
    color: D2D1_COLOR_F,
    rect: D2D_RECT_F,
    align: u8,
) {
    if text.is_empty() || color.a <= 0.002 {
        return;
    }
    let Some(tf) = res.text_format(size_px, bold, align) else {
        return;
    };
    let Ok(br) = res.d2d_ctx.CreateSolidColorBrush(&color, None) else {
        return;
    };
    let wide: Vec<u16> = text.encode_utf16().collect();
    res.d2d_ctx.DrawText(
        &wide,
        &tf,
        &rect,
        &br,
        D2D1_DRAW_TEXT_OPTIONS_CLIP,
        DWRITE_MEASURING_MODE_NATURAL,
    );
}

/// Crisp GPU DirectWrite outlined map label (8-direction dark halo + sharp foreground glyphs).
#[allow(clippy::too_many_arguments)]
unsafe fn draw_outlined_map_label(
    res: &mut D2dResources,
    text: &str,
    size_px: f32,
    fill: D2D1_COLOR_F,
    outline: D2D1_COLOR_F,
    outline_px: f32,
    rect: D2D_RECT_F,
    align: u8,
) {
    if text.is_empty() || fill.a <= 0.002 {
        return;
    }
    let Some(tf) = res.text_format(size_px, true, align) else {
        return;
    };
    let wide: Vec<u16> = text.encode_utf16().collect();
    let d = outline_px.clamp(0.8, 2.0);
    if let Ok(obr) = res.d2d_ctx.CreateSolidColorBrush(&outline, None) {
        let diag = d * 0.72;
        for (ox, oy) in [
            (-d, 0.0),
            (d, 0.0),
            (0.0, -d),
            (0.0, d),
            (-diag, -diag),
            (diag, -diag),
            (-diag, diag),
            (diag, diag),
        ] {
            let r = D2D_RECT_F {
                left: rect.left + ox,
                top: rect.top + oy,
                right: rect.right + ox,
                bottom: rect.bottom + oy,
            };
            res.d2d_ctx.DrawText(
                &wide,
                &tf,
                &r,
                &obr,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }
    }
    if let Ok(fbr) = res.d2d_ctx.CreateSolidColorBrush(&fill, None) {
        res.d2d_ctx.DrawText(
            &wide,
            &tf,
            &rect,
            &fbr,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
            DWRITE_MEASURING_MODE_NATURAL,
        );
    }
}

/// Draws a cased directional route leg with an optional mid-segment chevron arrow.
#[allow(clippy::too_many_arguments)]
unsafe fn draw_route_segment(
    res: &D2dResources,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    col: D2D1_COLOR_F,
    shadow_col: D2D1_COLOR_F,
    width: f32,
    stroke_style: Option<&ID2D1StrokeStyle>,
    draw_arrow: bool,
    s: f32,
) {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 3.0 {
        return;
    }
    let eff_style = stroke_style.unwrap_or(&res.strokes.solid_round);
    if let Ok(sbr) = res.d2d_ctx.CreateSolidColorBrush(&shadow_col, None) {
        res.d2d_ctx.DrawLine(
            pt(x1, y1),
            pt(x2, y2),
            &sbr,
            width + (2.0 * s).max(1.5),
            Some(eff_style),
        );
    }
    if let Ok(br) = res.d2d_ctx.CreateSolidColorBrush(&col, None) {
        res.d2d_ctx
            .DrawLine(pt(x1, y1), pt(x2, y2), &br, width, Some(eff_style));
        if draw_arrow && len >= 18.0 * s {
            let ux = dx / len;
            let uy = dy / len;
            let mx = x1 + dx * 0.56;
            let my = y1 + dy * 0.56;
            let ah = (5.2 * s).clamp(4.0, 9.0);
            let aw = (3.4 * s).clamp(2.8, 6.2);
            let bx = mx - ux * ah;
            let by = my - uy * ah;
            let px = -uy * aw;
            let py = ux * aw;
            res.d2d_ctx.DrawLine(
                pt(bx + px, by + py),
                pt(mx, my),
                &br,
                width,
                Some(&res.strokes.solid_round),
            );
            res.d2d_ctx.DrawLine(
                pt(bx - px, by - py),
                pt(mx, my),
                &br,
                width,
                Some(&res.strokes.solid_round),
            );
        }
    }
}

/// Whisper-quiet simulated enemy creep wave dots (de-noised so they never fight Step 1).
#[allow(clippy::too_many_arguments)]
unsafe fn draw_simulated_enemy_waves(
    res: &D2dResources,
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
            map_x0 + bu.clamp(0.03, 0.97) * map_w,
            map_y0 + bv.clamp(0.03, 0.97) * map_h,
        )
    };
    let quiet_alpha = alpha_mul * 0.52;
    for w in waves {
        let (cx, cy) = uv_to_px(w.uv);
        let r = if w.is_flagbearer {
            (3.2 * s).clamp(2.6, 5.8)
        } else {
            (2.5 * s).clamp(2.1, 4.6)
        };
        let fill = if w.is_flagbearer {
            rgba(251, 191, 36, 0.80 * quiet_alpha)
        } else {
            rgba(248, 113, 113, 0.72 * quiet_alpha)
        };
        draw_ring(
            &res.d2d_ctx,
            cx,
            cy,
            r,
            fill,
            rgba(10, 14, 22, 0.85 * quiet_alpha),
            (1.1 * s).max(1.0),
            None,
        );
    }
}

/// Visual-only Short-Horizon Farming Route renderer (Max 2 Immediate Solid Steps + 1 Dashed Anchor).
///
/// Designed for instant peripheral-vision readability while last-hitting (zero audio):
/// - **Step 1**: Silent breathing GPU radial glow + bold cased arrow + crisp `1` badge + action tag.
/// - **Step 2**: Clean thin solid continuation + subdued `2` badge (no text clutter).
/// - **Next-Minute Anchor**: Cyan dashed leg + hollow dashed diamond `⇢` (macro direction only).
#[allow(clippy::too_many_arguments)]
unsafe fn draw_short_horizon_farm_route(
    res: &mut D2dResources,
    route: &FarmRoutePlan,
    self_uv: Option<[f32; 2]>,
    map_x0: f32,
    map_y0: f32,
    map_w: f32,
    map_h: f32,
    s: f32,
    alpha_mul: f32,
    outline_col: D2D1_COLOR_F,
    pulse: f32,
) {
    let uv_to_px = |uv: [f32; 2]| -> (f32, f32) {
        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(uv[0], uv[1]);
        (
            map_x0 + bu.clamp(0.03, 0.97) * map_w,
            map_y0 + bv.clamp(0.03, 0.97) * map_h,
        )
    };

    let seg_shadow = rgba(6, 10, 18, 0.78 * alpha_mul);
    let steps = &route.steps[..route.steps.len().min(3)];

    // 1. Connecting trajectory legs (self -> Step 1 -> Step 2 ⇢ Anchor)
    let mut prev_pt = self_uv.map(uv_to_px);
    for (idx, step) in steps.iter().enumerate() {
        let dst = uv_to_px(step.uv);
        let is_first = idx == 0;
        let is_anchor = step.is_next_minute;
        let seg_w = if is_first {
            (2.5 * s).max(2.1)
        } else if is_anchor {
            (1.35 * s).max(1.1)
        } else {
            (1.65 * s).max(1.35)
        };
        let seg_alpha = if is_first {
            0.94 * alpha_mul
        } else if is_anchor {
            0.64 * alpha_mul
        } else {
            0.76 * alpha_mul
        };
        let seg_col = if step.via_tp {
            rgba(192, 132, 252, seg_alpha)
        } else if step.via_twin_gate {
            rgba(56, 189, 248, seg_alpha)
        } else if is_anchor {
            rgba(125, 211, 252, seg_alpha)
        } else if step.risk_score >= ZONE_RISK_CAUTION_MIN {
            // Edge-of-safe caution step: warm amber tint signals "farmable, stay alert"
            rgba(245, 158, 11, seg_alpha)
        } else if step.kind == FarmStepKind::LaneWave {
            rgba(251, 191, 36, seg_alpha)
        } else if matches!(
            step.kind,
            FarmStepKind::AncientCamp | FarmStepKind::StackCamp
        ) {
            rgba(251, 146, 60, seg_alpha)
        } else {
            rgba(52, 211, 153, seg_alpha)
        };

        if let Some((px, py)) = prev_pt {
            if step.via_tp {
                let tp_col = rgba(192, 132, 252, 0.92 * alpha_mul);
                if let Some(t_uv) = step.tp_tower_uv {
                    let tp_pt = uv_to_px(t_uv);
                    draw_route_segment(
                        res,
                        px,
                        py,
                        tp_pt.0,
                        tp_pt.1,
                        rgba(192, 132, 252, 0.68 * alpha_mul),
                        seg_shadow,
                        (1.4 * s).max(1.2),
                        Some(&res.strokes.dash_gate),
                        true,
                        s,
                    );
                    draw_ring(
                        &res.d2d_ctx,
                        tp_pt.0,
                        tp_pt.1,
                        (4.4 * s).max(3.6),
                        rgba(88, 28, 135, 0.42 * alpha_mul),
                        tp_col,
                        1.4 * s,
                        None,
                    );
                    draw_route_segment(
                        res, tp_pt.0, tp_pt.1, dst.0, dst.1, seg_col, seg_shadow, seg_w, None,
                        true, s,
                    );
                } else {
                    draw_route_segment(
                        res,
                        px,
                        py,
                        dst.0,
                        dst.1,
                        tp_col,
                        seg_shadow,
                        seg_w,
                        Some(&res.strokes.dash_gate),
                        true,
                        s,
                    );
                }
            } else if step.via_twin_gate {
                if let Some((g_in_uv, g_out_uv)) = step.twin_gate_uvs {
                    let g_in = uv_to_px(g_in_uv);
                    let g_out = uv_to_px(g_out_uv);
                    let gate_col = rgba(56, 189, 248, 0.90 * alpha_mul);
                    draw_route_segment(
                        res, px, py, g_in.0, g_in.1, gate_col, seg_shadow, seg_w, None, true, s,
                    );
                    draw_route_segment(
                        res,
                        g_in.0,
                        g_in.1,
                        g_out.0,
                        g_out.1,
                        rgba(56, 189, 248, 0.55 * alpha_mul),
                        seg_shadow,
                        (1.15 * s).max(1.0),
                        Some(&res.strokes.dash_gate),
                        false,
                        s,
                    );
                    draw_route_segment(
                        res, g_out.0, g_out.1, dst.0, dst.1, seg_col, seg_shadow, seg_w, None,
                        true, s,
                    );
                    let gr = (4.0 * s).max(3.4);
                    for g_pt in [g_in, g_out] {
                        draw_ring(
                            &res.d2d_ctx,
                            g_pt.0,
                            g_pt.1,
                            gr,
                            rgba(14, 116, 144, 0.38 * alpha_mul),
                            gate_col,
                            1.3 * s,
                            None,
                        );
                    }
                } else {
                    draw_route_segment(
                        res,
                        px,
                        py,
                        dst.0,
                        dst.1,
                        seg_col,
                        seg_shadow,
                        seg_w,
                        Some(&res.strokes.dash_gate),
                        true,
                        s,
                    );
                }
            } else if !is_anchor && !step.waypoints_uv.is_empty() {
                // Stage B3: draw real `7.42a` GridNav polyline along highground ramps and tree
                // corridors (shadow casing pass -> rounded color pass -> single mid-arc chevron).
                let mut poly: Vec<(f32, f32)> = Vec::with_capacity(step.waypoints_uv.len() + 2);
                poly.push((px, py));
                for &wp_uv in &step.waypoints_uv {
                    let wp = uv_to_px(wp_uv);
                    let last = *poly.last().unwrap();
                    let d2 = (wp.0 - last.0).powi(2) + (wp.1 - last.1).powi(2);
                    if d2 >= 9.0 {
                        poly.push(wp);
                    }
                }
                let last = *poly.last().unwrap();
                if ((dst.0 - last.0).powi(2) + (dst.1 - last.1).powi(2)) >= 4.0 {
                    poly.push(dst);
                }

                if poly.len() >= 3 {
                    let casing_w = seg_w + (2.0 * s).max(1.5);
                    if let Ok(sbr) = res.d2d_ctx.CreateSolidColorBrush(&seg_shadow, None) {
                        for seg in poly.windows(2) {
                            res.d2d_ctx.DrawLine(
                                pt(seg[0].0, seg[0].1),
                                pt(seg[1].0, seg[1].1),
                                &sbr,
                                casing_w,
                                Some(&res.strokes.solid_round),
                            );
                        }
                    }
                    if let Ok(br) = res.d2d_ctx.CreateSolidColorBrush(&seg_col, None) {
                        let mut total_len = 0.0f32;
                        for seg in poly.windows(2) {
                            res.d2d_ctx.DrawLine(
                                pt(seg[0].0, seg[0].1),
                                pt(seg[1].0, seg[1].1),
                                &br,
                                seg_w,
                                Some(&res.strokes.solid_round),
                            );
                            total_len +=
                                ((seg[1].0 - seg[0].0).powi(2) + (seg[1].1 - seg[0].1).powi(2))
                                    .sqrt();
                        }
                        if total_len >= 18.0 * s {
                            let target_arc = total_len * 0.56;
                            let mut acc = 0.0f32;
                            for seg in poly.windows(2) {
                                let dx = seg[1].0 - seg[0].0;
                                let dy = seg[1].1 - seg[0].1;
                                let slen = (dx * dx + dy * dy).sqrt();
                                if slen >= 1e-3 && acc + slen >= target_arc {
                                    let frac = ((target_arc - acc) / slen).clamp(0.0, 1.0);
                                    let ux = dx / slen;
                                    let uy = dy / slen;
                                    let mx = seg[0].0 + dx * frac;
                                    let my = seg[0].1 + dy * frac;
                                    let ah = (5.2 * s).clamp(4.0, 9.0);
                                    let aw = (3.4 * s).clamp(2.8, 6.2);
                                    let bx = mx - ux * ah;
                                    let by = my - uy * ah;
                                    let px_v = -uy * aw;
                                    let py_v = ux * aw;
                                    res.d2d_ctx.DrawLine(
                                        pt(bx + px_v, by + py_v),
                                        pt(mx, my),
                                        &br,
                                        seg_w,
                                        Some(&res.strokes.solid_round),
                                    );
                                    res.d2d_ctx.DrawLine(
                                        pt(bx - px_v, by - py_v),
                                        pt(mx, my),
                                        &br,
                                        seg_w,
                                        Some(&res.strokes.solid_round),
                                    );
                                    break;
                                }
                                acc += slen;
                            }
                        }
                    }
                } else {
                    draw_route_segment(
                        res, px, py, dst.0, dst.1, seg_col, seg_shadow, seg_w, None, true, s,
                    );
                }
            } else {
                let style = if is_anchor {
                    Some(&res.strokes.dash_next_min)
                } else {
                    None
                };
                draw_route_segment(
                    res, px, py, dst.0, dst.1, seg_col, seg_shadow, seg_w, style, !is_anchor, s,
                );
            }
        }
        prev_pt = Some(dst);
    }

    // 2. Step Badges (Primary Step 1 Beacon -> Clean Step 2 -> Hollow Dashed Anchor Diamond)
    for (idx, step) in steps.iter().enumerate() {
        let (cx, cy) = uv_to_px(step.uv);
        let is_first = idx == 0;
        let is_anchor = step.is_next_minute;

        let (stroke_rgb, num_rgb) = match step.kind {
            FarmStepKind::LaneWave => ((251, 191, 36), (254, 243, 199)),
            FarmStepKind::NeutralCamp => ((52, 211, 153), (209, 250, 229)),
            FarmStepKind::AncientCamp => ((251, 146, 60), (255, 237, 213)),
            FarmStepKind::StackCamp => ((245, 158, 11), (254, 240, 138)),
            FarmStepKind::Objective => ((56, 189, 248), (224, 242, 254)),
        };

        if is_anchor && !is_first {
            // Next-Minute Macro Anchor: hollow dashed diamond (cleanly distinct from solid 1 / 2)
            let dr = (6.0 * s).clamp(5.0, 12.0);
            draw_diamond_anchor(
                res,
                cx,
                cy,
                dr,
                rgba(10, 18, 30, 0.56 * alpha_mul),
                rgba(125, 211, 252, 0.85 * alpha_mul),
                (1.45 * s).max(1.2),
            );
            draw_text_rect(
                res,
                "⇢",
                (7.6 * s).max(7.2),
                true,
                rgba(224, 242, 254, 0.90 * alpha_mul),
                d2d_rect(cx - dr, cy - dr, dr * 2.0, dr * 2.0),
                1,
            );
            // Only label double-stack `:00` clear anchors (`2层...`) to keep anchor whisper-quiet
            if step.label_zh.starts_with("2层") {
                let lbl_sz = (8.2 * s).max(8.0);
                let lbl_w = ((step.label_zh.chars().count() as f32) * 8.0 * s + 8.0 * s)
                    .clamp(32.0 * s, 76.0 * s);
                let lbl_h = lbl_sz * 1.3;
                let lbl_x = (cx - lbl_w * 0.5)
                    .clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
                let lbl_y = if cy - dr - lbl_h >= map_y0 + 1.0 {
                    cy - dr - lbl_h
                } else {
                    (cy + dr + 1.0).min(map_y0 + map_h - lbl_h)
                };
                draw_outlined_map_label(
                    res,
                    &step.label_zh,
                    lbl_sz,
                    rgba(186, 230, 253, 0.90 * alpha_mul),
                    outline_col,
                    1.2 * s,
                    d2d_rect(lbl_x, lbl_y, lbl_w, lbl_h),
                    1,
                );
            }
            continue;
        }

        let r = if is_first {
            (7.0 * s).clamp(5.6, 14.5)
        } else {
            (5.1 * s).clamp(4.2, 10.5)
        };

        // Silent peripheral-vision GPU glow beacon ONLY on Step 1
        if is_first {
            let glow_r = r * (2.15 + 0.35 * pulse);
            let glow_a = (0.30 + 0.14 * pulse) * alpha_mul;
            draw_radial_glow(
                &res.d2d_ctx,
                cx,
                cy,
                glow_r,
                rgba(stroke_rgb.0, stroke_rgb.1, stroke_rgb.2, glow_a),
                rgba(stroke_rgb.0, stroke_rgb.1, stroke_rgb.2, glow_a * 0.35),
            );
            // Subtle crisp outer pulse halo ring
            draw_ring(
                &res.d2d_ctx,
                cx,
                cy,
                r + (1.8 + 1.4 * pulse) * s,
                rgba(0, 0, 0, 0.0),
                rgba(
                    stroke_rgb.0,
                    stroke_rgb.1,
                    stroke_rgb.2,
                    (0.45 + 0.25 * (1.0 - pulse)) * alpha_mul,
                ),
                (1.15 * s).max(1.0),
                None,
            );
        }

        let fill_a = if is_first {
            0.90 * alpha_mul
        } else {
            0.78 * alpha_mul
        };
        let stroke_a = if is_first {
            0.98 * alpha_mul
        } else {
            0.84 * alpha_mul
        };
        draw_ring(
            &res.d2d_ctx,
            cx,
            cy,
            r,
            rgba(10, 15, 26, fill_a),
            rgba(stroke_rgb.0, stroke_rgb.1, stroke_rgb.2, stroke_a),
            if is_first {
                (2.0 * s).max(1.6)
            } else {
                (1.35 * s).max(1.1)
            },
            if is_anchor {
                Some(&res.strokes.dash_next_min)
            } else {
                None
            },
        );

        let num_str = step.step_index.to_string();
        draw_text_rect(
            res,
            &num_str,
            if is_first { 8.8 * s } else { 7.0 * s },
            true,
            rgba(num_rgb.0, num_rgb.1, num_rgb.2, 0.98 * alpha_mul),
            d2d_rect(cx - r, cy - r, r * 2.0, r * 2.0),
            1,
        );

        // Concise micro-tag ONLY on Step 1 (or any `:53` Stack step) — zero visual clutter on Step 2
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
                ((tag.chars().count() as f32) * 8.6 * s + 10.0 * s).clamp(32.0 * s, 90.0 * s);
            let lbl_h = lbl_sz * 1.32;
            let lbl_x =
                (cx - lbl_w * 0.5).clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
            let lbl_y = if cy - r - lbl_h - 1.5 * s >= map_y0 + 1.0 {
                cy - r - lbl_h - 1.5 * s
            } else {
                (cy + r + 2.0 * s).min(map_y0 + map_h - lbl_h)
            };
            draw_outlined_map_label(
                res,
                &tag,
                lbl_sz,
                rgba(num_rgb.0, num_rgb.1, num_rgb.2, 0.98 * alpha_mul),
                outline_col,
                1.35 * s,
                d2d_rect(lbl_x, lbl_y, lbl_w, lbl_h),
                1,
            );
        }
    }
}

// ============================================================================
// Core Unified Direct2D Scene Renderer (Live DirectComposition + Offscreen Tests)
// ============================================================================

unsafe fn draw_overlay_d2d(
    res: &mut D2dResources,
    layout: OverlayLayout,
    snap: &TacticalSnapshotPayload,
    map_overlay_opacity: f32,
    selected_enemy_id: Option<u32>,
    pulse: f32,
) -> Vec<HitRegion> {
    let mut regions = Vec::new();
    let s = layout.ui_scale;
    let alpha_mul = map_overlay_opacity.clamp(0.2, 1.0);

    // 1. Clear ENTIRE canvas to 100% transparent premultiplied alpha (0,0,0,0)
    res.d2d_ctx.Clear(Some(&D2D1_COLOR_F {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    }));

    // ========================================================================
    // 2. Top Edge De-Noised Compact Intel Strip (Quiet glass when safe!)
    // ========================================================================
    if layout.strip_h >= 40 {
        let pad = (3.0 * s).round();
        let box_w = (layout.win_w as f32 - pad * 2.0).max(120.0);
        let box_h = (layout.strip_box_h as f32).min((layout.strip_h as f32) - pad);
        let box_x = pad;
        let box_y = (layout.strip_h as f32 - box_h - layout.gap as f32).max(0.0);

        let unlocked = !snap.click_through;
        let (bg_col, border_col, border_w) = if snap.smoke_risk == RiskLevel::Critical {
            (
                rgba(42, 10, 16, 0.90),
                rgba(239, 68, 68, 0.72 + 0.28 * pulse),
                (1.6 * s).max(1.3),
            )
        } else if unlocked {
            (
                rgba(9, 14, 24, 0.88),
                rgba(56, 189, 248, 0.92),
                (1.2 * s).max(1.0),
            )
        } else if snap.smoke_risk == RiskLevel::Danger {
            (
                rgba(26, 16, 10, 0.84),
                rgba(245, 158, 11, 0.78 + 0.18 * pulse),
                (1.3 * s).max(1.1),
            )
        } else {
            // Safe & locked: ultra-quiet low-distraction translucent obsidian glass
            (
                rgba(8, 12, 20, 0.66),
                rgba(148, 163, 184, 0.26),
                (0.95 * s).max(0.9),
            )
        };

        fill_and_stroke_round_rect(
            &res.d2d_ctx,
            box_x,
            box_y,
            box_w,
            box_h,
            5.5 * s,
            bg_col,
            Some((border_col, border_w)),
        );

        // --- Optional Quick-Toggle Item Bar (ONLY when unlocked + enemy clicked) ---
        if unlocked {
            if let Some(sel_id) = selected_enemy_id {
                if let Some(enemy) = snap.enemies.iter().find(|e| e.hero_id == sel_id) {
                    let qb_h = layout.quick_bar_h as f32;
                    let qb_y = (box_y - qb_h - layout.gap as f32).max(1.0);
                    if qb_y + qb_h <= box_y {
                        fill_and_stroke_round_rect(
                            &res.d2d_ctx,
                            box_x,
                            qb_y,
                            box_w,
                            qb_h,
                            4.5 * s,
                            rgba(15, 23, 42, 0.94),
                            Some((rgba(56, 189, 248, 0.84), (1.0 * s).max(1.0))),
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
                        if let Some(gpu_ic) = res.gpu_icons.get(&sel_id) {
                            let ic_sz = (qb_h - 6.0 * s).clamp(14.0 * s, 22.0 * s);
                            let ic_y = qb_y + (qb_h - ic_sz) * 0.5;
                            let bmp = if enemy.alive {
                                &gpu_ic.alive
                            } else {
                                &gpu_ic.dead
                            };
                            let dst = d2d_rect(start_x, ic_y, ic_sz, ic_sz);
                            res.d2d_ctx.DrawBitmap(
                                bmp,
                                Some(&dst),
                                1.0,
                                D2D1_INTERPOLATION_MODE_LINEAR,
                                None,
                                None,
                            );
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
                                    rgba(185, 28, 28, 0.88),
                                    rgba(248, 113, 113, 0.96),
                                    rgba(255, 255, 255, 1.0),
                                )
                            } else {
                                (
                                    rgba(30, 41, 59, 0.88),
                                    rgba(148, 163, 184, 0.46),
                                    rgba(226, 232, 240, 0.94),
                                )
                            };
                            fill_and_stroke_round_rect(
                                &res.d2d_ctx,
                                bx,
                                btn_y,
                                btn_w,
                                btn_h,
                                3.0 * s,
                                bfill,
                                Some((bstroke, 1.0)),
                            );
                            draw_text_rect(
                                res,
                                label,
                                9.0 * s,
                                is_act,
                                btxt,
                                d2d_rect(bx, btn_y, btn_w, btn_h),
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

                        let cx_btn = box_x + box_w - inner_pad - close_w;
                        fill_and_stroke_round_rect(
                            &res.d2d_ctx,
                            cx_btn,
                            btn_y,
                            close_w,
                            btn_h,
                            3.0 * s,
                            rgba(30, 41, 59, 0.88),
                            Some((rgba(148, 163, 184, 0.46), 1.0)),
                        );
                        draw_text_rect(
                            res,
                            "×",
                            10.5 * s,
                            true,
                            rgba(226, 232, 240, 0.95),
                            d2d_rect(cx_btn, btn_y, close_w, btn_h),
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

        // --- Strip Row 1: Mode Pill + Smoke Alert + Short-Horizon Summary + Lock Hint ---
        let pad_x = 5.0 * s;
        let pad_y = 3.5 * s;
        let row1_h = (box_h * 0.36).max(16.0 * s);
        let row1_y = box_y + pad_y;
        let mut cur_x = box_x + pad_x;

        let (mode_txt, mode_bg, mode_bd, mode_fg) = match snap.mode {
            TacticalHudMode::Hunt => (
                "进攻",
                rgba(245, 158, 11, 0.30),
                rgba(251, 191, 36, 0.80),
                rgba(253, 230, 138, 1.0),
            ),
            _ => (
                "发育",
                rgba(16, 185, 129, 0.28),
                rgba(52, 211, 153, 0.78),
                rgba(110, 231, 183, 1.0),
            ),
        };
        let pill_w = 30.0 * s;
        let pill_h = (row1_h - 2.0 * s).max(13.0 * s);
        let pill_y = row1_y + (row1_h - pill_h) * 0.5;
        fill_and_stroke_round_rect(
            &res.d2d_ctx,
            cur_x,
            pill_y,
            pill_w,
            pill_h,
            3.5 * s,
            mode_bg,
            Some((mode_bd, 1.0)),
        );
        draw_text_rect(
            res,
            mode_txt,
            9.2 * s,
            true,
            mode_fg,
            d2d_rect(cur_x, pill_y, pill_w, pill_h),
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
                &res.d2d_ctx,
                cur_x,
                pill_y,
                aw,
                pill_h,
                3.5 * s,
                rgba(220, 38, 38, 0.84 + 0.14 * pulse),
                None,
            );
            draw_text_rect(
                res,
                alert_txt,
                8.8 * s,
                true,
                rgba(255, 255, 255, 1.0),
                d2d_rect(cur_x, pill_y, aw, pill_h),
                1,
            );
            cur_x += aw + 4.0 * s;
        }

        let right_w = if unlocked { 36.0 * s } else { 22.0 * s };
        let right_x = box_x + box_w - pad_x - right_w;
        if unlocked {
            draw_text_rect(
                res,
                "已解锁",
                8.5 * s,
                true,
                rgba(56, 189, 248, 0.96),
                d2d_rect(right_x, row1_y, right_w, row1_h),
                2,
            );
        } else {
            draw_text_rect(
                res,
                "F6",
                8.0 * s,
                false,
                rgba(148, 163, 184, 0.45),
                d2d_rect(right_x, row1_y, right_w, row1_h),
                2,
            );
        }

        let summary_w = (right_x - cur_x - 3.0 * s).max(20.0);
        let summary_str = if has_smoke_alert {
            snap.global_alerts[0].detail.as_str()
        } else if !snap.summary_line.is_empty() {
            snap.summary_line.as_str()
        } else if let Some(route) = snap
            .farm_route
            .as_ref()
            .filter(|r| !r.summary_short.is_empty())
        {
            route.summary_short.as_str()
        } else {
            "7.42a 局内态势监控中"
        };
        draw_text_rect(
            res,
            summary_str,
            9.4 * s,
            false,
            rgba(226, 232, 240, 0.94),
            d2d_rect(cur_x, row1_y, summary_w, row1_h),
            0,
        );

        // --- Strip Row 2: 5 Compact Enemy Cards (De-noised borders when visible/safe) ---
        let row2_y = row1_y + row1_h + 2.5 * s;
        let row2_h = (box_y + box_h - pad_y - row2_y).max(20.0 * s);
        let card_gap = 3.0 * s;
        let cols = 5usize;
        let card_w = (box_w - pad_x * 2.0 - card_gap * (cols as f32 - 1.0)) / (cols as f32);

        for (i, enemy) in snap.enemies.iter().take(5).enumerate() {
            let cx = box_x + pad_x + i as f32 * (card_w + card_gap);
            let is_selected = unlocked && selected_enemy_id == Some(enemy.hero_id);
            let card_bg = if !enemy.alive {
                rgba(15, 20, 32, 0.42)
            } else if is_selected {
                rgba(22, 46, 74, 0.88)
            } else {
                rgba(18, 25, 38, 0.68)
            };
            let card_bd = if is_selected {
                rgba(56, 189, 248, 0.96)
            } else if enemy.needs_inspect {
                rgba(251, 191, 36, 0.82)
            } else if enemy.alive && !enemy.visible_now && enemy.missing_secs >= 8 {
                rgba(239, 68, 68, 0.68)
            } else {
                rgba(100, 116, 139, 0.26)
            };

            fill_and_stroke_round_rect(
                &res.d2d_ctx,
                cx,
                row2_y,
                card_w,
                row2_h,
                3.5 * s,
                card_bg,
                Some((card_bd, 0.95)),
            );

            let sub1_h = row2_h * 0.56;
            let (timer_txt, timer_col) = if !enemy.alive {
                ("亡".to_string(), rgba(148, 163, 184, 0.65))
            } else if enemy.visible_now {
                ("见".to_string(), rgba(74, 222, 128, 0.96))
            } else if !enemy.ever_seen {
                ("未见".to_string(), rgba(148, 163, 184, 0.72))
            } else {
                (
                    format!("{}s", enemy.missing_secs),
                    rgba(248, 113, 113, 0.98),
                )
            };

            if let Some(gpu_ic) = res.gpu_icons.get(&enemy.hero_id) {
                let icon_sz = (sub1_h - 1.5 * s).clamp(13.0 * s, 20.0 * s);
                let ix = cx + 2.5 * s;
                let iy = row2_y + (sub1_h - icon_sz) * 0.5 + 0.5 * s;
                let bmp = if enemy.alive {
                    &gpu_ic.alive
                } else {
                    &gpu_ic.dead
                };
                let dst = d2d_rect(ix, iy, icon_sz, icon_sz);
                res.d2d_ctx.DrawBitmap(
                    bmp,
                    Some(&dst),
                    1.0,
                    D2D1_INTERPOLATION_MODE_LINEAR,
                    None,
                    None,
                );

                let tx = ix + icon_sz + 1.5 * s;
                let tw = (cx + card_w - 2.0 * s - tx).max(14.0 * s);
                draw_text_rect(
                    res,
                    &timer_txt,
                    8.4 * s,
                    true,
                    timer_col,
                    d2d_rect(tx, row2_y + 1.0 * s, tw, sub1_h),
                    2,
                );
            } else {
                let timer_w = 19.0 * s;
                let name_col = if enemy.alive {
                    rgba(248, 250, 252, 0.95)
                } else {
                    rgba(148, 163, 184, 0.52)
                };
                draw_text_rect(
                    res,
                    &enemy.hero_name,
                    8.5 * s,
                    true,
                    name_col,
                    d2d_rect(
                        cx + 2.5 * s,
                        row2_y + 1.0 * s,
                        (card_w - timer_w - 3.5 * s).max(12.0),
                        sub1_h,
                    ),
                    0,
                );
                draw_text_rect(
                    res,
                    &timer_txt,
                    8.0 * s,
                    true,
                    timer_col,
                    d2d_rect(
                        cx + card_w - timer_w - 2.0 * s,
                        row2_y + 1.0 * s,
                        timer_w,
                        sub1_h,
                    ),
                    2,
                );
            }

            let sub2_y = row2_y + sub1_h;
            let sub2_h = (row2_h - sub1_h - 2.0 * s).max(9.0 * s);
            let mut bx = cx + 2.5 * s;
            let max_bx = cx + card_w - 2.0 * s;

            if enemy.needs_inspect {
                let iw = 13.0 * s;
                if bx + iw <= max_bx {
                    fill_and_stroke_round_rect(
                        &res.d2d_ctx,
                        bx,
                        sub2_y + 1.0 * s,
                        iw,
                        (sub2_h - 1.5 * s).max(8.0 * s),
                        2.0 * s,
                        rgba(245, 158, 11, 0.92),
                        None,
                    );
                    draw_text_rect(
                        res,
                        "查",
                        7.4 * s,
                        true,
                        rgba(17, 24, 39, 1.0),
                        d2d_rect(bx, sub2_y + 0.5 * s, iw, sub2_h),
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
                        rgba(239, 68, 68, 0.46),
                        rgba(248, 113, 113, 0.80),
                        rgba(254, 202, 202, 1.0),
                    ),
                    "omen" => (
                        rgba(245, 158, 11, 0.35),
                        rgba(251, 191, 36, 0.78),
                        rgba(253, 230, 138, 1.0),
                    ),
                    _ => (
                        rgba(148, 163, 184, 0.20),
                        rgba(148, 163, 184, 0.45),
                        rgba(203, 213, 225, 0.88),
                    ),
                };
                fill_and_stroke_round_rect(
                    &res.d2d_ctx,
                    bx,
                    sub2_y + 1.0 * s,
                    bw,
                    (sub2_h - 1.5 * s).max(8.0 * s),
                    2.0 * s,
                    bfill,
                    Some((bstroke, 0.85)),
                );
                draw_text_rect(
                    res,
                    &lbl,
                    7.2 * s,
                    badge.state == "confirmed",
                    bfg,
                    d2d_rect(bx, sub2_y + 0.5 * s, bw, sub2_h),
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

    // ========================================================================
    // 3. Bottom 1:1 Minimap-Coincident Transparent Hardware Vector Layer
    // ========================================================================
    let map_x0 = 0.0f32;
    let map_y0 = layout.strip_h as f32;
    let map_w = layout.map_w as f32;
    let map_h = layout.map_h as f32;

    let zones_by_id: HashMap<_, &ZoneDecisionState> =
        snap.zones.iter().map(|z| (z.zone_id, z)).collect();

    let ring_stroke = (1.9 * s).max(1.6);
    let label_size = (10.2 * s).max(9.8);
    let outline_col = rgba(6, 10, 18, 0.92);

    match snap.mode {
        TacticalHudMode::Farm => {
            // 3a. Terrain-carved continuous 32x32 GPU risk cloud (drawn first underneath routes)
            let has_risk_cloud = snap.risk_field_32.len() == 32 * 32;
            if has_risk_cloud {
                res.draw_risk_field_cloud(
                    &snap.risk_field_32,
                    map_x0,
                    map_y0,
                    map_w,
                    map_h,
                    alpha_mul,
                    pulse,
                );
            }

            draw_simulated_enemy_waves(
                res,
                &snap.simulated_enemy_waves,
                map_x0,
                map_y0,
                map_w,
                map_h,
                s,
                alpha_mul,
            );

            if let Some(route) = snap.farm_route.as_ref().filter(|r| !r.steps.is_empty()) {
                draw_short_horizon_farm_route(
                    res,
                    route,
                    snap.self_uv,
                    map_x0,
                    map_y0,
                    map_w,
                    map_h,
                    s,
                    alpha_mul,
                    outline_col,
                    pulse,
                );
            } else {
                // Fallback when dead / pre-horn: quiet translucent Top-2 safe farm rings
                for zid in snap.top_safe_farm.iter().take(2) {
                    let Some(z) = zones_by_id.get(zid) else {
                        continue;
                    };
                    let [bu, bv] =
                        MapOverviewBounds::overview_uv_to_block_uv(z.center_uv[0], z.center_uv[1]);
                    let cx = map_x0 + bu.clamp(0.04, 0.96) * map_w;
                    let cy = map_y0 + bv.clamp(0.04, 0.96) * map_h;
                    let r = (z.radius_uv * map_w * 0.74).clamp(9.5 * s, 19.0 * s);
                    draw_radial_glow(
                        &res.d2d_ctx,
                        cx,
                        cy,
                        r,
                        rgba(34, 197, 94, 0.14 * alpha_mul),
                        rgba(34, 197, 94, 0.05 * alpha_mul),
                    );
                    draw_ring(
                        &res.d2d_ctx,
                        cx,
                        cy,
                        r,
                        rgba(0, 0, 0, 0.0),
                        rgba(74, 222, 128, 0.84 * alpha_mul),
                        ring_stroke,
                        None,
                    );
                    let lbl_h = label_size * 1.35;
                    let lbl_y = (cy - r - lbl_h).max(map_y0 + 1.0);
                    draw_outlined_map_label(
                        res,
                        "安全",
                        label_size,
                        rgba(134, 239, 172, 0.95 * alpha_mul),
                        outline_col,
                        1.4 * s,
                        d2d_rect((cx - 24.0 * s).max(map_x0), lbl_y, 48.0 * s, lbl_h),
                        1,
                    );
                }
            }

            // Egocentric Evacuation Mode: when local player is in high immediate danger or under
            // Critical smoke alert, surface reachable safe pockets + a pulsing self-retreat cue
            // (stays 100% quiet during safe farming so it never clutters the active route!).
            if snap.evacuating || snap.smoke_risk == RiskLevel::Critical {
                let first_evac_zone = snap.evacuation_safe_zones.first().copied();
                let route_already_enters_evac = snap
                    .farm_route
                    .as_ref()
                    .and_then(|r| r.steps.first())
                    .is_some_and(|st| Some(st.zone_id) == first_evac_zone);
                for (ei, zid) in snap.evacuation_safe_zones.iter().take(2).enumerate() {
                    let Some(z) = zones_by_id.get(zid) else {
                        continue;
                    };
                    let [bu, bv] =
                        MapOverviewBounds::overview_uv_to_block_uv(z.center_uv[0], z.center_uv[1]);
                    let cx = map_x0 + bu.clamp(0.04, 0.96) * map_w;
                    let cy = map_y0 + bv.clamp(0.04, 0.96) * map_h;
                    let r = (z.radius_uv * map_w * if ei == 0 { 0.72 } else { 0.62 })
                        .clamp(9.0 * s, 18.0 * s);
                    let glow_a = if ei == 0 {
                        (0.16 + 0.06 * pulse) * alpha_mul
                    } else {
                        0.10 * alpha_mul
                    };
                    draw_radial_glow(
                        &res.d2d_ctx,
                        cx,
                        cy,
                        r,
                        rgba(16, 185, 129, glow_a),
                        rgba(16, 185, 129, glow_a * 0.35),
                    );
                    draw_ring(
                        &res.d2d_ctx,
                        cx,
                        cy,
                        r,
                        rgba(0, 0, 0, 0.0),
                        rgba(52, 211, 153, (if ei == 0 { 0.88 } else { 0.62 }) * alpha_mul),
                        if ei == 0 { ring_stroke } else { ring_stroke * 0.8 },
                        None,
                    );
                    if ei == 0 {
                        if let Some(suv) = snap.self_uv {
                            if !route_already_enters_evac {
                                let [sbu, sbv] =
                                    MapOverviewBounds::overview_uv_to_block_uv(suv[0], suv[1]);
                                let sx = map_x0 + sbu.clamp(0.03, 0.97) * map_w;
                                let sy = map_y0 + sbv.clamp(0.03, 0.97) * map_h;
                                draw_route_segment(
                                    res,
                                    sx,
                                    sy,
                                    cx,
                                    cy,
                                    rgba(52, 211, 153, 0.82 * alpha_mul),
                                    rgba(6, 10, 18, 0.72 * alpha_mul),
                                    (1.8 * s).max(1.4),
                                    Some(&res.strokes.dash_next_min),
                                    true,
                                    s,
                                );
                            }
                        }
                        let lbl_h = label_size * 1.35;
                        let lbl_w = 50.0 * s;
                        let lbl_x = (cx - lbl_w * 0.5)
                            .clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
                        let lbl_y = (cy - r - lbl_h).max(map_y0 + 1.0);
                        draw_outlined_map_label(
                            res,
                            "安全撤",
                            label_size * 0.92,
                            rgba(110, 231, 183, 0.96 * alpha_mul),
                            outline_col,
                            1.35 * s,
                            d2d_rect(lbl_x, lbl_y, lbl_w, lbl_h),
                            1,
                        );
                    }
                }
                if snap.evacuating {
                    if let Some(suv) = snap.self_uv {
                        let [sbu, sbv] =
                            MapOverviewBounds::overview_uv_to_block_uv(suv[0], suv[1]);
                        let sx = map_x0 + sbu.clamp(0.04, 0.96) * map_w;
                        let sy = map_y0 + sbv.clamp(0.04, 0.96) * map_h;
                        let sr = (9.0 + 3.0 * pulse) * s;
                        draw_ring(
                            &res.d2d_ctx,
                            sx,
                            sy,
                            sr,
                            rgba(239, 68, 68, (0.14 + 0.08 * pulse) * alpha_mul),
                            rgba(248, 113, 113, (0.78 + 0.20 * pulse) * alpha_mul),
                            (1.8 * s).max(1.5),
                            None,
                        );
                        let lbl_h = label_size * 1.30;
                        draw_outlined_map_label(
                            res,
                            "撤",
                            label_size * 0.92,
                            rgba(254, 202, 202, 0.98 * alpha_mul),
                            outline_col,
                            1.4 * s,
                            d2d_rect(
                                (sx - 14.0 * s).max(map_x0),
                                (sy - sr - lbl_h).max(map_y0 + 1.0),
                                28.0 * s,
                                lbl_h,
                            ),
                            1,
                        );
                    }
                }
            }

            // Decoupled Persistent Fog/Smoke Threat Rings (`ThreatTrack` + One-Euro Filter):
            // - Visible enemies drive ONLY the continuous risk cloud (`draw_risk_field_cloud`).
            // - Dashed warning rings render ONLY confirmed persistent fog/smoke `ThreatTrack`s
            //   with independent fade-in (>= 1.2s) and smooth fade-out TTL opacity.
            // - Never fall back to discrete `top_danger_zones` when `threat_tracks` is empty
            //   (which occurs intentionally during the < 1.2s confirmation warmup!).
            for tr in snap.threat_tracks.iter().take(3) {
                if !tr.confirmed || tr.opacity <= 0.02 {
                    continue;
                }
                let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(tr.uv[0], tr.uv[1]);
                let cx = map_x0 + bu.clamp(0.04, 0.96) * map_w;
                let cy = map_y0 + bv.clamp(0.04, 0.96) * map_h;
                let is_smoke_fog = tr.kind == ThreatTrackKind::SmokeFog;
                let is_danger = matches!(tr.risk_level, RiskLevel::Danger | RiskLevel::Critical)
                    || (is_smoke_fog && snap.smoke_risk == RiskLevel::Critical);
                let is_crit = tr.risk_level == RiskLevel::Critical
                    || (snap.smoke_risk == RiskLevel::Critical && is_smoke_fog);
                let track_alpha = alpha_mul * tr.opacity.clamp(0.0, 1.0);
                let r = (tr.radius_uv * map_w * if is_danger { 0.78 } else { 0.70 })
                    .clamp(9.5 * s, 20.0 * s);
                let (wash_rgb, ring_rgb, lbl_rgb, wash_a, ring_a) = if is_danger {
                    let wa = if is_crit {
                        (0.20 + 0.08 * pulse) * track_alpha
                    } else {
                        0.15 * track_alpha
                    };
                    let ra = if is_crit {
                        (0.76 + 0.20 * pulse) * track_alpha
                    } else {
                        0.84 * track_alpha
                    };
                    ((239, 68, 68), (248, 113, 113), (252, 165, 165), wa, ra)
                } else {
                    (
                        (245, 158, 11),
                        (251, 191, 36),
                        (253, 230, 138),
                        0.11 * track_alpha,
                        0.76 * track_alpha,
                    )
                };
                let glow_scale = if has_risk_cloud { 0.55 } else { 1.0 };
                draw_radial_glow(
                    &res.d2d_ctx,
                    cx,
                    cy,
                    r * 1.08,
                    rgba(wash_rgb.0, wash_rgb.1, wash_rgb.2, wash_a * glow_scale),
                    rgba(wash_rgb.0, wash_rgb.1, wash_rgb.2, wash_a * 0.40 * glow_scale),
                );
                draw_ring(
                    &res.d2d_ctx,
                    cx,
                    cy,
                    r,
                    rgba(0, 0, 0, 0.0),
                    rgba(ring_rgb.0, ring_rgb.1, ring_rgb.2, ring_a),
                    ring_stroke,
                    Some(&res.strokes.dash_danger),
                );
                let tag = if !tr.label.is_empty() {
                    tr.label.as_str()
                } else if is_danger {
                    "疑抓"
                } else {
                    "疑敌"
                };
                let lbl_h = label_size * 1.35;
                let lbl_w = ((tag.chars().count() as f32) * 9.5 * s + 10.0 * s)
                    .clamp(32.0 * s, 68.0 * s);
                let lbl_x = (cx - lbl_w * 0.5)
                    .clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
                let lbl_y = (cy - r - lbl_h).max(map_y0 + 1.0);
                let track_outline = rgba(6, 10, 18, 0.92 * track_alpha);
                draw_outlined_map_label(
                    res,
                    tag,
                    label_size * 0.94,
                    rgba(lbl_rgb.0, lbl_rgb.1, lbl_rgb.2, 0.96 * track_alpha),
                    track_outline,
                    1.4 * s,
                    d2d_rect(lbl_x, lbl_y, lbl_w, lbl_h),
                    1,
                );
            }
        }
        TacticalHudMode::Hunt => {
            // Render enemy counter-gank / backup warning zones first so Hunt reticles stay on top
            let target_px: Vec<(f32, f32)> = snap
                .hunt_targets
                .iter()
                .take(2)
                .map(|t| {
                    let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(
                        t.primary_uv[0],
                        t.primary_uv[1],
                    );
                    (
                        map_x0 + bu.clamp(0.05, 0.95) * map_w,
                        map_y0 + bv.clamp(0.05, 0.95) * map_h,
                    )
                })
                .collect();

            for cg in snap.hunt_counter_gank_zones.iter().take(2) {
                let [bu, bv] =
                    MapOverviewBounds::overview_uv_to_block_uv(cg.anchor_uv[0], cg.anchor_uv[1]);
                let cx = map_x0 + bu.clamp(0.05, 0.95) * map_w;
                let cy = map_y0 + bv.clamp(0.05, 0.95) * map_h;
                let is_high = matches!(cg.risk_level, RiskLevel::Danger | RiskLevel::Critical);
                let (cr, cg_c, cb) = if is_high {
                    (244, 63, 94)
                } else {
                    (249, 115, 22)
                };
                let r = (if is_high { 14.0 } else { 12.0 }) * s;
                // Subtle dashed warning connector toward nearest Hunt target when spatially distinct
                if let Some(&(tx, ty)) = target_px.iter().min_by(|a, b| {
                    let da = (a.0 - cx).powi(2) + (a.1 - cy).powi(2);
                    let db = (b.0 - cx).powi(2) + (b.1 - cy).powi(2);
                    da.total_cmp(&db)
                }) {
                    let d = ((tx - cx).powi(2) + (ty - cy).powi(2)).sqrt();
                    if d >= 22.0 * s {
                        draw_route_segment(
                            res,
                            cx,
                            cy,
                            tx,
                            ty,
                            rgba(cr, cg_c, cb, 0.56 * alpha_mul),
                            rgba(6, 10, 18, 0.60 * alpha_mul),
                            (1.25 * s).max(1.0),
                            Some(&res.strokes.dash_danger),
                            true,
                            s,
                        );
                    }
                }
                draw_radial_glow(
                    &res.d2d_ctx,
                    cx,
                    cy,
                    r * 1.05,
                    rgba(cr, cg_c, cb, (if is_high { 0.16 } else { 0.11 }) * alpha_mul),
                    rgba(cr, cg_c, cb, 0.04 * alpha_mul),
                );
                draw_ring(
                    &res.d2d_ctx,
                    cx,
                    cy,
                    r,
                    rgba(0, 0, 0, 0.0),
                    rgba(cr, cg_c, cb, (if is_high { 0.86 } else { 0.72 }) * alpha_mul),
                    (1.5 * s).max(1.2),
                    Some(&res.strokes.dash_danger),
                );
                let lbl = if !cg.label_short.is_empty() {
                    cg.label_short.as_str()
                } else {
                    "反蹲"
                };
                let lbl_h = label_size * 1.30;
                let lbl_w =
                    ((lbl.chars().count() as f32) * 9.0 * s + 8.0 * s).clamp(32.0 * s, 66.0 * s);
                let lbl_x =
                    (cx - lbl_w * 0.5).clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
                let lbl_y = (cy + r + 1.5 * s).min(map_y0 + map_h - lbl_h - 1.0);
                draw_outlined_map_label(
                    res,
                    lbl,
                    label_size * 0.88,
                    rgba(254, 205, 211, 0.94 * alpha_mul),
                    outline_col,
                    1.3 * s,
                    d2d_rect(lbl_x, lbl_y, lbl_w, lbl_h),
                    1,
                );
            }

            for target in snap.hunt_targets.iter().take(2) {
                let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(
                    target.primary_uv[0],
                    target.primary_uv[1],
                );
                let cx = map_x0 + bu.clamp(0.05, 0.95) * map_w;
                let cy = map_y0 + bv.clamp(0.05, 0.95) * map_h;
                let r = 15.5 * s;
                let (sr, sg, sb) = if target.counter_gank_risk == RiskLevel::Safe {
                    (251, 191, 36)
                } else {
                    (249, 115, 22)
                };
                draw_radial_glow(
                    &res.d2d_ctx,
                    cx,
                    cy,
                    r * 1.1,
                    rgba(sr, sg, sb, 0.16 * alpha_mul),
                    rgba(sr, sg, sb, 0.05 * alpha_mul),
                );
                draw_ring(
                    &res.d2d_ctx,
                    cx,
                    cy,
                    r,
                    rgba(0, 0, 0, 0.0),
                    rgba(sr, sg, sb, 0.92 * alpha_mul),
                    ring_stroke,
                    Some(&res.strokes.dash_hunt),
                );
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
                    res,
                    &lbl,
                    label_size * 0.94,
                    rgba(253, 230, 138, 0.96 * alpha_mul),
                    outline_col,
                    1.4 * s,
                    d2d_rect(lbl_x, lbl_y, lbl_w, lbl_h),
                    1,
                );
            }
        }
        TacticalHudMode::Hidden => {}
    }

    // ========================================================================
    // 4. Fog-Only Ghosted Last-Seen Avatars (Age-Attenuated De-Noising)
    // ========================================================================
    if snap.mode != TacticalHudMode::Hidden {
        let ghost_sz = (map_w * 0.078).clamp(17.0, 40.0);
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

        // Gently separate overlapping ghosts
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

        for ((enemy, _, _), (gx, gy)) in ghost_entries.into_iter().zip(placed) {
            // De-noising age attenuation: fresh flashes stay sharp; >25s ghosts soften gracefully
            let age_fade = if enemy.missing_secs <= 12 {
                1.0
            } else if enemy.missing_secs <= 25 {
                0.86
            } else {
                (0.76 - ((enemy.missing_secs - 25) as f32 / 60.0) * 0.24).clamp(0.50, 0.76)
            };
            let ghost_alpha = (alpha_mul * age_fade).clamp(0.45, 0.88);
            let is_fresh_ghost = enemy.missing_secs <= 6;

            if is_fresh_ghost {
                let fresh_fade = (1.0 - (enemy.missing_secs as f32 / 7.5)).clamp(0.35, 1.0);
                draw_ring(
                    &res.d2d_ctx,
                    gx,
                    gy,
                    ghost_r + (2.2 + 0.6 * pulse) * s,
                    rgba(0, 0, 0, 0.0),
                    rgba(251, 191, 36, 0.88 * ghost_alpha * fresh_fade),
                    (1.45 * s).max(1.2),
                    None,
                );
            }
            draw_ring(
                &res.d2d_ctx,
                gx,
                gy,
                ghost_r,
                rgba(8, 12, 22, 0.34 * ghost_alpha),
                if is_fresh_ghost {
                    rgba(251, 191, 36, 0.86 * ghost_alpha)
                } else {
                    rgba(248, 113, 113, 0.72 * ghost_alpha)
                },
                (1.3 * s).max(1.1),
                Some(&res.strokes.dash_ghost),
            );

            // Pre-disappearance exit heading chevron (first 18s)
            if enemy.missing_secs <= 18 && enemy.last_facing_confidence >= 0.30 {
                if let Some([hx_w, hy_w]) = enemy.last_facing_world {
                    let norm = (hx_w * hx_w + hy_w * hy_w).sqrt();
                    if norm > 1e-4 {
                        let ux = hx_w / norm;
                        let uy = -hy_w / norm;
                        let dir_fade = if enemy.missing_secs <= 12 {
                            1.0
                        } else {
                            (1.0 - (enemy.missing_secs - 12) as f32 / 8.0).clamp(0.45, 1.0)
                        };
                        let chev_a = (ghost_alpha * dir_fade).clamp(0.35, 0.95);
                        let head_len = (5.0 * s).clamp(3.8, 9.0);
                        let half_w = (3.2 * s).clamp(2.4, 5.8);
                        let r_base = ghost_r + 0.4 * s;
                        let base_x = gx + ux * r_base;
                        let base_y = gy + uy * r_base;
                        let tip_x = gx + ux * (r_base + head_len);
                        let tip_y = gy + uy * (r_base + head_len);
                        let px = -uy * half_w;
                        let py = ux * half_w;

                        if let Ok(geo) = res.d2d_factory.CreatePathGeometry() {
                            if let Ok(sink) = geo.Open() {
                                sink.BeginFigure(pt(tip_x, tip_y), D2D1_FIGURE_BEGIN_FILLED);
                                sink.AddLine(pt(base_x + px, base_y + py));
                                sink.AddLine(pt(base_x - px, base_y - py));
                                sink.EndFigure(D2D1_FIGURE_END_CLOSED);
                                if sink.Close().is_ok() {
                                    if let Ok(obr) = res.d2d_ctx.CreateSolidColorBrush(
                                        &rgba(6, 10, 18, 0.88 * chev_a),
                                        None,
                                    ) {
                                        res.d2d_ctx.DrawGeometry(
                                            &geo,
                                            &obr,
                                            (1.5 * s).max(1.2),
                                            Some(&res.strokes.solid_round),
                                        );
                                    }
                                    if let Ok(fbr) = res.d2d_ctx.CreateSolidColorBrush(
                                        &rgba(251, 191, 36, 0.94 * chev_a),
                                        None,
                                    ) {
                                        res.d2d_ctx.FillGeometry(&geo, &fbr, None);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some(gpu_ic) = res.gpu_icons.get(&enemy.hero_id) {
                let pad_sz = ghost_sz * 1.12;
                let dst = d2d_rect(gx - pad_sz * 0.5, gy - pad_sz * 0.5, pad_sz, pad_sz);
                res.d2d_ctx.DrawBitmap(
                    &gpu_ic.ghost,
                    Some(&dst),
                    ghost_alpha,
                    D2D1_INTERPOLATION_MODE_LINEAR,
                    None,
                    None,
                );
            } else {
                let short: String = enemy.hero_name.chars().take(2).collect();
                draw_text_rect(
                    res,
                    &short,
                    (7.6 * s).max(7.5),
                    true,
                    rgba(254, 202, 202, 0.88 * ghost_alpha),
                    d2d_rect(gx - ghost_r, gy - ghost_r, ghost_sz, ghost_sz),
                    1,
                );
            }

            let lbl = if enemy.missing_secs == 0 {
                "刚".to_string()
            } else {
                format!("{}s", enemy.missing_secs)
            };
            let lbl_sz = (8.0 * s).max(7.8);
            let lbl_w = 34.0 * s;
            let lbl_h = lbl_sz * 1.28;
            let lbl_x =
                (gx - lbl_w * 0.5).clamp(map_x0 + 1.0, (map_x0 + map_w - lbl_w - 1.0).max(map_x0));
            let lbl_y = if gy + ghost_r + lbl_h <= map_y0 + map_h - 1.0 {
                gy + ghost_r - 1.0 * s
            } else {
                (gy - ghost_r - lbl_h + 1.0 * s).max(map_y0 + 1.0)
            };
            let lbl_col = if is_fresh_ghost {
                rgba(254, 240, 138, 0.96 * ghost_alpha)
            } else {
                rgba(254, 202, 202, 0.90 * ghost_alpha)
            };
            draw_outlined_map_label(
                res,
                &lbl,
                lbl_sz,
                lbl_col,
                outline_col,
                1.2 * s,
                d2d_rect(lbl_x, lbl_y, lbl_w, lbl_h),
                1,
            );
        }
    }

    regions
}

// ============================================================================
// Direct2D Offscreen Staging Readback (Used by Unit Tests Without OS Window)
// ============================================================================

#[cfg(test)]
fn render_into_pargb_buffer_d2d(
    buf: &mut [u8],
    layout: OverlayLayout,
    snap: &TacticalSnapshotPayload,
    map_overlay_opacity: f32,
    selected_enemy_id: Option<u32>,
    icon_cache: &HashMap<u32, Option<CachedHeroIcon>>,
) -> Vec<HitRegion> {
    use windows::Win32::Graphics::Direct3D11::{
        ID3D11Texture2D, D3D11_BIND_RENDER_TARGET, D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE,
        D3D11_MAP_READ, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
    };

    let w = layout.win_w;
    let h = layout.win_h;
    assert_eq!(buf.len(), (w * h * 4) as usize);

    unsafe {
        let mut res = D2dResources::new(false).expect("D2D WARP/HW offscreen init");
        res.sync_gpu_icons(icon_cache);

        let rt_desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut rt_tex: Option<ID3D11Texture2D> = None;
        res.d3d_device
            .CreateTexture2D(&rt_desc, None, Some(&mut rt_tex))
            .expect("create RT texture");
        let rt_tex = rt_tex.expect("RT tex");

        let mut staging_desc = rt_desc;
        staging_desc.Usage = D3D11_USAGE_STAGING;
        staging_desc.BindFlags = 0;
        staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
        let mut staging_tex: Option<ID3D11Texture2D> = None;
        res.d3d_device
            .CreateTexture2D(&staging_desc, None, Some(&mut staging_tex))
            .expect("create staging texture");
        let staging_tex = staging_tex.expect("staging tex");

        let surface: IDXGISurface = rt_tex.cast().expect("cast IDXGISurface");
        let bmp_props = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
            ..Default::default()
        };
        let target_bmp = res
            .d2d_ctx
            .CreateBitmapFromDxgiSurface(&surface, Some(&bmp_props))
            .expect("create D2D target bitmap");
        res.d2d_ctx.SetTarget(&target_bmp);

        res.d2d_ctx.BeginDraw();
        let regions = draw_overlay_d2d(
            &mut res,
            layout,
            snap,
            map_overlay_opacity,
            selected_enemy_id,
            0.5,
        );
        res.d2d_ctx.EndDraw(None, None).expect("D2D EndDraw");

        res.d3d_ctx.CopyResource(&staging_tex, &rt_tex);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        res.d3d_ctx
            .Map(&staging_tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            .expect("Map staging texture");
        let row_bytes = (w * 4) as usize;
        let pitch = mapped.RowPitch as usize;
        let src_ptr = mapped.pData as *const u8;
        for y in 0..(h as usize) {
            std::ptr::copy_nonoverlapping(
                src_ptr.add(y * pitch),
                buf.as_mut_ptr().add(y * row_bytes),
                row_bytes,
            );
        }
        res.d3d_ctx.Unmap(&staging_tex, 0);

        regions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Side, TARGET_DOTA_PATCH};
    use crate::map_data::TacticalZoneId;
    use crate::tactical_engine::{EnemyCardSummary, EnemyItemBadge, ThreatTrack, ZoneThreatSource};

    fn test_layout() -> OverlayLayout {
        OverlayLayout {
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
        }
    }

    #[test]
    fn render_overlay_pixels_preserves_transparent_minimap_background() {
        let layout = test_layout();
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
                    threat_source: ZoneThreatSource::None,
                    anchor_uv: None,
                    map_tag_short: String::new(),
                    barrier_vision: 0.0,
                    ally_backup_count: 0,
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
                    threat_source: ZoneThreatSource::FogAmbush,
                    anchor_uv: None,
                    map_tag_short: "疑抓".to_string(),
                    barrier_vision: 0.0,
                    ally_backup_count: 0,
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
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: vec![ThreatTrack {
                track_id: 1,
                uv: [0.68, 0.34],
                radius_uv: 0.11,
                score: 0.82,
                risk_level: RiskLevel::Critical,
                kind: ThreatTrackKind::FogAmbush,
                zone_id: TacticalZoneId::DireTriangle,
                label: "疑抓".to_string(),
                opacity: 1.0,
                confirmed: true,
                age_secs: 3.0,
                missing_ttl_secs: 2.4,
            }],
            hunt_counter_gank_zones: Vec::new(),
        };

        let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([220, 60, 40, 255]));
        icons.insert(2, CachedHeroIcon::from_rgba_image(&synth_icon));

        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let regions = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.75, Some(2), &icons);

        assert!(
            regions.len() >= 9,
            "expected >=9 hit regions, got {}",
            regions.len()
        );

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
            "Direct2D minimap overlay must stay >88% transparent, got {:.2}%",
            transparent_ratio * 100.0
        );
        assert!(
            map_drawn > 500,
            "expected vector rings/labels drawn on minimap, got {map_drawn} px"
        );
    }

    #[test]
    fn render_farm_route_overlay_draws_route_and_keeps_minimap_mostly_transparent() {
        let layout = test_layout();
        let route = FarmRoutePlan {
            patch: TARGET_DOTA_PATCH.to_string(),
            minute_bucket: 15,
            secs_left_in_minute: 28,
            planned_at_clock: 932,
            total_expected_gold: 430,
            total_expected_xp: 610,
            steps: vec![
                crate::farm_planner::FarmRouteStep {
                    step_index: 1,
                    kind: FarmStepKind::LaneWave,
                    node_key: "lane:2:930".to_string(),
                    label_zh: "下路兵线".to_string(),
                    world_pos: [600.0, -6100.0],
                    uv: [0.54, 0.82],
                    zone_id: TacticalZoneId::RadiantMainJungle,
                    eta_secs: 4.5,
                    clear_secs: 4.0,
                    is_next_minute: false,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    waypoints_uv: Vec::new(),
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
                    world_pos: [-1400.0, -3400.0],
                    uv: [0.43, 0.68],
                    zone_id: TacticalZoneId::RadiantMainJungle,
                    eta_secs: 14.0,
                    clear_secs: 4.8,
                    is_next_minute: false,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    waypoints_uv: Vec::new(),
                    expected_gold: 112.0,
                    expected_xp: 175.0,
                    risk_score: 0.12,
                    stack_second: None,
                },
                crate::farm_planner::FarmRouteStep {
                    step_index: 3,
                    kind: FarmStepKind::AncientCamp,
                    node_key: "camp_next:2".to_string(),
                    label_zh: "2层远古".to_string(),
                    world_pos: [-5024.0, -96.0],
                    uv: [0.24, 0.51],
                    zone_id: TacticalZoneId::RadiantTriangle,
                    eta_secs: 30.5,
                    clear_secs: 6.5,
                    is_next_minute: true,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    waypoints_uv: Vec::new(),
                    expected_gold: 220.0,
                    expected_xp: 310.0,
                    risk_score: 0.10,
                    stack_second: None,
                },
            ],
            summary_short: "剩28s +430g · 下路兵线→主野大野 ⇢ 2层远古".to_string(),
            replan_reason: "初始化路线".to_string(),
            role_style: crate::hero_farm_profile::FarmRoleStyle::SafeCarry,
        };
        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 932,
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
                center_uv: [0.70, 0.30],
                radius_uv: 0.11,
                danger_score: 0.78,
                farm_yield_score: 0.70,
                farm_rec_score: 0.05,
                risk_level: RiskLevel::Critical,
                expected_enemies: 1.5,
                top_threat_hero: Some(2),
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "高危".to_string(),
                threat_source: ZoneThreatSource::FogAmbush,
                anchor_uv: None,
                map_tag_short: "疑抓".to_string(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            }],
            top_safe_farm: vec![TacticalZoneId::RadiantMainJungle],
            top_danger_zones: vec![TacticalZoneId::DireTriangle],
            hunt_targets: Vec::new(),
            enemies: Vec::new(),
            summary_line: route.summary_short.clone(),
            farm_route: Some(route),
            simulated_enemy_waves: Vec::new(),
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
        };

        let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.85, None, &icons);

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
            transparent_ratio > 0.86,
            "Direct2D farm route overlay must keep >86% minimap transparent, got {:.2}%",
            transparent_ratio * 100.0
        );
        assert!(
            map_drawn > 1200,
            "expected Step 1 glow beacon, Step 2, anchor diamond, and danger wash drawn, got {map_drawn} px"
        );
    }

    #[test]
    fn b3_farm_route_polyline_renders_bent_waypoints_without_straight_line_shortcut() {
        let layout = test_layout();
        // Self at (0.28, 0.72), Step 1 at (0.64, 0.72), bent north via ramp corner (0.46, 0.44).
        let route = FarmRoutePlan {
            patch: TARGET_DOTA_PATCH.to_string(),
            minute_bucket: 15,
            secs_left_in_minute: 35,
            planned_at_clock: 925,
            total_expected_gold: 115,
            total_expected_xp: 175,
            steps: vec![crate::farm_planner::FarmRouteStep {
                step_index: 1,
                kind: FarmStepKind::NeutralCamp,
                node_key: "camp:5".to_string(),
                label_zh: "内野大野".to_string(),
                world_pos: [1200.0, -3500.0],
                uv: [0.64, 0.72],
                zone_id: TacticalZoneId::RadiantMainJungle,
                eta_secs: 4.5,
                clear_secs: 4.5,
                is_next_minute: false,
                via_twin_gate: false,
                twin_gate_uvs: None,
                via_tp: false,
                tp_tower_uv: None,
                waypoints_uv: vec![[0.46, 0.44]],
                expected_gold: 115.0,
                expected_xp: 175.0,
                risk_score: 0.12,
                stack_second: None,
            }],
            summary_short: "剩35s +115g · 内野大野".to_string(),
            replan_reason: "初始化路线".to_string(),
            role_style: crate::hero_farm_profile::FarmRoleStyle::SafeCarry,
        };
        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 925,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: Some([0.28, 0.72]),
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: Vec::new(),
            top_safe_farm: Vec::new(),
            top_danger_zones: Vec::new(),
            hunt_targets: Vec::new(),
            enemies: Vec::new(),
            summary_line: route.summary_short.clone(),
            farm_route: Some(route),
            simulated_enemy_waves: Vec::new(),
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
        };
        let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.85, None, &icons);

        let sample_box_max_alpha = |ov_u: f32, ov_v: f32, r_px: i32| -> u8 {
            let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(ov_u, ov_v);
            let cx = (bu.clamp(0.03, 0.97) * layout.map_w as f32).round() as i32;
            let cy = (layout.strip_h as f32 + bv.clamp(0.03, 0.97) * layout.map_h as f32).round()
                as i32;
            let mut max_a = 0u8;
            for dy in -r_px..=r_px {
                for dx in -r_px..=r_px {
                    let x = cx + dx;
                    let y = cy + dy;
                    if x >= 0
                        && y >= layout.strip_h as i32
                        && (x as u32) < layout.win_w
                        && (y as u32) < layout.win_h
                    {
                        let a = buf[((y as u32 * layout.win_w + x as u32) * 4 + 3) as usize];
                        max_a = max_a.max(a);
                    }
                }
            }
            max_a
        };

        let corner_alpha = sample_box_max_alpha(0.46, 0.44, 4);
        let wall_shortcut_alpha = sample_box_max_alpha(0.46, 0.72, 3);
        assert!(
            corner_alpha >= 120,
            "B3 polyline must paint the bent GridNav corner waypoint (alpha={corner_alpha})"
        );
        assert_eq!(
            wall_shortcut_alpha, 0,
            "B3 polyline must NOT cut straight through the wall midpoint between self and Step 1"
        );
    }

    #[test]
    fn render_ghost_avatar_at_last_seen_uv_and_skips_visible_or_dead_enemies() {
        let layout = test_layout();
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
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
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
        let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.80, None, &icons);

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
        let layout = test_layout();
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
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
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
        let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.80, None, &icons);

        let [bu, bv] = MapOverviewBounds::overview_uv_to_block_uv(flash_uv[0], flash_uv[1]);
        let cx = (bu * layout.map_w as f32).round() as i32;
        let cy = layout.strip_h as i32 + (bv * layout.map_h as f32).round() as i32;
        let mut amber_ring_px = 0usize;
        for dy in -28..=28 {
            for dx in -28..=28 {
                let d = ((dx * dx + dy * dy) as f32).sqrt();
                if (19.0..=27.0).contains(&d) {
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

    #[test]
    fn direct2d_safe_state_suppresses_low_danger_clutter_and_keeps_minimap_ultra_clean() {
        let layout = test_layout();
        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 600,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: Some([0.32, 0.72]),
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: vec![ZoneDecisionState {
                zone_id: TacticalZoneId::MidRiver,
                zh_name: "中路河道".to_string(),
                center_uv: [0.50, 0.50],
                radius_uv: 0.11,
                danger_score: 0.25, // Below 0.42 danger gate -> must stay completely hidden!
                farm_yield_score: 0.50,
                farm_rec_score: 0.40,
                risk_level: RiskLevel::Safe,
                expected_enemies: 0.2,
                top_threat_hero: None,
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "安全".to_string(),
                threat_source: ZoneThreatSource::None,
                anchor_uv: None,
                map_tag_short: String::new(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            }],
            top_safe_farm: Vec::new(),
            top_danger_zones: vec![TacticalZoneId::MidRiver],
            hunt_targets: Vec::new(),
            enemies: Vec::new(),
            summary_line: "安全发育".to_string(),
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
        };

        let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &snap, 0.80, None, &icons);

        let mut non_zero_map_px = 0usize;
        for y in layout.strip_h..layout.win_h {
            for x in 0..layout.win_w {
                if buf[((y * layout.win_w + x) * 4 + 3) as usize] > 0 {
                    non_zero_map_px += 1;
                }
            }
        }
        assert_eq!(
            non_zero_map_px, 0,
            "safe low-danger zone (<0.42) with no active route must leave minimap 100% transparent"
        );
    }

    #[test]
    fn direct2d_reused_gpu_context_renders_full_tactical_frame_fast() {
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Texture2D, D3D11_BIND_RENDER_TARGET, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
        };

        let layout = test_layout();
        let route = FarmRoutePlan {
            patch: TARGET_DOTA_PATCH.to_string(),
            minute_bucket: 15,
            secs_left_in_minute: 28,
            planned_at_clock: 932,
            total_expected_gold: 430,
            total_expected_xp: 610,
            steps: vec![
                crate::farm_planner::FarmRouteStep {
                    step_index: 1,
                    kind: FarmStepKind::LaneWave,
                    node_key: "lane:2:930".to_string(),
                    label_zh: "下路兵线".to_string(),
                    world_pos: [600.0, -6100.0],
                    uv: [0.54, 0.82],
                    zone_id: TacticalZoneId::RadiantMainJungle,
                    eta_secs: 4.5,
                    clear_secs: 4.0,
                    is_next_minute: false,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    waypoints_uv: Vec::new(),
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
                    world_pos: [-1400.0, -3400.0],
                    uv: [0.43, 0.68],
                    zone_id: TacticalZoneId::RadiantMainJungle,
                    eta_secs: 14.0,
                    clear_secs: 4.8,
                    is_next_minute: false,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    waypoints_uv: Vec::new(),
                    expected_gold: 112.0,
                    expected_xp: 175.0,
                    risk_score: 0.12,
                    stack_second: None,
                },
                crate::farm_planner::FarmRouteStep {
                    step_index: 3,
                    kind: FarmStepKind::AncientCamp,
                    node_key: "camp_next:2".to_string(),
                    label_zh: "2层远古".to_string(),
                    world_pos: [-5024.0, -96.0],
                    uv: [0.24, 0.51],
                    zone_id: TacticalZoneId::RadiantTriangle,
                    eta_secs: 30.5,
                    clear_secs: 6.5,
                    is_next_minute: true,
                    via_twin_gate: false,
                    twin_gate_uvs: None,
                    via_tp: false,
                    tp_tower_uv: None,
                    waypoints_uv: Vec::new(),
                    expected_gold: 220.0,
                    expected_xp: 310.0,
                    risk_score: 0.10,
                    stack_second: None,
                },
            ],
            summary_short: "剩28s +430g · 下路兵线→主野大野 ⇢ 2层远古".to_string(),
            replan_reason: "初始化路线".to_string(),
            role_style: crate::hero_farm_profile::FarmRoleStyle::SafeCarry,
        };
        let snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 932,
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
                center_uv: [0.70, 0.30],
                radius_uv: 0.11,
                danger_score: 0.78,
                farm_yield_score: 0.70,
                farm_rec_score: 0.05,
                risk_level: RiskLevel::Critical,
                expected_enemies: 1.5,
                top_threat_hero: Some(2),
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "高危".to_string(),
                threat_source: ZoneThreatSource::FogAmbush,
                anchor_uv: None,
                map_tag_short: "疑抓".to_string(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            }],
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
                missing_secs: 5,
                last_seen_uv: Some([0.65, 0.35]),
                last_facing_world: Some([-0.707, -0.707]),
                last_facing_confidence: 0.80,
                predicted_zone: TacticalZoneId::DireTriangle,
                predicted_uv: [0.66, 0.36],
                predicted_prob: 0.58,
                needs_inspect: false,
                inspect_hint: None,
                item_badges: Vec::new(),
            }],
            summary_line: route.summary_short.clone(),
            farm_route: Some(route),
            simulated_enemy_waves: Vec::new(),
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
        };

        let mut icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let synth_icon = image::RgbaImage::from_pixel(32, 32, image::Rgba([220, 60, 40, 255]));
        icons.insert(2, CachedHeroIcon::from_rgba_image(&synth_icon));

        unsafe {
            let mut res = D2dResources::new(true).expect("D2D hardware/WARP init");
            res.sync_gpu_icons(&icons);
            let rt_desc = D3D11_TEXTURE2D_DESC {
                Width: layout.win_w,
                Height: layout.win_h,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let mut rt_tex: Option<ID3D11Texture2D> = None;
            res.d3d_device
                .CreateTexture2D(&rt_desc, None, Some(&mut rt_tex))
                .expect("create RT texture");
            let surface: IDXGISurface = rt_tex.expect("RT tex").cast().expect("cast IDXGISurface");
            let bmp_props = D2D1_BITMAP_PROPERTIES1 {
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                dpiX: 96.0,
                dpiY: 96.0,
                bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                ..Default::default()
            };
            let target_bmp = res
                .d2d_ctx
                .CreateBitmapFromDxgiSurface(&surface, Some(&bmp_props))
                .expect("create D2D target bitmap");
            res.d2d_ctx.SetTarget(&target_bmp);

            // Warm up text format & glyph atlas cache (1st frame)
            res.d2d_ctx.BeginDraw();
            let _ = draw_overlay_d2d(&mut res, layout, &snap, 0.85, None, 0.5);
            res.d2d_ctx.EndDraw(None, None).expect("warmup EndDraw");

            let frames = 30u32;
            let t0 = Instant::now();
            for i in 0..frames {
                let p = (i as f32 / frames as f32) * std::f32::consts::TAU;
                res.d2d_ctx.BeginDraw();
                let _ = draw_overlay_d2d(&mut res, layout, &snap, 0.85, None, 0.5 + 0.5 * p.sin());
                res.d2d_ctx.EndDraw(None, None).expect("bench EndDraw");
            }
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
            println!(
                "Direct2D GPU reused-context avg frame time ({frames} frames): {avg_ms:.3} ms"
            );
            assert!(
                avg_ms < 25.0,
                "Direct2D frame render exceeded 25ms budget: {avg_ms:.3} ms"
            );
        }
    }

    #[test]
    #[ignore = "live desktop DWM verification of real TacticalOverlayWindow locked & unlocked cross-process click-through"]
    fn verify_live_overlay_window_never_blocks_minimap_across_processes() {
        let mut cfg = AppConfig::default();
        // Put the test overlay in a small top-left region (does not disturb the bottom-left minimap)
        cfg.tactical.minimap_rect = crate::config::NormRect {
            x: 0.01,
            y: 0.12,
            w: 0.12,
            h: 0.20,
        };
        let mut overlay = TacticalOverlayWindow::create(&cfg, true, |_| {})
            .expect("TacticalOverlayWindow::create");

        let mut snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 600,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: Some([0.35, 0.72]),
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: Vec::new(),
            top_safe_farm: Vec::new(),
            top_danger_zones: Vec::new(),
            hunt_targets: Vec::new(),
            enemies: Vec::new(),
            summary_line: "穿透验证".to_string(),
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
        };

        let query_xproc = |sx: i32, sy: i32| -> usize {
            let script = format!(
                "import ctypes; from ctypes import wintypes; u=ctypes.windll.user32; u.WindowFromPoint.argtypes=[wintypes.POINT]; u.WindowFromPoint.restype=wintypes.HWND; print(u.WindowFromPoint(wintypes.POINT({sx},{sy})))"
            );
            let out = std::process::Command::new("tools\\fog_model\\.venv\\Scripts\\python.exe")
                .args(["-c", &script])
                .output()
                .expect("python WindowFromPoint");
            String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse::<usize>()
                .unwrap_or(0)
        };

        let vis_id = overlay.hwnd.0 as usize;
        let hit_id = overlay.strip_hit_hwnd.map(|h| h.0 as usize).unwrap_or(0);
        let map_pt_x = overlay.layout.win_x + (overlay.layout.map_w as i32) / 2;
        let map_pt_y = overlay.layout.win_y
            + overlay.layout.strip_h as i32
            + (overlay.layout.map_h as i32) / 2;

        // 1. Locked mode: NEITHER top strip NOR minimap may intercept cross-process clicks
        overlay.render_snapshot(&snap, 0.80, true);
        std::thread::sleep(std::time::Duration::from_millis(80));
        let regions = overlay.hit_state.lock().unwrap().regions.clone();
        assert!(!regions.is_empty(), "expected strip mode button hit region");
        let btn = &regions[0];
        let btn_pt_x = overlay.layout.win_x + (btn.x + btn.w * 0.5).round() as i32;
        let btn_pt_y = overlay.layout.win_y + (btn.y + btn.h * 0.5).round() as i32;

        let locked_map_hwnd = query_xproc(map_pt_x, map_pt_y);
        let locked_btn_hwnd = query_xproc(btn_pt_x, btn_pt_y);
        assert_ne!(
            locked_map_hwnd, vis_id,
            "locked minimap blocked by visual hwnd!"
        );
        assert_ne!(
            locked_map_hwnd, hit_id,
            "locked minimap blocked by strip hit hwnd!"
        );
        assert_ne!(
            locked_btn_hwnd, vis_id,
            "locked strip blocked by visual hwnd!"
        );
        assert_ne!(
            locked_btn_hwnd, hit_id,
            "locked strip blocked by strip hit hwnd!"
        );

        // 2. Unlocked mode: top strip button IS clickable via strip_hit_hwnd, minimap STILL 100% click-through!
        snap.click_through = false;
        overlay.set_click_through(false);
        overlay.render_snapshot(&snap, 0.80, true);
        std::thread::sleep(std::time::Duration::from_millis(80));

        let unlocked_map_hwnd = query_xproc(map_pt_x, map_pt_y);
        let unlocked_btn_hwnd = query_xproc(btn_pt_x, btn_pt_y);
        assert_ne!(
            unlocked_map_hwnd, vis_id,
            "unlocked minimap MUST NOT be blocked by visual hwnd!"
        );
        assert_ne!(
            unlocked_map_hwnd, hit_id,
            "unlocked minimap MUST NOT be blocked by strip hit hwnd!"
        );
        assert_eq!(
            unlocked_btn_hwnd, hit_id,
            "unlocked top strip button should be clickable via strip_hit_hwnd"
        );
        println!(
            "PASS: locked(map_ok, strip_pass_through) + unlocked(map_100%_pass_through, strip_btn_clickable)"
        );
    }

    #[test]
    fn render_p2_risk_cloud_evacuation_and_hunt_counter_gank_keep_transparency_clean() {
        let layout = test_layout();
        let mut field = vec![0u8; 32 * 32];
        // Paint a localized high-risk blob centered around (22, 10) in overview space
        for gy in 7..=13 {
            for gx in 19..=25 {
                let d2 = ((gx as f32 - 22.0).powi(2) + (gy as f32 - 10.0).powi(2)).sqrt();
                let v = (0.85 * (-d2 * d2 / 8.0).exp()).clamp(0.0, 1.0);
                field[gy * 32 + gx] = (v * 255.0).round() as u8;
            }
        }
        let farm_snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 1020,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: Some([0.48, 0.52]),
            smoke_risk: RiskLevel::Critical,
            global_alerts: Vec::new(),
            zones: vec![
                ZoneDecisionState {
                    zone_id: TacticalZoneId::RadiantTriangle,
                    zh_name: "天辉三角区".to_string(),
                    center_uv: [0.28, 0.56],
                    radius_uv: 0.10,
                    danger_score: 0.14,
                    farm_yield_score: 0.85,
                    farm_rec_score: 0.78,
                    risk_level: RiskLevel::Safe,
                    expected_enemies: 0.05,
                    top_threat_hero: None,
                    has_ally_tower: true,
                    has_ally_vision: false,
                    reason_short: "入口有眼".to_string(),
                    threat_source: ZoneThreatSource::None,
                    anchor_uv: None,
                    map_tag_short: String::new(),
                    barrier_vision: 0.80,
                    ally_backup_count: 1,
                },
                ZoneDecisionState {
                    zone_id: TacticalZoneId::DireTriangle,
                    zh_name: "夜魇三角区".to_string(),
                    center_uv: [0.68, 0.34],
                    radius_uv: 0.11,
                    danger_score: 0.78,
                    farm_yield_score: 0.70,
                    farm_rec_score: 0.0,
                    risk_level: RiskLevel::Critical,
                    expected_enemies: 2.1,
                    top_threat_hero: Some(2),
                    has_ally_tower: false,
                    has_ally_vision: false,
                    reason_short: "斧王疑抓12s".to_string(),
                    threat_source: ZoneThreatSource::SmokeFog,
                    anchor_uv: Some([0.70, 0.31]),
                    map_tag_short: "雾危".to_string(),
                    barrier_vision: 0.0,
                    ally_backup_count: 0,
                },
            ],
            top_safe_farm: vec![TacticalZoneId::RadiantTriangle],
            top_danger_zones: vec![TacticalZoneId::DireTriangle],
            hunt_targets: Vec::new(),
            enemies: Vec::new(),
            summary_line: "⚠撤退→天辉三角区 · 危:夜魇三角区(雾危)".to_string(),
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
            self_danger_level: RiskLevel::Danger,
            self_danger_score: 0.66,
            evacuating: true,
            evacuation_safe_zones: vec![TacticalZoneId::RadiantTriangle],
            risk_field_32: field,
            threat_tracks: vec![ThreatTrack {
                track_id: 1,
                uv: [0.70, 0.31],
                radius_uv: 0.11,
                score: 0.78,
                risk_level: RiskLevel::Critical,
                kind: ThreatTrackKind::SmokeFog,
                zone_id: TacticalZoneId::DireTriangle,
                label: "雾危".to_string(),
                opacity: 0.95,
                confirmed: true,
                age_secs: 2.8,
                missing_ttl_secs: 2.4,
            }],
            hunt_counter_gank_zones: Vec::new(),
        };

        let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer_d2d(&mut buf, layout, &farm_snap, 0.80, None, &icons);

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
        let trans_ratio = map_transparent as f32 / map_total as f32;
        assert!(
            trans_ratio > 0.78,
            "P2 risk cloud + evacuation must keep minimap mostly transparent, got {:.2}%",
            trans_ratio * 100.0
        );
        assert!(
            map_drawn > 1500,
            "expected GPU risk cloud, danger ring, evacuation pocket, and self retreat cue, got {map_drawn} px"
        );

        // Hunt mode counter-gank overlay rendering verification
        let hunt_snap = TacticalSnapshotPayload {
            mode: TacticalHudMode::Hunt,
            smoke_risk: RiskLevel::Safe,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            hunt_targets: vec![crate::tactical_engine::HuntTargetRec {
                hero_id: 18,
                hero_name: "斯温".to_string(),
                assigned_pos: 1,
                visible_now: true,
                missing_secs: 0,
                primary_zone: TacticalZoneId::DireTriangle,
                primary_zone_name: "夜魇三角区".to_string(),
                primary_uv: [0.68, 0.34],
                primary_prob: 0.92,
                secondary_zone: None,
                isolation_score: 0.52,
                counter_gank_risk: RiskLevel::Danger,
                gank_window_score: 0.65,
                approach_secs: 10.0,
                defensive_items: Vec::new(),
                reason_short: "谨防反蹲/抱团".to_string(),
            }],
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: vec![crate::tactical_engine::HuntCounterGankZone {
                zone_id: TacticalZoneId::MidRiver,
                anchor_uv: [0.50, 0.50],
                risk_level: RiskLevel::Danger,
                expected_backup: 1.5,
                label_short: "疑2援".to_string(),
            }],
            ..farm_snap
        };
        let mut hbuf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
        let _ = render_into_pargb_buffer_d2d(&mut hbuf, layout, &hunt_snap, 0.80, None, &icons);
        let mut hunt_drawn = 0usize;
        for y in layout.strip_h..layout.win_h {
            for x in 0..layout.win_w {
                if hbuf[((y * layout.win_w + x) * 4 + 3) as usize] > 0 {
                    hunt_drawn += 1;
                }
            }
        }
        assert!(
            hunt_drawn > 800,
            "Hunt mode must render target reticle + counter-gank warning + connector, got {hunt_drawn} px"
        );
    }

    #[test]
    fn empty_or_unconfirmed_threat_tracks_never_fallback_to_discrete_danger_rings() {
        let layout = test_layout();
        let base_snap = TacticalSnapshotPayload {
            patch: TARGET_DOTA_PATCH.to_string(),
            clock_time: 720,
            daytime: true,
            mode: TacticalHudMode::Farm,
            click_through: true,
            ally_side: Side::Radiant,
            self_uv: None,
            smoke_risk: RiskLevel::Safe,
            global_alerts: Vec::new(),
            zones: vec![ZoneDecisionState {
                zone_id: TacticalZoneId::DireTriangle,
                zh_name: "夜魇三角".to_string(),
                center_uv: [0.68, 0.34],
                radius_uv: 0.11,
                danger_score: 0.85,
                farm_yield_score: 0.70,
                farm_rec_score: 0.0,
                risk_level: RiskLevel::Critical,
                expected_enemies: 1.8,
                top_threat_hero: Some(2),
                has_ally_tower: false,
                has_ally_vision: false,
                reason_short: "高危".to_string(),
                threat_source: ZoneThreatSource::FogAmbush,
                anchor_uv: Some([0.68, 0.34]),
                map_tag_short: "疑抓".to_string(),
                barrier_vision: 0.0,
                ally_backup_count: 0,
            }],
            top_safe_farm: Vec::new(),
            top_danger_zones: vec![TacticalZoneId::DireTriangle],
            hunt_targets: Vec::new(),
            enemies: Vec::new(),
            summary_line: String::new(),
            farm_route: None,
            simulated_enemy_waves: Vec::new(),
            self_danger_level: RiskLevel::Safe,
            self_danger_score: 0.0,
            evacuating: false,
            evacuation_safe_zones: Vec::new(),
            risk_field_32: Vec::new(),
            threat_tracks: Vec::new(),
            hunt_counter_gank_zones: Vec::new(),
        };
        let icons: HashMap<u32, Option<CachedHeroIcon>> = HashMap::new();
        let count_map_px = |snap: &TacticalSnapshotPayload| -> usize {
            let mut buf = vec![0xFFu8; (layout.win_w * layout.win_h * 4) as usize];
            let _ = render_into_pargb_buffer_d2d(&mut buf, layout, snap, 0.80, None, &icons);
            let mut drawn = 0usize;
            for y in layout.strip_h..layout.win_h {
                for x in 0..layout.win_w {
                    if buf[((y * layout.win_w + x) * 4 + 3) as usize] > 0 {
                        drawn += 1;
                    }
                }
            }
            drawn
        };
        // Empty `threat_tracks` (e.g. during < 1.2s confirmation warmup) MUST draw 0 ring pixels
        assert_eq!(
            count_map_px(&base_snap),
            0,
            "empty threat_tracks must never fall back to discrete top_danger_zones rings"
        );
        // Confirmed ThreatTrack draws ring + label cleanly
        let confirmed_snap = TacticalSnapshotPayload {
            threat_tracks: vec![ThreatTrack {
                track_id: 7,
                uv: [0.68, 0.34],
                radius_uv: 0.11,
                score: 0.85,
                risk_level: RiskLevel::Critical,
                kind: ThreatTrackKind::FogAmbush,
                zone_id: TacticalZoneId::DireTriangle,
                label: "疑抓".to_string(),
                opacity: 0.90,
                confirmed: true,
                age_secs: 2.0,
                missing_ttl_secs: 2.4,
            }],
            ..base_snap
        };
        assert!(
            count_map_px(&confirmed_snap) > 300,
            "confirmed ThreatTrack must render dashed ring and label"
        );
    }
}
