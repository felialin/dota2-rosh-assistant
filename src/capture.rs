use crate::config::NormRect;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, RgbaImage};
use serde::Serialize;
use std::io::Cursor;
use std::path::Path;
use std::sync::atomic::{AtomicIsize, Ordering};
use windows::core::BOOL;
use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT};
use windows::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject,
    EnumDisplayMonitors, GetDC, GetDIBits, GetMonitorInfoW, MonitorFromWindow, ReleaseDC,
    SelectObject, SetStretchBltMode, StretchBlt, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
    DIB_RGB_COLORS, HALFTONE, HDC, HGDIOBJ, HMONITOR, MONITORINFO, MONITORINFOEXW,
    MONITOR_DEFAULTTONEAREST, SRCCOPY,
};
use windows::Win32::System::Com::CoFreeUnusedLibraries;
use windows::Win32::System::Threading::{GetCurrentProcess, SetProcessWorkingSetSize};
use windows::Win32::UI::HiDpi::{
    SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetAncestor, GetClassNameW, GetForegroundWindow, GetSystemMetrics, GetWindowTextW,
    GetWindowThreadProcessId, IsWindowVisible, SetWindowDisplayAffinity, WindowFromPoint, GA_ROOT,
    MONITORINFOF_PRIMARY, SM_CXSCREEN, SM_CYSCREEN, WDA_EXCLUDEFROMCAPTURE,
};

/// `-1` = Auto (follow Dota 2 window's monitor, fallback to primary); `>= 0` = explicit index in `enumerate_monitors()`.
static ACTIVE_MONITOR_INDEX: AtomicIsize = AtomicIsize::new(-1);

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MonitorInfo {
    pub index: usize,
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

impl MonitorInfo {
    pub fn label(&self) -> String {
        let tag = if self.is_primary { "主屏" } else { "副屏" };
        format!(
            "显示器 {} ({} {}x{} @{},{})",
            self.index + 1,
            tag,
            self.width,
            self.height,
            self.x,
            self.y
        )
    }
}

/// Updates the process-wide capture/overlay monitor preference (`None` = auto follow Dota 2).
pub fn set_capture_monitor_index(index: Option<usize>) {
    let val = index.map(|i| i as isize).unwrap_or(-1);
    ACTIVE_MONITOR_INDEX.store(val, Ordering::Relaxed);
}

pub fn capture_monitor_index() -> Option<usize> {
    let val = ACTIVE_MONITOR_INDEX.load(Ordering::Relaxed);
    if val >= 0 {
        Some(val as usize)
    } else {
        None
    }
}

unsafe extern "system" fn enum_monitors_proc(
    hmon: HMONITOR,
    _hdc: HDC,
    _rect: *mut RECT,
    data: LPARAM,
) -> BOOL {
    let out = &mut *(data.0 as *mut Vec<MonitorInfo>);
    let mut mi = MONITORINFOEXW::default();
    mi.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
    if GetMonitorInfoW(hmon, &mut mi.monitorInfo as *mut MONITORINFO).as_bool() {
        let rc = mi.monitorInfo.rcMonitor;
        let width = (rc.right - rc.left).max(1) as u32;
        let height = (rc.bottom - rc.top).max(1) as u32;
        let is_primary = (mi.monitorInfo.dwFlags & MONITORINFOF_PRIMARY) != 0;
        let end = mi
            .szDevice
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(mi.szDevice.len());
        let name = String::from_utf16_lossy(&mi.szDevice[..end]);
        out.push(MonitorInfo {
            index: 0,
            name,
            x: rc.left,
            y: rc.top,
            width,
            height,
            is_primary,
        });
    }
    BOOL(1)
}

/// Lists all attached Windows monitors, ordered with the primary monitor first (index 0)
/// followed by secondary monitors sorted left-to-right, top-to-bottom.
pub fn enumerate_monitors() -> Vec<MonitorInfo> {
    let mut list: Vec<MonitorInfo> = Vec::new();
    unsafe {
        let _ = EnumDisplayMonitors(
            None,
            None,
            Some(enum_monitors_proc),
            LPARAM(&mut list as *mut Vec<MonitorInfo> as isize),
        );
    }
    if list.is_empty() {
        let (w, h) = primary_screen_size();
        list.push(MonitorInfo {
            index: 0,
            name: "DISPLAY1".to_string(),
            x: 0,
            y: 0,
            width: w,
            height: h,
            is_primary: true,
        });
        return list;
    }
    list.sort_by(|a, b| {
        b.is_primary
            .cmp(&a.is_primary)
            .then_with(|| a.x.cmp(&b.x))
            .then_with(|| a.y.cmp(&b.y))
    });
    for (idx, m) in list.iter_mut().enumerate() {
        m.index = idx;
    }
    list
}

unsafe extern "system" fn enum_dota2_window_proc(hwnd: HWND, data: LPARAM) -> BOOL {
    if !IsWindowVisible(hwnd).as_bool() {
        return BOOL(1);
    }
    let mut title_buf = [0u16; 256];
    let title_len = GetWindowTextW(hwnd, &mut title_buf);
    if title_len <= 0 {
        return BOOL(1);
    }
    let title = String::from_utf16_lossy(&title_buf[..title_len as usize]).to_lowercase();
    let mut class_buf = [0u16; 128];
    let class_len = GetClassNameW(hwnd, &mut class_buf);
    let class_name = if class_len > 0 {
        String::from_utf16_lossy(&class_buf[..class_len as usize]).to_lowercase()
    } else {
        String::new()
    };
    let mut pid: u32 = 0;
    let _ = GetWindowThreadProcessId(hwnd, Some(&mut pid));
    if is_dota2_window_identity(&title, &class_name, pid, std::process::id(), false) {
        let target = &mut *(data.0 as *mut Option<HWND>);
        *target = Some(hwnd);
        return BOOL(0);
    }
    BOOL(1)
}

fn find_dota2_hwnd() -> Option<HWND> {
    let mut found: Option<HWND> = None;
    unsafe {
        let _ = EnumWindows(
            Some(enum_dota2_window_proc),
            LPARAM(&mut found as *mut Option<HWND> as isize),
        );
    }
    found
}

fn monitor_info_for_hwnd(hwnd: HWND) -> Option<MonitorInfo> {
    unsafe {
        let hmon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if hmon.is_invalid() {
            return None;
        }
        let mut mi = MONITORINFOEXW::default();
        mi.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        if !GetMonitorInfoW(hmon, &mut mi.monitorInfo as *mut MONITORINFO).as_bool() {
            return None;
        }
        let rc = mi.monitorInfo.rcMonitor;
        let is_primary = (mi.monitorInfo.dwFlags & MONITORINFOF_PRIMARY) != 0;
        let end = mi
            .szDevice
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(mi.szDevice.len());
        let name = String::from_utf16_lossy(&mi.szDevice[..end]);
        Some(MonitorInfo {
            index: 0,
            name,
            x: rc.left,
            y: rc.top,
            width: (rc.right - rc.left).max(1) as u32,
            height: (rc.bottom - rc.top).max(1) as u32,
            is_primary,
        })
    }
}

/// Resolves the currently active capture/overlay monitor:
/// - Explicit `capture_monitor_index` if configured and still connected
/// - Otherwise the monitor hosting the visible `Dota 2` window (auto-tracking)
/// - Otherwise the Windows primary monitor.
pub fn active_monitor_info() -> MonitorInfo {
    let monitors = enumerate_monitors();
    if let Some(idx) = capture_monitor_index() {
        if let Some(m) = monitors.get(idx) {
            return m.clone();
        }
    }
    if let Some(hwnd) = find_dota2_hwnd() {
        if let Some(dota_mon) = monitor_info_for_hwnd(hwnd) {
            if let Some(matched) = monitors.iter().find(|m| {
                m.x == dota_mon.x
                    && m.y == dota_mon.y
                    && m.width == dota_mon.width
                    && m.height == dota_mon.height
            }) {
                return matched.clone();
            }
            return dota_mon;
        }
    }
    monitors.into_iter().next().unwrap_or_else(|| {
        let (w, h) = primary_screen_size();
        MonitorInfo {
            index: 0,
            name: "DISPLAY1".to_string(),
            x: 0,
            y: 0,
            width: w,
            height: h,
            is_primary: true,
        }
    })
}

/// Releases unused COM/WinRT libraries and asks Windows to trim the process working set.
pub fn trim_process_memory() {
    unsafe {
        CoFreeUnusedLibraries();
        let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}

/// Makes the HUD overlay window invisible to GDI BitBlt / screen captures (Windows 10 2004+),
/// so dragging the HUD over Dota 2's top bar never occludes portrait/role recognition!
pub fn exclude_window_from_capture(raw_hwnd: isize) {
    if raw_hwnd == 0 {
        return;
    }
    unsafe {
        let _ = SetWindowDisplayAffinity(HWND(raw_hwnd as *mut _), WDA_EXCLUDEFROMCAPTURE);
    }
}

fn foreground_window_identity() -> Option<(String, String, u32)> {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.0.is_null() {
            return None;
        }
        let mut title_buf = [0u16; 256];
        let title_len = GetWindowTextW(hwnd, &mut title_buf);
        if title_len <= 0 {
            return None;
        }
        let title = String::from_utf16_lossy(&title_buf[..title_len as usize]).to_lowercase();

        let mut class_buf = [0u16; 128];
        let class_len = GetClassNameW(hwnd, &mut class_buf);
        let class_name = if class_len > 0 {
            String::from_utf16_lossy(&class_buf[..class_len as usize]).to_lowercase()
        } else {
            String::new()
        };

        let mut pid: u32 = 0;
        let _ = GetWindowThreadProcessId(hwnd, Some(&mut pid));
        Some((title, class_name, pid))
    }
}

fn is_dota2_window_identity(
    title_lower: &str,
    class_lower: &str,
    fg_pid: u32,
    self_pid: u32,
    allow_own_hud: bool,
) -> bool {
    let trimmed = title_lower.trim();
    let is_dota_game = trimmed == "dota 2"
        || (class_lower == "sdl_app" && (trimmed == "dota2" || trimmed.starts_with("dota 2")));
    if is_dota_game {
        return true;
    }
    if allow_own_hud && fg_pid == self_pid && trimmed.contains("r.o.s.h.") {
        // Allow our own transparent/excluded HUD window while excluding modal calibration or webviews.
        return !trimmed.contains("校准")
            && !trimmed.contains("stratz")
            && !trimmed.contains("d2pt");
    }
    false
}

/// Returns true strictly if Dota 2 itself is currently the foreground window (excludes our own HUD).
pub fn is_dota2_foreground_strict() -> bool {
    let self_pid = std::process::id();
    foreground_window_identity()
        .map(|(t, c, pid)| is_dota2_window_identity(&t, &c, pid, self_pid, false))
        .unwrap_or(false)
}

/// Returns true if Dota 2 (or our own R.O.S.H. HUD window) is currently the foreground window.
/// Prevents scanning random desktop/IDE/browser windows whose titles happen to contain "dota2".
pub fn is_dota2_foreground() -> bool {
    let self_pid = std::process::id();
    foreground_window_identity()
        .map(|(t, c, pid)| is_dota2_window_identity(&t, &c, pid, self_pid, true))
        .unwrap_or(false)
}

/// Returns true if Dota 2 is foreground OR its draft top-bar strip (both Radiant & Dire sides)
/// is visibly uncovered on the primary monitor (e.g. Borderless Window while the user briefly
/// focuses a side window or notification). Returns false when minimized or covered by another app.
pub fn is_dota2_topbar_visible() -> bool {
    if is_dota2_foreground() {
        return true;
    }
    let self_pid = std::process::id();
    let mon = active_monitor_info();
    let sample_points = [
        (
            mon.x + (mon.width as f32 * 0.25).round() as i32,
            mon.y + (mon.height as f32 * 0.03).round() as i32,
        ),
        (
            mon.x + (mon.width as f32 * 0.75).round() as i32,
            mon.y + (mon.height as f32 * 0.03).round() as i32,
        ),
    ];
    unsafe {
        sample_points.iter().all(|&(x, y)| {
            let hwnd = WindowFromPoint(POINT { x, y });
            if hwnd.0.is_null() {
                return false;
            }
            let root = GetAncestor(hwnd, GA_ROOT);
            let target = if !root.0.is_null() { root } else { hwnd };
            let mut title_buf = [0u16; 256];
            let title_len = GetWindowTextW(target, &mut title_buf);
            if title_len <= 0 {
                return false;
            }
            let title = String::from_utf16_lossy(&title_buf[..title_len as usize]).to_lowercase();
            let mut class_buf = [0u16; 128];
            let class_len = GetClassNameW(target, &mut class_buf);
            let class_name = if class_len > 0 {
                String::from_utf16_lossy(&class_buf[..class_len as usize]).to_lowercase()
            } else {
                String::new()
            };
            let mut pid: u32 = 0;
            let _ = GetWindowThreadProcessId(target, Some(&mut pid));
            is_dota2_window_identity(&title, &class_name, pid, self_pid, true)
        })
    }
}

/// Enable Per-Monitor DPI v2 awareness so 4K Windows scaling matches raw screen pixels.
pub fn init_dpi_awareness() {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

pub fn primary_screen_size() -> (u32, u32) {
    unsafe {
        let w = GetSystemMetrics(SM_CXSCREEN).max(1) as u32;
        let h = GetSystemMetrics(SM_CYSCREEN).max(1) as u32;
        (w, h)
    }
}

struct ScreenDcGuard(HDC);
impl Drop for ScreenDcGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = ReleaseDC(None, self.0);
            }
        }
    }
}

struct MemDcGuard(HDC);
impl Drop for MemDcGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = DeleteDC(self.0);
            }
        }
    }
}

struct GdiObjGuard(HGDIOBJ);
impl Drop for GdiObjGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = DeleteObject(self.0);
            }
        }
    }
}

/// Fast GDI BitBlt capture of a normalized rectangle on the active (Dota 2 / selected) monitor.
pub fn capture_primary_region(rect: NormRect) -> Result<RgbaImage, String> {
    let mon = active_monitor_info();
    let (x, y, w, h) = rect.to_pixels(mon.width, mon.height);
    capture_primary_pixels(mon.x + x as i32, mon.y + y as i32, w, h)
}

/// Captures a normalized rectangle downscaled in GDI (via StretchBlt HALFTONE) to fit within
/// `(max_w, max_h)`, slashing memory usage by 4x on 4K displays for grid scanning.
pub fn capture_primary_region_scaled(
    rect: NormRect,
    max_w: u32,
    max_h: u32,
) -> Result<RgbaImage, String> {
    let mon = active_monitor_info();
    let (x, y, src_w, src_h) = rect.to_pixels(mon.width, mon.height);
    let vx = mon.x + x as i32;
    let vy = mon.y + y as i32;
    if src_w <= max_w && src_h <= max_h {
        return capture_primary_pixels(vx, vy, src_w, src_h);
    }
    let scale = (max_w as f32 / src_w as f32).min(max_h as f32 / src_h as f32);
    let dst_w = ((src_w as f32 * scale).round() as u32).max(1);
    let dst_h = ((src_h as f32 * scale).round() as u32).max(1);
    capture_primary_pixels_scaled(vx, vy, src_w, src_h, dst_w, dst_h)
}

pub fn capture_primary_full() -> Result<RgbaImage, String> {
    let mon = active_monitor_info();
    capture_primary_pixels(mon.x, mon.y, mon.width, mon.height)
}

pub fn capture_primary_pixels(x: i32, y: i32, w: u32, h: u32) -> Result<RgbaImage, String> {
    capture_primary_pixels_scaled(x, y, w, h, w, h)
}

fn capture_primary_pixels_scaled(
    x: i32,
    y: i32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<RgbaImage, String> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err("截图区域尺寸无效".to_string());
    }
    unsafe {
        let screen_dc = GetDC(None);
        if screen_dc.is_invalid() {
            return Err("无法获取屏幕 DC".to_string());
        }
        let _screen_guard = ScreenDcGuard(screen_dc);

        let mem_dc = CreateCompatibleDC(Some(screen_dc));
        if mem_dc.is_invalid() {
            return Err("无法创建内存 DC".to_string());
        }
        let _mem_guard = MemDcGuard(mem_dc);

        let hbmp = CreateCompatibleBitmap(screen_dc, dst_w as i32, dst_h as i32);
        if hbmp.is_invalid() {
            return Err("无法创建位图".to_string());
        }
        let _bmp_guard = GdiObjGuard(hbmp.into());

        let old_obj = SelectObject(mem_dc, hbmp.into());
        let blt_ok = if dst_w == src_w && dst_h == src_h {
            BitBlt(
                mem_dc,
                0,
                0,
                dst_w as i32,
                dst_h as i32,
                Some(screen_dc),
                x,
                y,
                SRCCOPY,
            )
            .is_ok()
        } else {
            let _ = SetStretchBltMode(mem_dc, HALFTONE);
            StretchBlt(
                mem_dc,
                0,
                0,
                dst_w as i32,
                dst_h as i32,
                Some(screen_dc),
                x,
                y,
                src_w as i32,
                src_h as i32,
                SRCCOPY,
            )
            .as_bool()
        };
        if !blt_ok {
            SelectObject(mem_dc, old_obj);
            return Err("BitBlt 抓屏失败（可能处于独占全屏或受保护画面）".to_string());
        }

        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: dst_w as i32,
                biHeight: -(dst_h as i32), // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut buf = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
        let lines = GetDIBits(
            mem_dc,
            hbmp,
            0,
            dst_h,
            Some(buf.as_mut_ptr() as *mut _),
            &mut bmi,
            DIB_RGB_COLORS,
        );
        SelectObject(mem_dc, old_obj);

        if lines == 0 {
            return Err("GetDIBits 读取像素失败".to_string());
        }

        // Convert BGRA -> RGBA (force alpha 255)
        for px in buf.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
            px[3] = 255;
        }

        RgbaImage::from_raw(dst_w, dst_h, buf).ok_or_else(|| "构造图像缓冲失败".to_string())
    }
}

pub fn load_image_file(path: &Path) -> Result<RgbaImage, String> {
    let img = image::open(path).map_err(|e| format!("打开图片失败: {e}"))?;
    Ok(img.to_rgba8())
}

pub fn crop_norm(img: &RgbaImage, rect: NormRect) -> RgbaImage {
    let (x, y, w, h) = rect.to_pixels(img.width(), img.height());
    image::imageops::crop_imm(img, x, y, w, h).to_image()
}

pub fn crop_norm_inside_strip(img: &RgbaImage, rect: NormRect, strip: NormRect) -> RgbaImage {
    let img_w = img.width() as f32;
    let img_h = img.height() as f32;
    let rel_x = ((rect.x - strip.x) / strip.w.max(1e-5)).clamp(0.0, 1.0);
    let rel_y = ((rect.y - strip.y) / strip.h.max(1e-5)).clamp(0.0, 1.0);
    let rel_w = (rect.w / strip.w.max(1e-5)).clamp(0.0, 1.0 - rel_x);
    let rel_h = (rect.h / strip.h.max(1e-5)).clamp(0.0, 1.0 - rel_y);
    let x = (rel_x * img_w).round() as u32;
    let y = (rel_y * img_h).round() as u32;
    let w = ((rel_w * img_w).round() as u32)
        .max(1)
        .min(img.width().saturating_sub(x));
    let h = ((rel_h * img_h).round() as u32)
        .max(1)
        .min(img.height().saturating_sub(y));
    image::imageops::crop_imm(img, x, y, w, h).to_image()
}

pub fn encode_jpeg_data_url(
    img: &RgbaImage,
    max_width: u32,
    quality: u8,
) -> Result<String, String> {
    let resized = if img.width() > max_width {
        let ratio = max_width as f32 / img.width() as f32;
        let new_h = ((img.height() as f32 * ratio).round() as u32).max(1);
        image::imageops::resize(img, max_width, new_h, FilterType::Triangle)
    } else {
        img.clone()
    };
    let rgb = DynamicImage::ImageRgba8(resized).to_rgb8();
    let mut out = Cursor::new(Vec::new());
    let mut encoder = JpegEncoder::new_with_quality(&mut out, quality);
    encoder
        .encode_image(&rgb)
        .map_err(|e| format!("JPEG 编码失败: {e}"))?;
    Ok(format!(
        "data:image/jpeg;base64,{}",
        BASE64.encode(out.into_inner())
    ))
}

#[cfg(test)]
mod tests {
    use super::is_dota2_window_identity;

    #[test]
    fn foreground_identity_rejects_ide_and_browser_windows_containing_dota2() {
        assert!(is_dota2_window_identity(
            "dota 2", "sdl_app", 100, 200, false
        ));
        assert!(is_dota2_window_identity(
            "dota 2", "sdl_app", 100, 200, true
        ));
        assert!(!is_dota2_window_identity(
            "项目功能模块与图谱查看 - dota2-rosh-assistant",
            "chrome_widgetwin_1",
            300,
            200,
            true
        ));
        assert!(!is_dota2_window_identity(
            "dota 2 - twitch - google chrome",
            "chrome_widgetwin_1",
            301,
            200,
            true
        ));
        assert!(is_dota2_window_identity(
            "r.o.s.h. 选人助手",
            "window class",
            200,
            200,
            true
        ));
        assert!(!is_dota2_window_identity(
            "r.o.s.h. 选人助手",
            "window class",
            200,
            200,
            false
        ));
        assert!(!is_dota2_window_identity(
            "框选校准 - r.o.s.h. 选人助手",
            "window class",
            200,
            200,
            true
        ));
        assert!(!is_dota2_window_identity(
            "r.o.s.h. readme - notepad",
            "notepad",
            999,
            200,
            true
        ));
    }
}
