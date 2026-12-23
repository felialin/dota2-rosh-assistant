//! Ultra-lightweight native Win32 System Tray icon (zero extra crate dependencies, < 50 KB RAM).
//! Allows the app to sit in ~4 MB deep-sleep standby when not in Dota 2 Hero Selection,
//! while remaining one click (or hotkey) away.

use std::cell::RefCell;
use std::sync::mpsc::{self, Sender};
use std::thread;
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject, HBITMAP};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Shell::{
    Shell_NotifyIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_INFO, NIM_ADD, NIM_DELETE,
    NIM_MODIFY, NOTIFYICONDATAW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
    DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW, LoadIconW,
    PostMessageW, PostQuitMessage, RegisterClassW, SetForegroundWindow, TrackPopupMenu,
    TranslateMessage, HICON, HWND_MESSAGE, ICONINFO, IDI_APPLICATION, MF_SEPARATOR, MF_STRING, MSG,
    TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RIGHTBUTTON, WINDOW_EX_STYLE, WINDOW_STYLE, WM_APP,
    WM_COMMAND, WM_DESTROY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_RBUTTONUP, WNDCLASSW,
};

const WM_TRAY_CALLBACK: u32 = WM_APP + 1;
const WM_TRAY_CMD: u32 = WM_APP + 2;
const TRAY_UID: u32 = 1001;

const MENU_TOGGLE_HUD: usize = 2001;
const MENU_REFRESH_SNAPSHOT: usize = 2002;
const MENU_CALIBRATE: usize = 2003;
const MENU_SCAN_NOW: usize = 2004;
const MENU_TOGGLE_MON: usize = 2005;
const MENU_SLEEP_NOW: usize = 2006;
const MENU_EXIT: usize = 2007;
const MENU_CYCLE_TACTICAL: usize = 2008;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ToggleHud,
    RefreshSnapshot,
    OpenCalibration,
    ScanNow,
    ToggleMonitoring,
    SleepNow,
    CycleTacticalMode,
    Exit,
}

enum TrayMsg {
    SetTooltip(String),
    ShowBalloon(String, String),
    Shutdown,
}

pub struct TrayHandle {
    tx: Sender<TrayMsg>,
    hwnd_raw: isize,
}

impl TrayHandle {
    pub fn set_tooltip(&self, tip: impl Into<String>) {
        let _ = self.tx.send(TrayMsg::SetTooltip(tip.into()));
        unsafe {
            let _ = PostMessageW(
                Some(HWND(self.hwnd_raw as *mut _)),
                WM_TRAY_CMD,
                WPARAM(0),
                LPARAM(0),
            );
        }
    }

    pub fn show_balloon(&self, title: impl Into<String>, body: impl Into<String>) {
        let _ = self
            .tx
            .send(TrayMsg::ShowBalloon(title.into(), body.into()));
        unsafe {
            let _ = PostMessageW(
                Some(HWND(self.hwnd_raw as *mut _)),
                WM_TRAY_CMD,
                WPARAM(0),
                LPARAM(0),
            );
        }
    }
}

impl Drop for TrayHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(TrayMsg::Shutdown);
        unsafe {
            let _ = PostMessageW(
                Some(HWND(self.hwnd_raw as *mut _)),
                WM_TRAY_CMD,
                WPARAM(0),
                LPARAM(0),
            );
        }
    }
}

struct TrayThreadState {
    rx: mpsc::Receiver<TrayMsg>,
    on_action: Box<dyn Fn(TrayAction) + Send + 'static>,
    icon: HICON,
    owns_icon: bool,
}

thread_local! {
    static TRAY_STATE: RefCell<Option<TrayThreadState>> = const { RefCell::new(None) };
}

fn copy_wide(dst: &mut [u16], src: &str) {
    dst.fill(0);
    for (i, ch) in src
        .encode_utf16()
        .take(dst.len().saturating_sub(1))
        .enumerate()
    {
        dst[i] = ch;
    }
}

/// Builds a crisp 16x16 dark-gold/cyan R.O.S.H. diamond badge icon in memory.
unsafe fn create_custom_tray_icon() -> Option<HICON> {
    const W: i32 = 16;
    const H: i32 = 16;
    let mut color = vec![0u32; (W * H) as usize]; // BGRA
    let mut mask = vec![0u8; ((W * H) / 8) as usize];

    for y in 0..H {
        for x in 0..W {
            let dx = (x as f32 - 7.5).abs();
            let dy = (y as f32 - 7.5).abs();
            let dist = dx + dy; // diamond radius
            let idx = (y * W + x) as usize;
            if dist <= 7.2 {
                let px: u32 = if dist > 5.8 {
                    // Gold border (#e5b84b -> BGRA)
                    0xFF_E5_B8_4B
                } else if dist <= 2.7 {
                    // Bright cyan core (#38bdf8)
                    0xFF_38_BD_F8
                } else {
                    // Deep slate fill (#131b2b)
                    0xFF_13_1B_2B
                };
                color[idx] = px;
            } else {
                // Transparent pixel: mark bit in AND mask
                let byte_idx = idx / 8;
                let bit = 7 - (idx % 8);
                mask[byte_idx] |= 1u8 << bit;
            }
        }
    }

    let hbm_color: HBITMAP = CreateBitmap(W, H, 1, 32, Some(color.as_ptr() as *const _));
    let hbm_mask: HBITMAP = CreateBitmap(W, H, 1, 1, Some(mask.as_ptr() as *const _));
    if hbm_color.is_invalid() || hbm_mask.is_invalid() {
        if !hbm_color.is_invalid() {
            let _ = DeleteObject(hbm_color.into());
        }
        if !hbm_mask.is_invalid() {
            let _ = DeleteObject(hbm_mask.into());
        }
        return None;
    }
    let ii = ICONINFO {
        fIcon: true.into(),
        xHotspot: 0,
        yHotspot: 0,
        hbmMask: hbm_mask,
        hbmColor: hbm_color,
    };
    let icon = CreateIconIndirect(&ii).ok();
    let _ = DeleteObject(hbm_color.into());
    let _ = DeleteObject(hbm_mask.into());
    icon
}

fn show_context_menu(hwnd: HWND) {
    unsafe {
        let Ok(menu) = CreatePopupMenu() else {
            return;
        };
        let _ = AppendMenuW(menu, MF_STRING, MENU_TOGGLE_HUD, w!("显示 / 隐藏浮窗 (F7)"));
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            MENU_CYCLE_TACTICAL,
            w!("切换局内战术叠加 (F6)"),
        );
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            MENU_REFRESH_SNAPSHOT,
            w!("更新离线数据快照 (F9)"),
        );
        let _ = AppendMenuW(menu, MF_STRING, MENU_CALIBRATE, w!("框选校准 (F10)"));
        let _ = AppendMenuW(menu, MF_STRING, MENU_SCAN_NOW, w!("立即扫描屏幕 (F11)"));
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            MENU_TOGGLE_MON,
            w!("暂停 / 恢复自动监控 (F8)"),
        );
        let _ = AppendMenuW(menu, MF_STRING, MENU_SLEEP_NOW, w!("立即休眠释放内存"));
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(menu, MF_STRING, MENU_EXIT, w!("退出 R.O.S.H. 助手"));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let _ = TrackPopupMenu(
            menu,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON,
            pt.x,
            pt.y,
            Some(0),
            hwnd,
            None,
        );
        let _ = DestroyMenu(menu);
    }
}

fn dispatch_action(act: TrayAction) {
    TRAY_STATE.with(|cell| {
        if let Some(st) = cell.borrow().as_ref() {
            (st.on_action)(act);
        }
    });
}

fn drain_tray_cmds(hwnd: HWND) {
    let mut should_close = false;
    TRAY_STATE.with(|cell| {
        let borrow = cell.borrow();
        let Some(st) = borrow.as_ref() else {
            return;
        };
        while let Ok(msg) = st.rx.try_recv() {
            match msg {
                TrayMsg::SetTooltip(tip) => {
                    let mut nid = NOTIFYICONDATAW {
                        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                        hWnd: hwnd,
                        uID: TRAY_UID,
                        uFlags: NIF_TIP,
                        ..Default::default()
                    };
                    copy_wide(&mut nid.szTip, &tip);
                    unsafe {
                        let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                    }
                }
                TrayMsg::ShowBalloon(title, body) => {
                    let mut nid = NOTIFYICONDATAW {
                        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                        hWnd: hwnd,
                        uID: TRAY_UID,
                        uFlags: NIF_INFO,
                        dwInfoFlags: NIIF_INFO,
                        ..Default::default()
                    };
                    copy_wide(&mut nid.szInfoTitle, &title);
                    copy_wide(&mut nid.szInfo, &body);
                    unsafe {
                        let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                    }
                }
                TrayMsg::Shutdown => {
                    should_close = true;
                }
            }
        }
    });
    if should_close {
        unsafe {
            let _ = DestroyWindow(hwnd);
        }
    }
}

unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_TRAY_CALLBACK => {
            let ev = (lparam.0 & 0xFFFF) as u32;
            if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                dispatch_action(TrayAction::ToggleHud);
            } else if ev == WM_RBUTTONUP {
                show_context_menu(hwnd);
            }
            LRESULT(0)
        }
        WM_TRAY_CMD => {
            drain_tray_cmds(hwnd);
            LRESULT(0)
        }
        WM_COMMAND => {
            let id = wparam.0 & 0xFFFF;
            match id {
                MENU_TOGGLE_HUD => dispatch_action(TrayAction::ToggleHud),
                MENU_REFRESH_SNAPSHOT => dispatch_action(TrayAction::RefreshSnapshot),
                MENU_CALIBRATE => dispatch_action(TrayAction::OpenCalibration),
                MENU_SCAN_NOW => dispatch_action(TrayAction::ScanNow),
                MENU_TOGGLE_MON => dispatch_action(TrayAction::ToggleMonitoring),
                MENU_SLEEP_NOW => dispatch_action(TrayAction::SleepNow),
                MENU_CYCLE_TACTICAL => dispatch_action(TrayAction::CycleTacticalMode),
                MENU_EXIT => dispatch_action(TrayAction::Exit),
                _ => {}
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            let nid = NOTIFYICONDATAW {
                cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: hwnd,
                uID: TRAY_UID,
                ..Default::default()
            };
            let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
            TRAY_STATE.with(|cell| {
                if let Some(st) = cell.borrow_mut().take() {
                    if st.owns_icon && !st.icon.is_invalid() {
                        let _ = DestroyIcon(st.icon);
                    }
                }
            });
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

/// Spawns the lightweight Win32 system tray icon on its own message thread.
pub fn spawn_tray<F>(initial_tooltip: &str, on_action: F) -> Option<TrayHandle>
where
    F: Fn(TrayAction) + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<TrayMsg>();
    let (ready_tx, ready_rx) = mpsc::channel::<Option<isize>>();
    let tip = initial_tooltip.to_string();

    thread::spawn(move || unsafe {
        let hinstance = GetModuleHandleW(None).ok();
        let class_name = w!("Dota2RoshTrayWndClass");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(tray_wnd_proc),
            hInstance: hinstance.map(Into::into).unwrap_or_default(),
            lpszClassName: class_name,
            ..Default::default()
        };
        let _ = RegisterClassW(&wc);

        let Ok(hwnd) = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class_name,
            w!("R.O.S.H. Tray"),
            WINDOW_STYLE(0),
            0,
            0,
            0,
            0,
            Some(HWND_MESSAGE),
            None,
            hinstance.map(Into::into),
            None,
        ) else {
            let _ = ready_tx.send(None);
            return;
        };

        let (icon, owns_icon) = match create_custom_tray_icon() {
            Some(ic) => (ic, true),
            None => (LoadIconW(None, IDI_APPLICATION).unwrap_or_default(), false),
        };

        TRAY_STATE.with(|cell| {
            *cell.borrow_mut() = Some(TrayThreadState {
                rx,
                on_action: Box::new(on_action),
                icon,
                owns_icon,
            });
        });

        let mut nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_UID,
            uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
            uCallbackMessage: WM_TRAY_CALLBACK,
            hIcon: icon,
            ..Default::default()
        };
        copy_wide(&mut nid.szTip, &tip);
        let _ = Shell_NotifyIconW(NIM_ADD, &nid);

        let _ = ready_tx.send(Some(hwnd.0 as isize));

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    });

    let hwnd_raw = ready_rx.recv().ok()??;
    Some(TrayHandle { tx, hwnd_raw })
}
