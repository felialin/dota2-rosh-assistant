//! WebView2 memory optimization helpers for local UI windows (HUD & Calibration).
//! Note: All STRATZ/D2PT scraper WebViews have been removed in favor of static offline snapshots.

use wry::{MemoryUsageLevel, WebView, WebViewExtWindows};

/// Unified low-memory browser arguments passed to local UI WebViews sharing `webview_profile`.
/// (All WebViews sharing the same user data folder MUST use identical browser args.)
pub const LOW_MEM_BROWSER_ARGS: &str = concat!(
    "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection,",
    "BackForwardCache,SpareRendererForSitePerProcess,Translate,",
    "OptimizationHints,MediaRouter,InterestFeedContentSuggestions,PaintHolding ",
    "--enable-features=RemoveRedirectionBitmap ",
    "--js-flags=\"--max-old-space-size=192 --optimize-for-size\" ",
    "--disk-cache-size=16777216 ",
    "--media-cache-size=1048576 ",
    "--disable-extensions ",
    "--disable-background-networking ",
    "--disable-sync ",
    "--disable-default-apps ",
    "--disable-component-update ",
    "--disable-domain-reliability ",
    "--disable-background-timer-throttling ",
    "--renderer-process-limit=2"
);

/// Applies visibility state to `ICoreWebView2Controller` and switches WebView2 to Low memory target.
pub fn apply_memory_profile(wv: &WebView, visible: bool) {
    let _ = wv.set_visible(visible);
    let _ = wv.set_memory_usage_level(MemoryUsageLevel::Low);
}
