//! WebView2 memory & resource optimization helpers.
//! - Passes low-memory Chromium flags uniformly across all WebViews sharing `webview_profile`.
//! - Applies Microsoft's official `ICoreWebView2_19::SetMemoryUsageTargetLevel(Low)` + `SetIsVisible`.
//! - Attaches a lightweight `WebResourceRequested` filter to hidden scraper WebViews (STRATZ / D2PT)
//!   that blocks trackers/ads always and blocks heavy images/fonts/media while hidden (zero decoded bitmaps!).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use webview2_com::Microsoft::Web::WebView2::Win32::{
    ICoreWebView2_2, COREWEBVIEW2_WEB_RESOURCE_CONTEXT_CSP_VIOLATION_REPORT,
    COREWEBVIEW2_WEB_RESOURCE_CONTEXT_FONT, COREWEBVIEW2_WEB_RESOURCE_CONTEXT_IMAGE,
    COREWEBVIEW2_WEB_RESOURCE_CONTEXT_MEDIA, COREWEBVIEW2_WEB_RESOURCE_CONTEXT_PING,
    COREWEBVIEW2_WEB_RESOURCE_CONTEXT_SCRIPT, COREWEBVIEW2_WEB_RESOURCE_CONTEXT_XML_HTTP_REQUEST,
};
use webview2_com::{take_pwstr, WebResourceRequestedEventHandler};
use windows::core::{w, Interface, HSTRING, PWSTR};
use wry::{MemoryUsageLevel, WebView, WebViewExtWindows};

/// Unified low-memory browser arguments passed to every WebView2 sharing `webview_profile`.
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

/// Third-party ad / telemetry / analytics hosts that waste hundreds of MB of V8 heap & network.
const TRACKER_HOSTS: &[&str] = &[
    "google-analytics.com",
    "googletagmanager.com",
    "doubleclick.net",
    "googlesyndication.com",
    "googleadservices.com",
    "adservice.google.",
    "sentry.io",
    "hotjar.com",
    "clarity.ms",
    "nitropay.com",
    "playwire.com",
    "prebid",
    "pubmatic.com",
    "amazon-adsystem.com",
    "facebook.net",
    "connect.facebook.net",
    "datadoghq.com",
    "amplitude.com",
    "intercom.io",
    "segment.io",
    "segment.com",
    "quantserve.com",
    "scorecardresearch.com",
    "adnxs.com",
    "rubiconproject.com",
    "criteo.com",
];

fn is_tracker_url(uri_lower: &str) -> bool {
    TRACKER_HOSTS.iter().any(|h| uri_lower.contains(h))
}

fn is_auth_or_challenge_url(uri_lower: &str) -> bool {
    uri_lower.contains("cloudflare.com")
        || uri_lower.contains("cdn-cgi")
        || uri_lower.contains("turnstile")
        || uri_lower.contains("steamcommunity.com")
        || uri_lower.contains("steampowered.com")
        || uri_lower.contains("captcha")
        || uri_lower.contains("hcaptcha")
        || uri_lower.contains("recaptcha")
}

/// Applies visibility state to `ICoreWebView2Controller` and switches WebView2 to Low memory target.
pub fn apply_memory_profile(wv: &WebView, visible: bool) {
    let _ = wv.set_visible(visible);
    let _ = wv.set_memory_usage_level(MemoryUsageLevel::Low);
}

/// Attaches a WebView2 resource filter to STRATZ / D2PT WebViews:
/// - Always blocks third-party ads/trackers/telemetry.
/// - While `allow_visual_assets` is `false` (window hidden), blocks heavy images, fonts, media & pings
///   (except Cloudflare/Steam auth assets) so Chromium allocates zero decoded image/font buffers while
///   keeping all DOM attributes (`src`, `alt`, `style`, `grayscale(1)`, scores) 100% intact!
pub fn attach_resource_blocker(wv: &WebView, allow_visual_assets: Arc<AtomicBool>) {
    unsafe {
        let controller = wv.controller();
        let Ok(core) = controller.CoreWebView2() else {
            return;
        };
        let Ok(core2) = core.cast::<ICoreWebView2_2>() else {
            return;
        };
        let Ok(env) = core2.Environment() else {
            return;
        };

        // Filter heavy visual/telemetry contexts globally (zero callback overhead on HTML/CSS/API calls)
        let star = w!("*");
        for ctx in [
            COREWEBVIEW2_WEB_RESOURCE_CONTEXT_IMAGE,
            COREWEBVIEW2_WEB_RESOURCE_CONTEXT_MEDIA,
            COREWEBVIEW2_WEB_RESOURCE_CONTEXT_FONT,
            COREWEBVIEW2_WEB_RESOURCE_CONTEXT_PING,
            COREWEBVIEW2_WEB_RESOURCE_CONTEXT_CSP_VIOLATION_REPORT,
        ] {
            let _ = core.AddWebResourceRequestedFilter(star, ctx);
        }

        // Filter known tracker hosts on script/XHR requests only
        for host in TRACKER_HOSTS {
            let pat = HSTRING::from(format!("*://*{}*", host));
            let _ =
                core.AddWebResourceRequestedFilter(&pat, COREWEBVIEW2_WEB_RESOURCE_CONTEXT_SCRIPT);
            let _ = core.AddWebResourceRequestedFilter(
                &pat,
                COREWEBVIEW2_WEB_RESOURCE_CONTEXT_XML_HTTP_REQUEST,
            );
        }

        let mut token = 0i64;
        let _ = core.add_WebResourceRequested(
            &WebResourceRequestedEventHandler::create(Box::new(move |_, args| {
                let Some(args) = args else {
                    return Ok(());
                };
                let Ok(req) = args.Request() else {
                    return Ok(());
                };
                let mut uri_raw = PWSTR::null();
                if req.Uri(&mut uri_raw).is_err() {
                    return Ok(());
                }
                let uri = take_pwstr(uri_raw);
                let uri_lower = uri.to_ascii_lowercase();

                if is_auth_or_challenge_url(&uri_lower) {
                    return Ok(());
                }

                let mut ctx = COREWEBVIEW2_WEB_RESOURCE_CONTEXT_IMAGE;
                let _ = args.ResourceContext(&mut ctx);

                let should_block = if is_tracker_url(&uri_lower)
                    || ctx == COREWEBVIEW2_WEB_RESOURCE_CONTEXT_PING
                    || ctx == COREWEBVIEW2_WEB_RESOURCE_CONTEXT_CSP_VIOLATION_REPORT
                {
                    true
                } else if !allow_visual_assets.load(Ordering::Relaxed)
                    && matches!(
                        ctx,
                        COREWEBVIEW2_WEB_RESOURCE_CONTEXT_IMAGE
                            | COREWEBVIEW2_WEB_RESOURCE_CONTEXT_MEDIA
                            | COREWEBVIEW2_WEB_RESOURCE_CONTEXT_FONT
                    )
                {
                    true
                } else {
                    false
                };

                if should_block {
                    if let Ok(resp) = env.CreateWebResourceResponse(
                        None,
                        204,
                        w!("No Content"),
                        w!("Cache-Control: no-store"),
                    ) {
                        let _ = args.SetResponse(&resp);
                    }
                }
                Ok(())
            })),
            &mut token,
        );
    }
}
