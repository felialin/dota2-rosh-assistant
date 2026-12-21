//! Best-effort diagnostics for failures that should remain visible in release builds.

use std::fs::OpenOptions;
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn warn(context: &str, error: impl std::fmt::Display) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let line = format!("{timestamp} WARN {context}: {error}\n");
    let path = crate::config::AppConfig::app_data_dir().join("diagnostics.log");
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}

pub fn info(context: &str, detail: impl std::fmt::Display) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let line = format!("{timestamp} INFO {context}: {detail}\n");
    let path = crate::config::AppConfig::app_data_dir().join("diagnostics.log");
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line.as_bytes());
    }
}
