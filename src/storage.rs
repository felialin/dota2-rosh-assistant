//! Small, same-directory atomic file writes used by configuration and caches.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_ID: AtomicU64 = AtomicU64::new(1);

fn unique_temp_path(path: &Path) -> io::Result<PathBuf> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path has no file name"))?;
    for _ in 0..32 {
        let mut temp_name = name.to_os_string();
        temp_name.push(format!(
            ".{}.{}.tmp",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let temp_path = parent.join(temp_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(file) => {
                drop(file);
                return Ok(temp_path);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not reserve a unique temporary file",
    ))
}

fn write_temp(path: &Path, bytes: &[u8]) -> io::Result<PathBuf> {
    let temp_path = unique_temp_path(path)?;
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&temp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = result {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }
    Ok(temp_path)
}

fn replace_file(source: &Path, target: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::core::PCWSTR;
        use windows::Win32::Storage::FileSystem::{
            MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
        };

        let source_w: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
        let target_w: Vec<u16> = target.as_os_str().encode_wide().chain(Some(0)).collect();
        // Both paths are in the same directory, so the replacement stays on one volume.
        unsafe {
            MoveFileExW(
                PCWSTR(source_w.as_ptr()),
                PCWSTR(target_w.as_ptr()),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        }
        .map_err(io::Error::other)
    }
    #[cfg(not(windows))]
    {
        if target.exists() {
            fs::remove_file(target)?;
        }
        fs::rename(source, target)
    }
}

fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

fn sync_existing_file(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

/// Writes bytes through a temporary sibling and replaces the target atomically.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    atomic_write_inner(path, bytes, false)
}

/// Writes atomically and preserves the previous target at `<path>.bak`.
pub fn atomic_write_with_backup(path: &Path, bytes: &[u8]) -> io::Result<()> {
    atomic_write_inner(path, bytes, true)
}

fn atomic_write_inner(path: &Path, bytes: &[u8], keep_backup: bool) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp_path = write_temp(path, bytes)?;

    if keep_backup && path.is_file() {
        let backup = backup_path(path);
        let backup_temp = match unique_temp_path(&backup) {
            Ok(path) => path,
            Err(err) => {
                let _ = fs::remove_file(&temp_path);
                return Err(err);
            }
        };
        let backup_result = (|| {
            fs::copy(path, &backup_temp)?;
            sync_existing_file(&backup_temp)?;
            replace_file(&backup_temp, &backup)
        })();
        if let Err(err) = backup_result {
            let _ = fs::remove_file(&backup_temp);
            let _ = fs::remove_file(&temp_path);
            return Err(err);
        }
    }

    if let Err(err) = replace_file(&temp_path, path) {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_path(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rosh-storage-{label}-{}-{nonce}",
            std::process::id()
        ))
    }

    #[test]
    fn atomic_write_replaces_existing_file() {
        let path = test_path("replace");
        atomic_write(&path, b"first").unwrap();
        atomic_write(&path, b"second").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"second");
        let _ = fs::remove_file(path);
    }

    #[test]
    fn atomic_write_with_backup_preserves_previous_file() {
        let path = test_path("backup");
        atomic_write(&path, b"before").unwrap();
        atomic_write_with_backup(&path, b"after").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"after");
        assert_eq!(fs::read(backup_path(&path)).unwrap(), b"before");
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(backup_path(&path));
    }
}
