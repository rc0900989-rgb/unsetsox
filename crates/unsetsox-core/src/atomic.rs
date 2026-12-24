//! Atomic file persistence with RAII rollback guarantees.
//!
//! Ensures that regular output files are never left partially written or
//! corrupted on `ENOSPC`, `EIO`, `EPIPE`, or mid-stream encoding failures:
//! writes go to a unique sibling temporary file in the destination directory,
//! are flushed and synced, and are atomically renamed into place only on
//! complete success.

use std::fs::{self, File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{CoreError, Result};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII guard that removes a temporary file on drop unless explicitly disarmed.
pub struct AtomicTempGuard {
    path: Option<PathBuf>,
}

impl AtomicTempGuard {
    /// Creates an armed guard for `path`.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// Disarms the guard after a successful atomic commit.
    pub fn disarm(&mut self) {
        self.path = None;
    }

    /// Returns the guarded path while armed.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

impl Drop for AtomicTempGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Returns `true` for special device / FIFO / socket targets (such as `/dev/null`,
/// `/dev/full`, named pipes, or Windows `NUL`) where sibling-temp + rename is
/// neither valid nor desirable.
fn is_special_target(dest: &Path) -> bool {
    if let Some(name) = dest.file_name().and_then(|n| n.to_str()) {
        if name.eq_ignore_ascii_case("nul") {
            return true;
        }
    }
    if let Ok(meta) = fs::symlink_metadata(dest) {
        let ft = meta.file_type();
        if !ft.is_file() && !ft.is_symlink() {
            return true;
        }
    }
    false
}

/// Creates a unique sibling temporary file in `parent` using `create_new(true)`.
fn create_sibling_temp(parent: &Path) -> Result<PathBuf> {
    let pid = std::process::id();
    for _ in 0..32 {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".unsetsox-tmp-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_file) => return Ok(candidate),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(CoreError::Io(err)),
        }
    }
    Err(CoreError::Io(std::io::Error::new(
        ErrorKind::AlreadyExists,
        "failed to allocate unique sibling temporary file",
    )))
}

/// Executes `write_fn` against a unique sibling temporary file, fsyncs it, and
/// atomically renames it onto `dest`.
///
/// On any error (including `ENOSPC` / `EIO` / format errors), the temporary
/// file is removed automatically and `dest` remains completely untouched.
pub fn write_atomic_with<F>(dest: &Path, write_fn: F) -> Result<()>
where
    F: FnOnce(&Path) -> Result<()>,
{
    if is_special_target(dest) {
        return write_fn(dest);
    }

    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let tmp_path = create_sibling_temp(parent)?;
    let mut guard = AtomicTempGuard::new(tmp_path.clone());

    write_fn(&tmp_path)?;

    // Flush OS page cache to disk before atomic rename; tolerate filesystems
    // that do not support sync on regular files while propagating real I/O errors.
    match File::open(&tmp_path) {
        Ok(f) => {
            if let Err(err) = f.sync_all() {
                match err.kind() {
                    ErrorKind::InvalidInput
                    | ErrorKind::Unsupported
                    | ErrorKind::PermissionDenied => {}
                    _ => return Err(CoreError::Io(err)),
                }
            }
        }
        Err(err) => return Err(CoreError::Io(err)),
    }

    fs::rename(&tmp_path, dest)?;
    guard.disarm();
    Ok(())
}
