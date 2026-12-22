use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;
use tokio::sync::{Mutex, RwLock};
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TokenSnapshot {
    pub token: Option<String>,
    pub updated_at: Option<u64>,
    pub last_check_ok: Option<bool>,
    pub last_check_at: Option<u64>,
    pub last_error: Option<String>,
}

/// Maps a persisted `last_error` value to a known static code.
///
/// `last_error` may predate the static-code scheme or come from an older process, so any
/// free text is normalized to `upstream_check_failed` and never echoed to clients.
pub fn safe_last_error(raw: Option<&str>) -> Option<&'static str> {
    let raw = raw?;
    let code = match raw.trim() {
        "upstream_auth_expired" => "upstream_auth_expired",
        "user_status_false" => "user_status_false",
        "missing_upstream_token" => "missing_upstream_token",
        "upstream_http_error" => "upstream_http_error",
        "upstream_api_error" => "upstream_api_error",
        "upstream_bad_response" => "upstream_bad_response",
        _ => "upstream_check_failed",
    };
    Some(code)
}

pub struct TokenStore {
    path: PathBuf,
    inner: RwLock<TokenSnapshot>,
    /// Serializes token writes so disk persistence order matches lock order.
    write_lock: Mutex<()>,
}

impl TokenStore {
    pub async fn load(path: PathBuf, env_token: Option<String>) -> Self {
        let mut snap = TokenSnapshot::default();

        match tokio::fs::read_to_string(&path).await {
            Ok(content) => match serde_json::from_str::<TokenSnapshot>(&content) {
                Ok(parsed) if parsed.token.as_deref().is_some_and(|t| !t.trim().is_empty()) => {
                    info!(path = %path.display(), "Loaded persisted upstream token");
                    snap = parsed;
                }
                Ok(_) => {}
                Err(err) => {
                    warn!(path = %path.display(), error = %err, "Failed to parse persisted token file");
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                warn!(path = %path.display(), error = %err, "Failed to read persisted token file");
            }
        }

        if snap.token.is_none() {
            if let Some(tok) = env_token {
                snap.token = Some(tok);
                snap.updated_at = Some(now_unix());
                info!("Loaded upstream token from AI8_TOKEN env");
            } else {
                warn!("No upstream token configured yet; waiting for POST /admin/token");
            }
        }

        Self {
            path,
            inner: RwLock::new(snap),
            write_lock: Mutex::new(()),
        }
    }

    pub async fn get_token(&self) -> Option<String> {
        self.inner.read().await.token.clone()
    }

    pub async fn snapshot(&self) -> TokenSnapshot {
        self.inner.read().await.clone()
    }

    pub async fn set_token(&self, new_token: String) -> Result<bool, String> {
        let trimmed = new_token.trim().to_string();
        if trimmed.is_empty() {
            return Err("token must not be empty".into());
        }

        // Serialize writes: persist to disk first, then install the same snapshot in
        // memory. A failed write leaves the public state untouched and, because writes
        // are locked, concurrent callers reach disk in exactly this lock order.
        let _write_guard = self.write_lock.lock().await;
        let current = self.inner.read().await.clone();
        if current.token.as_deref() == Some(trimmed.as_str()) {
            return Ok(false);
        }

        let mut next = current;
        next.token = Some(trimmed);
        next.updated_at = Some(now_unix());
        next.last_check_ok = None;
        next.last_check_at = None;
        next.last_error = None;
        self.persist(&next).await?;

        let mut guard = self.inner.write().await;
        *guard = next;
        Ok(true)
    }

    pub async fn record_check(&self, ok: bool, err_msg: Option<String>) {
        let mut guard = self.inner.write().await;
        guard.last_check_ok = Some(ok);
        guard.last_check_at = Some(now_unix());
        guard.last_error = err_msg;
    }

    async fn persist(&self, snap: &TokenSnapshot) -> Result<(), String> {
        let body = serde_json::to_vec_pretty(snap)
            .map_err(|e| format!("serialize token failed: {e}"))?;
        write_private_file(self.path.clone(), body).await
    }
}

/// Atomically writes `bytes` to `path` with `0600` permissions from the moment the
/// temporary file is created. The temporary file lives in the same directory so the
/// final `rename` is atomic, and it is removed if any step fails.
pub fn atomic_write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);
    if let Some(parent) = parent.as_ref() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create directory {} failed: {e}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| format!("invalid file path: {}", path.display()))?
        .to_string_lossy()
        .to_string();
    let tmp_name = format!(".{file_name}.{}.tmp", Uuid::new_v4().simple());
    let tmp_path = match parent.as_ref() {
        Some(parent) => parent.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let result = (|| -> std::io::Result<()> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // Set the mode before any secret bytes are written.
            options.mode(0o600);
        }
        let mut file = options.open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    result.map_err(|e| format!("atomic write {} failed: {e}", path.display()))
}

/// Runs [`atomic_write_private`] on the blocking thread pool.
pub async fn write_private_file(path: PathBuf, bytes: Vec<u8>) -> Result<(), String> {
    tokio::task::spawn_blocking(move || atomic_write_private(&path, &bytes))
        .await
        .map_err(|e| format!("private file write task failed: {e}"))?
}

pub fn constant_time_eq(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

pub fn extract_bearer<'a>(auth_header: Option<&'a str>) -> Option<&'a str> {
    let raw = auth_header?.trim();
    if let Some(rest) = raw.strip_prefix("Bearer ").or_else(|| raw.strip_prefix("bearer ")) {
        Some(rest.trim())
    } else {
        None
    }
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::safe_last_error;

    #[test]
    fn last_error_is_restricted_to_known_static_codes() {
        assert_eq!(
            safe_last_error(Some("upstream_auth_expired")),
            Some("upstream_auth_expired")
        );
        assert_eq!(
            safe_last_error(Some("user_status_false")),
            Some("user_status_false")
        );
        assert_eq!(
            safe_last_error(Some("<html>legacy raw & token=secret</html>")),
            Some("upstream_check_failed")
        );
        assert_eq!(safe_last_error(None), None);
    }
}
