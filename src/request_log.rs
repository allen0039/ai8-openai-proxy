use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;
use tracing::{info, warn};

/// Default number of recent request metadata entries kept in memory / on disk.
pub const DEFAULT_MAX_LOG_ENTRIES: usize = 1000;

/// Hard upper bound so a hostile/typo'd env value cannot make the buffer unbounded.
pub const MAX_LOG_ENTRIES_UPPER: usize = 10_000;

/// On-disk format version. Unknown/newer versions are read best-effort as JSON.
const LOG_FILE_VERSION: u32 = 1;

/// Metadata for one chat completion request.
///
/// This entry intentionally contains **no** chat message bodies, prompts, or attachment data.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RequestLogEntry {
    pub id: String,
    pub timestamp: u64,
    pub requested_model: String,
    pub upstream_model: String,
    pub key_name: String,
    pub status_code: u16,
    /// Short error label/code only (e.g. `"upstream_auth_expired"`), never a full body.
    pub error: Option<String>,
    pub stream: bool,
    pub session_reused: bool,
    pub image_count: usize,
    pub file_count: usize,
    /// Time to first non-empty content delta observed from the upstream SSE stream.
    pub ttft_ms: Option<u64>,
    pub duration_ms: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    /// Numeric credits/integral spent, if known.
    pub cost: Option<f64>,
    /// `"actual"` (extracted from upstream metadata), `"estimated"` (model `attr.integral`), or `None`.
    pub cost_source: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LogSummary {
    pub total: usize,
    pub success: usize,
    pub error: usize,
    pub reuse_hits: usize,
    /// Fraction in `[0, 1]`, rounded to 4 decimal places.
    pub reuse_rate: f64,
    pub total_tokens: u64,
    pub total_cost: f64,
}

impl LogSummary {
    pub fn from_entries(entries: &[RequestLogEntry]) -> Self {
        let total = entries.len();
        let success = entries
            .iter()
            .filter(|e| e.error.is_none() && e.status_code < 400)
            .count();
        let error = total - success;
        let reuse_hits = entries.iter().filter(|e| e.session_reused).count();
        let reuse_rate = if total == 0 {
            0.0
        } else {
            ((reuse_hits as f64 / total as f64) * 10_000.0).round() / 10_000.0
        };
        let total_tokens = entries.iter().map(|e| e.total_tokens).sum();
        let total_cost_raw: f64 = entries.iter().filter_map(|e| e.cost).sum();
        let total_cost = (total_cost_raw * 1_000_000.0).round() / 1_000_000.0;
        Self {
            total,
            success,
            error,
            reuse_hits,
            reuse_rate,
            total_tokens,
            total_cost,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LogFilter {
    pub model: Option<String>,
    pub key_name: Option<String>,
    /// `"success"`/`"error"` or an exact numeric status code such as `"502"`.
    pub status: Option<String>,
}

impl LogFilter {
    pub fn matches(&self, entry: &RequestLogEntry) -> bool {
        if let Some(model) = self
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let needle = model.to_ascii_lowercase();
            let in_requested = entry.requested_model.to_ascii_lowercase().contains(&needle);
            let in_upstream = entry.upstream_model.to_ascii_lowercase().contains(&needle);
            if !in_requested && !in_upstream {
                return false;
            }
        }

        if let Some(key_name) = self
            .key_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !entry.key_name.eq_ignore_ascii_case(key_name) {
                return false;
            }
        }

        if let Some(status) = self
            .status
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let lowered = status.to_ascii_lowercase();
            let matched = match lowered.as_str() {
                "success" | "ok" | "2xx" => entry.error.is_none() && entry.status_code < 400,
                "error" | "fail" | "failed" | "4xx" | "5xx" => {
                    entry.error.is_some() || entry.status_code >= 400
                }
                _ => lowered
                    .parse::<u16>()
                    .map(|code| code == entry.status_code)
                    .unwrap_or(false),
            };
            if !matched {
                return false;
            }
        }

        true
    }
}

/// Persisted container. `entries` is oldest-first and never exceeds the configured cap.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct PersistedLogFile {
    version: u32,
    entries: Vec<RequestLogEntry>,
}

struct LogState {
    entries: VecDeque<RequestLogEntry>,
    dirty_rev: u64,
    flushed_rev: u64,
}

/// Ring buffer of recent request metadata, optionally persisted to a private JSON file.
///
/// `push` and `query` are synchronous (the state lock is a plain `std::sync::Mutex`) so the
/// hot request path never has to await. Disk writes are coalesced by a background flusher and
/// serialized through `write_lock` so clear/flush/background writes can never race.
pub struct RequestLog {
    path: Option<PathBuf>,
    max_entries: usize,
    state: Mutex<LogState>,
    notify: Notify,
    write_lock: tokio::sync::Mutex<()>,
}

impl RequestLog {
    /// In-memory only (no persistence) with the default capacity.
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MAX_LOG_ENTRIES)
    }

    /// In-memory only (no persistence) with an explicit capacity.
    pub fn with_capacity(max_entries: usize) -> Self {
        let max_entries = max_entries.clamp(1, MAX_LOG_ENTRIES_UPPER);
        Self {
            path: None,
            max_entries,
            state: Mutex::new(LogState {
                entries: VecDeque::with_capacity(max_entries),
                dirty_rev: 0,
                flushed_rev: 0,
            }),
            notify: Notify::new(),
            write_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Loads an optional persisted log file. Never fails: a missing, unreadable or corrupt
    /// file only produces an empty buffer (plus a warning) so startup always proceeds.
    pub async fn load(path: Option<PathBuf>, max_entries: usize) -> Self {
        let max_entries = max_entries.clamp(1, MAX_LOG_ENTRIES_UPPER);
        let mut entries: VecDeque<RequestLogEntry> = VecDeque::new();

        if let Some(ref p) = path {
            match tokio::fs::read_to_string(p).await {
                Ok(raw) => match parse_persisted(&raw) {
                    Ok(mut parsed) => {
                        if parsed.len() > max_entries {
                            let drop_count = parsed.len() - max_entries;
                            parsed.drain(..drop_count);
                        }
                        entries = parsed;
                        info!(
                            count = entries.len(),
                            path = %p.display(),
                            "Loaded persisted request logs"
                        );
                    }
                    Err(err) => {
                        warn!(
                            path = %p.display(),
                            error = %err,
                            "Ignoring unparsable request log file; starting with an empty buffer"
                        );
                    }
                },
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    warn!(
                        path = %p.display(),
                        error = %err,
                        "Failed reading request log file; starting with an empty buffer"
                    );
                }
            }
        }

        Self {
            path,
            max_entries,
            state: Mutex::new(LogState {
                entries,
                dirty_rev: 0,
                flushed_rev: 0,
            }),
            notify: Notify::new(),
            write_lock: tokio::sync::Mutex::new(()),
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn is_persisted(&self) -> bool {
        self.path.is_some()
    }

    pub fn push(&self, entry: RequestLogEntry) {
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while guard.entries.len() >= self.max_entries {
                guard.entries.pop_front();
            }
            guard.entries.push_back(entry);
            guard.dirty_rev = guard.dirty_rev.wrapping_add(1);
        }
        // Wake the background flusher only after the state lock is released.
        if self.path.is_some() {
            self.notify.notify_one();
        }
    }

    /// Returns `(summary_of_filtered_logs, filtered_logs_newest_first)`.
    pub fn query(&self, filter: &LogFilter) -> (LogSummary, Vec<RequestLogEntry>) {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let logs: Vec<RequestLogEntry> = guard
            .entries
            .iter()
            .rev()
            .filter(|entry| filter.matches(entry))
            .cloned()
            .collect();
        let summary = LogSummary::from_entries(&logs);
        (summary, logs)
    }

    pub fn summary_all(&self) -> LogSummary {
        self.query(&LogFilter::default()).0
    }

    /// Clears the in-memory buffer and, when persisted, immediately rewrites the file empty.
    /// Memory stays cleared even if the disk write fails; a later flush then retries.
    pub async fn clear(&self) -> Result<(), String> {
        let _write_guard = self.write_lock.lock().await;
        let rev = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.entries.clear();
            guard.dirty_rev = guard.dirty_rev.wrapping_add(1);
            guard.dirty_rev
        };

        let Some(path) = self.path.clone() else {
            return Ok(());
        };

        let bytes = serialize_persisted(Vec::new())?;
        match crate::auth::write_private_file(path, bytes).await {
            Ok(()) => {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.flushed_rev = guard.flushed_rev.max(rev);
                Ok(())
            }
            Err(err) => {
                warn!(error = %err, "Failed persisting cleared request logs");
                Err(err)
            }
        }
    }

    /// Persists the current buffer if it changed since the last successful write.
    pub async fn flush_now(&self) -> Result<(), String> {
        let Some(path) = self.path.clone() else {
            return Ok(());
        };

        let _write_guard = self.write_lock.lock().await;
        let (rev, entries) = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.dirty_rev == guard.flushed_rev {
                return Ok(());
            }
            (
                guard.dirty_rev,
                guard.entries.iter().cloned().collect::<Vec<RequestLogEntry>>(),
            )
        };

        let bytes = serialize_persisted(entries)?;
        crate::auth::write_private_file(path, bytes).await?;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.flushed_rev = guard.flushed_rev.max(rev);
        Ok(())
    }

    /// Spawns the debounced background writer. `Notify` stores one permit, so a `push` that
    /// happens during a flush is never lost: the next loop iteration wakes immediately.
    pub fn spawn_flusher(self: &Arc<Self>, debounce: Duration) -> tokio::task::JoinHandle<()> {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                this.notify.notified().await;
                tokio::time::sleep(debounce).await;
                // Retry on failure until the buffer is clean again (e.g. transient disk error).
                loop {
                    match this.flush_now().await {
                        Ok(()) => break,
                        Err(err) => {
                            warn!(error = %err, "Failed persisting request logs");
                            tokio::time::sleep(Duration::from_secs(5)).await;
                            if !this.is_dirty() {
                                break;
                            }
                        }
                    }
                }
            }
        })
    }

    fn is_dirty(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.dirty_rev != guard.flushed_rev
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).entries.len()
    }
}

impl Default for RequestLog {
    fn default() -> Self {
        Self::new()
    }
}

/// Parses either the current object format or a legacy/raw JSON array of entries.
fn parse_persisted(raw: &str) -> Result<VecDeque<RequestLogEntry>, String> {
    let value: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    match value {
        serde_json::Value::Array(_) => serde_json::from_value::<Vec<RequestLogEntry>>(value)
            .map(VecDeque::from)
            .map_err(|e| format!("invalid legacy log array: {e}")),
        serde_json::Value::Object(_) => serde_json::from_value::<PersistedLogFile>(value)
            .map(|file| {
                if file.version > LOG_FILE_VERSION {
                    warn!(
                        version = file.version,
                        supported = LOG_FILE_VERSION,
                        "Request log file was written by a newer version; loading best-effort"
                    );
                }
                VecDeque::from(file.entries)
            })
            .map_err(|e| format!("invalid log object: {e}")),
        _ => Err(String::from("expected a JSON object or array")),
    }
}

fn serialize_persisted(entries: Vec<RequestLogEntry>) -> Result<Vec<u8>, String> {
    serde_json::to_vec(&PersistedLogFile {
        version: LOG_FILE_VERSION,
        entries,
    })
    .map_err(|e| format!("serialize request logs failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "ai8-request-log-{}-{tag}-{nanos}-{seq}.json",
            std::process::id()
        ))
    }

    fn cleanup(path: &Path) {
        let _ = std::fs::remove_file(path);
    }

    fn entry(
        id: &str,
        model: &str,
        key: &str,
        status: u16,
        error: Option<&str>,
        reused: bool,
        tokens: u64,
        cost: Option<f64>,
    ) -> RequestLogEntry {
        RequestLogEntry {
            id: String::from(id),
            timestamp: 1_700_000_000 + tokens,
            requested_model: String::from(model),
            upstream_model: format!("{model}-upstream"),
            key_name: String::from(key),
            status_code: status,
            error: error.map(String::from),
            stream: true,
            session_reused: reused,
            image_count: 1,
            file_count: 0,
            ttft_ms: Some(120),
            duration_ms: 500,
            prompt_tokens: tokens / 2,
            completion_tokens: tokens - tokens / 2,
            total_tokens: tokens,
            cost,
            cost_source: cost.map(|_| String::from("actual")),
        }
    }

    #[test]
    fn ring_buffer_caps_at_limit_and_newest_first() {
        let cap = 200usize;
        let log = RequestLog::with_capacity(cap);
        assert_eq!(log.max_entries(), cap);
        assert!(!log.is_persisted());
        for i in 0..(cap + 5) {
            log.push(entry(
                &format!("req-{i}"),
                "gpt-4o",
                "default",
                200,
                None,
                i % 2 == 0,
                10,
                Some(0.5),
            ));
        }
        assert_eq!(log.len(), cap);
        let (summary, logs) = log.query(&LogFilter::default());
        assert_eq!(logs.len(), cap);
        assert_eq!(summary.total, cap);
        assert_eq!(logs[0].id, format!("req-{}", cap + 4));
        assert_eq!(
            logs[logs.len() - 1].id,
            format!("req-{}", 5),
            "oldest 5 entries must be evicted"
        );
    }

    #[tokio::test]
    async fn filtering_and_summary() {
        let log = RequestLog::new();
        log.push(entry("a", "gpt-4o", "default", 200, None, true, 100, Some(1.5)));
        log.push(entry("b", "claude-3.7", "magpie", 200, None, false, 50, Some(0.5)));
        log.push(entry(
            "c",
            "gpt-4o-mini",
            "web-test",
            502,
            Some("upstream_stream_error"),
            false,
            0,
            None,
        ));

        let (summary, logs) = log.query(&LogFilter::default());
        assert_eq!(summary.total, 3);
        assert_eq!(summary.success, 2);
        assert_eq!(summary.error, 1);
        assert_eq!(summary.reuse_hits, 1);
        assert_eq!(summary.reuse_rate, 0.3333);
        assert_eq!(summary.total_tokens, 150);
        assert_eq!(summary.total_cost, 2.0);
        assert_eq!(logs[0].id, "c");

        let (s_model, m_logs) = log.query(&LogFilter {
            model: Some("GPT-4O-MINI".into()),
            ..Default::default()
        });
        assert_eq!(s_model.total, 1);
        assert_eq!(m_logs[0].id, "c");

        let (s_key, k_logs) = log.query(&LogFilter {
            key_name: Some("magpie".into()),
            ..Default::default()
        });
        assert_eq!(s_key.total, 1);
        assert_eq!(k_logs[0].id, "b");

        let (s_err, e_logs) = log.query(&LogFilter {
            status: Some("error".into()),
            ..Default::default()
        });
        assert_eq!(s_err.total, 1);
        assert_eq!(e_logs[0].id, "c");

        let (s_code, c_logs) = log.query(&LogFilter {
            status: Some("200".into()),
            ..Default::default()
        });
        assert_eq!(s_code.total, 2);
        assert_eq!(c_logs.len(), 2);

        let (s_ok, ok_logs) = log.query(&LogFilter {
            status: Some("success".into()),
            ..Default::default()
        });
        assert_eq!(s_ok.total, 2);
        assert_eq!(ok_logs.len(), 2);

        log.clear().await.expect("memory-only clear must succeed");
        assert_eq!(log.len(), 0);
        let (empty, none) = log.query(&LogFilter::default());
        assert_eq!(empty.total, 0);
        assert_eq!(empty.reuse_rate, 0.0);
        assert!(none.is_empty());
    }

    #[tokio::test]
    async fn persists_and_reloads_entries_with_private_mode() {
        let path = temp_path("reload");
        cleanup(&path);

        let log = RequestLog::load(Some(path.clone()), 10).await;
        assert!(log.is_persisted());
        assert_eq!(log.len(), 0, "missing file must start empty");
        log.push(entry("a", "gpt-4o", "default", 200, None, true, 100, Some(1.5)));
        log.push(entry("b", "gpt-4o-mini", "web-test", 200, None, false, 40, None));
        log.flush_now().await.expect("flush must succeed");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path)
                .expect("log file must exist after flush")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "log file must be private");
        }

        let reloaded = RequestLog::load(Some(path.clone()), 10).await;
        assert_eq!(reloaded.len(), 2);
        let (summary, logs) = reloaded.query(&LogFilter::default());
        assert_eq!(summary.total, 2);
        assert_eq!(summary.total_tokens, 140);
        assert_eq!(logs[0].id, "b", "newest first when queried");
        assert_eq!(logs[1].id, "a");

        cleanup(&path);
    }

    #[tokio::test]
    async fn load_truncates_to_max_entries_and_accepts_legacy_array() {
        let path = temp_path("legacy");
        cleanup(&path);

        let raw_entries: Vec<RequestLogEntry> = (0..5)
            .map(|i| {
                entry(
                    &format!("e{i}"),
                    "gpt-4o",
                    "default",
                    200,
                    None,
                    false,
                    10,
                    None,
                )
            })
            .collect();
        std::fs::write(&path, serde_json::to_vec(&raw_entries).expect("serialize array"))
            .expect("write legacy array");

        let log = RequestLog::load(Some(path.clone()), 3).await;
        assert_eq!(log.max_entries(), 3);
        assert_eq!(log.len(), 3);
        let (_, logs) = log.query(&LogFilter::default());
        let ids: Vec<&str> = logs.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["e4", "e3", "e2"], "newest 3 entries kept in order");

        cleanup(&path);
    }

    #[tokio::test]
    async fn corrupt_file_falls_back_to_empty() {
        let path = temp_path("corrupt");
        cleanup(&path);
        std::fs::write(&path, b"{not valid json").expect("write corrupt file");

        let log = RequestLog::load(Some(path.clone()), 10).await;
        assert!(log.is_persisted());
        assert_eq!(log.len(), 0);
        let (summary, logs) = log.query(&LogFilter::default());
        assert_eq!(summary.total, 0);
        assert!(logs.is_empty());

        cleanup(&path);
    }

    #[tokio::test]
    async fn clear_persists_empty_file() {
        let path = temp_path("clear");
        cleanup(&path);

        let log = RequestLog::load(Some(path.clone()), 10).await;
        log.push(entry("a", "gpt-4o", "default", 200, None, false, 10, None));
        log.flush_now().await.expect("flush must succeed");
        assert!(path.exists());

        log.clear().await.expect("clear must persist");
        assert_eq!(log.len(), 0);

        let reloaded = RequestLog::load(Some(path.clone()), 10).await;
        assert_eq!(reloaded.len(), 0);
        assert_eq!(reloaded.summary_all().total, 0);

        cleanup(&path);
    }

    #[tokio::test]
    async fn flush_now_is_noop_when_clean() {
        let path = temp_path("noop");
        cleanup(&path);

        let log = RequestLog::load(Some(path.clone()), 10).await;
        // Nothing pushed yet: flush is a no-op and must not create a file.
        log.flush_now().await.expect("clean flush must succeed");
        assert!(!path.exists(), "clean flush must not write");

        log.push(entry("a", "gpt-4o", "default", 200, None, false, 10, None));
        log.flush_now().await.expect("first flush must succeed");
        let first = std::fs::read(&path).expect("file must exist");
        log.flush_now().await.expect("second flush must succeed");
        let second = std::fs::read(&path).expect("file must exist");
        assert_eq!(first, second, "idempotent flush must produce identical bytes");

        // Memory-only logs accept flush as a no-op too.
        let mem = RequestLog::new();
        mem.push(entry("m", "gpt-4o", "default", 200, None, false, 10, None));
        mem.flush_now().await.expect("memory-only flush must succeed");

        cleanup(&path);
    }
}
