use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Mutex;

/// Maximum number of recent request metadata entries kept in memory.
pub const MAX_LOG_ENTRIES: usize = 200;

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

/// In-memory ring buffer of the most recent requests (no disk persistence).
pub struct RequestLog {
    entries: Mutex<VecDeque<RequestLogEntry>>,
}

impl RequestLog {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(VecDeque::with_capacity(MAX_LOG_ENTRIES)),
        }
    }

    pub fn push(&self, entry: RequestLogEntry) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_LOG_ENTRIES {
            guard.pop_front();
        }
        guard.push_back(entry);
    }

    /// Returns `(summary_of_filtered_logs, filtered_logs_newest_first)`.
    pub fn query(&self, filter: &LogFilter) -> (LogSummary, Vec<RequestLogEntry>) {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let logs: Vec<RequestLogEntry> = guard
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

    pub fn clear(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl Default for RequestLog {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            id: id.to_string(),
            timestamp: 1_700_000_000 + tokens,
            requested_model: model.to_string(),
            upstream_model: format!("{model}-upstream"),
            key_name: key.to_string(),
            status_code: status,
            error: error.map(str::to_string),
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
            cost_source: cost.map(|_| "actual".to_string()),
        }
    }

    #[test]
    fn ring_buffer_caps_at_200_and_newest_first() {
        let log = RequestLog::new();
        for i in 0..(MAX_LOG_ENTRIES + 5) {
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
        assert_eq!(log.len(), MAX_LOG_ENTRIES);
        let (summary, logs) = log.query(&LogFilter::default());
        assert_eq!(logs.len(), MAX_LOG_ENTRIES);
        assert_eq!(summary.total, MAX_LOG_ENTRIES);
        assert_eq!(logs[0].id, format!("req-{}", MAX_LOG_ENTRIES + 4));
        assert_eq!(
            logs[logs.len() - 1].id,
            format!("req-{}", 5),
            "oldest 5 entries must be evicted"
        );
    }

    #[test]
    fn filtering_and_summary() {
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

        log.clear();
        assert_eq!(log.len(), 0);
        let (empty, none) = log.query(&LogFilter::default());
        assert_eq!(empty.total, 0);
        assert_eq!(empty.reuse_rate, 0.0);
        assert!(none.is_empty());
    }
}
