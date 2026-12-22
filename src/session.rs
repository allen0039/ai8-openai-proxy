use serde::Serialize;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

#[derive(Clone, Debug, PartialEq)]
pub struct SessionSpec {
    pub scope_key: String,
    pub model: String,
    pub system_prompt: String,
    pub temperature: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub max_tokens: Option<u32>,
    pub web_search: bool,
    pub reasoning_effort: String,
}

impl SessionSpec {
    fn matches(&self, other: &Self) -> bool {
        self.scope_key == other.scope_key
            && self.model == other.model
            && self.system_prompt == other.system_prompt
            && opt_f64_eq(self.temperature, other.temperature)
            && opt_f64_eq(self.presence_penalty, other.presence_penalty)
            && opt_f64_eq(self.frequency_penalty, other.frequency_penalty)
            && self.max_tokens == other.max_tokens
            && self.web_search == other.web_search
            && self.reasoning_effort == other.reasoning_effort
    }
}

fn opt_f64_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => (x - y).abs() < 1e-6,
        _ => false,
    }
}

struct PooledSession {
    session_id: i64,
    spec: SessionSpec,
    history_digests: Vec<String>,
    in_use: bool,
    last_used: Instant,
}

/// Snapshot of a pooled session for the admin Web UI.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SessionInfo {
    pub session_id: i64,
    pub scope_key: String,
    pub model: String,
    pub turns: usize,
    pub idle_secs: u64,
    pub in_use: bool,
    pub web_search: bool,
    pub reasoning_effort: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemoveOutcome {
    Removed,
    NotFound,
    InUse,
}

pub struct SessionPool {
    max_sessions: AtomicUsize,
    ttl_secs: AtomicU64,
    entries: Mutex<Vec<PooledSession>>,
}

impl SessionPool {
    pub fn new(max_sessions: usize, ttl: Duration) -> Self {
        Self {
            max_sessions: AtomicUsize::new(max_sessions.max(1)),
            ttl_secs: AtomicU64::new(ttl.as_secs()),
            entries: Mutex::new(Vec::new()),
        }
    }

    /// Dynamically updates pool limits and immediately trims expired entries and (when
    /// `max_sessions` was lowered) least-recently-used idle entries. The returned session IDs
    /// should be deleted upstream.
    pub async fn update_limits(&self, max_sessions: usize, ttl: Duration) -> Vec<i64> {
        self.max_sessions
            .store(max_sessions.max(1), Ordering::Relaxed);
        self.ttl_secs.store(ttl.as_secs(), Ordering::Relaxed);

        let mut guard = self.entries.lock().await;
        let mut removed = self.drain_expired(&mut guard);
        let max_sessions = self.current_max_sessions();
        while guard.len() > max_sessions {
            let lru_idle_idx = guard
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.in_use)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(idx, _)| idx);
            match lru_idle_idx {
                Some(idx) => removed.push(guard.swap_remove(idx).session_id),
                None => break,
            }
        }
        removed
    }

    fn current_max_sessions(&self) -> usize {
        self.max_sessions.load(Ordering::Relaxed).max(1)
    }

    fn current_ttl(&self) -> Duration {
        Duration::from_secs(self.ttl_secs.load(Ordering::Relaxed))
    }

    /// Looks for an idle session matching `spec` whose recorded history digests exactly
    /// equal `prefix_digests`. Returns `(matched_session_id, expired_session_ids_to_delete)`.
    pub async fn acquire_prefix_match(
        &self,
        spec: &SessionSpec,
        prefix_digests: &[String],
    ) -> (Option<i64>, Vec<i64>) {
        let mut guard = self.entries.lock().await;
        let expired = self.drain_expired(&mut guard);

        if prefix_digests.is_empty() {
            return (None, expired);
        }

        // Prefer the most recently used exact match.
        let mut best_idx: Option<usize> = None;
        for (idx, entry) in guard.iter().enumerate() {
            if entry.in_use {
                continue;
            }
            if !entry.spec.matches(spec) {
                continue;
            }
            if entry.history_digests.as_slice() == prefix_digests {
                match best_idx {
                    None => best_idx = Some(idx),
                    Some(b) if entry.last_used > guard[b].last_used => best_idx = Some(idx),
                    _ => {}
                }
            }
        }

        let matched = best_idx.map(|idx| {
            let e = &mut guard[idx];
            e.in_use = true;
            e.last_used = Instant::now();
            e.session_id
        });

        (matched, expired)
    }

    /// Commits a finished turn into the pool. Returns any evicted session IDs that should be deleted.
    pub async fn commit(
        &self,
        session_id: i64,
        spec: SessionSpec,
        full_history_digests: Vec<String>,
    ) -> Vec<i64> {
        let mut guard = self.entries.lock().await;
        let mut evicted = self.drain_expired(&mut guard);

        if let Some(entry) = guard.iter_mut().find(|e| e.session_id == session_id) {
            entry.spec = spec;
            entry.history_digests = full_history_digests;
            entry.in_use = false;
            entry.last_used = Instant::now();
        } else {
            guard.push(PooledSession {
                session_id,
                spec,
                history_digests: full_history_digests,
                in_use: false,
                last_used: Instant::now(),
            });
        }

        let max_sessions = self.current_max_sessions();
        while guard.len() > max_sessions {
            let lru_idle_idx = guard
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.in_use)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(idx, _)| idx);

            match lru_idle_idx {
                Some(idx) => {
                    let removed = guard.swap_remove(idx);
                    evicted.push(removed.session_id);
                }
                None => break,
            }
        }

        evicted
    }

    /// Removes a pooled session after a failed or aborted turn so corrupt state is never reused.
    /// Returns `true` if an entry was present and removed.
    pub async fn remove(&self, session_id: i64) -> bool {
        let mut guard = self.entries.lock().await;
        let before = guard.len();
        guard.retain(|e| e.session_id != session_id);
        guard.len() != before
    }

    /// Removes an idle pooled session for explicit admin deletion.
    pub async fn remove_idle(&self, session_id: i64) -> RemoveOutcome {
        let mut guard = self.entries.lock().await;
        match guard.iter().position(|e| e.session_id == session_id) {
            None => RemoveOutcome::NotFound,
            Some(idx) if guard[idx].in_use => RemoveOutcome::InUse,
            Some(idx) => {
                guard.swap_remove(idx);
                RemoveOutcome::Removed
            }
        }
    }

    /// Removes every idle pooled session and returns their IDs (in-use sessions are kept).
    pub async fn clear_idle(&self) -> Vec<i64> {
        let mut guard = self.entries.lock().await;
        let mut removed = Vec::new();
        guard.retain(|e| {
            if e.in_use {
                true
            } else {
                removed.push(e.session_id);
                false
            }
        });
        removed
    }

    pub async fn stats(&self) -> (usize, usize) {
        let guard = self.entries.lock().await;
        let total = guard.len();
        let in_use = guard.iter().filter(|e| e.in_use).count();
        (total, in_use)
    }

    pub async fn list(&self) -> Vec<SessionInfo> {
        let guard = self.entries.lock().await;
        guard
            .iter()
            .map(|e| SessionInfo {
                session_id: e.session_id,
                scope_key: e.spec.scope_key.clone(),
                model: e.spec.model.clone(),
                turns: e.history_digests.len() / 2,
                idle_secs: e.last_used.elapsed().as_secs(),
                in_use: e.in_use,
                web_search: e.spec.web_search,
                reasoning_effort: e.spec.reasoning_effort.clone(),
            })
            .collect()
    }

    fn drain_expired(&self, guard: &mut Vec<PooledSession>) -> Vec<i64> {
        let ttl = self.current_ttl();
        if ttl.is_zero() {
            return Vec::new();
        }
        let now = Instant::now();
        let mut expired = Vec::new();
        let mut i = 0;
        while i < guard.len() {
            if !guard[i].in_use && now.duration_since(guard[i].last_used) >= ttl {
                expired.push(guard.swap_remove(i).session_id);
            } else {
                i += 1;
            }
        }
        expired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(model: &str, sys: &str) -> SessionSpec {
        SessionSpec {
            scope_key: String::new(),
            model: model.into(),
            system_prompt: sys.into(),
            temperature: Some(0.7),
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            web_search: false,
            reasoning_effort: String::new(),
        }
    }

    #[tokio::test]
    async fn prefix_match_and_lru_eviction() {
        let pool = SessionPool::new(2, Duration::from_secs(60));
        let s = spec("gpt-4o", "be helpful");

        let evicted = pool
            .commit(101, s.clone(), vec!["u1".into(), "a1".into()])
            .await;
        assert!(evicted.is_empty());

        let (hit, _) = pool
            .acquire_prefix_match(&s, &["u1".into(), "a1".into()])
            .await;
        assert_eq!(hit, Some(101));

        // While in use, same prefix must not double-acquire.
        let (hit2, _) = pool
            .acquire_prefix_match(&s, &["u1".into(), "a1".into()])
            .await;
        assert_eq!(hit2, None);

        // Commit turn 2 on 101.
        pool.commit(
            101,
            s.clone(),
            vec!["u1".into(), "a1".into(), "u2".into(), "a2".into()],
        )
        .await;

        // Different model must not match.
        let other = spec("claude-3.7", "be helpful");
        let (miss, _) = pool
            .acquire_prefix_match(&other, &["u1".into(), "a1".into(), "u2".into(), "a2".into()])
            .await;
        assert_eq!(miss, None);

        // Adding 2 more sessions evicts the oldest idle (101).
        pool.commit(102, s.clone(), vec!["x".into()]).await;
        let evicted = pool.commit(103, s.clone(), vec!["y".into()]).await;
        assert_eq!(evicted, vec![101]);
    }

    #[tokio::test]
    async fn dynamic_limits_and_admin_helpers() {
        let pool = SessionPool::new(4, Duration::from_secs(60));
        let s = spec("gpt-4o", "be helpful");
        for id in 1..=4 {
            assert!(pool.commit(id, s.clone(), vec!["u".into(), "a".into()]).await.is_empty());
        }
        assert_eq!(pool.stats().await, (4, 0));

        let infos = pool.list().await;
        assert_eq!(infos.len(), 4);
        assert_eq!(infos[0].turns, 1);
        assert_eq!(infos[0].model, "gpt-4o");
        assert!(!infos[0].in_use);

        // Lower max_sessions dynamically; idle entries are trimmed immediately and
        // their upstream IDs returned for deletion.
        let evicted = pool
            .update_limits(2, Duration::from_secs(60))
            .await;
        assert_eq!(evicted.len(), 2);
        assert_eq!(pool.stats().await, (2, 0));
        // A later commit still enforces the (lowered) cap by evicting the LRU idle entry.
        let evicted = pool.commit(5, s.clone(), vec!["z".into()]).await;
        assert_eq!(evicted.len(), 1);
        assert_eq!(pool.stats().await, (2, 0));

        // Admin remove helpers.
        assert_eq!(pool.remove_idle(999).await, RemoveOutcome::NotFound);
        let ids: Vec<i64> = pool.list().await.iter().map(|s| s.session_id).collect();
        assert_eq!(pool.remove_idle(ids[0]).await, RemoveOutcome::Removed);
        let cleared = pool.clear_idle().await;
        assert_eq!(cleared, vec![ids[1]]);
        assert_eq!(pool.stats().await, (0, 0));

        // In-use sessions are protected from idle deletion/clearing.
        pool.commit(50, s.clone(), vec!["u".into(), "a".into()]).await;
        let (hit, _) = pool.acquire_prefix_match(&s, &["u".into(), "a".into()]).await;
        assert_eq!(hit, Some(50));
        assert_eq!(pool.remove_idle(50).await, RemoveOutcome::InUse);
        assert!(pool.clear_idle().await.is_empty());
        assert_eq!(pool.stats().await, (1, 1));
        assert!(pool.remove(50).await);
        assert_eq!(pool.stats().await, (0, 0));
    }
}
