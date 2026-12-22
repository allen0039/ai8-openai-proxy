use crate::auth::{constant_time_eq, now_unix, write_private_file};
use axum::http::{header, HeaderMap};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use pbkdf2::pbkdf2_hmac;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::HashMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;
use tokio::sync::{Mutex, OwnedSemaphorePermit, RwLock, Semaphore};
use tracing::info;
use uuid::Uuid;

pub const SESSION_COOKIE_NAME: &str = "ai8_session";
pub const PBKDF2_ITERATIONS: u32 = 100_000;
pub const MIN_PASSWORD_LEN: usize = 8;
const HASH_LEN: usize = 32;
const LOGIN_WINDOW_SECS: u64 = 300;
const LOGIN_MAX_FAILURES: usize = 10;
/// Upper bound for the per-IP failed-login map to avoid unbounded memory use.
const LOGIN_MAX_TRACKED_IPS: usize = 4096;
/// Concurrent PBKDF2 verifications allowed (protects CPU/memory against login floods).
const LOGIN_MAX_CONCURRENT_VERIFICATIONS: usize = 4;

/// Persisted credential record stored in `AUTH_FILE` (`0600`).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct AuthRecord {
    username: String,
    salt_b64: String,
    iterations: u32,
    hash_b64: String,
    updated_at: u64,
}

#[derive(Clone, Debug)]
struct WebAuthState {
    record: AuthRecord,
    /// Monotonic counter bumped on every password change. A login that verified against
    /// an older record must never mint a session after the password changed.
    generation: u64,
}

#[derive(Clone, Debug)]
struct SessionEntry {
    username: String,
    expires_at: u64,
}

pub struct WebAuth {
    auth_file: PathBuf,
    state: RwLock<WebAuthState>,
    sessions: Mutex<HashMap<String, SessionEntry>>,
    login_attempts: Mutex<HashMap<String, Vec<Instant>>>,
    /// Serializes the entire password transition (persist -> swap -> generation bump ->
    /// session rotation) so two concurrent changes can never apply out of order.
    password_lock: Mutex<()>,
    session_ttl_secs: u64,
    verification_sem: Arc<Semaphore>,
}

#[derive(Clone, Debug)]
pub struct PasswordChange {
    pub username: String,
    pub token: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PasswordChangeError {
    /// The submitted old password did not match the current credentials.
    InvalidPassword,
    /// Submitted username/password failed format validation.
    InvalidInput(String),
    /// Credentials, generation, or the initiating session changed during verification.
    AuthChanged,
    /// Persisting the new credential record failed.
    Internal(String),
}

fn derive_hash(password: &str, salt: &[u8], iterations: u32) -> [u8; HASH_LEN] {
    let mut out = [0u8; HASH_LEN];
    pbkdf2_hmac::<Sha256>(password.as_bytes(), salt, iterations, &mut out);
    out
}

fn make_record(username: &str, password: &str) -> Result<AuthRecord, String> {
    let username = username.trim();
    if username.is_empty() {
        return Err("WEB_USERNAME 不能为空".into());
    }
    if password.trim().is_empty() {
        return Err("密码不能为空".into());
    }
    let salt = Uuid::new_v4().as_bytes().to_vec();
    let hash = derive_hash(password, &salt, PBKDF2_ITERATIONS);
    Ok(AuthRecord {
        username: username.to_string(),
        salt_b64: BASE64.encode(&salt),
        iterations: PBKDF2_ITERATIONS,
        hash_b64: BASE64.encode(hash),
        updated_at: now_unix(),
    })
}

fn validate_record(record: &AuthRecord) -> Result<(), String> {
    if record.username.trim().is_empty() {
        return Err("认证文件缺少用户名".into());
    }
    if record.iterations == 0 || record.iterations > 10_000_000 {
        return Err("认证文件 iterations 无效".into());
    }
    let salt = BASE64
        .decode(record.salt_b64.as_str())
        .map_err(|e| format!("认证文件 salt_b64 无效: {e}"))?;
    if salt.is_empty() {
        return Err("认证文件 salt 为空".into());
    }
    let hash = BASE64
        .decode(record.hash_b64.as_str())
        .map_err(|e| format!("认证文件 hash_b64 无效: {e}"))?;
    if hash.len() < 16 {
        return Err("认证文件 hash 长度不足".into());
    }
    Ok(())
}

async fn verify_record_password(record: &AuthRecord, password: &str) -> bool {
    verify_record_password_with_permit(record, password, None).await
}

/// Runs PBKDF2 on the blocking pool. When a semaphore permit is supplied it is moved into
/// the blocking closure, so the slot stays held until hashing actually finishes even if the
/// HTTP handler future is dropped because the client disconnected.
async fn verify_record_password_with_permit(
    record: &AuthRecord,
    password: &str,
    permit: Option<OwnedSemaphorePermit>,
) -> bool {
    let Ok(salt) = BASE64.decode(record.salt_b64.as_str()) else {
        return false;
    };
    let Ok(expected) = BASE64.decode(record.hash_b64.as_str()) else {
        return false;
    };
    let password = password.to_string();
    let iterations = record.iterations;
    let actual = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        derive_hash(&password, &salt, iterations).to_vec()
    })
    .await;
    match actual {
        Ok(actual) => {
            actual.len() == expected.len()
                && bool::from(expected.as_slice().ct_eq(actual.as_slice()))
        }
        Err(_) => false,
    }
}

async fn persist_record(path: &Path, record: &AuthRecord) -> Result<(), String> {
    let body = serde_json::to_vec_pretty(record).map_err(|e| format!("序列化认证信息失败: {e}"))?;
    write_private_file(path.to_path_buf(), body).await
}

/// Validates a new password supplied through the Web UI.
pub fn validate_new_password(new_password: &str) -> Result<(), String> {
    if new_password.trim().is_empty() {
        return Err("新密码不能为空".into());
    }
    let len = new_password.chars().count();
    if len < MIN_PASSWORD_LEN {
        return Err(format!("新密码至少需要 {MIN_PASSWORD_LEN} 个字符"));
    }
    if len > 256 {
        return Err("新密码长度不能超过 256 个字符".into());
    }
    Ok(())
}

/// Validates a new username supplied through the Web UI, returning the trimmed value.
///
/// Unlike the persisted-record check, this strict check is only applied to *new*
/// usernames, so an unusual pre-existing username in `AUTH_FILE` cannot block startup.
pub fn validate_new_username(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("新用户名不能为空".into());
    }
    if trimmed.chars().count() > 64 {
        return Err("新用户名长度不能超过 64 个字符".into());
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("新用户名不能包含空白或控制字符".into());
    }
    Ok(trimmed.to_owned())
}

fn new_session_token() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

/// Removes expired attempts and empty per-IP lists.
fn prune_login_attempts(map: &mut HashMap<String, Vec<Instant>>, now: Instant) {
    map.retain(|_, list| {
        list.retain(|t| now.saturating_duration_since(*t).as_secs() < LOGIN_WINDOW_SECS);
        !list.is_empty()
    });
}

/// Evicts the IP whose most recent attempt is the oldest.
fn evict_oldest_login_ip(map: &mut HashMap<String, Vec<Instant>>) {
    let oldest = map
        .iter()
        .filter_map(|(ip, list)| list.iter().max().map(|latest| (ip.clone(), *latest)))
        .min_by_key(|(_, latest)| *latest)
        .map(|(ip, _)| ip);
    if let Some(ip) = oldest {
        map.remove(&ip);
    }
}

impl WebAuth {
    /// Loads credentials from `AUTH_FILE`, or initializes them from `WEB_USERNAME` / `WEB_PASSWORD`.
    ///
    /// When no persisted auth file exists yet and `env_password` is empty, startup fails with a
    /// clear error so the service never runs with a blank/default password.
    pub async fn load_or_init(
        path: PathBuf,
        env_username: String,
        env_password: String,
        session_ttl: Duration,
    ) -> Result<Self, String> {
        let username = {
            let trimmed = env_username.trim();
            if trimmed.is_empty() {
                "admin".to_string()
            } else {
                trimmed.to_string()
            }
        };

        let record = match tokio::fs::read_to_string(&path).await {
            Ok(content) => {
                let parsed: AuthRecord = serde_json::from_str(&content)
                    .map_err(|e| format!("解析认证文件 {} 失败: {e}", path.display()))?;
                validate_record(&parsed)
                    .map_err(|e| format!("认证文件 {} 无效: {e}", path.display()))?;
                info!(path = %path.display(), "Loaded persisted web admin credentials");
                parsed
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if env_password.trim().is_empty() {
                    return Err(format!(
                        "WEB_PASSWORD must be set (no persisted credentials found at {}). \
                         Set WEB_PASSWORD in .env (recommended: at least 8 characters) or provide an existing AUTH_FILE.",
                        path.display()
                    ));
                }
                let record = make_record(&username, &env_password)?;
                persist_record(&path, &record)
                    .await
                    .map_err(|e| format!("无法写入认证文件 {}: {e}", path.display()))?;
                info!(
                    path = %path.display(),
                    user = %record.username,
                    "Initialized web admin credentials from WEB_USERNAME / WEB_PASSWORD"
                );
                record
            }
            Err(err) => return Err(format!("读取认证文件 {} 失败: {err}", path.display())),
        };

        Ok(Self {
            auth_file: path,
            state: RwLock::new(WebAuthState {
                record,
                generation: 1,
            }),
            sessions: Mutex::new(HashMap::new()),
            login_attempts: Mutex::new(HashMap::new()),
            password_lock: Mutex::new(()),
            session_ttl_secs: session_ttl.as_secs().max(1),
            verification_sem: Arc::new(Semaphore::new(LOGIN_MAX_CONCURRENT_VERIFICATIONS)),
        })
    }

    pub fn session_ttl_secs(&self) -> u64 {
        self.session_ttl_secs
    }

    /// Verifies username + password and returns the credential generation that was
    /// snapshotted **before** the expensive PBKDF2 computation started.
    ///
    /// The caller must pass this generation to [`Self::create_session_for_login`], which
    /// rejects stale logins after a concurrent password change.
    pub async fn verify_login(&self, username: &str, password: &str) -> Option<u64> {
        let permit = self.acquire_verification_permit().await;
        self.verify_login_with_permit(username, password, permit).await
    }

    /// Like [`Self::verify_login`], but uses a permit the caller already acquired
    /// (non-blocking admission control). The permit is held through PBKDF2.
    pub async fn verify_login_with_permit(
        &self,
        username: &str,
        password: &str,
        permit: OwnedSemaphorePermit,
    ) -> Option<u64> {
        let (record, generation) = {
            let guard = self.state.read().await;
            (guard.record.clone(), guard.generation)
        };
        if !constant_time_eq(username.trim(), &record.username) {
            return None;
        }
        if verify_record_password_with_permit(&record, password, Some(permit)).await {
            Some(generation)
        } else {
            None
        }
    }

    pub async fn verify_current_password(&self, password: &str) -> bool {
        let record = self.state.read().await.record.clone();
        verify_record_password(&record, password).await
    }

    /// Acquires one of the bounded PBKDF2 verification slots.
    pub async fn acquire_verification_permit(&self) -> OwnedSemaphorePermit {
        Arc::clone(&self.verification_sem)
            .acquire_owned()
            .await
            .expect("login verification semaphore is never closed")
    }

    /// Non-blocking admission control: returns `None` immediately when all PBKDF2 slots
    /// are busy instead of queueing request bodies behind a long password hash.
    pub fn try_acquire_verification_permit(&self) -> Option<OwnedSemaphorePermit> {
        Arc::clone(&self.verification_sem)
            .try_acquire_owned()
            .ok()
    }

    /// Changes the username and/or password as one serialized transition.
    ///
    /// The old password is verified against a **snapshotted** record/generation. Under the
    /// password transition lock the generation must still match and the initiating session
    /// must still be valid; only then is the new record persisted, swapped in, the
    /// generation bumped, every session revoked, and a fresh session token issued. A
    /// concurrent second change therefore fails with [`PasswordChangeError::AuthChanged`]
    /// instead of overwriting the first out of order.
    ///
    /// `new_username` / `new_password` are optional so callers can change a username only,
    /// a password only, or both at once. A blank/omitted value means "leave unchanged".
    pub async fn change_credentials(
        &self,
        old_password: &str,
        new_username: Option<&str>,
        new_password: Option<&str>,
        current_session: &str,
    ) -> Result<PasswordChange, PasswordChangeError> {
        let target_username = match new_username.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => Some(
                validate_new_username(raw).map_err(PasswordChangeError::InvalidInput)?,
            ),
            None => None,
        };
        let target_password = match new_password.filter(|s| !s.is_empty()) {
            Some(raw) => {
                validate_new_password(raw).map_err(PasswordChangeError::InvalidInput)?;
                Some(raw.to_string())
            }
            None => None,
        };
        if target_username.is_none() && target_password.is_none() {
            return Err(PasswordChangeError::InvalidInput(
                "请填写新用户名或新密码".to_string(),
            ));
        }

        let (old_record, expected_generation) = {
            let guard = self.state.read().await;
            (guard.record.clone(), guard.generation)
        };
        // Authenticate before comparing usernames so an unauthenticated caller cannot probe
        // the current username through the "same username" error.
        if !verify_record_password(&old_record, old_password).await {
            return Err(PasswordChangeError::InvalidPassword);
        }
        let effective_username = target_username
            .clone()
            .unwrap_or_else(|| old_record.username.clone());
        let password_changed = target_password.is_some();
        if effective_username == old_record.username && !password_changed {
            return Err(PasswordChangeError::InvalidInput(
                "新用户名与当前用户名相同，请填写新的用户名或密码".to_string(),
            ));
        }

        let new_record = if let Some(password) = target_password {
            let username = effective_username.clone();
            tokio::task::spawn_blocking(move || make_record(&username, &password))
                .await
                .map_err(|e| PasswordChangeError::Internal(format!("密码哈希任务失败: {e}")))?
                .map_err(PasswordChangeError::Internal)?
        } else {
            // Username-only change: keep the existing salt/iterations/hash untouched.
            let mut record = old_record.clone();
            record.username = effective_username.clone();
            record.updated_at = now_unix();
            record
        };

        let _transition = self.password_lock.lock().await;

        let mut state_guard = self.state.write().await;
        if state_guard.generation != expected_generation {
            return Err(PasswordChangeError::AuthChanged);
        }
        if new_record.username == state_guard.record.username && !password_changed {
            return Err(PasswordChangeError::InvalidInput(
                "新用户名与当前用户名相同，请填写新的用户名或密码".to_string(),
            ));
        }
        let mut sessions = self.sessions.lock().await;
        let now = now_unix();
        let session_valid = sessions
            .get(current_session)
            .is_some_and(|entry| entry.expires_at > now);
        if !session_valid {
            return Err(PasswordChangeError::AuthChanged);
        }

        persist_record(&self.auth_file, &new_record)
            .await
            .map_err(PasswordChangeError::Internal)?;
        let username = new_record.username.clone();
        state_guard.record = new_record;
        state_guard.generation = state_guard.generation.saturating_add(1);

        let token = new_session_token();
        sessions.clear();
        sessions.insert(
            token.clone(),
            SessionEntry {
                username: username.clone(),
                expires_at: now.saturating_add(self.session_ttl_secs),
            },
        );
        drop(sessions);
        drop(state_guard);

        Ok(PasswordChange {
            username,
            token,
        })
    }

    /// Backward-compatible password-only wrapper around [`Self::change_credentials`].
    ///
    /// Only used by unit tests; production handlers call [`Self::change_credentials`].
    #[cfg(test)]
    pub async fn change_password(
        &self,
        old_password: &str,
        new_password: &str,
        current_session: &str,
    ) -> Result<PasswordChange, PasswordChangeError> {
        self.change_credentials(old_password, None, Some(new_password), current_session)
            .await
    }

    async fn insert_session(&self, username: &str) -> String {
        let token = new_session_token();
        let now = now_unix();
        let entry = SessionEntry {
            username: username.to_string(),
            expires_at: now.saturating_add(self.session_ttl_secs),
        };
        let mut sessions = self.sessions.lock().await;
        sessions.retain(|_, s| s.expires_at > now);
        sessions.insert(token.clone(), entry);
        token
    }

    pub async fn create_session(&self, username: &str) -> String {
        self.insert_session(username).await
    }

    /// Creates a session only if the credential generation is still the one the password
    /// was verified against. The state read lock is held across insertion so a password
    /// change (which takes the write lock) cannot race with this check.
    pub async fn create_session_for_login(&self, expected_generation: u64) -> Option<(String, String)> {
        let guard = self.state.read().await;
        if guard.generation != expected_generation {
            return None;
        }
        let username = guard.record.username.clone();
        let token = self.insert_session(&username).await;
        Some((username, token))
    }

    pub async fn validate_session(&self, token: &str) -> Option<String> {
        if token.is_empty() {
            return None;
        }
        let now = now_unix();
        let mut sessions = self.sessions.lock().await;
        if let Some(entry) = sessions.get(token) {
            if entry.expires_at > now {
                return Some(entry.username.clone());
            }
        }
        sessions.remove(token);
        None
    }

    pub async fn revoke_session(&self, token: &str) {
        self.sessions.lock().await.remove(token);
    }

    pub async fn revoke_other_sessions(&self, keep: Option<&str>) {
        let now = now_unix();
        let mut sessions = self.sessions.lock().await;
        sessions.retain(|token, entry| {
            entry.expires_at > now && Some(token.as_str()) == keep
        });
    }

    /// Atomically reserves a failed-login slot **before** PBKDF2 runs.
    ///
    /// Returns `Err(retry_after_secs)` when this IP already used its full budget. A reserved
    /// slot is removed on successful login via [`Self::clear_login_failures`]; otherwise it
    /// remains counted, so concurrent wrong-password requests cannot bypass the limiter.
    pub async fn begin_login_attempt(&self, ip: &str) -> Result<(), u64> {
        let now = Instant::now();
        let mut map = self.login_attempts.lock().await;
        prune_login_attempts(&mut map, now);

        if !map.contains_key(ip) {
            while map.len() >= LOGIN_MAX_TRACKED_IPS {
                evict_oldest_login_ip(&mut map);
            }
        }

        let list = map.entry(ip.to_string()).or_default();
        if list.len() >= LOGIN_MAX_FAILURES {
            let oldest = list.iter().min().copied().unwrap_or(now);
            let elapsed = now.saturating_duration_since(oldest).as_secs();
            let retry_after = LOGIN_WINDOW_SECS.saturating_sub(elapsed).max(1);
            return Err(retry_after);
        }
        list.push(now);
        Ok(())
    }

    pub async fn clear_login_failures(&self, ip: &str) {
        self.login_attempts.lock().await.remove(ip);
    }
}

/// Extracts a named cookie from the `Cookie` header(s).
pub fn parse_cookie(headers: &HeaderMap, name: &str) -> Option<String> {
    for value in headers.get_all(header::COOKIE) {
        let Ok(raw) = value.to_str() else { continue };
        for part in raw.split(';') {
            let part = part.trim();
            if let Some((key, val)) = part.split_once('=') {
                if key.trim() == name {
                    let val = val.trim().trim_matches('"');
                    if !val.is_empty() {
                        return Some(val.to_string());
                    }
                }
            }
        }
    }
    None
}

pub fn session_cookie(headers: &HeaderMap) -> Option<String> {
    parse_cookie(headers, SESSION_COOKIE_NAME)
}

/// Detects HTTPS termination behind a reverse proxy (`X-Forwarded-Proto` / `Forwarded`).
pub fn is_secure_request(headers: &HeaderMap) -> bool {
    if let Some(proto) = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
    {
        if let Some(first) = proto.split(',').next() {
            if first.trim().eq_ignore_ascii_case("https") {
                return true;
            }
        }
    }
    if let Some(forwarded) = headers.get("forwarded").and_then(|v| v.to_str().ok()) {
        if forwarded.to_ascii_lowercase().contains("proto=https") {
            return true;
        }
    }
    false
}

/// Extracts the client IP for login rate limiting.
///
/// Forwarding headers are attacker-controlled unless the proxy in front of this service
/// strips them, so they are only honoured when `TRUST_PROXY=true`; otherwise the TCP peer
/// address is always used. Values are parsed strictly as [`IpAddr`] and canonicalized
/// (IPv4-mapped IPv6 becomes IPv4). Malformed values fall back to the peer address.
pub fn client_ip(headers: &HeaderMap, peer: Option<IpAddr>, trust_proxy: bool) -> String {
    let peer = peer.map(|ip| ip.to_canonical().to_string());
    if trust_proxy {
        if let Some(ip) = headers
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .and_then(|xff| xff.split(',').next())
            .map(str::trim)
            .and_then(|first| first.parse::<IpAddr>().ok())
        {
            return ip.to_canonical().to_string();
        }
        if let Some(ip) = headers
            .get("x-real-ip")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .and_then(|value| value.parse::<IpAddr>().ok())
        {
            return ip.to_canonical().to_string();
        }
    }
    peer.unwrap_or_else(|| "unknown".to_string())
}

pub fn build_session_cookie(token: &str, ttl_secs: u64, secure: bool) -> String {
    let mut cookie = format!(
        "{SESSION_COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/admin; Max-Age={ttl_secs}"
    );
    if secure {
        cookie.push_str("; Secure");
    }
    cookie
}

pub fn build_clear_cookie(secure: bool) -> String {
    let mut cookie = format!(
        "{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/admin; Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT"
    );
    if secure {
        cookie.push_str("; Secure");
    }
    cookie
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn test_auth() -> WebAuth {
        let record = make_record("admin", "correct-password").unwrap();
        let tmp_dir = std::env::temp_dir().join(format!("ai8-web-auth-{}", Uuid::new_v4()));
        WebAuth {
            auth_file: tmp_dir.join("auth.json"),
            state: RwLock::new(WebAuthState {
                record,
                generation: 1,
            }),
            sessions: Mutex::new(HashMap::new()),
            login_attempts: Mutex::new(HashMap::new()),
            password_lock: Mutex::new(()),
            session_ttl_secs: 3600,
            verification_sem: Arc::new(Semaphore::new(LOGIN_MAX_CONCURRENT_VERIFICATIONS)),
        }
    }

    #[test]
    fn new_password_policy() {
        assert!(validate_new_password("").is_err());
        assert!(validate_new_password("        ").is_err());
        assert!(validate_new_password("short").is_err());
        assert!(validate_new_password("1234567").is_err());
        assert!(validate_new_password("12345678").is_ok());
        assert!(validate_new_password(&"x".repeat(257)).is_err());
    }

    #[tokio::test]
    async fn password_hash_verify_and_change() {
        let auth = test_auth();
        assert!(auth.verify_login("admin", "correct-password").await.is_some());
        assert!(auth.verify_login("admin", "wrong-password").await.is_none());
        assert!(auth.verify_login("root", "correct-password").await.is_none());

        let session = auth.create_session("admin").await;
        let changed = auth
            .change_password("correct-password", "brand-new-password", &session)
            .await
            .unwrap();
        assert_eq!(changed.username, "admin");
        assert_ne!(changed.token, session);
        assert!(auth.validate_session(&session).await.is_none());
        assert_eq!(
            auth.validate_session(&changed.token).await.as_deref(),
            Some("admin")
        );
        assert!(auth.verify_current_password("brand-new-password").await);
        assert!(!auth.verify_current_password("correct-password").await);
        assert!(auth.verify_login("admin", "brand-new-password").await.is_some());
        if let Some(dir) = auth.auth_file.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[tokio::test]
    async fn auth_file_init_persist_and_reload() {
        let dir = std::env::temp_dir().join(format!("ai8-web-auth-{}", Uuid::new_v4()));
        let path = dir.join("auth.json");

        // Missing auth file + empty password must fail clearly.
        let err = WebAuth::load_or_init(
            path.clone(),
            "admin".into(),
            String::new(),
            Duration::from_secs(3600),
        )
        .await
        .err()
        .expect("empty password without auth file must fail");
        assert!(err.contains("WEB_PASSWORD"));

        let auth = WebAuth::load_or_init(
            path.clone(),
            "admin".into(),
            "first-password".into(),
            Duration::from_secs(3600),
        )
        .await
        .unwrap();
        assert!(auth.verify_login("admin", "first-password").await.is_some());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Persisted file wins over env vars on reload.
        let reloaded = WebAuth::load_or_init(
            path.clone(),
            "other".into(),
            "other-password".into(),
            Duration::from_secs(3600),
        )
        .await
        .unwrap();
        assert!(reloaded.verify_login("admin", "first-password").await.is_some());
        assert!(reloaded.verify_login("other", "other-password").await.is_none());

        let session = reloaded.create_session("admin").await;
        reloaded
            .change_password("first-password", "changed-password", &session)
            .await
            .unwrap();
        assert!(reloaded.verify_current_password("changed-password").await);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stale_login_generation_is_rejected() {
        let auth = test_auth();
        let stale_generation = auth.verify_login("admin", "correct-password").await.unwrap();
        let session = auth.create_session("admin").await;
        auth.change_password("correct-password", "brand-new-password", &session)
            .await
            .unwrap();
        assert!(auth.create_session_for_login(stale_generation).await.is_none());

        let fresh_generation = auth.verify_login("admin", "brand-new-password").await.unwrap();
        assert!(auth
            .create_session_for_login(fresh_generation)
            .await
            .is_some());
        if let Some(dir) = auth.auth_file.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[tokio::test]
    async fn password_change_requires_current_session() {
        let auth = test_auth();
        let session = auth.create_session("admin").await;
        auth.revoke_session(&session).await;
        assert_eq!(
            auth.change_password("correct-password", "new-password-1", &session)
                .await
                .unwrap_err(),
            PasswordChangeError::AuthChanged
        );
        // The failed attempt must not have changed the credentials.
        assert!(auth.verify_current_password("correct-password").await);
    }

    #[test]
    fn username_validation_rules() {
        assert_eq!(validate_new_username("  admin2  ").as_deref(), Ok("admin2"));
        assert_eq!(validate_new_username("管理员").as_deref(), Ok("管理员"));
        assert!(validate_new_username("").is_err());
        assert!(validate_new_username("    ").is_err());
        assert!(validate_new_username(&"a".repeat(65)).is_err());
        assert_eq!(validate_new_username(&"a".repeat(64)).unwrap().len(), 64);
        assert!(validate_new_username("bad name").is_err());
        assert!(validate_new_username("bad\tname").is_err());
        assert!(validate_new_username("bad\u{0}name").is_err());
    }

    async fn reload(auth: &WebAuth) -> WebAuth {
        WebAuth::load_or_init(
            auth.auth_file.clone(),
            "env".into(),
            "env-password".into(),
            Duration::from_secs(3600),
        )
        .await
        .unwrap()
    }

    fn cleanup(auth: &WebAuth) {
        if let Some(dir) = auth.auth_file.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[tokio::test]
    async fn change_username_only_preserves_password_and_rotates_sessions() {
        let auth = test_auth();
        let current = auth.create_session("admin").await;
        let other = auth.create_session("admin").await;

        let changed = auth
            .change_credentials("correct-password", Some("root"), None, &current)
            .await
            .unwrap();
        assert_eq!(changed.username, "root");
        assert_ne!(changed.token, current);

        // Old username rejected; new username still accepts the OLD password (hash kept).
        assert!(auth.verify_login("admin", "correct-password").await.is_none());
        assert!(auth.verify_login("root", "correct-password").await.is_some());
        // Every other session revoked; the initiating session was rotated too.
        assert!(auth.validate_session(&other).await.is_none());
        assert!(auth.validate_session(&current).await.is_none());
        assert_eq!(
            auth.validate_session(&changed.token).await.as_deref(),
            Some("root")
        );

        let reloaded = reload(&auth).await;
        assert!(reloaded
            .verify_login("root", "correct-password")
            .await
            .is_some());
        assert!(reloaded
            .verify_login("admin", "correct-password")
            .await
            .is_none());
        cleanup(&auth);
    }

    #[tokio::test]
    async fn change_username_and_password_together() {
        let auth = test_auth();
        let session = auth.create_session("admin").await;

        let changed = auth
            .change_credentials(
                "correct-password",
                Some("root"),
                Some("brand-new-password"),
                &session,
            )
            .await
            .unwrap();
        assert_eq!(changed.username, "root");
        assert!(auth.verify_login("admin", "correct-password").await.is_none());
        assert!(auth
            .verify_login("admin", "brand-new-password")
            .await
            .is_none());
        assert!(auth
            .verify_login("root", "brand-new-password")
            .await
            .is_some());
        assert!(auth.validate_session(&session).await.is_none());
        assert_eq!(
            auth.validate_session(&changed.token).await.as_deref(),
            Some("root")
        );
        assert_eq!(auth.state.read().await.generation, 2);

        let reloaded = reload(&auth).await;
        assert!(reloaded
            .verify_login("root", "brand-new-password")
            .await
            .is_some());
        assert!(reloaded
            .verify_login("root", "correct-password")
            .await
            .is_none());
        cleanup(&auth);
    }

    #[tokio::test]
    async fn change_credentials_rejects_noop_and_wrong_password() {
        let auth = test_auth();
        let session = auth.create_session("admin").await;
        let (before_user, before_generation) = {
            let guard = auth.state.read().await;
            (guard.record.username.clone(), guard.generation)
        };

        // Same username with no new password is a no-op and must be rejected.
        assert!(matches!(
            auth.change_credentials("correct-password", Some("admin"), None, &session)
                .await,
            Err(PasswordChangeError::InvalidInput(_))
        ));
        // Blank username plus blank/absent password must be rejected.
        assert!(matches!(
            auth.change_credentials("correct-password", Some("   "), Some(""), &session)
                .await,
            Err(PasswordChangeError::InvalidInput(_))
        ));
        assert!(matches!(
            auth.change_credentials("correct-password", None, None, &session)
                .await,
            Err(PasswordChangeError::InvalidInput(_))
        ));
        // A wrong old password must leave username/generation and the session untouched.
        assert_eq!(
            auth.change_credentials("wrong-password", Some("root"), None, &session)
                .await
                .unwrap_err(),
            PasswordChangeError::InvalidPassword
        );
        {
            let guard = auth.state.read().await;
            assert_eq!(guard.record.username, before_user);
            assert_eq!(guard.generation, before_generation);
        }
        assert_eq!(
            auth.validate_session(&session).await.as_deref(),
            Some("admin")
        );
        cleanup(&auth);
    }

    #[tokio::test]
    async fn sessions_and_revocation() {
        let auth = test_auth();
        let t1 = auth.create_session("admin").await;
        let t2 = auth.create_session("admin").await;
        assert_ne!(t1, t2);
        assert_eq!(auth.validate_session(&t1).await.as_deref(), Some("admin"));

        // Expired sessions are rejected and dropped.
        {
            let mut sessions = auth.sessions.lock().await;
            sessions.insert(
                "expired-token".into(),
                SessionEntry {
                    username: "admin".into(),
                    expires_at: now_unix().saturating_sub(1),
                },
            );
        }
        assert!(auth.validate_session("expired-token").await.is_none());

        auth.revoke_other_sessions(Some(&t1)).await;
        assert_eq!(auth.validate_session(&t1).await.as_deref(), Some("admin"));
        assert!(auth.validate_session(&t2).await.is_none());

        auth.revoke_session(&t1).await;
        assert!(auth.validate_session(&t1).await.is_none());
    }

    #[tokio::test]
    async fn login_rate_limit() {
        let auth = test_auth();
        let ip = "203.0.113.9";
        for _ in 0..LOGIN_MAX_FAILURES {
            assert!(auth.begin_login_attempt(ip).await.is_ok());
        }
        let retry = auth
            .begin_login_attempt(ip)
            .await
            .err()
            .expect("must be limited");
        assert!((1..=LOGIN_WINDOW_SECS).contains(&retry));
        // Other IPs are unaffected.
        assert!(auth.begin_login_attempt("203.0.113.10").await.is_ok());
        auth.clear_login_failures(ip).await;
        assert!(auth.begin_login_attempt(ip).await.is_ok());
    }

    #[test]
    fn cookie_and_header_helpers() {
        let mut headers = HeaderMap::new();
        let cookie_header = format!("foo=bar; {SESSION_COOKIE_NAME}=tok123; other=1");
        headers.insert(
            header::COOKIE,
            HeaderValue::from_str(&cookie_header).unwrap(),
        );
        assert_eq!(session_cookie(&headers).as_deref(), Some("tok123"));
        assert!(!is_secure_request(&headers));

        headers.insert("x-forwarded-proto", HeaderValue::from_static("https"));
        assert!(is_secure_request(&headers));
        headers.insert("x-forwarded-proto", HeaderValue::from_static("http, https"));
        assert!(!is_secure_request(&headers));

        let cookie = build_session_cookie("tok", 86400, true);
        assert!(cookie.starts_with(&format!("{SESSION_COOKIE_NAME}=tok;")));
        assert!(cookie.contains("HttpOnly"));
        assert!(cookie.contains("SameSite=Lax"));
        assert!(cookie.contains("Path=/admin"));
        assert!(cookie.contains("Max-Age=86400"));
        assert!(cookie.ends_with("; Secure"));
        assert!(!build_session_cookie("tok", 10, false).contains("Secure"));
        assert!(build_clear_cookie(false).contains("Max-Age=0"));

        headers.insert(
            "x-forwarded-for",
            HeaderValue::from_static("198.51.100.7, 10.0.0.1"),
        );
        let peer: IpAddr = "127.0.0.1".parse().unwrap();
        // Forwarding headers are ignored unless TRUST_PROXY is enabled.
        assert_eq!(client_ip(&headers, Some(peer), false), "127.0.0.1");
        assert_eq!(client_ip(&headers, Some(peer), true), "198.51.100.7");

        headers.insert(
            "x-forwarded-for",
            HeaderValue::from_static("::ffff:10.0.0.9"),
        );
        assert_eq!(client_ip(&headers, Some(peer), true), "10.0.0.9");

        headers.insert("x-forwarded-for", HeaderValue::from_static("not-an-ip"));
        headers.insert("x-real-ip", HeaderValue::from_static("203.0.113.77"));
        assert_eq!(client_ip(&headers, Some(peer), true), "203.0.113.77");
        headers.remove("x-real-ip");
        assert_eq!(client_ip(&headers, Some(peer), true), "127.0.0.1");

        let empty = HeaderMap::new();
        assert_eq!(client_ip(&empty, Some(peer), false), "127.0.0.1");
        assert_eq!(client_ip(&empty, None, false), "unknown");
    }
}
