use crate::auth::{constant_time_eq, now_unix};
use crate::config::SessionMode;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tokio::sync::{Mutex, RwLock};
use tracing::{info, warn};
use uuid::Uuid;

pub const MAX_SESSIONS_UPPER: usize = 4096;
pub const SESSION_TTL_UPPER_SECS: u64 = 30 * 24 * 3600;
pub const MODEL_CACHE_TTL_UPPER_SECS: u64 = 24 * 3600;

/// Runtime-tunable settings. Initialized from env vars when `SETTINGS_FILE` does not exist;
/// afterwards managed from the Web UI and persisted to disk.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RuntimeSettings {
    pub session_mode: SessionMode,
    pub max_sessions: usize,
    pub session_ttl_secs: u64,
    pub delete_evicted_sessions: bool,
    pub default_web_search: bool,
    pub model_cache_ttl_secs: u64,
    /// Optional upstream HTTP/HTTPS/SOCKS5/SOCKS5H proxy URL. Empty string means direct.
    pub upstream_proxy: String,
}

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            session_mode: SessionMode::Reuse,
            max_sessions: 64,
            session_ttl_secs: 3600,
            delete_evicted_sessions: true,
            default_web_search: false,
            model_cache_ttl_secs: 300,
            upstream_proxy: String::new(),
        }
    }
}

impl RuntimeSettings {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_sessions == 0 || self.max_sessions > MAX_SESSIONS_UPPER {
            return Err(format!(
                "max_sessions 必须在 1 到 {MAX_SESSIONS_UPPER} 之间"
            ));
        }
        if self.session_ttl_secs > SESSION_TTL_UPPER_SECS {
            return Err(format!(
                "session_ttl_secs 不能超过 {SESSION_TTL_UPPER_SECS} 秒（30 天）"
            ));
        }
        if self.model_cache_ttl_secs == 0 || self.model_cache_ttl_secs > MODEL_CACHE_TTL_UPPER_SECS {
            return Err(format!(
                "model_cache_ttl_secs 必须在 1 到 {MODEL_CACHE_TTL_UPPER_SECS} 秒之间"
            ));
        }
        validate_upstream_proxy(&self.upstream_proxy)?;
        Ok(())
    }
}

/// Validates and trims an optional upstream proxy URL (`http`, `https`, `socks5`, `socks5h`).
/// Empty/whitespace input clears the proxy (direct connection).
pub fn validate_upstream_proxy(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if trimmed.len() > 512 {
        return Err("代理 URL 长度不能超过 512 个字符".into());
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("代理 URL 不能包含空白或控制字符".into());
    }
    let url = reqwest::Url::parse(trimmed).map_err(|_| "代理 URL 格式无效".to_string())?;
    let scheme = url.scheme();
    if !matches!(scheme, "http" | "https" | "socks5" | "socks5h") {
        return Err("代理协议仅支持 http、https、socks5 或 socks5h".into());
    }
    if url.host_str().is_none_or(|h| h.is_empty()) {
        return Err("代理 URL 缺少主机名".into());
    }
    if matches!(scheme, "socks5" | "socks5h") {
        if url.port().is_none() {
            return Err("SOCKS5 代理 URL 必须显式指定端口".into());
        }
    } else if url.port_or_known_default().is_none() {
        return Err("代理 URL 缺少有效端口".into());
    }
    if url.query().is_some() || url.fragment().is_some() || (!url.path().is_empty() && url.path() != "/") {
        return Err("代理 URL 不能包含路径、查询参数或片段".into());
    }
    // Confirm reqwest itself accepts the URL without echoing credentials in error messages.
    reqwest::Proxy::all(trimmed).map_err(|_| "代理 URL 不被 HTTP 客户端支持".to_string())?;
    Ok(trimmed.to_string())
}

/// Redacts any embedded password from a proxy URL for safe display in UI and logs.
pub fn redact_proxy_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Ok(url) = reqwest::Url::parse(trimmed) else {
        return "[invalid proxy]".to_string();
    };
    let host = url.host_str().unwrap_or("");
    let port_part = url.port().map(|p| format!(":{p}")).unwrap_or_default();
    if url.password().is_some() {
        if !url.username().is_empty() {
            format!("{}://{}:****@{}{}", url.scheme(), url.username(), host, port_part)
        } else {
            format!("{}://:****@{}{}", url.scheme(), host, port_part)
        }
    } else if !url.username().is_empty() {
        format!("{}://{}@{}{}", url.scheme(), url.username(), host, port_part)
    } else {
        format!("{}://{}{}", url.scheme(), host, port_part)
    }
}

fn default_enabled() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ApiKeyEntry {
    pub id: String,
    pub name: String,
    pub key: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default)]
    pub last_used_at: Option<u64>,
    #[serde(default)]
    pub request_count: u64,
}

/// Immutable identity of an authenticated API key.
///
/// `id` is stable and is the only value used for session namespacing
/// (`key:default` or `key:<uuid>`); `name` is mutable display metadata used solely in
/// request logs and the UI, so renaming or recreating a key can never inherit another
/// key's pooled upstream session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiKeyIdentity {
    pub id: String,
    pub name: String,
}

/// Read-only view of the built-in `.env` `PROXY_API_KEY` (`"default"`).
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct DefaultKeyInfo {
    pub id: String,
    pub name: String,
    pub key: String,
    pub enabled: bool,
    pub read_only: bool,
    pub last_used_at: Option<u64>,
    pub request_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct PersistedData {
    #[serde(default)]
    settings: RuntimeSettings,
    #[serde(default)]
    api_keys: Vec<ApiKeyEntry>,
}

#[derive(Clone, Debug, Default)]
struct DefaultKeyUsage {
    last_used_at: Option<u64>,
    request_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettingsError {
    Invalid(String),
    Conflict(String),
    NotFound,
    Io(String),
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SettingsError::Invalid(msg) => write!(f, "{msg}"),
            SettingsError::Conflict(msg) => write!(f, "{msg}"),
            SettingsError::NotFound => write!(f, "not found"),
            SettingsError::Io(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for SettingsError {}

pub struct SettingsStore {
    path: PathBuf,
    inner: RwLock<PersistedData>,
    default_key: String,
    default_usage: Mutex<DefaultKeyUsage>,
}

impl SettingsStore {
    /// Loads `SETTINGS_FILE` or initializes it from env-derived `initial`.
    pub async fn load(path: PathBuf, initial: RuntimeSettings, default_key: String) -> Self {
        let mut data = PersistedData {
            settings: initial.clone(),
            api_keys: Vec::new(),
        };
        let mut persist_initial = false;

        match tokio::fs::read_to_string(&path).await {
            Ok(content) => match serde_json::from_str::<PersistedData>(&content) {
                Ok(parsed) => {
                    if let Err(err) = parsed.settings.validate() {
                        warn!(
                            path = %path.display(),
                            error = %err,
                            "Persisted settings out of bounds; falling back to env defaults"
                        );
                    } else {
                        info!(
                            path = %path.display(),
                            api_keys = parsed.api_keys.len(),
                            "Loaded persisted runtime settings"
                        );
                        data = parsed;
                    }
                }
                Err(err) => {
                    warn!(
                        path = %path.display(),
                        error = %err,
                        "Failed to parse settings file; falling back to env defaults"
                    );
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                persist_initial = true;
            }
            Err(err) => {
                warn!(
                    path = %path.display(),
                    error = %err,
                    "Failed to read settings file; using env defaults"
                );
            }
        }

        let store = Self {
            path,
            inner: RwLock::new(data),
            default_key: default_key.trim().to_string(),
            default_usage: Mutex::new(DefaultKeyUsage::default()),
        };

        if persist_initial {
            let snapshot = store.inner.read().await.clone();
            if let Err(err) = store.persist(&snapshot).await {
                warn!(path = %store.path.display(), error = %err, "Failed to persist initial settings file");
            }
        }

        store
    }

    pub async fn snapshot(&self) -> RuntimeSettings {
        self.inner.read().await.settings.clone()
    }

    pub async fn update(&self, mut new_settings: RuntimeSettings) -> Result<RuntimeSettings, SettingsError> {
        new_settings.upstream_proxy =
            validate_upstream_proxy(&new_settings.upstream_proxy).map_err(SettingsError::Invalid)?;
        new_settings
            .validate()
            .map_err(SettingsError::Invalid)?;
        let mut guard = self.inner.write().await;
        let mut next = guard.clone();
        next.settings = new_settings;
        self.persist(&next).await.map_err(SettingsError::Io)?;
        let updated = next.settings.clone();
        *guard = next;
        Ok(updated)
    }

    /// Resolves an OpenAI Bearer token to its immutable identity, updating usage counters.
    /// Built-in `.env` `PROXY_API_KEY` resolves to id/name `"default"`.
    pub async fn authenticate_api_key(&self, candidate: &str) -> Option<ApiKeyIdentity> {
        if candidate.is_empty() {
            return None;
        }

        // `matched_id`: outer Some = matched; inner None = built-in default key.
        let mut matched_id: Option<Option<String>> = None;
        let mut matched_name: Option<String> = None;

        if !self.default_key.is_empty() && constant_time_eq(candidate, &self.default_key) {
            matched_id = Some(None);
            matched_name = Some("default".to_string());
        }
        {
            let guard = self.inner.read().await;
            for entry in &guard.api_keys {
                if entry.enabled && constant_time_eq(candidate, &entry.key) {
                    matched_id = Some(Some(entry.id.clone()));
                    matched_name = Some(entry.name.clone());
                }
            }
        }

        let id = matched_id?;
        let name = matched_name?;
        let identity = ApiKeyIdentity {
            id: id.clone().unwrap_or_else(|| "default".to_string()),
            name,
        };
        let now = now_unix();
        match id {
            None => {
                let mut usage = self.default_usage.lock().await;
                usage.last_used_at = Some(now);
                usage.request_count = usage.request_count.saturating_add(1);
            }
            Some(key_id) => {
                let mut guard = self.inner.write().await;
                if let Some(entry) = guard.api_keys.iter_mut().find(|e| e.id == key_id) {
                    entry.last_used_at = Some(now);
                    entry.request_count = entry.request_count.saturating_add(1);
                }
            }
        }
        Some(identity)
    }

    pub async fn list_keys(&self) -> Vec<ApiKeyEntry> {
        self.inner.read().await.api_keys.clone()
    }

    pub async fn default_key_info(&self) -> DefaultKeyInfo {
        let usage = self.default_usage.lock().await.clone();
        DefaultKeyInfo {
            id: "default".to_string(),
            name: "default".to_string(),
            key: self.default_key.clone(),
            enabled: true,
            read_only: true,
            last_used_at: usage.last_used_at,
            request_count: usage.request_count,
        }
    }

    pub async fn create_key(
        &self,
        name: &str,
        key: Option<&str>,
    ) -> Result<ApiKeyEntry, SettingsError> {
        let name = validate_key_name(name)?;
        let mut guard = self.inner.write().await;
        let mut next = guard.clone();

        if next
            .api_keys
            .iter()
            .any(|k| k.name.eq_ignore_ascii_case(&name))
        {
            return Err(SettingsError::Conflict(format!(
                "已存在名为 '{name}' 的 API Key"
            )));
        }

        let key_value = match key.map(str::trim).filter(|s| !s.is_empty()) {
            Some(custom) => {
                if custom.chars().count() > 512 {
                    return Err(SettingsError::Invalid(
                        "自定义 API Key 不能超过 512 个字符".into(),
                    ));
                }
                if custom.chars().any(|c| c.is_control()) {
                    return Err(SettingsError::Invalid(
                        "自定义 API Key 不能包含控制字符".into(),
                    ));
                }
                if constant_time_eq(custom, &self.default_key)
                    || next
                        .api_keys
                        .iter()
                        .any(|k| constant_time_eq(custom, &k.key))
                {
                    return Err(SettingsError::Conflict("该 API Key 已被使用".into()));
                }
                custom.to_string()
            }
            None => {
                let mut generated = generate_api_key();
                let mut attempts = 0;
                while (constant_time_eq(&generated, &self.default_key)
                    || next.api_keys.iter().any(|k| k.key == generated))
                    && attempts < 8
                {
                    generated = generate_api_key();
                    attempts += 1;
                }
                generated
            }
        };

        let entry = ApiKeyEntry {
            id: Uuid::new_v4().simple().to_string(),
            name,
            key: key_value,
            enabled: true,
            created_at: now_unix(),
            last_used_at: None,
            request_count: 0,
        };
        next.api_keys.push(entry.clone());
        self.persist(&next).await.map_err(SettingsError::Io)?;
        *guard = next;
        Ok(entry)
    }

    pub async fn update_key(
        &self,
        id: &str,
        name: Option<&str>,
        enabled: Option<bool>,
    ) -> Result<ApiKeyEntry, SettingsError> {
        let mut guard = self.inner.write().await;
        let mut next = guard.clone();
        let Some(idx) = next.api_keys.iter().position(|k| k.id == id) else {
            return Err(SettingsError::NotFound);
        };

        if let Some(new_name) = name {
            let validated = validate_key_name(new_name)?;
            if next
                .api_keys
                .iter()
                .enumerate()
                .any(|(i, k)| i != idx && k.name.eq_ignore_ascii_case(&validated))
            {
                return Err(SettingsError::Conflict(format!(
                    "已存在名为 '{validated}' 的 API Key"
                )));
            }
            next.api_keys[idx].name = validated;
        }
        if let Some(enabled) = enabled {
            next.api_keys[idx].enabled = enabled;
        }

        self.persist(&next).await.map_err(SettingsError::Io)?;
        let updated = next.api_keys[idx].clone();
        *guard = next;
        Ok(updated)
    }

    pub async fn delete_key(&self, id: &str) -> Result<ApiKeyEntry, SettingsError> {
        let mut guard = self.inner.write().await;
        let mut next = guard.clone();
        let Some(idx) = next.api_keys.iter().position(|k| k.id == id) else {
            return Err(SettingsError::NotFound);
        };
        let removed = next.api_keys.remove(idx);
        self.persist(&next).await.map_err(SettingsError::Io)?;
        *guard = next;
        Ok(removed)
    }

    async fn persist(&self, data: &PersistedData) -> Result<(), String> {
        let body = serde_json::to_vec_pretty(data).map_err(|e| format!("序列化配置失败: {e}"))?;
        crate::auth::write_private_file(self.path.clone(), body).await
    }
}

fn generate_api_key() -> String {
    format!("sk-ai8-{}", Uuid::new_v4().simple())
}

fn validate_key_name(name: &str) -> Result<String, SettingsError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(SettingsError::Invalid("API Key 名称不能为空".into()));
    }
    if trimmed.chars().count() > 64 {
        return Err(SettingsError::Invalid(
            "API Key 名称不能超过 64 个字符".into(),
        ));
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err(SettingsError::Invalid(
            "API Key 名称不能包含控制字符".into(),
        ));
    }
    if trimmed.contains('|') {
        return Err(SettingsError::Invalid(
            "API Key 名称不能包含 '|'（会话作用域分隔符）".into(),
        ));
    }
    if trimmed.eq_ignore_ascii_case("default") || trimmed.eq_ignore_ascii_case("web-test") {
        return Err(SettingsError::Invalid(format!(
            "名称 '{trimmed}' 为保留名称，请使用其他名称"
        )));
    }
    Ok(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn initial_settings() -> RuntimeSettings {
        RuntimeSettings {
            session_mode: SessionMode::Ephemeral,
            max_sessions: 12,
            session_ttl_secs: 600,
            delete_evicted_sessions: false,
            default_web_search: true,
            model_cache_ttl_secs: 120,
            upstream_proxy: String::new(),
        }
    }

    async fn temp_store() -> (SettingsStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!("ai8-settings-test-{}", Uuid::new_v4()));
        let path = dir.join("settings.json");
        let store = SettingsStore::load(path.clone(), initial_settings(), "env-default-key".into()).await;
        (store, dir)
    }

    fn key_name(identity: Option<ApiKeyIdentity>) -> Option<String> {
        identity.map(|k| k.name)
    }

    #[test]
    fn validation_bounds() {
        let mut s = RuntimeSettings::default();
        assert!(s.validate().is_ok());

        s.max_sessions = 0;
        assert!(s.validate().is_err());
        s.max_sessions = MAX_SESSIONS_UPPER + 1;
        assert!(s.validate().is_err());
        s.max_sessions = 4;
        assert!(s.validate().is_ok());

        s.session_ttl_secs = 0;
        assert!(s.validate().is_ok());
        s.session_ttl_secs = SESSION_TTL_UPPER_SECS + 1;
        assert!(s.validate().is_err());
        s.session_ttl_secs = 300;

        s.model_cache_ttl_secs = 0;
        assert!(s.validate().is_err());
        s.model_cache_ttl_secs = MODEL_CACHE_TTL_UPPER_SECS + 1;
        assert!(s.validate().is_err());
        s.model_cache_ttl_secs = 10;
        assert!(s.validate().is_ok());

        s.upstream_proxy = "ftp://example.com:21".into();
        assert!(s.validate().is_err());
        s.upstream_proxy = "socks5h://user:pass@hk.example.com:1080".into();
        assert!(s.validate().is_ok());
    }

    #[test]
    fn proxy_validation_and_redaction() {
        assert_eq!(validate_upstream_proxy("   ").unwrap(), "");
        assert_eq!(
            validate_upstream_proxy("http://127.0.0.1:7890").unwrap(),
            "http://127.0.0.1:7890"
        );
        assert_eq!(
            validate_upstream_proxy("https://proxy.example.com").unwrap(),
            "https://proxy.example.com"
        );
        assert_eq!(
            validate_upstream_proxy("socks5://127.0.0.1:1080").unwrap(),
            "socks5://127.0.0.1:1080"
        );
        assert_eq!(
            validate_upstream_proxy("socks5h://alice:secret@hk.example.com:1080").unwrap(),
            "socks5h://alice:secret@hk.example.com:1080"
        );

        assert!(validate_upstream_proxy("ftp://127.0.0.1:21").is_err());
        assert!(validate_upstream_proxy("socks5://hk.example.com").is_err());
        assert!(validate_upstream_proxy("http://bad host:8080").is_err());
        assert!(validate_upstream_proxy("http://127.0.0.1:8080/path").is_err());
        assert!(validate_upstream_proxy("http://127.0.0.1:8080?x=1").is_err());

        assert_eq!(
            redact_proxy_url("socks5h://alice:secret@hk.example.com:1080"),
            "socks5h://alice:****@hk.example.com:1080"
        );
        assert_eq!(
            redact_proxy_url("http://127.0.0.1:7890"),
            "http://127.0.0.1:7890"
        );
        assert_eq!(redact_proxy_url(""), "");
        assert_eq!(redact_proxy_url("not-a-url"), "[invalid proxy]");
    }

    #[tokio::test]
    async fn persistence_roundtrip_and_update() {
        let (store, dir) = temp_store().await;
        assert_eq!(store.snapshot().await, initial_settings());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.join("settings.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let mut next = initial_settings();
        next.session_mode = SessionMode::Reuse;
        next.max_sessions = 32;
        next.model_cache_ttl_secs = 45;
        let updated = store.update(next.clone()).await.unwrap();
        assert_eq!(updated, next);

        let mut invalid = next.clone();
        invalid.max_sessions = 0;
        assert!(matches!(
            store.update(invalid).await,
            Err(SettingsError::Invalid(_))
        ));
        assert_eq!(store.snapshot().await, next, "failed update must not mutate state");

        // Reload from disk and verify persisted values.
        let reloaded =
            SettingsStore::load(dir.join("settings.json"), RuntimeSettings::default(), "env-default-key".into())
                .await;
        assert_eq!(reloaded.snapshot().await, next);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn named_api_keys_lifecycle() {
        let (store, dir) = temp_store().await;

        // Built-in default key.
        assert_eq!(
            key_name(store.authenticate_api_key("env-default-key").await).as_deref(),
            Some("default")
        );
        assert!(store.authenticate_api_key("wrong-key").await.is_none());
        let info = store.default_key_info().await;
        assert_eq!(info.request_count, 1);
        assert!(info.last_used_at.is_some());
        assert!(info.read_only);

        // Auto-generated key.
        let created = store.create_key("magpie", None).await.unwrap();
        assert_eq!(created.name, "magpie");
        assert!(created.key.starts_with("sk-ai8-"));
        assert_eq!(created.key.len(), "sk-ai8-".len() + 32);
        assert!(created.enabled);
        assert_eq!(created.request_count, 0);

        // Duplicate name / reserved name / duplicate key rejected.
        assert!(matches!(
            store.create_key("MAGPIE", None).await,
            Err(SettingsError::Conflict(_))
        ));
        assert!(matches!(
            store.create_key("default", None).await,
            Err(SettingsError::Invalid(_))
        ));
        assert!(matches!(
            store.create_key("web-test", None).await,
            Err(SettingsError::Invalid(_))
        ));
        assert!(matches!(
            store.create_key("dup-key", Some("env-default-key")).await,
            Err(SettingsError::Conflict(_))
        ));
        assert!(matches!(
            store.create_key("   ", None).await,
            Err(SettingsError::Invalid(_))
        ));
        assert!(matches!(
            store.create_key("bad|name", None).await,
            Err(SettingsError::Invalid(_))
        ));

        // Custom key + authentication updates counters.
        let custom = store
            .create_key("cherry", Some("sk-custom-cherry-key"))
            .await
            .unwrap();
        assert_eq!(custom.key, "sk-custom-cherry-key");
        assert_eq!(
            key_name(
                store
                    .authenticate_api_key("sk-custom-cherry-key")
                    .await
            )
            .as_deref(),
            Some("cherry")
        );

        // Toggle enabled state.
        let disabled = store.update_key(&custom.id, None, Some(false)).await.unwrap();
        assert!(!disabled.enabled);
        assert!(store.authenticate_api_key("sk-custom-cherry-key").await.is_none());
        let enabled = store
            .update_key(&custom.id, Some("cherry-renamed"), Some(true))
            .await
            .unwrap();
        assert!(enabled.enabled);
        assert_eq!(enabled.name, "cherry-renamed");
        let renamed_identity = store
            .authenticate_api_key("sk-custom-cherry-key")
            .await
            .unwrap();
        assert_eq!(renamed_identity.name, "cherry-renamed");
        assert_eq!(
            renamed_identity.id, custom.id,
            "session identity must stay bound to the immutable key id after rename"
        );
        assert!(matches!(
            store.update_key("missing-id", None, Some(true)).await,
            Err(SettingsError::NotFound)
        ));

        // Usage persisted in memory + reload keeps entries.
        let keys = store.list_keys().await;
        assert_eq!(keys.len(), 2);
        let magpie = keys.iter().find(|k| k.name == "magpie").unwrap();
        assert_eq!(magpie.request_count, 0);

        let reloaded = SettingsStore::load(
            dir.join("settings.json"),
            RuntimeSettings::default(),
            "env-default-key".into(),
        )
        .await;
        assert_eq!(reloaded.list_keys().await.len(), 2);
        assert_eq!(
            key_name(
                reloaded
                    .authenticate_api_key("env-default-key")
                    .await
            )
            .as_deref(),
            Some("default")
        );

        // Delete.
        let removed = store.delete_key(&custom.id).await.unwrap();
        assert_eq!(removed.id, custom.id);
        assert!(store.authenticate_api_key("sk-custom-cherry-key").await.is_none());
        assert!(matches!(
            store.delete_key(&custom.id).await,
            Err(SettingsError::NotFound)
        ));
        assert_eq!(store.list_keys().await.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
