use crate::request_log::{DEFAULT_MAX_LOG_ENTRIES, MAX_LOG_ENTRIES_UPPER};
use crate::settings::{
    MAX_SESSIONS_UPPER, MODEL_CACHE_TTL_UPPER_SECS, SESSION_TTL_UPPER_SECS,
};
use serde::{Deserialize, Serialize};
use std::env;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionMode {
    Reuse,
    Ephemeral,
}

impl SessionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            SessionMode::Reuse => "reuse",
            SessionMode::Ephemeral => "ephemeral",
        }
    }
}

impl Default for SessionMode {
    fn default() -> Self {
        SessionMode::Reuse
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub listen_addr: String,
    pub proxy_api_key: String,
    pub admin_key: String,
    pub initial_token: Option<String>,
    pub site_url: String,
    pub api_base_url: String,
    pub app_version: String,
    pub locale: String,
    pub token_file: PathBuf,
    pub session_mode: SessionMode,
    pub delete_evicted_sessions: bool,
    pub max_sessions: usize,
    pub session_ttl: Duration,
    pub model_cache_ttl: Duration,
    pub max_body_bytes: usize,
    pub max_download_bytes: usize,
    pub upstream_timeout: Duration,
    pub json_timeout: Duration,
    pub download_timeout: Duration,
    pub upstream_proxy: String,
    pub status_check_interval: Duration,
    pub allow_private_urls: bool,
    pub auto_discover_upstream: bool,
    pub default_web_search: bool,
    /// Trust `X-Forwarded-For` / `X-Real-IP` / `X-Forwarded-Host`.
    /// Enable only when a reverse proxy that overwrites these headers fronts the service.
    pub trust_proxy: bool,
    // Web control panel / login
    pub web_username: String,
    /// Raw WEB_PASSWORD env value. May be empty only when a persisted AUTH_FILE exists.
    pub web_password: String,
    pub auth_file: PathBuf,
    pub settings_file: PathBuf,
    pub web_session_ttl: Duration,
    // Request log persistence
    /// `None` disables persistence (REQUEST_LOG_FILE set to an empty string).
    pub request_log_file: Option<PathBuf>,
    pub request_log_max_entries: usize,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let listen_addr = env_or("LISTEN_ADDR", "0.0.0.0:8080");
        let proxy_api_key = env_or("PROXY_API_KEY", "");
        let admin_key = env_or("ADMIN_KEY", "");

        if proxy_api_key.trim().is_empty() {
            return Err("PROXY_API_KEY must be set".into());
        }
        if admin_key.trim().is_empty() {
            return Err("ADMIN_KEY must be set".into());
        }

        let initial_token = env::var("AI8_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let site_url = env_or("SITE_URL", "https://ai8.rcouyi.com")
            .trim_end_matches('/')
            .to_string();

        let api_base_url = env_or(
            "API_BASE_URL",
            "https://api-k7m2q9x4v8n3p6r1t5w0z2b9c4d7f8g1h6j3l0s5u9y2a4e8.dou-yin.top/api",
        )
        .trim_end_matches('/')
        .to_string();

        let app_version = env_or("APP_VERSION", "3.5.2");
        let locale = env_or("LOCALE", "zh-CN");
        let token_file = PathBuf::from(env_or("TOKEN_FILE", "/data/token.json"));

        let session_mode = match env_or("SESSION_MODE", "reuse").to_ascii_lowercase().as_str() {
            "reuse" => SessionMode::Reuse,
            "ephemeral" => SessionMode::Ephemeral,
            other => {
                return Err(format!(
                    "Invalid SESSION_MODE '{other}', expected 'reuse' or 'ephemeral'"
                ))
            }
        };

        let delete_evicted_sessions = parse_bool(&env_or("DELETE_EVICTED_SESSIONS", "true"));
        // Use the exact same bounds as PUT /admin/api/settings; out-of-range env values
        // are clamped so an invalid .env can never create settings that fail validation.
        let max_sessions =
            parse_usize("MAX_SESSIONS", 64)?.clamp(1, MAX_SESSIONS_UPPER);
        let session_ttl = Duration::from_secs(
            parse_u64("SESSION_TTL_SECS", 3600)?.min(SESSION_TTL_UPPER_SECS),
        );
        let model_cache_ttl = Duration::from_secs(
            parse_u64("MODEL_CACHE_TTL_SECS", 300)?
                .clamp(1, MODEL_CACHE_TTL_UPPER_SECS),
        );
        let max_body_mb = parse_usize("MAX_BODY_MB", 50)?.max(1);
        let max_download_mb = parse_usize("MAX_DOWNLOAD_MB", 20)?.max(1);
        let upstream_timeout = Duration::from_secs(parse_u64("UPSTREAM_TIMEOUT_SECS", 180)?.max(5));
        let json_timeout = Duration::from_secs(parse_u64("JSON_TIMEOUT_SECS", 60)?.clamp(10, 180));
        let download_timeout = Duration::from_secs(parse_u64("DOWNLOAD_TIMEOUT_SECS", 30)?.max(3));
        let upstream_proxy = crate::settings::validate_upstream_proxy(&env_or("UPSTREAM_PROXY", ""))
            .map_err(|e| format!("Invalid UPSTREAM_PROXY: {e}"))?;
        let status_check_interval = Duration::from_secs(parse_u64("STATUS_CHECK_INTERVAL_SECS", 1800)?);
        let allow_private_urls = parse_bool(&env_or("ALLOW_PRIVATE_URLS", "false"));
        let auto_discover_upstream = parse_bool(&env_or("AUTO_DISCOVER_UPSTREAM", "true"));
        let default_web_search = parse_bool(&env_or("DEFAULT_WEB_SEARCH", "false"));
        let trust_proxy = parse_bool(&env_or("TRUST_PROXY", "false"));

        // Web control panel credentials & persistence.
        // WEB_PASSWORD is verified (and required when AUTH_FILE does not exist yet) by
        // `WebAuth::load_or_init` during startup so an empty env var is allowed only when
        // a previously persisted password hash is present on disk.
        let web_username = env_or("WEB_USERNAME", "admin");
        let web_password = env::var("WEB_PASSWORD").unwrap_or_default();
        let auth_file = PathBuf::from(env_or("AUTH_FILE", "/data/auth.json"));
        let settings_file = PathBuf::from(env_or("SETTINGS_FILE", "/data/settings.json"));
        let web_session_ttl = Duration::from_secs(parse_u64("WEB_SESSION_TTL_SECS", 86400)?.max(1));

        // Request log persistence. Unlike `env_or`, an explicitly empty REQUEST_LOG_FILE
        // disables persistence instead of falling back to the default path.
        let request_log_file = match env::var("REQUEST_LOG_FILE") {
            Ok(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                }
            }
            Err(_) => Some(PathBuf::from("/data/request_logs.json")),
        };
        let request_log_max_entries =
            parse_usize("REQUEST_LOG_MAX_ENTRIES", DEFAULT_MAX_LOG_ENTRIES)?
                .clamp(1, MAX_LOG_ENTRIES_UPPER);

        Ok(Self {
            listen_addr,
            proxy_api_key,
            admin_key,
            initial_token,
            site_url,
            api_base_url,
            app_version,
            locale,
            token_file,
            session_mode,
            delete_evicted_sessions,
            max_sessions,
            session_ttl,
            model_cache_ttl,
            max_body_bytes: max_body_mb * 1024 * 1024,
            max_download_bytes: max_download_mb * 1024 * 1024,
            upstream_timeout,
            json_timeout,
            download_timeout,
            upstream_proxy,
            status_check_interval,
            allow_private_urls,
            auto_discover_upstream,
            default_web_search,
            trust_proxy,
            web_username,
            web_password,
            auth_file,
            settings_file,
            web_session_ttl,
            request_log_file,
            request_log_max_entries,
        })
    }
}

fn env_or(key: &str, default: &str) -> String {
    env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn parse_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn parse_u64(key: &str, default: u64) -> Result<u64, String> {
    match env::var(key) {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .parse::<u64>()
            .map_err(|e| format!("Invalid {key}: {e}")),
        _ => Ok(default),
    }
}

fn parse_usize(key: &str, default: usize) -> Result<usize, String> {
    match env::var(key) {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("Invalid {key}: {e}")),
        _ => Ok(default),
    }
}
