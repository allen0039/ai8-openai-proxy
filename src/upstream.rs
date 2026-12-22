use crate::auth::TokenStore;
use crate::config::Config;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

#[derive(Debug)]
pub enum UpstreamError {
    MissingToken,
    AuthExpired(String),
    Api { code: i64, msg: String },
    Http { status: Option<u16>, detail: String },
    BadResponse(String),
}

impl UpstreamError {
    /// Stable public error code safe to return to API clients and write to logs.
    pub fn public_code(&self) -> &'static str {
        match self {
            UpstreamError::MissingToken => "missing_upstream_token",
            UpstreamError::AuthExpired(_) => "upstream_auth_expired",
            UpstreamError::Api { .. } => "upstream_api_error",
            UpstreamError::Http { .. } => "upstream_http_error",
            UpstreamError::BadResponse(_) => "upstream_bad_response",
        }
    }

    /// HTTP status for this error class.
    pub fn public_status(&self) -> u16 {
        match self {
            UpstreamError::MissingToken | UpstreamError::AuthExpired(_) => 401,
            UpstreamError::Api { .. }
            | UpstreamError::Http { .. }
            | UpstreamError::BadResponse(_) => 502,
        }
    }

    /// Public message containing only static text plus an upstream numeric status/code.
    /// Raw upstream response text, URL, headers, tokens, and HTML are never included.
    pub fn public_message(&self) -> String {
        match self {
            UpstreamError::MissingToken => "upstream auth token is not configured".to_string(),
            UpstreamError::AuthExpired(_) => "upstream authentication expired".to_string(),
            UpstreamError::Api { code, .. } => {
                format!("upstream API error (code={code})")
            }
            UpstreamError::Http {
                status: Some(status),
                ..
            } => format!("upstream HTTP error (status={status})"),
            UpstreamError::Http { status: None, .. } => "upstream HTTP error".to_string(),
            UpstreamError::BadResponse(_) => "upstream returned an invalid response".to_string(),
        }
    }
}

impl fmt::Display for UpstreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UpstreamError::MissingToken => {
                write!(f, "upstream auth token is not configured; push it via POST /admin/token")
            }
            UpstreamError::AuthExpired(msg) => {
                write!(f, "upstream auth expired: {}", sanitize_error_text(msg))
            }
            UpstreamError::Api { code, msg } => write!(
                f,
                "upstream error (code={code}): {}",
                sanitize_error_text(msg)
            ),
            UpstreamError::Http { status, detail } => match status {
                Some(status) => write!(
                    f,
                    "upstream HTTP error (status={status}): {}",
                    sanitize_error_text(detail)
                ),
                None => write!(
                    f,
                    "upstream HTTP error: {}",
                    sanitize_error_text(detail)
                ),
            },
            UpstreamError::BadResponse(msg) => {
                write!(f, "upstream bad response: {}", sanitize_error_text(msg))
            }
        }
    }
}

impl std::error::Error for UpstreamError {}

#[derive(Clone, Debug)]
struct UpstreamMeta {
    api_base_url: String,
    app_version: String,
    locale: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ModelCapabilities {
    #[serde(default)]
    pub thinking: bool,
    #[serde(default, rename = "reasoningEfforts")]
    pub reasoning_efforts: Vec<String>,
    #[serde(default, rename = "defaultReasoningEffort")]
    pub default_reasoning_effort: Option<String>,
    #[serde(default, rename = "imageInput")]
    pub image_input: bool,
    #[serde(default, rename = "anyFile")]
    pub any_file: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ModelAttr {
    #[serde(default, rename = "providerKey")]
    pub provider_key: Option<String>,
    #[serde(default)]
    pub capabilities: Option<ModelCapabilities>,
    /// Model credit price (upstream may send a number or a numeric string like "2" or 1.5).
    #[serde(default)]
    pub integral: Option<Value>,
}

impl ModelAttr {
    pub fn integral_as_f64(&self) -> Option<f64> {
        self.integral.as_ref().and_then(json_f64)
    }
}

/// Parses a JSON number or numeric string into a finite `f64`.
pub fn json_f64(value: &Value) -> Option<f64> {
    let parsed = match value {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    parsed.filter(|f| f.is_finite())
}

#[derive(Clone, Debug, Deserialize)]
pub struct TmplModel {
    pub label: String,
    pub value: String,
    #[serde(default)]
    pub attr: Option<ModelAttr>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct TmplProvider {
    #[serde(default, rename = "idKey")]
    pub id_key: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct TmplData {
    #[serde(default)]
    pub models: Vec<TmplModel>,
    #[serde(default)]
    pub providers: Vec<TmplProvider>,
    #[serde(default, rename = "webSearchOpen")]
    pub web_search_open: bool,
    #[serde(default, rename = "defModel")]
    pub def_model: Option<String>,
}

struct ModelCache {
    fetched_at: Instant,
    data: TmplData,
}

#[derive(Clone, Debug, Serialize)]
pub struct UploadFile {
    pub name: String,
    pub data: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CompletionPayload {
    pub text: String,
    #[serde(rename = "sessionId")]
    pub session_id: i64,
    pub files: Vec<UploadFile>,
    pub thinking: bool,
    #[serde(rename = "webSearch")]
    pub web_search: bool,
    #[serde(rename = "nativeTools")]
    pub native_tools: Vec<String>,
    #[serde(rename = "nativeToolOptions")]
    pub native_tool_options: Value,
    #[serde(rename = "reasoningEffort")]
    pub reasoning_effort: String,
    #[serde(rename = "systemPrompt", skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ApiEnvelope {
    pub code: i64,
    #[serde(default)]
    pub data: Option<Value>,
    #[serde(default)]
    pub msg: Option<String>,
    #[serde(default)]
    pub err: Option<String>,
}

impl ApiEnvelope {
    fn error_text(&self) -> String {
        let raw = self
            .err
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| self.msg.as_deref().filter(|s| !s.is_empty()))
            .unwrap_or("unknown error");
        truncate(raw, 240)
    }
}

pub struct UpstreamClient {
    http: reqwest::Client,
    token_store: Arc<TokenStore>,
    meta: RwLock<UpstreamMeta>,
    site_url: String,
    model_cache_ttl_secs: AtomicU64,
    upstream_timeout: Duration,
    json_timeout: Duration,
    model_cache: RwLock<Option<ModelCache>>,
}

impl UpstreamClient {
    pub fn new(config: &Config, token_store: Arc<TokenStore>) -> Result<Self, String> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .pool_max_idle_per_host(16)
            .user_agent(format!(
                "Mozilla/5.0 (compatible; ai8-openai-proxy/{})",
                env!("CARGO_PKG_VERSION")
            ))
            .build()
            .map_err(|e| format!("failed to build reqwest client: {e}"))?;

        Ok(Self {
            http,
            token_store,
            meta: RwLock::new(UpstreamMeta {
                api_base_url: config.api_base_url.clone(),
                app_version: config.app_version.clone(),
                locale: config.locale.clone(),
            }),
            site_url: config.site_url.clone(),
            model_cache_ttl_secs: AtomicU64::new(config.model_cache_ttl.as_secs().max(1)),
            upstream_timeout: config.upstream_timeout,
            json_timeout: Duration::from_secs(30),
            model_cache: RwLock::new(None),
        })
    }

    /// Dynamically updates the `/chat/tmpl` model cache TTL without restarting the process.
    pub fn set_model_cache_ttl(&self, ttl: Duration) {
        self.model_cache_ttl_secs
            .store(ttl.as_secs().max(1), Ordering::Relaxed);
    }

    fn current_model_cache_ttl(&self) -> Duration {
        Duration::from_secs(self.model_cache_ttl_secs.load(Ordering::Relaxed).max(1))
    }

    pub async fn meta_info(&self) -> (String, String) {
        let m = self.meta.read().await;
        (m.api_base_url.clone(), m.app_version.clone())
    }

    /// Best-effort discovery of the latest API base URL from SITE_URL's entry bundle.
    pub async fn discover_upstream(&self) {
        let html = match self
            .http
            .get(format!("{}/", self.site_url))
            .timeout(Duration::from_secs(15))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => match resp.text().await {
                Ok(t) => t,
                Err(e) => {
                    warn!(error = %e, "Upstream discovery: failed reading site HTML");
                    return;
                }
            },
            Ok(resp) => {
                warn!(status = %resp.status(), "Upstream discovery: non-200 from site root");
                return;
            }
            Err(e) => {
                warn!(error = %e, "Upstream discovery: failed fetching site root");
                return;
            }
        };

        let Some(app_js_path) = extract_asset_path(&html, "/assets/app-", ".js") else {
            debug!("Upstream discovery: app bundle path not found in HTML");
            return;
        };

        let app_js = match self
            .http
            .get(format!("{}{}", self.site_url, app_js_path))
            .timeout(Duration::from_secs(15))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => match resp.text().await {
                Ok(t) => t,
                Err(e) => {
                    warn!(error = %e, "Upstream discovery: failed reading app JS");
                    return;
                }
            },
            _ => return,
        };

        if let Some(discovered_api) = extract_api_base_url(&app_js) {
            let mut m = self.meta.write().await;
            if m.api_base_url != discovered_api {
                info!(
                    old = %m.api_base_url,
                    new = %discovered_api,
                    "Updated API base URL from site bundle"
                );
                m.api_base_url = discovered_api;
            }
        }

        if let Some(utils_rel) = extract_asset_path(&app_js, "assets/utils-", ".js") {
            let utils_url = format!("{}/{}", self.site_url, utils_rel);
            if let Ok(resp) = self
                .http
                .get(utils_url)
                .timeout(Duration::from_secs(15))
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(utils_js) = resp.text().await {
                        if let Some(ver) = extract_app_version(&utils_js) {
                            let mut m = self.meta.write().await;
                            if m.app_version != ver {
                                info!(old = %m.app_version, new = %ver, "Updated X-APP-VERSION from site bundle");
                                m.app_version = ver;
                            }
                        }
                    }
                }
            }
        }
    }

    async fn require_headers(&self) -> Result<(String, reqwest::header::HeaderMap), UpstreamError> {
        let token = self
            .token_store
            .get_token()
            .await
            .ok_or(UpstreamError::MissingToken)?;
        let meta = self.meta.read().await.clone();

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::AUTHORIZATION,
            reqwest::header::HeaderValue::from_str(&token)
                .map_err(|e| UpstreamError::BadResponse(format!("invalid token header: {e}")))?,
        );
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&meta.app_version) {
            headers.insert("X-APP-VERSION", v);
        }
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&meta.locale) {
            headers.insert("X-Locale", v);
        }
        Ok((meta.api_base_url, headers))
    }

    async fn send_json(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value, UpstreamError> {
        let (base, headers) = self.require_headers().await?;
        let url = format!("{base}{path}");
        let mut req = self
            .http
            .request(method, &url)
            .headers(headers)
            .timeout(self.json_timeout);
        if let Some(b) = body {
            req = req.json(b);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| UpstreamError::Http { status: None, detail: e.to_string() })?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| UpstreamError::Http { status: None, detail: e.to_string() })?;

        if !status.is_success() {
            return Err(UpstreamError::Http {
                status: Some(status.as_u16()),
                detail: truncate(&text, 240),
            });
        }

        let env: ApiEnvelope = serde_json::from_str(&text)
            .map_err(|e| UpstreamError::BadResponse(format!("invalid JSON ({e}): {}", truncate(&text, 240))))?;

        if env.code == 0 {
            return Ok(env.data.unwrap_or(Value::Null));
        }
        let msg = env.error_text();
        if env.code == 2 {
            self.token_store
                .record_check(false, Some("upstream_auth_expired".into()))
                .await;
            return Err(UpstreamError::AuthExpired(msg));
        }
        Err(UpstreamError::Api { code: env.code, msg })
    }

    pub async fn check_status(&self) -> Result<bool, UpstreamError> {
        let data = self
            .send_json(reqwest::Method::GET, "/user/status", None)
            .await?;
        let ok = match data {
            Value::Bool(b) => b,
            Value::Null => false,
            _ => true,
        };
        if ok {
            self.token_store.record_check(true, None).await;
        } else {
            self.token_store
                .record_check(false, Some("user_status_false".into()))
                .await;
        }
        Ok(ok)
    }

    pub async fn get_balance(&self) -> Result<Value, UpstreamError> {
        self.send_json(reqwest::Method::GET, "/user/frequency/balance", None)
            .await
    }

    pub async fn get_tmpl(&self, force_refresh: bool) -> Result<TmplData, UpstreamError> {
        let ttl = self.current_model_cache_ttl();
        if !force_refresh {
            let guard = self.model_cache.read().await;
            if let Some(cache) = guard.as_ref() {
                if cache.fetched_at.elapsed() < ttl {
                    return Ok(cache.data.clone());
                }
            }
        }

        let raw = self
            .send_json(reqwest::Method::GET, "/chat/tmpl", None)
            .await?;
        let data: TmplData = serde_json::from_value(raw)
            .map_err(|e| UpstreamError::BadResponse(format!("invalid /chat/tmpl payload: {e}")))?;

        let mut guard = self.model_cache.write().await;
        *guard = Some(ModelCache {
            fetched_at: Instant::now(),
            data: data.clone(),
        });
        Ok(data)
    }

    pub async fn cached_model_count(&self) -> usize {
        self.model_cache
            .read()
            .await
            .as_ref()
            .map(|c| c.data.models.len())
            .unwrap_or(0)
    }

    #[allow(dead_code)]
    pub async fn find_model(&self, model_name: &str) -> Option<TmplModel> {
        let tmpl = self.get_tmpl(false).await.ok()?;
        let target = model_name.trim().to_ascii_lowercase();
        tmpl.models
            .iter()
            .find(|m| m.value.eq_ignore_ascii_case(&target) || m.label.eq_ignore_ascii_case(&target))
            .cloned()
    }

    pub async fn create_session(&self, body: &Value) -> Result<Value, UpstreamError> {
        self.send_json(reqwest::Method::POST, "/chat/session", Some(body))
            .await
    }

    #[allow(dead_code)]
    pub async fn update_session(&self, session_id: i64, body: &Value) -> Result<Value, UpstreamError> {
        let path = format!("/chat/session/{session_id}");
        self.send_json(reqwest::Method::PUT, &path, Some(body))
            .await
    }

    pub async fn delete_session(&self, session_id: i64) -> Result<(), UpstreamError> {
        let path = format!("/chat/session/{session_id}");
        let _ = self.send_json(reqwest::Method::DELETE, &path, None).await?;
        Ok(())
    }

    #[allow(dead_code)]
    pub async fn clear_context(&self, session_id: i64) -> Result<(), UpstreamError> {
        let path = format!("/chat/context-clear/{session_id}");
        let _ = self
            .send_json(reqwest::Method::POST, &path, Some(&json!({})))
            .await?;
        Ok(())
    }

    pub async fn open_completion_stream(
        &self,
        payload: &CompletionPayload,
    ) -> Result<reqwest::Response, UpstreamError> {
        let (base, mut headers) = self.require_headers().await?;
        headers.insert(
            reqwest::header::ACCEPT,
            reqwest::header::HeaderValue::from_static("text/event-stream"),
        );

        let url = format!("{base}/chat/completions");
        let resp = self
            .http
            .post(&url)
            .headers(headers)
            .timeout(self.upstream_timeout)
            .json(payload)
            .send()
            .await
            .map_err(|e| UpstreamError::Http { status: None, detail: e.to_string() })?;

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if content_type.starts_with("text/plain") {
            let text = resp
                .text()
                .await
                .map_err(|e| UpstreamError::Http { status: None, detail: e.to_string() })?;
            return Err(UpstreamError::Api {
                code: -1,
                msg: truncate(&text, 500),
            });
        }

        if content_type.starts_with("application/json") {
            let text = resp
                .text()
                .await
                .map_err(|e| UpstreamError::Http { status: None, detail: e.to_string() })?;
            let env: ApiEnvelope = serde_json::from_str(&text)
                .map_err(|e| UpstreamError::BadResponse(format!("invalid JSON error ({e}): {}", truncate(&text, 240))))?;
            let msg = env.error_text();
            if env.code == 2 {
                self.token_store
                    .record_check(false, Some("upstream_auth_expired".into()))
                    .await;
                return Err(UpstreamError::AuthExpired(msg));
            }
            if env.code != 0 {
                return Err(UpstreamError::Api { code: env.code, msg });
            }
            return Err(UpstreamError::BadResponse(
                "upstream returned JSON code=0 instead of SSE stream".into(),
            ));
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(UpstreamError::Http {
                status: Some(status.as_u16()),
                detail: truncate(&text, 240),
            });
        }

        Ok(resp)
    }

    pub async fn invalidate_models(&self) {
        *self.model_cache.write().await = None;
    }
}

fn extract_asset_path(text: &str, prefix: &str, suffix: &str) -> Option<String> {
    let start = text.find(prefix)?;
    let rest = &text[start..];
    let end = rest.find(suffix)? + suffix.len();
    let candidate = &rest[..end];
    if candidate.len() < 120 && !candidate.contains('"') && !candidate.contains('`') {
        Some(candidate.to_string())
    } else {
        None
    }
}

fn extract_api_base_url(js: &str) -> Option<String> {
    let mut search_from = 0;
    while let Some(rel) = js[search_from..].find("https://") {
        let start = search_from + rel;
        let rest = &js[start..];
        let end = rest
            .find(|c: char| c == '`' || c == '"' || c == '\'' || c == ',' || c.is_whitespace())
            .unwrap_or(rest.len());
        let candidate = rest[..end].trim_end_matches('/');
        if candidate.ends_with("/api") && candidate.len() < 200 {
            return Some(candidate.to_string());
        }
        search_from = start + 8;
    }
    None
}

fn extract_app_version(js: &str) -> Option<String> {
    let marker = "static version=";
    let start = js.find(marker)? + marker.len();
    let rest = &js[start..];
    let quote = rest.chars().next()?;
    if quote != '`' && quote != '"' && quote != '\'' {
        return None;
    }
    let inner = &rest[quote.len_utf8()..];
    let end = inner.find(quote)?;
    let ver = inner[..end].trim();
    if !ver.is_empty() && ver.len() < 32 {
        Some(ver.to_string())
    } else {
        None
    }
}

/// Strips HTML tags and control characters, collapses whitespace, and truncates a string
/// before it is returned by `/admin/api/*` or written to logs. Upstream error bodies may
/// contain HTML pages or other unexpected markup and must never be echoed verbatim.
pub fn sanitize_error_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len().min(256));
    let mut in_tag = false;
    let mut last_space = false;
    let mut count = 0usize;
    for ch in input.chars() {
        if in_tag {
            if ch == '>' {
                in_tag = false;
                if !last_space {
                    out.push(' ');
                    last_space = true;
                    count += 1;
                }
            }
            continue;
        }
        if ch == '<' {
            in_tag = true;
            continue;
        }
        if ch.is_control() || ch.is_whitespace() {
            if !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
                count += 1;
            }
            continue;
        }
        out.push(ch);
        last_space = false;
        count += 1;
        if count >= 240 {
            out.push('…');
            break;
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        "(empty error)".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Projects an upstream balance payload using an **exact** field/type allowlist.
///
/// Only known scalar fields from `/user/frequency/balance` are retained, and recursion is
/// limited to known container objects. Unknown keys, arbitrary nested blobs, tokens,
/// cookies, auth/session data, templates, and HTML are dropped entirely.
pub fn sanitize_balance(value: &Value) -> Value {
    let mut out = Map::new();
    collect_balance(value, "", 0, &mut out);
    if out.is_empty() {
        Value::Null
    } else {
        Value::Object(out)
    }
}

const BALANCE_BOOL_KEYS: &[&str] = &["isLogin", "isVip", "active", "vip"];
const BALANCE_NUMBER_KEYS: &[&str] = &[
    "integral",
    "balance",
    "remaining",
    "remain",
    "used",
    "total",
    "quota",
    "credit",
    "points",
    "count",
    "dayLimit",
    "dayUsed",
];
const BALANCE_STRING_KEYS: &[&str] = &[
    "planName",
    "name",
    "expire",
    "expireTime",
    "expireAt",
    "endTime",
    "vipExpire",
    "unit",
    "currency",
    "status",
    "type",
    "level",
];
/// Only these objects may be traversed; anything else is dropped without recursion.
const BALANCE_CONTAINER_KEYS: &[&str] = &[
    "plan",
    "vip",
    "data",
    "user",
    "account",
    "member",
    "frequency",
    "balance",
    "quota",
    "credit",
    "info",
];

fn balance_key_is_safe(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 64
        && !key
            .chars()
            .any(|c| c.is_control() || matches!(c, '<' | '>' | '"' | '\'' | '`' | '\\'))
}

fn balance_container_allowed(key: &str) -> bool {
    BALANCE_CONTAINER_KEYS.contains(&key)
}

fn numeric_balance_string(value: &str) -> Option<Value> {
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed.len() > 32 {
        return None;
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
    {
        return None;
    }
    let parsed = trimmed.parse::<f64>().ok()?;
    if !parsed.is_finite() {
        return None;
    }
    Some(Value::String(trimmed.to_string()))
}

fn clean_balance_string(value: &str) -> Option<Value> {
    if value.chars().any(|c| c.is_control()) {
        return None;
    }
    let cleaned = sanitize_error_text(value);
    if cleaned == "(empty error)" || cleaned.chars().count() > 64 {
        return None;
    }
    Some(Value::String(cleaned))
}

fn collect_balance(value: &Value, path: &str, depth: usize, out: &mut Map<String, Value>) {
    if out.len() >= 64 || depth > 3 {
        return;
    }
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                if !balance_key_is_safe(key) {
                    continue;
                }
                let child_path = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                match child {
                    Value::Object(_) | Value::Array(_) => {
                        // Never recurse into unknown objects; only known containers may
                        // hold further balance fields.
                        if balance_container_allowed(key) {
                            collect_balance(child, &child_path, depth + 1, out);
                        }
                    }
                    Value::Bool(b) => {
                        if BALANCE_BOOL_KEYS.contains(&key.as_str()) {
                            out.insert(child_path, Value::Bool(*b));
                        }
                    }
                    Value::Number(n) => {
                        if BALANCE_NUMBER_KEYS.contains(&key.as_str()) {
                            out.insert(child_path, Value::Number(n.clone()));
                        }
                    }
                    Value::String(s) => {
                        let safe = if BALANCE_NUMBER_KEYS.contains(&key.as_str()) {
                            numeric_balance_string(s)
                        } else if BALANCE_STRING_KEYS.contains(&key.as_str()) {
                            clean_balance_string(s)
                        } else {
                            None
                        };
                        if let Some(safe) = safe {
                            out.insert(child_path, safe);
                        }
                    }
                    Value::Null => {}
                }
            }
        }
        Value::Array(items) => {
            for (idx, child) in items.iter().take(16).enumerate() {
                collect_balance(child, &format!("{path}[{idx}]"), depth + 1, out);
            }
        }
        _ => {}
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    let cleaned = sanitize_error_text(s);
    let mut iter = cleaned.chars();
    let collected: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_asset_and_api_url() {
        let html = r#"<script type="module" crossorigin src="/assets/app-BMlscvOW.js"></script>"#;
        assert_eq!(
            extract_asset_path(html, "/assets/app-", ".js").as_deref(),
            Some("/assets/app-BMlscvOW.js")
        );

        let js = "var i=`https://example-api.dou-yin.top/api,https://backup.example/api`;";
        assert_eq!(
            extract_api_base_url(js).as_deref(),
            Some("https://example-api.dou-yin.top/api")
        );

        let utils = "class X{static version=`3.5.2`;static baseUrls=[];}";
        assert_eq!(extract_app_version(utils).as_deref(), Some("3.5.2"));
    }

    #[test]
    fn parses_integral_from_number_and_string() {
        let numeric: TmplModel = serde_json::from_value(json!({
            "label": "A", "value": "a", "attr": { "integral": 2 }
        }))
        .unwrap();
        assert_eq!(numeric.attr.unwrap().integral_as_f64(), Some(2.0));

        let stringy: TmplModel = serde_json::from_value(json!({
            "label": "B", "value": "b", "attr": { "integral": "1.5" }
        }))
        .unwrap();
        assert_eq!(stringy.attr.unwrap().integral_as_f64(), Some(1.5));

        let missing: TmplModel = serde_json::from_value(json!({
            "label": "C", "value": "c", "attr": {}
        }))
        .unwrap();
        assert_eq!(missing.attr.unwrap().integral_as_f64(), None);

        let bad: TmplModel = serde_json::from_value(json!({
            "label": "D", "value": "d", "attr": { "integral": "not-a-number" }
        }))
        .unwrap();
        assert_eq!(bad.attr.unwrap().integral_as_f64(), None);
    }

    #[test]
    fn balances_and_errors_are_sanitized() {
        let raw = json!({
            "isLogin": true,
            "integral": 12.5,
            "balance": "9",
            "dayLimit": "999999999999999999999999999999999999999999",
            "plan": {
                "name": "<b>VIP</b>",
                "planName": "Pro",
                "expireAt": "2026-01-01",
                "internalToken": "secret"
            },
            "token": "super-secret",
            "cookie": "sid=1",
            "html": "<script>alert(1)</script>",
            "leak": "super-secret",
            "random": { "deep": "value", "balance": 1 },
            "history": [1, 2, 3]
        });
        let cleaned = sanitize_balance(&raw);
        assert_eq!(cleaned["isLogin"], json!(true));
        assert_eq!(cleaned["integral"], json!(12.5));
        assert_eq!(cleaned["balance"], json!("9"));
        assert_eq!(cleaned["plan.name"], json!("VIP"));
        assert_eq!(cleaned["plan.planName"], json!("Pro"));
        assert_eq!(cleaned["plan.expireAt"], json!("2026-01-01"));
        assert!(cleaned.get("token").is_none());
        assert!(cleaned.get("cookie").is_none());
        assert!(cleaned.get("html").is_none());
        assert!(cleaned.get("leak").is_none());
        assert!(cleaned.get("random").is_none());
        assert!(cleaned.get("random.deep").is_none());
        assert!(cleaned.get("history").is_none());
        assert!(cleaned.get("plan.internalToken").is_none());
        assert!(cleaned.get("dayLimit").is_none(), "over-long numeric strings are dropped");
        assert!(cleaned.to_string().find("super-secret").is_none());

        let err = sanitize_error_text("<html><body>Bad &amp; <b>gone</b>\u{0007}</body></html>");
        assert!(!err.contains('<'));
        assert!(!err.contains('\u{0007}'));
        assert!(err.contains("Bad"));
        assert!(sanitize_error_text("<html></html>").contains("empty"));
    }
}
