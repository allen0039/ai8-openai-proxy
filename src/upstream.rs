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
        self.integral.as_ref().and_then(parse_integral_value)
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

/// Parses upstream model credit prices such as `2`, `"1.5"`, `"100积分"`, or `"⚡20"`.
fn parse_integral_value(value: &Value) -> Option<f64> {
    let parsed = match value {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let mut trimmed = s.trim().trim_start_matches('⚡').trim();
            for suffix in ["积分", "点数", "点", "次"] {
                if let Some(stripped) = trimmed.strip_suffix(suffix) {
                    trimmed = stripped.trim();
                    break;
                }
            }
            let lower = trimmed.to_ascii_lowercase();
            for suffix in ["credits", "credit", "pts", "pt"] {
                if lower.ends_with(suffix) {
                    let keep = trimmed.len().saturating_sub(suffix.len());
                    trimmed = trimmed[..keep].trim();
                    break;
                }
            }
            if trimmed.is_empty() {
                return None;
            }
            trimmed.parse::<f64>().ok()
        }
        _ => None,
    };
    parsed.filter(|f| f.is_finite() && *f >= 0.0)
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

#[derive(Clone, Debug, Deserialize)]
struct TmplEnvelope {
    code: i64,
    #[serde(default)]
    data: Option<TmplData>,
    #[serde(default)]
    msg: Option<String>,
    #[serde(default)]
    err: Option<String>,
}

impl TmplEnvelope {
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

#[derive(Clone, Debug, Serialize)]
pub struct ProxyTestResult {
    pub ok: bool,
    pub proxy: String,
    pub latency_ms: u64,
    pub models_count: Option<usize>,
    pub error: Option<String>,
    pub error_code: Option<&'static str>,
}

pub struct UpstreamClient {
    http: RwLock<reqwest::Client>,
    upstream_proxy_display: RwLock<String>,
    token_store: Arc<TokenStore>,
    meta: RwLock<UpstreamMeta>,
    site_url: String,
    model_cache_ttl_secs: AtomicU64,
    upstream_timeout: Duration,
    json_timeout: Duration,
    model_cache: RwLock<Option<ModelCache>>,
}

impl UpstreamClient {
    /// Builds an upstream HTTP client. Ambient proxy env vars are ignored (`.no_proxy()`)
    /// so routing is controlled strictly by `proxy_url`.
    pub fn build_http_client(proxy_url: Option<&str>) -> Result<reqwest::Client, String> {
        let mut builder = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(15))
            .pool_max_idle_per_host(16)
            .user_agent(format!(
                "Mozilla/5.0 (compatible; ai8-openai-proxy/{})",
                env!("CARGO_PKG_VERSION")
            ));

        if let Some(url) = proxy_url.map(str::trim).filter(|s| !s.is_empty()) {
            let proxy =
                reqwest::Proxy::all(url).map_err(|_| "invalid upstream proxy URL".to_string())?;
            builder = builder.proxy(proxy);
        }

        builder
            .build()
            .map_err(|_| "failed to build upstream HTTP client".to_string())
    }

    pub fn new(
        config: &Config,
        token_store: Arc<TokenStore>,
        initial_proxy: &str,
    ) -> Result<Self, String> {
        let trimmed_proxy = initial_proxy.trim();
        let http = Self::build_http_client(if trimmed_proxy.is_empty() {
            None
        } else {
            Some(trimmed_proxy)
        })?;
        let display = crate::settings::redact_proxy_url(trimmed_proxy);

        Ok(Self {
            http: RwLock::new(http),
            upstream_proxy_display: RwLock::new(display),
            token_store,
            meta: RwLock::new(UpstreamMeta {
                api_base_url: config.api_base_url.clone(),
                app_version: config.app_version.clone(),
                locale: config.locale.clone(),
            }),
            site_url: config.site_url.clone(),
            model_cache_ttl_secs: AtomicU64::new(config.model_cache_ttl.as_secs().max(1)),
            upstream_timeout: config.upstream_timeout,
            json_timeout: config.json_timeout,
            model_cache: RwLock::new(None),
        })
    }

    async fn http_client(&self) -> reqwest::Client {
        self.http.read().await.clone()
    }

    /// Atomically swaps the active upstream HTTP client and its redacted display label.
    pub async fn replace_http_client(&self, client: reqwest::Client, redacted_display: String) {
        *self.http.write().await = client;
        *self.upstream_proxy_display.write().await = redacted_display;
    }

    pub async fn proxy_display(&self) -> String {
        self.upstream_proxy_display.read().await.clone()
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
        let client = self.http_client().await;
        let html = match client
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

        let app_js = match client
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
            if let Ok(resp) = client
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
        let client = self.http_client().await;
        let mut req = client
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

    async fn fetch_tmpl_once(&self) -> Result<TmplData, UpstreamError> {
        let (base, headers) = self.require_headers().await?;
        let url = format!("{base}/chat/tmpl");
        let client = self.http_client().await;
        let resp = client
            .get(&url)
            .headers(headers)
            .timeout(self.json_timeout)
            .send()
            .await
            .map_err(|e| UpstreamError::Http {
                status: None,
                detail: e.to_string(),
            })?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| UpstreamError::Http {
            status: None,
            detail: e.to_string(),
        })?;
        if !status.is_success() {
            return Err(UpstreamError::Http {
                status: Some(status.as_u16()),
                detail: truncate(&text, 240),
            });
        }
        // Deserialize directly into TmplEnvelope so large unrelated fields (like `mcp`)
        // never materialize as a `serde_json::Value` DOM.
        let env: TmplEnvelope = serde_json::from_str(&text)
            .map_err(|e| UpstreamError::BadResponse(format!("invalid /chat/tmpl JSON: {e}")))?;
        if env.code == 0 {
            return Ok(env.data.unwrap_or_default());
        }
        let msg = env.error_text();
        if env.code == 2 {
            self.token_store
                .record_check(false, Some("upstream_auth_expired".into()))
                .await;
            return Err(UpstreamError::AuthExpired(msg));
        }
        Err(UpstreamError::Api {
            code: env.code,
            msg,
        })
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

        let data = match self.fetch_tmpl_once().await {
            Ok(d) => d,
            Err(UpstreamError::Http { status: None, .. }) => {
                tokio::time::sleep(Duration::from_millis(300)).await;
                self.fetch_tmpl_once().await?
            }
            Err(err) => return Err(err),
        };

        let mut guard = self.model_cache.write().await;
        *guard = Some(ModelCache {
            fetched_at: Instant::now(),
            data: data.clone(),
        });
        Ok(data)
    }

    /// Tests connectivity to upstream `/chat/tmpl` using the active client (`None`),
    /// direct connection (`Some("")`), or a candidate proxy URL (`Some("...")`).
    pub async fn test_proxy(&self, candidate_proxy: Option<&str>) -> ProxyTestResult {
        let (client, display) = match candidate_proxy {
            None => (self.http_client().await, self.proxy_display().await),
            Some(raw) => {
                let validated = match crate::settings::validate_upstream_proxy(raw) {
                    Ok(v) => v,
                    Err(msg) => {
                        return ProxyTestResult {
                            ok: false,
                            proxy: crate::settings::redact_proxy_url(raw),
                            latency_ms: 0,
                            models_count: None,
                            error: Some(msg),
                            error_code: Some("invalid_proxy"),
                        };
                    }
                };
                let client = match Self::build_http_client(if validated.is_empty() {
                    None
                } else {
                    Some(&validated)
                }) {
                    Ok(c) => c,
                    Err(msg) => {
                        return ProxyTestResult {
                            ok: false,
                            proxy: crate::settings::redact_proxy_url(&validated),
                            latency_ms: 0,
                            models_count: None,
                            error: Some(msg),
                            error_code: Some("invalid_proxy"),
                        };
                    }
                };
                (client, crate::settings::redact_proxy_url(&validated))
            }
        };

        let meta = self.meta.read().await.clone();
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&meta.app_version) {
            headers.insert("X-APP-VERSION", v);
        }
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&meta.locale) {
            headers.insert("X-Locale", v);
        }
        if let Some(tok) = self.token_store.get_token().await {
            if let Ok(v) = reqwest::header::HeaderValue::from_str(&tok) {
                headers.insert(reqwest::header::AUTHORIZATION, v);
            }
        }

        let url = format!("{}/chat/tmpl", meta.api_base_url);
        let started = Instant::now();
        let resp = match client
            .get(&url)
            .headers(headers)
            .timeout(Duration::from_secs(20))
            .send()
            .await
        {
            Ok(r) => r,
            Err(_) => {
                return ProxyTestResult {
                    ok: false,
                    proxy: display,
                    latency_ms: started.elapsed().as_millis() as u64,
                    models_count: None,
                    error: Some("代理或上游连接失败 / 超时".into()),
                    error_code: Some("upstream_http_error"),
                };
            }
        };

        let status = resp.status();
        let text = match resp.text().await {
            Ok(t) => t,
            Err(_) => {
                return ProxyTestResult {
                    ok: false,
                    proxy: display,
                    latency_ms: started.elapsed().as_millis() as u64,
                    models_count: None,
                    error: Some("读取上游响应失败 / 超时".into()),
                    error_code: Some("upstream_http_error"),
                };
            }
        };
        let latency_ms = started.elapsed().as_millis() as u64;

        if !status.is_success() {
            return ProxyTestResult {
                ok: false,
                proxy: display,
                latency_ms,
                models_count: None,
                error: Some(format!("upstream HTTP error (status={})", status.as_u16())),
                error_code: Some("upstream_http_error"),
            };
        }

        let env: TmplEnvelope = match serde_json::from_str(&text) {
            Ok(e) => e,
            Err(_) => {
                return ProxyTestResult {
                    ok: false,
                    proxy: display,
                    latency_ms,
                    models_count: None,
                    error: Some("upstream returned an invalid response".into()),
                    error_code: Some("upstream_bad_response"),
                };
            }
        };

        if env.code == 0 {
            let count = env.data.map(|d| d.models.len()).unwrap_or(0);
            ProxyTestResult {
                ok: true,
                proxy: display,
                latency_ms,
                models_count: Some(count),
                error: None,
                error_code: None,
            }
        } else if env.code == 2 {
            ProxyTestResult {
                ok: false,
                proxy: display,
                latency_ms,
                models_count: None,
                error: Some("upstream authentication expired".into()),
                error_code: Some("upstream_auth_expired"),
            }
        } else {
            ProxyTestResult {
                ok: false,
                proxy: display,
                latency_ms,
                models_count: None,
                error: Some(format!("upstream API error (code={})", env.code)),
                error_code: Some("upstream_api_error"),
            }
        }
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
        let client = self.http_client().await;
        let resp = client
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

        let zh_unit: TmplModel = serde_json::from_value(json!({
            "label": "E", "value": "e", "attr": { "integral": "100积分" }
        }))
        .unwrap();
        assert_eq!(zh_unit.attr.unwrap().integral_as_f64(), Some(100.0));

        let zh_decimal: TmplModel = serde_json::from_value(json!({
            "label": "F", "value": "f", "attr": { "integral": "1.5 积分" }
        }))
        .unwrap();
        assert_eq!(zh_decimal.attr.unwrap().integral_as_f64(), Some(1.5));

        let bolt: TmplModel = serde_json::from_value(json!({
            "label": "G", "value": "g", "attr": { "integral": "⚡20" }
        }))
        .unwrap();
        assert_eq!(bolt.attr.unwrap().integral_as_f64(), Some(20.0));

        let free: TmplModel = serde_json::from_value(json!({
            "label": "H", "value": "h", "attr": { "integral": "free" }
        }))
        .unwrap();
        assert_eq!(free.attr.unwrap().integral_as_f64(), None);
    }

    #[test]
    fn builds_direct_http_and_socks5_clients() {
        assert!(UpstreamClient::build_http_client(None).is_ok());
        assert!(UpstreamClient::build_http_client(Some("http://127.0.0.1:8080")).is_ok());
        assert!(
            UpstreamClient::build_http_client(Some("socks5h://user:pass@127.0.0.1:1080")).is_ok()
        );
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
