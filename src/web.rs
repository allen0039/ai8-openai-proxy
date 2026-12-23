use crate::auth::{safe_last_error, TokenSnapshot};
use crate::handlers::{handle_chat_completion, spawn_delete_sessions, AppState};
use crate::openai::ChatCompletionRequest;
use crate::request_log::LogFilter;
use crate::session::RemoveOutcome;
use crate::settings::{
    parse_proxy_parts, redact_proxy_url, resolve_proxy_input, validate_upstream_proxy,
    ApiKeyIdentity, ProxyConfigInput, RuntimeSettings, SettingsError,
};
use crate::upstream::{
    sanitize_balance, sanitize_error_text, ProxyTestResult, UpstreamClient, UpstreamError,
};
use crate::web_auth::{
    build_clear_cookie, build_session_cookie, client_ip, is_secure_request, session_cookie,
    PasswordChangeError,
};
use axum::extract::rejection::JsonRejection;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

/// Single-file embedded control panel (no external assets, no CDN, no build step).
const ADMIN_HTML: &str = include_str!("web/admin.html");

/// Admin routes. DTOs and handlers stay private to this module; `main` only mounts this
/// router, which avoids `private_interfaces` visibility warnings entirely.
pub fn admin_router(state: Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route("/admin", get(admin_page))
        .route(
            "/admin/api/login",
            post(api_login).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/admin/api/logout", post(api_logout))
        .route("/admin/api/me", get(api_me))
        .route(
            "/admin/api/password",
            post(api_password).layer(DefaultBodyLimit::max(4096)),
        )
        .route("/admin/api/overview", get(api_overview))
        .route("/admin/api/token", post(api_update_token))
        .route("/admin/api/token/check", post(api_token_check))
        .route("/admin/api/models", get(api_models))
        .route(
            "/admin/api/sessions",
            get(api_sessions).delete(api_clear_sessions),
        )
        .route("/admin/api/sessions/{id}", delete(api_delete_session))
        .route("/admin/api/test-chat", post(api_test_chat))
        .route(
            "/admin/api/keys",
            get(api_list_keys).post(api_create_key),
        )
        .route(
            "/admin/api/keys/{id}",
            patch(api_update_key).delete(api_delete_key),
        )
        .route(
            "/admin/api/settings",
            get(api_get_settings).put(api_update_settings),
        )
        .route("/admin/api/proxy/test", post(api_test_proxy))
        .route(
            "/admin/api/logs",
            get(api_logs).delete(api_clear_logs),
        )
        .layer(axum::middleware::from_fn_with_state(state, csrf_guard))
}

/// Defence-in-depth CSRF protection for mutating admin API calls. When a browser sends
/// an `Origin` header, it must be readable, well-formed, and exactly same-origin with the
/// request `Host` (or the first valid `X-Forwarded-Host` when `TRUST_PROXY=true`). An
/// unreadable, duplicated, or malformed `Origin` is rejected rather than treated as absent.
async fn csrf_guard(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let method = req.method();
    let is_mutation = method == &Method::POST
        || method == &Method::PUT
        || method == &Method::PATCH
        || method == &Method::DELETE;
    if is_mutation {
        match origin_header_value(req.headers()) {
            Err(()) => {
                return err_json(
                    StatusCode::FORBIDDEN,
                    "跨站请求被拒绝（Origin 头不可读）",
                );
            }
            Ok(Some(origin)) => {
                if !origin_matches_host(origin, req.headers(), state.config.trust_proxy) {
                    return err_json(
                        StatusCode::FORBIDDEN,
                        "跨站请求被拒绝（Origin 与 Host 不匹配）",
                    );
                }
            }
            Ok(None) => {}
        }
    }
    next.run(req).await
}

/// Returns the single `Origin` header value, `Ok(None)` when absent, or `Err(())` when the
/// header is duplicated or is not valid UTF-8/header text.
fn origin_header_value(headers: &HeaderMap) -> Result<Option<&str>, ()> {
    let mut values = headers.get_all(header::ORIGIN).into_iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(());
    }
    first.to_str().map(Some).map_err(|_| ())
}

fn normalize_host(host: &str) -> String {
    host.trim()
        .trim_matches(['[', ']'])
        .to_ascii_lowercase()
}

/// Parses an HTTP `Host`/`X-Forwarded-Host` authority. `None` means malformed; a bare host
/// yields `Some((host, None))`; an empty or non-numeric port is treated as malformed.
fn split_authority(raw: &str) -> Option<(String, Option<u16>)> {
    let raw = raw.trim();
    if raw.is_empty()
        || raw
            .bytes()
            .any(|b| b.is_ascii_whitespace() || matches!(b, b'/' | b'\\' | b'?' | b'#' | b'@'))
    {
        return None;
    }
    if let Some(rest) = raw.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        if host.is_empty() {
            return None;
        }
        let after = &rest[end + 1..];
        if after.is_empty() {
            return Some((host.to_string(), None));
        }
        let port = after.strip_prefix(':')?;
        if port.is_empty() {
            return None;
        }
        return port
            .parse::<u16>()
            .ok()
            .map(|p| (host.to_string(), Some(p)));
    }
    if raw.matches(':').count() > 1 {
        // Unbracketed IPv6 is ambiguous in an authority.
        return None;
    }
    match raw.rsplit_once(':') {
        Some((host, port)) => {
            if host.is_empty() || port.is_empty() {
                return None;
            }
            port.parse::<u16>()
                .ok()
                .map(|p| (host.to_string(), Some(p)))
        }
        None => Some((raw.to_string(), None)),
    }
}

fn first_forwarded_value<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let value = headers.get(name)?.to_str().ok()?;
    value.split(',').next().map(str::trim).filter(|v| !v.is_empty())
}

fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

fn origin_matches_host(origin: &str, headers: &HeaderMap, trust_proxy: bool) -> bool {
    let origin = origin.trim();
    if origin.is_empty() || origin.eq_ignore_ascii_case("null") {
        return false;
    }
    let Ok(url) = reqwest::Url::parse(origin) else {
        return false;
    };
    let Some(origin_default_port) = default_port_for_scheme(url.scheme()) else {
        return false;
    };
    if !url.username().is_empty()
        || url.password().is_some()
        || !matches!(url.path(), "" | "/")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return false;
    }
    let Some(origin_host) = url.host_str() else {
        return false;
    };
    let origin_port = url.port().unwrap_or(origin_default_port);

    // Prefer the first valid X-Forwarded-Host entry when the proxy is trusted; otherwise
    // the physical Host header is authoritative.
    let mut expected: Option<(String, Option<u16>)> = None;
    if trust_proxy {
        if let Some(xfh) = headers.get("x-forwarded-host").and_then(|v| v.to_str().ok()) {
            for part in xfh.split(',') {
                if let Some(parsed) = split_authority(part) {
                    expected = Some(parsed);
                    break;
                }
            }
        }
    }
    if expected.is_none() {
        expected = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .and_then(split_authority);
    }
    let Some((expected_host, expected_port)) = expected else {
        return false;
    };
    if normalize_host(origin_host) != normalize_host(&expected_host) {
        return false;
    }

    // The Rust listener is plain HTTP (TLS, if any, terminates in a trusted proxy).
    // Without a trusted X-Forwarded-Proto the expected scheme is therefore strictly
    // `http`: never accept an https Origin against a direct HTTP server.
    let expected_scheme = if trust_proxy {
        match first_forwarded_value(headers, "x-forwarded-proto") {
            Some(raw) => {
                let scheme = raw.to_ascii_lowercase();
                if default_port_for_scheme(&scheme).is_none() {
                    return false;
                }
                scheme
            }
            None => "http".to_string(),
        }
    } else {
        "http".to_string()
    };
    if url.scheme() != expected_scheme {
        return false;
    }
    let expected_default_port =
        default_port_for_scheme(&expected_scheme).unwrap_or(origin_default_port);

    if let Some(expected_port) = expected_port {
        if origin_port != expected_port {
            return false;
        }
    } else if url.port().is_some() && origin_port != expected_default_port {
        // The Host header omitted its port, so an explicitly non-default Origin port
        // cannot be proven same-origin.
        return false;
    }
    true
}

fn json_response(status: StatusCode, body: Value) -> Response {
    let mut resp = (status, Json(body)).into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

fn ok_json(body: Value) -> Response {
    json_response(StatusCode::OK, body)
}

fn err_json(status: StatusCode, message: impl AsRef<str>) -> Response {
    json_response(
        status,
        json!({ "ok": false, "error": message.as_ref() }),
    )
}

fn parse_json_body<T>(payload: Result<Json<T>, JsonRejection>) -> Result<T, Response> {
    // Never echo decoder/serde messages: on a field type mismatch they can include
    // request-supplied bytes such as a submitted proxy password.
    payload
        .map(|Json(v)| v)
        .map_err(|_| err_json(StatusCode::BAD_REQUEST, "请求体 JSON 格式或字段类型无效"))
}

fn append_cookie(resp: &mut Response, cookie: &str) {
    if let Ok(v) = HeaderValue::from_str(cookie) {
        resp.headers_mut().append(header::SET_COOKIE, v);
    }
}

fn redacted_token_snapshot(snap: &TokenSnapshot) -> Value {
    json!({
        "configured": snap.token.is_some(),
        "updated_at": snap.updated_at,
        "last_check_ok": snap.last_check_ok,
        "last_check_at": snap.last_check_at,
        "last_error": safe_last_error(snap.last_error.as_deref()),
    })
}

fn rate_limited(retry_after: u64) -> Response {
    let mut resp = json_response(
        StatusCode::TOO_MANY_REQUESTS,
        json!({
            "ok": false,
            "error": format!("登录失败次数过多，请在 {retry_after} 秒后重试"),
            "retry_after": retry_after,
        }),
    );
    if let Ok(v) = HeaderValue::from_str(&retry_after.to_string()) {
        resp.headers_mut().insert(header::RETRY_AFTER, v);
    }
    resp
}

/// Typed public error for upstream failures: static message + stable code, never raw
/// upstream response text.
fn upstream_api_error_response(err: &UpstreamError) -> Response {
    let status =
        StatusCode::from_u16(err.public_status()).unwrap_or(StatusCode::BAD_GATEWAY);
    json_response(
        status,
        json!({
            "ok": false,
            "error": err.public_message(),
            "code": err.public_code(),
        }),
    )
}

fn settings_error_response(err: SettingsError) -> Response {
    match err {
        SettingsError::Invalid(msg) => err_json(StatusCode::BAD_REQUEST, msg),
        SettingsError::Conflict(msg) => err_json(StatusCode::CONFLICT, msg),
        SettingsError::NotFound => err_json(StatusCode::NOT_FOUND, "未找到对应项"),
        SettingsError::Io(msg) => {
            err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("保存配置失败: {msg}"))
        }
    }
}

/// Validates the `ai8_session` cookie and returns `(username, session_token)`.
async fn require_session(state: &AppState, headers: &HeaderMap) -> Result<(String, String), Response> {
    let Some(token) = session_cookie(headers) else {
        return Err(err_json(StatusCode::UNAUTHORIZED, "未登录或会话已过期"));
    };
    match state.web_auth.validate_session(&token).await {
        Some(username) => Ok((username, token)),
        None => Err(err_json(StatusCode::UNAUTHORIZED, "未登录或会话已过期")),
    }
}

async fn safe_balance(state: &AppState) -> Option<Value> {
    if state.token_store.snapshot().await.token.is_none() {
        return None;
    }
    match tokio::time::timeout(Duration::from_secs(8), state.upstream.get_balance()).await {
        Ok(Ok(v)) => Some(sanitize_balance(&v)),
        _ => None,
    }
}

/// `GET /admin` — serves the embedded single-file control panel.
async fn admin_page() -> Response {
    let mut resp = ADMIN_HTML.into_response();
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    headers.insert("x-frame-options", HeaderValue::from_static("DENY"));
    headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    headers.insert(
        "content-security-policy",
        HeaderValue::from_static(
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; \
             script-src 'self' 'unsafe-inline'; connect-src 'self'; base-uri 'none'; \
             form-action 'self'; frame-ancestors 'none'",
        ),
    );
    resp
}

// ---------------------------------------------------------------------------
// Web login / session endpoints
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct LoginRequest {
    #[serde(default)]
    username: String,
    #[serde(default)]
    password: String,
}

async fn api_login(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    payload: Result<Json<LoginRequest>, JsonRejection>,
) -> Response {
    let req = match parse_json_body(payload) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    // Only trust forwarding headers when explicitly configured; otherwise use the peer IP.
    let ip = client_ip(&headers, Some(addr.ip()), state.config.trust_proxy);
    // Non-blocking admission control: reject immediately when all PBKDF2 slots are busy
    // rather than queueing parsed bodies behind long hashes. The permit is moved into the
    // blocking hash closure, so a client disconnect cannot release it early.
    let Some(permit) = state.web_auth.try_acquire_verification_permit() else {
        return rate_limited(1);
    };
    // Reserve the attempt atomically *before* awaiting PBKDF2 so concurrent requests cannot
    // exceed the failure budget or bypass it with simultaneous verifications.
    if let Err(retry_after) = state.web_auth.begin_login_attempt(&ip).await {
        drop(permit);
        return rate_limited(retry_after);
    }
    let verified_generation = state
        .web_auth
        .verify_login_with_permit(req.username.trim(), &req.password, permit)
        .await;

    let Some(generation) = verified_generation else {
        // The reserved attempt remains counted as a failure.
        return err_json(StatusCode::UNAUTHORIZED, "用户名或密码错误");
    };
    // Re-check the credential generation after PBKDF2: a password change that happened
    // while the hash was being computed must prevent this stale login from minting a session.
    let Some((username, token)) = state.web_auth.create_session_for_login(generation).await else {
        return err_json(StatusCode::UNAUTHORIZED, "登录状态已变化，请重新登录");
    };
    state.web_auth.clear_login_failures(&ip).await;
    let secure = is_secure_request(&headers);
    let cookie = build_session_cookie(&token, state.web_auth.session_ttl_secs(), secure);

    let mut resp = ok_json(json!({ "ok": true, "username": username }));
    append_cookie(&mut resp, &cookie);
    resp
}

async fn api_logout(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let (_, token) = match require_session(&state, &headers).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    state.web_auth.revoke_session(&token).await;
    let secure = is_secure_request(&headers);
    let mut resp = ok_json(json!({ "ok": true }));
    append_cookie(&mut resp, &build_clear_cookie(secure));
    resp
}

async fn api_me(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    match require_session(&state, &headers).await {
        Ok((username, _)) => ok_json(json!({ "authenticated": true, "username": username })),
        Err(resp) => resp,
    }
}

#[derive(Deserialize)]
struct PasswordRequest {
    #[serde(default)]
    old_password: String,
    #[serde(default)]
    new_username: Option<String>,
    #[serde(default)]
    new_password: Option<String>,
}

async fn api_password(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<PasswordRequest>, JsonRejection>,
) -> Response {
    let (_, current_token) = match require_session(&state, &headers).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let req = match parse_json_body(payload) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    // `change_credentials` validates the optional new username/password, verifies the old
    // password against a snapshot, and then, under the password transition lock, re-checks
    // the generation and that this session is still valid before persisting, rotating
    // sessions, and issuing the refreshed cookie.
    let changed = match state
        .web_auth
        .change_credentials(
            &req.old_password,
            req.new_username.as_deref(),
            req.new_password.as_deref(),
            &current_token,
        )
        .await
    {
        Ok(v) => v,
        Err(PasswordChangeError::InvalidPassword) => {
            return err_json(StatusCode::BAD_REQUEST, "当前密码不正确");
        }
        Err(PasswordChangeError::InvalidInput(msg)) => {
            return err_json(StatusCode::BAD_REQUEST, msg);
        }
        Err(PasswordChangeError::AuthChanged) => {
            return err_json(StatusCode::CONFLICT, "登录状态已变化，请重新登录");
        }
        Err(PasswordChangeError::Internal(msg)) => {
            return err_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("保存账户信息失败: {}", sanitize_error_text(&msg)),
            );
        }
    };

    let secure = is_secure_request(&headers);
    let mut resp = ok_json(json!({ "ok": true, "username": changed.username }));
    append_cookie(
        &mut resp,
        &build_session_cookie(&changed.token, state.web_auth.session_ttl_secs(), secure),
    );
    resp
}

// ---------------------------------------------------------------------------
// Overview / token / models
// ---------------------------------------------------------------------------

async fn api_overview(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let (username, _) = match require_session(&state, &headers).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let snap = state.token_store.snapshot().await;
    let api_base_url = state.upstream.meta_info().await.0;
    let app_version = state.upstream.meta_info().await.1;
    let upstream_proxy = state.upstream.proxy_display().await;
    let (sessions_total, sessions_in_use) = state.pool.stats().await;
    let cached_models = state.upstream.cached_model_count().await;
    let settings = state.settings.snapshot().await;
    let summary = state.request_log.summary_all();
    let balance = safe_balance(&state).await;

    ok_json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "web_username": username,
        "token": redacted_token_snapshot(&snap),
        "balance": balance,
        "api_base_url": api_base_url,
        "app_version": app_version,
        "upstream_proxy": upstream_proxy,
        "session_mode": settings.session_mode.as_str(),
        "sessions_total": sessions_total,
        "sessions_in_use": sessions_in_use,
        "cached_models": cached_models,
        "request_summary": summary,
        "tampermonkey_sync_path": "/admin/token",
    }))
}

#[derive(Deserialize)]
struct TokenPayload {
    #[serde(default)]
    token: String,
}

async fn api_update_token(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<TokenPayload>, JsonRejection>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let req = match parse_json_body(payload) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let changed = match state.token_store.set_token(req.token).await {
        Ok(c) => c,
        Err(msg) => {
            return err_json(StatusCode::BAD_REQUEST, sanitize_error_text(&msg))
        }
    };
    if changed {
        state.upstream.invalidate_models().await;
        tracing::info!("Upstream auth token updated via Web control panel");
    }

    let (valid, error, error_code) = match state.upstream.check_status().await {
        Ok(ok) => (ok, None, None),
        Err(e) => (false, Some(e.public_message()), Some(e.public_code())),
    };
    let snap = state.token_store.snapshot().await;

    ok_json(json!({
        "ok": true,
        "changed": changed,
        "valid": valid,
        "error": error,
        "error_code": error_code,
        "token": redacted_token_snapshot(&snap),
    }))
}

async fn api_token_check(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }

    let (valid, error, error_code) = match state.upstream.check_status().await {
        Ok(ok) => (ok, None, None),
        Err(e) => (false, Some(e.public_message()), Some(e.public_code())),
    };
    let balance = safe_balance(&state).await;
    let snap = state.token_store.snapshot().await;

    ok_json(json!({
        "ok": true,
        "valid": valid,
        "error": error,
        "error_code": error_code,
        "balance": balance,
        "token": redacted_token_snapshot(&snap),
    }))
}

#[derive(Deserialize)]
struct ModelsQuery {
    #[serde(default)]
    refresh: Option<String>,
}

async fn api_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<ModelsQuery>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }

    let refresh = query
        .refresh
        .as_deref()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
        .unwrap_or(false);

    let tmpl = match state.upstream.get_tmpl(refresh).await {
        Ok(t) => t,
        Err(e) => {
            return upstream_api_error_response(&e);
        }
    };

    let mut provider_names: HashMap<String, String> = HashMap::new();
    for provider in &tmpl.providers {
        if let (Some(id), Some(name)) = (provider.id_key.as_deref(), provider.name.as_deref()) {
            provider_names.insert(id.to_string(), name.to_string());
        }
    }

    let models: Vec<Value> = tmpl
        .models
        .iter()
        .map(|m| {
            let attr = m.attr.as_ref();
            let caps = attr.and_then(|a| a.capabilities.as_ref());
            let provider_key = attr
                .and_then(|a| a.provider_key.clone())
                .unwrap_or_default();
            let provider = provider_names
                .get(&provider_key)
                .cloned()
                .unwrap_or_else(|| {
                    if provider_key.is_empty() {
                        "ai8".to_string()
                    } else {
                        provider_key.clone()
                    }
                });
            json!({
                "id": m.value,
                "label": m.label,
                "provider": provider,
                "provider_key": provider_key,
                "integral": attr.and_then(|a| a.integral_as_f64()),
                "image_input": caps.map(|c| c.image_input).unwrap_or(false),
                "any_file": caps.map(|c| c.any_file).unwrap_or(false),
                "thinking": caps.map(|c| c.thinking).unwrap_or(false),
                "reasoning_efforts": caps.map(|c| c.reasoning_efforts.clone()).unwrap_or_default(),
                "default_reasoning_effort": caps.and_then(|c| c.default_reasoning_effort.clone()),
            })
        })
        .collect();
    let count = models.len();

    ok_json(json!({
        "count": count,
        "models": models,
        "web_search_open": tmpl.web_search_open,
        "default_model": tmpl.def_model,
        "refreshed": refresh,
    }))
}

// ---------------------------------------------------------------------------
// Named API keys
// ---------------------------------------------------------------------------

async fn api_list_keys(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let keys = state.settings.list_keys().await;
    let default_key = state.settings.default_key_info().await;
    ok_json(json!({ "keys": keys, "default_key": default_key }))
}

#[derive(Deserialize)]
struct CreateKeyRequest {
    #[serde(default)]
    name: String,
    #[serde(default)]
    key: Option<String>,
}

async fn api_create_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<CreateKeyRequest>, JsonRejection>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let req = match parse_json_body(payload) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state
        .settings
        .create_key(&req.name, req.key.as_deref())
        .await
    {
        Ok(entry) => ok_json(json!({ "ok": true, "key": entry })),
        Err(err) => settings_error_response(err),
    }
}

#[derive(Deserialize)]
struct PatchKeyRequest {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
}

async fn api_update_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    payload: Result<Json<PatchKeyRequest>, JsonRejection>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let req = match parse_json_body(payload) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match state
        .settings
        .update_key(&id, req.name.as_deref(), req.enabled)
        .await
    {
        Ok(entry) => ok_json(json!({ "ok": true, "key": entry })),
        Err(err) => settings_error_response(err),
    }
}

async fn api_delete_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    match state.settings.delete_key(&id).await {
        Ok(removed) => ok_json(json!({ "ok": true, "id": removed.id })),
        Err(err) => settings_error_response(err),
    }
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

async fn api_sessions(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let sessions = state.pool.list().await;
    let count = sessions.len();
    ok_json(json!({ "sessions": sessions, "count": count }))
}

async fn api_delete_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let Ok(session_id) = id.trim().parse::<i64>() else {
        return err_json(StatusCode::BAD_REQUEST, "无效的会话 ID");
    };
    match state.pool.remove_idle(session_id).await {
        RemoveOutcome::NotFound => err_json(StatusCode::NOT_FOUND, "会话不存在或已被移除"),
        RemoveOutcome::InUse => err_json(StatusCode::CONFLICT, "会话正在使用中，无法删除"),
        RemoveOutcome::Removed => {
            // Explicit admin deletion always attempts upstream cleanup.
            let (upstream_deleted, upstream_error) = match state.upstream.delete_session(session_id).await
            {
                Ok(()) => (true, None),
                Err(e) => (false, Some(format!("{} ({})", e.public_message(), e.public_code()))),
            };
            ok_json(json!({
                "ok": true,
                "session_id": session_id,
                "upstream_deleted": upstream_deleted,
                "upstream_error": upstream_error,
            }))
        }
    }
}

async fn api_clear_sessions(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let ids = state.pool.clear_idle().await;
    let cleared = ids.len();
    let futures = ids.into_iter().map(|id| {
        let upstream = Arc::clone(&state.upstream);
        async move {
            let result = upstream.delete_session(id).await;
            (id, result)
        }
    });
    let results = futures_util::future::join_all(futures).await;
    let mut deleted_upstream = 0usize;
    let mut errors: Vec<Value> = Vec::new();
    for (id, result) in results {
        match result {
            Ok(()) => deleted_upstream += 1,
            Err(e) => errors.push(json!({
                "session_id": id,
                "error": e.public_message(),
                "code": e.public_code(),
            })),
        }
    }
    ok_json(json!({
        "ok": true,
        "cleared": cleared,
        "deleted_upstream": deleted_upstream,
        "errors": errors,
    }))
}

// ---------------------------------------------------------------------------
// Online test chat (cookie auth, key_name = "web-test")
// ---------------------------------------------------------------------------

async fn api_test_chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let req = match parse_json_body(payload) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    // The handler namespaces every session with the immutable `web-test` identity, so the
    // playground never shares an upstream session with an API key or another admin.
    let identity = ApiKeyIdentity {
        id: "web-test".to_string(),
        name: "web-test".to_string(),
    };
    handle_chat_completion(state, headers, req, identity, true).await
}

// ---------------------------------------------------------------------------
// Runtime settings
// ---------------------------------------------------------------------------

fn redacted_settings_json(s: &RuntimeSettings) -> Value {
    json!({
        "session_mode": s.session_mode,
        "max_sessions": s.max_sessions,
        "session_ttl_secs": s.session_ttl_secs,
        "delete_evicted_sessions": s.delete_evicted_sessions,
        "default_web_search": s.default_web_search,
        "model_cache_ttl_secs": s.model_cache_ttl_secs,
        "upstream_proxy_configured": !s.upstream_proxy.is_empty(),
        "upstream_proxy_display": redact_proxy_url(&s.upstream_proxy),
        // Structured view for the settings form. Contains no raw password.
        "upstream_proxy_parts": parse_proxy_parts(&s.upstream_proxy),
    })
}

async fn api_get_settings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let settings = state.settings.snapshot().await;
    ok_json(json!({ "settings": redacted_settings_json(&settings) }))
}

#[derive(Deserialize)]
struct SettingsPayload {
    session_mode: crate::config::SessionMode,
    max_sessions: usize,
    session_ttl_secs: u64,
    delete_evicted_sessions: bool,
    default_web_search: bool,
    model_cache_ttl_secs: u64,
    /// `None` keeps existing proxy; `Some("")` clears to direct; `Some(url)` sets new proxy.
    #[serde(default)]
    upstream_proxy: Option<String>,
    /// Structured proxy input from the panel; takes precedence over `upstream_proxy`.
    #[serde(default)]
    upstream_proxy_config: Option<ProxyConfigInput>,
}

async fn api_update_settings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<SettingsPayload>, JsonRejection>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let req = match parse_json_body(payload) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    // Serialize validate -> client build -> persist -> live SessionPool/UpstreamClient updates
    // so concurrent settings PUTs never apply live limits or proxy clients out of order.
    let _apply_guard = state.settings_apply_lock.lock().await;
    let current = state.settings.snapshot().await;
    let validated_proxy = match (req.upstream_proxy_config, req.upstream_proxy) {
        (Some(config), _) => match resolve_proxy_input(&current.upstream_proxy, &config) {
            Ok(p) => p,
            Err(msg) => return err_json(StatusCode::BAD_REQUEST, msg),
        },
        (None, Some(raw)) => match validate_upstream_proxy(&raw) {
            Ok(p) => p,
            Err(msg) => return err_json(StatusCode::BAD_REQUEST, msg),
        },
        (None, None) => current.upstream_proxy.clone(),
    };
    let new_http_client = match UpstreamClient::build_http_client(if validated_proxy.is_empty() {
        None
    } else {
        Some(&validated_proxy)
    }) {
        Ok(c) => c,
        Err(msg) => return err_json(StatusCode::BAD_REQUEST, msg),
    };

    let new_settings = RuntimeSettings {
        session_mode: req.session_mode,
        max_sessions: req.max_sessions,
        session_ttl_secs: req.session_ttl_secs,
        delete_evicted_sessions: req.delete_evicted_sessions,
        default_web_search: req.default_web_search,
        model_cache_ttl_secs: req.model_cache_ttl_secs,
        upstream_proxy: validated_proxy,
    };

    match state.settings.update(new_settings).await {
        Ok(updated) => {
            let evicted = state
                .pool
                .update_limits(
                    updated.max_sessions,
                    Duration::from_secs(updated.session_ttl_secs),
                )
                .await;
            if !evicted.is_empty() && updated.delete_evicted_sessions {
                spawn_delete_sessions(Arc::clone(&state.upstream), evicted);
            }
            state
                .upstream
                .set_model_cache_ttl(Duration::from_secs(updated.model_cache_ttl_secs));
            state
                .upstream
                .replace_http_client(new_http_client, redact_proxy_url(&updated.upstream_proxy))
                .await;
            ok_json(json!({ "ok": true, "settings": redacted_settings_json(&updated) }))
        }
        Err(err) => settings_error_response(err),
    }
}

#[derive(Default, Deserialize)]
struct ProxyTestPayload {
    #[serde(default)]
    upstream_proxy: Option<String>,
    /// Structured proxy input from the panel; takes precedence over `upstream_proxy`.
    #[serde(default)]
    upstream_proxy_config: Option<ProxyConfigInput>,
}

async fn api_test_proxy(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let req: ProxyTestPayload = if body.is_empty() {
        ProxyTestPayload::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(_) => {
                // Static message only: serde's error text can echo submitted values.
                return err_json(
                    StatusCode::BAD_REQUEST,
                    "请求体 JSON 格式或字段类型无效",
                );
            }
        }
    };

    let result = match req.upstream_proxy_config.as_ref() {
        Some(config) => {
            let current = state.settings.snapshot().await;
            match resolve_proxy_input(&current.upstream_proxy, config) {
                Ok(resolved) => state.upstream.test_proxy(Some(&resolved)).await,
                Err(msg) => ProxyTestResult {
                    ok: false,
                    proxy: String::new(),
                    latency_ms: 0,
                    models_count: None,
                    error: Some(msg),
                    error_code: Some("invalid_proxy"),
                },
            }
        }
        None => state.upstream.test_proxy(req.upstream_proxy.as_deref()).await,
    };
    ok_json(json!(result))
}

// ---------------------------------------------------------------------------
// Request logs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct LogsQuery {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    key_name: Option<String>,
    #[serde(default)]
    status: Option<String>,
}

async fn api_logs(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<LogsQuery>,
) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    let filter = LogFilter {
        model: query.model,
        key_name: query.key_name,
        status: query.status,
    };
    let (summary, logs) = state.request_log.query(&filter);
    ok_json(json!({
        "summary": summary,
        "logs": logs,
        "max_entries": state.request_log.max_entries(),
        "persisted": state.request_log.is_persisted(),
    }))
}

async fn api_clear_logs(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_session(&state, &headers).await {
        return resp;
    }
    if let Err(err) = state.request_log.clear().await {
        tracing::warn!(error = %err, "Failed persisting cleared request logs");
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, "清空持久化日志文件失败");
    }
    ok_json(json!({ "ok": true }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_headers(host: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_str(host).unwrap());
        headers
    }

    #[test]
    fn csrf_origin_requires_exact_host_and_port() {
        let headers = host_headers("example.com");
        // Direct mode has no TLS terminator, so only http Origins are same-origin.
        assert!(origin_matches_host("http://example.com", &headers, false));
        assert!(!origin_matches_host("https://example.com", &headers, false));
        assert!(!origin_matches_host("https://evil.example", &headers, false));
        assert!(!origin_matches_host("null", &headers, false));
        assert!(!origin_matches_host("not a url", &headers, false));
        assert!(!origin_matches_host("ftp://example.com", &headers, false));
        assert!(!origin_matches_host("https://exa mple.com", &headers, false));

        // Explicit default ports on either side are equivalent for http.
        assert!(origin_matches_host("http://example.com:80", &headers, false));
        assert!(!origin_matches_host("https://example.com:443", &headers, false));
        let https_host = host_headers("example.com:443");
        assert!(origin_matches_host("http://example.com:443", &https_host, false));
        assert!(!origin_matches_host("https://example.com", &https_host, false));
        let wrong_port = host_headers("example.com:80");
        assert!(origin_matches_host("http://example.com:80", &wrong_port, false));
        assert!(!origin_matches_host("https://example.com", &wrong_port, false));

        // Explicit non-default ports must match; an omitted Host port cannot be assumed.
        let api = host_headers("example.com:8080");
        assert!(origin_matches_host("http://example.com:8080", &api, false));
        assert!(!origin_matches_host("http://example.com:8081", &api, false));
        assert!(!origin_matches_host("http://example.com:8080", &headers, false));
    }

    #[test]
    fn csrf_origin_uses_forwarded_headers_only_when_trusted() {
        let mut headers = host_headers("internal:3000");
        headers.insert("x-forwarded-host", HeaderValue::from_static("panel.example"));
        headers.insert("x-forwarded-proto", HeaderValue::from_static("https"));
        assert!(!origin_matches_host("https://panel.example", &headers, false));
        assert!(origin_matches_host("https://panel.example", &headers, true));
        assert!(!origin_matches_host("http://panel.example", &headers, true));
        assert!(!origin_matches_host("https://other.example", &headers, true));

        headers.insert(
            "x-forwarded-host",
            HeaderValue::from_static("panel.example:8443"),
        );
        assert!(origin_matches_host(
            "https://panel.example:8443",
            &headers,
            true
        ));
        assert!(!origin_matches_host(
            "https://panel.example",
            &headers,
            true
        ));

        // Without a trusted proto the expected downstream scheme is strictly http.
        let mut no_proto = host_headers("internal:3000");
        no_proto.insert("x-forwarded-host", HeaderValue::from_static("panel.example"));
        assert!(origin_matches_host("http://panel.example", &no_proto, true));
        assert!(!origin_matches_host("https://panel.example", &no_proto, true));
        assert!(!origin_matches_host("https://panel.example:8443", &no_proto, true));

        // Invalid X-Forwarded-Host entries fall back to the first valid one.
        let mut multi = host_headers("internal");
        multi.insert(
            "x-forwarded-host",
            HeaderValue::from_static("bad host, panel.example"),
        );
        assert!(origin_matches_host("http://panel.example", &multi, true));
        assert!(!origin_matches_host("https://panel.example", &multi, true));
    }

    #[test]
    fn csrf_rejects_unreadable_or_duplicate_origin() {
        let mut headers = host_headers("example.com");
        assert_eq!(origin_header_value(&headers), Ok(None));
        headers.insert(header::ORIGIN, HeaderValue::from_static("https://example.com"));
        assert_eq!(
            origin_header_value(&headers),
            Ok(Some("https://example.com"))
        );
        headers.append(header::ORIGIN, HeaderValue::from_static("https://example.com"));
        assert_eq!(origin_header_value(&headers), Err(()));

        let mut unreadable = host_headers("example.com");
        let value = HeaderValue::from_bytes(b"\x80https://example.com").unwrap();
        unreadable.insert(header::ORIGIN, value);
        assert_eq!(origin_header_value(&unreadable), Err(()));
    }
}
