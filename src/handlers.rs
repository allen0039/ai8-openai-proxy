use crate::auth::{constant_time_eq, extract_bearer, now_unix, safe_last_error, TokenStore};
use crate::config::{Config, SessionMode};
use crate::openai::{
    chunk_json, format_transcript_with_latest, full_completion_json, new_completion_id,
    normalize_messages, openai_error_json, parse_upstream_sse_data, resolve_attachments,
    AttachmentRef, ChatCompletionRequest, NormalizedMessage, UpstreamSseEvent, Usage,
};
use crate::request_log::{RequestLog, RequestLogEntry};
use crate::session::{SessionPool, SessionSpec};
use crate::settings::{ApiKeyIdentity, SettingsStore};
use crate::upstream::{
    json_f64, sanitize_balance, sanitize_error_text, CompletionPayload, UpstreamClient,
    UpstreamError,
};
use crate::web_auth::WebAuth;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream::unfold;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};
use uuid::Uuid;

pub struct AppState {
    pub config: Config,
    pub token_store: Arc<TokenStore>,
    pub upstream: Arc<UpstreamClient>,
    pub pool: Arc<SessionPool>,
    pub download_http: reqwest::Client,
    pub web_auth: Arc<WebAuth>,
    pub settings: Arc<SettingsStore>,
    /// Serializes the full settings validate -> persist -> apply-live-limits transition.
    pub settings_apply_lock: tokio::sync::Mutex<()>,
    pub request_log: Arc<RequestLog>,
}

pub async fn healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

/// Resolves an OpenAI `Authorization: Bearer <key>` to its immutable identity and updates
/// usage counters.
async fn authenticate_openai(
    state: &AppState,
    headers: &HeaderMap,
) -> Option<ApiKeyIdentity> {
    let auth = headers.get("authorization").and_then(|v| v.to_str().ok());
    let token = extract_bearer(auth)?;
    if token.is_empty() {
        return None;
    }
    state.settings.authenticate_api_key(token).await
}

pub async fn list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if authenticate_openai(state.as_ref(), &headers).await.is_none() {
        return unauthorized_openai("Invalid API key");
    }

    let tmpl = match state.upstream.get_tmpl(false).await {
        Ok(t) => t,
        Err(e) => return map_upstream_error(e),
    };

    let created = now_unix();
    let mut data = Vec::with_capacity(tmpl.models.len());
    for m in tmpl.models {
        let owned_by = m
            .attr
            .as_ref()
            .and_then(|a| a.provider_key.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "ai8".to_string());
        data.push(json!({
            "id": m.value,
            "object": "model",
            "created": created,
            "owned_by": owned_by,
            "name": m.label,
        }));
    }

    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": data,
        })),
    )
        .into_response()
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let Some(identity) = authenticate_openai(state.as_ref(), &headers).await else {
        return unauthorized_openai("Invalid API key");
    };
    handle_chat_completion(state, headers, req, identity, false).await
}

/// Snapshot of per-request metadata captured before the response is produced.
struct LogContext {
    log_id: String,
    timestamp: u64,
    started: Instant,
    requested_model: String,
    upstream_model: String,
    key_name: String,
    stream: bool,
    session_reused: bool,
    session_id: Option<i64>,
    image_count: usize,
    file_count: usize,
    estimated_cost: Option<f64>,
    telemetry: bool,
}

const MAX_LOGGED_MODEL_CHARS: usize = 128;

fn cap_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

fn build_log_entry(
    ctx: &LogContext,
    status_code: u16,
    error: Option<&str>,
    ttft_ms: Option<u64>,
    usage: &Usage,
    actual_cost: Option<f64>,
) -> RequestLogEntry {
    let (cost, cost_source) = match (actual_cost, ctx.estimated_cost) {
        (Some(cost), _) => (Some(cost), Some("actual".to_string())),
        (None, Some(cost)) => (Some(cost), Some("estimated".to_string())),
        (None, None) => (None, None),
    };
    RequestLogEntry {
        id: ctx.log_id.clone(),
        timestamp: ctx.timestamp,
        requested_model: cap_chars(&ctx.requested_model, MAX_LOGGED_MODEL_CHARS),
        upstream_model: cap_chars(&ctx.upstream_model, MAX_LOGGED_MODEL_CHARS),
        key_name: ctx.key_name.clone(),
        status_code,
        error: error.map(str::to_string),
        stream: ctx.stream,
        session_reused: ctx.session_reused,
        image_count: ctx.image_count,
        file_count: ctx.file_count,
        ttft_ms,
        duration_ms: ctx.started.elapsed().as_millis() as u64,
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        total_tokens: usage.total_tokens,
        cost,
        cost_source,
    }
}

fn telemetry_meta_json(entry: &RequestLogEntry, ctx: &LogContext) -> Value {
    json!({
        "log_id": entry.id,
        "session_reused": entry.session_reused,
        "session_id": ctx.session_id,
        "status_code": entry.status_code,
        "error": entry.error,
        "stream": entry.stream,
        "ttft_ms": entry.ttft_ms,
        "duration_ms": entry.duration_ms,
        "prompt_tokens": entry.prompt_tokens,
        "completion_tokens": entry.completion_tokens,
        "total_tokens": entry.total_tokens,
        "cost": entry.cost,
        "cost_source": entry.cost_source,
    })
}

fn set_header(headers: &mut HeaderMap, name: &'static str, value: &str) {
    if let Ok(v) = HeaderValue::from_str(value) {
        let _ = headers.insert(name, v);
    }
}

fn apply_telemetry_start_headers(
    mut resp: Response,
    telemetry: bool,
    session_reused: bool,
    session_id: Option<i64>,
    log_id: &str,
) -> Response {
    if telemetry {
        let headers = resp.headers_mut();
        set_header(
            headers,
            "x-ai8-session-reused",
            if session_reused { "true" } else { "false" },
        );
        if let Some(sid) = session_id {
            set_header(headers, "x-ai8-session-id", &sid.to_string());
        }
        set_header(headers, "x-ai8-log-id", log_id);
    }
    resp
}

fn apply_telemetry_entry_headers(
    mut resp: Response,
    telemetry: bool,
    ctx: &LogContext,
    entry: &RequestLogEntry,
) -> Response {
    if telemetry {
        let headers = resp.headers_mut();
        set_header(
            headers,
            "x-ai8-session-reused",
            if entry.session_reused { "true" } else { "false" },
        );
        set_header(headers, "x-ai8-log-id", &entry.id);
        set_header(headers, "x-ai8-status-code", &entry.status_code.to_string());
        if let Some(sid) = ctx.session_id {
            set_header(headers, "x-ai8-session-id", &sid.to_string());
        }
        if let Some(ttft) = entry.ttft_ms {
            set_header(headers, "x-ai8-ttft-ms", &ttft.to_string());
        }
        set_header(headers, "x-ai8-duration-ms", &entry.duration_ms.to_string());
        set_header(
            headers,
            "x-ai8-prompt-tokens",
            &entry.prompt_tokens.to_string(),
        );
        set_header(
            headers,
            "x-ai8-completion-tokens",
            &entry.completion_tokens.to_string(),
        );
        set_header(
            headers,
            "x-ai8-total-tokens",
            &entry.total_tokens.to_string(),
        );
        if let Some(cost) = entry.cost {
            set_header(headers, "x-ai8-cost", &cost.to_string());
        }
        if let Some(source) = entry.cost_source.as_deref() {
            set_header(headers, "x-ai8-cost-source", source);
        }
        if let Some(err) = entry.error.as_deref() {
            set_header(headers, "x-ai8-error", err);
        }
    }
    resp
}

/// Extracts actual spent credits from upstream SSE `Meta` payloads.
fn extract_cost_from_meta(obj: &Value) -> Option<f64> {
    for key in ["useIntegral", "integral", "cost", "deductIntegral"] {
        if let Some(value) = obj.get(key) {
            if let Some(cost) = json_f64(value) {
                return Some(cost);
            }
        }
    }
    None
}

/// Counts image vs. non-image (file) attachments in the latest user message.
fn classify_attachments(refs: &[AttachmentRef]) -> (usize, usize) {
    let mut images = 0usize;
    let mut files = 0usize;
    for att in refs {
        let is_image = match att {
            AttachmentRef::DataUri { data_uri, .. } => data_uri
                .get(..11)
                .map(|p| p.eq_ignore_ascii_case("data:image/"))
                .unwrap_or(false),
            AttachmentRef::RemoteUrl {
                name,
                url,
                mime_hint,
            } => match mime_hint.as_deref() {
                Some(mime) => mime.to_ascii_lowercase().starts_with("image/"),
                None => has_image_extension(name.as_deref().unwrap_or(url)),
            },
        };
        if is_image {
            images += 1;
        } else {
            files += 1;
        }
    }
    (images, files)
}

fn has_image_extension(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    [".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"]
        .iter()
        .any(|ext| lower.contains(ext))
}

/// Shared completion pipeline for `/v1/chat/completions` and `/admin/api/test-chat`.
///
/// `telemetry` enables extra `X-AI8-*` response headers and (for streaming test chats) a trailing
/// `event: ai8_meta` SSE event containing TTFT, duration, token usage, cost and session reuse info
/// without altering standard OpenAI chunk payloads.
pub async fn handle_chat_completion(
    state: Arc<AppState>,
    headers: HeaderMap,
    req: ChatCompletionRequest,
    identity: ApiKeyIdentity,
    telemetry: bool,
) -> Response {
    let started = Instant::now();
    let requested_model = req.model.trim().to_string();
    // Namespace every upstream session by the authenticated caller's *immutable id*, not
    // its mutable display name, so renaming or deleting+recreating a key can never hand
    // its pooled session to different credentials.
    let caller_namespace = if identity.id == "web-test" {
        "web-test".to_string()
    } else {
        format!("key:{}", identity.id)
    };
    let mut ctx = LogContext {
        log_id: format!("req-{}", Uuid::new_v4().simple()),
        timestamp: now_unix(),
        started,
        requested_model: requested_model.clone(),
        upstream_model: requested_model.clone(),
        key_name: identity.name,
        stream: req.stream,
        session_reused: false,
        session_id: None,
        image_count: 0,
        file_count: 0,
        estimated_cost: None,
        telemetry,
    };

    macro_rules! fail_logged {
        ($status:expr, $code:expr, $resp:expr) => {{
            let resp: Response = $resp;
            state.request_log.push(build_log_entry(
                &ctx,
                $status.as_u16(),
                Some($code),
                None,
                &Usage::default(),
                None,
            ));
            return resp;
        }};
    }

    if requested_model.is_empty() {
        fail_logged!(
            StatusCode::BAD_REQUEST,
            "empty_model",
            bad_request("model must not be empty")
        );
    }

    let (system_prompt, conversation) = match normalize_messages(&req.messages) {
        Ok(v) => v,
        Err(msg) => {
            fail_logged!(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                bad_request(&msg)
            );
        }
    };

    let latest = conversation
        .last()
        .expect("normalize_messages ensures non-empty")
        .clone();
    let history = &conversation[..conversation.len() - 1];

    let (image_count, file_count) = classify_attachments(&latest.attachments);
    ctx.image_count = image_count;
    ctx.file_count = file_count;

    let settings = state.settings.snapshot().await;

    // Resolve model info & reasoning/search settings from cached /chat/tmpl.
    let tmpl_opt = state.upstream.get_tmpl(false).await.ok();
    let matched_model = tmpl_opt.as_ref().and_then(|t| {
        t.models
            .iter()
            .find(|m| {
                m.value.eq_ignore_ascii_case(&requested_model)
                    || m.label.eq_ignore_ascii_case(&requested_model)
            })
            .cloned()
    });
    let upstream_model = matched_model
        .as_ref()
        .map(|m| m.value.clone())
        .unwrap_or_else(|| requested_model.clone());
    ctx.upstream_model = upstream_model.clone();
    ctx.estimated_cost = matched_model
        .as_ref()
        .and_then(|m| m.attr.as_ref())
        .and_then(|a| a.integral_as_f64());

    let caps = matched_model
        .as_ref()
        .and_then(|m| m.attr.as_ref())
        .and_then(|a| a.capabilities.as_ref());

    let (thinking, reasoning_effort) = resolve_reasoning(caps, req.reasoning_effort.as_deref());
    let web_search_open = tmpl_opt.as_ref().map(|t| t.web_search_open).unwrap_or(false);
    let web_search = web_search_open && req.web_search.unwrap_or(settings.default_web_search);
    let max_tokens = req.max_completion_tokens.or(req.max_tokens);

    // Resolve the caller-provided scope (X-Session-Key or OpenAI `user`) and prefix it with
    // the authenticated identity namespace. The result is always non-empty.
    let caller_scope = headers
        .get("x-session-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            req.user
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .map(|s| cap_chars(&s, 128))
        .unwrap_or_default();
    let scope_key = if caller_scope.is_empty() {
        caller_namespace
    } else {
        format!("{caller_namespace}|{caller_scope}")
    };

    let spec = SessionSpec {
        scope_key,
        model: upstream_model.clone(),
        system_prompt: system_prompt.clone(),
        temperature: req.temperature,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        max_tokens,
        web_search,
        reasoning_effort: reasoning_effort.clone(),
    };

    // Resolve multimodal attachments (images + files) into upstream base64 data URIs.
    let files = match resolve_attachments(
        &state.download_http,
        &latest.attachments,
        state.config.max_download_bytes,
        state.config.download_timeout,
        state.config.allow_private_urls,
    )
    .await
    {
        Ok(f) => f,
        Err(err) => {
            fail_logged!(
                StatusCode::BAD_REQUEST,
                "invalid_attachment",
                bad_request(&err)
            );
        }
    };

    // Compute history digests for prefix-matching session reuse.
    let prefix_digests: Vec<String> = history.iter().map(NormalizedMessage::digest).collect();
    let latest_digest = latest.digest();

    let (reused_session_id, to_delete) = if settings.session_mode == SessionMode::Reuse {
        state
            .pool
            .acquire_prefix_match(&spec, &prefix_digests)
            .await
    } else {
        (None, Vec::new())
    };

    if !to_delete.is_empty() && settings.delete_evicted_sessions {
        spawn_delete_sessions(Arc::clone(&state.upstream), to_delete);
    }

    let (session_id, was_reused, prompt_text) = if let Some(sid) = reused_session_id {
        debug!(session_id = sid, model = %upstream_model, "Reusing upstream session via prefix match");
        let text = if latest.text.trim().is_empty() && !files.is_empty() {
            "请分析我上传的文件/图片。".to_string()
        } else {
            latest.text.clone()
        };
        (sid, true, text)
    } else {
        let mut create_body = json!({
            "model": upstream_model,
            "name": "openai-proxy",
            "contextCount": 65,
            "webSearch": web_search,
        });
        if let Some(obj) = create_body.as_object_mut() {
            if !system_prompt.is_empty() {
                obj.insert("prompt".into(), Value::String(system_prompt.clone()));
            }
            if let Some(t) = req.temperature {
                obj.insert("temperature".into(), json!(t));
            }
            if let Some(p) = req.presence_penalty {
                obj.insert("presencePenalty".into(), json!(p));
            }
            if let Some(f) = req.frequency_penalty {
                obj.insert("frequencyPenalty".into(), json!(f));
            }
            if let Some(mt) = max_tokens {
                obj.insert("maxToken".into(), json!(mt));
            }
            if !reasoning_effort.is_empty() {
                obj.insert(
                    "reasoningEffort".into(),
                    Value::String(reasoning_effort.clone()),
                );
            }
        }

        let created_val = match state.upstream.create_session(&create_body).await {
            Ok(v) => v,
            Err(e) => {
                let (status, code) = upstream_error_status(&e);
                let resp = map_upstream_error(e);
                fail_logged!(status, code, resp);
            }
        };
        let Some(sid) = extract_session_id(&created_val) else {
            fail_logged!(
                StatusCode::BAD_GATEWAY,
                "bad_upstream_session",
                (
                    StatusCode::BAD_GATEWAY,
                    Json(openai_error_json(
                        "upstream /chat/session did not return a numeric id",
                        "api_error",
                        Some("bad_upstream_session"),
                    )),
                )
                    .into_response()
            );
        };

        debug!(session_id = sid, model = %upstream_model, history_len = history.len(), "Created new upstream session");
        let text = format_transcript_with_latest(history, &latest);
        (sid, false, text)
    };

    ctx.session_reused = was_reused;
    ctx.session_id = Some(session_id);

    // Ensure session reasoningEffort/webSearch are synced when reused if needed (already matched by spec).
    let payload = CompletionPayload {
        text: prompt_text,
        session_id,
        files,
        thinking,
        web_search,
        native_tools: Vec::new(),
        native_tool_options: json!({}),
        reasoning_effort,
        system_prompt: if !system_prompt.is_empty() && !was_reused {
            Some(system_prompt.clone())
        } else {
            None
        },
    };

    let upstream_resp = match state.upstream.open_completion_stream(&payload).await {
        Ok(r) => r,
        Err(e) => {
            if was_reused {
                state.pool.remove(session_id).await;
            }
            if settings.delete_evicted_sessions {
                spawn_delete_sessions(Arc::clone(&state.upstream), vec![session_id]);
            }
            let (status, code) = upstream_error_status(&e);
            let resp = map_upstream_error(e);
            fail_logged!(status, code, resp);
        }
    };

    let completion_id = new_completion_id();
    let created_ts = now_unix();

    let lifecycle = SessionLifecycle {
        state: Arc::clone(&state),
        session_id,
        spec,
        prefix_digests,
        latest_digest,
    };

    if req.stream {
        stream_response(upstream_resp, completion_id, created_ts, requested_model, ctx, lifecycle)
    } else {
        non_stream_response(
            upstream_resp,
            completion_id,
            created_ts,
            requested_model,
            ctx,
            lifecycle,
        )
        .await
    }
}

struct SessionLifecycle {
    state: Arc<AppState>,
    session_id: i64,
    spec: SessionSpec,
    prefix_digests: Vec<String>,
    latest_digest: String,
}

impl SessionLifecycle {
    async fn finish_ok(self, assistant_text: &str) {
        let settings = self.state.settings.snapshot().await;
        if settings.session_mode == SessionMode::Reuse && !assistant_text.trim().is_empty() {
            let mut full = self.prefix_digests;
            full.push(self.latest_digest);
            let assistant_msg = NormalizedMessage {
                role: "assistant".into(),
                text: assistant_text.to_string(),
                attachments: Vec::new(),
            };
            full.push(assistant_msg.digest());

            let evicted = self.state.pool.commit(self.session_id, self.spec, full).await;
            if !evicted.is_empty() && settings.delete_evicted_sessions {
                spawn_delete_sessions(Arc::clone(&self.state.upstream), evicted);
            }
            return;
        }

        // Ephemeral mode or empty reply: discard and delete upstream session if enabled.
        self.state.pool.remove(self.session_id).await;
        if settings.delete_evicted_sessions {
            spawn_delete_sessions(Arc::clone(&self.state.upstream), vec![self.session_id]);
        }
    }

    async fn finish_err(self) {
        let settings = self.state.settings.snapshot().await;
        self.state.pool.remove(self.session_id).await;
        if settings.delete_evicted_sessions {
            spawn_delete_sessions(Arc::clone(&self.state.upstream), vec![self.session_id]);
        }
    }
}

fn stream_response(
    resp: reqwest::Response,
    completion_id: String,
    created_ts: u64,
    model: String,
    ctx: LogContext,
    lifecycle: SessionLifecycle,
) -> Response {
    let telemetry = ctx.telemetry;
    let session_reused = ctx.session_reused;
    let session_id = ctx.session_id;
    let log_id = ctx.log_id.clone();
    let request_log = Arc::clone(&lifecycle.state.request_log);
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);

    tokio::spawn(async move {
        // Send initial assistant role chunk.
        let role_chunk = chunk_json(
            &completion_id,
            created_ts,
            &model,
            json!({ "role": "assistant", "content": "" }),
            None,
        );
        if tx.send(Ok(Event::default().data(role_chunk))).await.is_err() {
            lifecycle.finish_err().await;
            let entry = build_log_entry(
                &ctx,
                499,
                Some("client_disconnected"),
                None,
                &Usage::default(),
                None,
            );
            request_log.push(entry);
            return;
        }

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut data_lines: Vec<String> = Vec::new();
        let mut collected = String::new();
        let mut usage = Usage::default();
        let mut actual_cost: Option<f64> = None;
        let mut first_delta_at: Option<Instant> = None;
        let mut saw_done = false;
        let mut saw_error = false;
        let mut client_closed = false;

        loop {
            let next_chunk = tokio::select! {
                _ = tx.closed() => {
                    client_closed = true;
                    break;
                }
                item = byte_stream.next() => item,
            };

            match next_chunk {
                Some(Ok(bytes)) => {
                    line_buf.extend_from_slice(&bytes);
                    while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                        let raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                        let line = String::from_utf8_lossy(&raw_line);
                        let line = line.trim_end_matches(['\r', '\n']);

                        if let Some(ev) = feed_sse_line(line, &mut data_lines) {
                            match ev {
                                UpstreamSseEvent::Done => {
                                    saw_done = true;
                                    break;
                                }
                                UpstreamSseEvent::Delta(delta) => {
                                    if !delta.is_empty() {
                                        collected.push_str(&delta);
                                        if first_delta_at.is_none() {
                                            first_delta_at = Some(Instant::now());
                                        }
                                        let out = chunk_json(
                                            &completion_id,
                                            created_ts,
                                            &model,
                                            json!({ "content": delta }),
                                            None,
                                        );
                                        if tx.send(Ok(Event::default().data(out))).await.is_err() {
                                            client_closed = true;
                                            break;
                                        }
                                    }
                                }
                                UpstreamSseEvent::Meta(obj) => {
                                    usage.update_from_value(&obj);
                                    if let Some(cost) = extract_cost_from_meta(&obj) {
                                        actual_cost = Some(cost);
                                    }
                                    if let Some(ai_text) = obj.get("aiText").and_then(|v| v.as_str()) {
                                        if ai_text.len() > collected.len()
                                            && ai_text.starts_with(&collected)
                                        {
                                            let diff = &ai_text[collected.len()..];
                                            if !diff.is_empty() {
                                                collected.push_str(diff);
                                                if first_delta_at.is_none() {
                                                    first_delta_at = Some(Instant::now());
                                                }
                                                let out = chunk_json(
                                                    &completion_id,
                                                    created_ts,
                                                    &model,
                                                    json!({ "content": diff }),
                                                    None,
                                                );
                                                if tx
                                                    .send(Ok(Event::default().data(out)))
                                                    .await
                                                    .is_err()
                                                {
                                                    client_closed = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                                UpstreamSseEvent::Error(_) => {
                                    saw_error = true;
                                    // Static public text: never echo arbitrary upstream
                                    // error bodies (they may contain credentials/HTML).
                                    let out = chunk_json(
                                        &completion_id,
                                        created_ts,
                                        &model,
                                        json!({ "content": "\n[Error: upstream API error]" }),
                                        None,
                                    );
                                    let _ = tx.send(Ok(Event::default().data(out))).await;
                                    break;
                                }
                                UpstreamSseEvent::Ignore => {}
                            }
                        }
                    }
                    if saw_done || saw_error || client_closed {
                        break;
                    }
                }
                Some(Err(_)) => {
                    saw_error = true;
                    warn!(code = "upstream_stream_read_error", "Upstream SSE stream read error");
                    break;
                }
                None => {
                    // Feed an unterminated final line, then flush any buffered SSE data
                    // that was not terminated by a blank line.
                    let pending = feed_pending_line(&mut line_buf, &mut data_lines)
                        .or_else(|| flush_sse_data(&mut data_lines));
                    if let Some(ev) = pending {
                        match ev {
                            UpstreamSseEvent::Delta(delta) => {
                                if !delta.is_empty() {
                                    collected.push_str(&delta);
                                    if first_delta_at.is_none() {
                                        first_delta_at = Some(Instant::now());
                                    }
                                    let out = chunk_json(
                                        &completion_id,
                                        created_ts,
                                        &model,
                                        json!({ "content": delta }),
                                        None,
                                    );
                                    let _ = tx.send(Ok(Event::default().data(out))).await;
                                }
                            }
                            UpstreamSseEvent::Meta(obj) => {
                                usage.update_from_value(&obj);
                                if let Some(cost) = extract_cost_from_meta(&obj) {
                                    actual_cost = Some(cost);
                                }
                            }
                            UpstreamSseEvent::Error(_) => {
                                saw_error = true;
                                let out = chunk_json(
                                    &completion_id,
                                    created_ts,
                                    &model,
                                    json!({ "content": "\n[Error: upstream API error]" }),
                                    None,
                                );
                                let _ = tx.send(Ok(Event::default().data(out))).await;
                            }
                            _ => {}
                        }
                    }
                    break;
                }
            }
        }

        let ttft_ms =
            first_delta_at.map(|t| t.saturating_duration_since(ctx.started).as_millis() as u64);

        let (status_code, error_code) = if client_closed {
            lifecycle.finish_err().await;
            (499u16, Some("client_disconnected"))
        } else if saw_error {
            lifecycle.finish_err().await;
            (502u16, Some("upstream_stream_error"))
        } else if collected.is_empty() {
            lifecycle.finish_err().await;
            (502u16, Some("empty_response"))
        } else {
            lifecycle.finish_ok(&collected).await;
            (200u16, None)
        };

        let entry = build_log_entry(&ctx, status_code, error_code, ttft_ms, &usage, actual_cost);
        request_log.push(entry.clone());

        if !client_closed {
            let stop_chunk = chunk_json(
                &completion_id,
                created_ts,
                &model,
                json!({}),
                Some("stop"),
            );
            let _ = tx.send(Ok(Event::default().data(stop_chunk))).await;
            if telemetry {
                let meta = telemetry_meta_json(&entry, &ctx);
                if let Ok(meta_str) = serde_json::to_string(&meta) {
                    let _ = tx
                        .send(Ok(Event::default().event("ai8_meta").data(meta_str)))
                        .await;
                }
            }
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        }
    });

    let stream = unfold(rx, |mut rx| async move { rx.recv().await.map(|item| (item, rx)) });
    let resp = Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response();
    apply_telemetry_start_headers(resp, telemetry, session_reused, session_id, &log_id)
}

async fn non_stream_response(
    resp: reqwest::Response,
    completion_id: String,
    created_ts: u64,
    model: String,
    ctx: LogContext,
    lifecycle: SessionLifecycle,
) -> Response {
    let telemetry = ctx.telemetry;
    let request_log = Arc::clone(&lifecycle.state.request_log);
    let mut byte_stream = resp.bytes_stream();
    let mut line_buf: Vec<u8> = Vec::new();
    let mut data_lines: Vec<String> = Vec::new();
    let mut collected = String::new();
    let mut usage = Usage::default();
    let mut actual_cost: Option<f64> = None;
    let mut error_msg: Option<String> = None;
    let mut first_delta_at: Option<Instant> = None;
    let mut saw_done = false;

    while let Some(next_chunk) = byte_stream.next().await {
        match next_chunk {
            Ok(bytes) => {
                line_buf.extend_from_slice(&bytes);
                while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                    let raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&raw_line);
                    let line = line.trim_end_matches(['\r', '\n']);

                    if let Some(ev) = feed_sse_line(line, &mut data_lines) {
                        match ev {
                            UpstreamSseEvent::Done => {
                                saw_done = true;
                                break;
                            }
                            UpstreamSseEvent::Delta(delta) => {
                                if !delta.is_empty() && first_delta_at.is_none() {
                                    first_delta_at = Some(Instant::now());
                                }
                                collected.push_str(&delta);
                            }
                            UpstreamSseEvent::Meta(obj) => {
                                usage.update_from_value(&obj);
                                if let Some(cost) = extract_cost_from_meta(&obj) {
                                    actual_cost = Some(cost);
                                }
                                if let Some(ai_text) = obj.get("aiText").and_then(|v| v.as_str()) {
                                    if ai_text.len() > collected.len() {
                                        if !ai_text.is_empty() && first_delta_at.is_none() {
                                            first_delta_at = Some(Instant::now());
                                        }
                                        collected = ai_text.to_string();
                                    }
                                }
                            }
                            UpstreamSseEvent::Error(_) => {
                                error_msg = Some("upstream API error".to_string());
                                break;
                            }
                            UpstreamSseEvent::Ignore => {}
                        }
                    }
                }
                if saw_done || error_msg.is_some() {
                    break;
                }
            }
            Err(_) => {
                error_msg = Some("upstream stream read failed".to_string());
                break;
            }
        }
    }

    if error_msg.is_none() {
        let pending = feed_pending_line(&mut line_buf, &mut data_lines)
            .or_else(|| flush_sse_data(&mut data_lines));
        if let Some(ev) = pending {
            match ev {
                UpstreamSseEvent::Delta(d) => {
                    if !d.is_empty() && first_delta_at.is_none() {
                        first_delta_at = Some(Instant::now());
                    }
                    collected.push_str(&d);
                }
                UpstreamSseEvent::Meta(obj) => {
                    usage.update_from_value(&obj);
                    if let Some(cost) = extract_cost_from_meta(&obj) {
                        actual_cost = Some(cost);
                    }
                    // The final trailing `aiText` carries the complete assistant text (and
                    // may arrive after an empty collection), exactly like the main loop.
                    if let Some(ai_text) = obj.get("aiText").and_then(|v| v.as_str()) {
                        if ai_text.len() > collected.len() {
                            if !ai_text.is_empty() && first_delta_at.is_none() {
                                first_delta_at = Some(Instant::now());
                            }
                            collected = ai_text.to_string();
                        }
                    }
                }
                UpstreamSseEvent::Error(_) => error_msg = Some("upstream API error".to_string()),
                _ => {}
            }
        }
    }

    let ttft_ms =
        first_delta_at.map(|t| t.saturating_duration_since(ctx.started).as_millis() as u64);

    if let Some(msg) = error_msg {
        lifecycle.finish_err().await;
        let entry = build_log_entry(
            &ctx,
            502,
            Some("upstream_stream_error"),
            ttft_ms,
            &usage,
            actual_cost,
        );
        request_log.push(entry.clone());
        let resp = (
            StatusCode::BAD_GATEWAY,
            Json(openai_error_json(&msg, "api_error", Some("upstream_error"))),
        )
            .into_response();
        return apply_telemetry_entry_headers(resp, telemetry, &ctx, &entry);
    }

    if collected.is_empty() {
        lifecycle.finish_err().await;
        let entry = build_log_entry(
            &ctx,
            502,
            Some("empty_response"),
            ttft_ms,
            &usage,
            actual_cost,
        );
        request_log.push(entry.clone());
        let resp = (
            StatusCode::BAD_GATEWAY,
            Json(openai_error_json(
                "upstream returned empty response",
                "api_error",
                Some("empty_response"),
            )),
        )
            .into_response();
        return apply_telemetry_entry_headers(resp, telemetry, &ctx, &entry);
    }

    lifecycle.finish_ok(&collected).await;
    let entry = build_log_entry(&ctx, 200, None, ttft_ms, &usage, actual_cost);
    request_log.push(entry.clone());
    let body = full_completion_json(&completion_id, created_ts, &model, &collected, &usage);
    let resp = (StatusCode::OK, Json(body)).into_response();
    apply_telemetry_entry_headers(resp, telemetry, &ctx, &entry)
}

fn feed_sse_line(line: &str, data_lines: &mut Vec<String>) -> Option<UpstreamSseEvent> {
    if line.is_empty() {
        return flush_sse_data(data_lines);
    }
    if line.starts_with(':') {
        return None;
    }
    if let Some(rest) = line.strip_prefix("data:") {
        let content = rest.strip_prefix(' ').unwrap_or(rest);
        data_lines.push(content.to_string());
    }
    None
}

/// Feeds a final unterminated line remaining at EOF (no trailing `\n`) through the normal
/// SSE parser, so the last `data:` event is never dropped.
fn feed_pending_line(
    line_buf: &mut Vec<u8>,
    data_lines: &mut Vec<String>,
) -> Option<UpstreamSseEvent> {
    if line_buf.is_empty() {
        return None;
    }
    let raw_line: Vec<u8> = line_buf.drain(..).collect();
    let line = String::from_utf8_lossy(&raw_line);
    let line = line.trim_end_matches(['\r', '\n']);
    feed_sse_line(line, data_lines)
}

fn flush_sse_data(data_lines: &mut Vec<String>) -> Option<UpstreamSseEvent> {
    if data_lines.is_empty() {
        return None;
    }
    let joined = data_lines.join("\n");
    data_lines.clear();
    Some(parse_upstream_sse_data(&joined))
}

#[derive(Deserialize)]
pub struct UpdateTokenRequest {
    pub token: String,
}

pub async fn admin_update_token(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<UpdateTokenRequest>,
) -> Response {
    if !check_admin_auth(&state.config, &headers) {
        return unauthorized_openai("Invalid admin key");
    }

    let changed = match state.token_store.set_token(req.token).await {
        Ok(c) => c,
        Err(msg) => return bad_request(&sanitize_error_text(&msg)),
    };

    if changed {
        state.upstream.invalidate_models().await;
        info!("Upstream auth token updated via POST /admin/token");
    }

    let (valid, error, error_code) = match state.upstream.check_status().await {
        Ok(ok) => (ok, None, None),
        Err(e) => (false, Some(e.public_message()), Some(e.public_code())),
    };

    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "changed": changed,
            "valid": valid,
            "error": error,
            "error_code": error_code,
        })),
    )
        .into_response()
}

pub async fn admin_status(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_admin_auth(&state.config, &headers) {
        return unauthorized_openai("Invalid admin key");
    }

    let snap = state.token_store.snapshot().await;
    let (api_base_url, app_version) = state.upstream.meta_info().await;
    let (sessions_total, sessions_in_use) = state.pool.stats().await;
    let cached_models = state.upstream.cached_model_count().await;
    let settings = state.settings.snapshot().await;
    let balance = if snap.token.is_some() {
        state
            .upstream
            .get_balance()
            .await
            .ok()
            .map(|v| sanitize_balance(&v))
    } else {
        None
    };

    (
        StatusCode::OK,
        Json(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "token_configured": snap.token.is_some(),
            "token_updated_at": snap.updated_at,
            "last_check_ok": snap.last_check_ok,
            "last_check_at": snap.last_check_at,
            "last_error": safe_last_error(snap.last_error.as_deref()),
            "api_base_url": api_base_url,
            "app_version": app_version,
            "session_mode": settings.session_mode.as_str(),
            "sessions_total": sessions_total,
            "sessions_in_use": sessions_in_use,
            "cached_models": cached_models,
            "balance": balance,
        })),
    )
        .into_response()
}

fn check_admin_auth(config: &Config, headers: &HeaderMap) -> bool {
    if let Some(key) = headers.get("x-admin-key").and_then(|v| v.to_str().ok()) {
        if constant_time_eq(key.trim(), &config.admin_key) {
            return true;
        }
    }
    let auth = headers.get("authorization").and_then(|v| v.to_str().ok());
    if let Some(token) = extract_bearer(auth) {
        return constant_time_eq(token, &config.admin_key);
    }
    false
}

fn resolve_reasoning(
    caps: Option<&crate::upstream::ModelCapabilities>,
    requested: Option<&str>,
) -> (bool, String) {
    let Some(caps) = caps else {
        if let Some(r) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            return (r != "none", r.to_string());
        }
        return (false, String::new());
    };

    if caps.reasoning_efforts.is_empty() {
        if let Some(r) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            return (r != "none" && caps.thinking, String::new());
        }
        return (caps.thinking, String::new());
    }

    let default_effort = caps
        .default_reasoning_effort
        .as_deref()
        .filter(|d| caps.reasoning_efforts.iter().any(|e| e == d))
        .unwrap_or(&caps.reasoning_efforts[0]);

    let effort = requested
        .map(str::trim)
        .filter(|r| caps.reasoning_efforts.iter().any(|e| e == r))
        .unwrap_or(default_effort);

    (effort != "none", effort.to_string())
}

fn extract_session_id(val: &Value) -> Option<i64> {
    let id = val.get("id")?;
    id.as_i64()
        .or_else(|| id.as_str().and_then(|s| s.parse::<i64>().ok()))
}

pub(crate) fn spawn_delete_sessions(upstream: Arc<UpstreamClient>, ids: Vec<i64>) {
    tokio::spawn(async move {
        for id in ids {
            if let Err(err) = upstream.delete_session(id).await {
                debug!(
                    session_id = id,
                    code = err.public_code(),
                    upstream_status = err.public_status(),
                    "Failed deleting upstream session"
                );
            }
        }
    });
}

fn bad_request(msg: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(openai_error_json(msg, "invalid_request_error", None)),
    )
        .into_response()
}

fn unauthorized_openai(msg: &str) -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(openai_error_json(
            msg,
            "invalid_request_error",
            Some("invalid_api_key"),
        )),
    )
        .into_response()
}

fn upstream_error_status(err: &UpstreamError) -> (StatusCode, &'static str) {
    let status =
        StatusCode::from_u16(err.public_status()).unwrap_or(StatusCode::BAD_GATEWAY);
    (status, err.public_code())
}

fn map_upstream_error(err: UpstreamError) -> Response {
    // Typed, static public message: never echo arbitrary upstream response text.
    let (status, code) = upstream_error_status(&err);
    (
        status,
        Json(openai_error_json(&err.public_message(), "api_error", Some(code))),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eof_unterminated_data_line_is_not_dropped() {
        let mut line_buf = b"data: {\"code\":0,\"data\":\"hi\"}".to_vec();
        let mut data_lines = Vec::new();
        let event = feed_pending_line(&mut line_buf, &mut data_lines)
            .or_else(|| flush_sse_data(&mut data_lines));
        assert_eq!(event, Some(UpstreamSseEvent::Delta("hi".into())));
        assert!(line_buf.is_empty());
        assert!(data_lines.is_empty());
    }
}
