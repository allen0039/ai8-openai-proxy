use crate::upstream::UploadFile;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::net::{IpAddr, SocketAddr};
use std::time::Duration;
use uuid::Uuid;

#[derive(Clone, Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub web_search: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
}

#[derive(Clone, Debug)]
pub enum AttachmentRef {
    DataUri { name: String, data_uri: String },
    RemoteUrl { name: Option<String>, url: String, mime_hint: Option<String> },
}

impl AttachmentRef {
    pub fn digest(&self) -> String {
        let mut h = Sha256::new();
        match self {
            AttachmentRef::DataUri { name, data_uri } => {
                h.update(b"data:");
                h.update(name.as_bytes());
                h.update(b":");
                h.update(data_uri.as_bytes());
            }
            AttachmentRef::RemoteUrl { name, url, mime_hint } => {
                h.update(b"url:");
                if let Some(n) = name {
                    h.update(n.as_bytes());
                }
                h.update(b":");
                h.update(url.as_bytes());
                if let Some(m) = mime_hint {
                    h.update(b":");
                    h.update(m.as_bytes());
                }
            }
        }
        to_hex(&h.finalize())
    }
}

#[derive(Clone, Debug)]
pub struct NormalizedMessage {
    pub role: String,
    pub text: String,
    pub attachments: Vec<AttachmentRef>,
}

impl NormalizedMessage {
    pub fn digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.role.trim().to_ascii_lowercase().as_bytes());
        h.update(b"\n");
        h.update(self.text.trim().as_bytes());
        for att in &self.attachments {
            h.update(b"\n@");
            h.update(att.digest().as_bytes());
        }
        to_hex(&h.finalize())
    }
}

pub fn normalize_messages(
    messages: &[ChatMessage],
) -> Result<(String, Vec<NormalizedMessage>), String> {
    let mut system_parts = Vec::new();
    let mut conversation = Vec::new();

    for msg in messages {
        let role = msg.role.trim().to_ascii_lowercase();
        let (text, attachments) = parse_content(&msg.content)?;

        match role.as_str() {
            "system" | "developer" => {
                if !text.trim().is_empty() {
                    system_parts.push(text.trim().to_string());
                }
            }
            "user" | "assistant" | "tool" => {
                conversation.push(NormalizedMessage {
                    role,
                    text,
                    attachments,
                });
            }
            other => {
                return Err(format!("unsupported message role: {other}"));
            }
        }
    }

    if conversation.is_empty() {
        return Err("messages must contain at least one non-system message".into());
    }

    Ok((system_parts.join("\n\n"), conversation))
}

fn parse_content(value: &Value) -> Result<(String, Vec<AttachmentRef>), String> {
    match value {
        Value::Null => Ok((String::new(), Vec::new())),
        Value::String(s) => Ok((s.clone(), Vec::new())),
        Value::Array(parts) => {
            let mut texts = Vec::new();
            let mut attachments = Vec::new();
            let mut idx = 0usize;

            for part in parts {
                let obj = part
                    .as_object()
                    .ok_or_else(|| "content array element must be an object".to_string())?;
                let ptype = obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();

                match ptype {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            texts.push(t.to_string());
                        }
                    }
                    "image_url" | "input_image" => {
                        idx += 1;
                        let url = match obj.get("image_url") {
                            Some(Value::String(s)) => s.trim(),
                            Some(Value::Object(m)) => m
                                .get("url")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .trim(),
                            _ => "",
                        };
                        if url.is_empty() {
                            return Err("image_url part is missing url".into());
                        }
                        if url.starts_with("data:") {
                            let mime = parse_data_uri_mime(url).unwrap_or("image/png");
                            let ext = ext_from_mime(mime).unwrap_or("png");
                            let name = format!("image-{idx}.{ext}");
                            attachments.push(AttachmentRef::DataUri {
                                name,
                                data_uri: url.to_string(),
                            });
                        } else if url.starts_with("http://") || url.starts_with("https://") {
                            attachments.push(AttachmentRef::RemoteUrl {
                                name: None,
                                url: url.to_string(),
                                mime_hint: Some("image/png".into()),
                            });
                        } else {
                            return Err("image_url must be a data URI or http(s) URL".into());
                        }
                    }
                    "file" | "input_file" => {
                        idx += 1;
                        let file_obj = obj.get("file").and_then(|v| v.as_object()).unwrap_or(obj);
                        let filename = file_obj
                            .get("filename")
                            .or_else(|| file_obj.get("name"))
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        let mime_hint = file_obj
                            .get("mime_type")
                            .or_else(|| file_obj.get("mimeType"))
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());

                        if let Some(raw_data) = file_obj
                            .get("file_data")
                            .or_else(|| file_obj.get("data"))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            let name = filename.unwrap_or_else(|| {
                                let mime = parse_data_uri_mime(raw_data)
                                    .or(mime_hint.as_deref())
                                    .unwrap_or("application/octet-stream");
                                let ext = ext_from_mime(mime).unwrap_or("bin");
                                format!("file-{idx}.{ext}")
                            });
                            let data_uri = if raw_data.starts_with("data:") {
                                raw_data.to_string()
                            } else {
                                let mime = mime_hint
                                    .as_deref()
                                    .or_else(|| mime_from_filename(&name))
                                    .unwrap_or("application/octet-stream");
                                format!("data:{mime};base64,{raw_data}")
                            };
                            attachments.push(AttachmentRef::DataUri { name, data_uri });
                        } else if let Some(url) = file_obj
                            .get("file_url")
                            .or_else(|| file_obj.get("url"))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            if url.starts_with("data:") {
                                let name = filename.unwrap_or_else(|| {
                                    let mime = parse_data_uri_mime(url)
                                        .or(mime_hint.as_deref())
                                        .unwrap_or("application/octet-stream");
                                    let ext = ext_from_mime(mime).unwrap_or("bin");
                                    format!("file-{idx}.{ext}")
                                });
                                attachments.push(AttachmentRef::DataUri {
                                    name,
                                    data_uri: url.to_string(),
                                });
                            } else if url.starts_with("http://") || url.starts_with("https://") {
                                attachments.push(AttachmentRef::RemoteUrl {
                                    name: filename,
                                    url: url.to_string(),
                                    mime_hint,
                                });
                            } else {
                                return Err("file_url must be a data URI or http(s) URL".into());
                            }
                        } else {
                            return Err("file part requires file_data or file_url".into());
                        }
                    }
                    "file_url" => {
                        idx += 1;
                        let inner = obj.get("file_url").and_then(|v| v.as_object());
                        let url = inner
                            .and_then(|m| m.get("url"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        if url.is_empty() {
                            return Err("file_url part is missing url".into());
                        }
                        let filename = inner
                            .and_then(|m| m.get("filename"))
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        if url.starts_with("data:") {
                            let name = filename.unwrap_or_else(|| {
                                let mime =
                                    parse_data_uri_mime(url).unwrap_or("application/octet-stream");
                                format!("file-{idx}.{}", ext_from_mime(mime).unwrap_or("bin"))
                            });
                            attachments.push(AttachmentRef::DataUri {
                                name,
                                data_uri: url.to_string(),
                            });
                        } else if url.starts_with("http://") || url.starts_with("https://") {
                            attachments.push(AttachmentRef::RemoteUrl {
                                name: filename,
                                url: url.to_string(),
                                mime_hint: None,
                            });
                        } else {
                            return Err("file_url must be a data URI or http(s) URL".into());
                        }
                    }
                    _ => {
                        // Ignore unknown metadata parts gracefully if they carry no text.
                        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            texts.push(t.to_string());
                        }
                    }
                }
            }

            Ok((texts.join("\n"), attachments))
        }
        _ => Err("message content must be a string, array, or null".into()),
    }
}

/// Formats earlier turns when starting a fresh upstream session with pre-existing OpenAI history.
pub fn format_transcript_with_latest(history: &[NormalizedMessage], latest: &NormalizedMessage) -> String {
    let latest_text = if latest.text.trim().is_empty() && !latest.attachments.is_empty() {
        "请分析我上传的文件/图片。".to_string()
    } else {
        latest.text.clone()
    };

    if history.is_empty() {
        return latest_text;
    }

    let mut out = String::from("以下是此前对话的历史上下文，请基于这些上下文继续回答最后一条用户消息：\n\n");
    for msg in history {
        let label = match msg.role.as_str() {
            "user" => "User",
            "assistant" => "Assistant",
            "tool" => "Tool",
            _ => "Message",
        };
        out.push_str(&format!("[{label}]\n"));
        if !msg.text.trim().is_empty() {
            out.push_str(msg.text.trim());
            out.push('\n');
        }
        if !msg.attachments.is_empty() {
            let names: Vec<String> = msg
                .attachments
                .iter()
                .map(|a| match a {
                    AttachmentRef::DataUri { name, .. } => name.clone(),
                    AttachmentRef::RemoteUrl { name, url, .. } => {
                        name.clone().unwrap_or_else(|| filename_from_url(url).unwrap_or_else(|| "attachment".into()))
                    }
                })
                .collect();
            out.push_str(&format!("[Attachments: {}]\n", names.join(", ")));
        }
        out.push('\n');
    }
    out.push_str("[User]\n");
    out.push_str(&latest_text);
    out
}

/// Resolves attachments into upstream `{ name, data: "data:<mime>;base64,..." }` objects.
pub async fn resolve_attachments(
    http: &reqwest::Client,
    refs: &[AttachmentRef],
    max_download_bytes: usize,
    download_timeout: Duration,
    allow_private_urls: bool,
) -> Result<Vec<UploadFile>, String> {
    let mut out = Vec::with_capacity(refs.len());

    for (i, att) in refs.iter().enumerate() {
        match att {
            AttachmentRef::DataUri { name, data_uri } => {
                out.push(UploadFile {
                    name: name.clone(),
                    data: data_uri.clone(),
                });
            }
            AttachmentRef::RemoteUrl {
                name,
                url,
                mime_hint,
            } => {
                let mut current_url = reqwest::Url::parse(url)
                    .map_err(|e| format!("invalid attachment URL: {e}"))?;
                let mut resp = None;
                for _hop in 0..=5 {
                    if current_url.scheme() != "http" && current_url.scheme() != "https" {
                        return Err("attachment URL must use http or https".into());
                    }
                    // Without ALLOW_PRIVATE_URLS every hop is resolved once, validated, and
                    // fetched through a client pinned to those exact addresses. This closes
                    // the DNS-rebinding TOCTOU between validation and connection. A fresh
                    // client per hop also disables implicit proxy env vars and auto-redirects.
                    let client = if allow_private_urls {
                        http.clone()
                    } else {
                        let addrs = validate_public_url(&current_url).await?;
                        let host = current_url
                            .host_str()
                            .ok_or_else(|| "attachment URL is missing host".to_string())?;
                        if host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok() {
                            // Literal IP: validate_public_url already checked the exact address
                            // and no DNS lookup can occur, so the shared no-proxy client is safe.
                            http.clone()
                        } else {
                            build_pinned_download_client(host, &addrs)?
                        }
                    };
                    let r = client
                        .get(current_url.clone())
                        .timeout(download_timeout)
                        .send()
                        .await
                        .map_err(|e| format!("failed downloading attachment {current_url}: {e}"))?;
                    if r.status().is_redirection() {
                        let loc = r
                            .headers()
                            .get(reqwest::header::LOCATION)
                            .and_then(|v| v.to_str().ok())
                            .ok_or_else(|| "redirect response missing Location header".to_string())?;
                        current_url = current_url
                            .join(loc)
                            .map_err(|e| format!("invalid redirect URL: {e}"))?;
                        continue;
                    }
                    resp = Some(r);
                    break;
                }
                let mut resp = resp.ok_or_else(|| "too many redirects downloading attachment".to_string())?;
                let final_url_str = current_url.to_string();

                if !resp.status().is_success() {
                    return Err(format!(
                        "failed downloading attachment {final_url_str}: HTTP {}",
                        resp.status()
                    ));
                }

                if let Some(len) = resp.content_length() {
                    if len as usize > max_download_bytes {
                        return Err(format!(
                            "attachment too large ({len} bytes > limit {max_download_bytes})"
                        ));
                    }
                }

                let content_type = resp
                    .headers()
                    .get(reqwest::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty() && s != "application/octet-stream");

                let mut buf = Vec::new();
                while let Some(chunk) = resp
                    .chunk()
                    .await
                    .map_err(|e| format!("error reading attachment body: {e}"))?
                {
                    if buf.len() + chunk.len() > max_download_bytes {
                        return Err(format!(
                            "attachment exceeded download limit ({max_download_bytes} bytes)"
                        ));
                    }
                    buf.extend_from_slice(&chunk);
                }

                let inferred_name = name
                    .clone()
                    .or_else(|| filename_from_url(&final_url_str))
                    .or_else(|| filename_from_url(url));
                let mime = content_type
                    .or_else(|| {
                        inferred_name
                            .as_deref()
                            .and_then(mime_from_filename)
                            .map(str::to_string)
                    })
                    .or_else(|| mime_hint.clone())
                    .unwrap_or_else(|| "application/octet-stream".into());

                let final_name = inferred_name.unwrap_or_else(|| {
                    let ext = ext_from_mime(&mime).unwrap_or("bin");
                    format!("attachment-{}.{ext}", i + 1)
                });
                let data_uri = format!("data:{mime};base64,{}", BASE64.encode(&buf));
                out.push(UploadFile {
                    name: final_name,
                    data: data_uri,
                });
            }
        }
    }

    Ok(out)
}

fn build_pinned_download_client(
    host: &str,
    addrs: &[SocketAddr],
) -> Result<reqwest::Client, String> {
    let pin_host = host.trim_matches(['[', ']']);
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .resolve_to_addrs(pin_host, addrs)
        .user_agent(format!(
            "ai8-openai-proxy/{}",
            env!("CARGO_PKG_VERSION")
        ))
        .build()
        .map_err(|e| format!("failed building pinned attachment HTTP client: {e}"))
}

/// Resolves a URL and returns the validated public socket addresses that the caller must
/// pin the HTTP client to. Rejects the URL if **any** resolved address is private so a
/// hostname cannot mix public and private answers.
async fn validate_public_url(url: &reqwest::Url) -> Result<Vec<SocketAddr>, String> {
    let host = url
        .host_str()
        .ok_or_else(|| "attachment URL is missing host".to_string())?;
    let port = url.port_or_known_default().unwrap_or(80);

    if host.eq_ignore_ascii_case("localhost") {
        return Err("refusing to fetch private/localhost URL".into());
    }

    if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
        let ip = ip.to_canonical();
        if is_private_ip(ip) {
            return Err("refusing to fetch private IP URL".into());
        }
        return Ok(vec![SocketAddr::new(ip, port)]);
    }

    let addrs = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| format!("failed resolving host {host}: {e}"))?;
    let mut validated = Vec::new();
    for addr in addrs {
        let ip = addr.ip().to_canonical();
        if is_private_ip(ip) {
            return Err("refusing to fetch URL resolving to private IP".into());
        }
        validated.push(SocketAddr::new(ip, addr.port()));
    }
    if validated.is_empty() {
        return Err(format!("could not resolve host {host}"));
    }
    Ok(validated)
}

/// Returns `true` for loopback, private, link-local, unspecified, broadcast, multicast,
/// CGNAT, documentation, and other non-public address ranges. IPv4-mapped IPv6 addresses
/// are canonicalized first so `::ffff:127.0.0.1` is treated as loopback.
fn is_private_ip(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(v4) => {
            let octets = v4.octets();
            v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_unspecified()
                || v4.is_multicast()
                || v4.is_documentation()
                || octets[0] == 0 // "this network" 0.0.0.0/8
                || (octets[0] == 100 && (64..=127).contains(&octets[1])) // CGNAT 100.64/10
                || (octets[0] == 198 && (18..=19).contains(&octets[1])) // benchmarking 198.18/15
                || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0) // IETF assignments
                || octets[0] >= 240 // reserved 240.0.0.0/4 incl. limited broadcast
        }
        IpAddr::V6(v6) => {
            let segments = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || ((segments[0] & 0xfe00) == 0xfc00) // ULA fc00::/7
                || ((segments[0] & 0xffc0) == 0xfe80) // link-local fe80::/10
                || ((segments[0] & 0xffc0) == 0xfec0) // deprecated site-local fec0::/10
                || (segments[0] == 0x0100
                    && segments[1] == 0
                    && segments[2] == 0
                    && segments[3] == 0) // discard-only 100::/64
                || (segments[0] == 0x2001 && segments[1] <= 0x01ff) // IETF protocol assignments 2001::/23
                || (segments[0] == 0x2001 && segments[1] == 0x0db8) // documentation 2001:db8::/32
        }
    }
}

pub fn new_completion_id() -> String {
    format!("chatcmpl-{}", Uuid::new_v4().simple())
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

impl Usage {
    pub fn update_from_value(&mut self, obj: &Value) {
        if let Some(p) = json_u64_any(obj, &["promptTokens", "prompt_tokens"]) {
            self.prompt_tokens = p;
        }
        if let Some(c) = json_u64_any(obj, &["completionTokens", "completion_tokens"]) {
            self.completion_tokens = c;
        }
        if let Some(t) = json_u64_any(obj, &["useTokens", "totalTokens", "total_tokens"]) {
            self.total_tokens = t;
        } else if self.prompt_tokens > 0 || self.completion_tokens > 0 {
            self.total_tokens = self.prompt_tokens + self.completion_tokens;
        }
    }
}

fn json_u64_any(obj: &Value, keys: &[&str]) -> Option<u64> {
    for key in keys {
        let Some(v) = obj.get(*key) else { continue };
        if let Some(n) = v.as_u64() {
            return Some(n);
        }
        if let Some(n) = v.as_f64() {
            if n.is_finite() && n >= 0.0 {
                return Some(n as u64);
            }
        }
        if let Some(s) = v.as_str() {
            if let Ok(n) = s.trim().parse::<u64>() {
                return Some(n);
            }
        }
    }
    None
}

pub fn chunk_json(id: &str, created: u64, model: &str, delta: Value, finish_reason: Option<&str>) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    })
    .to_string()
}

pub fn full_completion_json(
    id: &str,
    created: u64,
    model: &str,
    content: &str,
    usage: &Usage,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content,
            },
            "finish_reason": "stop",
        }],
        "usage": usage,
    })
}

pub fn openai_error_json(message: &str, err_type: &str, code: Option<&str>) -> Value {
    json!({
        "error": {
            "message": message,
            "type": err_type,
            "code": code,
        }
    })
}

fn parse_data_uri_mime(uri: &str) -> Option<&str> {
    let rest = uri.strip_prefix("data:")?;
    let header = rest.split(',').next()?;
    let mime = header.split(';').next()?.trim();
    if mime.is_empty() {
        None
    } else {
        Some(mime)
    }
}

fn filename_from_url(url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(url).ok()?;
    let seg = parsed.path_segments()?.next_back()?;
    let seg = seg.trim();
    if !seg.is_empty() && seg.contains('.') && seg.len() < 128 {
        Some(seg.to_string())
    } else {
        None
    }
}

fn mime_from_filename(name: &str) -> Option<&'static str> {
    let ext = name.rsplit('.').next()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "bmp" => Some("image/bmp"),
        "svg" => Some("image/svg+xml"),
        "pdf" => Some("application/pdf"),
        "txt" | "log" => Some("text/plain"),
        "md" | "markdown" => Some("text/markdown"),
        "csv" => Some("text/csv"),
        "json" => Some("application/json"),
        "xml" => Some("application/xml"),
        "html" | "htm" => Some("text/html"),
        "doc" => Some("application/msword"),
        "docx" => Some("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        "xls" => Some("application/vnd.ms-excel"),
        "xlsx" => Some("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        "ppt" => Some("application/vnd.ms-powerpoint"),
        "pptx" => Some("application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        "mp3" => Some("audio/mpeg"),
        "wav" => Some("audio/wav"),
        "mp4" => Some("video/mp4"),
        "zip" => Some("application/zip"),
        _ => None,
    }
}

fn ext_from_mime(mime: &str) -> Option<&'static str> {
    match mime.to_ascii_lowercase().as_str() {
        "image/png" => Some("png"),
        "image/jpeg" | "image/jpg" => Some("jpg"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        "image/bmp" => Some("bmp"),
        "image/svg+xml" => Some("svg"),
        "application/pdf" => Some("pdf"),
        "text/plain" => Some("txt"),
        "text/markdown" => Some("md"),
        "text/csv" => Some("csv"),
        "application/json" => Some("json"),
        "application/xml" | "text/xml" => Some("xml"),
        "text/html" => Some("html"),
        "application/msword" => Some("doc"),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => Some("docx"),
        "application/vnd.ms-excel" => Some("xls"),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => Some("xlsx"),
        "application/vnd.ms-powerpoint" => Some("ppt"),
        "application/vnd.openxmlformats-officedocument.presentationml.presentation" => Some("pptx"),
        "audio/mpeg" => Some("mp3"),
        "audio/wav" => Some("wav"),
        "video/mp4" => Some("mp4"),
        "application/zip" => Some("zip"),
        _ => None,
    }
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Parses a single upstream SSE `data:` payload line into an event.
#[derive(Debug, PartialEq)]
pub enum UpstreamSseEvent {
    Done,
    Delta(String),
    Meta(Value),
    Error(String),
    Ignore,
}

pub fn parse_upstream_sse_data(data: &str) -> UpstreamSseEvent {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return UpstreamSseEvent::Ignore;
    }
    if trimmed == "[DONE]" {
        return UpstreamSseEvent::Done;
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return UpstreamSseEvent::Ignore;
    };
    let code = val.get("code").and_then(|v| v.as_i64()).unwrap_or(-1);
    if code == 0 {
        match val.get("data") {
            Some(Value::String(s)) => UpstreamSseEvent::Delta(s.clone()),
            Some(obj @ Value::Object(_)) => UpstreamSseEvent::Meta(obj.clone()),
            _ => UpstreamSseEvent::Ignore,
        }
    } else {
        let msg = val
            .get("err")
            .or_else(|| val.get("msg"))
            .and_then(|v| v.as_str())
            .unwrap_or("upstream stream error")
            .to_string();
        UpstreamSseEvent::Error(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multimodal_image_and_file_parsing() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: json!("You are concise."),
            },
            ChatMessage {
                role: "user".into(),
                content: json!([
                    {"type": "text", "text": "Summarize both"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "file", "file": {"filename": "doc.pdf", "file_data": "JVBERi0="}}
                ]),
            },
        ];

        let (sys, conv) = normalize_messages(&msgs).unwrap();
        assert_eq!(sys, "You are concise.");
        assert_eq!(conv.len(), 1);
        assert_eq!(conv[0].text, "Summarize both");
        assert_eq!(conv[0].attachments.len(), 2);

        match &conv[0].attachments[1] {
            AttachmentRef::DataUri { name, data_uri } => {
                assert_eq!(name, "doc.pdf");
                assert_eq!(data_uri, "data:application/pdf;base64,JVBERi0=");
            }
            _ => panic!("expected DataUri"),
        }
    }

    #[test]
    fn private_ip_detection() {
        assert!(is_private_ip("127.0.0.1".parse().unwrap()));
        assert!(is_private_ip("10.0.0.5".parse().unwrap()));
        assert!(is_private_ip("192.168.1.1".parse().unwrap()));
        assert!(is_private_ip("169.254.169.254".parse().unwrap()));
        assert!(is_private_ip("100.64.0.1".parse().unwrap()));
        assert!(is_private_ip("0.0.0.0".parse().unwrap()));
        assert!(is_private_ip("224.0.0.1".parse().unwrap()));
        assert!(is_private_ip("240.0.0.1".parse().unwrap()));
        assert!(is_private_ip("255.255.255.255".parse().unwrap()));
        assert!(is_private_ip("198.18.0.1".parse().unwrap()));
        assert!(is_private_ip("192.0.0.9".parse().unwrap()));
        assert!(is_private_ip("192.0.2.10".parse().unwrap()));
        assert!(is_private_ip("198.51.100.10".parse().unwrap()));
        assert!(is_private_ip("203.0.113.10".parse().unwrap()));
        assert!(is_private_ip("::".parse().unwrap()));
        assert!(is_private_ip("::1".parse().unwrap()));
        assert!(is_private_ip("fc00::1".parse().unwrap()));
        assert!(is_private_ip("fe80::1".parse().unwrap()));
        assert!(is_private_ip("100::1".parse().unwrap()));
        assert!(is_private_ip("2001:1::1".parse().unwrap()));
        assert!(is_private_ip("2001:db8::1".parse().unwrap()));
        // IPv4-mapped IPv6 must be canonicalized before checking.
        assert!(is_private_ip("::ffff:127.0.0.1".parse().unwrap()));
        assert!(is_private_ip("::ffff:10.0.0.1".parse().unwrap()));
        assert!(is_private_ip("::ffff:169.254.169.254".parse().unwrap()));
        assert!(!is_private_ip("8.8.8.8".parse().unwrap()));
        assert!(!is_private_ip("1.1.1.1".parse().unwrap()));
        assert!(!is_private_ip("2606:4700:4700::1111".parse().unwrap()));
    }

    #[test]
    fn upstream_sse_parsing() {
        assert_eq!(parse_upstream_sse_data("[DONE]"), UpstreamSseEvent::Done);
        assert_eq!(
            parse_upstream_sse_data(r#"{"code":0,"data":"hi"}"#),
            UpstreamSseEvent::Delta("hi".into())
        );
        assert_eq!(
            parse_upstream_sse_data(r#"{"code":1,"err":"boom"}"#),
            UpstreamSseEvent::Error("boom".into())
        );
    }

    #[test]
    fn transcript_preserves_history_and_attachment_labels() {
        let h = vec![
            NormalizedMessage {
                role: "user".into(),
                text: "Look at this".into(),
                attachments: vec![AttachmentRef::DataUri {
                    name: "a.png".into(),
                    data_uri: "data:image/png;base64,AA==".into(),
                }],
            },
            NormalizedMessage {
                role: "assistant".into(),
                text: "It is a cat.".into(),
                attachments: vec![],
            },
        ];
        let latest = NormalizedMessage {
            role: "user".into(),
            text: "What color?".into(),
            attachments: vec![],
        };
        let prompt = format_transcript_with_latest(&h, &latest);
        assert!(prompt.contains("[User]\nLook at this\n[Attachments: a.png]"));
        assert!(prompt.contains("[Assistant]\nIt is a cat."));
        assert!(prompt.ends_with("[User]\nWhat color?"));
    }
}
