mod auth;
mod config;
mod handlers;
mod openai;
mod request_log;
mod session;
mod settings;
mod upstream;
mod web;
mod web_auth;

use crate::auth::TokenStore;
use crate::config::Config;
use crate::handlers::{
    admin_status, admin_update_token, chat_completions, healthz, list_models, AppState,
};
use crate::request_log::RequestLog;
use crate::session::SessionPool;
use crate::settings::{RuntimeSettings, SettingsStore};
use crate::upstream::UpstreamClient;
use crate::web_auth::WebAuth;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = match Config::from_env() {
        Ok(c) => c,
        Err(msg) => {
            error!("Configuration error: {msg}");
            std::process::exit(1);
        }
    };

    let token_store = Arc::new(
        TokenStore::load(config.token_file.clone(), config.initial_token.clone()).await,
    );

    let web_auth = match WebAuth::load_or_init(
        config.auth_file.clone(),
        config.web_username.clone(),
        config.web_password.clone(),
        config.web_session_ttl,
    )
    .await
    {
        Ok(a) => Arc::new(a),
        Err(msg) => {
            error!("Web authentication configuration error: {msg}");
            std::process::exit(1);
        }
    };

    let initial_settings = RuntimeSettings {
        session_mode: config.session_mode,
        max_sessions: config.max_sessions,
        session_ttl_secs: config.session_ttl.as_secs(),
        delete_evicted_sessions: config.delete_evicted_sessions,
        default_web_search: config.default_web_search,
        model_cache_ttl_secs: config.model_cache_ttl.as_secs(),
        upstream_proxy: config.upstream_proxy.clone(),
    };
    let settings = Arc::new(
        SettingsStore::load(
            config.settings_file.clone(),
            initial_settings,
            config.proxy_api_key.clone(),
        )
        .await,
    );
    let current_settings = settings.snapshot().await;

    let upstream = match UpstreamClient::new(
        &config,
        Arc::clone(&token_store),
        &current_settings.upstream_proxy,
    ) {
        Ok(u) => u,
        Err(msg) => {
            error!("Failed initializing upstream client: {msg}");
            std::process::exit(1);
        }
    };
    let proxy_label = upstream.proxy_display().await;
    info!(
        proxy = if proxy_label.is_empty() { "direct" } else { proxy_label.as_str() },
        "Upstream HTTP client initialized"
    );
    upstream.set_model_cache_ttl(Duration::from_secs(
        current_settings.model_cache_ttl_secs.max(1),
    ));
    let upstream = Arc::new(upstream);

    if config.auto_discover_upstream {
        let u = Arc::clone(&upstream);
        tokio::spawn(async move {
            u.discover_upstream().await;
        });
    }

    if !config.status_check_interval.is_zero() {
        let interval = config.status_check_interval;
        let u = Arc::clone(&upstream);
        let ts = Arc::clone(&token_store);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Skip immediate first tick while discovery may still be running.
            ticker.tick().await;
            loop {
                ticker.tick().await;
                if ts.get_token().await.is_none() {
                    continue;
                }
                match u.check_status().await {
                    Ok(true) => info!("Periodic upstream token check: OK"),
                    Ok(false) => warn!("Periodic upstream token check: EXPIRED (please re-login)"),
                    Err(e) => warn!(
                        code = e.public_code(),
                        upstream_status = e.public_status(),
                        "Periodic upstream token check failed"
                    ),
                }
            }
        });
    }

    let mut download_builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(format!(
            "ai8-openai-proxy/{}",
            env!("CARGO_PKG_VERSION")
        ));
    if !config.allow_private_urls {
        // Never let ambient HTTP(S)_PROXY settings route attachment downloads around the
        // SSRF validation performed by the attachment resolver.
        download_builder = download_builder.no_proxy();
    }
    let download_http = download_builder
        .build()
        .expect("failed building download HTTP client");

    let pool = Arc::new(SessionPool::new(
        current_settings.max_sessions.max(1),
        Duration::from_secs(current_settings.session_ttl_secs),
    ));
    let request_log = Arc::new(
        RequestLog::load(config.request_log_file.clone(), config.request_log_max_entries).await,
    );
    let log_flusher = if request_log.is_persisted() {
        Some(request_log.spawn_flusher(Duration::from_secs(1)))
    } else {
        None
    };
    let request_log_for_shutdown = Arc::clone(&request_log);
    let max_body_bytes = config.max_body_bytes;
    let listen_addr = config.listen_addr.clone();

    let state = Arc::new(AppState {
        config,
        token_store,
        upstream,
        pool,
        download_http,
        web_auth,
        settings,
        settings_apply_lock: tokio::sync::Mutex::new(()),
        request_log,
    });

    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        // Legacy Admin-Key endpoints (kept for the Tampermonkey token sync script).
        .route("/admin/token", post(admin_update_token))
        .route("/admin/status", get(admin_status))
        // Cookie-authenticated control panel + JSON API (all handlers stay private to web.rs).
        .merge(web::admin_router(Arc::clone(&state)))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state);

    let listener = match tokio::net::TcpListener::bind(&listen_addr).await {
        Ok(l) => l,
        Err(e) => {
            error!(addr = %listen_addr, error = %e, "Failed binding TCP listener");
            std::process::exit(1);
        }
    };

    info!(addr = %listen_addr, version = env!("CARGO_PKG_VERSION"), "ai8-openai-proxy listening");

    let serve_result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await;

    // The background flusher is deliberately left running instead of aborted: cancelling it
    // mid-write could drop the write lock while an atomic rename is still in flight. Dropping
    // the handle detaches it, and `flush_now` serializes on the same write lock, so awaiting
    // it here waits for any active write and then persists the newest snapshot.
    drop(log_flusher);
    if request_log_for_shutdown.is_persisted() {
        match request_log_for_shutdown.flush_now().await {
            Ok(()) => info!("Flushed request logs before shutdown"),
            Err(e) => warn!(error = %e, "Failed flushing request logs during shutdown"),
        }
    }

    if let Err(e) = serve_result {
        error!(error = %e, "Server exited with error");
        std::process::exit(1);
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed installing Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed installing SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutdown signal received");
}
