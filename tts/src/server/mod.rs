//! Axum HTTP + MCP router assembly with local token auth and activity tracking.

pub mod mcp;
pub mod routes_tts;
pub mod schemas;

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{Request, State};
use axum::http::header;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, delete, get, post};
use axum::Router;
use tower_http::cors::CorsLayer;

use crate::config::EngineConfig;
use crate::error::AppError;
use crate::pack::VoiceRegistry;
use crate::runtime::IdleController;
use crate::scheduler::SynthesisScheduler;
use crate::text::lang_pack::LangPackRegistry;

pub struct AppState {
    pub config: EngineConfig,
    pub base_path: String,
    pub api_token: String,
    pub registry: Arc<VoiceRegistry>,
    pub lang_packs: Arc<LangPackRegistry>,
    pub scheduler: Arc<SynthesisScheduler>,
    pub idle: Arc<IdleController>,
    pub started_at: Instant,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let protected = Router::new()
        .route("/tts", post(routes_tts::post_tts))
        .route("/v1/jobs", post(routes_tts::create_job))
        .route("/v1/jobs/{job_id}", get(routes_tts::get_job))
        .route("/v1/jobs/{job_id}/audio", get(routes_tts::get_job_audio))
        .route("/v1/jobs/{job_id}", delete(routes_tts::delete_job))
        .route("/v1/voices", get(routes_tts::get_voices))
        .route("/v1/voices/reload", post(routes_tts::reload_voices))
        .route("/api/status", get(routes_tts::api_status))
        .route("/api/unload", post(routes_tts::unload_models_now))
        .route(
            "/mcp",
            post(mcp::handle_mcp).fallback(any(mcp::mcp_method_not_allowed)),
        )
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth_and_activity_middleware,
        ));

    let public = Router::new().route("/healthz", get(routes_tts::healthz));

    let combined = public.merge(protected);
    let router = if state.base_path.is_empty() {
        combined
    } else {
        // Support both prefixed and stripped paths (exact parity with `umeko-tts-server` ALB deployment).
        let prefixed = Router::new().nest(&state.base_path, combined.clone());
        combined.merge(prefixed)
    };

    router.layer(CorsLayer::permissive()).with_state(state)
}

async fn auth_and_activity_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    state.idle.touch();
    if state.config.auth_required && !state.api_token.is_empty() {
        let supplied = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
            .or_else(|| req.headers().get("x-api-key").and_then(|v| v.to_str().ok()));

        match supplied {
            Some(tok) if constant_time_eq(tok.trim().as_bytes(), state.api_token.as_bytes()) => {}
            _ => {
                return AppError::Unauthorized("缺少或无效的 API Key".to_string()).into_response();
            }
        }
    }
    next.run(req).await
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
