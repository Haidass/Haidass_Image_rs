//! HTTP TTS, async job, voice list, health, and status endpoints compatible with `umeko-tts-server`.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use tracing::info;

use crate::error::AppError;
use crate::pack::{ObsDownloader, ResolvedVoice, VoiceRegistry};
use crate::scheduler::JobSnapshot;
use crate::server::schemas::{JobInfoResponse, TTSRequest, VoiceListItem};
use crate::server::AppState;

pub async fn resolve_or_pull_voice(
    state: &AppState,
    requested: Option<&str>,
    text_lang: &str,
) -> Result<ResolvedVoice, AppError> {
    if let Some(v) = state.registry.resolve(requested) {
        if !state.scheduler.backend().requires_files() || VoiceRegistry::is_complete(&v) {
            return Ok(v);
        }
        return Err(AppError::BadRequest(
            "音色文件不完整，请重新从 OBS 拉取".to_string(),
        ));
    }

    // Optional transparent on-demand OBS auto-pull when `obs_base_url` is configured!
    if let Some(ref obs_url) = state.config.obs_base_url {
        let downloader = ObsDownloader::new(obs_url, &state.config.data_dir)
            .map_err(|e| AppError::Internal(format!("OBS 客户端初始化失败: {e}")))?;
        let manifest = downloader
            .fetch_manifest()
            .await
            .map_err(|e| AppError::ServiceUnavailable(format!("无法拉取 OBS manifest: {e}")))?;

        let target_voice = match requested.map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) => name.to_string(),
            None => manifest
                .voices
                .iter()
                .find(|(_, v)| v.is_default)
                .or_else(|| manifest.voices.iter().next())
                .map(|(k, _)| k.clone())
                .ok_or_else(|| AppError::NotFound("OBS manifest 中无可用音色".to_string()))?,
        };

        info!("voice {:?} missing locally; auto-pulling from OBS", target_voice);
        downloader
            .ensure_voice(&manifest, &target_voice)
            .await
            .map_err(|e| AppError::NotFound(format!("拉取音色 {target_voice:?} 失败: {e}")))?;

        // Pull Chinese BERT base pack if synthesizing Chinese/auto and present in manifest
        if matches!(text_lang, "zh" | "auto") && manifest.base.contains_key("bert_zh") {
            let _ = downloader.ensure_base(&manifest, "bert_zh").await;
        }
        // Pull requested language pack if available
        if manifest.langs.contains_key(text_lang) {
            let _ = downloader.ensure_lang(&manifest, text_lang).await;
            let _ = state.lang_packs.reload();
        }
        state
            .registry
            .reload()
            .map_err(|e| AppError::Internal(format!("刷新音色注册表失败: {e}")))?;

        if let Some(v) = state.registry.resolve(Some(&target_voice)) {
            if !state.scheduler.backend().requires_files() || VoiceRegistry::is_complete(&v) {
                return Ok(v);
            }
        }
    }

    Err(AppError::NotFound(match requested {
        Some(name) => format!("音色「{name}」不存在"),
        None => "当前未安装任何默认音色".to_string(),
    }))
}

pub async fn submit_request(
    state: &AppState,
    body: &TTSRequest,
) -> Result<(String, Arc<tokio::sync::Notify>), AppError> {
    let params = body.validate_and_normalize(state.config.max_text_chars, &state.lang_packs)?;
    let voice = resolve_or_pull_voice(state, body.voice.as_deref(), &params.text_lang).await?;
    state.scheduler.submit(voice, params)
}

pub fn wav_response(wav: &[u8], snap: &JobSnapshot) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    if let Ok(v) = HeaderValue::from_str(&urlencoding::encode(&snap.voice)) {
        headers.insert(HeaderName::from_static("x-voice"), v);
    }
    if let Ok(v) = HeaderValue::from_str(&snap.inference_ms.to_string()) {
        headers.insert(HeaderName::from_static("x-inference-ms"), v);
    }
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("inline; filename=\"tts.wav\""),
    );
    (StatusCode::OK, headers, wav.to_vec()).into_response()
}

pub fn list_available_voices(state: &AppState) -> Vec<VoiceListItem> {
    let req_files = state.scheduler.backend().requires_files();
    state
        .registry
        .list()
        .into_iter()
        .filter(|(v, _)| !req_files || VoiceRegistry::is_complete(v))
        .map(|(v, is_default)| VoiceListItem {
            name: v.meta.name,
            description: v.meta.description,
            is_default,
            arch: v.meta.arch.as_str().to_string(),
            ref_lang: v.meta.ref_lang,
        })
        .collect()
}

pub async fn healthz() -> impl IntoResponse {
    Json(json!({ "status": "ok" }))
}

pub async fn api_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (running, queued) = state.scheduler.queue_counts();
    let backend = state.scheduler.backend().status();
    Json(json!({
        "status": "ok",
        "backend": backend,
        "voices_count": state.registry.count(),
        "default_voice": state.registry.default_voice_name(),
        "installed_lang_packs": state.lang_packs.list_langs(),
        "queue": {
            "running": running,
            "queued": queued,
            "max_queue": state.config.max_queue,
        },
        "idle_seconds": state.idle.idle_seconds(),
        "uptime_seconds": state.started_at.elapsed().as_secs(),
    }))
}

pub async fn get_voices(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(list_available_voices(&state))
}

pub async fn reload_voices(State(state): State<Arc<AppState>>) -> Result<impl IntoResponse, AppError> {
    state
        .registry
        .reload()
        .map_err(|e| AppError::Internal(format!("刷新音色失败: {e}")))?;
    state
        .lang_packs
        .reload()
        .map_err(|e| AppError::Internal(format!("刷新语言包失败: {e}")))?;
    Ok(Json(json!({
        "voices": list_available_voices(&state),
        "langs": state.lang_packs.list_langs(),
    })))
}

pub async fn post_tts(
    State(state): State<Arc<AppState>>,
    Json(body): Json<TTSRequest>,
) -> Result<Response, AppError> {
    let (id, notify) = submit_request(&state, &body).await?;
    let (wav, snap) = state.scheduler.wait_audio(&id, notify).await?;
    Ok(wav_response(&wav, &snap))
}

pub async fn create_job(
    State(state): State<Arc<AppState>>,
    Json(body): Json<TTSRequest>,
) -> Result<Response, AppError> {
    let (id, _) = submit_request(&state, &body).await?;
    let snap = state.scheduler.get_snapshot(&id)?;
    let info = JobInfoResponse::from_snapshot(&snap, &state.base_path);
    let mut headers = HeaderMap::new();
    if let Ok(loc) = HeaderValue::from_str(&info.status_url) {
        headers.insert(header::LOCATION, loc);
    }
    headers.insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    Ok((StatusCode::ACCEPTED, headers, Json(info)).into_response())
}

pub async fn get_job(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
) -> Result<Json<JobInfoResponse>, AppError> {
    let snap = state.scheduler.get_snapshot(&job_id)?;
    Ok(Json(JobInfoResponse::from_snapshot(&snap, &state.base_path)))
}

pub async fn get_job_audio(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
) -> Result<Response, AppError> {
    let (wav, snap) = state.scheduler.get_audio(&job_id)?;
    Ok(wav_response(&wav, &snap))
}

pub async fn delete_job(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
) -> Result<Json<JobInfoResponse>, AppError> {
    let snap = state.scheduler.cancel(&job_id)?;
    Ok(Json(JobInfoResponse::from_snapshot(&snap, &state.base_path)))
}

pub async fn unload_models_now(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let backend = Arc::clone(state.scheduler.backend());
    let _ = tokio::task::spawn_blocking(move || backend.unload_idle()).await;
    Json(json!({ "status": "unloaded" }))
}
