//! `umeko-local`: Pure single-binary offline CPU GPT-SoVITS (v2 / v2ProPlus) inference server.

pub mod audio;
pub mod config;
pub mod error;
pub mod inference;
pub mod pack;
pub mod reference;
pub mod runtime;
pub mod scheduler;
pub mod server;
pub mod symbols;
pub mod text;

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;

use crate::config::{BackendKind, EngineConfig};
use crate::inference::mock_backend::MockBackend;
use crate::inference::onnx_backend::OnnxBackend;
use crate::inference::InferenceBackend;
use crate::pack::VoiceRegistry;
use crate::runtime::{generate_local_token, IdleController};
use crate::scheduler::SynthesisScheduler;
use crate::server::AppState;
use crate::text::lang_pack::LangPackRegistry;

/// Assemble a complete `AppState` ready to be served by Axum or tested in-process.
pub fn build_app_state(config: EngineConfig) -> Result<Arc<AppState>> {
    std::fs::create_dir_all(&config.data_dir)?;
    let registry = Arc::new(VoiceRegistry::new(&config.data_dir)?);
    let lang_packs = Arc::new(LangPackRegistry::new(&config.data_dir));
    let threads = config.effective_threads();

    let backend: Arc<dyn InferenceBackend> = match config.backend {
        BackendKind::Onnx => Arc::new(OnnxBackend::new(
            &config.data_dir,
            threads,
            Arc::clone(&lang_packs),
        )),
        BackendKind::Mock => Arc::new(MockBackend::new(threads)),
    };

    let idle = IdleController::new();
    let scheduler = SynthesisScheduler::new(
        Arc::clone(&backend),
        Arc::clone(&idle),
        config.max_queue,
        config.result_ttl_secs,
        config.result_max_mb,
        config.low_priority,
    );

    let api_token = config
        .api_token
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(generate_local_token);
    let base_path = config.normalized_base_path();

    Ok(Arc::new(AppState {
        config,
        base_path,
        api_token,
        registry,
        lang_packs,
        scheduler,
        idle,
        started_at: Instant::now(),
    }))
}
