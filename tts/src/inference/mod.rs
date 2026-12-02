//! Inference backend abstraction (ONNX Runtime CPU & Mock) with two-stage idle reclamation.

pub mod bert;
pub mod mock_backend;
pub mod onnx_backend;
pub mod sampler;

use std::sync::atomic::AtomicBool;
use std::sync::OnceLock;

use anyhow::Result;
use ort::environment::Environment;
use serde::Serialize;

use crate::pack::ResolvedVoice;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

/// Process-wide ONNX Runtime environment (telemetry disabled, created once lazily).
pub fn shared_ort_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("umeko-local")
        .with_telemetry(false)
        .build()
        .map_err(|e| anyhow::anyhow!("failed to initialize ONNX Runtime environment: {e}"))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

pub fn ort_err<R>(e: ort::Error<R>) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

#[derive(Debug, Clone)]
pub struct SynthesisParams {
    pub text: String,
    pub text_lang: String,
    pub speed_factor: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub cut_punc: String,
    pub max_sec: f32,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct SynthesisResult {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub segments_completed: usize,
    pub segments_total: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendStatus {
    pub name: String,
    pub demo: bool,
    pub initialized: bool,
    pub device: String,
    pub cpu_threads: usize,
    pub loaded_model_pack: Option<String>,
    pub loaded_voice: Option<String>,
    pub loaded_arch: Option<String>,
    pub bert_loaded: bool,
}

pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn requires_files(&self) -> bool;

    fn synthesize(
        &self,
        voice: &ResolvedVoice,
        params: &SynthesisParams,
        cancel: &AtomicBool,
        on_progress: Box<dyn FnMut(&str, usize, usize) + Send>,
    ) -> Result<SynthesisResult>;

    /// Stage-1 idle cleanup: release heavy ORT sessions while keeping the server process alive.
    fn unload_idle(&self);

    fn status(&self) -> BackendStatus;
}
