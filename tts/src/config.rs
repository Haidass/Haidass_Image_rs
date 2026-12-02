//! Runtime configuration compatible with `umeko-tts-server` env vars plus local desktop daemon controls.

use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Onnx,
    Mock,
}

impl BackendKind {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "onnx" | "gsv" | "auto" => Ok(BackendKind::Onnx),
            "mock" => Ok(BackendKind::Mock),
            other => Err(format!(
                "unsupported backend {other:?}, expected one of: onnx, gsv, auto, mock"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Onnx => "gpt-sovits-onnx",
            BackendKind::Mock => "mock",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Listen host (defaults to loopback `127.0.0.1` for desktop local safety).
    pub host: String,
    /// Listen port (`0` means OS-assigned ephemeral port recorded in `runtime.json`).
    pub port: u16,
    /// Local data/cache directory (`base/`, `langs/`, `voices/`, `runtime.json`).
    pub data_dir: PathBuf,
    /// Optional internal OBS base URL for on-demand auto-pull (e.g. `https://obs.corp.local/tts`).
    pub obs_base_url: Option<String>,
    /// Inference backend (`onnx` or `mock`).
    pub backend: BackendKind,
    /// Optional explicit API token; if `None` and `auth_required` is true, auto-generates per-user token.
    pub api_token: Option<String>,
    /// Whether HTTP/MCP calls require `Authorization: Bearer <token>` (or `X-API-Key`).
    pub auth_required: bool,
    /// Intra-op CPU thread budget (`0` = auto `clamp(physical_cores / 2, 2, 6)`).
    pub cpu_threads: usize,
    /// Lower worker thread priority to avoid starving desktop apps.
    pub low_priority: bool,
    /// Max queued synthesis jobs before returning 429.
    pub max_queue: usize,
    /// Max characters per synthesis request.
    pub max_text_chars: usize,
    /// Result retention seconds in memory for `/v1/jobs`.
    pub result_ttl_secs: u64,
    /// Total result audio memory budget in MiB.
    pub result_max_mb: usize,
    /// Stage-1 idle timeout: unload heavy ORT sessions (BERT/T2S/VITS) while keeping daemon warm (<15MB RAM).
    /// `0` disables stage-1 unload.
    pub idle_unload_secs: u64,
    /// Stage-2 idle timeout: gracefully exit daemon to release 100% RAM.
    /// `0` disables auto-exit.
    pub idle_exit_secs: u64,
    /// Optional public base path prefix (compatible with `UMEKO_TTS_BASE_URL`).
    pub base_path: String,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 19880,
            data_dir: default_data_dir(),
            obs_base_url: None,
            backend: BackendKind::Onnx,
            api_token: None,
            auth_required: true,
            cpu_threads: 0,
            low_priority: true,
            max_queue: 32,
            max_text_chars: 4000,
            result_ttl_secs: 600,
            result_max_mb: 64,
            idle_unload_secs: 180,
            idle_exit_secs: 900,
            base_path: String::new(),
        }
    }
}

impl EngineConfig {
    pub fn effective_threads(&self) -> usize {
        if self.cpu_threads > 0 {
            return self.cpu_threads;
        }
        let physical = num_cpus::get_physical().max(1);
        (physical / 2).clamp(2, 6)
    }

    pub fn normalized_base_path(&self) -> String {
        let trimmed = self.base_path.trim().trim_end_matches('/');
        if trimmed.is_empty() || trimmed == "/" {
            String::new()
        } else if trimmed.starts_with('/') {
            trimmed.to_string()
        } else {
            format!("/{trimmed}")
        }
    }
}

pub fn default_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("TTS_DATA_DIR") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        return PathBuf::from(home).join(".umeko-tts");
    }
    PathBuf::from("./data")
}
