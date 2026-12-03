//! CLI entrypoint for `umeko-local`:
//! - `serve`   : run local HTTP + MCP TTS server (with OS lock & two-stage idle reclamation)
//! - `ensure`  : silent on-demand daemon launcher for Desktop Agents / Skills (prints JSON `{url, mcp_url, token, pid}`)
//! - `pull`    : pull voices / base / language packs from internal OBS `manifest.json` with resume + SHA256
//! - `clone`   : generate a reference voice pack from local audio and text
//! - `synth`   : one-shot CLI synthesis directly to a WAV file
//! - `inspect` : inspect & verify any `.gsvpack` / `.refpack` / directory against SPEC v1
//! - `stop`    : stop the running local daemon

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use chrono::Utc;
use clap::{Parser, Subcommand};
use tokio::net::TcpListener;
use tracing::{info, Level};

use umeko_local::audio::{encode_pcm16_wav, truncate_to_max_sec};
use umeko_local::config::{default_data_dir, BackendKind, EngineConfig};
use umeko_local::pack::{ObsDownloader, PackContainer, RefCache, VoiceMeta, VoiceRegistry};
use umeko_local::reference::{clone_voice, CloneRequest};
use umeko_local::runtime::{
    read_runtime_info, spawn_detached_daemon, stop_pid, InstanceLock, RuntimeInfo,
};
use umeko_local::server::build_router;
use umeko_local::server::schemas::TTSRequest;

#[derive(Parser, Debug)]
#[command(
    name = "umeko-local",
    version,
    about = "Pure single-binary offline CPU GPT-SoVITS (v2 / v2ProPlus) server compatible with umeko-tts-server"
)]
struct Cli {
    /// Local cache/data directory (voices/, base/, langs/, runtime.json)
    #[arg(long, env = "TTS_DATA_DIR", global = true)]
    data_dir: Option<PathBuf>,

    /// Internal OBS base URL for on-demand pull
    #[arg(long, env = "UMEKO_OBS_URL", global = true)]
    obs_url: Option<String>,

    /// Log level (error, warn, info, debug)
    #[arg(long, env = "UMEKO_LOG_LEVEL", default_value = "info", global = true)]
    log_level: String,

    /// Optional log file path (used by background daemon to avoid inheriting console/pipe handles)
    #[arg(long, global = true)]
    log_file: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Start the local HTTP (/tts, /v1/jobs, /v1/voices) + MCP (/mcp) daemon
    Serve {
        #[arg(long, env = "TTS_HOST", default_value = "127.0.0.1")]
        host: String,
        #[arg(long, env = "TTS_PORT", default_value_t = 19880)]
        port: u16,
        #[arg(long, env = "TTS_BACKEND", default_value = "onnx")]
        backend: String,
        #[arg(long, env = "UMEKO_TTS_API_KEY")]
        api_token: Option<String>,
        /// Disable API token auth (useful for trusted loopback-only local setups)
        #[arg(long, default_value_t = false)]
        no_auth: bool,
        #[arg(long, env = "TTS_CPU_THREADS", default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = true)]
        low_priority: bool,
        /// Stage-1 idle timeout (seconds) to unload heavy ORT sessions (0 = disabled)
        #[arg(long, env = "UMEKO_IDLE_UNLOAD_SECS", default_value_t = 180)]
        idle_unload_secs: u64,
        /// Stage-2 idle timeout (seconds) to exit daemon cleanly (0 = disabled)
        #[arg(long, env = "UMEKO_IDLE_EXIT_SECS", default_value_t = 900)]
        idle_exit_secs: u64,
        #[arg(long, env = "UMEKO_TTS_BASE_URL", default_value = "")]
        base_path: String,
    },

    /// Silently ensure the local background daemon is running (no popup window) and print JSON connection info
    Ensure {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to bind (`0` picks a free ephemeral port)
        #[arg(long, default_value_t = 19880)]
        port: u16,
        #[arg(long, default_value = "onnx")]
        backend: String,
        #[arg(long, default_value_t = false)]
        no_auth: bool,
        #[arg(long, default_value_t = 180)]
        idle_unload_secs: u64,
        #[arg(long, default_value_t = 900)]
        idle_exit_secs: u64,
        #[arg(long, default_value_t = 15)]
        wait_secs: u64,
    },

    /// Pull voice packs, Chinese BERT base, and language packs from internal OBS manifest.json
    Pull {
        /// Voice names or slugs to pull (e.g. mambo narrator_female). Omit with --all to pull all voices.
        voices: Vec<String>,
        #[arg(long, default_value_t = false)]
        all: bool,
        /// Language packs to pull (e.g. --lang zh --lang en --lang ja)
        #[arg(long = "lang")]
        langs: Vec<String>,
        /// Also pull Chinese RoBERTa INT8 base pack
        #[arg(long, default_value_t = true)]
        with_bert_zh: bool,
    },

    /// Encode a 3–10 second reference WAV and its transcript into a .refpack
    Clone {
        /// Reference PCM or float WAV file
        #[arg(long)]
        reference: PathBuf,
        /// Transcript of the reference recording
        #[arg(long)]
        ref_text: String,
        #[arg(long, value_parser = ["zh", "en", "ja", "ko", "yue"])]
        ref_lang: String,
        /// Shared .gsvpack used to synthesize with the new voice
        #[arg(long)]
        base_pack: PathBuf,
        /// Reference encoder .clonepack for the selected shared base
        #[arg(long)]
        encoder_pack: PathBuf,
        /// Destination .refpack. The filename stem is the voice slug
        #[arg(long, short)]
        output: PathBuf,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },

    /// One-shot CLI synthesis directly to a WAV file
    Synth {
        #[arg(long)]
        text: String,
        #[arg(long)]
        voice: Option<String>,
        #[arg(long, default_value = "zh")]
        lang: String,
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
        #[arg(long, default_value_t = 15)]
        top_k: i32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 1.0)]
        temperature: f32,
        #[arg(long, default_value_t = 30.0)]
        max_sec: f32,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value = "onnx")]
        backend: String,
        #[arg(short, long, default_value = "output.wav")]
        output: PathBuf,
    },

    /// Inspect and verify a `.gsvpack`, `.refpack`, or unpacked voice directory against SPEC v1
    Inspect {
        path: PathBuf,
        #[arg(long, default_value_t = false)]
        verify_sha256: bool,
    },

    /// Stop the currently running background daemon recorded in runtime.json
    Stop,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    init_logging(&cli.log_level, cli.log_file.as_deref());
    let data_dir = cli.data_dir.unwrap_or_else(default_data_dir);

    match cli.command {
        Commands::Serve {
            host,
            port,
            backend,
            api_token,
            no_auth,
            threads,
            low_priority,
            idle_unload_secs,
            idle_exit_secs,
            base_path,
        } => {
            let backend_kind = BackendKind::parse(&backend).map_err(anyhow::Error::msg)?;
            let config = EngineConfig {
                host: host.clone(),
                port,
                data_dir: data_dir.clone(),
                obs_base_url: cli.obs_url,
                backend: backend_kind,
                api_token,
                auth_required: !no_auth,
                cpu_threads: threads,
                low_priority,
                idle_unload_secs,
                idle_exit_secs,
                base_path,
                ..EngineConfig::default()
            };

            let lock = InstanceLock::acquire(&config.data_dir)?;
            let state = umeko_local::build_app_state(config.clone())?;

            let bind_addr = format!("{}:{}", config.host, config.port);
            let listener = TcpListener::bind(&bind_addr)
                .await
                .with_context(|| format!("failed to bind {bind_addr}"))?;
            let actual: SocketAddr = listener.local_addr()?;

            let url = format!("http://{}:{}", actual.ip(), actual.port());
            let mcp_url = format!("{url}{}/mcp", state.base_path);
            let runtime_info = RuntimeInfo {
                pid: std::process::id(),
                host: actual.ip().to_string(),
                port: actual.port(),
                url: url.clone(),
                mcp_url: mcp_url.clone(),
                token: if config.auth_required {
                    state.api_token.clone()
                } else {
                    String::new()
                },
                backend: backend_kind.as_str().to_string(),
                started_at: Utc::now().to_rfc3339(),
            };
            lock.write_runtime_info(&runtime_info)?;

            state.idle.spawn_monitor(
                std::sync::Arc::clone(state.scheduler.backend()),
                config.idle_unload_secs,
                config.idle_exit_secs,
            );

            info!(
                "umeko-local listening on {} (backend={}, threads={}, voices={}, idle_unload={}s, idle_exit={}s)",
                url,
                backend_kind.as_str(),
                config.effective_threads(),
                state.registry.count(),
                config.idle_unload_secs,
                config.idle_exit_secs
            );

            let router = build_router(std::sync::Arc::clone(&state));
            let idle_ref = std::sync::Arc::clone(&state.idle);

            axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {
                            info!("received Ctrl-C, shutting down gracefully");
                        }
                        _ = idle_ref.wait_shutdown() => {
                            info!("idle exit timer reached, shutting down gracefully");
                        }
                    }
                })
                .await?;
            drop(lock);
        }

        Commands::Ensure {
            host,
            port,
            backend,
            no_auth,
            idle_unload_secs,
            idle_exit_secs,
            wait_secs,
        } => {
            if let Some(info) = probe_running_daemon(&data_dir).await {
                println!("{}", serde_json::to_string_pretty(&info)?);
                return Ok(());
            }

            let exe = std::env::current_exe().context("cannot determine current executable path")?;
            let mut args = vec![
                "serve".to_string(),
                "--data-dir".to_string(),
                data_dir.display().to_string(),
                "--host".to_string(),
                host,
                "--port".to_string(),
                port.to_string(),
                "--backend".to_string(),
                backend,
                "--idle-unload-secs".to_string(),
                idle_unload_secs.to_string(),
                "--idle-exit-secs".to_string(),
                idle_exit_secs.to_string(),
            ];
            if no_auth {
                args.push("--no-auth".to_string());
            }
            if let Some(ref obs) = cli.obs_url {
                args.push("--obs-url".to_string());
                args.push(obs.clone());
            }

            let _pid = spawn_detached_daemon(&exe, &args, &data_dir.join("logs"))?;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(wait_secs.max(3));
            while tokio::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(120)).await;
                if let Some(info) = probe_running_daemon(&data_dir).await {
                    println!("{}", serde_json::to_string_pretty(&info)?);
                    return Ok(());
                }
            }
            bail!(
                "timed out waiting for background daemon after {}s (check {}/logs/daemon.log)",
                wait_secs,
                data_dir.display()
            );
        }

        Commands::Pull {
            voices,
            all,
            langs,
            with_bert_zh,
        } => {
            let obs_url = cli
                .obs_url
                .ok_or_else(|| anyhow::anyhow!("请通过 --obs-url 或环境变量 UMEKO_OBS_URL 指定内网 OBS 地址"))?;
            let downloader = ObsDownloader::new(obs_url, &data_dir)?;
            let manifest = downloader.fetch_manifest().await?;

            if with_bert_zh && manifest.base.contains_key("bert_zh") {
                downloader.ensure_base(&manifest, "bert_zh").await?;
            }
            if manifest.base.contains_key("symbols_v2") {
                let sym_path = downloader.ensure_base(&manifest, "symbols_v2").await?;
                let raw = std::fs::read_to_string(&sym_path)?;
                umeko_local::symbols::verify_symbols_json(&raw)
                    .map_err(anyhow::Error::msg)?;
            }
            for l in &langs {
                downloader.ensure_lang(&manifest, l).await?;
            }

            let target_voices: Vec<String> = if all {
                manifest.voices.keys().cloned().collect()
            } else {
                voices
            };
            for v in &target_voices {
                downloader.ensure_voice(&manifest, v).await?;
            }

            let reg = VoiceRegistry::new(&data_dir)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "status": "ok",
                    "data_dir": data_dir,
                    "voices_installed": reg.count(),
                    "default_voice": reg.default_voice_name(),
                }))?
            );
        }

        Commands::Clone {
            reference,
            ref_text,
            ref_lang,
            base_pack,
            encoder_pack,
            output,
            name,
            threads,
        } => {
            let config = EngineConfig {
                cpu_threads: threads,
                ..EngineConfig::default()
            };
            clone_voice(CloneRequest {
                reference: &reference,
                reference_text: &ref_text,
                reference_language: &ref_lang,
                encoder_pack: &encoder_pack,
                base_pack: &base_pack,
                output: &output,
                name: name.as_deref(),
                data_dir: &data_dir,
                threads: config.effective_threads(),
            })?;
            let bytes = std::fs::metadata(&output)?.len();
            println!("{}", serde_json::json!({"output": output, "bytes": bytes}));
        }

        Commands::Synth {
            text,
            voice,
            lang,
            speed,
            top_k,
            top_p,
            temperature,
            max_sec,
            seed,
            backend,
            output,
        } => {
            let backend_kind = BackendKind::parse(&backend).map_err(anyhow::Error::msg)?;
            let cfg = EngineConfig {
                data_dir,
                backend: backend_kind,
                ..EngineConfig::default()
            };
            let state = umeko_local::build_app_state(cfg)?;
            let req = TTSRequest {
                text,
                text_lang: lang,
                speed_factor: speed,
                top_k,
                top_p,
                temperature,
                cut_punc: String::new(),
                max_sec,
                voice: voice.clone(),
                seed,
            };
            let params = req
                .validate_and_normalize(state.config.max_text_chars, &state.lang_packs)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            let resolved = state
                .registry
                .resolve(voice.as_deref())
                .ok_or_else(|| anyhow::anyhow!("未找到目标音色，请先安装音色包到 voices/ 目录"))?;

            let cancel = AtomicBool::new(false);
            let started = std::time::Instant::now();
            let res = state.scheduler.backend().synthesize(
                &resolved,
                &params,
                &cancel,
                Box::new(|_, _, _| {}),
            )?;
            let (samples, truncated) = truncate_to_max_sec(res.samples, res.sample_rate, params.max_sec);
            let wav = encode_pcm16_wav(&samples, res.sample_rate)?;
            std::fs::write(&output, &wav)?;
            let audio_secs = samples.len() as f64 / res.sample_rate as f64;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "voice": resolved.meta.name,
                    "arch": resolved.meta.arch.as_str(),
                    "output": output,
                    "sample_rate": res.sample_rate,
                    "audio_seconds": (audio_secs * 1000.0).round() / 1000.0,
                    "truncated": truncated,
                    "inference_ms": started.elapsed().as_millis(),
                }))?
            );
        }

        Commands::Inspect {
            path,
            verify_sha256,
        } => {
            let container = PackContainer::open(&path)?;
            let meta: VoiceMeta = serde_json::from_str(&container.read_utf8("voice.json")?)?;
            let ref_info = if container.has_entry("ref_cache.bin") {
                let cache = RefCache::from_bytes(container.read_entry("ref_cache.bin")?.as_ref())?;
                Some(serde_json::json!({
                    "ref_phones_len": cache.ref_phones.len(),
                    "bert_dim": cache.bert_dim,
                    "prompt_sem_len": cache.prompt_semantic.len(),
                    "ge_dim": cache.ge.len(),
                }))
            } else {
                None
            };
            if verify_sha256 {
                for (name, expected) in &meta.sha256 {
                    if container.has_entry(name) {
                        let actual = umeko_local::pack::sha256_hex(
                            container.read_entry(name)?.as_ref(),
                        );
                        if !actual.eq_ignore_ascii_case(expected) {
                            bail!("SHA256 mismatch on {name}: expected {expected}, got {actual}");
                        }
                    }
                }
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "path": path,
                    "single_file_mmap": container.is_single_file(),
                    "entries": container.list_entries(),
                    "voice": meta,
                    "ref_cache": ref_info,
                    "sha256_verified": verify_sha256,
                }))?
            );
        }

        Commands::Stop => {
            let Some(info) = read_runtime_info(&data_dir) else {
                println!("no running daemon recorded in {}", data_dir.display());
                return Ok(());
            };
            match stop_pid(info.pid) {
                Ok(()) => println!("stopped umeko-local daemon (pid={})", info.pid),
                Err(_) => println!("cleaned up stale daemon state (pid={})", info.pid),
            }
            let _ = std::fs::remove_file(data_dir.join("runtime.json"));
        }
    }
    Ok(())
}

async fn probe_running_daemon(data_dir: &PathBuf) -> Option<RuntimeInfo> {
    let info = read_runtime_info(data_dir)?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(250))
        .build()
        .ok()?;
    let url = format!("{}/healthz", info.url);
    let resp = client.get(&url).send().await.ok()?;
    if resp.status().is_success() {
        Some(info)
    } else {
        None
    }
}

fn init_logging(level: &str, log_file: Option<&std::path::Path>) {
    let lvl = match level.to_ascii_lowercase().as_str() {
        "error" => Level::ERROR,
        "warn" => Level::WARN,
        "debug" => Level::DEBUG,
        "trace" => Level::TRACE,
        _ => Level::INFO,
    };
    if let Some(path) = log_file {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = tracing_subscriber::fmt()
                .with_max_level(lvl)
                .with_target(false)
                .with_ansi(false)
                .with_writer(std::sync::Mutex::new(file))
                .try_init();
            return;
        }
    }
    let _ = tracing_subscriber::fmt()
        .with_max_level(lvl)
        .with_target(false)
        .try_init();
}
