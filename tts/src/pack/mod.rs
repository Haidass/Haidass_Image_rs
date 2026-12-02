//! Voice pack discovery, metadata (`voice.json`), shared `base_pack` resolution, and SHA256 verification.

pub mod container;
pub mod manifest;
pub mod ref_cache;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::{info, warn};

pub use container::{write_stored_pack, EntryBytes, PackContainer};
pub use manifest::{ObsDownloader, ObsManifest};
pub use ref_cache::RefCache;

pub const REQUIRED_MODEL_FILES: [&str; 4] = [
    "t2s_encoder.onnx",
    "t2s_fsdec.onnx",
    "t2s_sdec.onnx",
    "vits.onnx",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoiceArch {
    #[serde(rename = "v2")]
    V2,
    #[serde(rename = "v2Pro")]
    V2Pro,
    #[serde(rename = "v2ProPlus")]
    V2ProPlus,
}

impl Default for VoiceArch {
    fn default() -> Self {
        VoiceArch::V2
    }
}

impl VoiceArch {
    pub fn as_str(&self) -> &'static str {
        match self {
            VoiceArch::V2 => "v2",
            VoiceArch::V2Pro => "v2Pro",
            VoiceArch::V2ProPlus => "v2ProPlus",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceMeta {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub slug: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub ref_text: String,
    #[serde(default = "default_ref_lang")]
    pub ref_lang: String,
    #[serde(default)]
    pub is_default: bool,
    #[serde(default)]
    pub is_base_only: bool,
    #[serde(default)]
    pub base_pack: Option<String>,
    #[serde(default)]
    pub arch: VoiceArch,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_semantic_hz")]
    pub semantic_hz: u32,
    #[serde(default = "default_eos_token")]
    pub eos_token: i64,
    #[serde(default = "default_t2s_layers")]
    pub t2s_num_layers: usize,
    #[serde(default = "default_t2s_hidden")]
    pub t2s_hidden_dim: usize,
    #[serde(default = "default_ge_dim")]
    pub ge_dim: usize,
    #[serde(default = "default_noise_scale")]
    pub default_noise_scale: f32,
    #[serde(default = "default_rep_penalty")]
    pub default_repetition_penalty: f32,
    #[serde(default)]
    pub quantization: HashMap<String, String>,
    #[serde(default)]
    pub sha256: HashMap<String, String>,
}

fn default_schema_version() -> u32 {
    1
}
fn default_ref_lang() -> String {
    "zh".to_string()
}
fn default_sample_rate() -> u32 {
    32000
}
fn default_semantic_hz() -> u32 {
    50
}
fn default_eos_token() -> i64 {
    1024
}
fn default_t2s_layers() -> usize {
    24
}
fn default_t2s_hidden() -> usize {
    512
}
fn default_ge_dim() -> usize {
    512
}
fn default_noise_scale() -> f32 {
    0.5
}
fn default_rep_penalty() -> f32 {
    1.35
}

/// Resolved voice pack combining a voice's own container (`ref_cache.bin`, `voice.json`)
/// with either itself or a shared `base_pack` container (for `.refpack` presets).
#[derive(Debug, Clone)]
pub struct ResolvedVoice {
    pub meta: VoiceMeta,
    pub voice_pack: PackContainer,
    pub model_pack: PackContainer,
}

impl ResolvedVoice {
    pub fn load_ref_cache(&self) -> Result<RefCache> {
        let bytes = self
            .voice_pack
            .read_entry("ref_cache.bin")
            .with_context(|| format!("voice {:?} missing ref_cache.bin", self.meta.name))?;
        let cache = RefCache::from_bytes(bytes.as_ref())?;
        ensure!(
            cache.ge.len() == self.meta.ge_dim,
            "voice {:?} ge_dim mismatch: voice.json says {}, ref_cache.bin has {}",
            self.meta.name,
            self.meta.ge_dim,
            cache.ge.len()
        );
        Ok(cache)
    }

    pub fn model_pack_key(&self) -> PathBuf {
        self.model_pack.source_path().to_path_buf()
    }

    pub fn verify_integrity(&self) -> Result<()> {
        for (name, expected_hex) in &self.meta.sha256 {
            let container = if self.voice_pack.has_entry(name) {
                &self.voice_pack
            } else if self.model_pack.has_entry(name) {
                &self.model_pack
            } else {
                bail!("integrity check failed: missing entry {name:?}");
            };
            let bytes = container.read_entry(name)?;
            let actual = sha256_hex(bytes.as_ref());
            ensure!(
                actual.eq_ignore_ascii_case(expected_hex),
                "SHA256 mismatch for {name:?}: expected {expected_hex}, got {actual}"
            );
        }
        Ok(())
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

/// Thread-safe local registry scanning `<data_dir>/voices/` for `.gsvpack`, `.refpack`, and unpacked directories.
pub struct VoiceRegistry {
    data_dir: PathBuf,
    inner: RwLock<RegistryState>,
}

#[derive(Default)]
struct RegistryState {
    default_voice: Option<String>,
    voices: HashMap<String, ResolvedVoice>,
    slug_to_name: HashMap<String, String>,
    base_packs: HashMap<String, PackContainer>,
}

impl VoiceRegistry {
    pub fn new(data_dir: impl AsRef<Path>) -> Result<Self> {
        let reg = Self {
            data_dir: data_dir.as_ref().to_path_buf(),
            inner: RwLock::new(RegistryState::default()),
        };
        reg.reload()?;
        Ok(reg)
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn voices_dir(&self) -> PathBuf {
        self.data_dir.join("voices")
    }

    /// Re-scan `<data_dir>/voices/` and rebuild the in-memory index.
    pub fn reload(&self) -> Result<()> {
        let voices_dir = self.voices_dir();
        if !voices_dir.is_dir() {
            let mut guard = self.inner.write().unwrap();
            *guard = RegistryState::default();
            return Ok(());
        }

        // Pass 1: discover all candidate containers (single-file packs and directories).
        let mut raw_packs: Vec<(String, VoiceMeta, PackContainer)> = Vec::new();
        let mut base_packs: HashMap<String, PackContainer> = HashMap::new();

        for entry in std::fs::read_dir(&voices_dir)
            .with_context(|| format!("failed to scan {}", voices_dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            let file_name = entry.file_name().to_string_lossy().to_string();
            if file_name.starts_with('.') || file_name.ends_with(".part") {
                continue;
            }
            let is_supported = path.is_dir()
                || file_name.ends_with(".gsvpack")
                || file_name.ends_with(".refpack");
            if !is_supported {
                continue;
            }
            let container = match PackContainer::open(&path) {
                Ok(c) => c,
                Err(e) => {
                    warn!("skipping unreadable voice pack {}: {e}", path.display());
                    continue;
                }
            };
            if !container.has_entry("voice.json") {
                warn!("skipping {} (missing voice.json)", path.display());
                continue;
            }
            let raw_meta = match container.read_utf8("voice.json") {
                Ok(s) => s,
                Err(e) => {
                    warn!("skipping {} (unreadable voice.json): {e}", path.display());
                    continue;
                }
            };
            let mut meta: VoiceMeta = match serde_json::from_str(&raw_meta) {
                Ok(m) => m,
                Err(e) => {
                    warn!("skipping {} (invalid voice.json): {e}", path.display());
                    continue;
                }
            };
            let inferred_slug = file_name
                .trim_end_matches(".gsvpack")
                .trim_end_matches(".refpack")
                .to_string();
            if meta.slug.is_empty() {
                meta.slug = inferred_slug.clone();
            }

            let has_all_models = REQUIRED_MODEL_FILES
                .iter()
                .all(|f| container.has_entry(f));
            if has_all_models {
                base_packs.insert(meta.slug.clone(), container.clone());
                base_packs.insert(inferred_slug.clone(), container.clone());
            }
            raw_packs.push((inferred_slug, meta, container));
        }

        // Pass 2: resolve voice packs (including `.refpack` -> `base_pack` links).
        let mut state = RegistryState {
            base_packs: base_packs.clone(),
            ..Default::default()
        };

        for (slug, meta, container) in raw_packs {
            if meta.is_base_only {
                info!("indexed shared base pack: {}", meta.slug);
                continue;
            }
            let model_pack = if let Some(ref base_ref) = meta.base_pack {
                let normalized = base_ref
                    .trim_start_matches("voices/")
                    .trim_end_matches(".gsvpack");
                match base_packs.get(normalized).or_else(|| base_packs.get(base_ref)) {
                    Some(bp) => bp.clone(),
                    None => {
                        warn!(
                            "voice {:?} requires base_pack {:?}, which is not installed locally",
                            meta.name, base_ref
                        );
                        continue;
                    }
                }
            } else {
                container.clone()
            };

            if meta.is_default && state.default_voice.is_none() {
                state.default_voice = Some(meta.name.clone());
            }
            state.slug_to_name.insert(meta.slug.clone(), meta.name.clone());
            state.slug_to_name.insert(slug, meta.name.clone());
            state.voices.insert(
                meta.name.clone(),
                ResolvedVoice {
                    meta,
                    voice_pack: container,
                    model_pack,
                },
            );
        }

        if state.default_voice.is_none() {
            let mut names: Vec<_> = state.voices.keys().cloned().collect();
            names.sort();
            state.default_voice = names.into_iter().next();
        }

        info!(
            "loaded {} voices ({} base packs), default={:?}",
            state.voices.len(),
            state.base_packs.len(),
            state.default_voice
        );
        let mut guard = self.inner.write().unwrap();
        *guard = state;
        Ok(())
    }

    pub fn is_complete(voice: &ResolvedVoice) -> bool {
        voice.voice_pack.has_entry("ref_cache.bin")
            && REQUIRED_MODEL_FILES
                .iter()
                .all(|f| voice.model_pack.has_entry(f))
    }

    pub fn default_voice_name(&self) -> Option<String> {
        self.inner.read().unwrap().default_voice.clone()
    }

    pub fn resolve(&self, requested: Option<&str>) -> Option<ResolvedVoice> {
        let guard = self.inner.read().unwrap();
        let target = match requested.map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) => name.to_string(),
            None => guard.default_voice.clone()?,
        };
        if let Some(v) = guard.voices.get(&target) {
            return Some(v.clone());
        }
        if let Some(canonical) = guard.slug_to_name.get(&target) {
            return guard.voices.get(canonical).cloned();
        }
        None
    }

    pub fn list(&self) -> Vec<(ResolvedVoice, bool)> {
        let guard = self.inner.read().unwrap();
        let mut out: Vec<_> = guard
            .voices
            .values()
            .map(|v| {
                let is_def = guard.default_voice.as_deref() == Some(v.meta.name.as_str());
                (v.clone(), is_def)
            })
            .collect();
        out.sort_by(|a, b| a.0.meta.name.cmp(&b.0.meta.name));
        out
    }

    pub fn count(&self) -> usize {
        self.inner.read().unwrap().voices.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn resolves_standalone_gsvpack_and_shared_base_refpack() {
        let dir = tempdir().unwrap();
        let voices_dir = dir.path().join("voices");
        std::fs::create_dir_all(&voices_dir).unwrap();

        let ref_bytes = RefCache {
            ref_phones: vec![1, 2, 3],
            bert_dim: 1024,
            ref_bert: vec![0.0; 1024 * 3],
            prompt_semantic: vec![10, 20],
            ge: vec![0.1; 512],
            flags: 0,
        }
        .to_bytes()
        .unwrap();

        // 1. Standalone v2 voice pack
        let mambo_meta = serde_json::json!({
            "schema_version": 1,
            "name": "曼波",
            "slug": "mambo",
            "ref_lang": "zh",
            "is_default": true,
            "arch": "v2",
            "ge_dim": 512
        });
        write_stored_pack(
            voices_dir.join("mambo.gsvpack"),
            &[
                ("voice.json", mambo_meta.to_string().as_bytes()),
                ("ref_cache.bin", &ref_bytes),
                ("t2s_encoder.onnx", b"fake-enc"),
                ("t2s_fsdec.onnx", b"fake-fs"),
                ("t2s_sdec.onnx", b"fake-sd"),
                ("vits.onnx", b"fake-vits"),
            ],
        )
        .unwrap();

        // 2. Shared v2ProPlus base pack + lightweight refpack
        let base_meta = serde_json::json!({
            "schema_version": 1,
            "name": "base-v2proplus",
            "slug": "base-v2proplus",
            "is_base_only": true,
            "arch": "v2ProPlus",
            "ge_dim": 512
        });
        write_stored_pack(
            voices_dir.join("base-v2proplus.gsvpack"),
            &[
                ("voice.json", base_meta.to_string().as_bytes()),
                ("t2s_encoder.onnx", b"pro-enc"),
                ("t2s_fsdec.onnx", b"pro-fs"),
                ("t2s_sdec.onnx", b"pro-sd"),
                ("vits.onnx", b"pro-vits"),
            ],
        )
        .unwrap();

        let narrator_meta = serde_json::json!({
            "schema_version": 1,
            "name": "播音女声",
            "slug": "narrator_female",
            "ref_lang": "zh",
            "base_pack": "base-v2proplus",
            "arch": "v2ProPlus",
            "ge_dim": 512
        });
        write_stored_pack(
            voices_dir.join("narrator_female.refpack"),
            &[
                ("voice.json", narrator_meta.to_string().as_bytes()),
                ("ref_cache.bin", &ref_bytes),
            ],
        )
        .unwrap();

        let reg = VoiceRegistry::new(dir.path()).unwrap();
        assert_eq!(reg.count(), 2);
        assert_eq!(reg.default_voice_name().as_deref(), Some("曼波"));

        let narrator = reg.resolve(Some("播音女声")).unwrap();
        assert!(VoiceRegistry::is_complete(&narrator));
        assert_eq!(narrator.meta.arch, VoiceArch::V2ProPlus);
        assert_eq!(narrator.load_ref_cache().unwrap().ge.len(), 512);
        assert_eq!(
            narrator.model_pack.read_entry("vits.onnx").unwrap().as_ref(),
            b"pro-vits"
        );
    }
}
