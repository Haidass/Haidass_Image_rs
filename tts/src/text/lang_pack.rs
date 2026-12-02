//! Pluggable OBS Language Pack loader (`<data_dir>/langs/lang-<code >.gsvpack` or dir).
//!
//! Enables extending supported languages and updating G2P dictionaries/rules directly from OBS
//! without recompiling the pure Rust binary (SPEC v1 §7).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::pack::PackContainer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LangManifest {
    #[serde(default = "default_schema")]
    pub schema_version: u32,
    pub lang: String,
    #[serde(default)]
    pub version: String,
    #[serde(default = "default_engine")]
    pub engine: String,
    #[serde(default)]
    pub files: HashMap<String, String>,
}

fn default_schema() -> u32 {
    1
}
fn default_engine() -> String {
    "dict_rules".to_string()
}

#[derive(Debug, Clone)]
pub struct LoadedLangPack {
    pub manifest: LangManifest,
    pub container: PackContainer,
    /// Optional word/character -> space-separated phoneme (or kana/pinyin) lookup table from `dict.tsv`.
    pub dict: HashMap<String, Vec<String>>,
}

pub struct LangPackRegistry {
    langs_dir: PathBuf,
    packs: RwLock<HashMap<String, LoadedLangPack>>,
}

impl LangPackRegistry {
    pub fn new(data_dir: impl AsRef<Path>) -> Self {
        let reg = Self {
            langs_dir: data_dir.as_ref().join("langs"),
            packs: RwLock::new(HashMap::new()),
        };
        if let Err(e) = reg.reload() {
            warn!("failed to scan language packs: {e}");
        }
        reg
    }

    pub fn reload(&self) -> Result<()> {
        if !self.langs_dir.is_dir() {
            return Ok(());
        }
        let mut loaded = HashMap::new();
        for entry in std::fs::read_dir(&self.langs_dir)
            .with_context(|| format!("failed to read {}", self.langs_dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.starts_with('.') || fname.ends_with(".part") {
                continue;
            }
            if !path.is_dir() && !fname.ends_with(".gsvpack") {
                continue;
            }
            let container = match PackContainer::open(&path) {
                Ok(c) => c,
                Err(e) => {
                    warn!("skipping unreadable language pack {}: {e}", path.display());
                    continue;
                }
            };
            if !container.has_entry("lang_manifest.json") {
                continue;
            }
            let raw = match container.read_utf8("lang_manifest.json") {
                Ok(s) => s,
                Err(e) => {
                    warn!("skipping {} (bad lang_manifest.json): {e}", path.display());
                    continue;
                }
            };
            let manifest: LangManifest = match serde_json::from_str(&raw) {
                Ok(m) => m,
                Err(e) => {
                    warn!("skipping {} (invalid lang_manifest.json): {e}", path.display());
                    continue;
                }
            };
            let dict = load_optional_tsv(&container, manifest.files.get("dict").map(String::as_str));
            let lang_key = manifest.lang.trim().to_ascii_lowercase();
            info!(
                "loaded language pack {:?} (engine={}, dict_entries={})",
                lang_key,
                manifest.engine,
                dict.len()
            );
            loaded.insert(
                lang_key,
                LoadedLangPack {
                    manifest,
                    container,
                    dict,
                },
            );
        }
        *self.packs.write().unwrap() = loaded;
        Ok(())
    }

    pub fn get(&self, lang: &str) -> Option<LoadedLangPack> {
        self.packs
            .read()
            .unwrap()
            .get(&lang.to_ascii_lowercase())
            .cloned()
    }

    pub fn list_langs(&self) -> Vec<String> {
        let mut keys: Vec<_> = self.packs.read().unwrap().keys().cloned().collect();
        keys.sort();
        keys
    }
}

fn load_optional_tsv(container: &PackContainer, explicit: Option<&str>) -> HashMap<String, Vec<String>> {
    let entry_name = explicit.unwrap_or("dict.tsv");
    let mut map = HashMap::new();
    if !container.has_entry(entry_name) {
        return map;
    }
    if let Ok(content) = container.read_utf8(entry_name) {
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('\t').or_else(|| line.split_once("  ")) else {
                continue;
            };
            let key = k.trim();
            let vals: Vec<String> = v
                .split_whitespace()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !key.is_empty() && !vals.is_empty() {
                map.insert(key.to_string(), vals);
            }
        }
    }
    map
}
