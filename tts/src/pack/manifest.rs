//! OBS `manifest.json` schema and resumable HTTP Range downloader with SHA256 verification and atomic commit.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use futures_util::StreamExt;
use reqwest::header::RANGE;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tracing::info;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObsArtifact {
    pub path: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObsVoiceEntry {
    pub slug: String,
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub ref_lang: String,
    #[serde(default)]
    pub is_default: bool,
    pub path: String,
    #[serde(default)]
    pub base_pack: Option<String>,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub sha256: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObsManifest {
    #[serde(default = "default_manifest_schema")]
    pub schema_version: u32,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub engines: HashMap<String, ObsArtifact>,
    #[serde(default)]
    pub base: HashMap<String, ObsArtifact>,
    #[serde(default)]
    pub langs: HashMap<String, ObsArtifact>,
    #[serde(default)]
    pub voices: HashMap<String, ObsVoiceEntry>,
}

fn default_manifest_schema() -> u32 {
    1
}

pub struct ObsDownloader {
    base_url: String,
    data_dir: PathBuf,
    client: reqwest::Client,
}

impl ObsDownloader {
    pub fn new(base_url: impl Into<String>, data_dir: impl Into<PathBuf>) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent("umeko-local/0.1.0")
            .connect_timeout(std::time::Duration::from_secs(15))
            .build()?;
        Ok(Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            data_dir: data_dir.into(),
            client,
        })
    }

    pub async fn fetch_manifest(&self) -> Result<ObsManifest> {
        let url = format!("{}/manifest.json", self.base_url);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("failed to fetch OBS manifest from {url}"))?
            .error_for_status()
            .with_context(|| format!("OBS manifest HTTP error from {url}"))?;
        let manifest: ObsManifest = resp.json().await.context("invalid OBS manifest.json")?;
        Ok(manifest)
    }

    /// Ensure a voice (and its shared `base_pack` if it is a `.refpack`) is present locally.
    pub async fn ensure_voice(&self, manifest: &ObsManifest, voice_or_slug: &str) -> Result<PathBuf> {
        let entry = manifest
            .voices
            .get(voice_or_slug)
            .or_else(|| {
                manifest
                    .voices
                    .values()
                    .find(|v| v.slug == voice_or_slug)
            })
            .ok_or_else(|| anyhow::anyhow!("voice {voice_or_slug:?} not found in OBS manifest"))?;

        if let Some(ref base_rel) = entry.base_pack {
            let base_sha = manifest
                .base
                .values()
                .find(|a| a.path == *base_rel)
                .map(|a| a.sha256.as_str())
                .unwrap_or("");
            self.download_artifact(base_rel, base_sha).await?;
        }
        self.download_artifact(&entry.path, &entry.sha256).await
    }

    /// Ensure a base artifact (e.g. `"bert_zh"` or `"symbols_v2"`) is present locally.
    pub async fn ensure_base(&self, manifest: &ObsManifest, key: &str) -> Result<PathBuf> {
        let art = manifest
            .base
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("base artifact {key:?} not found in OBS manifest"))?;
        self.download_artifact(&art.path, &art.sha256).await
    }

    /// Ensure a language pack (e.g. `"zh"`, `"en"`, `"ja"`) is present locally.
    pub async fn ensure_lang(&self, manifest: &ObsManifest, lang: &str) -> Result<PathBuf> {
        let art = manifest
            .langs
            .get(lang)
            .ok_or_else(|| anyhow::anyhow!("language pack {lang:?} not found in OBS manifest"))?;
        self.download_artifact(&art.path, &art.sha256).await
    }

    /// Download `<base_url>/<rel_path>` to `<data_dir>/<rel_path>` with HTTP Range resume,
    /// SHA256 verification, and atomic rename so partially downloaded files are never visible.
    pub async fn download_artifact(&self, rel_path: &str, expected_sha256: &str) -> Result<PathBuf> {
        let clean_rel = rel_path.trim_start_matches('/');
        ensure!(
            !clean_rel.contains(".."),
            "unsafe artifact path in manifest: {rel_path:?}"
        );
        let dest = self.data_dir.join(clean_rel);
        if dest.is_file() {
            if expected_sha256.is_empty() || verify_file_sha256(&dest, expected_sha256).await? {
                return Ok(dest);
            }
            info!("cached {} failed SHA256 check, re-downloading", dest.display());
        }

        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let part = dest.with_extension(format!(
            "{}.part",
            dest.extension()
                .and_then(|e| e.to_str())
                .unwrap_or("bin")
        ));
        let existing_len = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
        let url = format!("{}/{}", self.base_url, clean_rel);

        let mut req = self.client.get(&url);
        if existing_len > 0 {
            req = req.header(RANGE, format!("bytes={existing_len}-"));
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("failed to download {url}"))?;

        let status = resp.status();
        let append = status == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0;
        if !status.is_success() && status != reqwest::StatusCode::PARTIAL_CONTENT {
            bail!("OBS download {url} returned HTTP {status}");
        }

        let mut file = if append {
            tokio::fs::OpenOptions::new()
                .append(true)
                .open(&part)
                .await?
        } else {
            tokio::fs::File::create(&part).await?
        };

        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.with_context(|| format!("stream read failed for {url}"))?;
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        drop(file);

        if !expected_sha256.is_empty() {
            let ok = verify_file_sha256(&part, expected_sha256).await?;
            if !ok {
                let _ = tokio::fs::remove_file(&part).await;
                bail!("SHA256 verification failed for downloaded artifact {clean_rel}");
            }
        }

        tokio::fs::rename(&part, &dest)
            .await
            .with_context(|| format!("failed atomic rename to {}", dest.display()))?;
        info!("downloaded OBS artifact -> {}", dest.display());
        Ok(dest)
    }
}

pub async fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<bool> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    Ok(actual.eq_ignore_ascii_case(expected_hex.trim()))
}
