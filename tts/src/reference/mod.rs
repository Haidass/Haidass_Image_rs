//! Native reference audio encoding and SPEC v1 voice pack creation.

mod audio;

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use serde::Deserialize;

use crate::inference::bert::{BertEngine, BERT_DIM};
use crate::inference::{ort_err, shared_ort_env};
use crate::pack::container::write_stored_pack_to;
use crate::pack::{
    sha256_hex, PackContainer, RefCache, VoiceArch, VoiceMeta, REQUIRED_MODEL_FILES,
};
use crate::text::{lang_pack::LangPackRegistry, preprocess_segment};

#[derive(Deserialize)]
struct EncoderMeta {
    schema_version: u32,
    arch: VoiceArch,
    ge_dim: usize,
    sovits_sha256: String,
    filter_length: usize,
    hop_length: usize,
    win_length: usize,
    sha256: HashMap<String, String>,
}

#[derive(Deserialize)]
struct BaseMeta {
    #[serde(flatten)]
    voice: VoiceMeta,
    source_weight_sha256: HashMap<String, String>,
}

pub struct CloneRequest<'a> {
    pub reference: &'a Path,
    pub reference_text: &'a str,
    pub reference_language: &'a str,
    pub encoder_pack: &'a Path,
    pub base_pack: &'a Path,
    pub output: &'a Path,
    pub name: Option<&'a str>,
    pub data_dir: &'a Path,
    pub threads: usize,
}

pub fn clone_voice(request: CloneRequest<'_>) -> Result<()> {
    let output = request.output;
    ensure!(
        output.extension().and_then(|s| s.to_str()) == Some("refpack"),
        "output must end in .refpack"
    );
    let slug = output
        .file_stem()
        .and_then(|s| s.to_str())
        .context("invalid output filename")?;
    ensure!(
        valid_slug(slug),
        "use a lowercase ASCII voice slug in the output filename"
    );
    for path in [
        output.to_path_buf(),
        output.with_extension("gsvpack"),
        output.with_extension(""),
    ] {
        ensure!(
            path.symlink_metadata().is_err(),
            "voice destination already exists: {}",
            path.display()
        );
    }
    let name = request.name.unwrap_or(slug).trim();
    let text = request.reference_text.trim();
    ensure!(
        !name.is_empty() && (1..=256).contains(&text.chars().count()),
        "provide a nonempty name and a transcript of at most 256 characters"
    );
    ensure!(
        matches!(
            request.reference_language,
            "zh" | "en" | "ja" | "ko" | "yue"
        ),
        "unsupported reference language"
    );

    let (wav, rate) = audio::read_reference(request.reference)?;
    let base = PackContainer::open(request.base_pack).context("open shared voice base")?;
    let mut meta: BaseMeta = serde_json::from_str(&base.read_utf8("voice.json")?)
        .context("read shared base metadata and SoVITS source checksum")?;
    ensure!(
        meta.voice.schema_version == 1 && meta.voice.is_base_only && meta.voice.base_pack.is_none(),
        "--base-pack requires a shared SPEC v1 base"
    );
    ensure!(
        valid_slug(&meta.voice.slug) && meta.voice.slug != slug,
        "invalid or conflicting shared base slug"
    );
    let pack = PackContainer::open(request.encoder_pack).context("open reference encoder pack")?;
    let encoder: EncoderMeta = serde_json::from_str(&pack.read_utf8("clone.json")?)
        .context("read reference encoder metadata")?;
    ensure!(
        encoder.schema_version == 1
            && encoder.arch == meta.voice.arch
            && encoder.ge_dim == meta.voice.ge_dim
            && (1..=4096).contains(&encoder.ge_dim)
            && meta.source_weight_sha256.get("sovits_weights.pth") == Some(&encoder.sovits_sha256),
        "reference encoders do not match the shared base SoVITS checkpoint"
    );
    ensure!(
        (256..=8192).contains(&encoder.filter_length)
            && (1..=encoder.filter_length).contains(&encoder.win_length)
            && encoder.hop_length == 640
            && encoder.filter_length >= encoder.hop_length
            && meta.voice.sample_rate == 32000,
        "unsupported reference spectrum configuration"
    );
    for entry in REQUIRED_MODEL_FILES {
        let model = base.read_entry(entry)?;
        verify_hash(entry, model.as_ref(), &meta.voice.sha256)?;
    }

    let langs = LangPackRegistry::new(request.data_dir);
    let segment = preprocess_segment(text, request.reference_language, &langs);
    ensure!(
        !segment.phone_ids.is_empty(),
        "transcript produced no phonemes"
    );
    let mut bert = BertEngine::new(request.data_dir, request.threads);
    let ref_bert = bert.features_for_segment(&segment)?;
    ensure!(
        !segment.has_chinese() || bert.is_loaded(),
        "Chinese reference text requires the local BERT model"
    );
    drop(bert);

    let mut audio16 = audio::resample_semantic(&wav, rate);
    // The GPT-SoVITS frontend pads by 0.3 seconds at the model's 32 kHz rate.
    audio16.resize(audio16.len() + 9600, 0.0);
    let prompt_semantic = semantic_tokens(&pack, &encoder, audio16, request.threads)?;
    ensure!(
        !prompt_semantic.is_empty() && prompt_semantic.iter().all(|n| (0..1024).contains(n)),
        "invalid semantic token output"
    );

    let mut audio32 = audio::resample_style(&wav, rate, 32_000);
    let peak = audio32.iter().fold(0.0_f32, |peak, x| peak.max(x.abs()));
    if peak > 1.0 {
        for x in &mut audio32 {
            *x /= peak.min(2.0);
        }
    }
    let ge = style_vector(&pack, &encoder, &audio32, request.threads)?;
    ensure!(
        ge.len() == encoder.ge_dim && ge.iter().all(|x| x.is_finite()),
        "invalid style vector output"
    );
    let cache = RefCache {
        ref_phones: segment.phone_ids,
        bert_dim: BERT_DIM,
        ref_bert,
        prompt_semantic,
        ge,
        flags: 0,
    }
    .to_bytes()?;

    let voice = &mut meta.voice;
    voice.base_pack = Some(std::mem::replace(&mut voice.slug, slug.to_owned()));
    voice.name = name.to_owned();
    voice.description.clear();
    voice.ref_text = text.to_owned();
    voice.ref_lang = request.reference_language.to_owned();
    voice.is_default = false;
    voice.is_base_only = false;
    voice.sha256 = HashMap::from([("ref_cache.bin".to_owned(), sha256_hex(&cache))]);
    let mut description = serde_json::to_value(voice)?;
    description["voice_type"] = serde_json::json!("zero_shot_reference");
    let description = serde_json::to_vec_pretty(&description)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut staged = tempfile::NamedTempFile::new_in(parent)?;
    write_stored_pack_to(
        staged.as_file_mut(),
        &[("voice.json", &description), ("ref_cache.bin", &cache)],
    )?;
    staged.as_file().sync_all()?;
    publish_refpack(staged, output).with_context(|| format!("publish {}", output.display()))
}

fn publish_refpack(staged: tempfile::NamedTempFile, output: &Path) -> Result<()> {
    match staged.persist_noclobber(output) {
        Ok(_) => Ok(()),
        // Some removable volumes have neither exclusive rename nor hard links.
        // Reserve the name without clobbering, then atomically replace that reservation.
        Err(error) if error.error.kind() == ErrorKind::Unsupported => {
            let reservation = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)?;
            drop(reservation);
            if let Err(error) = error.file.persist(output) {
                let _ = std::fs::remove_file(output);
                return Err(error.error.into());
            }
            Ok(())
        }
        Err(error) => Err(error.error.into()),
    }
}

fn valid_slug(value: &str) -> bool {
    let mut bytes = value.bytes();
    let valid = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    bytes.next().is_some_and(valid) && bytes.all(|b| valid(b) || matches!(b, b'_' | b'-'))
}

fn verify_hash(name: &str, bytes: &[u8], expected: &HashMap<String, String>) -> Result<()> {
    ensure!(
        expected
            .get(name)
            .is_some_and(|hash| sha256_hex(bytes).eq_ignore_ascii_case(hash)),
        "missing or mismatched SHA-256 for {name}"
    );
    Ok(())
}

fn session(
    pack: &PackContainer,
    encoder: &EncoderMeta,
    model: &str,
    threads: usize,
) -> Result<Session> {
    let bytes = pack.read_entry(model)?;
    verify_hash(model, bytes.as_ref(), &encoder.sha256)?;
    Session::builder(shared_ort_env()?)
        .map_err(ort_err)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(ort_err)?
        .with_intra_threads(threads)
        .map_err(ort_err)?
        .with_inter_threads(1)
        .map_err(ort_err)?
        .commit_from_memory(bytes.as_ref())
        .map_err(ort_err)
        .with_context(|| format!("load reference model {model}"))
}

fn semantic_tokens(
    pack: &PackContainer,
    encoder: &EncoderMeta,
    audio: Vec<f32>,
    threads: usize,
) -> Result<Vec<i64>> {
    let audio = Array2::from_shape_vec((1, audio.len()), audio)?;
    let mut model = session(pack, encoder, "semantic.onnx", threads)?;
    let result = model.run(ort::inputs!["audio16" => TensorRef::from_array_view(&audio)?])?;
    let tokens = result
        .get("semantic")
        .context("semantic encoder did not return tokens")?
        .try_extract_array::<i64>()?;
    ensure!(tokens.ndim() == 1, "invalid semantic encoder output shape");
    Ok(tokens.iter().copied().collect())
}

fn style_vector(
    pack: &PackContainer,
    encoder: &EncoderMeta,
    audio32: &[f32],
    threads: usize,
) -> Result<Vec<f32>> {
    let spectrum = audio::spectrum(
        audio32,
        encoder.filter_length,
        encoder.hop_length,
        encoder.win_length,
    );
    let mut model = session(pack, encoder, "style.onnx", threads)?;
    let mel = (encoder.arch != VoiceArch::V2)
        .then(|| audio::speaker_fbank(&audio::resample_style(audio32, 32_000, 16_000)));
    let result = match &mel {
        Some(mel) => model.run(ort::inputs![
            "spectrum" => TensorRef::from_array_view(&spectrum)?, "fbank" => TensorRef::from_array_view(mel)?
        ])?,
        None => model.run(ort::inputs!["spectrum" => TensorRef::from_array_view(&spectrum)?])?,
    };
    let ge = result
        .get("ge")
        .context("style encoder did not return ge")?
        .try_extract_array::<f32>()?;
    ensure!(ge.ndim() == 1, "invalid style encoder output shape");
    Ok(ge.iter().copied().collect())
}
