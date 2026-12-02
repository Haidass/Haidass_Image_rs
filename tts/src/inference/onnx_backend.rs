//! Real ONNX Runtime (`ort` 2.0) GPT-SoVITS v2 / v2Pro / v2ProPlus CPU inference backend.
//!
//! Strictly follows `docs/SPEC.md` §5:
//! 1. `t2s_encoder.onnx`   : (`phoneme_ids`, `bert_features`) -> `x`
//! 2. `t2s_fsdec.onnx`     : (`x`, `prompts`) -> (`logits`, `k_cache`, `v_cache`)
//! 3. `t2s_sdec.onnx` loop : (`next_token`, `y_pos`, `k_cache`, `v_cache`) -> (`logits`, `new_k_cache`, `new_v_cache`)
//! 4. `vits.onnx` (unified): (`pred_semantic`, `text_seq`, `ge`, `speed`, `noise_scale`) -> `audio`
//!
//! Features:
//! - Zero-copy mmap loading from `.gsvpack` via `commit_from_memory`
//! - Model session sharing across `.refpack` voices pointing to the same `base_pack`
//! - Responsive per-step cancellation check (`AtomicBool`)
//! - Stage-1 idle unloading releasing 100% of ONNX Runtime session RAM

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2, Array3, Array4};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use tracing::{debug, info};

use crate::audio::concat_with_silence;
use crate::inference::bert::{BertEngine, BERT_DIM};
use crate::inference::sampler::{SamplingConfig, TokenSampler};
use crate::inference::{
    ort_err, shared_ort_env, BackendStatus, InferenceBackend, SynthesisParams, SynthesisResult,
};
use crate::pack::{RefCache, ResolvedVoice};
use crate::text::lang_pack::LangPackRegistry;
use crate::text::{preprocess_segment, split_text_segments, BertSpan, PreprocessedSegment};

struct LoadedModelSet {
    model_pack_key: PathBuf,
    voice_arch: String,
    t2s_encoder: Session,
    t2s_fsdec: Session,
    t2s_sdec: Session,
    vits: Session,
}

struct CachedRef {
    voice_name: String,
    cache: RefCache,
}

struct OnnxInner {
    models: Option<LoadedModelSet>,
    ref_cache: Option<CachedRef>,
    bert: BertEngine,
}

pub struct OnnxBackend {
    cpu_threads: usize,
    lang_packs: std::sync::Arc<LangPackRegistry>,
    inner: Mutex<OnnxInner>,
}

impl OnnxBackend {
    pub fn new(
        data_dir: impl AsRef<Path>,
        cpu_threads: usize,
        lang_packs: std::sync::Arc<LangPackRegistry>,
    ) -> Self {
        let bert = BertEngine::new(data_dir, cpu_threads);
        Self {
            cpu_threads,
            lang_packs,
            inner: Mutex::new(OnnxInner {
                models: None,
                ref_cache: None,
                bert,
            }),
        }
    }

    fn build_session(&self, bytes: &[u8], label: &str) -> Result<Session> {
        let env = shared_ort_env()?;
        Session::builder(env)
            .map_err(ort_err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort_err)?
            .with_intra_threads(self.cpu_threads)
            .map_err(ort_err)?
            .with_inter_threads(1)
            .map_err(ort_err)?
            .with_memory_pattern(true)
            .map_err(ort_err)?
            .commit_from_memory(bytes)
            .map_err(ort_err)
            .with_context(|| format!("failed to initialize ORT session for {label}"))
    }

    fn ensure_voice_loaded<'a>(
        &self,
        inner: &'a mut OnnxInner,
        voice: &ResolvedVoice,
    ) -> Result<()> {
        let desired_model_key = voice.model_pack_key();
        let need_model_reload = inner
            .models
            .as_ref()
            .map_or(true, |m| m.model_pack_key != desired_model_key);

        if need_model_reload {
            // Drop previous sessions first to avoid transient 2x peak RAM on voice switch!
            inner.models = None;
            info!(
                "loading ONNX model set for voice {:?} (arch={}, pack={})",
                voice.meta.name,
                voice.meta.arch.as_str(),
                desired_model_key.display()
            );
            let t2s_encoder =
                self.build_session(voice.model_pack.read_entry("t2s_encoder.onnx")?.as_ref(), "t2s_encoder.onnx")?;
            let t2s_fsdec =
                self.build_session(voice.model_pack.read_entry("t2s_fsdec.onnx")?.as_ref(), "t2s_fsdec.onnx")?;
            let t2s_sdec =
                self.build_session(voice.model_pack.read_entry("t2s_sdec.onnx")?.as_ref(), "t2s_sdec.onnx")?;
            let vits =
                self.build_session(voice.model_pack.read_entry("vits.onnx")?.as_ref(), "vits.onnx")?;
            inner.models = Some(LoadedModelSet {
                model_pack_key: desired_model_key,
                voice_arch: voice.meta.arch.as_str().to_string(),
                t2s_encoder,
                t2s_fsdec,
                t2s_sdec,
                vits,
            });
        }

        let need_ref_reload = inner
            .ref_cache
            .as_ref()
            .map_or(true, |r| r.voice_name != voice.meta.name);
        if need_ref_reload {
            let cache = voice.load_ref_cache()?;
            inner.ref_cache = Some(CachedRef {
                voice_name: voice.meta.name.clone(),
                cache,
            });
        }
        Ok(())
    }

    fn build_text_bert(
        bert: &mut BertEngine,
        seg: &PreprocessedSegment,
    ) -> Result<Vec<f32>> {
        let l_text = seg.phone_ids.len();
        let mut out = vec![0.0_f32; BERT_DIM * l_text];
        let mut col_offset = 0usize;
        for span in &seg.bert_spans {
            match span {
                BertSpan::Zeros { phone_count } => {
                    col_offset += *phone_count;
                }
                BertSpan::Chinese { norm_text, word2ph } => {
                    let span_len: usize = word2ph.iter().sum();
                    if span_len == 0 {
                        continue;
                    }
                    let feat = bert.compute_zh_features(norm_text, word2ph)?;
                    for d in 0..BERT_DIM {
                        let src_row = &feat[d * span_len..(d + 1) * span_len];
                        let dst_row =
                            &mut out[d * l_text + col_offset..d * l_text + col_offset + span_len];
                        dst_row.copy_from_slice(src_row);
                    }
                    col_offset += span_len;
                }
            }
        }
        Ok(out)
    }

    fn synthesize_one_segment(
        inner: &mut OnnxInner,
        voice: &ResolvedVoice,
        seg: &PreprocessedSegment,
        params: &SynthesisParams,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let text_bert = Self::build_text_bert(&mut inner.bert, seg)?;
        let ref_cache = &inner.ref_cache.as_ref().unwrap().cache;
        let models = inner.models.as_mut().unwrap();

        let l_ref = ref_cache.ref_phones.len();
        let l_text = seg.phone_ids.len();
        let l_all = l_ref + l_text;

        // Concatenate phoneme_ids: [1, L_ref + L_text]
        let mut all_phones = Vec::with_capacity(l_all);
        all_phones.extend_from_slice(&ref_cache.ref_phones);
        all_phones.extend_from_slice(&seg.phone_ids);
        let phoneme_ids_arr = Array2::from_shape_vec((1, l_all), all_phones)?;

        // Concatenate bert_features: [1, 1024, L_ref + L_text]
        let mut all_bert = vec![0.0_f32; BERT_DIM * l_all];
        for d in 0..BERT_DIM {
            let dst = &mut all_bert[d * l_all..(d + 1) * l_all];
            dst[..l_ref].copy_from_slice(&ref_cache.ref_bert[d * l_ref..(d + 1) * l_ref]);
            dst[l_ref..].copy_from_slice(&text_bert[d * l_text..(d + 1) * l_text]);
        }
        let bert_arr = Array3::from_shape_vec((1, BERT_DIM, l_all), all_bert)?;

        // 1. t2s_encoder.onnx -> x: [1, L_all, 512]
        let enc_out = models.t2s_encoder.run(ort::inputs![
            "phoneme_ids" => TensorRef::from_array_view(&phoneme_ids_arr)?,
            "bert_features" => TensorRef::from_array_view(&bert_arr)?,
        ])?;
        let x_view = enc_out
            .get("x")
            .unwrap_or(&enc_out[0])
            .try_extract_array::<f32>()?;
        let x_shape = x_view.shape().to_vec();
        ensure!(x_shape.len() == 3, "unexpected t2s_encoder output shape {x_shape:?}");
        let x_arr = Array3::from_shape_vec(
            (x_shape[0], x_shape[1], x_shape[2]),
            x_view.iter().copied().collect(),
        )?;
        drop(enc_out);

        if cancel.load(Ordering::Relaxed) {
            bail!("synthesis cancelled");
        }

        // 2. t2s_fsdec.onnx -> (logits, k_cache, v_cache)
        let l_prompt = ref_cache.prompt_semantic.len();
        let prompts_arr =
            Array2::from_shape_vec((1, l_prompt), ref_cache.prompt_semantic.clone())?;
        let fs_out = models.t2s_fsdec.run(ort::inputs![
            "x" => TensorRef::from_array_view(&x_arr)?,
            "prompts" => TensorRef::from_array_view(&prompts_arr)?,
        ])?;

        let logits_0: Vec<f32> = fs_out
            .get("logits")
            .unwrap_or(&fs_out[0])
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect();
        let mut k_cache = extract_array4(fs_out.get("k_cache").unwrap_or(&fs_out[1]))?;
        let mut v_cache = extract_array4(fs_out.get("v_cache").unwrap_or(&fs_out[2]))?;
        drop(fs_out);

        // 3. Autoregressive t2s_sdec.onnx loop with O(1) KV-Cache
        let eos_token = voice.meta.eos_token;
        let max_tokens = ((params.max_sec * voice.meta.semantic_hz as f32).round() as usize)
            .clamp(25, 1500);
        let mut sampler = TokenSampler::new(SamplingConfig {
            top_k: params.top_k,
            top_p: params.top_p,
            temperature: params.temperature,
            repetition_penalty: voice.meta.default_repetition_penalty,
            eos_token,
            seed: params.seed,
        });

        let mut generated: Vec<i64> = Vec::with_capacity(max_tokens.min(512));
        let (first_tok, _) = sampler.sample(&logits_0, &generated, false);
        generated.push(first_tok);

        for step in 0..max_tokens.saturating_sub(1) {
            if cancel.load(Ordering::Relaxed) {
                bail!("synthesis cancelled");
            }
            let last_tok = *generated.last().unwrap();
            let next_token_arr = Array2::from_shape_vec((1, 1), vec![last_tok])?;
            let y_pos_arr = Array1::from_vec(vec![(l_prompt + step) as i64]);

            let sd_out = models.t2s_sdec.run(ort::inputs![
                "next_token" => TensorRef::from_array_view(&next_token_arr)?,
                "y_pos" => TensorRef::from_array_view(&y_pos_arr)?,
                "k_cache" => TensorRef::from_array_view(&k_cache)?,
                "v_cache" => TensorRef::from_array_view(&v_cache)?,
            ])?;

            let logits: Vec<f32> = sd_out
                .get("logits")
                .unwrap_or(&sd_out[0])
                .try_extract_array::<f32>()?
                .iter()
                .copied()
                .collect();
            k_cache = extract_array4(sd_out.get("new_k_cache").unwrap_or(&sd_out[1]))?;
            v_cache = extract_array4(sd_out.get("new_v_cache").unwrap_or(&sd_out[2]))?;
            drop(sd_out);

            let (next_tok, argmax_is_eos) = sampler.sample(&logits, &generated, true);
            if next_tok == eos_token || argmax_is_eos {
                debug!("T2S stopped at step {} (EOS)", step + 1);
                break;
            }
            generated.push(next_tok);
        }

        if generated.is_empty() {
            generated.push(0);
        }

        if cancel.load(Ordering::Relaxed) {
            bail!("synthesis cancelled");
        }

        // 4. Unified vits.onnx (v2 / v2Pro / v2ProPlus via precomputed `ge`)
        let t_sem = generated.len();
        let pred_semantic_arr = Array3::from_shape_vec((1, 1, t_sem), generated)?;
        let text_seq_arr = Array2::from_shape_vec((1, l_text), seg.phone_ids.clone())?;
        let ge_arr = Array3::from_shape_vec((1, ref_cache.ge.len(), 1), ref_cache.ge.clone())?;
        let speed_arr = Array1::from_vec(vec![params.speed_factor]);
        let noise_arr = Array1::from_vec(vec![voice.meta.default_noise_scale]);

        let vits_out = models.vits.run(ort::inputs![
            "pred_semantic" => TensorRef::from_array_view(&pred_semantic_arr)?,
            "text_seq" => TensorRef::from_array_view(&text_seq_arr)?,
            "ge" => TensorRef::from_array_view(&ge_arr)?,
            "speed" => TensorRef::from_array_view(&speed_arr)?,
            "noise_scale" => TensorRef::from_array_view(&noise_arr)?,
        ])?;

        let audio: Vec<f32> = vits_out
            .get("audio")
            .unwrap_or(&vits_out[0])
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect();
        Ok(audio)
    }
}

fn extract_array4(val: &ort::value::Value) -> Result<Array4<f32>> {
    let view = val.try_extract_array::<f32>()?;
    let s = view.shape();
    ensure!(s.len() == 4, "expected 4D KV-cache tensor, got {s:?}");
    Ok(Array4::from_shape_vec(
        (s[0], s[1], s[2], s[3]),
        view.iter().copied().collect(),
    )?)
}

impl InferenceBackend for OnnxBackend {
    fn name(&self) -> &'static str {
        "gpt-sovits-onnx"
    }

    fn requires_files(&self) -> bool {
        true
    }

    fn synthesize(
        &self,
        voice: &ResolvedVoice,
        params: &SynthesisParams,
        cancel: &AtomicBool,
        mut on_progress: Box<dyn FnMut(&str, usize, usize) + Send>,
    ) -> Result<SynthesisResult> {
        let mut inner = self.inner.lock().unwrap();
        on_progress("loading_model", 0, 1);
        self.ensure_voice_loaded(&mut inner, voice)?;

        let segments_text = split_text_segments(&params.text, &params.cut_punc);
        if segments_text.is_empty() {
            bail!("input text contains no synthesizable content");
        }

        let total = segments_text.len();
        let mut audio_segments = Vec::with_capacity(total);
        for (idx, seg_text) in segments_text.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                bail!("synthesis cancelled");
            }
            on_progress("synthesizing", idx, total);
            let pre = preprocess_segment(seg_text, &params.text_lang, &self.lang_packs);
            let samples = Self::synthesize_one_segment(&mut inner, voice, &pre, params, cancel)?;
            audio_segments.push(samples);
        }
        on_progress("encoding", total, total);

        let sr = voice.meta.sample_rate;
        let merged = concat_with_silence(&audio_segments, sr, 0.25);
        Ok(SynthesisResult {
            samples: merged,
            sample_rate: sr,
            segments_completed: total,
            segments_total: total,
        })
    }

    fn unload_idle(&self) {
        let mut inner = self.inner.lock().unwrap();
        if inner.models.take().is_some() {
            info!("unloaded ONNX T2S/VITS sessions (Stage-1 idle reclamation)");
        }
        inner.ref_cache = None;
        inner.bert.unload();
    }

    fn status(&self) -> BackendStatus {
        let inner = self.inner.lock().unwrap();
        BackendStatus {
            name: self.name().to_string(),
            demo: false,
            initialized: inner.models.is_some(),
            device: "cpu".to_string(),
            cpu_threads: self.cpu_threads,
            loaded_model_pack: inner
                .models
                .as_ref()
                .map(|m| m.model_pack_key.display().to_string()),
            loaded_voice: inner.ref_cache.as_ref().map(|r| r.voice_name.clone()),
            loaded_arch: inner.models.as_ref().map(|m| m.voice_arch.clone()),
            bert_loaded: inner.bert.is_loaded(),
        }
    }
}
