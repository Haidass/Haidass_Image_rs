//! Deterministic mock backend for offline testing, API/MCP contract verification, and CI smoke tests.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use anyhow::{bail, Result};

use crate::audio::concat_with_silence;
use crate::inference::{BackendStatus, InferenceBackend, SynthesisParams, SynthesisResult};
use crate::pack::ResolvedVoice;
use crate::text::split_text_segments;

pub struct MockBackend {
    cpu_threads: usize,
    last_voice: Mutex<Option<String>>,
}

impl MockBackend {
    pub fn new(cpu_threads: usize) -> Self {
        Self {
            cpu_threads,
            last_voice: Mutex::new(None),
        }
    }
}

impl InferenceBackend for MockBackend {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn requires_files(&self) -> bool {
        false
    }

    fn synthesize(
        &self,
        voice: &ResolvedVoice,
        params: &SynthesisParams,
        cancel: &AtomicBool,
        mut on_progress: Box<dyn FnMut(&str, usize, usize) + Send>,
    ) -> Result<SynthesisResult> {
        on_progress("loading_model", 0, 1);
        *self.last_voice.lock().unwrap() = Some(voice.meta.name.clone());

        let segments = split_text_segments(&params.text, &params.cut_punc);
        let total = segments.len().max(1);
        let sr = voice.meta.sample_rate;

        let mut chunks = Vec::with_capacity(total);
        for (idx, seg) in segments.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                bail!("synthesis cancelled");
            }
            on_progress("synthesizing", idx, total);
            let char_count = seg.chars().count().max(1) as f32;
            let secs = ((char_count * 0.08) / params.speed_factor).clamp(0.15, 4.0);
            let n_samples = (sr as f32 * secs) as usize;
            // Voice-specific harmonic pitch so different voices produce distinct deterministic audio
            let freq = 220.0 + ((voice.meta.name.bytes().fold(0u32, |a, b| a + b as u32) % 240) as f32);
            let mut buf = Vec::with_capacity(n_samples);
            for i in 0..n_samples {
                let t = i as f32 / sr as f32;
                let env = (t * 20.0).min(1.0) * (((secs - t) * 20.0).clamp(0.0, 1.0));
                buf.push(0.25 * env * (2.0 * std::f32::consts::PI * freq * t).sin());
            }
            chunks.push(buf);
        }
        on_progress("encoding", total, total);

        let merged = concat_with_silence(&chunks, sr, 0.15);
        Ok(SynthesisResult {
            samples: merged,
            sample_rate: sr,
            segments_completed: total,
            segments_total: total,
        })
    }

    fn unload_idle(&self) {
        *self.last_voice.lock().unwrap() = None;
    }

    fn status(&self) -> BackendStatus {
        let loaded = self.last_voice.lock().unwrap().clone();
        BackendStatus {
            name: self.name().to_string(),
            demo: true,
            initialized: true,
            device: "cpu-mock".to_string(),
            cpu_threads: self.cpu_threads,
            loaded_model_pack: None,
            loaded_voice: loaded,
            loaded_arch: Some("mock".to_string()),
            bert_loaded: false,
        }
    }
}
