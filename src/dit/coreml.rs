use super::{DIT_DIM, DIT_HEAD_DIM, DIT_HEADS, DIT_LAYERS, PrefixKvCache, RopeTable};
use crate::format::HimgFile;
use anyhow::{Context, Result, ensure};
use half::f16;
use rayon::prelude::*;
use serde::Deserialize;
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;

unsafe extern "C" {
    fn haidass_ml_open(
        path: *const c_char,
        cpu_only: bool,
        tokens: usize,
        prefix: usize,
        layers: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn haidass_ml_close(handle: *mut c_void);
    fn haidass_ml_run(
        handle: *mut c_void,
        inputs: *const *const u16,
        output: *mut u16,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn haidass_ml_hash(bytes: *const u8, length: usize, digest: *mut u8);
}

#[derive(Deserialize)]
struct Manifest {
    version: u32,
    prefix: String,
    sha256: String,
    batch: usize,
    tokens: usize,
    prefix_tokens: usize,
    stages: Vec<StageSpec>,
}

#[derive(Clone, Copy, Deserialize)]
struct StageSpec {
    start: usize,
    layers: usize,
}

struct Stage {
    model: NonNull<c_void>,
    spec: StageSpec,
    key: Vec<u16>,
    value: Vec<u16>,
}

impl Drop for Stage {
    fn drop(&mut self) {
        // SAFETY: the handle is owned exclusively by this stage.
        unsafe { haidass_ml_close(self.model.as_ptr()) }
    }
}

/// An opt-in, fixed-shape Core ML image-token DiT. Text prefill and sampling stay in Rust.
pub struct CoreMlDit {
    stages: Vec<Stage>,
    tokens: usize,
    prefix_tokens: usize,
    cos: Vec<u16>,
    sin: Vec<u16>,
    mask: Vec<u16>,
    image: Vec<u16>,
    output: Vec<u16>,
    modulation: [u16; DIT_DIM * 4],
}

impl CoreMlDit {
    pub fn load(
        directory: &Path,
        weights: &HimgFile,
        prefix: &str,
        image_tokens: usize,
        cpu_only: bool,
    ) -> Result<Self> {
        let path = directory.join("manifest.json");
        let manifest: Manifest = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("Reading {}", path.display()))?,
        )
        .with_context(|| format!("Parsing {}", path.display()))?;
        ensure!(
            manifest.version == 1 && manifest.batch == 2 && manifest.prefix == prefix,
            "Core ML manifest does not match this DiT and its two-stream CFG shape"
        );
        ensure!(
            manifest.tokens == image_tokens && image_tokens != 0 && manifest.prefix_tokens != 0,
            "Core ML expects {} image tokens, received {image_tokens}",
            manifest.tokens
        );

        let mut end = 0;
        for stage in &manifest.stages {
            ensure!(
                stage.start == end && (1..=DIT_LAYERS - end).contains(&stage.layers),
                "Invalid Core ML layer range at block {}",
                stage.start
            );
            end += stage.layers;
        }
        ensure!(
            end == DIT_LAYERS,
            "Core ML requires all {DIT_LAYERS} DiT blocks"
        );

        let image_len = image_tokens
            .checked_mul(2 * DIT_DIM)
            .context("Core ML image size overflow")?;
        let rope_len = image_tokens
            .checked_mul(2 * DIT_HEAD_DIM)
            .context("Core ML RoPE size overflow")?;
        let mask_len = image_tokens
            .checked_add(manifest.prefix_tokens)
            .and_then(|size| size.checked_mul(2))
            .context("Core ML mask size overflow")?;
        let kv_stride = manifest
            .prefix_tokens
            .checked_mul(2 * DIT_HEADS * DIT_HEAD_DIM)
            .context("Core ML prefix size overflow")?;
        ensure!(
            kv_stride.checked_mul(DIT_LAYERS).is_some(),
            "Core ML prefix cache size overflow"
        );

        let data = weights.mapped_bytes();
        let mut digest = [0u8; 32];
        // SAFETY: the input mapping and writable digest cover the complete buffers.
        unsafe { haidass_ml_hash(data.as_ptr(), data.len(), digest.as_mut_ptr()) }
        let digest = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        ensure!(
            digest == manifest.sha256,
            "Core ML stages were exported from another .himg"
        );

        let stages = manifest
            .stages
            .into_iter()
            .map(|spec| {
                let path = directory.join(format!("stage-{:02}.mlmodelc", spec.start));
                let encoded = CString::new(path.as_os_str().as_bytes())?;
                let mut message = [0; 1024];
                // SAFETY: the path and error buffer remain valid through the synchronous call.
                let model = unsafe {
                    haidass_ml_open(
                        encoded.as_ptr(),
                        cpu_only,
                        image_tokens,
                        manifest.prefix_tokens,
                        spec.layers,
                        message.as_mut_ptr(),
                        message.len(),
                    )
                };
                let model = NonNull::new(model).with_context(|| {
                    format!("Loading {}: {}", path.display(), error_text(&message))
                })?;
                Ok(Stage {
                    model,
                    spec,
                    key: vec![0; spec.layers * kv_stride],
                    value: vec![0; spec.layers * kv_stride],
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            stages,
            tokens: image_tokens,
            prefix_tokens: manifest.prefix_tokens,
            cos: vec![0; rope_len],
            sin: vec![0; rope_len],
            mask: vec![0; mask_len],
            image: vec![0; image_len],
            output: vec![0; image_len],
            modulation: [0; DIT_DIM * 4],
        })
    }

    pub(super) fn prepare(
        &mut self,
        cond: &PrefixKvCache,
        uncond: &PrefixKvCache,
        cond_rope: &RopeTable,
        uncond_rope: &RopeTable,
    ) -> Result<()> {
        let prefix = self.prefix_tokens;
        let mask_stride = prefix + self.tokens;
        let head_stride = prefix * DIT_HEAD_DIM;
        let stream_stride = DIT_HEADS * head_stride;
        let rope_stride = self.tokens * DIT_HEAD_DIM;

        for (stream, (cache, rope)) in [(cond, cond_rope), (uncond, uncond_rope)]
            .into_iter()
            .enumerate()
        {
            let len = cache.seq_len;
            ensure!(
                len <= prefix,
                "Core ML prefix capacity is {prefix} tokens, received {len}"
            );
            ensure!(
                rope.cos.len() == rope_stride / 2 && rope.sin.len() == rope_stride / 2,
                "Core ML RoPE shape does not match the image tokens"
            );
            let mask = &mut self.mask[stream * mask_stride..(stream + 1) * mask_stride];
            mask.fill(0);
            mask[len..prefix].fill(f16::from_f32(-10_000.0).to_bits());
            for (i, (&cos, &sin)) in rope.cos.iter().zip(&rope.sin).enumerate() {
                let start = stream * rope_stride + 2 * i;
                self.cos[start..start + 2].fill(f16::from_f32(cos).to_bits());
                self.sin[start] = f16::from_f32(-sin).to_bits();
                self.sin[start + 1] = f16::from_f32(sin).to_bits();
            }
            let count = len * DIT_HEAD_DIM;
            for stage in &mut self.stages {
                for local in 0..stage.spec.layers {
                    let (key, value) = &cache.layers[stage.spec.start + local];
                    let offset = (local * 2 + stream) * stream_stride;
                    pack_prefix(
                        key,
                        &mut stage.key[offset..offset + stream_stride],
                        count,
                        head_stride,
                    );
                    pack_prefix(
                        value,
                        &mut stage.value[offset..offset + stream_stride],
                        count,
                        head_stride,
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn run(
        &mut self,
        tokens: &mut [f32],
        modulation: &[f32; DIT_DIM * 4],
    ) -> Result<()> {
        let single = self.tokens * DIT_DIM;
        ensure!(
            tokens.len() == single || tokens.len() == single * 2,
            "Core ML input shape changed during sampling"
        );
        self.image
            .par_chunks_mut(single)
            .enumerate()
            .for_each(|(index, dst)| {
                let source = if index == 1 && tokens.len() > single {
                    single
                } else {
                    0
                };
                copy_half(&tokens[source..source + single], dst);
            });
        copy_half(modulation, &mut self.modulation[..]);
        for stage in &self.stages {
            let inputs = [
                self.image.as_ptr(),
                self.modulation.as_ptr(),
                self.cos.as_ptr(),
                self.sin.as_ptr(),
                stage.key.as_ptr(),
                stage.value.as_ptr(),
                self.mask.as_ptr(),
            ];
            let mut message = [0; 1024];
            // SAFETY: load checked model shapes; the seven input buffers and separate output
            // buffer cover those shapes and live until the synchronous call returns.
            let ok = unsafe {
                haidass_ml_run(
                    stage.model.as_ptr(),
                    inputs.as_ptr(),
                    self.output.as_mut_ptr(),
                    message.as_mut_ptr(),
                    message.len(),
                )
            };
            ensure!(
                ok,
                "Core ML block {}: {}",
                stage.spec.start,
                error_text(&message)
            );
            std::mem::swap(&mut self.image, &mut self.output);
        }
        let token_len = tokens.len();
        tokens
            .par_iter_mut()
            .zip(&self.image[..token_len])
            .try_for_each(|(dst, &src)| {
                let value = f16::from_bits(src).to_f32();
                ensure!(
                    value.is_finite(),
                    "Core ML DiT produced a non-finite activation"
                );
                *dst = value;
                Ok(())
            })
    }
}

fn pack_prefix(source: &[f32], destination: &mut [u16], count: usize, stride: usize) {
    for (head, dst) in destination.chunks_exact_mut(stride).enumerate() {
        dst[count..].fill(0);
        copy_half(&source[head * count..(head + 1) * count], &mut dst[..count]);
    }
}

fn copy_half(input: &[f32], output: &mut [u16]) {
    for (&value, bits) in input.iter().zip(output) {
        *bits = f16::from_f32(value).to_bits();
    }
}

fn error_text(error: &[c_char; 1024]) -> String {
    // SAFETY: the zero-initialized buffer is either intact or terminated by snprintf.
    unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_padding_is_head_local_and_overwrites_old_values() {
        let source = [1.0, 2.0, 3.0, 4.0];
        let mut packed = [0xffff; 6];
        pack_prefix(&source, &mut packed, 2, 3);
        assert_eq!(
            packed.map(|x| f16::from_bits(x).to_f32()),
            [1.0, 2.0, 0.0, 3.0, 4.0, 0.0]
        );
    }
}
