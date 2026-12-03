//! Qwen3-Embedding-4B weights and last-token pooling.

use crate::format::{HimgFile, QuantMatrixView, StreamingHimgWriter, TensorDType};
use crate::qwen3::{
    Projection, QWEN3_RMS_EPS, QWEN3_ROPE_THETA, Qwen3Encoder, Qwen3Geometry, Qwen3Layer,
};
use crate::simd::{pack_emb_q8, pack_q8k128};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MODEL_ID: &str = "Qwen3-Embedding-4B";
pub const HIDDEN_SIZE: usize = 2560;
pub const VOCAB_SIZE: usize = 151_665;
pub const MAX_CONTEXT: usize = 32_768;
const INT8_FORMAT: &str = "qwen3-embedding-q8k128";
const INT8_EMBEDDINGS: &str = "embed_tokens.weight";

const GEOMETRY: Qwen3Geometry = Qwen3Geometry {
    layers: 36,
    hidden: HIDDEN_SIZE,
    intermediate: 9728,
    query_heads: 32,
    kv_heads: 8,
    head_dim: 128,
};

#[derive(Deserialize)]
struct ModelConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    hidden_act: String,
    attention_bias: bool,
    use_sliding_window: bool,
    rope_scaling: Option<Value>,
}

#[derive(Deserialize)]
struct WeightIndex {
    weight_map: BTreeMap<String, String>,
}

/// Holds the file mappings for an official Hugging Face BF16 checkpoint.
/// The files must remain unchanged while open.
pub struct Bf16Weights {
    index: WeightIndex,
    shards: BTreeMap<String, Mmap>,
}

impl Bf16Weights {
    pub fn open(directory: &Path) -> Result<Self> {
        let config: ModelConfig = read_json(&directory.join("config.json"))?;
        ensure!(
            config.model_type == "qwen3"
                && config.hidden_size == GEOMETRY.hidden
                && config.intermediate_size == GEOMETRY.intermediate
                && config.num_hidden_layers == GEOMETRY.layers
                && config.num_attention_heads == GEOMETRY.query_heads
                && config.num_key_value_heads == GEOMETRY.kv_heads
                && config.head_dim == GEOMETRY.head_dim
                && config.vocab_size == VOCAB_SIZE
                && config.max_position_embeddings >= MAX_CONTEXT
                && config.rms_norm_eps == QWEN3_RMS_EPS
                && config.rope_theta == QWEN3_ROPE_THETA
                && config.hidden_act == "silu"
                && !config.attention_bias
                && !config.use_sliding_window
                && config.rope_scaling.is_none(),
            "config.json does not describe a supported Qwen3-Embedding-4B checkpoint"
        );

        let index: WeightIndex = read_json(&directory.join("model.safetensors.index.json"))?;
        let mut shards = BTreeMap::new();
        for filename in index.weight_map.values() {
            if shards.contains_key(filename) {
                continue;
            }
            let path = Path::new(filename);
            ensure!(
                path.file_name().and_then(|x| x.to_str()) == Some(filename)
                    && path.extension().and_then(|x| x.to_str()) == Some("safetensors"),
                "Invalid shard filename in weight index"
            );
            let shard = directory.join(path);
            let file =
                File::open(&shard).with_context(|| format!("Opening {}", shard.display()))?;
            // SAFETY: a checkpoint is an immutable input for the life of the encoder.
            shards.insert(filename.clone(), unsafe { Mmap::map(&file)? });
        }
        Ok(Self { index, shards })
    }

    pub fn encoder(&self) -> Result<EmbeddingEncoder<'_>> {
        Ok(EmbeddingEncoder(self.tensors()?.encoder()?))
    }

    fn tensors(&self) -> Result<Bf16Tensors<'_>> {
        let shards = self
            .shards
            .iter()
            .map(|(name, mmap)| Ok((name.as_str(), SafeTensors::deserialize(mmap)?)))
            .collect::<Result<_>>()?;
        Ok(Bf16Tensors {
            index: &self.index,
            shards,
        })
    }
}

struct Bf16Tensors<'a> {
    index: &'a WeightIndex,
    shards: BTreeMap<&'a str, SafeTensors<'a>>,
}

impl<'a> Bf16Tensors<'a> {
    fn bytes(&self, name: &str, shape: &[usize]) -> Result<&'a [u8]> {
        let shard = self
            .index
            .weight_map
            .get(name)
            .or_else(|| self.index.weight_map.get(&format!("model.{name}")))
            .with_context(|| format!("Missing tensor '{name}' in weight index"))?;
        let tensors = &self.shards[shard.as_str()];
        let tensor = tensors
            .tensor(name)
            .or_else(|_| tensors.tensor(&format!("model.{name}")))?;
        ensure!(
            tensor.dtype() == Dtype::BF16 && tensor.shape() == shape,
            "Tensor '{name}' has {:?} {:?}, expected BF16 {shape:?}",
            tensor.dtype(),
            tensor.shape()
        );
        let bytes = tensor.data();
        bytemuck::try_cast_slice::<u8, u16>(bytes)
            .map_err(|err| anyhow::anyhow!("Unaligned BF16 tensor '{name}': {err}"))?;
        Ok(bytes)
    }
}

trait ModelTensors<'a> {
    fn embeddings(&self) -> Result<(TensorDType, &'a [u8])>;
    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<QuantMatrixView<'a>>;
    fn norm(&self, name: &str, width: usize) -> Result<Cow<'a, [f32]>>;

    fn encoder(&self) -> Result<Qwen3Encoder<'a>> {
        let (embed_dtype, embeddings) = self.embeddings()?;
        let hidden = GEOMETRY.hidden;
        let intermediate = GEOMETRY.intermediate;
        let head_dim = GEOMETRY.head_dim;
        let q = GEOMETRY.query_heads * head_dim;
        let kv = GEOMETRY.kv_heads * head_dim;
        let mut layers = Vec::with_capacity(GEOMETRY.layers);
        for layer in 0..GEOMETRY.layers {
            let prefix = format!("layers.{layer}");
            let matrix = |suffix, n, k| self.matrix(&format!("{prefix}.{suffix}.weight"), n, k);
            let norm = |suffix, width| self.norm(&format!("{prefix}.{suffix}.weight"), width);
            layers.push(Qwen3Layer {
                input_ln: norm("input_layernorm", hidden)?,
                qkv: Projection::Split([
                    matrix("self_attn.q_proj", q, hidden)?,
                    matrix("self_attn.k_proj", kv, hidden)?,
                    matrix("self_attn.v_proj", kv, hidden)?,
                ]),
                q_norm: norm("self_attn.q_norm", head_dim)?,
                k_norm: norm("self_attn.k_norm", head_dim)?,
                o_proj: matrix("self_attn.o_proj", hidden, q)?,
                post_ln: norm("post_attention_layernorm", hidden)?,
                gate_up: Projection::Split([
                    matrix("mlp.gate_proj", intermediate, hidden)?,
                    matrix("mlp.up_proj", intermediate, hidden)?,
                ]),
                down_proj: matrix("mlp.down_proj", hidden, intermediate)?,
            });
        }
        let final_norm = self.norm("norm.weight", hidden)?;
        Ok(Qwen3Encoder::new(
            GEOMETRY,
            embed_dtype,
            embeddings,
            VOCAB_SIZE,
            layers,
            final_norm,
        ))
    }
}

impl<'a> ModelTensors<'a> for Bf16Tensors<'a> {
    fn embeddings(&self) -> Result<(TensorDType, &'a [u8])> {
        Ok((
            TensorDType::BF16,
            self.bytes(INT8_EMBEDDINGS, &[VOCAB_SIZE, HIDDEN_SIZE])?,
        ))
    }

    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<QuantMatrixView<'a>> {
        Ok(QuantMatrixView {
            dtype: TensorDType::BF16,
            n,
            k,
            data: self.bytes(name, &[n, k])?,
        })
    }

    fn norm(&self, name: &str, width: usize) -> Result<Cow<'a, [f32]>> {
        Ok(Cow::Owned(bf16_as_f32(self.bytes(name, &[width])?)))
    }
}

impl<'a> ModelTensors<'a> for &'a HimgFile {
    fn embeddings(&self) -> Result<(TensorDType, &'a [u8])> {
        let (meta, data) = self.raw_bytes(INT8_EMBEDDINGS)?;
        ensure!(
            meta.shape == [VOCAB_SIZE, HIDDEN_SIZE] && meta.dtype == TensorDType::EmbQ8,
            "Invalid INT8 embedding table"
        );
        Ok((meta.dtype, data))
    }

    fn matrix(&self, name: &str, n: usize, k: usize) -> Result<QuantMatrixView<'a>> {
        let meta = self.meta(name)?;
        ensure!(
            meta.shape == [n, k] && meta.dtype == TensorDType::Q8K128,
            "Invalid INT8 tensor '{name}': expected Q8K128 [{n}, {k}]"
        );
        self.quantized_matrix(name)
    }

    fn norm(&self, name: &str, width: usize) -> Result<Cow<'a, [f32]>> {
        let (meta, values) = self.f32_slice(name)?;
        ensure!(meta.shape == [width], "Wrong shape for '{name}'");
        Ok(Cow::Borrowed(values))
    }
}

pub struct EmbeddingEncoder<'a>(Qwen3Encoder<'a>);

impl<'a> EmbeddingEncoder<'a> {
    pub fn load_int8(weights: &'a HimgFile) -> Result<Self> {
        ensure!(
            weights.header.quant_mode == INT8_FORMAT,
            "This file is not a Qwen3-Embedding-4B INT8 checkpoint"
        );
        Ok(Self(weights.encoder()?))
    }

    /// Runs causal inference, truncates the last token to the requested MRL dimension,
    /// then normalizes that truncated vector to unit length.
    pub fn embed(&self, token_ids: &[u32], dimensions: usize) -> Result<Vec<f32>> {
        ensure!(
            (32..=HIDDEN_SIZE).contains(&dimensions),
            "Unsupported embedding dimension"
        );
        ensure!(
            (1..=MAX_CONTEXT).contains(&token_ids.len()),
            "Unsupported token count"
        );
        let hidden = self.0.encode(token_ids)?;
        let start = (token_ids.len() - 1) * HIDDEN_SIZE;
        let mut vector = hidden[start..start + dimensions].to_vec();
        let length = vector
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(
            length.is_finite() && length > 0.0,
            "Embedding has an invalid norm"
        );
        for value in &mut vector {
            *value = (f64::from(*value) / length) as f32;
        }
        Ok(vector)
    }
}

/// Converts BF16 into INT8 on disk, with at most one matrix temporarily unpacked.
pub fn quantize_int8(source: &Bf16Weights, output: &Path) -> Result<()> {
    ensure!(
        output.file_name().is_some() && !output.exists(),
        "Output must be a new file"
    );
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let staging = Staging(parent.join(format!(".haidass-quantize-{}-{stamp}", std::process::id())));
    fs::create_dir(&staging.0)?;
    let file = staging.0.join("packed.himg");
    let tensors = source.tensors()?;
    let encoder = tensors.encoder()?;
    drop(encoder); // Validate all shapes before processing the multi-gigabyte file.
    let mut writer = StreamingHimgWriter::create(&file, INT8_FORMAT)?;
    writer.set_meta("model", Value::String(MODEL_ID.to_owned()));
    for (name, shape) in tensor_shapes() {
        let bytes = tensors.bytes(&name, &shape)?;
        match shape.as_slice() {
            [rows, cols] if name == INT8_EMBEDDINGS => {
                let packed = quantize_embedding_table(bytes, *rows, *cols);
                writer.add_raw(&name, TensorDType::EmbQ8, shape, &packed)?;
            }
            [rows, cols] => {
                let packed = pack_q8k128(&bf16_as_f32(bytes), *rows, *cols);
                writer.add_raw(&name, TensorDType::Q8K128, shape, &packed)?;
            }
            [_] => writer.add_f32(&name, shape, &bf16_as_f32(bytes))?,
            _ => unreachable!(),
        }
    }
    writer.finish()?;
    ensure!(!output.exists(), "An output file already exists");
    fs::rename(file, output)?;
    Ok(())
}

struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tensor_shapes() -> impl Iterator<Item = (String, Vec<usize>)> {
    let h = GEOMETRY.hidden;
    let inner = GEOMETRY.intermediate;
    let head = GEOMETRY.head_dim;
    let q = GEOMETRY.query_heads * head;
    let kv = GEOMETRY.kv_heads * head;
    let layer = [
        ("input_layernorm", vec![h]),
        ("self_attn.q_proj", vec![q, h]),
        ("self_attn.k_proj", vec![kv, h]),
        ("self_attn.v_proj", vec![kv, h]),
        ("self_attn.q_norm", vec![head]),
        ("self_attn.k_norm", vec![head]),
        ("self_attn.o_proj", vec![h, q]),
        ("post_attention_layernorm", vec![h]),
        ("mlp.gate_proj", vec![inner, h]),
        ("mlp.up_proj", vec![inner, h]),
        ("mlp.down_proj", vec![h, inner]),
    ];
    [
        (INT8_EMBEDDINGS.to_owned(), vec![VOCAB_SIZE, h]),
        ("norm.weight".to_owned(), vec![h]),
    ]
    .into_iter()
    .chain((0..GEOMETRY.layers).flat_map(move |i| {
        layer
            .clone()
            .into_iter()
            .map(move |(suffix, shape)| (format!("layers.{i}.{suffix}.weight"), shape))
    }))
}

fn quantize_embedding_table(bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut output = vec![0; rows * (cols + size_of::<f32>())];
    let (weights, scales) = output.split_at_mut(rows * cols);
    for (chunk, source) in bytes.chunks(256 * cols * size_of::<u16>()).enumerate() {
        let count = source.len() / (cols * size_of::<u16>());
        let start = chunk * 256;
        let packed = pack_emb_q8(&bf16_as_f32(source), count, cols);
        let (q, s) = packed.split_at(count * cols);
        weights[start * cols..(start + count) * cols].copy_from_slice(q);
        scales[start * 4..(start + count) * 4].copy_from_slice(s);
    }
    output
}

fn bf16_as_f32(bytes: &[u8]) -> Vec<f32> {
    bytemuck::cast_slice::<_, u16>(bytes)
        .iter()
        .map(|&bits| f32::from_bits(u32::from(bits) << 16))
        .collect()
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("Opening {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("Reading {}", path.display()))
}
