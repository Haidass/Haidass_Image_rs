//! Lazy-loaded Chinese RoBERTa INT8 ONNX engine + pure-Rust WordPiece tokenizer.
//!
//! Strictly implements `docs/SPEC.md` §5.5:
//! - Loads from `<data_dir>/base/bert-zh-int8.gsvpack` (or dir / raw files) ONLY when Chinese text is synthesized.
//! - Inputs: `input_ids`, `attention_mask`, `token_type_ids` (`int64 [1, S]`)
//! - Output: `hidden_state` (`float32 [1, S, 1024]`, layer `-3`), sliced `[1..S-1]` and repeated per `word2ph`
//!   into `[1024, sum(word2ph)]` C-contiguous layout matching GPT-SoVITS `bert_features`.
//! - Supports Stage-1 idle unloading to release ~350 MB RAM immediately.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ndarray::Array2;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use serde_json::Value as JsonValue;
use tracing::{info, warn};

use crate::inference::{ort_err, shared_ort_env};
use crate::pack::PackContainer;
use crate::text::{BertSpan, PreprocessedSegment};

pub const BERT_DIM: usize = 1024;

struct WordPieceTokenizer {
    vocab: HashMap<String, i64>,
    cls_id: i64,
    sep_id: i64,
    unk_id: i64,
}

impl WordPieceTokenizer {
    fn from_tokenizer_json(raw: &str) -> Result<Self> {
        let parsed: JsonValue =
            serde_json::from_str(raw).context("failed to parse bert-zh-tokenizer.json")?;
        let mut vocab = HashMap::new();
        if let Some(obj) = parsed
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
        {
            for (tok, id) in obj {
                if let Some(n) = id.as_i64() {
                    vocab.insert(tok.clone(), n);
                }
            }
        }
        if vocab.is_empty() {
            anyhow::bail!("bert-zh-tokenizer.json contains no model.vocab entries");
        }
        let cls_id = vocab.get("[CLS]").copied().unwrap_or(101);
        let sep_id = vocab.get("[SEP]").copied().unwrap_or(102);
        let unk_id = vocab.get("[UNK]").copied().unwrap_or(100);
        Ok(Self {
            vocab,
            cls_id,
            sep_id,
            unk_id,
        })
    }

    fn from_vocab_txt(raw: &str) -> Self {
        let mut vocab = HashMap::new();
        for (idx, line) in raw.lines().enumerate() {
            let tok = line.trim();
            if !tok.is_empty() {
                vocab.insert(tok.to_string(), idx as i64);
            }
        }
        let cls_id = vocab.get("[CLS]").copied().unwrap_or(101);
        let sep_id = vocab.get("[SEP]").copied().unwrap_or(102);
        let unk_id = vocab.get("[UNK]").copied().unwrap_or(100);
        Self {
            vocab,
            cls_id,
            sep_id,
            unk_id,
        }
    }

    /// Encode Chinese `norm_text` char-by-char (exact parity with Chinese RoBERTa single-char
    /// alignment to `word2ph` in GPT-SoVITS).
    fn encode_for_word2ph(&self, norm_text: &str) -> Vec<i64> {
        let mut ids = Vec::with_capacity(norm_text.chars().count() + 2);
        ids.push(self.cls_id);
        for ch in norm_text.chars() {
            let key = ch.to_lowercase().to_string();
            let id = self
                .vocab
                .get(&key)
                .or_else(|| self.vocab.get(&ch.to_string()))
                .copied()
                .unwrap_or(self.unk_id);
            ids.push(id);
        }
        ids.push(self.sep_id);
        ids
    }
}

struct LoadedBert {
    session: Session,
    tokenizer: WordPieceTokenizer,
}

pub struct BertEngine {
    data_dir: PathBuf,
    cpu_threads: usize,
    loaded: Option<LoadedBert>,
    warned_missing: bool,
}

impl BertEngine {
    pub fn new(data_dir: impl AsRef<Path>, cpu_threads: usize) -> Self {
        Self {
            data_dir: data_dir.as_ref().to_path_buf(),
            cpu_threads,
            loaded: None,
            warned_missing: false,
        }
    }

    pub(crate) fn features_for_segment(&mut self, seg: &PreprocessedSegment) -> Result<Vec<f32>> {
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
                    let feat = self.compute_zh_features(norm_text, word2ph)?;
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

    pub fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    pub fn unload(&mut self) {
        if self.loaded.take().is_some() {
            info!("unloaded Chinese RoBERTa INT8 session (idle reclamation)");
        }
    }

    fn ensure_loaded(&mut self) -> Result<bool> {
        if self.loaded.is_some() {
            return Ok(true);
        }
        let base_dir = self.data_dir.join("base");
        let pack_candidates = [
            base_dir.join("bert-zh-int8.gsvpack"),
            base_dir.join("bert-zh-int8"),
        ];
        for cand in &pack_candidates {
            if cand.exists() {
                let container = PackContainer::open(cand)?;
                let onnx_name = if container.has_entry("bert-zh-int8.onnx") {
                    "bert-zh-int8.onnx"
                } else {
                    "bert.onnx"
                };
                let model_bytes = container.read_entry(onnx_name)?;
                let tokenizer = if container.has_entry("bert-zh-tokenizer.json") {
                    WordPieceTokenizer::from_tokenizer_json(
                        &container.read_utf8("bert-zh-tokenizer.json")?,
                    )?
                } else if container.has_entry("tokenizer.json") {
                    WordPieceTokenizer::from_tokenizer_json(&container.read_utf8("tokenizer.json")?)?
                } else {
                    WordPieceTokenizer::from_vocab_txt(&container.read_utf8("vocab.txt")?)
                };
                let env = shared_ort_env()?;
                let session = Session::builder(env)
                    .map_err(ort_err)?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(ort_err)?
                    .with_intra_threads(self.cpu_threads)
                    .map_err(ort_err)?
                    .with_inter_threads(1)
                    .map_err(ort_err)?
                    .commit_from_memory(model_bytes.as_ref())
                    .map_err(ort_err)
                    .with_context(|| format!("failed to load BERT ONNX from {}", cand.display()))?;
                info!("loaded Chinese RoBERTa INT8 from {}", cand.display());
                self.loaded = Some(LoadedBert { session, tokenizer });
                return Ok(true);
            }
        }

        // Also support loose files directly in `<data_dir>/base/`
        let loose_onnx = base_dir.join("bert-zh-int8.onnx");
        if loose_onnx.is_file() {
            let tok_json = base_dir.join("bert-zh-tokenizer.json");
            let vocab_txt = base_dir.join("vocab.txt");
            let tokenizer = if tok_json.is_file() {
                WordPieceTokenizer::from_tokenizer_json(&std::fs::read_to_string(&tok_json)?)?
            } else {
                WordPieceTokenizer::from_vocab_txt(&std::fs::read_to_string(&vocab_txt)?)
            };
            let env = shared_ort_env()?;
            let session = Session::builder(env)
                .map_err(ort_err)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(ort_err)?
                .with_intra_threads(self.cpu_threads)
                .map_err(ort_err)?
                .with_inter_threads(1)
                .map_err(ort_err)?
                .commit_from_file(&loose_onnx)
                .map_err(ort_err)?;
            info!("loaded Chinese RoBERTa INT8 from {}", loose_onnx.display());
            self.loaded = Some(LoadedBert { session, tokenizer });
            return Ok(true);
        }

        if !self.warned_missing {
            warn!(
                "base/bert-zh-int8.gsvpack not found under {}; falling back to zero BERT features for Chinese",
                base_dir.display()
            );
            self.warned_missing = true;
        }
        Ok(false)
    }

    /// Compute `[1024, sum(word2ph)]` Chinese BERT features for a normalized Chinese span.
    /// Falls back to zeros if `bert-zh-int8` is not installed locally.
    pub fn compute_zh_features(&mut self, norm_text: &str, word2ph: &[usize]) -> Result<Vec<f32>> {
        let total_phones: usize = word2ph.iter().sum();
        if total_phones == 0 {
            return Ok(Vec::new());
        }
        if !self.ensure_loaded()? {
            return Ok(vec![0.0_f32; BERT_DIM * total_phones]);
        }

        let loaded = self.loaded.as_mut().unwrap();
        let ids = loaded.tokenizer.encode_for_word2ph(norm_text);
        let seq_len = ids.len();
        let input_ids = Array2::from_shape_vec((1, seq_len), ids)?;
        let attention_mask = Array2::from_elem((1, seq_len), 1_i64);
        let token_type_ids = Array2::from_elem((1, seq_len), 0_i64);

        let outputs = loaded.session.run(ort::inputs![
            "input_ids" => TensorRef::from_array_view(&input_ids)?,
            "attention_mask" => TensorRef::from_array_view(&attention_mask)?,
            "token_type_ids" => TensorRef::from_array_view(&token_type_ids)?,
        ])?;

        let hidden = outputs
            .get("hidden_state")
            .unwrap_or(&outputs[0])
            .try_extract_array::<f32>()
            .context("failed to extract BERT hidden_state tensor")?;
        let shape = hidden.shape();
        if shape.len() != 3 || shape[2] != BERT_DIM {
            anyhow::bail!("unexpected BERT hidden_state shape: {shape:?}, expected [1, S, 1024]");
        }

        // Expand token embeddings [1..seq_len-1] according to word2ph into [1024, total_phones] C-order.
        let inner_tokens = shape[1].saturating_sub(2);
        let mut out = vec![0.0_f32; BERT_DIM * total_phones];
        let mut ph_cursor = 0usize;
        for (tok_i, &repeat) in word2ph.iter().enumerate() {
            let src_i = if tok_i < inner_tokens {
                tok_i + 1
            } else {
                inner_tokens.max(1)
            };
            for _ in 0..repeat {
                if ph_cursor >= total_phones {
                    break;
                }
                for d in 0..BERT_DIM {
                    out[d * total_phones + ph_cursor] = hidden[[0, src_i, d]];
                }
                ph_cursor += 1;
            }
        }
        Ok(out)
    }
}
