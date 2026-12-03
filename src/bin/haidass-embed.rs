use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use haidass_image_rs::embedding::{
    self, Bf16Weights, EmbeddingEncoder, HIDDEN_SIZE, MAX_CONTEXT, MODEL_ID, VOCAB_SIZE,
};
use haidass_image_rs::format::HimgFile;
use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use tokenizers::Tokenizer;

const MAX_BATCH: usize = 64;
const MAX_REQUEST_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Parser)]
#[command(
    version,
    about = "Local Qwen3-Embedding-4B inference and INT8 conversion"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Reads one OpenAI-style request from stdin, writes one response to stdout.
    Embed {
        /// Directory containing tokenizer.json and, for BF16, the official shards.
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, value_enum)]
        precision: Precision,
        /// Required with --precision int8.
        #[arg(long, required_if_eq("precision", "int8"))]
        int8_file: Option<PathBuf>,
        /// Reject an input with more tokens than this limit.
        #[arg(long, default_value_t = 2048)]
        max_tokens: usize,
        /// Rayon threads. Defaults to the system's available parallelism.
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Writes a Q8K128 checkpoint from official BF16 weights.
    Quantize {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    Bf16,
    Int8,
}

#[derive(Deserialize)]
struct Request {
    input: Input,
    model: Option<String>,
    #[serde(default = "default_dimensions")]
    dimensions: usize,
    #[serde(default)]
    encoding_format: EncodingFormat,
}

const fn default_dimensions() -> usize {
    HIDDEN_SIZE
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatch(Vec<Vec<u32>>),
}

impl Input {
    fn tokenize(self, tokenizer: &Tokenizer, limit: usize) -> Result<Vec<Vec<u32>>> {
        let encode = |text: String| -> Result<Vec<u32>> {
            ensure!(!text.is_empty(), "Text inputs must not be empty");
            let encoding = tokenizer
                .encode(text, true)
                .map_err(|err| anyhow::anyhow!("{err}"))?;
            Ok(encoding.get_ids().to_vec())
        };
        let tokens = match self {
            Self::Text(text) => vec![encode(text)?],
            Self::Texts(texts) => {
                validate_batch(texts.len())?;
                texts.into_iter().map(encode).collect::<Result<_>>()?
            }
            Self::Tokens(tokens) => vec![tokens],
            Self::TokenBatch(tokens) => tokens,
        };
        validate_batch(tokens.len())?;
        for item in &tokens {
            ensure!(
                !item.is_empty(),
                "Each input must contain at least one token"
            );
            ensure!(
                item.len() <= limit,
                "Input exceeds the configured limit of {limit} tokens"
            );
            ensure!(
                item.iter().all(|&id| (id as usize) < VOCAB_SIZE),
                "Invalid Qwen3 token ID"
            );
        }
        Ok(tokens)
    }
}

fn validate_batch(size: usize) -> Result<()> {
    ensure!(
        (1..=MAX_BATCH).contains(&size),
        "Input batch must contain 1 to {MAX_BATCH} items"
    );
    Ok(())
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Vector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct Row {
    object: &'static str,
    index: usize,
    embedding: Vector,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct Response {
    object: &'static str,
    model: String,
    data: Vec<Row>,
    usage: Usage,
}

fn read_request() -> Result<Request> {
    let mut json = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_REQUEST_BYTES + 1)
        .read_to_end(&mut json)?;
    ensure!(
        json.len() as u64 <= MAX_REQUEST_BYTES,
        "JSON request exceeds 4 MiB"
    );
    serde_json::from_slice(&json).context("Invalid embedding request")
}

fn run_encoder(
    encoder: &EmbeddingEncoder<'_>,
    tokens: Vec<Vec<u32>>,
    request: RequestOptions,
) -> Result<()> {
    let prompt_tokens = tokens.iter().map(Vec::len).sum();
    let mut data = Vec::with_capacity(tokens.len());
    for (index, token_ids) in tokens.into_iter().enumerate() {
        let values = encoder.embed(&token_ids, request.dimensions)?;
        let embedding = match request.encoding_format {
            EncodingFormat::Float => Vector::Float(values),
            EncodingFormat::Base64 => {
                let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
                Vector::Base64(base64::encode(bytes))
            }
        };
        data.push(Row {
            object: "embedding",
            index,
            embedding,
        });
    }
    let response = Response {
        object: "list",
        model: request.model,
        data,
        usage: Usage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    };
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, &response)?;
    stdout.write_all(b"\n")?;
    Ok(())
}

struct RequestOptions {
    model: String,
    dimensions: usize,
    encoding_format: EncodingFormat,
}

fn threads(value: Option<usize>) -> Result<()> {
    if let Some(count) = value {
        ensure!(
            (1..=128).contains(&count),
            "threads must be between 1 and 128"
        );
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build_global()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Embed {
            model_dir,
            precision,
            int8_file,
            max_tokens,
            threads: count,
        } => {
            ensure!(
                (1..=MAX_CONTEXT).contains(&max_tokens),
                "max-tokens must be 1 to {MAX_CONTEXT}"
            );
            threads(count)?;
            let Request {
                input,
                model,
                dimensions,
                encoding_format,
            } = read_request()?;
            ensure!(
                (32..=HIDDEN_SIZE).contains(&dimensions),
                "dimensions must be 32 to {HIDDEN_SIZE}"
            );
            let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
                .map_err(|err| anyhow::anyhow!("Loading tokenizer.json: {err}"))?;
            let tokens = input.tokenize(&tokenizer, max_tokens)?;
            let options = RequestOptions {
                model: model.unwrap_or_else(|| MODEL_ID.to_owned()),
                dimensions,
                encoding_format,
            };
            match precision {
                Precision::Bf16 => {
                    let weights = Bf16Weights::open(&model_dir)?;
                    run_encoder(&weights.encoder()?, tokens, options)
                }
                Precision::Int8 => {
                    let path = int8_file.context("--int8-file is required with INT8")?;
                    let weights = HimgFile::open(&path)?;
                    run_encoder(&EmbeddingEncoder::load_int8(&weights)?, tokens, options)
                }
            }
        }
        Command::Quantize {
            model_dir,
            output,
            threads: count,
        } => {
            threads(count)?;
            embedding::quantize_int8(&Bf16Weights::open(&model_dir)?, &output)
        }
    }
}
