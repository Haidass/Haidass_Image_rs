//! End-to-end real ONNX Runtime (`ort` 2.0) integration test!
//!
//! Synthesizes minimal, 100%-spec-compliant Opset-17 ONNX models in pure Rust (zero Python needed):
//! - `base/bert-zh-int8.gsvpack` (`bert-zh-int8.onnx` + `bert-zh-tokenizer.json`)
//! - `voices/synth_v2pro.gsvpack` (`t2s_encoder.onnx`, `t2s_fsdec.onnx`, `t2s_sdec.onnx`, `vits.onnx`, `ref_cache.bin`, `voice.json`)
//!
//! Verifies that `OnnxBackend` loads every `.onnx` directly from mmap'd `ZIP_STORED` `.gsvpack`,
//! executes RoBERTa -> T2S encoder -> T2S prefill -> multi-step KV-cache decode until EOS -> VITS -> WAV,
//! and cleanly unloads sessions during Stage-1 idle reclamation.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde_json::json;
use tempfile::tempdir;

use umeko_local::audio::encode_pcm16_wav;
use umeko_local::inference::onnx_backend::OnnxBackend;
use umeko_local::inference::{InferenceBackend, SynthesisParams};
use umeko_local::pack::{write_stored_pack, RefCache, VoiceRegistry};
use umeko_local::text::lang_pack::LangPackRegistry;

// ---------- Minimal ONNX Opset-17 Protobuf Builder (zero external deps) ----------

const DTYPE_FLOAT: i32 = 1;
const DTYPE_INT64: i32 = 7;

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn push_varint_field(field: u32, v: u64, out: &mut Vec<u8>) {
    encode_varint(((field as u64) << 3) | 0, out);
    encode_varint(v, out);
}

fn push_bytes_field(field: u32, data: &[u8], out: &mut Vec<u8>) {
    encode_varint(((field as u64) << 3) | 2, out);
    encode_varint(data.len() as u64, out);
    out.extend_from_slice(data);
}

fn push_str_field(field: u32, s: &str, out: &mut Vec<u8>) {
    push_bytes_field(field, s.as_bytes(), out);
}

enum Dim<'a> {
    Val(i64),
    Param(&'a str),
}

fn value_info(name: &str, dtype: i32, dims: &[Dim<'_>]) -> Vec<u8> {
    let mut shape = Vec::new();
    for d in dims {
        let mut dim_msg = Vec::new();
        match d {
            Dim::Val(v) => push_varint_field(1, *v as u64, &mut dim_msg),
            Dim::Param(s) => push_str_field(2, s, &mut dim_msg),
        }
        push_bytes_field(1, &dim_msg, &mut shape);
    }
    let mut tensor_type = Vec::new();
    push_varint_field(1, dtype as u64, &mut tensor_type);
    push_bytes_field(2, &shape, &mut tensor_type);

    let mut type_proto = Vec::new();
    push_bytes_field(1, &tensor_type, &mut type_proto);

    let mut vi = Vec::new();
    push_str_field(1, name, &mut vi);
    push_bytes_field(2, &type_proto, &mut vi);
    vi
}

fn tensor_i64(name: &str, dims: &[i64], vals: &[i64]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        push_varint_field(1, d as u64, &mut t);
    }
    push_varint_field(2, DTYPE_INT64 as u64, &mut t);
    push_str_field(8, name, &mut t);
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    push_bytes_field(9, &raw, &mut t);
    t
}

fn tensor_f32(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        push_varint_field(1, d as u64, &mut t);
    }
    push_varint_field(2, DTYPE_FLOAT as u64, &mut t);
    push_str_field(8, name, &mut t);
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    push_bytes_field(9, &raw, &mut t);
    t
}

fn attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut a = Vec::new();
    push_str_field(1, name, &mut a);
    push_varint_field(3, val as u64, &mut a);
    push_varint_field(20, 2, &mut a); // INT
    a
}

fn attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    push_str_field(1, name, &mut a);
    for &v in vals {
        push_varint_field(8, v as u64, &mut a);
    }
    push_varint_field(20, 7, &mut a); // INTS
    a
}

fn attr_tensor(name: &str, tensor_proto: &[u8]) -> Vec<u8> {
    let mut a = Vec::new();
    push_str_field(1, name, &mut a);
    push_bytes_field(5, tensor_proto, &mut a);
    push_varint_field(20, 4, &mut a); // TENSOR
    a
}

fn node(op: &str, name: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        push_str_field(1, i, &mut n);
    }
    for o in outputs {
        push_str_field(2, o, &mut n);
    }
    push_str_field(3, name, &mut n);
    push_str_field(4, op, &mut n);
    for a in attrs {
        push_bytes_field(5, a, &mut n);
    }
    n
}

fn build_model(
    graph_name: &str,
    inputs: &[Vec<u8>],
    outputs: &[Vec<u8>],
    initializers: &[Vec<u8>],
    nodes: &[Vec<u8>],
) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        push_bytes_field(1, n, &mut g);
    }
    push_str_field(2, graph_name, &mut g);
    for init in initializers {
        push_bytes_field(5, init, &mut g);
    }
    for inp in inputs {
        push_bytes_field(11, inp, &mut g);
    }
    for out in outputs {
        push_bytes_field(12, out, &mut g);
    }

    let mut opset = Vec::new();
    push_str_field(1, "", &mut opset);
    push_varint_field(2, 17, &mut opset);

    let mut m = Vec::new();
    push_varint_field(1, 9, &mut m); // ir_version = 9
    push_bytes_field(7, &g, &mut m);
    push_bytes_field(8, &opset, &mut m);
    m
}

// ---------- 5 SPEC v1 Compliant Synthetic ONNX Graphs ----------

/// `bert-zh-int8.onnx`: (input_ids, attention_mask, token_type_ids) [1, S] -> hidden_state [1, S, 1024]
fn make_bert_onnx() -> Vec<u8> {
    let inputs = vec![
        value_info("input_ids", DTYPE_INT64, &[Dim::Val(1), Dim::Param("S")]),
        value_info("attention_mask", DTYPE_INT64, &[Dim::Val(1), Dim::Param("S")]),
        value_info("token_type_ids", DTYPE_INT64, &[Dim::Val(1), Dim::Param("S")]),
    ];
    let outputs = vec![value_info(
        "hidden_state",
        DTYPE_FLOAT,
        &[Dim::Val(1), Dim::Param("S"), Dim::Val(1024)],
    )];
    let inits = vec![
        tensor_i64("dim_1024", &[1], &[1024]),
        tensor_f32("scale", &[1], &[0.001]),
        tensor_i64("axis_2", &[1], &[2]),
    ];
    let nodes = vec![
        node("Add", "n1", &["input_ids", "attention_mask"], &["s1"], &[]),
        node("Add", "n2", &["s1", "token_type_ids"], &["s2"], &[]),
        node("Cast", "n3", &["s2"], &["s2_f"], &[attr_int("to", DTYPE_FLOAT as i64)]),
        node("Mul", "n4", &["s2_f", "scale"], &["s2_sc"], &[]),
        node("Unsqueeze", "n5", &["s2_sc", "axis_2"], &["s2_3d"], &[]),
        node("Shape", "n6", &["s2"], &["sh_1s"], &[]),
        node("Concat", "n7", &["sh_1s", "dim_1024"], &["sh_1s1024"], &[attr_int("axis", 0)]),
        node("Expand", "n8", &["s2_3d", "sh_1s1024"], &["hidden_state"], &[]),
    ];
    build_model("bert_zh", &inputs, &outputs, &inits, &nodes)
}

/// `t2s_encoder.onnx`: (phoneme_ids [1, L], bert_features [1, 1024, L]) -> x [1, L, 512]
fn make_t2s_encoder_onnx() -> Vec<u8> {
    let inputs = vec![
        value_info("phoneme_ids", DTYPE_INT64, &[Dim::Val(1), Dim::Param("L")]),
        value_info(
            "bert_features",
            DTYPE_FLOAT,
            &[Dim::Val(1), Dim::Val(1024), Dim::Param("L")],
        ),
    ];
    let outputs = vec![value_info(
        "x",
        DTYPE_FLOAT,
        &[Dim::Val(1), Dim::Param("L"), Dim::Val(512)],
    )];
    let inits = vec![
        tensor_i64("axis_2", &[1], &[2]),
        tensor_i64("dim_512", &[1], &[512]),
    ];
    let nodes = vec![
        node("Cast", "c1", &["phoneme_ids"], &["ph_f"], &[attr_int("to", DTYPE_FLOAT as i64)]),
        node("Unsqueeze", "u1", &["ph_f", "axis_2"], &["ph_3d"], &[]),
        node(
            "ReduceMean",
            "rm",
            &["bert_features"],
            &["b_mean"],
            &[attr_ints("axes", &[1]), attr_int("keepdims", 1)],
        ),
        node("Transpose", "tr", &["b_mean"], &["b_t"], &[attr_ints("perm", &[0, 2, 1])]),
        node("Add", "add", &["ph_3d", "b_t"], &["comb"], &[]),
        node("Shape", "sh", &["phoneme_ids"], &["sh_1l"], &[]),
        node("Concat", "cc", &["sh_1l", "dim_512"], &["sh_1l512"], &[attr_int("axis", 0)]),
        node("Expand", "ex", &["comb", "sh_1l512"], &["x"], &[]),
    ];
    build_model("t2s_encoder", &inputs, &outputs, &inits, &nodes)
}

/// `t2s_fsdec.onnx`: (x [1, L, 512], prompts [1, P]) -> (logits [1, 1025], k_cache [2, 1, L+P, 512], v_cache [2, 1, L+P, 512])
fn make_t2s_fsdec_onnx() -> Vec<u8> {
    let inputs = vec![
        value_info("x", DTYPE_FLOAT, &[Dim::Val(1), Dim::Param("L"), Dim::Val(512)]),
        value_info("prompts", DTYPE_INT64, &[Dim::Val(1), Dim::Param("P")]),
    ];
    let outputs = vec![
        value_info("logits", DTYPE_FLOAT, &[Dim::Val(1), Dim::Val(1025)]),
        value_info(
            "k_cache",
            DTYPE_FLOAT,
            &[Dim::Val(2), Dim::Val(1), Dim::Param("T"), Dim::Val(512)],
        ),
        value_info(
            "v_cache",
            DTYPE_FLOAT,
            &[Dim::Val(2), Dim::Val(1), Dim::Param("T"), Dim::Val(512)],
        ),
    ];
    let mut logits_init = vec![-2.0_f32; 1025];
    logits_init[77] = 10.0;
    let inits = vec![
        tensor_i64("axis_2", &[1], &[2]),
        tensor_i64("axis_0", &[1], &[0]),
        tensor_i64("dim_512", &[1], &[512]),
        tensor_f32("const_logits", &[1, 1025], &logits_init),
    ];
    let nodes = vec![
        node("Cast", "c1", &["prompts"], &["p_f"], &[attr_int("to", DTYPE_FLOAT as i64)]),
        node("Unsqueeze", "u1", &["p_f", "axis_2"], &["p_3d"], &[]),
        node("Shape", "sh", &["prompts"], &["sh_1p"], &[]),
        node("Concat", "cc1", &["sh_1p", "dim_512"], &["sh_1p512"], &[attr_int("axis", 0)]),
        node("Expand", "ex", &["p_3d", "sh_1p512"], &["p_emb"], &[]),
        node("Concat", "cc2", &["x", "p_emb"], &["kv_1"], &[attr_int("axis", 1)]),
        node("Unsqueeze", "u2", &["kv_1", "axis_0"], &["kv_u"], &[]),
        node("Concat", "cc3", &["kv_u", "kv_u"], &["k_cache"], &[attr_int("axis", 0)]),
        node("Identity", "id1", &["k_cache"], &["v_cache"], &[]),
        node("Identity", "id2", &["const_logits"], &["logits"], &[]),
    ];
    build_model("t2s_fsdec", &inputs, &outputs, &inits, &nodes)
}

/// `t2s_sdec.onnx`: (next_token [1,1], y_pos [1], k_cache [2,1,T,512], v_cache [2,1,T,512])
///   -> (logits [1,1025], new_k_cache [2,1,T+1,512], new_v_cache [2,1,T+1,512])
/// Emits token 88 until `y_pos >= eos_at_pos`, then emits EOS (1024).
fn make_t2s_sdec_onnx(eos_at_pos: i64) -> Vec<u8> {
    let inputs = vec![
        value_info("next_token", DTYPE_INT64, &[Dim::Val(1), Dim::Val(1)]),
        value_info("y_pos", DTYPE_INT64, &[Dim::Val(1)]),
        value_info(
            "k_cache",
            DTYPE_FLOAT,
            &[Dim::Val(2), Dim::Val(1), Dim::Param("T"), Dim::Val(512)],
        ),
        value_info(
            "v_cache",
            DTYPE_FLOAT,
            &[Dim::Val(2), Dim::Val(1), Dim::Param("T"), Dim::Val(512)],
        ),
    ];
    let outputs = vec![
        value_info("logits", DTYPE_FLOAT, &[Dim::Val(1), Dim::Val(1025)]),
        value_info(
            "new_k_cache",
            DTYPE_FLOAT,
            &[Dim::Val(2), Dim::Val(1), Dim::Param("T1"), Dim::Val(512)],
        ),
        value_info(
            "new_v_cache",
            DTYPE_FLOAT,
            &[Dim::Val(2), Dim::Val(1), Dim::Param("T1"), Dim::Val(512)],
        ),
    ];
    let mut tok_logits = vec![-2.0_f32; 1025];
    tok_logits[88] = 10.0;
    let mut eos_logits = vec![-2.0_f32; 1025];
    eos_logits[1024] = 12.0;

    let inits = vec![
        tensor_i64("kv_step_shape", &[4], &[2, 1, 1, 512]),
        tensor_i64("eos_thresh", &[1], &[eos_at_pos]),
        tensor_f32("tok_logits", &[1, 1025], &tok_logits),
        tensor_f32("eos_logits", &[1, 1025], &eos_logits),
    ];
    let nodes = vec![
        node("Cast", "c1", &["next_token"], &["t_f"], &[attr_int("to", DTYPE_FLOAT as i64)]),
        node("Expand", "ex", &["t_f", "kv_step_shape"], &["step_kv"], &[]),
        node("Concat", "ck", &["k_cache", "step_kv"], &["new_k_cache"], &[attr_int("axis", 2)]),
        node("Concat", "cv", &["v_cache", "step_kv"], &["new_v_cache"], &[attr_int("axis", 2)]),
        node("GreaterOrEqual", "ge", &["y_pos", "eos_thresh"], &["is_eos"], &[]),
        node("Where", "wh", &["is_eos", "eos_logits", "tok_logits"], &["logits"], &[]),
    ];
    build_model("t2s_sdec", &inputs, &outputs, &inits, &nodes)
}

/// `vits.onnx`: (pred_semantic [1,1,T_sem], text_seq [1,L_text], ge [1,512,1], speed [1], noise_scale [1])
///   -> audio [1, 1, 3200]
fn make_vits_onnx() -> Vec<u8> {
    let inputs = vec![
        value_info("pred_semantic", DTYPE_INT64, &[Dim::Val(1), Dim::Val(1), Dim::Param("T_sem")]),
        value_info("text_seq", DTYPE_INT64, &[Dim::Val(1), Dim::Param("L_text")]),
        value_info("ge", DTYPE_FLOAT, &[Dim::Val(1), Dim::Val(512), Dim::Val(1)]),
        value_info("speed", DTYPE_FLOAT, &[Dim::Val(1)]),
        value_info("noise_scale", DTYPE_FLOAT, &[Dim::Val(1)]),
    ];
    let outputs = vec![value_info(
        "audio",
        DTYPE_FLOAT,
        &[Dim::Val(1), Dim::Val(1), Dim::Val(3200)],
    )];
    let wave_pattern: Vec<f32> = (0..3200)
        .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 32000.0).sin())
        .collect();
    let inits = vec![
        tensor_f32("base_wave", &[1, 1, 3200], &wave_pattern),
        tensor_f32("tiny", &[1], &[1e-5]),
    ];
    let nodes = vec![
        node("Cast", "c1", &["pred_semantic"], &["ps_f"], &[attr_int("to", DTYPE_FLOAT as i64)]),
        node("ReduceMean", "r1", &["ps_f"], &["m1"], &[attr_int("keepdims", 0)]),
        node("Cast", "c2", &["text_seq"], &["ts_f"], &[attr_int("to", DTYPE_FLOAT as i64)]),
        node("ReduceMean", "r2", &["ts_f"], &["m2"], &[attr_int("keepdims", 0)]),
        node("ReduceMean", "r3", &["ge"], &["m3"], &[attr_int("keepdims", 0)]),
        node("Add", "a1", &["m1", "m2"], &["s1"], &[]),
        node("Add", "a2", &["s1", "m3"], &["s2"], &[]),
        node("Mul", "mul1", &["s2", "tiny"], &["s3"], &[]),
        node("Add", "a3", &["s3", "speed"], &["s4"], &[]),
        node("Add", "a4", &["s4", "noise_scale"], &["gain"], &[]),
        node("Mul", "mul2", &["base_wave", "gain"], &["audio"], &[]),
    ];
    // Touch attr_tensor once to keep helper warning-free
    let _ = attr_tensor;
    build_model("vits_unified", &inputs, &outputs, &inits, &nodes)
}

#[test]
fn real_ort_end_to_end_v2proplus_pipeline_and_idle_unload() {
    let dir = tempdir().unwrap();
    let base_dir = dir.path().join("base");
    let voices_dir = dir.path().join("voices");
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::create_dir_all(&voices_dir).unwrap();

    // 1. Pack `base/bert-zh-int8.gsvpack`
    let bert_onnx = make_bert_onnx();
    let tok_json = json!({
        "model": {
            "vocab": {
                "[UNK]": 100,
                "[CLS]": 101,
                "[SEP]": 102,
                "你": 872,
                "好": 1962,
                "世": 686,
                "界": 4518,
                "。": 511
            }
        }
    })
    .to_string();
    write_stored_pack(
        base_dir.join("bert-zh-int8.gsvpack"),
        &[
            ("bert-zh-int8.onnx", &bert_onnx),
            ("bert-zh-tokenizer.json", tok_json.as_bytes()),
        ],
    )
    .unwrap();

    // 2. Pack `voices/base-v2proplus.gsvpack` + `voices/narrator_test.refpack`
    let l_prompt = 4usize;
    let t2s_enc = make_t2s_encoder_onnx();
    let t2s_fs = make_t2s_fsdec_onnx();
    let t2s_sd = make_t2s_sdec_onnx((l_prompt + 3) as i64);
    let vits = make_vits_onnx();

    let base_meta = json!({
        "schema_version": 1,
        "name": "base-v2proplus",
        "slug": "base-v2proplus",
        "is_base_only": true,
        "arch": "v2ProPlus",
        "ge_dim": 512,
        "t2s_num_layers": 2,
        "t2s_hidden_dim": 512
    });
    write_stored_pack(
        voices_dir.join("base-v2proplus.gsvpack"),
        &[
            ("voice.json", base_meta.to_string().as_bytes()),
            ("t2s_encoder.onnx", &t2s_enc),
            ("t2s_fsdec.onnx", &t2s_fs),
            ("t2s_sdec.onnx", &t2s_sd),
            ("vits.onnx", &vits),
        ],
    )
    .unwrap();

    let ref_bytes = RefCache {
        ref_phones: vec![10, 20, 30],
        bert_dim: 1024,
        ref_bert: vec![0.05; 1024 * 3],
        prompt_semantic: vec![11, 22, 33, 44],
        ge: vec![0.3; 512],
        flags: 0,
    }
    .to_bytes()
    .unwrap();

    let voice_meta = json!({
        "schema_version": 1,
        "name": "播音女声",
        "slug": "narrator_test",
        "ref_text": "科技改变生活。",
        "ref_lang": "zh",
        "is_default": true,
        "base_pack": "base-v2proplus",
        "arch": "v2ProPlus",
        "sample_rate": 32000,
        "semantic_hz": 50,
        "eos_token": 1024,
        "t2s_num_layers": 2,
        "t2s_hidden_dim": 512,
        "ge_dim": 512
    });
    write_stored_pack(
        voices_dir.join("narrator_test.refpack"),
        &[
            ("voice.json", voice_meta.to_string().as_bytes()),
            ("ref_cache.bin", &ref_bytes),
        ],
    )
    .unwrap();

    // 3. Execute real OnnxBackend end-to-end!
    let registry = VoiceRegistry::new(dir.path()).unwrap();
    let voice = registry.resolve(Some("播音女声")).unwrap();
    let lang_packs = Arc::new(LangPackRegistry::new(dir.path()));
    let backend = OnnxBackend::new(dir.path(), 2, lang_packs);

    let params = SynthesisParams {
        text: "你好世界。".to_string(),
        text_lang: "zh".to_string(),
        speed_factor: 1.0,
        top_k: 1,
        top_p: 1.0,
        temperature: 1.0,
        cut_punc: String::new(),
        max_sec: 10.0,
        seed: Some(42),
    };
    let cancel = AtomicBool::new(false);
    let res = backend
        .synthesize(&voice, &params, &cancel, Box::new(|_, _, _| {}))
        .expect("real ORT end-to-end synthesis failed");

    assert_eq!(res.sample_rate, 32000);
    assert_eq!(res.samples.len(), 3200);
    assert!(res.samples.iter().any(|&s| s.abs() > 0.01));

    let wav = encode_pcm16_wav(&res.samples, res.sample_rate).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");

    // Verify status reports both ONNX voice sessions and lazy BERT loaded
    let st = backend.status();
    assert!(st.initialized);
    assert!(st.bert_loaded);
    assert_eq!(st.loaded_voice.as_deref(), Some("播音女声"));
    assert_eq!(st.loaded_arch.as_deref(), Some("v2ProPlus"));

    // Verify Stage-1 idle reclamation unloads all sessions cleanly
    backend.unload_idle();
    let st_after = backend.status();
    assert!(!st_after.initialized);
    assert!(!st_after.bert_loaded);
}

#[test]
fn native_clone_cli_creates_a_verified_shared_base_refpack() {
    use std::process::Command;
    use umeko_local::pack::{sha256_hex, PackContainer};

    let root = tempdir().unwrap();
    let voices = root.path().join("voices");
    std::fs::create_dir(&voices).unwrap();
    let base = voices.join("base.gsvpack");
    let pack = root.path().join("encoders.clonepack");
    let reference = root.path().join("reference.wav");
    let output = voices.join("clone.refpack");
    let hash = "0123456789abcdef".repeat(4);
    let model = b"fixture base member";
    let base_json = json!({
        "name": "base", "slug": "base", "arch": "v2ProPlus", "ge_dim": 512,
        "is_base_only": true, "source_weight_sha256": {"sovits_weights.pth": hash},
        "sha256": {
            "t2s_encoder.onnx": sha256_hex(model), "t2s_fsdec.onnx": sha256_hex(model),
            "t2s_sdec.onnx": sha256_hex(model), "vits.onnx": sha256_hex(model)
        }
    });
    write_stored_pack(
        &base,
        &[
            ("voice.json", base_json.to_string().as_bytes()),
            ("t2s_encoder.onnx", model),
            ("t2s_fsdec.onnx", model),
            ("t2s_sdec.onnx", model),
            ("vits.onnx", model),
        ],
    )
    .unwrap();
    let semantic = build_model(
        "semantic",
        &[value_info(
            "audio16",
            DTYPE_FLOAT,
            &[Dim::Val(1), Dim::Param("samples")],
        )],
        &[value_info("semantic", DTYPE_INT64, &[Dim::Val(2)])],
        &[],
        &[node(
            "Constant",
            "tokens",
            &[],
            &["semantic"],
            &[attr_tensor("value", &tensor_i64("", &[2], &[11, 22]))],
        )],
    );
    let style = build_model(
        "style",
        &[
            value_info(
                "spectrum",
                DTYPE_FLOAT,
                &[Dim::Val(1), Dim::Val(704), Dim::Param("frames")],
            ),
            value_info(
                "fbank",
                DTYPE_FLOAT,
                &[Dim::Val(1), Dim::Param("mel_frames"), Dim::Val(80)],
            ),
        ],
        &[value_info("ge", DTYPE_FLOAT, &[Dim::Val(512)])],
        &[],
        &[node(
            "Constant",
            "embedding",
            &[],
            &["ge"],
            &[attr_tensor("value", &tensor_f32("", &[512], &[0.25; 512]))],
        )],
    );
    let encoder_json = json!({
        "schema_version": 1, "arch": "v2ProPlus", "ge_dim": 512, "sovits_sha256": hash,
        "filter_length": 2048, "hop_length": 640, "win_length": 2048,
        "sha256": {"semantic.onnx": sha256_hex(&semantic), "style.onnx": sha256_hex(&style)}
    });
    write_stored_pack(
        &pack,
        &[
            ("clone.json", encoder_json.to_string().as_bytes()),
            ("semantic.onnx", &semantic),
            ("style.onnx", &style),
        ],
    )
    .unwrap();
    let pcm: Vec<_> = (0..3 * 16_000)
        .map(|i| ((i as f32 * 0.1).sin()) * 0.3)
        .collect();
    std::fs::write(&reference, encode_pcm16_wav(&pcm, 16_000).unwrap()).unwrap();

    let mut cli = Command::new(env!("CARGO_BIN_EXE_umeko-local"));
    cli.arg("--data-dir")
        .arg(root.path())
        .arg("clone")
        .arg("--reference")
        .arg(&reference)
        .args(["--ref-text", "A reference sentence.", "--ref-lang", "en"])
        .arg("--base-pack")
        .arg(&base)
        .arg("--encoder-pack")
        .arg(&pack)
        .arg("--output")
        .arg(&output)
        .args(["--threads", "1"]);
    let generated = cli.output().unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let original = std::fs::read(&output).unwrap();
    assert!(!cli.output().unwrap().status.success());
    assert_eq!(std::fs::read(&output).unwrap(), original);
    let voice = VoiceRegistry::new(root.path())
        .unwrap()
        .resolve(Some("clone"))
        .unwrap();
    assert_eq!(voice.meta.base_pack.as_deref(), Some("base"));
    voice.verify_integrity().unwrap();
    let cache = voice.load_ref_cache().unwrap();
    assert_eq!(cache.prompt_semantic, [11, 22]);
    assert_eq!(cache.ge, vec![0.25; 512]);
    let entries = PackContainer::open(&output).unwrap().list_entries();
    assert_eq!(entries.len(), 2);
}
