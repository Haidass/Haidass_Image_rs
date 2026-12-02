use std::path::Path;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use base64::Engine as _;
use serde_json::{json, Value};
use tempfile::tempdir;
use tower::ServiceExt;

use umeko_local::config::{BackendKind, EngineConfig};
use umeko_local::pack::{write_stored_pack, RefCache};
use umeko_local::server::build_router;

fn seed_mock_voices_and_langs(data_dir: &Path) {
    let voices_dir = data_dir.join("voices");
    let langs_dir = data_dir.join("langs");
    std::fs::create_dir_all(&voices_dir).unwrap();
    std::fs::create_dir_all(&langs_dir).unwrap();

    let ref_bytes = RefCache {
        ref_phones: vec![1, 2, 3, 4],
        bert_dim: 1024,
        ref_bert: vec![0.0; 1024 * 4],
        prompt_semantic: vec![10, 20, 30],
        ge: vec![0.25; 512],
        flags: 0,
    }
    .to_bytes()
    .unwrap();

    // Standalone v2 voice pack
    let mambo_meta = json!({
        "schema_version": 1,
        "name": "曼波",
        "slug": "mambo",
        "description": "曼波角色音色",
        "ref_text": "你好。",
        "ref_lang": "zh",
        "is_default": true,
        "arch": "v2",
        "ge_dim": 512
    });
    write_stored_pack(
        voices_dir.join("mambo.gsvpack"),
        &[
            ("voice.json", mambo_meta.to_string().as_bytes()),
            ("ref_cache.bin", &ref_bytes),
        ],
    )
    .unwrap();

    // Shared v2ProPlus base + narrator refpack
    let base_meta = json!({
        "schema_version": 1,
        "name": "base-v2proplus",
        "slug": "base-v2proplus",
        "is_base_only": true,
        "arch": "v2ProPlus",
        "ge_dim": 512
    });
    write_stored_pack(
        voices_dir.join("base-v2proplus.gsvpack"),
        &[
            ("voice.json", base_meta.to_string().as_bytes()),
            ("t2s_encoder.onnx", b"stub"),
            ("t2s_fsdec.onnx", b"stub"),
            ("t2s_sdec.onnx", b"stub"),
            ("vits.onnx", b"stub"),
        ],
    )
    .unwrap();

    let narrator_meta = json!({
        "schema_version": 1,
        "name": "播音女声",
        "slug": "narrator_female",
        "description": "正式中文女声旁白",
        "ref_text": "科技改变生活。",
        "ref_lang": "zh",
        "base_pack": "base-v2proplus",
        "arch": "v2ProPlus",
        "ge_dim": 512
    });
    write_stored_pack(
        voices_dir.join("narrator_female.refpack"),
        &[
            ("voice.json", narrator_meta.to_string().as_bytes()),
            ("ref_cache.bin", &ref_bytes),
        ],
    )
    .unwrap();

    // Pluggable custom language pack ("fr") loaded dynamically from OBS dir without recompile
    let fr_manifest = json!({
        "schema_version": 1,
        "lang": "fr",
        "version": "1.0.0",
        "engine": "dict_rules",
        "files": { "dict": "dict.tsv" }
    });
    write_stored_pack(
        langs_dir.join("lang-fr.gsvpack"),
        &[
            ("lang_manifest.json", fr_manifest.to_string().as_bytes()),
            ("dict.tsv", b"bonjour\tB AO1 N ZH UH1 R\n"),
        ],
    )
    .unwrap();
}

#[tokio::test]
async fn full_http_and_mcp_compatibility_flow() {
    let dir = tempdir().unwrap();
    seed_mock_voices_and_langs(dir.path());

    let cfg = EngineConfig {
        data_dir: dir.path().to_path_buf(),
        backend: BackendKind::Mock,
        api_token: Some("test-secret-token".to_string()),
        auth_required: true,
        base_path: "/services/voice".to_string(),
        ..EngineConfig::default()
    };
    let state = umeko_local::build_app_state(cfg).unwrap();
    let app = build_router(state);

    // 1. /healthz is public
    let resp = app
        .clone()
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. /tts rejects anonymous callers with 401 + {"message": ...}
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/tts")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"text":"你好"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // 3. GET /v1/voices returns both standalone v2 and shared-base v2ProPlus voices
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/services/voice/v1/voices")
                .header(header::AUTHORIZATION, "Bearer test-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let voices: Vec<Value> = serde_json::from_slice(&body).unwrap();
    assert_eq!(voices.len(), 2);
    assert!(voices.iter().any(|v| v["name"] == "曼波" && v["is_default"] == true));
    assert!(voices.iter().any(|v| v["name"] == "播音女声" && v["arch"] == "v2ProPlus"));

    // 4. POST /tts returns valid RIFF WAV + X-Voice + X-Inference-Ms, including custom OBS lang "fr"
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/tts")
                .header(header::AUTHORIZATION, "Bearer test-secret-token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"voice":"播音女声","text":"bonjour","text_lang":"fr","speed_factor":1.2,"max_sec":5.0}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/wav"
    );
    assert!(resp.headers().contains_key("x-voice"));
    assert!(resp.headers().contains_key("x-inference-ms"));
    let wav = axum::body::to_bytes(resp.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");

    // 5. Async job lifecycle: POST /v1/jobs -> poll GET /v1/jobs/{id} -> GET /audio
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/jobs")
                .header("x-api-key", "test-secret-token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"text":"你好，欢迎使用离线语音合成。","text_lang":"zh"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    assert!(resp.headers().contains_key(header::LOCATION));
    let created: Value =
        serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let job_id = created["id"].as_str().unwrap().to_string();

    let mut completed = false;
    for _ in 0..40 {
        let poll = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/jobs/{job_id}"))
                    .header(header::AUTHORIZATION, "Bearer test-secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: Value = serde_json::from_slice(
            &axum::body::to_bytes(poll.into_body(), 1024 * 1024).await.unwrap(),
        )
        .unwrap();
        if j["state"] == "completed" {
            completed = true;
            assert!(j["audio_url"].as_str().unwrap().ends_with("/audio"));
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert!(completed, "async job did not complete in time");

    let audio_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/jobs/{job_id}/audio"))
                .header(header::AUTHORIZATION, "Bearer test-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(audio_resp.status(), StatusCode::OK);
    let audio_bytes = axum::body::to_bytes(audio_resp.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(&audio_bytes[0..4], b"RIFF");

    // 6. Streamable HTTP MCP: GET returns 405 Allow: POST; POST runs initialize -> tools/list -> submit -> get_audio
    let get_mcp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/mcp")
                .header(header::AUTHORIZATION, "Bearer test-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_mcp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(get_mcp.headers().get(header::ALLOW).unwrap(), "POST");

    let mcp_call = |payload: Value| {
        let app_c = app.clone();
        async move {
            let r = app_c
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/mcp")
                        .header(header::AUTHORIZATION, "Bearer test-secret-token")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::OK);
            let b = axum::body::to_bytes(r.into_body(), 8 * 1024 * 1024)
                .await
                .unwrap();
            serde_json::from_slice::<Value>(&b).unwrap()
        }
    };

    let init = mcp_call(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})).await;
    assert_eq!(init["result"]["serverInfo"]["name"], "umeko-tts");

    let tools = mcp_call(json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})).await;
    assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 5);

    let sub = mcp_call(json!({
        "jsonrpc":"2.0",
        "id":3,
        "method":"tools/call",
        "params": {
            "name": "submit_synthesis",
            "arguments": {"voice": "曼波", "text": "你好世界", "text_lang": "zh"}
        }
    }))
    .await;
    let mcp_job_id = sub["result"]["structuredContent"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    for _ in 0..40 {
        let st = mcp_call(json!({
            "jsonrpc":"2.0","id":4,"method":"tools/call",
            "params": {"name":"get_job","arguments":{"job_id": mcp_job_id}}
        }))
        .await;
        if st["result"]["structuredContent"]["state"] == "completed" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }

    let audio_mcp = mcp_call(json!({
        "jsonrpc":"2.0","id":5,"method":"tools/call",
        "params": {"name":"get_audio","arguments":{"job_id": mcp_job_id}}
    }))
    .await;
    let audio_item = &audio_mcp["result"]["content"][0];
    assert_eq!(audio_item["type"], "audio");
    assert_eq!(audio_item["mimeType"], "audio/wav");
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(audio_item["data"].as_str().unwrap())
        .unwrap();
    assert_eq!(&decoded[0..4], b"RIFF");
}
