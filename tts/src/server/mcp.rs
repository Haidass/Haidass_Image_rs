//! Stateless Streamable HTTP MCP endpoint (`POST /mcp`) strictly compatible with
//! `umeiko/umeko-tts-server` (`list_voices`, `submit_synthesis`, `get_job`, `get_audio`, `cancel_job`).

use std::sync::Arc;

use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::AppError;
use crate::server::routes_tts::{list_available_voices, submit_request};
use crate::server::schemas::{JobInfoResponse, TTSRequest};
use crate::server::AppState;

#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    #[allow(dead_code)]
    pub jsonrpc: Option<String>,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

pub async fn mcp_method_not_allowed() -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::ALLOW, HeaderValue::from_static("POST"));
    (
        StatusCode::METHOD_NOT_ALLOWED,
        headers,
        Json(json!({ "message": "MCP 使用 Streamable HTTP POST；请在客户端配置此入口" })),
    )
        .into_response()
}

pub async fn handle_mcp(
    State(state): State<Arc<AppState>>,
    Json(req): Json<JsonRpcRequest>,
) -> Response {
    // Notifications (no `id`) return 202 Accepted cleanly
    let Some(id) = req.id else {
        return StatusCode::ACCEPTED.into_response();
    };

    let response = match req.method.as_str() {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "umeko-tts",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "instructions": "Query list_voices, submit_synthesis, poll get_job until completed, then call get_audio to retrieve audio/wav."
            }
        }),
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": mcp_tool_definitions()
            }
        }),
        "tools/call" => {
            let name = req
                .params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let args = req
                .params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let tool_result = dispatch_tool(&state, name, args).await;
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": tool_result
            })
        }
        other => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {other}")
            }
        }),
    };

    (StatusCode::OK, Json(response)).into_response()
}

fn mcp_tool_definitions() -> Value {
    let job_schema = json!({
        "type": "object",
        "properties": {
            "job_id": { "type": "string", "pattern": "^[a-f0-9]{32}$" }
        },
        "required": ["job_id"],
        "additionalProperties": false
    });
    let empty_schema = json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    });

    json!([
        {
            "name": "list_voices",
            "description": "List available local voice names. Pass an exact name as voice when submitting synthesis.",
            "inputSchema": empty_schema
        },
        {
            "name": "submit_synthesis",
            "description": "Queue a TTS job and return its job id immediately. Poll get_job; this does not block on model inference.",
            "inputSchema": TTSRequest::json_schema()
        },
        {
            "name": "get_job",
            "description": "Read job state, queue position, progress, queue/inference time and audio duration.",
            "inputSchema": job_schema
        },
        {
            "name": "get_audio",
            "description": "Return a completed job as MCP audio/wav content.",
            "inputSchema": job_schema
        },
        {
            "name": "cancel_job",
            "description": "Cancel a queued or running job.",
            "inputSchema": job_schema
        }
    ])
}

async fn dispatch_tool(state: &AppState, name: &str, args: Value) -> Value {
    match dispatch_tool_inner(state, name, args).await {
        Ok(val) => val,
        Err(err) => json!({
            "isError": true,
            "content": [{ "type": "text", "text": err.to_string() }],
            "structuredContent": {
                "status": err.status_code().as_u16(),
                "message": err.to_string()
            }
        }),
    }
}

async fn dispatch_tool_inner(state: &AppState, name: &str, args: Value) -> Result<Value, AppError> {
    match name {
        "list_voices" => {
            let voices = list_available_voices(state);
            let payload = json!({ "voices": voices });
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }],
                "structuredContent": payload
            }))
        }
        "submit_synthesis" => {
            let req: TTSRequest = serde_json::from_value(args).map_err(|_| {
                AppError::BadRequest("合成参数无效，请检查文本、音色和数值参数".to_string())
            })?;
            let (id, _) = submit_request(state, &req).await?;
            let snap = state.scheduler.get_snapshot(&id)?;
            let info = JobInfoResponse::from_snapshot(&snap, &state.base_path);
            let payload = serde_json::to_value(&info).unwrap_or_default();
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }],
                "structuredContent": payload
            }))
        }
        "get_job" => {
            let job_id = extract_job_id(&args)?;
            let snap = state.scheduler.get_snapshot(&job_id)?;
            let info = JobInfoResponse::from_snapshot(&snap, &state.base_path);
            let payload = serde_json::to_value(&info).unwrap_or_default();
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }],
                "structuredContent": payload
            }))
        }
        "cancel_job" => {
            let job_id = extract_job_id(&args)?;
            let snap = state.scheduler.cancel(&job_id)?;
            let info = JobInfoResponse::from_snapshot(&snap, &state.base_path);
            let payload = serde_json::to_value(&info).unwrap_or_default();
            Ok(json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }],
                "structuredContent": payload
            }))
        }
        "get_audio" => {
            let job_id = extract_job_id(&args)?;
            let (wav, _) = state.scheduler.get_audio(&job_id)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(wav.as_ref());
            Ok(json!({
                "content": [{
                    "type": "audio",
                    "data": b64,
                    "mimeType": "audio/wav"
                }]
            }))
        }
        _ => Err(AppError::BadRequest("未知的 MCP 工具".to_string())),
    }
}

fn extract_job_id(args: &Value) -> Result<String, AppError> {
    let id = args
        .get("job_id")
        .and_then(Value::as_str)
        .ok_or_else(|| AppError::BadRequest("缺少 job_id 参数".to_string()))?;
    if id.len() != 32 || !id.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(AppError::BadRequest("无效的 job_id 格式".to_string()));
    }
    Ok(id.to_string())
}
