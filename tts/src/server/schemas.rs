//! Request/response schemas strictly compatible with `umeiko/umeko-tts-server`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::AppError;
use crate::inference::SynthesisParams;
use crate::scheduler::JobSnapshot;
use crate::text::lang_pack::LangPackRegistry;

pub const BUILTIN_LANGS: [&str; 6] = ["zh", "en", "ja", "ko", "yue", "auto"];

fn default_lang() -> String {
    "zh".to_string()
}
fn default_speed() -> f32 {
    1.0
}
fn default_top_k() -> i32 {
    15
}
fn default_top_p() -> f32 {
    1.0
}
fn default_temperature() -> f32 {
    1.0
}
fn default_max_sec() -> f32 {
    10.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct TTSRequest {
    pub text: String,
    #[serde(default = "default_lang")]
    pub text_lang: String,
    #[serde(default = "default_speed")]
    pub speed_factor: f32,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub cut_punc: String,
    #[serde(default = "default_max_sec")]
    pub max_sec: f32,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl TTSRequest {
    pub fn validate_and_normalize(
        &self,
        max_text_chars: usize,
        lang_packs: &LangPackRegistry,
    ) -> Result<SynthesisParams, AppError> {
        let trimmed = self.text.trim();
        if trimmed.is_empty()
            || trimmed
                .chars()
                .any(|c| (c as u32) < 32 && !matches!(c, '\n' | '\r' | '\t'))
        {
            return Err(AppError::BadRequest(
                "文本不能为空或包含控制字符".to_string(),
            ));
        }
        let char_count = trimmed.chars().count();
        if char_count > max_text_chars {
            return Err(AppError::BadRequest(format!(
                "服务单次文本上限为 {max_text_chars} 字符"
            )));
        }
        if self.cut_punc.chars().count() > 32 {
            return Err(AppError::BadRequest("cut_punc 长度不能超过 32".to_string()));
        }
        if !self.speed_factor.is_finite()
            || !self.top_p.is_finite()
            || !self.temperature.is_finite()
            || !self.max_sec.is_finite()
        {
            return Err(AppError::BadRequest("数值参数不能为 NaN 或 Infinity".to_string()));
        }

        let lang = self.text_lang.trim().to_ascii_lowercase();
        let lang = if lang.is_empty() {
            "zh".to_string()
        } else {
            lang
        };
        if !BUILTIN_LANGS.contains(&lang.as_str()) && lang_packs.get(&lang).is_none() {
            let mut supported: Vec<String> =
                BUILTIN_LANGS.iter().map(|s| s.to_string()).collect();
            for ext in lang_packs.list_langs() {
                if !supported.contains(&ext) {
                    supported.push(ext);
                }
            }
            return Err(AppError::BadRequest(format!(
                "不支持的语种: {lang}，可选: {}",
                supported.join("/")
            )));
        }

        Ok(SynthesisParams {
            text: trimmed.to_string(),
            text_lang: lang,
            speed_factor: self.speed_factor.clamp(0.5, 2.0),
            top_k: self.top_k.clamp(1, 100) as usize,
            top_p: self.top_p.clamp(0.0, 1.0),
            temperature: self.temperature.clamp(0.1, 2.0),
            cut_punc: self.cut_punc.clone(),
            max_sec: self.max_sec.clamp(0.5, 60.0),
            seed: self.seed,
        })
    }

    pub fn json_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "text": { "type": "string", "minLength": 1, "maxLength": 10000, "description": "Text to synthesize" },
                "voice": { "type": ["string", "null"], "description": "Voice name from list_voices; omit for default" },
                "text_lang": { "type": "string", "default": "zh", "description": "zh / en / ja / ko / yue / auto or installed OBS language pack" },
                "speed_factor": { "type": "number", "default": 1.0, "minimum": 0.5, "maximum": 2.0 },
                "top_k": { "type": "integer", "default": 15, "minimum": 1, "maximum": 100 },
                "top_p": { "type": "number", "default": 1.0, "minimum": 0.0, "maximum": 1.0 },
                "temperature": { "type": "number", "default": 1.0, "minimum": 0.1, "maximum": 2.0 },
                "cut_punc": { "type": "string", "default": "", "maxLength": 32 },
                "max_sec": { "type": "number", "default": 10.0, "minimum": 0.5, "maximum": 60.0 }
            },
            "required": ["text"],
            "additionalProperties": false
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceListItem {
    pub name: String,
    pub description: String,
    pub is_default: bool,
    pub arch: String,
    pub ref_lang: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct JobProgress {
    pub stage: String,
    pub segment: usize,
    pub segments_completed: usize,
    pub segments_total: usize,
    pub segment_percent: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct JobInfoResponse {
    pub id: String,
    pub voice: String,
    pub state: String,
    pub queue_position: Option<usize>,
    pub progress: JobProgress,
    pub elapsed_seconds: f64,
    pub queue_seconds: f64,
    pub run_seconds: f64,
    pub inference_ms: u64,
    pub output_seconds: Option<f64>,
    pub truncated: bool,
    pub error: Option<String>,
    pub status_url: String,
    pub audio_url: Option<String>,
}

impl JobInfoResponse {
    pub fn from_snapshot(snap: &JobSnapshot, base_path: &str) -> Self {
        let base = format!("{base_path}/v1/jobs/{}", snap.id);
        let pct = if snap.segments_total > 1 {
            Some(((snap.segments_completed * 100) / snap.segments_total) as u32)
        } else {
            None
        };
        let audio_url = if snap.state == crate::scheduler::JobState::Completed && snap.has_audio {
            Some(format!("{base}/audio"))
        } else {
            None
        };
        Self {
            id: snap.id.clone(),
            voice: snap.voice.clone(),
            state: snap.state.as_str().to_string(),
            queue_position: snap.queue_position,
            progress: JobProgress {
                stage: snap.stage.clone(),
                segment: snap.segments_completed.saturating_add(1).min(snap.segments_total.max(1)),
                segments_completed: snap.segments_completed,
                segments_total: snap.segments_total,
                segment_percent: pct,
            },
            elapsed_seconds: round3(snap.elapsed_seconds),
            queue_seconds: round3(snap.queue_seconds),
            run_seconds: round3(snap.run_seconds),
            inference_ms: snap.inference_ms,
            output_seconds: snap.output_seconds.map(round3),
            truncated: snap.truncated,
            error: snap.error.clone(),
            status_url: base,
            audio_url,
        }
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
