//! Pure-Rust PCM16 WAV encoding and segment concatenation (zero FFmpeg dependency).

use std::io::Cursor;

use anyhow::{Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};

/// Convert normalized `[-1.0, 1.0]` f32 audio samples into PCM16 i16 samples with safe clamping.
pub fn float_to_pcm16(samples: &[f32]) -> Vec<i16> {
    let mut out = Vec::with_capacity(samples.len());
    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        out.push((clamped * 32767.0).round() as i16);
    }
    out
}

/// Concatenate multiple synthesized segments with `pause_secs` of silence between segments.
pub fn concat_with_silence(segments: &[Vec<f32>], sample_rate: u32, pause_secs: f32) -> Vec<f32> {
    if segments.is_empty() {
        return Vec::new();
    }
    if segments.len() == 1 {
        return segments[0].clone();
    }
    let silence_samples = ((sample_rate as f32) * pause_secs.max(0.0)).round() as usize;
    let total: usize = segments.iter().map(|s| s.len()).sum::<usize>()
        + silence_samples * (segments.len().saturating_sub(1));
    let mut merged = Vec::with_capacity(total);
    for (idx, seg) in segments.iter().enumerate() {
        merged.extend_from_slice(seg);
        if idx + 1 < segments.len() && silence_samples > 0 {
            merged.resize(merged.len() + silence_samples, 0.0);
        }
    }
    merged
}

/// Truncate samples to `max_sec` seconds, returning `(truncated_samples, was_truncated)`.
pub fn truncate_to_max_sec(samples: Vec<f32>, sample_rate: u32, max_sec: f32) -> (Vec<f32>, bool) {
    let max_samples = ((sample_rate as f64) * (max_sec.max(0.1) as f64)).round() as usize;
    if samples.len() > max_samples {
        let mut s = samples;
        s.truncate(max_samples);
        (s, true)
    } else {
        (samples, false)
    }
}

/// Encode mono f32 samples into a standard 16-bit PCM WAV byte buffer.
pub fn encode_pcm16_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    {
        let mut writer =
            WavWriter::new(&mut cursor, spec).context("failed to initialize WAV writer")?;
        for sample in float_to_pcm16(samples) {
            writer
                .write_sample(sample)
                .context("failed to write PCM16 sample")?;
        }
        writer.finalize().context("failed to finalize WAV buffer")?;
    }
    Ok(cursor.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_wav_and_truncates() {
        let sr = 32000;
        let seg1 = vec![0.5_f32; sr as usize]; // 1.0s
        let seg2 = vec![-0.5_f32; sr as usize]; // 1.0s
        let merged = concat_with_silence(&[seg1, seg2], sr, 0.3);
        assert_eq!(merged.len(), (2.3 * sr as f64) as usize);

        let (trunc, was_trunc) = truncate_to_max_sec(merged, sr, 1.5);
        assert!(was_trunc);
        assert_eq!(trunc.len(), (1.5 * sr as f64) as usize);

        let wav = encode_pcm16_wav(&trunc, sr).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + trunc.len() * 2);
    }
}
