//! Waveform and feature transforms used only by reference voice export.

use std::f64::consts::PI;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use ndarray::Array3;
use rustfft::{num_complex::Complex32, FftPlanner};

pub fn read_reference(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("read reference WAV {}", path.display()))?;
    let spec = reader.spec();
    let frames = reader.duration() as usize;
    let rate = spec.sample_rate as usize;
    let channels = spec.channels as usize;
    ensure!(
        (8_000..=192_000).contains(&rate) && (1..=8).contains(&channels),
        "reference WAV requires 8–192 kHz and one to eight channels"
    );
    ensure!(
        (3 * rate..=10 * rate).contains(&frames),
        "reference WAV must be 3 to 10 seconds long"
    );
    let mut mono = vec![0.0; frames];
    if spec.sample_format == hound::SampleFormat::Float {
        downmix(reader.samples::<f32>(), channels, &mut mono)?;
    } else {
        let scale = 2_f32.powi(i32::from(spec.bits_per_sample) - 1);
        let samples = reader
            .samples::<i32>()
            .map(|value| value.map(|n| n as f32 / scale));
        downmix(samples, channels, &mut mono)?;
    }
    ensure!(
        mono.iter().any(|sample| sample.abs() >= 1e-5),
        "reference WAV is silent after downmixing"
    );
    Ok((mono, spec.sample_rate))
}

fn downmix(
    samples: impl Iterator<Item = hound::Result<f32>>,
    channels: usize,
    out: &mut [f32],
) -> Result<()> {
    let mut count = 0;
    let divisor = channels as f32;
    for (i, sample) in samples.enumerate() {
        let sample = sample?;
        ensure!(
            sample.is_finite() && sample.abs() <= 2.0,
            "invalid reference WAV sample"
        );
        let frame = out
            .get_mut(i / channels)
            .context("WAV contains more samples than declared")?;
        *frame += sample / divisor;
        count += 1;
    }
    ensure!(count == out.len() * channels, "reference WAV is truncated");
    Ok(())
}

fn sinc(x: f64) -> f64 {
    let phase = PI * x;
    if phase.abs() < 1e-12 {
        1.0
    } else {
        phase.sin() / phase
    }
}

// The waveform used by the style and speaker encoders follows torchaudio's
// default Hann-windowed sinc filter and zero padding.
pub fn resample_style(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return samples.to_vec();
    }
    let ratio = f64::from(to) / f64::from(from);
    let cutoff = ratio.min(1.0) * 0.99;
    let radius = (6.0 / cutoff).ceil() as isize;
    let count = (samples.len() * to as usize).div_ceil(from as usize);
    (0..count)
        .map(|i| {
            let pos = i as f64 / ratio;
            let center = pos.floor() as isize;
            let first = (center - radius).max(0);
            let last = (center + radius).min(samples.len() as isize - 1);
            let mut sum = 0.0;
            for j in first..=last {
                let x = (j as f64 - pos) * cutoff;
                if x.abs() < 6.0 {
                    let kernel = cutoff * sinc(x) * (PI * x / 12.0).cos().powi(2);
                    sum += f64::from(samples[j as usize]) * kernel;
                }
            }
            sum as f32
        })
        .collect()
}

fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = term;
    for k in 1..=24 {
        term *= q / f64::from(k * k);
        sum += term;
    }
    sum
}

// HuBERT uses the resampy kaiser_best filter. Generate its right wing at
// runtime so the executable does not carry a coefficient blob.
pub fn resample_semantic(samples: &[f32], from: u32) -> Vec<f32> {
    if from == 16_000 {
        return samples.to_vec();
    }
    const PRECISION: usize = 8192;
    const ZEROS: usize = 50;
    const BETA: f64 = 12.9846;
    const ROLLOFF: f64 = 0.917_347_371_260_876_1;
    let normalizer = bessel_i0(BETA);
    let filter: Vec<_> = (0..=ZEROS * PRECISION)
        .map(|i| {
            let at = i as f64 / PRECISION as f64;
            let kaiser = bessel_i0(BETA * (1.0 - (at / ZEROS as f64).powi(2)).sqrt()) / normalizer;
            ROLLOFF * sinc(ROLLOFF * at) * kaiser
        })
        .collect();
    let ratio = 16_000.0 / f64::from(from);
    let scale = ratio.min(1.0);
    let sample_step = (PRECISION as f64 * scale) as usize;
    let weight = |offset: usize, fraction: f64| {
        let value = filter[offset];
        let next = filter.get(offset + 1).copied().unwrap_or(value);
        (value + fraction * (next - value)) * scale
    };
    let wing = |fraction: f64| {
        let x = fraction * PRECISION as f64;
        (x as usize, x.fract())
    };
    (0..samples.len() * 16_000 / from as usize)
        .map(|i| {
            let pos = i as f64 / ratio;
            let center = pos as usize;
            let frac = scale * pos.fract();
            let (left, left_frac) = wing(frac);
            let (right, right_frac) = wing(scale - frac);
            let left_len = (center + 1).min((filter.len() - left) / sample_step);
            let right_len = (samples.len() - center - 1).min((filter.len() - right) / sample_step);
            let mut sum = 0.0_f32;
            for j in 0..left_len {
                sum = (f64::from(sum)
                    + weight(left + j * sample_step, left_frac) * f64::from(samples[center - j]))
                    as f32;
            }
            for j in 0..right_len {
                sum = (f64::from(sum)
                    + weight(right + j * sample_step, right_frac)
                        * f64::from(samples[center + j + 1])) as f32;
            }
            sum
        })
        .collect()
}

pub fn spectrum(audio: &[f32], filter: usize, hop: usize, win: usize) -> Array3<f32> {
    let pad = (filter - hop) / 2;
    let frame_count = (audio.len() + 2 * pad - filter) / hop + 1;
    let bins = (filter / 2 + 1).min(704);
    let win_left = (filter - win) / 2;
    let window: Vec<_> = (0..win)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / win as f64).cos()) as f32)
        .collect();
    let mut result = Array3::zeros((1, bins, frame_count));
    let fft = FftPlanner::new().plan_fft_forward(filter);
    let mut frame = vec![Complex32::default(); filter];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    for t in 0..frame_count {
        frame.fill(Complex32::default());
        for (i, &weight) in window.iter().enumerate() {
            let at = (t * hop + win_left + i) as isize - pad as isize;
            let reflected = if at < 0 {
                -at
            } else if at >= audio.len() as isize {
                2 * (audio.len() as isize - 1) - at
            } else {
                at
            };
            frame[win_left + i].re = audio[reflected as usize] * weight;
        }
        fft.process_with_scratch(&mut frame, &mut scratch);
        for (bin, value) in frame[..bins].iter().enumerate() {
            result[[0, bin, t]] = (value.norm_sqr() + 1e-8).sqrt();
        }
    }
    result
}

/// Kaldi-compatible 80-bin log filterbanks for GPT-SoVITS Pro's ERes2NetV2.
pub fn speaker_fbank(audio16: &[f32]) -> Array3<f32> {
    const WINDOW: usize = 400;
    const HOP: usize = 160;
    const FFT: usize = 512;
    const MELS: usize = 80;
    let frames = (audio16.len() - WINDOW) / HOP + 1;
    let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
    let low = mel(20.0);
    let step = (mel(8000.0) - low) / (MELS + 1) as f64;
    let bands: Vec<Vec<_>> = (0..MELS)
        .map(|band| {
            let center = low + (band + 1) as f64 * step;
            (0..FFT / 2)
                .filter_map(|bin| {
                    let weight =
                        1.0 - (mel(bin as f64 * 16_000.0 / FFT as f64) - center).abs() / step;
                    (weight > 0.0).then_some((bin, weight as f32))
                })
                .collect()
        })
        .collect();
    let window: Vec<_> = (0..WINDOW)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos()).powf(0.85) as f32)
        .collect();
    let fft = FftPlanner::new().plan_fft_forward(FFT);
    let mut frame = vec![Complex32::default(); FFT];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let mut result = Array3::zeros((1, frames, MELS));
    for t in 0..frames {
        let samples = &audio16[t * HOP..t * HOP + WINDOW];
        let mean = samples.iter().sum::<f32>() / WINDOW as f32;
        frame.fill(Complex32::default());
        for i in 0..WINDOW {
            let previous = samples[i.saturating_sub(1)] - mean;
            frame[i].re = ((samples[i] - mean) - 0.97 * previous) * window[i];
        }
        fft.process_with_scratch(&mut frame, &mut scratch);
        let power: Vec<_> = frame[..FFT / 2].iter().map(|x| x.norm_sqr()).collect();
        for (band, weights) in bands.iter().enumerate() {
            let energy: f32 = weights
                .iter()
                .map(|&(bin, weight)| power[bin] * weight)
                .sum();
            result[[0, t, band]] = energy.max(f32::EPSILON).ln();
        }
    }
    result
}
