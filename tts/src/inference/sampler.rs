//! Exact GPT-SoVITS autoregressive semantic token sampler:
//! - Repetition penalty (default 1.35)
//! - Step-0 EOS suppression
//! - Temperature scaling
//! - Top-K filtering (with fast deterministic `top_k == 1` argmax path for Phase 1 golden parity)
//! - Top-P nucleus filtering + multinomial draw

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub eos_token: i64,
    pub seed: Option<u64>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            top_k: 15,
            top_p: 1.0,
            temperature: 1.0,
            repetition_penalty: 1.35,
            eos_token: 1024,
            seed: None,
        }
    }
}

pub struct TokenSampler {
    cfg: SamplingConfig,
    rng: StdRng,
}

impl TokenSampler {
    pub fn new(cfg: SamplingConfig) -> Self {
        let rng = match cfg.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_entropy(),
        };
        Self { cfg, rng }
    }

    /// Sample the next semantic token from raw `logits` (`vocab_size == 1025`).
    /// Returns `(sampled_token, is_argmax_eos)`.
    pub fn sample(
        &mut self,
        raw_logits: &[f32],
        previous_tokens: &[i64],
        allow_eos: bool,
    ) -> (i64, bool) {
        if raw_logits.is_empty() {
            return (self.cfg.eos_token, true);
        }
        let vocab = raw_logits.len();
        let eos_idx = (self.cfg.eos_token as usize).min(vocab - 1);

        let mut logits = raw_logits.to_vec();

        // 1. Apply repetition penalty on previously generated tokens (excluding EOS).
        let pen = self.cfg.repetition_penalty;
        if (pen - 1.0).abs() > 1e-6 && !previous_tokens.is_empty() {
            let mut seen = vec![false; vocab];
            for &tok in previous_tokens {
                if tok >= 0 && (tok as usize) < vocab && (tok as usize) != eos_idx {
                    seen[tok as usize] = true;
                }
            }
            for (i, &was_seen) in seen.iter().enumerate() {
                if was_seen {
                    if logits[i] < 0.0 {
                        logits[i] *= pen;
                    } else {
                        logits[i] /= pen;
                    }
                }
            }
        }

        // 2. Prevent immediate EOS on step 0 so output is never empty.
        if !allow_eos {
            logits[eos_idx] = f32::NEG_INFINITY;
        }

        // Track argmax for GPT-SoVITS dual-EOS stopping condition (`argmax == EOS || sample == EOS`).
        let (argmax_idx, _) = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(best_i, best_v), (i, &v)| {
                if v > best_v {
                    (i, v)
                } else {
                    (best_i, best_v)
                }
            });
        let argmax_is_eos = allow_eos && argmax_idx == eos_idx;

        // 3. Deterministic greedy path (`top_k <= 1`).
        let top_k = self.cfg.top_k.clamp(1, vocab);
        if top_k == 1 {
            return (argmax_idx as i64, argmax_is_eos);
        }

        // 4. Temperature scaling.
        let temp = self.cfg.temperature.max(0.05);
        for v in &mut logits {
            if v.is_finite() {
                *v /= temp;
            }
        }

        // 5. Top-K selection.
        let mut pairs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (i, v))
            .collect();
        if pairs.is_empty() {
            return (self.cfg.eos_token, true);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(top_k);

        // 6. Numerically stable softmax.
        let max_logit = pairs[0].1;
        let mut probs: Vec<(usize, f32)> = pairs
            .into_iter()
            .map(|(i, v)| (i, (v - max_logit).exp()))
            .collect();
        let sum_exp: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return (argmax_idx as i64, argmax_is_eos);
        }
        for (_, p) in &mut probs {
            *p /= sum_exp;
        }

        // 7. Top-P nucleus filtering (always keep at least 1 token).
        let top_p = self.cfg.top_p.clamp(0.0, 1.0);
        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0_f32;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        // 8. Renormalize and draw categorical sample.
        let total_p: f32 = probs.iter().map(|(_, p)| *p).sum();
        let threshold: f32 = self.rng.gen::<f32>() * total_p;
        let mut acc = 0.0_f32;
        for &(idx, p) in &probs {
            acc += p;
            if acc >= threshold {
                return (idx as i64, argmax_is_eos);
            }
        }
        (probs.last().unwrap().0 as i64, argmax_is_eos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_repetition_penalty_work_as_expected() {
        let mut logits = vec![-5.0_f32; 1025];
        logits[42] = 10.0;
        logits[1024] = 12.0; // EOS highest

        let mut sampler = TokenSampler::new(SamplingConfig {
            top_k: 1,
            top_p: 1.0,
            temperature: 1.0,
            repetition_penalty: 1.35,
            eos_token: 1024,
            seed: Some(7),
        });

        // Step 0 suppresses EOS -> picks 42
        let (t0, eos0) = sampler.sample(&logits, &[], false);
        assert_eq!(t0, 42);
        assert!(!eos0);

        // Step 1 allows EOS -> picks 1024
        let (t1, eos1) = sampler.sample(&logits, &[42], true);
        assert_eq!(t1, 1024);
        assert!(eos1);

        // Repetition penalty lowers positive logit of seen token 42 (10.0 / 2.0 = 5.0 < 8.0)
        logits[1024] = -5.0;
        logits[99] = 8.0;
        let mut pen_sampler = TokenSampler::new(SamplingConfig {
            top_k: 1,
            repetition_penalty: 2.0,
            ..Default::default()
        });
        let (t2, _) = pen_sampler.sample(&logits, &[42], true);
        assert_eq!(t2, 99);
    }
}
