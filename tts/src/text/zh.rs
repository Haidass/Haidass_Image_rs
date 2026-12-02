//! Mandarin Chinese G2P matching GPT-SoVITS v2/v2ProPlus `chinese2.py` conventions.
//!
//! - Uses `jieba-rs` for word segmentation + `pinyin` crate for tone-numbered syllables.
//! - Applies optional OBS `lang-zh.gsvpack` polyphone dictionary overrides (`dict.tsv`).
//! - Splits each Mandarin syllable into GPT-SoVITS `(initial, final+tone)` pairs including:
//!   - Zero-initial markers `AA` / `EE` / `OO`
//!   - Apical vowels `i0` (after `zh/ch/sh/r`) and `ir` (after `z/c/s`)
//!   - `v` for `ü` after `j/q/x/y/n/l`
//!   - Produces exact `word2ph` counts aligned 1:1 with `norm_text` characters for RoBERTa BERT features.

use std::collections::HashMap;
use std::sync::OnceLock;

use jieba_rs::Jieba;
use pinyin::ToPinyin;

use crate::symbols::symbol_to_id_map;
use crate::text::lang_pack::LoadedLangPack;
use crate::text::normalizer::{normalize_punctuation, replace_chinese_numbers};

static JIEBA: OnceLock<Jieba> = OnceLock::new();

fn jieba() -> &'static Jieba {
    JIEBA.get_or_init(Jieba::new)
}

#[derive(Debug, Clone)]
pub struct ZhG2pOutput {
    pub phones: Vec<String>,
    pub word2ph: Vec<usize>,
    pub norm_text: String,
}

const VALID_PUNCT: [char; 6] = ['!', '?', '…', ',', '.', '-'];

pub fn g2p_zh(raw_text: &str, lang_pack: Option<&LoadedLangPack>) -> ZhG2pOutput {
    let norm_num = replace_chinese_numbers(raw_text);
    let normalized = normalize_punctuation(&norm_num);
    let override_dict = lang_pack.map(|p| &p.dict);

    let mut phones = Vec::new();
    let mut word2ph = Vec::new();
    let mut norm_text = String::with_capacity(normalized.len());

    // Pass 1: segment via jieba, apply OBS polyphone word overrides, collect per-char syllables across clause.
    let mut char_syls: Vec<(char, Option<String>)> = Vec::with_capacity(normalized.chars().count());
    let words = jieba().cut(&normalized, true);
    for word in words {
        if word.trim().is_empty() {
            continue;
        }
        if let Some(dict) = override_dict {
            if let Some(syllables) = dict.get(word) {
                let chars: Vec<char> = word.chars().collect();
                if chars.len() == syllables.len() {
                    for (ch, syl) in chars.into_iter().zip(syllables.iter()) {
                        char_syls.push((ch, Some(normalize_pinyin_tone(syl))));
                    }
                    continue;
                }
            }
        }
        for ch in word.chars() {
            let syl_opt = override_dict
                .and_then(|d| d.get(&ch.to_string()).and_then(|v| v.first()).cloned())
                .map(|s| normalize_pinyin_tone(&s))
                .or_else(|| ch.to_pinyin().map(|p| normalize_pinyin_tone(p.with_tone_num_end())));
            char_syls.push((ch, syl_opt));
        }
    }

    // Pass 2: apply Mandarin tone sandhi across adjacent syllables within each punctuation clause.
    let chars_vec: Vec<char> = char_syls.iter().map(|(c, _)| *c).collect();
    let mut syls_vec: Vec<Option<String>> = char_syls.into_iter().map(|(_, s)| s).collect();
    apply_tone_sandhi(&chars_vec, &mut syls_vec);

    // Pass 3: emit GPT-SoVITS (initial, final) pairs + 1:1 word2ph alignment.
    for (ch, syl_opt) in chars_vec.into_iter().zip(syls_vec.into_iter()) {
        if let Some(syl) = syl_opt {
            let pair = split_mandarin_syllable(&syl);
            norm_text.push(ch);
            word2ph.push(pair.len());
            phones.extend(pair);
        } else if VALID_PUNCT.contains(&ch) {
            let p_str = ch.to_string();
            if phones.last().map(String::as_str) != Some(p_str.as_str()) {
                norm_text.push(ch);
                word2ph.push(1);
                phones.push(p_str);
            }
        }
    }

    // Ensure every emitted phone exists in symbols_v2
    let sym_map = symbol_to_id_map();
    for p in &mut phones {
        if !sym_map.contains_key(p.as_str()) {
            *p = "UNK".to_string();
        }
    }

    ZhG2pOutput {
        phones,
        word2ph,
        norm_text,
    }
}

fn normalize_pinyin_tone(raw: &str) -> String {
    let s = raw.trim().to_ascii_lowercase().replace('ü', "v").replace("u:", "v");
    if s.ends_with(|c: char| matches!(c, '1'..='5')) {
        s
    } else {
        format!("{s}5")
    }
}

fn apply_tone_sandhi(chars: &[char], syls: &mut [Option<String>]) {
    let n = chars.len();
    for i in 0..n {
        if chars[i] == '不' && i + 1 < n {
            if let Some(ref next) = syls[i + 1] {
                if next.ends_with('4') {
                    syls[i] = Some("bu2".to_string());
                }
            }
        } else if chars[i] == '一' && i + 1 < n && n <= 4 {
            if let Some(ref next) = syls[i + 1] {
                if next.ends_with('4') {
                    syls[i] = Some("yi2".to_string());
                } else if next.ends_with('1') || next.ends_with('2') || next.ends_with('3') {
                    syls[i] = Some("yi4".to_string());
                }
            }
        } else if i + 1 < n {
            // Standard Mandarin 3rd-tone sandhi: 3 + 3 -> 2 + 3 (e.g., 你好 ni2 hao3, 很好 hen2 hao3)
            let cur_is_3 = syls[i].as_deref().map_or(false, |s| s.ends_with('3'));
            let next_is_3 = syls[i + 1].as_deref().map_or(false, |s| s.ends_with('3'));
            if cur_is_3 && next_is_3 {
                if let Some(ref mut cur) = syls[i] {
                    cur.pop();
                    cur.push('2');
                }
            }
        }
    }
}

/// Split a tone-numbered Mandarin pinyin syllable (e.g. `"zhong1"`, `"ai4"`, `"lv3"`, `"zhi1"`)
/// into GPT-SoVITS v2 `(initial, final+tone)` tokens matching `symbols_v2`.
pub fn split_mandarin_syllable(syllable: &str) -> Vec<String> {
    let s = normalize_pinyin_tone(syllable);
    if s.len() < 2 {
        return vec!["UNK".to_string()];
    }
    let tone = s.chars().last().unwrap();
    let body = &s[..s.len() - 1];

    // Special standalone interjections / syllabic nasals
    if body == "m" || body == "n" || body == "ng" || body == "hm" || body == "hng" {
        return vec!["EE".to_string(), format!("En{tone}")];
    }

    // Two-char initials first, then single-char initials
    const INITIALS_2: [&str; 3] = ["zh", "ch", "sh"];
    const INITIALS_1: [&str; 20] = [
        "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s",
        "y", "w",
    ];

    let mut initial = "";
    let mut final_part = body;

    for ini in INITIALS_2 {
        if let Some(rest) = body.strip_prefix(ini) {
            initial = ini;
            final_part = rest;
            break;
        }
    }
    if initial.is_empty() {
        for ini in INITIALS_1 {
            if let Some(rest) = body.strip_prefix(ini) {
                initial = ini;
                final_part = rest;
                break;
            }
        }
    }

    let sym_map = symbol_to_id_map();

    // Handle zero-initial syllables (`a`, `ai`, `an`, `ang`, `ao`, `e`, `ei`, `en`, `eng`, `er`, `o`, `ou`)
    if initial.is_empty() {
        let zero_ini = if body.starts_with('a') {
            "AA"
        } else if body.starts_with('o') {
            "OO"
        } else {
            "EE"
        };
        let fin = format!("{body}{tone}");
        if sym_map.contains_key(fin.as_str()) {
            return vec![zero_ini.to_string(), fin];
        }
        return vec![zero_ini.to_string(), format!("e{tone}")];
    }

    // Normalize finals to GPT-SoVITS v2 convention (`chinese2.py`):
    let mapped_final: String = match (initial, final_part) {
        // Apical vowels: zhi/chi/shi/ri -> i0; zi/ci/si -> ir
        ("zh" | "ch" | "sh" | "r", "i") => "i0".to_string(),
        ("z" | "c" | "s", "i") => "ir".to_string(),
        // j/q/x/y + u* -> v* (ü)
        ("j" | "q" | "x" | "y", "u") => "v".to_string(),
        ("j" | "q" | "x" | "y", "ue") => "ve".to_string(),
        ("j" | "q" | "x" | "y", "uan") => "van".to_string(),
        ("j" | "q" | "x" | "y", "un") => "vn".to_string(),
        // y-initial standard finals (yi->y+i, ya->y+ia, you->y+iu, yan->y+ian, etc.)
        ("y", "i") => "i".to_string(),
        ("y", "in") => "in".to_string(),
        ("y", "ing") => "ing".to_string(),
        ("y", "a") => "ia".to_string(),
        ("y", "e") => "ie".to_string(),
        ("y", "ao") => "iao".to_string(),
        ("y", "ou") => "iu".to_string(),
        ("y", "an") => "ian".to_string(),
        ("y", "ang") => "iang".to_string(),
        ("y", "ong") => "iong".to_string(),
        // w-initial standard finals (wu->w+u, wa->w+ua, wei->w+ui, wen->w+un, etc.)
        ("w", "u") => "u".to_string(),
        ("w", "a") => "ua".to_string(),
        ("w", "o") => "uo".to_string(),
        ("w", "ai") => "uai".to_string(),
        ("w", "ei") => "ui".to_string(),
        ("w", "an") => "uan".to_string(),
        ("w", "en") => "un".to_string(),
        ("w", "ang") => "uang".to_string(),
        ("w", "eng") => "ong".to_string(),
        // Spelling variants
        (_, "iou") => "iu".to_string(),
        (_, "uei") => "ui".to_string(),
        (_, "uen") => "un".to_string(),
        (_, "ue") => "ve".to_string(),
        (_, "van") => "van".to_string(),
        (_, "vn") => "vn".to_string(),
        (_, "") => "i".to_string(),
        (_, other) => other.to_string(),
    };

    let fin_with_tone = format!("{mapped_final}{tone}");
    if sym_map.contains_key(initial) && sym_map.contains_key(fin_with_tone.as_str()) {
        vec![initial.to_string(), fin_with_tone]
    } else {
        // Fallback safety lookup
        let fallback_fin = format!("e{tone}");
        let safe_ini = if sym_map.contains_key(initial) {
            initial
        } else {
            "EE"
        };
        let safe_fin = if sym_map.contains_key(fin_with_tone.as_str()) {
            fin_with_tone
        } else {
            fallback_fin
        };
        vec![safe_ini.to_string(), safe_fin]
    }
}

/// Helper for custom polyphone map creation in tests.
#[allow(dead_code)]
pub fn build_simple_zh_dict(pairs: &[(&str, &[&str])]) -> HashMap<String, Vec<String>> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.iter().map(|s| s.to_string()).collect()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_g2p_produces_valid_symbols_and_word2ph() {
        let out = g2p_zh("你好，世界2026年！", None);
        assert_eq!(out.norm_text.chars().count(), out.word2ph.len());
        let sum_ph: usize = out.word2ph.iter().sum();
        assert_eq!(sum_ph, out.phones.len());
        assert!(!out.phones.contains(&"UNK".to_string()));
        // 3rd-tone sandhi turns 你好 (ni3 hao3) -> ni2 hao3
        assert_eq!(&out.phones[0..4], &["n", "i2", "h", "ao3"]);

        // Exact parity check against Phase 1 official GPT-SoVITS golden_input.json
        let golden = g2p_zh("今天的天气很好。", None);
        assert_eq!(
            golden.phones,
            vec!["j", "in1", "t", "ian1", "d", "e5", "t", "ian1", "q", "i4", "h", "en2", "h", "ao3", "."]
        );
    }

    #[test]
    fn special_chinese_syllables_match_gsv_conventions() {
        assert_eq!(split_mandarin_syllable("zhi1"), vec!["zh", "i01"]);
        assert_eq!(split_mandarin_syllable("si4"), vec!["s", "ir4"]);
        assert_eq!(split_mandarin_syllable("ai4"), vec!["AA", "ai4"]);
        assert_eq!(split_mandarin_syllable("ju1"), vec!["j", "v1"]);
        assert_eq!(split_mandarin_syllable("er2"), vec!["EE", "er2"]);
    }
}
