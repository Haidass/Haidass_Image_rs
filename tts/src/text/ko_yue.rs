//! Korean (`ko`, pure algorithmic Hangul Jamo decomposition) & Cantonese (`yue`, dict-driven)
//! plus generic data-driven OBS language pack G2P.

use crate::symbols::symbol_to_id_map;
use crate::text::lang_pack::LoadedLangPack;
use crate::text::normalizer::normalize_punctuation;

// Standard Unicode Hangul syllable components
const CHOSEONG: [char; 19] = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ',
    'ㅌ', 'ㅍ', 'ㅎ',
];

const JUNGSEONG_MAP: [&[&str]; 21] = [
    &["ㅏ"],       // ㅏ
    &["ㅐ"],       // ㅐ
    &["ㅣ", "ㅏ"], // ㅑ
    &["ㅣ", "ㅐ"], // ㅒ
    &["ㅓ"],       // ㅓ
    &["ㅔ"],       // ㅔ
    &["ㅣ", "ㅓ"], // ㅕ
    &["ㅣ", "ㅔ"], // ㅖ
    &["ㅗ"],       // ㅗ
    &["ㅗ", "ㅏ"], // ㅘ
    &["ㅗ", "ㅐ"], // ㅙ
    &["ㅗ", "ㅣ"], // ㅚ
    &["ㅣ", "ㅗ"], // ㅛ
    &["ㅜ"],       // ㅜ
    &["ㅜ", "ㅓ"], // ㅝ
    &["ㅜ", "ㅔ"], // ㅞ
    &["ㅜ", "ㅣ"], // ㅟ
    &["ㅣ", "ㅜ"], // ㅠ
    &["ㅡ"],       // ㅡ
    &["ㅡ", "ㅣ"], // ㅢ
    &["ㅣ"],       // ㅣ
];

const JONGSEONG_MAP: [&[&str]; 28] = [
    &[],
    &["ㄱ"],
    &["ㄲ"],
    &["ㄱ", "ㅅ"],
    &["ㄴ"],
    &["ㄴ", "ㅈ"],
    &["ㄴ", "ㅎ"],
    &["ㄷ"],
    &["ㄹ"],
    &["ㄹ", "ㄱ"],
    &["ㄹ", "ㅁ"],
    &["ㄹ", "ㅂ"],
    &["ㄹ", "ㅅ"],
    &["ㄹ", "ㅌ"],
    &["ㄹ", "ㅍ"],
    &["ㄹ", "ㅎ"],
    &["ㅁ"],
    &["ㅂ"],
    &["ㅂ", "ㅅ"],
    &["ㅅ"],
    &["ㅆ"],
    &["ㅇ"],
    &["ㅈ"],
    &["ㅊ"],
    &["ㅋ"],
    &["ㅌ"],
    &["ㅍ"],
    &["ㅎ"],
];

/// Pure algorithmic Korean Hangul -> GPT-SoVITS `ko_symbols` G2P (zero external dependencies).
pub fn g2p_ko(raw_text: &str) -> Vec<String> {
    let normalized = normalize_punctuation(raw_text);
    let sym_map = symbol_to_id_map();
    let mut phones = Vec::new();

    for ch in normalized.chars() {
        let code = ch as u32;
        if (0xAC00..=0xD7A3).contains(&code) {
            let s = (code - 0xAC00) as usize;
            let cho = s / (21 * 28);
            let jung = (s % (21 * 28)) / 28;
            let jong = s % 28;
            // Leading silent ㅇ is omitted in pronunciation
            if CHOSEONG[cho] != 'ㅇ' {
                let s = CHOSEONG[cho].to_string();
                if sym_map.contains_key(s.as_str()) {
                    phones.push(s);
                }
            }
            for &j in JUNGSEONG_MAP[jung] {
                if sym_map.contains_key(j) {
                    phones.push(j.to_string());
                }
            }
            for &k in JONGSEONG_MAP[jong] {
                if sym_map.contains_key(k) {
                    phones.push(k.to_string());
                }
            }
        } else if ch == ' ' {
            if phones.last().map(String::as_str) != Some("空") && sym_map.contains_key("空") {
                phones.push("空".to_string());
            }
        } else if matches!(ch, '!' | '?' | '…' | ',' | '.' | '-') {
            let s = ch.to_string();
            if phones.last().map(String::as_str) != Some(s.as_str()) {
                phones.push(s);
            }
        }
    }
    phones
}

/// Cantonese (`yue`) G2P using OBS `lang-yue.gsvpack` dictionary (`dict.tsv`: char/word -> `Y...` Jyutping tokens).
pub fn g2p_yue(raw_text: &str, lang_pack: Option<&LoadedLangPack>) -> Vec<String> {
    let normalized = normalize_punctuation(raw_text);
    let sym_map = symbol_to_id_map();
    let mut phones = Vec::new();

    for ch in normalized.chars() {
        if matches!(ch, '!' | '?' | '…' | ',' | '.' | '-') {
            let s = ch.to_string();
            if phones.last().map(String::as_str) != Some(s.as_str()) {
                phones.push(s);
            }
            continue;
        }
        let key = ch.to_string();
        if let Some(pack) = lang_pack {
            if let Some(vals) = pack.dict.get(&key) {
                for v in vals {
                    let y_tok = if v.starts_with('Y') {
                        v.clone()
                    } else {
                        format!("Y{v}")
                    };
                    if sym_map.contains_key(y_tok.as_str()) {
                        phones.push(y_tok);
                    }
                }
                continue;
            }
        }
        // Minimal built-in fallback for common greetings if lang-yue pack not yet installed
        let fallback: Option<&[&str]> = match ch {
            '你' => Some(&["Yn", "Yei5"]),
            '好' => Some(&["Yh", "You2"]),
            '我' => Some(&["Yng", "Yo5"]),
            '係' => Some(&["Yh", "Yai6"]),
            _ => None,
        };
        if let Some(seq) = fallback {
            for &tok in seq {
                if sym_map.contains_key(tok) {
                    phones.push(tok.to_string());
                }
            }
        }
    }
    phones
}

/// Generic data-driven G2P for any future OBS language pack (`engine: "dict_rules"`).
pub fn g2p_dict_rules(raw_text: &str, pack: &LoadedLangPack) -> Vec<String> {
    let normalized = normalize_punctuation(raw_text);
    let sym_map = symbol_to_id_map();
    let mut phones = Vec::new();

    for token in normalized.split_whitespace() {
        let lower = token.to_ascii_lowercase();
        if let Some(phs) = pack.dict.get(token).or_else(|| pack.dict.get(&lower)) {
            for p in phs {
                if sym_map.contains_key(p.as_str()) {
                    phones.push(p.clone());
                }
            }
            continue;
        }
        // Character-level fallback
        for ch in token.chars() {
            if matches!(ch, '!' | '?' | '…' | ',' | '.' | '-') {
                phones.push(ch.to_string());
            } else {
                let s = ch.to_string();
                if let Some(phs) = pack.dict.get(&s) {
                    for p in phs {
                        if sym_map.contains_key(p.as_str()) {
                            phones.push(p.clone());
                        }
                    }
                }
            }
        }
    }
    phones
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn korean_hangul_decomposes_to_valid_ko_symbols() {
        let ph = g2p_ko("안녕하세요!");
        assert!(!ph.is_empty());
        assert_eq!(ph.last().map(String::as_str), Some("!"));
        let map = symbol_to_id_map();
        for p in &ph {
            assert!(map.contains_key(p.as_str()), "invalid symbol {p}");
        }
    }
}
