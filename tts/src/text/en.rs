//! English G2P producing ARPAbet phonemes matching GPT-SoVITS `symbols_v2`.
//!
//! Priority order:
//! 1. External OBS `lang-en.gsvpack` CMUdict (`dict.tsv`) if installed.
//! 2. Built-in high-frequency CMUdict core table.
//! 3. Deterministic grapheme-to-ARPAbet rule engine for OOV / acronyms / numbers.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::symbols::symbol_to_id_map;
use crate::text::lang_pack::LoadedLangPack;
use crate::text::normalizer::normalize_punctuation;

static CORE_CMUDICT: OnceLock<HashMap<&'static str, &'static [&'static str]>> = OnceLock::new();

fn core_cmudict() -> &'static HashMap<&'static str, &'static [&'static str]> {
    CORE_CMUDICT.get_or_init(|| {
        HashMap::from([
            ("a", &["AH0"][..]),
            ("ai", &["EY1", "AY1"][..]),
            ("all", &["AO1", "L"][..]),
            ("am", &["AE1", "M"][..]),
            ("an", &["AE1", "N"][..]),
            ("and", &["AH0", "N", "D"][..]),
            ("api", &["EY1", "P", "IY1", "AY1"][..]),
            ("are", &["AA1", "R"][..]),
            ("as", &["AE1", "Z"][..]),
            ("at", &["AE1", "T"][..]),
            ("audio", &["AO1", "D", "IY0", "OW2"][..]),
            ("be", &["B", "IY1"][..]),
            ("by", &["B", "AY1"][..]),
            ("can", &["K", "AE1", "N"][..]),
            ("cpu", &["S", "IY1", "P", "IY1", "Y", "UW1"][..]),
            ("data", &["D", "EY1", "T", "AH0"][..]),
            ("do", &["D", "UW1"][..]),
            ("engine", &["EH1", "N", "JH", "AH0", "N"][..]),
            ("for", &["F", "AO1", "R"][..]),
            ("from", &["F", "R", "AH1", "M"][..]),
            ("good", &["G", "UH1", "D"][..]),
            ("gpt", &["JH", "IY1", "P", "IY1", "T", "IY1"][..]),
            ("have", &["HH", "AE1", "V"][..]),
            ("hello", &["HH", "AH0", "L", "OW1"][..]),
            ("hi", &["HH", "AY1"][..]),
            ("i", &["AY1"][..]),
            ("in", &["IH1", "N"][..]),
            ("is", &["IH1", "Z"][..]),
            ("it", &["IH1", "T"][..]),
            ("local", &["L", "OW1", "K", "AH0", "L"][..]),
            ("mcp", &["EH1", "M", "S", "IY1", "P", "IY1"][..]),
            ("model", &["M", "AA1", "D", "AH0", "L"][..]),
            ("my", &["M", "AY1"][..]),
            ("no", &["N", "OW1"][..]),
            ("not", &["N", "AA1", "T"][..]),
            ("of", &["AH1", "V"][..]),
            ("ok", &["OW2", "K", "EY1"][..]),
            ("on", &["AA1", "N"][..]),
            ("one", &["W", "AH1", "N"][..]),
            ("onnx", &["AA1", "N", "IH0", "K", "S"][..]),
            ("or", &["AO1", "R"][..]),
            ("rust", &["R", "AH1", "S", "T"][..]),
            ("server", &["S", "ER1", "V", "ER0"][..]),
            ("speech", &["S", "P", "IY1", "CH"][..]),
            ("system", &["S", "IH1", "S", "T", "AH0", "M"][..]),
            ("test", &["T", "EH1", "S", "T"][..]),
            ("text", &["T", "EH1", "K", "S", "T"][..]),
            ("thank", &["TH", "AE1", "NG", "K"][..]),
            ("thanks", &["TH", "AE1", "NG", "K", "S"][..]),
            ("that", &["DH", "AE1", "T"][..]),
            ("the", &["DH", "AH0"][..]),
            ("this", &["DH", "IH1", "S"][..]),
            ("to", &["T", "UW1"][..]),
            ("tts", &["T", "IY1", "T", "IY1", "EH1", "S"][..]),
            ("two", &["T", "UW1"][..]),
            ("voice", &["V", "OY1", "S"][..]),
            ("we", &["W", "IY1"][..]),
            ("welcome", &["W", "EH1", "L", "K", "AH0", "M"][..]),
            ("with", &["W", "IH1", "DH"][..]),
            ("world", &["W", "ER1", "L", "D"][..]),
            ("yes", &["Y", "EH1", "S"][..]),
            ("you", &["Y", "UW1"][..]),
            ("your", &["Y", "AO1", "R"][..]),
        ])
    })
}

pub fn g2p_en(raw_text: &str, lang_pack: Option<&LoadedLangPack>) -> Vec<String> {
    let normalized = normalize_punctuation(raw_text);
    let sym_map = symbol_to_id_map();
    let ext_dict = lang_pack.map(|p| &p.dict);
    let core = core_cmudict();

    let mut phones = Vec::new();
    let mut token = String::new();

    let flush_word = |word: &str, out: &mut Vec<String>| {
        if word.is_empty() {
            return;
        }
        let lower = word.to_ascii_lowercase();
        if let Some(dict) = ext_dict {
            if let Some(phs) = dict.get(&lower).or_else(|| dict.get(word)) {
                for p in phs {
                    if sym_map.contains_key(p.as_str()) {
                        out.push(p.clone());
                    }
                }
                return;
            }
        }
        if let Some(phs) = core.get(lower.as_str()) {
            for &p in *phs {
                out.push(p.to_string());
            }
            return;
        }
        // Pure digits -> spell digit names
        if lower.chars().all(|c| c.is_ascii_digit()) {
            for c in lower.chars() {
                let digit_ph: &[&str] = match c {
                    '0' => &["Z", "IH1", "R", "OW0"],
                    '1' => &["W", "AH1", "N"],
                    '2' => &["T", "UW1"],
                    '3' => &["TH", "R", "IY1"],
                    '4' => &["F", "AO1", "R"],
                    '5' => &["F", "AY1", "V"],
                    '6' => &["S", "IH1", "K", "S"],
                    '7' => &["S", "EH1", "V", "AH0", "N"],
                    '8' => &["EY1", "T"],
                    '9' => &["N", "AY1", "N"],
                    _ => &[],
                };
                out.extend(digit_ph.iter().map(|s| s.to_string()));
            }
            return;
        }
        // All-caps short acronym (<= 4 letters without vowels) -> spell letters
        let has_vowel = lower
            .bytes()
            .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'));
        if word.len() <= 4 && !has_vowel && word.chars().all(|c| c.is_ascii_alphabetic()) {
            for c in lower.chars() {
                out.extend(spell_letter(c).iter().map(|s| s.to_string()));
            }
            return;
        }
        // Grapheme-to-ARPA rule fallback
        for p in rule_based_en_word(&lower) {
            if sym_map.contains_key(p) {
                out.push(p.to_string());
            }
        }
    };

    for ch in normalized.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' {
            token.push(ch);
        } else {
            flush_word(&token, &mut phones);
            token.clear();
            if matches!(ch, '!' | '?' | '…' | ',' | '.' | '-') {
                let s = ch.to_string();
                if phones.last().map(String::as_str) != Some(s.as_str()) {
                    phones.push(s);
                }
            }
        }
    }
    flush_word(&token, &mut phones);
    phones
}

fn spell_letter(c: char) -> &'static [&'static str] {
    match c {
        'a' => &["EY1"],
        'b' => &["B", "IY1"],
        'c' => &["S", "IY1"],
        'd' => &["D", "IY1"],
        'e' => &["IY1"],
        'f' => &["EH1", "F"],
        'g' => &["JH", "IY1"],
        'h' => &["EY1", "CH"],
        'i' => &["AY1"],
        'j' => &["JH", "EY1"],
        'k' => &["K", "EY1"],
        'l' => &["EH1", "L"],
        'm' => &["EH1", "M"],
        'n' => &["EH1", "N"],
        'o' => &["OW1"],
        'p' => &["P", "IY1"],
        'q' => &["K", "Y", "UW1"],
        'r' => &["AA1", "R"],
        's' => &["EH1", "S"],
        't' => &["T", "IY1"],
        'u' => &["Y", "UW1"],
        'v' => &["V", "IY1"],
        'w' => &["D", "AH1", "B", "AH0", "L", "Y", "UW0"],
        'x' => &["EH1", "K", "S"],
        'y' => &["W", "AY1"],
        'z' => &["Z", "IY1"],
        _ => &[],
    }
}

fn rule_based_en_word(word: &str) -> Vec<&'static str> {
    let bytes = word.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let n = bytes.len();

    while i < n {
        let rest = &word[i..];
        if rest.starts_with("tion") || rest.starts_with("sion") {
            out.extend_from_slice(&["SH", "AH0", "N"]);
            i += 4;
        } else if rest.starts_with("ing") && i + 3 == n {
            out.extend_from_slice(&["IH0", "NG"]);
            i += 3;
        } else if rest.starts_with("ch") {
            out.push("CH");
            i += 2;
        } else if rest.starts_with("sh") {
            out.push("SH");
            i += 2;
        } else if rest.starts_with("th") {
            out.push("TH");
            i += 2;
        } else if rest.starts_with("ph") {
            out.push("F");
            i += 2;
        } else if rest.starts_with("ng") {
            out.push("NG");
            i += 2;
        } else if rest.starts_with("ck") {
            out.push("K");
            i += 2;
        } else if rest.starts_with("ee") || rest.starts_with("ea") {
            out.push("IY1");
            i += 2;
        } else if rest.starts_with("oo") {
            out.push("UW1");
            i += 2;
        } else if rest.starts_with("ou") || rest.starts_with("ow") {
            out.push("AW1");
            i += 2;
        } else if rest.starts_with("ai") || rest.starts_with("ay") {
            out.push("EY1");
            i += 2;
        } else if rest.starts_with("oi") || rest.starts_with("oy") {
            out.push("OY1");
            i += 2;
        } else if rest.starts_with("er") || rest.starts_with("ir") || rest.starts_with("ur") {
            out.push("ER0");
            i += 2;
        } else if rest.starts_with("ar") {
            out.extend_from_slice(&["AA1", "R"]);
            i += 2;
        } else if rest.starts_with("or") {
            out.extend_from_slice(&["AO1", "R"]);
            i += 2;
        } else {
            let b = bytes[i];
            // Silent trailing 'e' on longer words
            if b == b'e' && i + 1 == n && n > 3 {
                i += 1;
                continue;
            }
            match b {
                b'a' => out.push("AE1"),
                b'b' => out.push("B"),
                b'c' => {
                    if i + 1 < n && matches!(bytes[i + 1], b'e' | b'i' | b'y') {
                        out.push("S");
                    } else {
                        out.push("K");
                    }
                }
                b'd' => out.push("D"),
                b'e' => out.push("EH1"),
                b'f' => out.push("F"),
                b'g' => out.push("G"),
                b'h' => out.push("HH"),
                b'i' => out.push("IH1"),
                b'j' => out.push("JH"),
                b'k' => out.push("K"),
                b'l' => out.push("L"),
                b'm' => out.push("M"),
                b'n' => out.push("N"),
                b'o' => out.push("AA1"),
                b'p' => out.push("P"),
                b'q' => out.push("K"),
                b'r' => out.push("R"),
                b's' => out.push("S"),
                b't' => out.push("T"),
                b'u' => out.push("AH1"),
                b'v' => out.push("V"),
                b'w' => out.push("W"),
                b'x' => out.extend_from_slice(&["K", "S"]),
                b'y' => out.push(if i == 0 { "Y" } else { "IY0" }),
                b'z' => out.push("Z"),
                _ => {}
            }
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_g2p_known_and_oov_words() {
        let ph = g2p_en("Hello world, Rust TTS!", None);
        assert_eq!(
            ph,
            vec![
                "HH", "AH0", "L", "OW1", "W", "ER1", "L", "D", ",", "R", "AH1", "S", "T", "T",
                "IY1", "T", "IY1", "EH1", "S", "!"
            ]
        );
        let oov = g2p_en("supercharging 42", None);
        assert!(!oov.is_empty());
        assert!(!oov.contains(&"UNK".to_string()));
    }
}
