//! Japanese G2P producing GPT-SoVITS `ja_symbols` without C++ MeCab/OpenJTalk DLL issues.
//!
//! - Converts Katakana to Hiragana, applies longest-match Kanji->Kana dictionary from
//!   `langs/lang-ja.gsvpack` (if installed), then converts Kana (including digraphs, sokuon `っ`->`cl`,
//!   moraic nasal `ん`->`N`, and long vowel mark `ー`) directly to GPT-SoVITS `ja_symbols`.

use crate::symbols::symbol_to_id_map;
use crate::text::lang_pack::LoadedLangPack;
use crate::text::normalizer::normalize_punctuation;

pub fn g2p_ja(raw_text: &str, lang_pack: Option<&LoadedLangPack>) -> Vec<String> {
    let normalized = normalize_punctuation(raw_text);
    // Apply longest-match Kanji->Kana replacement if OBS `lang-ja.gsvpack` dictionary is present.
    let expanded = if let Some(pack) = lang_pack {
        apply_kanji_dict(&normalized, &pack.dict)
    } else {
        normalized
    };

    // Convert Katakana -> Hiragana
    let hira: Vec<char> = expanded.chars().map(katakana_to_hiragana).collect();
    let sym_map = symbol_to_id_map();
    let mut phones: Vec<String> = Vec::new();
    let mut last_vowel: Option<&'static str> = None;

    let mut i = 0;
    while i < hira.len() {
        let c = hira[i];
        if matches!(c, '!' | '?' | '…' | ',' | '.' | '-') {
            let s = c.to_string();
            if phones.last().map(String::as_str) != Some(s.as_str()) {
                phones.push(s);
            }
            last_vowel = None;
            i += 1;
            continue;
        }
        if c == 'ー' {
            if let Some(v) = last_vowel {
                phones.push(v.to_string());
            }
            i += 1;
            continue;
        }
        if c == 'っ' {
            phones.push("cl".to_string());
            i += 1;
            continue;
        }
        if c == 'ん' {
            phones.push("N".to_string());
            last_vowel = None;
            i += 1;
            continue;
        }

        // Check 2-char digraphs first (きゃ, しゅ, ちょ, ふぁ, etc.)
        if i + 1 < hira.len() {
            if let Some(pair) = digraph_to_phones(c, hira[i + 1]) {
                for &p in pair {
                    if sym_map.contains_key(p) {
                        phones.push(p.to_string());
                    }
                    if is_ja_vowel(p) {
                        last_vowel = Some(p);
                    }
                }
                i += 2;
                continue;
            }
        }

        if let Some(seq) = single_kana_to_phones(c) {
            for &p in seq {
                if sym_map.contains_key(p) {
                    phones.push(p.to_string());
                }
                if is_ja_vowel(p) {
                    last_vowel = Some(p);
                }
            }
        }
        i += 1;
    }

    phones
}

fn katakana_to_hiragana(c: char) -> char {
    match c as u32 {
        0x30A1..=0x30F6 => char::from_u32(c as u32 - 0x60).unwrap_or(c),
        _ => c,
    }
}

fn is_ja_vowel(p: &str) -> bool {
    matches!(p, "a" | "i" | "u" | "e" | "o")
}

fn apply_kanji_dict(text: &str, dict: &std::collections::HashMap<String, Vec<String>>) -> String {
    if dict.is_empty() {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let max_len = dict.keys().map(|k| k.chars().count()).max().unwrap_or(1).min(12);
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let mut matched = false;
        let end_max = (i + max_len).min(chars.len());
        for end in (i + 1..=end_max).rev() {
            let slice: String = chars[i..end].iter().collect();
            if let Some(vals) = dict.get(&slice) {
                for v in vals {
                    out.push_str(v);
                }
                i = end;
                matched = true;
                break;
            }
        }
        if !matched {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn digraph_to_phones(a: char, b: char) -> Option<&'static [&'static str]> {
    Some(match (a, b) {
        ('き', 'ゃ') => &["ky", "a"],
        ('き', 'ゅ') => &["ky", "u"],
        ('き', 'ょ') => &["ky", "o"],
        ('ぎ', 'ゃ') => &["gy", "a"],
        ('ぎ', 'ゅ') => &["gy", "u"],
        ('ぎ', 'ょ') => &["gy", "o"],
        ('し', 'ゃ') => &["sh", "a"],
        ('し', 'ゅ') => &["sh", "u"],
        ('し', 'ぇ') => &["sh", "e"],
        ('し', 'ょ') => &["sh", "o"],
        ('じ', 'ゃ') | ('ぢ', 'ゃ') => &["j", "a"],
        ('じ', 'ゅ') | ('ぢ', 'ゅ') => &["j", "u"],
        ('じ', 'ぇ') => &["j", "e"],
        ('じ', 'ょ') | ('ぢ', 'ょ') => &["j", "o"],
        ('ち', 'ゃ') => &["ch", "a"],
        ('ち', 'ゅ') => &["ch", "u"],
        ('ち', 'ぇ') => &["ch", "e"],
        ('ち', 'ょ') => &["ch", "o"],
        ('に', 'ゃ') => &["ny", "a"],
        ('に', 'ゅ') => &["ny", "u"],
        ('に', 'ょ') => &["ny", "o"],
        ('ひ', 'ゃ') => &["hy", "a"],
        ('ひ', 'ゅ') => &["hy", "u"],
        ('ひ', 'ょ') => &["hy", "o"],
        ('び', 'ゃ') => &["by", "a"],
        ('び', 'ゅ') => &["by", "u"],
        ('び', 'ょ') => &["by", "o"],
        ('ぴ', 'ゃ') => &["py", "a"],
        ('ぴ', 'ゅ') => &["py", "u"],
        ('ぴ', 'ょ') => &["py", "o"],
        ('み', 'ゃ') => &["my", "a"],
        ('み', 'ゅ') => &["my", "u"],
        ('み', 'ょ') => &["my", "o"],
        ('り', 'ゃ') => &["ry", "a"],
        ('り', 'ゅ') => &["ry", "u"],
        ('り', 'ょ') => &["ry", "o"],
        ('ふ', 'ぁ') => &["f", "a"],
        ('ふ', 'ぃ') => &["f", "i"],
        ('ふ', 'ぇ') => &["f", "e"],
        ('ふ', 'ぉ') => &["f", "o"],
        ('て', 'ぃ') => &["t", "i"],
        ('で', 'ぃ') => &["d", "i"],
        ('で', 'ゅ') => &["dy", "u"],
        ('ヴ', 'ぁ') | ('ゔ', 'ぁ') => &["v", "a"],
        ('ヴ', 'ぃ') | ('ゔ', 'ぃ') => &["v", "i"],
        ('ヴ', 'ぇ') | ('ゔ', 'ぇ') => &["v", "e"],
        ('ヴ', 'ぉ') | ('ゔ', 'ぉ') => &["v", "o"],
        _ => return None,
    })
}

fn single_kana_to_phones(c: char) -> Option<&'static [&'static str]> {
    Some(match c {
        'あ' | 'ぁ' => &["a"],
        'い' | 'ぃ' => &["i"],
        'う' | 'ぅ' => &["u"],
        'え' | 'ぇ' => &["e"],
        'お' | 'ぉ' => &["o"],
        'か' => &["k", "a"],
        'き' => &["k", "i"],
        'く' => &["k", "u"],
        'け' => &["k", "e"],
        'こ' => &["k", "o"],
        'が' => &["g", "a"],
        'ぎ' => &["g", "i"],
        'ぐ' => &["g", "u"],
        'げ' => &["g", "e"],
        'ご' => &["g", "o"],
        'さ' => &["s", "a"],
        'し' => &["sh", "i"],
        'す' => &["s", "u"],
        'せ' => &["s", "e"],
        'そ' => &["s", "o"],
        'ざ' => &["z", "a"],
        'じ' | 'ぢ' => &["j", "i"],
        'ず' | 'づ' => &["z", "u"],
        'ぜ' => &["z", "e"],
        'ぞ' => &["z", "o"],
        'た' => &["t", "a"],
        'ち' => &["ch", "i"],
        'つ' => &["ts", "u"],
        'て' => &["t", "e"],
        'と' => &["t", "o"],
        'だ' => &["d", "a"],
        'で' => &["d", "e"],
        'ど' => &["d", "o"],
        'な' => &["n", "a"],
        'に' => &["n", "i"],
        'ぬ' => &["n", "u"],
        'ね' => &["n", "e"],
        'の' => &["n", "o"],
        'は' => &["h", "a"],
        'ひ' => &["h", "i"],
        'ふ' => &["f", "u"],
        'へ' => &["h", "e"],
        'ほ' => &["h", "o"],
        'ば' => &["b", "a"],
        'び' => &["b", "i"],
        'ぶ' => &["b", "u"],
        'べ' => &["b", "e"],
        'ぼ' => &["b", "o"],
        'ぱ' => &["p", "a"],
        'ぴ' => &["p", "i"],
        'ぷ' => &["p", "u"],
        'ぺ' => &["p", "e"],
        'ぽ' => &["p", "o"],
        'ま' => &["m", "a"],
        'み' => &["m", "i"],
        'む' => &["m", "u"],
        'め' => &["m", "e"],
        'も' => &["m", "o"],
        'や' | 'ゃ' => &["y", "a"],
        'ゆ' | 'ゅ' => &["y", "u"],
        'よ' | 'ょ' => &["y", "o"],
        'ら' => &["r", "a"],
        'り' => &["r", "i"],
        'る' => &["r", "u"],
        'れ' => &["r", "e"],
        'ろ' => &["r", "o"],
        'わ' | 'ゎ' => &["w", "a"],
        'を' => &["o"],
        'ゔ' => &["v", "u"],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn japanese_kana_digraph_and_sokuon() {
        let ph = g2p_ja("こんにちは、ちょっとコーヒー！", None);
        assert_eq!(
            ph,
            vec![
                "k", "o", "N", "n", "i", "ch", "i", "h", "a", ",", "ch", "o", "cl", "t", "o", "k",
                "o", "o", "h", "i", "i", "!"
            ]
        );
    }
}
