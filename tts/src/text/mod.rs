//! Multilingual text preprocessing pipeline:
//! - Sentence splitting (`cut_punc` custom punctuation or `cut5` smart punctuation chunking)
//! - Mixed-language span segmentation (`auto` or explicit `zh` / `en` / `ja` / `ko` / `yue` / custom OBS langs)
//! - Phoneme extraction (`symbols_v2` IDs) + `word2ph` alignment for Chinese RoBERTa BERT features.

pub mod en;
pub mod ja;
pub mod ko_yue;
pub mod lang_pack;
pub mod normalizer;
pub mod zh;

use crate::symbols::phones_to_ids;
use crate::text::lang_pack::LangPackRegistry;

#[derive(Debug, Clone)]
pub struct PreprocessedSegment {
    pub raw_text: String,
    pub phones: Vec<String>,
    pub phone_ids: Vec<i64>,
    /// Per-span metadata so Chinese spans receive real RoBERTa BERT features while
    /// non-Chinese spans receive exact zeros (matching GPT-SoVITS v2/v2ProPlus).
    pub bert_spans: Vec<BertSpan>,
}

#[derive(Debug, Clone)]
pub enum BertSpan {
    Chinese {
        norm_text: String,
        word2ph: Vec<usize>,
    },
    Zeros {
        phone_count: usize,
    },
}

impl PreprocessedSegment {
    pub fn has_chinese(&self) -> bool {
        self.bert_spans
            .iter()
            .any(|s| matches!(s, BertSpan::Chinese { .. }))
    }
}

/// Split input text into synthesis segments.
/// - If `cut_punc` is non-empty, splits strictly on those characters (compatible with `umeko-tts-server`).
/// - Otherwise applies GPT-SoVITS `cut5`-style punctuation splitting with short-segment merging.
pub fn split_text_segments(text: &str, cut_punc: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let custom_seps: Vec<char> = cut_punc.chars().collect();
    let default_seps: &[char] = &['。', '！', '？', '!', '?', '；', ';', '\n', '…'];
    let soft_seps: &[char] = &['，', ',', '、', '：', ':'];

    let mut raw_pieces = Vec::new();
    let mut buf = String::new();

    for ch in trimmed.chars() {
        buf.push(ch);
        let is_hard = if !custom_seps.is_empty() {
            custom_seps.contains(&ch)
        } else {
            default_seps.contains(&ch)
        };
        let is_soft_break =
            custom_seps.is_empty() && soft_seps.contains(&ch) && buf.chars().count() >= 45;
        if is_hard || is_soft_break {
            let s = buf.trim().to_string();
            if !s.is_empty() {
                raw_pieces.push(s);
            }
            buf.clear();
        }
    }
    let tail = buf.trim().to_string();
    if !tail.is_empty() {
        raw_pieces.push(tail);
    }

    // If custom cut_punc is set, preserve explicit user boundaries.
    if !custom_seps.is_empty() {
        return raw_pieces;
    }

    // Merge tiny fragments (< 6 chars) with neighbor so GPT-SoVITS avoids unstable ultra-short segments.
    let mut merged: Vec<String> = Vec::new();
    for piece in raw_pieces {
        if let Some(last) = merged.last_mut() {
            if last.chars().count() < 6 && last.chars().count() + piece.chars().count() <= 60 {
                last.push_str(&piece);
                continue;
            }
        }
        merged.push(piece);
    }
    if merged.len() >= 2 && merged.last().map_or(false, |s| s.chars().count() < 5) {
        let last = merged.pop().unwrap();
        if let Some(prev) = merged.last_mut() {
            prev.push_str(&last);
        }
    }
    merged
}

/// Preprocess a single text segment into `symbols_v2` phoneme IDs + BERT span descriptors.
pub fn preprocess_segment(
    segment: &str,
    text_lang: &str,
    lang_packs: &LangPackRegistry,
) -> PreprocessedSegment {
    let lang = text_lang.trim().to_ascii_lowercase();
    let mut phones = Vec::new();
    let mut bert_spans = Vec::new();

    match lang.as_str() {
        "zh" => {
            // Even in explicit `zh`, split embedded English/Latin tokens smoothly for mixed-Chinese tech text
            for (span_lang, span_text) in segment_zh_en(segment) {
                if span_lang == "en" {
                    let ph = en::g2p_en(&span_text, lang_packs.get("en").as_ref());
                    if !ph.is_empty() {
                        bert_spans.push(BertSpan::Zeros {
                            phone_count: ph.len(),
                        });
                        phones.extend(ph);
                    }
                } else {
                    let out = zh::g2p_zh(&span_text, lang_packs.get("zh").as_ref());
                    if !out.phones.is_empty() {
                        bert_spans.push(BertSpan::Chinese {
                            norm_text: out.norm_text,
                            word2ph: out.word2ph,
                        });
                        phones.extend(out.phones);
                    }
                }
            }
        }
        "en" => {
            let ph = en::g2p_en(segment, lang_packs.get("en").as_ref());
            if !ph.is_empty() {
                bert_spans.push(BertSpan::Zeros {
                    phone_count: ph.len(),
                });
                phones.extend(ph);
            }
        }
        "ja" => {
            let ph = ja::g2p_ja(segment, lang_packs.get("ja").as_ref());
            if !ph.is_empty() {
                bert_spans.push(BertSpan::Zeros {
                    phone_count: ph.len(),
                });
                phones.extend(ph);
            }
        }
        "ko" => {
            let ph = ko_yue::g2p_ko(segment);
            if !ph.is_empty() {
                bert_spans.push(BertSpan::Zeros {
                    phone_count: ph.len(),
                });
                phones.extend(ph);
            }
        }
        "yue" => {
            let ph = ko_yue::g2p_yue(segment, lang_packs.get("yue").as_ref());
            if !ph.is_empty() {
                bert_spans.push(BertSpan::Zeros {
                    phone_count: ph.len(),
                });
                phones.extend(ph);
            }
        }
        "auto" => {
            for (span_lang, span_text) in segment_auto_langs(segment) {
                let sub = preprocess_segment(&span_text, &span_lang, lang_packs);
                phones.extend(sub.phones);
                bert_spans.extend(sub.bert_spans);
            }
        }
        other => {
            // Dynamic OBS language pack fallback for any newly added language code!
            if let Some(pack) = lang_packs.get(other) {
                let ph = ko_yue::g2p_dict_rules(segment, &pack);
                if !ph.is_empty() {
                    bert_spans.push(BertSpan::Zeros {
                        phone_count: ph.len(),
                    });
                    phones.extend(ph);
                }
            } else {
                // Unknown language falls back to auto detection
                return preprocess_segment(segment, "auto", lang_packs);
            }
        }
    }

    if phones.is_empty() {
        phones.push(".".to_string());
        bert_spans.push(BertSpan::Zeros { phone_count: 1 });
    }

    let phone_ids = phones_to_ids(&phones);
    PreprocessedSegment {
        raw_text: segment.to_string(),
        phones,
        phone_ids,
        bert_spans,
    }
}

fn is_hiragana_or_katakana(c: char) -> bool {
    let u = c as u32;
    (0x3040..=0x30FF).contains(&u) || u == 0x30FC
}

fn is_hangul(c: char) -> bool {
    let u = c as u32;
    (0xAC00..=0xD7A3).contains(&u) || (0x1100..=0x11FF).contains(&u) || (0x3130..=0x318F).contains(&u)
}

fn is_cjk_ideograph(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FFF).contains(&u) || (0x3400..=0x4DBF).contains(&u)
}

fn segment_zh_en(text: &str) -> Vec<(&'static str, String)> {
    let mut spans: Vec<(&'static str, String)> = Vec::new();
    let mut cur_lang: Option<&'static str> = None;
    let mut buf = String::new();

    for ch in text.chars() {
        let ch_lang = if ch.is_ascii_alphabetic() {
            Some("en")
        } else if is_cjk_ideograph(ch) {
            Some("zh")
        } else {
            None
        };

        if let Some(l) = ch_lang {
            if let Some(prev) = cur_lang {
                if prev != l && !buf.trim().is_empty() {
                    spans.push((prev, std::mem::take(&mut buf)));
                }
            }
            cur_lang = Some(l);
        }
        buf.push(ch);
    }
    if !buf.trim().is_empty() {
        spans.push((cur_lang.unwrap_or("zh"), buf));
    }
    spans
}

fn segment_auto_langs(text: &str) -> Vec<(String, String)> {
    // If the whole sentence contains Kana, treat CJK ideographs inside it as Japanese context
    let sentence_has_kana = text.chars().any(is_hiragana_or_katakana);
    let mut spans: Vec<(String, String)> = Vec::new();
    let mut cur_lang: Option<&'static str> = None;
    let mut buf = String::new();

    for ch in text.chars() {
        let ch_lang = if is_hiragana_or_katakana(ch) {
            Some("ja")
        } else if is_hangul(ch) {
            Some("ko")
        } else if is_cjk_ideograph(ch) {
            Some(if sentence_has_kana { "ja" } else { "zh" })
        } else if ch.is_ascii_alphabetic() {
            Some("en")
        } else {
            None
        };

        if let Some(l) = ch_lang {
            if let Some(prev) = cur_lang {
                if prev != l && !buf.trim().is_empty() {
                    spans.push((prev.to_string(), std::mem::take(&mut buf)));
                }
            }
            cur_lang = Some(l);
        }
        buf.push(ch);
    }
    if !buf.trim().is_empty() {
        spans.push((cur_lang.unwrap_or("zh").to_string(), buf));
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn splits_and_handles_mixed_zh_en_ja() {
        let dir = tempdir().unwrap();
        let packs = LangPackRegistry::new(dir.path());

        let segs = split_text_segments("你好！欢迎使用 Rust TTS 引擎。今天天气很好。", "");
        assert_eq!(segs.len(), 2);

        let mixed = preprocess_segment("欢迎使用 Rust TTS 引擎。", "zh", &packs);
        assert!(mixed.has_chinese());
        assert!(mixed.phones.iter().any(|p| p == "R")); // English "Rust"
        assert!(mixed.phones.iter().any(|p| p == "h")); // Chinese "欢"
        assert_eq!(mixed.phones.len(), mixed.phone_ids.len());

        let auto_ja = preprocess_segment("こんにちは、world!", "auto", &packs);
        assert!(auto_ja.phones.iter().any(|p| p == "N"));
        assert!(auto_ja.phones.iter().any(|p| p == "W"));
    }
}
