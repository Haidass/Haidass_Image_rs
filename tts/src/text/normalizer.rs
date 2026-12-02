//! Text normalization: fullwidth->halfwidth, punctuation unification, and Chinese `cn2an` numerals.

/// Normalize fullwidth ASCII letters/digits and map punctuation to GPT-SoVITS canonical symbols.
pub fn normalize_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        match ch {
            // Ellipsis sequences
            '…' => {
                out.push('…');
                while i + 1 < chars.len() && chars[i + 1] == '…' {
                    i += 1;
                }
            }
            '.' if i + 2 < chars.len() && chars[i + 1] == '.' && chars[i + 2] == '.' => {
                out.push('…');
                i += 2;
            }
            // Chinese/Japanese punctuation -> GPT-SoVITS symbols_v2 punctuation
            '。' | '．' => out.push('.'),
            '，' | '、' | '；' | '：' | ';' | ':' => out.push(','),
            '！' => out.push('!'),
            '？' => out.push('?'),
            '—' | '–' | '―' | '－' | '~' | '～' => out.push('-'),
            // Remove brackets/quotes that have no phonetic value
            '“' | '”' | '‘' | '’' | '"' | '「' | '」' | '『' | '』' | '（' | '）' | '(' | ')'
            | '【' | '】' | '[' | ']' | '《' | '》' | '<' | '>' | '·' => {}
            // Fullwidth ASCII -> halfwidth
            '\u{FF01}'..='\u{FF5E}' => {
                if let Some(hw) = char::from_u32(ch as u32 - 0xFEE0) {
                    out.push(hw);
                }
            }
            '\u{3000}' | '\t' | '\r' | '\n' => out.push(' '),
            _ => out.push(ch),
        }
        i += 1;
    }
    out
}

/// Convert Arabic numbers, decimals, and percentages inside Chinese text into spoken Mandarin words.
pub fn replace_chinese_numbers(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0;

    while i < chars.len() {
        // Negative sign before digit
        let negative = chars[i] == '-'
            && i + 1 < chars.len()
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_alphanumeric());

        if negative || chars[i].is_ascii_digit() {
            let start = i;
            if negative {
                i += 1;
            }
            let int_start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let int_part: String = chars[int_start..i].iter().collect();

            let frac_part = if i < chars.len()
                && chars[i] == '.'
                && i + 1 < chars.len()
                && chars[i + 1].is_ascii_digit()
            {
                i += 1;
                let f_start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                Some(chars[f_start..i].iter().collect::<String>())
            } else {
                None
            };

            let is_percent = i < chars.len() && chars[i] == '%';
            if is_percent {
                i += 1;
            }

            // Detect 4-digit year followed by '年'
            let is_year = !negative
                && frac_part.is_none()
                && !is_percent
                && int_part.len() == 4
                && i < chars.len()
                && chars[i] == '年';

            if is_percent {
                out.push_str("百分之");
            }
            if negative {
                out.push('负');
            }
            if is_year || (int_part.len() > 1 && int_part.starts_with('0')) || int_part.len() > 12 {
                out.push_str(&digits_verbatim(&int_part));
            } else if let Ok(val) = int_part.parse::<u64>() {
                out.push_str(&u64_to_chinese(val));
            } else {
                out.push_str(&chars[start..i].iter().collect::<String>());
            }

            if let Some(frac) = frac_part {
                out.push('点');
                out.push_str(&digits_verbatim(&frac));
            }
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn digits_verbatim(s: &str) -> String {
    const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
    s.bytes()
        .map(|b| DIGITS[(b - b'0') as usize])
        .collect()
}

pub fn u64_to_chinese(n: u64) -> String {
    const DIGITS: [&str; 10] = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];
    if n == 0 {
        return "零".to_string();
    }
    if n < 10 {
        return DIGITS[n as usize].to_string();
    }
    if n < 20 {
        return if n == 10 {
            "十".to_string()
        } else {
            format!("十{}", DIGITS[(n - 10) as usize])
        };
    }

    fn section_to_cn(mut sec: u64) -> String {
        const UNITS: [&str; 4] = ["", "十", "百", "千"];
        let mut parts = Vec::new();
        let mut zero_pending = false;
        for u in 0..4 {
            let d = (sec % 10) as usize;
            sec /= 10;
            if d == 0 {
                if !parts.is_empty() {
                    zero_pending = true;
                }
            } else {
                if zero_pending {
                    parts.push("零".to_string());
                    zero_pending = false;
                }
                parts.push(format!("{}{}", DIGITS[d], UNITS[u]));
            }
            if sec == 0 {
                break;
            }
        }
        parts.reverse();
        parts.concat()
    }

    const BIG_UNITS: [&str; 4] = ["", "万", "亿", "兆"];
    let mut rem = n;
    let mut chunks = Vec::new();
    while rem > 0 {
        chunks.push(rem % 10_000);
        rem /= 10_000;
    }

    let mut result = String::new();
    let mut need_zero = false;
    for (idx, &sec) in chunks.iter().enumerate().rev() {
        if sec == 0 {
            if !result.is_empty() {
                need_zero = true;
            }
            continue;
        }
        if need_zero || (!result.is_empty() && sec < 1000) {
            if !result.ends_with('零') {
                result.push('零');
            }
        }
        need_zero = false;
        let mut s = section_to_cn(sec);
        if result.is_empty() && s.starts_with("一十") {
            s = s.trim_start_matches('一').to_string();
        }
        result.push_str(&s);
        result.push_str(BIG_UNITS[idx.min(3)]);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_chinese_numbers_accurately() {
        assert_eq!(u64_to_chinese(0), "零");
        assert_eq!(u64_to_chinese(15), "十五");
        assert_eq!(u64_to_chinese(105), "一百零五");
        assert_eq!(u64_to_chinese(20408), "二万零四百零八");
        assert_eq!(
            replace_chinese_numbers("2026年增长了12.5%，净增-3个"),
            "二零二六年增长了百分之十二点五，净增负三个"
        );
    }
}
