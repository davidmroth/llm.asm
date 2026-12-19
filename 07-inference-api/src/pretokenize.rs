//! Pre-tokenization splitter matching Qwen3.8-Flash-Next and Qwen4-35B-A3B.
//!
//! Both models share the HuggingFace `Split` regex (behavior: `Isolated`):
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! Emitting each isolated piece as its own framed text segment prevents the
//! worker's raw-byte BPE encoder from merging across indentation or symbol
//! boundaries (for example turning `\n  apply` into `\n` + `  ` + `apply`).

/// Iterator yielding isolated pre-tokenized slices of `text` whose
/// concatenation equals `text` byte-for-byte.
pub struct Split<'a> {
    text: &'a str,
    pos: usize,
}

/// Split `text` using Qwen's isolated pre-tokenizer rules.
pub fn split(text: &str) -> Split<'_> {
    Split { text, pos: 0 }
}

impl<'a> Iterator for Split<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let rest = &self.text[self.pos..];
        if rest.is_empty() {
            return None;
        }
        let len = next_piece_len(rest);
        debug_assert!(len > 0);
        let piece = &rest[..len];
        self.pos += len;
        Some(piece)
    }
}

fn next_piece_len(rest: &str) -> usize {
    if let Some(len) = match_contraction(rest) {
        return len;
    }
    if let Some(len) = match_word(rest) {
        return len;
    }
    let first = rest.chars().next().expect("non-empty rest");
    if is_number(first) {
        return first.len_utf8();
    }
    if let Some(len) = match_symbol(rest) {
        return len;
    }
    match_whitespace(rest).unwrap_or(first.len_utf8())
}

fn match_contraction(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return None;
    }
    let second = bytes.get(1)?.to_ascii_lowercase();
    if matches!(second, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    let third = bytes.get(2)?.to_ascii_lowercase();
    matches!((second, third), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')).then_some(3)
}

fn match_word(rest: &str) -> Option<usize> {
    let mut iter = rest.char_indices();
    let (_, first) = iter.next()?;
    let mut end = if is_letter_or_mark(first) {
        first.len_utf8()
    } else if first == '\r' || first == '\n' || is_number(first) {
        return None;
    } else {
        let (_, second) = iter.next()?;
        if !is_letter_or_mark(second) {
            return None;
        }
        first.len_utf8() + second.len_utf8()
    };
    while let Some(ch) = rest[end..].chars().next() {
        if !is_letter_or_mark(ch) {
            break;
        }
        end += ch.len_utf8();
    }
    Some(end)
}

fn match_symbol(rest: &str) -> Option<usize> {
    let mut end = usize::from(rest.starts_with(' '));
    let start = end;
    while let Some(ch) = rest[end..].chars().next() {
        if !is_punct_or_symbol(ch) {
            break;
        }
        end += ch.len_utf8();
    }
    if end == start {
        return None;
    }
    while let Some(ch) = rest[end..].chars().next() {
        if ch != '\r' && ch != '\n' {
            break;
        }
        end += ch.len_utf8();
    }
    Some(end)
}

fn match_whitespace(rest: &str) -> Option<usize> {
    let mut end = 0;
    let mut last_newline_end = 0;
    let mut prev_ws_end = 0;
    let mut ws_count = 0usize;
    while let Some(ch) = rest[end..].chars().next() {
        if !ch.is_whitespace() {
            break;
        }
        prev_ws_end = end;
        end += ch.len_utf8();
        ws_count += 1;
        if ch == '\r' || ch == '\n' {
            last_newline_end = end;
        }
    }
    if ws_count == 0 {
        return None;
    }
    if last_newline_end > 0 {
        return Some(last_newline_end);
    }
    if end < rest.len() && ws_count > 1 {
        return Some(prev_ws_end);
    }
    Some(end)
}

fn is_letter_or_mark(ch: char) -> bool {
    // Exclude numeric letter-like symbols (Nl) since the regex checks \p{N}
    // separately in the excluded prefix class.
    !ch.is_numeric() && (ch.is_alphabetic() || is_combining_mark(ch))
}

fn is_number(ch: char) -> bool {
    ch.is_numeric()
}

fn is_punct_or_symbol(ch: char) -> bool {
    !ch.is_whitespace() && !is_letter_or_mark(ch) && !is_number(ch)
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

#[cfg(test)]
mod tests {
    use super::split;

    fn pieces(text: &str) -> Vec<&str> {
        split(text).collect()
    }

    #[test]
    fn splits_two_four_and_six_space_indents_like_qwen() {
        assert_eq!(pieces("{\n  applyMoraleShock("), ["{\n", " ", " applyMoraleShock", "("]);
        assert_eq!(pieces("{\n      if ("), ["{\n", "     ", " if", " ("]);
        assert_eq!(pieces("{\n    return 1;\n}"), ["{\n", "   ", " return", " ", "1", ";\n", "}"]);
    }

    #[test]
    fn splits_generics_quotes_tabs_and_crlf() {
        assert_eq!(
            pieces("MotorProgram<\"flee\">"),
            ["MotorProgram", "<\"", "flee", "\">"]
        );
        assert_eq!(pieces("\t  return\r\n"), ["\t ", " return", "\r\n"]);
        assert_eq!(pieces("   \r\n  x"), ["   \r\n", " ", " x"]);
    }

    #[test]
    fn splits_contractions_digits_and_trailing_spaces() {
        assert_eq!(pieces("Don't stop 42"), ["Don", "'t", " stop", " ", "4", "2"]);
        assert_eq!(pieces("a   "), ["a", "   "]);
        assert_eq!(pieces("a   \n  \n  b"), ["a", "   \n  \n", " ", " b"]);
    }

    #[test]
    fn preserves_concatenation_for_unicode_and_combining_marks() {
        let sample = "café e\u{0301} → rear\t  \"flee\"\r\n";
        let out: String = split(sample).collect();
        assert_eq!(out, sample);
        assert_eq!(pieces("e\u{0301}"), ["e\u{0301}"]);
    }
}
