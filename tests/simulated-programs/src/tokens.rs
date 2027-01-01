//! The words of a StableHLO text.

/// One word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextToken<'a> {
    /// A name, a number, or a shape with its element type (`8x16xf32`).
    Word(&'a str),
    /// `%name`, with `#2` behind it for the third of several results.
    Value(&'a str),
    /// `@name`.
    Symbol(&'a str),
    /// `#name`.
    Hash(&'a str),
    /// `^name`.
    Block(&'a str),
    /// A text in quotes.
    Text(&'a str),
    /// `->`.
    Arrow,
    /// Any other character.
    Mark(char),
}

fn in_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'$')
}

/// The words of `text`, each with the line on which it begins. What stands behind `//` up to the
/// end of its line is a comment, such as the head in front of a module.
pub fn tokens(text: &str) -> Result<Vec<(TextToken<'_>, usize)>, String> {
    let bytes = text.as_bytes();
    let (mut at, mut line, mut out) = (0, 1, Vec::new());
    // The end of the word that begins at `from`.
    let word = |from: usize| {
        let mut end = from;
        while bytes.get(end).is_some_and(|c| in_word(*c)) {
            end += 1;
        }
        end
    };
    while let Some(&c) = bytes.get(at) {
        let next = bytes.get(at + 1).copied().unwrap_or(b' ');
        let end = match c {
            b'\n' => {
                line += 1;
                at += 1;
                continue;
            }
            c if c.is_ascii_whitespace() => {
                at += 1;
                continue;
            }
            b'/' if next == b'/' => {
                at += text[at..].find('\n').unwrap_or(text.len() - at);
                continue;
            }
            b'"' => {
                let mut end = at + 1;
                while bytes.get(end).is_some_and(|c| *c != b'"') {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                if end >= bytes.len() {
                    return Err(format!("line {line}: a text in quotes does not end"));
                }
                out.push((TextToken::Text(&text[at + 1..end]), line));
                line += text[at..end].matches('\n').count();
                end + 1
            }
            b'-' if next == b'>' => {
                out.push((TextToken::Arrow, line));
                at + 2
            }
            b'%' => {
                let mut end = word(at + 1);
                if bytes.get(end) == Some(&b'#') {
                    end = word(end + 1);
                }
                out.push((TextToken::Value(&text[at + 1..end]), line));
                end
            }
            b'@' | b'#' | b'^' => {
                let end = word(at + 1);
                let name = &text[at + 1..end];
                let token = match c {
                    b'@' => TextToken::Symbol(name),
                    b'#' => TextToken::Hash(name),
                    _ => TextToken::Block(name),
                };
                out.push((token, line));
                end
            }
            c if in_word(c) || c == b'-' && next.is_ascii_digit() => {
                let is_number = c == b'-' || c.is_ascii_digit() && next != b'x';
                let mut end = word(at + 1);
                let sign = matches!(bytes.get(end), Some(b'-' | b'+'));
                if is_number && sign && matches!(bytes[end - 1], b'e' | b'E') {
                    end = word(end + 1);
                }
                out.push((TextToken::Word(&text[at..end]), line));
                end
            }
            c => {
                let c = if c.is_ascii() { c } else { b'?' };
                out.push((TextToken::Mark(char::from(c)), line));
                let mut end = at + 1;
                while !text.is_char_boundary(end) {
                    end += 1;
                }
                end
            }
        };
        at = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_in_words() {
        use TextToken::{Arrow, Mark, Symbol, Text, Value, Word};
        let text = "%v1:2 = \"a.b\"(%arg0, %v0#1) <{x = -1.5e-3, y = @f}>\n: () -> tensor<2x3xf32>";
        let read = tokens(text).expect("words");
        let words: Vec<_> = read.iter().map(|t| t.0).collect();
        let start = [
            Value("v1"),
            Mark(':'),
            Word("2"),
            Mark('='),
            Text("a.b"),
            Mark('('),
            Value("arg0"),
            Mark(','),
            Value("v0#1"),
            Mark(')'),
        ];
        assert_eq!(words[..10], start);
        assert!(words.contains(&Word("-1.5e-3")) && words.contains(&Symbol("f")));
        let end = [Arrow, Word("tensor"), Mark('<'), Word("2x3xf32"), Mark('>')];
        assert!(words.ends_with(&end));
        assert_eq!(read.last().map(|t| t.1), Some(2));
    }

    #[test]
    fn a_comment_is_no_word_and_its_line_counts() {
        let read = tokens("// takes \"slot 0\nx // }\n\"a // b\" / // the end").expect("words");
        let want = [
            (TextToken::Word("x"), 2),
            (TextToken::Text("a // b"), 3),
            (TextToken::Mark('/'), 3),
        ];
        assert_eq!(read, want);
    }

    #[test]
    fn a_text_without_an_end_is_refused() {
        assert!(tokens("a\n\"b").is_err_and(|e| e.contains("line 2")));
        assert!(tokens("\"b\\").is_err());
    }
}
