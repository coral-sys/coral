//! **Token bytes to whole characters**: a token can end inside a UTF-8 character (byte-level
//! tokenizers split characters), so a reply's text is released only in whole characters. A trailing
//! unfinished character is held for the next token; an invalid byte sequence becomes U+FFFD, as a
//! lossy UTF-8 decode writes it; at the end a still unfinished character is released as U+FFFD.

/// The replacement character's UTF-8 bytes.
const REPLACEMENT: &[u8] = "\u{FFFD}".as_bytes();

/// **The bytes of a trailing unfinished character**, between tokens.
#[derive(Debug, Default)]
pub struct Utf8Hold {
    held: Vec<u8>,
}

impl Utf8Hold {
    /// Appends to `out` every whole character of the held bytes followed by `bytes` (an invalid
    /// sequence as U+FFFD), and holds a trailing unfinished character.
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<u8>) {
        self.held.extend_from_slice(bytes);
        let mut start = 0;
        while let Some(rest) = self.held.get(start..) {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.extend_from_slice(text.as_bytes());
                    start = self.held.len();
                    break;
                }
                Err(e) => {
                    out.extend_from_slice(rest.get(..e.valid_up_to()).unwrap_or_default());
                    start += e.valid_up_to();
                    match e.error_len() {
                        Some(bad) => {
                            out.extend_from_slice(REPLACEMENT);
                            start += bad;
                        }
                        // An unfinished character at the end: held for the next token.
                        None => break,
                    }
                }
            }
        }
        self.held.drain(..start.min(self.held.len()));
    }

    /// Releases what is held at the reply's end: an unfinished character as U+FFFD.
    pub fn finish(&mut self, out: &mut Vec<u8>) {
        if !self.held.is_empty() {
            out.extend_from_slice(REPLACEMENT);
            self.held.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text released for `pieces` pushed in order, then the end.
    fn run(pieces: &[&[u8]]) -> (Vec<Vec<u8>>, Vec<u8>) {
        let mut h = Utf8Hold::default();
        let steps = pieces
            .iter()
            .map(|p| {
                let mut out = Vec::new();
                h.push(p, &mut out);
                out
            })
            .collect();
        let mut end = Vec::new();
        h.finish(&mut end);
        (steps, end)
    }

    /// **A character split across tokens is released whole, with the token that finishes it.** `é`
    /// is `C3 A9`; `€` is `E2 82 AC`, split in three.
    #[test]
    fn a_split_character_is_released_whole() {
        let (steps, end) = run(&[b"a\xC3", b"\xA9b", b"\xE2", b"\x82", b"\xAC"]);
        assert_eq!(
            steps,
            [
                b"a".to_vec(),
                "éb".as_bytes().to_vec(),
                vec![],
                vec![],
                "€".as_bytes().to_vec()
            ]
        );
        assert!(end.is_empty());
    }

    /// **Invalid bytes become U+FFFD; an unfinished character at the end does too.** Controls: a
    /// stray continuation byte, a lead byte followed by a non-continuation, and a lead byte left at
    /// the end.
    #[test]
    fn invalid_and_unfinished_bytes_become_the_replacement_character() {
        let (steps, end) = run(&[b"x\x80y", b"\xC3z"]);
        assert_eq!(
            steps,
            [
                "x\u{FFFD}y".as_bytes().to_vec(),
                "\u{FFFD}z".as_bytes().to_vec()
            ]
        );
        assert!(end.is_empty());
        let (steps, end) = run(&[b"ok\xE2\x82"]);
        assert_eq!((steps, end), (vec![b"ok".to_vec()], REPLACEMENT.to_vec()));
    }

    /// **Plain ASCII and whole characters pass through unchanged, token by token.**
    #[test]
    fn whole_text_passes_through() {
        let (steps, end) = run(&[b"hello ", "wörld".as_bytes()]);
        assert_eq!(steps, [b"hello ".to_vec(), "wörld".as_bytes().to_vec()]);
        assert!(end.is_empty());
    }
}
