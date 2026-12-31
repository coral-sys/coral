//! The file in a `data:` URL: base64 in the standard alphabet, with its padding and no other
//! characters.

use super::header::File;
use super::{PictureError, MAX_FILE};

/// Marks a byte in [`VALUES`] that is not a base64 letter.
const NONE: u8 = 0xFF;

/// The six bits that each letter stands for.
const VALUES: [u8; 256] = {
    let letters = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut values = [NONE; 256];
    let mut i = 0;
    while i < letters.len() {
        values[letters[i] as usize] = i as u8;
        i += 1;
    }
    values
};

/// **A file still in base64**: the letters from its URL without the padding, all checked to be in
/// the alphabet. Any byte of the file can be read without decoding the rest.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Text<'a>(&'a [u8]);

impl<'a> Text<'a> {
    /// The file in the data URL `url`. The image type that the URL names is ignored: the file's
    /// first bytes decide. Allocates nothing.
    pub(super) fn of(url: &'a [u8]) -> Result<Text<'a>, PictureError> {
        let rest = url
            .strip_prefix(b"data:image/")
            .ok_or(PictureError::NotData)?;
        // The image type and its parameters are short, so a text without an early comma is refused
        // without searching it to its end.
        let comma = rest
            .iter()
            .take(128)
            .position(|b| *b == b',')
            .ok_or(PictureError::NotData)?;
        let (kind, text) = (&rest[..comma], &rest[comma + 1..]);
        if !kind.ends_with(b";base64") {
            return Err(PictureError::NotData);
        }
        Text::letters(text)
    }

    /// Checks the length of `text`, then its letters.
    fn letters(text: &'a [u8]) -> Result<Text<'a>, PictureError> {
        if text.is_empty() || !text.len().is_multiple_of(4) {
            return Err(PictureError::Base64);
        }
        let padding = text
            .iter()
            .rev()
            .take(2)
            .take_while(|b| **b == b'=')
            .count();
        let text = Text(&text[..text.len() - padding]);
        if text.long() > MAX_FILE {
            return Err(PictureError::LongFile);
        }
        let wrong = text
            .0
            .iter()
            .fold(0, |wrong, b| wrong | VALUES[usize::from(*b)])
            & 0x80;
        if wrong != 0 {
            Err(PictureError::Base64)
        } else {
            Ok(text)
        }
    }

    /// The file's bytes.
    pub(super) fn file(&self) -> Vec<u8> {
        let mut file = Vec::with_capacity(self.long());
        let mut fours = self.0.chunks_exact(4);
        for four in &mut fours {
            let bits = |i: usize| u32::from(VALUES[usize::from(four[i])]);
            let [_, a, b, c] =
                (bits(0) << 18 | bits(1) << 12 | bits(2) << 6 | bits(3)).to_be_bytes();
            file.extend_from_slice(&[a, b, c]);
        }
        // The last group may have only two or three letters, which stand for one or two bytes.
        let last = fours.remainder();
        file.extend_from_slice(&three(last)[..last.len().saturating_sub(1)]);
        file
    }
}

/// The three bytes that four letters stand for. Of three letters only the first two bytes count,
/// and of two letters only the first.
fn three(four: &[u8]) -> [u8; 3] {
    let bits = four.iter().fold(0u32, |bits, b| {
        bits << 6 | u32::from(VALUES[usize::from(*b)])
    });
    let [_, a, b, c] = (bits << (6 * (4 - four.len()))).to_be_bytes();
    [a, b, c]
}

impl File for Text<'_> {
    fn long(&self) -> usize {
        self.0.len() * 3 / 4
    }

    fn at(&self, i: usize) -> Option<u8> {
        (i < self.long()).then(|| {
            let from = i / 3 * 4;
            three(&self.0[from..self.0.len().min(from + 4)])[i % 3]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(text: &[u8]) -> Result<Vec<u8>, PictureError> {
        Text::letters(text).map(|t| t.file())
    }

    /// **The bytes are those of Python's `base64.b64decode(text, validate=True)`**, for each
    /// possible length of the last group.
    #[test]
    fn a_text_is_read_to_its_last_byte() {
        for (text, bytes) in [
            ("QQ==", &b"A"[..]),
            ("QUI=", b"AB"),
            ("QUJD", b"ABC"),
            ("+/+/AP8Q", b"\xfb\xff\xbf\x00\xff\x10"),
        ] {
            assert_eq!(decode(text.as_bytes()).as_deref(), Ok(bytes), "{text}");
            // Reading byte by byte gives the same bytes, and none past the last.
            let whole = Text::letters(text.as_bytes()).expect("letters");
            assert!(
                [0, 1, 2, 3, 4, 5, 6, usize::MAX]
                    .iter()
                    .all(|i| whole.at(*i) == bytes.get(*i).copied()),
                "{text}"
            );
        }
    }

    /// **A wrong length, a wrong letter and padding inside are refused.**
    #[test]
    fn a_broken_text_is_refused() {
        for text in [
            "", "QUJ", "QUJDQ", "Q===", "QU=D", "QUJ\n", "QU-_", "QQ==QUJD",
        ] {
            assert_eq!(
                decode(text.as_bytes()),
                Err(PictureError::Base64),
                "{text:?}"
            );
        }
    }

    /// **Only a `data:` URL of an image in base64 is read.** A web address or a file's name is
    /// refused: nothing is fetched.
    #[test]
    fn only_a_data_url_is_read() {
        assert_eq!(
            Text::of(b"data:image/png;base64,QUJD")
                .map(|t| t.file())
                .as_deref(),
            Ok(&b"ABC"[..])
        );
        for url in [
            "https://a.b/c.png",
            "file:///etc/passwd",
            "QUJD",
            "data:text/plain;base64,QUJD",
            "data:image/png,QUJD",
            "data:image/png;base64",
        ] {
            assert_eq!(
                Text::of(url.as_bytes()),
                Err(PictureError::NotData),
                "{url}"
            );
        }
    }

    /// **A text that would decode to more than the longest file is refused by its length**, before
    /// its letters are checked.
    #[test]
    fn a_long_text_is_refused_by_its_length() {
        let letters = vec![b'!'; (MAX_FILE / 3 + 1) * 4];
        assert_eq!(decode(&letters), Err(PictureError::LongFile));
    }
}
