//! **Byte strings kept flat** ([`ByteStrings`]): however many strings there are, they share two
//! buffers, so a request with many short ones costs little beyond its own bytes.

/// **A list of byte strings**, kept in their order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ByteStrings {
    bytes: Vec<u8>,
    /// Where each string ends in `bytes`. Each starts where the previous one ends.
    ends: Vec<usize>,
}

impl ByteStrings {
    /// No strings.
    pub fn new() -> Self {
        ByteStrings::default()
    }

    /// Appends `string` as a new last string.
    pub fn push_string(&mut self, string: &[u8]) {
        self.bytes.extend_from_slice(string);
        self.ends.push(self.bytes.len());
    }

    /// The length of all strings together, in bytes.
    pub fn total(&self) -> usize {
        self.bytes.len()
    }

    /// How many strings there are.
    pub fn count(&self) -> usize {
        self.ends.len()
    }

    /// The strings, in order.
    pub fn iter(&self) -> impl Iterator<Item = &[u8]> + '_ {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        starts
            .zip(&self.ends)
            .map(|(start, &end)| self.bytes.get(start..end).unwrap_or_default())
    }
}

impl<R: AsRef<[u8]>> FromIterator<R> for ByteStrings {
    fn from_iter<I: IntoIterator<Item = R>>(strings: I) -> Self {
        let mut all = ByteStrings::new();
        for string in strings {
            all.push_string(string.as_ref());
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The strings come back as they went in, empty ones too, and where one ends counts for
    /// equality.
    #[test]
    fn strings_come_back_as_they_went_in() {
        let given: [&[u8]; 5] = [b"", b"ab", b"", b"c", b""];
        let strings: ByteStrings = given.iter().collect();
        assert!(strings.iter().eq(given));
        assert_eq!(strings.count(), 5);
        assert_eq!(
            (
                ByteStrings::new().count(),
                ByteStrings::new().iter().count()
            ),
            (0, 0)
        );
        assert_ne!(
            [b"ab", b"cd"].iter().collect::<ByteStrings>(),
            [&b"abc"[..], b"d"].iter().collect()
        );
    }
}
