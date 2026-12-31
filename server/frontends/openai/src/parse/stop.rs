//! **A request's stop strings** ([`StopStrings`]: vLLM's `stop`, on completions and chat).
//! `crate::parse::gen::stop_strings` reads them from the body, at most `MAX_STOP_STRINGS`; the
//! reply keeps them to name the one that ended it.
use crate::byte_strings::ByteStrings;

/// **A request's stop strings**, in the request's order.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct StopStrings {
    /// The strings, after JSON unescaping; none is empty.
    pub strings: ByteStrings,
}

impl StopStrings {
    /// No stop string.
    pub fn none() -> StopStrings {
        StopStrings {
            strings: ByteStrings::new(),
        }
    }

    /// The string at index `k`, if the request has one there.
    pub fn get(&self, k: usize) -> Option<&[u8]> {
        self.strings.iter().nth(k)
    }
}

impl core::fmt::Debug for StopStrings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list()
            .entries(self.strings.iter().map(String::from_utf8_lossy))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each index names its own string; an index past the list names none.
    #[test]
    fn get_names_the_string_at_an_index() {
        let s = StopStrings {
            strings: ["ab", "c"].iter().map(|s| s.as_bytes()).collect(),
        };
        assert_eq!(
            (s.get(0), s.get(1), s.get(2)),
            (Some(&b"ab"[..]), Some(&b"c"[..]), None)
        );
        assert_eq!(StopStrings::none().get(0), None);
    }
}
