//! **A response's stop-string render, one token at a time** ([`StopRender`]): it pushes each
//! token's text into the matcher and releases what is ready, or everything once a stop string
//! matched or the text ended. [`StopText::run`] drives it over a whole response, and the tests
//! beside that function compare the result with a plain implementation of the rule.
use super::StopText;
use crate::byte_strings::ByteStrings;

/// **The render of one response's stop strings.**
#[derive(Debug)]
pub struct StopRender {
    m: StopText,
    /// Whether a stop string matched or the last piece was given. The caller then gives it nothing
    /// more.
    end: bool,
}

impl StopRender {
    /// **A render for the stop strings `stops`** (one that is empty or does not begin a character
    /// is left out, as [`StopText::of_stops`] does). `include`: a matched string stays in the text.
    pub fn new(stops: &ByteStrings, include: bool) -> Self {
        StopRender {
            m: StopText::of_stops(stops, include),
            end: false,
        }
    }

    /// **Renders the next piece of the response's text**, `last` when nothing follows it: appends
    /// the bytes to send to `out` and returns the index of the stop string that the piece
    /// completed, if any. The render ends at a match or at the last piece, and must not be called
    /// after that.
    pub fn step(&mut self, piece: &[u8], last: bool, out: &mut Vec<u8>) -> Option<usize> {
        let hit = self.m.push(piece);
        self.m.release(hit.is_some() || last, out);
        self.end = hit.is_some() || last;
        hit
    }

    /// Whether it ended: a stop string matched or the last piece was given.
    pub fn is_ended(&self) -> bool {
        self.end
    }
}
