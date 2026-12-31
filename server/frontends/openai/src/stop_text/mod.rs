//! **A response's stop strings, matched on its text as vLLM 0.34.0 matches them**
//! (`check_stop_strings` in its incremental detokenizer): after each token's text, the stop string
//! whose match ends earliest in the text wins, the smaller stop-list index on an equal end, and the
//! text is cut before it (or after it, keeping it, with `include_stop_str_in_output`). While
//! streaming, the last `max(len(stop)) - 1` characters are held back when the stop strings are left
//! out, as they may start one; everything is released once the response finishes. Matching is on
//! bytes: over UTF-8 text a match of UTF-8 strings starts and ends on character boundaries, so it
//! is the same match as vLLM's on Python strings. Plain Rust under the `frontend-io` trust
//! assumption, outside the claim (a transform of the claimed tokens' text,
//! `docs/guarantee/60-scope.md`): held to vLLM's answers by `tests/stop_text.rs`, to a naive
//! reference by the property test below.
//!
//! What it keeps to, given that each piece begins on a character boundary (the render emits whole
//! characters) and nothing is pushed after a finished release: the response's text is everything
//! pushed while no stop string occurs in it; at the first match it is cut there; every release
//! appends the next bytes of that text, a finished release appends the rest, and the bytes released
//! before a match never reach past the cut, so the released bytes are always a prefix of the final
//! text.
//!
//! It holds only the end of that text: the bytes not released yet, and the bytes a match still to
//! come may start in (the longest stop string's, less one). So a stream's memory does not grow with
//! its response; with no stop strings nothing is held between tokens.
use crate::byte_strings::ByteStrings;

mod render;
pub use render::StopRender;

/// Whether byte `b` begins a UTF-8 character (it is not a continuation byte `10xxxxxx`).
fn starts_char(b: u8) -> bool {
    !(0x80..0xC0).contains(&b)
}

/// **The matcher.**
#[derive(Debug)]
pub struct StopText {
    stops: ByteStrings,
    /// Each kept stop string's index in the list it was given in, which is the index a match
    /// reports.
    given: Vec<usize>,
    include: bool,
    /// The characters a release holds back while streaming: the longest stop string's, less one (0
    /// with `include`).
    hold: usize,
    /// The bytes before the text's end that a match still to come may start in: the longest stop
    /// string's, less one.
    reach: usize,
    /// The end of the response's text so far (cut at a match): at least its unreleased bytes and
    /// its last `reach`.
    text: Vec<u8>,
    /// How many bytes of `text` were released.
    sent: usize,
    /// A stop string matched: nothing more is taken.
    done: bool,
}

impl StopText {
    /// **The matcher of stop strings `stops`**: a string that is empty or does not begin a
    /// character is left out (no piece of text could start a match of it); `include`: a matched
    /// string stays in the text.
    pub fn of_stops(stops: &ByteStrings, include: bool) -> Self {
        let mut kept: ByteStrings = ByteStrings::new();
        let (mut given, mut hold, mut reach) = (Vec::new(), 0, 0);
        for (k, s) in stops.iter().enumerate() {
            let Some(&first) = s.first() else { continue };
            if !starts_char(first) {
                continue;
            }
            let chars = s.iter().filter(|&&b| starts_char(b)).count();
            if !include {
                hold = hold.max(chars - 1);
            }
            reach = reach.max(s.len() - 1);
            given.push(k);
            kept.push_string(s);
        }
        StopText {
            stops: kept,
            given,
            include,
            hold,
            reach,
            text: Vec::new(),
            sent: 0,
            done: false,
        }
    }

    /// How many stop strings it matches.
    pub fn len(&self) -> usize {
        self.stops.count()
    }

    /// Whether it matches no stop string.
    pub fn is_empty(&self) -> bool {
        self.stops.count() == 0
    }

    /// **A whole response at once**: the pieces `pieces` rendered as the server renders them (one
    /// step per piece, all released at a match or at the last piece). The bytes sent, how many
    /// pieces were taken (the sent tokens), and the index of the stop string that matched, if one
    /// did.
    pub fn run(
        stops: &ByteStrings,
        include: bool,
        pieces: &ByteStrings,
    ) -> (Vec<u8>, usize, Option<usize>) {
        let n = pieces.count();
        let mut st = StopRender::new(stops, include);
        let mut out = Vec::new();
        let mut hit = None;
        let mut taken = 0;
        for (j, piece) in pieces.iter().enumerate() {
            if st.is_ended() {
                break;
            }
            hit = st.step(piece, j + 1 == n, &mut out);
            taken = j + 1;
        }
        (out, taken, hit)
    }

    /// **The first match among the stop strings in `text` that ends after byte `old_len`** (the
    /// text before it holds none): the one that ends earliest, the smaller index on an equal end;
    /// its index, its start and its end.
    fn earliest_from(
        text: &[u8],
        stops: &ByteStrings,
        old_len: usize,
    ) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (k, s) in stops.iter().enumerate() {
            if s.is_empty() || s.len() > text.len() {
                continue;
            }
            // Only an occurrence ending past `old_len` is new.
            let from = (old_len + 1).saturating_sub(s.len());
            let found = text
                .get(from..)
                .and_then(|t| t.windows(s.len()).position(|w| w == s))
                .map(|p| p + from);
            if let Some(at) = found {
                let end = at + s.len();
                if best.is_none_or(|(_, _, be)| end < be) {
                    best = Some((k, at, end));
                }
            }
        }
        best
    }

    /// **The first stop in `text`**: where the earliest-ending match ends and its stop string's
    /// index (the smaller index on an equal end); `None` when no stop string occurs.
    pub fn first_stop_exec(text: &[u8], stops: &ByteStrings) -> Option<(usize, usize)> {
        Self::earliest_from(text, stops, 0).map(|(k, _, end)| (end, k))
    }

    /// **Takes the next piece of the response's text**: the index, in the list it was given, of the
    /// stop string it completed, if one did (the text is then cut at the match, and nothing more is
    /// taken).
    pub fn push(&mut self, piece: &[u8]) -> Option<usize> {
        if self.done {
            return None;
        }
        let old_len = self.text.len();
        self.text.extend_from_slice(piece);
        if piece.is_empty() {
            return None;
        }
        let (k, at, end) = Self::earliest_from(&self.text, &self.stops, old_len)?;
        self.text.truncate(if self.include { end } else { at });
        self.done = true;
        self.given.get(k).copied()
    }

    /// Where a release stops: the text's end once `finished`; else before the last `hold`
    /// characters of the unsent text (or at the sent bytes, when fewer are unsent).
    fn hold_limit(&self, finished: bool) -> usize {
        let mut limit = self.text.len();
        if !finished {
            let mut held = 0;
            while held < self.hold && limit > self.sent {
                limit -= 1;
                if self.text.get(limit).is_some_and(|&b| starts_char(b)) {
                    held += 1;
                }
            }
        }
        limit
    }

    /// **Appends to `out` the text ready to send**: all of it once `finished`, else all but the
    /// held-back characters.
    pub fn release(&mut self, finished: bool, out: &mut Vec<u8>) {
        let limit = self.hold_limit(finished);
        if let Some(ready) = self.text.get(self.sent..limit) {
            out.extend_from_slice(ready);
            self.sent = limit;
        }
        self.forget();
    }

    /// Drops the released bytes that no match still to come can start in, once they are at least
    /// half of what is held: moving the rest down then costs no more than the bytes dropped, and at
    /// most twice the needed bytes are held.
    fn forget(&mut self) {
        let old = self.sent.min(self.text.len().saturating_sub(self.reach));
        if old > 0 && old >= self.text.len() - old {
            self.text.drain(..old);
            self.sent -= old;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(rs: &[&str]) -> ByteStrings {
        rs.iter().map(|s| s.as_bytes()).collect()
    }

    /// The earliest end wins, the smaller index on an equal end; the text is cut before the match
    /// (after it with `include`); a match spanning two pieces is found.
    #[test]
    fn the_earliest_ending_match_wins_and_cuts_the_text() {
        let stops = strings(&["cd", "bcd", "x"]);
        assert_eq!(StopText::first_stop_exec(b"abcde", &stops), Some((4, 0)));
        assert_eq!(StopText::first_stop_exec(b"ab", &stops), None);
        assert_eq!(
            StopText::first_stop_exec(b"ab", &strings(&["", "b"])),
            Some((2, 1)),
            "an empty string never matches"
        );
        let mut m = StopText::of_stops(&stops, false);
        assert_eq!(m.push(b"ab"), None);
        assert_eq!(m.push(b"cdef"), Some(0), "both end at 4: the smaller index");
        let mut out = Vec::new();
        m.release(true, &mut out);
        assert_eq!(out, b"ab");
        let mut m = StopText::of_stops(&strings(&["yz"]), true);
        assert_eq!(m.push(b"xy"), None);
        assert_eq!(m.push(b"z!"), Some(0));
        let mut out = Vec::new();
        m.release(true, &mut out);
        assert_eq!(out, b"xyz");
    }

    /// A streaming release holds back the characters that may start a stop string (counted in
    /// characters, not bytes), never more than the unsent text, and a finished release sends the
    /// rest; nothing is pushed after a match.
    #[test]
    fn releases_hold_back_a_possible_stop_start() {
        let mut m = StopText::of_stops(&strings(&["éé!"]), false);
        let mut out = Vec::new();
        assert_eq!(m.push("aé".as_bytes()), None);
        m.release(false, &mut out);
        assert_eq!(out, b"", "two characters held back");
        assert_eq!(m.push(b"bc"), None);
        m.release(false, &mut out);
        assert_eq!(out, "aé".as_bytes(), "the last two characters are held");
        m.release(true, &mut out);
        assert_eq!(out, "aébc".as_bytes());
        assert_eq!(m.push(b"!"), None);
        let mut m = StopText::of_stops(&strings(&["ok"]), false);
        assert_eq!(m.push(b"ok"), Some(0));
        assert_eq!(m.push(b"ok"), None, "nothing is taken after a match");
    }

    /// A stop string that is empty or starts inside a character is left out.
    #[test]
    fn unusable_stop_strings_are_left_out() {
        let stops: ByteStrings = [&b""[..], &[0x80, b'a'], b"z"].into_iter().collect();
        let mut m = StopText::of_stops(&stops, false);
        assert_eq!(m.len(), 1);
        assert_eq!(
            m.push(b"xyz"),
            Some(2),
            "the index in the given list, not among the kept ones"
        );
    }

    /// **What is held does not grow with the response**: over 100,000 tokens of 6 bytes, nothing
    /// between tokens with no stop strings; with a longest stop string of 40 bytes, at most twice
    /// its reach and a token. The text sent is still whole, and a stop string that starts in one
    /// token and ends in a later one is still found.
    #[test]
    fn a_long_response_is_held_in_constant_memory() {
        for (stops, bound) in [
            (ByteStrings::new(), 0),
            (
                strings(&["zz", &format!("a{}", "b".repeat(39))]),
                2 * 39 + 6,
            ),
        ] {
            let (mut m, mut out) = (StopText::of_stops(&stops, false), Vec::new());
            for _ in 0..100_000 {
                assert_eq!(m.push(b"hello "), None);
                m.release(false, &mut out);
                assert!(
                    m.text.len() <= bound,
                    "{} bytes held, at most {bound}",
                    m.text.len()
                );
            }
            assert!(
                m.text.capacity() <= 4 * bound + 64,
                "{} bytes allocated",
                m.text.capacity()
            );
            if m.is_empty() {
                assert_eq!(m.push(b"a"), None);
            } else {
                assert_eq!(m.push(format!("a{}", "b".repeat(20)).as_bytes()), None);
                m.release(false, &mut out);
                assert_eq!(m.push("b".repeat(20).as_bytes()), Some(1));
                assert_eq!(m.push(b"a"), None);
            }
            m.release(true, &mut out);
            let end = if m.is_empty() { "a" } else { "" };
            assert!(
                out == format!("{}{end}", "hello ".repeat(100_000)).as_bytes(),
                "{} bytes sent",
                out.len()
            );
        }
    }

    /// `run` renders a whole response as the server does: the sent tokens stop at the matching
    /// token.
    #[test]
    fn run_stops_at_the_matching_token() {
        let pieces = strings(&["he", "llo", " wor", "ld"]);
        assert_eq!(
            StopText::run(&strings(&["o w"]), false, &pieces),
            (b"hell".to_vec(), 3, Some(0))
        );
        assert_eq!(
            StopText::run(&strings(&["zz"]), false, &pieces),
            (b"hello world".to_vec(), 4, None)
        );
        assert_eq!(
            StopText::run(&strings(&["zz"]), false, &ByteStrings::new()),
            (Vec::new(), 0, None)
        );
    }

    /// A small xorshift generator: deterministic, no dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n) as usize
        }
    }

    /// The rule on a whole text, written the plain way: the stop string whose first occurrence ends
    /// earliest wins, the smaller index on an equal end; the text is cut before it (after it with
    /// `include`).
    fn naive(text: &[u8], stops: &[Vec<u8>], include: bool) -> (Vec<u8>, Option<usize>) {
        let mut best: Option<(usize, usize, usize)> = None; // (end, index, start)
        for (k, s) in stops.iter().enumerate() {
            if s.is_empty() || s.len() > text.len() {
                continue;
            }
            if let Some(at) = text.windows(s.len()).position(|w| w == s.as_slice()) {
                let end = at + s.len();
                if best.is_none_or(|(be, bk, _)| end < be || (end == be && k < bk)) {
                    best = Some((end, k, at));
                }
            }
        }
        match best {
            Some((end, k, at)) => (text[..if include { end } else { at }].to_vec(), Some(k)),
            None => (text.to_vec(), None),
        }
    }

    /// **Property: the streamed render equals the plain rule** on random ASCII texts over a small
    /// alphabet (so stop strings occur often), random stop lists and random splits into pieces,
    /// with and without `include`.
    #[test]
    fn the_streamed_render_equals_the_plain_rule() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..2000 {
            let text: Vec<u8> = (0..rng.next(24)).map(|_| b"abc"[rng.next(3)]).collect();
            let stops: Vec<Vec<u8>> = (0..1 + rng.next(3))
                .map(|_| (0..1 + rng.next(3)).map(|_| b"abc"[rng.next(3)]).collect())
                .collect();
            let include = rng.next(2) == 1;
            let mut pieces: ByteStrings = ByteStrings::new();
            let mut i = 0;
            while i < text.len() {
                let n = 1 + rng.next(4).min(text.len() - i - 1);
                pieces.push_string(&text[i..i + n]);
                i += n;
            }
            let stop_strings: ByteStrings = stops.iter().map(|s| s.as_slice()).collect();
            let (got, _, hit) = StopText::run(&stop_strings, include, &pieces);
            let (want, want_hit) = naive(&text, &stops, include);
            assert_eq!(
                (got, hit),
                (want, want_hit),
                "text {text:?} stops {stops:?} include {include}"
            );
        }
    }
}
