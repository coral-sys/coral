//! What `beside.rs` works out without a card: where its launches start, and what an overlapping
//! readback brought. It needs no event times, so its tests are in every test build.
use super::common::WIDTH;

/// Bytes of a row.
pub const ROW: usize = WIDTH as usize * 2;
/// The rows of the table.
pub const TABLE: usize = 16_384;
/// The rows of one launch.
pub const ROWS: usize = 4096;
/// The bytes that one launch writes.
pub const REGION: usize = ROWS * ROW;
/// How many first rows a launch may start at, evenly spaced over the table.
pub const STARTS: usize = 64;

/// The byte offset in the table of the first row of a launch that starts at place `i`.
pub fn at(i: usize) -> usize {
    i * ((TABLE - ROWS) / STARTS) * ROW
}

/// What a readback of a region that the running step writes brought.
#[derive(Debug, PartialEq, Eq)]
pub enum Overlap {
    /// What the step's last launch wrote, whole.
    Last,
    /// What an earlier launch wrote, whole.
    Earlier,
    /// Of no one launch whole.
    Mixture,
}

/// Which of `writes` the bytes `got` are. `writes` holds what stood in the region before, then what
/// each launch into it writes there, in their order.
pub fn overlap(got: &[u8], writes: &[&[u8]]) -> Overlap {
    match writes.iter().rposition(|w| *w == got) {
        Some(i) if i + 1 == writes.len() => Overlap::Last,
        Some(_) => Overlap::Earlier,
        None => Overlap::Mixture,
    }
}

#[cfg(test)]
mod tests {
    use super::super::common::norm_words;
    use super::*;

    /// The control's judge: the last launch's bytes, an earlier one's, and a mixture; two launches
    /// of one start are one.
    #[test]
    fn the_overlap_is_named() {
        let (a, b, c): (&[u8], &[u8], &[u8]) = (&[1; 8], &[2; 8], &[3; 8]);
        assert_eq!(overlap(c, &[a, b, c]), Overlap::Last);
        assert_eq!(overlap(a, &[a, b, c]), Overlap::Earlier);
        assert_eq!(overlap(b, &[a, b, c, b]), Overlap::Last);
        assert_eq!(
            overlap(&[2, 2, 2, 2, 3, 3, 3, 3], &[a, b, c]),
            Overlap::Mixture
        );
    }

    /// Both vendors' norms resolve to seven words on made-up addresses, and every start lies in the
    /// table.
    #[test]
    fn the_norm_resolves_on_either_vendor() {
        for cuda in [false, true] {
            let (slots, grid) = norm_words(cuda, ROWS as u64, [1 << 32, 2 << 32, 3 << 32]).unwrap();
            assert_eq!((slots.len(), grid[0] as usize), (7, ROWS), "cuda {cuda}");
        }
        assert!(at(STARTS - 1) + REGION <= TABLE * ROW);
    }
}
