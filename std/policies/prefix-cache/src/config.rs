//! The sizes that a tree is built with. A size that no tree can have is refused here, by name, so
//! no tree is built with another size than the one asked for.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_strictly_positive;
use vstd::prelude::*;

verus! {

/// The sizes of a tree, checked.
pub struct RadixConfig {
    /// The bytes of a page.
    page: usize,
    /// The bytes of a row.
    width: usize,
}

/// Which size a tree cannot be built with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadSize {
    /// A page of no rows.
    EmptyPage,
    /// A row of no bytes.
    RowBytes,
    /// The bytes of a page do not fit a `usize`.
    PageBytesOverflow,
}

impl RadixConfig {
    #[verifier::type_invariant]
    spec fn sized(&self) -> bool {
        self.page > 0 && self.width > 0
    }

    /// `page_rows`: the rows of one page. A graph with a recurrent state uses the spacing of its
    /// snapshots. `row_bytes`: the bytes of one input row (4 for a token). An input of another
    /// width is refused.
    pub fn try_new(page_rows: usize, row_bytes: usize) -> (r: Result<Self, BadSize>) {
        if page_rows == 0 {
            return Err(BadSize::EmptyPage);
        }
        if row_bytes == 0 {
            return Err(BadSize::RowBytes);
        }
        let Some(page) = row_bytes.checked_mul(page_rows) else {
            return Err(BadSize::PageBytesOverflow);
        };
        proof {
            lemma_mul_strictly_positive(row_bytes as int, page_rows as int);
        }
        Ok(RadixConfig { page, width: row_bytes })
    }

    /// The sizes for rows of one token, 4 bytes each, on pages of `cells` rows. `None` if a page
    /// would have no rows, or if its size in bytes does not fit a `usize` on this host.
    #[allow(clippy::cast_possible_truncation, reason = "the number was compared with the most that a usize holds")]
    #[allow(clippy::manual_ok_err, reason = "Verus reads a plain match")]
    pub fn of_tokens(cells: u64) -> Option<Self> {
        if cells > usize::MAX as u64 {
            return None;
        }
        match RadixConfig::try_new(cells as usize, 4) {
            Ok(x) => Some(x),
            Err(_) => None,
        }
    }

    /// The bytes of a page and the bytes of a row.
    pub fn sizes(self) -> (r: (usize, usize))
        ensures
            r.0 > 0,
            r.1 > 0,
    {
        proof {
            use_type_invariant(&self);
        }
        (self.page, self.width)
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{BadSize, RadixConfig};

    /// A size that no tree can have is refused by name, not replaced by 1.
    #[test]
    fn a_wrong_size_is_refused_by_name() {
        let why = |rows, bytes| RadixConfig::try_new(rows, bytes).err();
        assert_eq!(why(0, 4), Some(BadSize::EmptyPage));
        assert_eq!(why(16, 0), Some(BadSize::RowBytes));
        assert_eq!(why(usize::MAX / 4 + 1, 4), Some(BadSize::PageBytesOverflow));
        assert_eq!(why(usize::MAX / 4, 4), None);
    }

    /// The sizes that come out are the ones that went in.
    #[test]
    fn the_sizes_are_kept() {
        assert_eq!(
            RadixConfig::try_new(16, 4).map(RadixConfig::sizes),
            Ok((64, 4))
        );
        assert_eq!(
            RadixConfig::of_tokens(16).map(RadixConfig::sizes),
            Some((64, 4))
        );
        assert_eq!(RadixConfig::of_tokens(0).map(RadixConfig::sizes), None);
        assert_eq!(
            RadixConfig::of_tokens(u64::MAX).map(RadixConfig::sizes),
            None
        );
    }
}
