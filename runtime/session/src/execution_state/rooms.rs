//! **What a store needs whose old pages leave a request**: a request keeps the pages of the last
//! steps that are read, wherever it stands. The count is made only here, and verified startup asks
//! it of each such store. How many requests run beside each other is no question of verified
//! startup: whoever gives out the request slots lets the others wait.
//!
//! The count rests on a fact about numbers, `coral_math::index::lemma_window_blocks`: after
//! `context` steps some number of the oldest pages may leave, none of which a later step reads (the
//! engine's own rule for a batched request, `may_leave`: `first * cells + back <= context`), and
//! what is left, with the page of a new step, is no more than `max_listed_pages`.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::given;
use coral_runtime_execution::session::control::{count_allocatable_units, StoreShape};
#[cfg(verus_keep_ghost)]
use coral_math::index::blocks_of;
use vstd::prelude::*;

verus! {

/// **The pages of `cells` steps that one request lists at most where a step reads the last `back`
/// steps and a record adds one**, wherever it stands: a page more than those steps fill.
// verus-lint: allow(no-new-open-spec): the number that the promise names
pub open spec fn max_listed_pages(back: nat, cells: nat) -> nat {
    blocks_of(back, cells) + 1
}

/// `x` over `cells`, rounded up.
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proof reads")]
fn blocks(x: u64, cells: u64) -> (r: u64)
    requires
        cells >= 1 && x <= 0x2_0000_0000,
    ensures
        r == blocks_of(x as nat, cells as nat) && r <= 0x2_0000_0001,
{
    proof {
        vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(x as int, 1, cells as int);
        vstd::arithmetic::div_mod::lemma_div_basics(x as int);
    }
    if x % cells == 0 {
        x / cells
    } else {
        x / cells + 1
    }
}

/// **One request that adds a step at a time has its pages**, among those of the store that a
/// request can have and in its row of the block table. A page has a step at least.
// verus-lint: allow(no-new-open-spec): three comparisons, part of the promise
pub open spec fn one_fits(x: StoreShape, back: int) -> bool {
    x.cells > 0 && max_listed_pages(back as nat, x.cells as nat) <= given(
        x.units as int,
        x.reserved_pages as int,
    ) && max_listed_pages(back as nat, x.cells as nat) <= x.width
}

/// A record that adds `wide` steps to a request lists no more pages than its row of the block table
/// has entries.
// verus-lint: allow(no-new-open-spec): one comparison, which only the check speaks of
pub open spec fn row_fits(x: StoreShape, back: int, wide: int) -> bool {
    max_listed_pages((back + wide - 1) as nat, x.cells as nat) <= x.width
}

/// What a store lacks that keeps the last steps of a request alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unfit {
    /// Room for one request.
    One,
    /// Entries in a row of its block table for a record of several steps.
    Row,
}

/// `one_fits` and `row_fits`, decided. `wide`: the steps that a record adds to a request.
pub fn rooms_fit(x: &StoreShape, back: u32, wide: u32) -> (r: Result<(), Unfit>)
    requires
        1 <= x.cells && 1 <= wide,
    ensures
        r is Ok ==> one_fits(*x, back as int) && row_fits(*x, back as int, wide as int),
        r matches Err(e) ==> match e {
            Unfit::One => !one_fits(*x, back as int),
            Unfit::Row => !row_fits(*x, back as int, wide as int),
        },
{
    let one = blocks(back as u64, x.cells as u64);
    if one >= count_allocatable_units(x.units as u64, x.reserved_pages as u64) || one
        >= x.width as u64 {
        return Err(Unfit::One);
    }
    if blocks(back as u64 + (wide as u64 - 1), x.cells as u64) >= x.width as u64 {
        return Err(Unfit::Row);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{rooms_fit, Unfit};
    use coral_runtime_execution::session::control::StoreShape;

    /// Gemma 3's window of 1,024 steps on pages of 16: 65 pages for one request, however many rows
    /// the table has.
    #[test]
    fn a_window_has_a_page_more_than_it_fills() {
        let shape = |units, rows, width| StoreShape {
            units,
            reserved_pages: 0,
            parts: 1,
            rows,
            width,
            cells: 16,
            table: Some(1),
            pass_rows: false,
        };
        for rows in [1, 8] {
            assert_eq!(rooms_fit(&shape(65, rows, 65), 1024, 1), Ok(()));
        }
        for (units, width) in [(64, 65), (65, 64)] {
            assert_eq!(rooms_fit(&shape(units, 1, width), 1024, 1), Err(Unfit::One));
        }
        // A page that the store sets aside is no request's: with three pages one of 128 steps back
        // on pages of 64 would wait for its third for ever.
        let aside = |units, reserved_pages| StoreShape {
            units,
            reserved_pages,
            parts: 1,
            rows: 1,
            width: 3,
            cells: 64,
            table: Some(1),
            pass_rows: false,
        };
        assert_eq!(rooms_fit(&aside(3, 0), 128, 1), Ok(()));
        assert_eq!(rooms_fit(&aside(3, 1), 128, 1), Err(Unfit::One));
        assert_eq!(rooms_fit(&aside(4, 1), 128, 1), Ok(()));
        // A rule that adds four steps a record lists one page more at some places.
        assert_eq!(rooms_fit(&shape(66, 8, 65), 1024, 4), Err(Unfit::Row));
        assert_eq!(rooms_fit(&shape(66, 8, 66), 1024, 4), Ok(()));
    }
}
