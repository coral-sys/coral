//! Where DeepSeek-V4-Flash's contracts over pages end: the most rows of a step, and the most pages
//! whose rows have a number of 32 bits. A contract beyond a bound asks what holds for nobody, so no
//! plan takes it. Each bound has the last size that is taken beside the first that is not.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;
#[path = "hand/words.rs"]
mod words;

use coral_kernel_h100::contracts::paged::drafter::{block_attention, kept_row_alone, query_and_block};
use coral_kernel_h100::contracts::paged::entry_rows::{entry_row, keep_raw_rows, split_entry_row};
use coral_kernel_h100::contracts::paged::kept_rows::query_and_kept_row;
use coral_kernel_h100::contracts::paged::window_attention::{entries_attention, window_attention};
use coral_kernel_h100::pools::MOST_STEP_ROWS;
use coral_plan_schema::ids::ParamIxWire;
use given::given;
use hand::*;

/// Whether a plan can take a contract at so many rows, over so many pages of its first and of its
/// second store. A number that no argument of the launches holds gives no contract at all.
type Taken = fn(usize, [usize; 2]) -> bool;

/// [`Taken`] of row `$nth` of a contract over one store.
macro_rules! over_pages {
    ($contract:ident, $nth:literal) => {{
        let taken: Taken = |rows, pages| {
            let [a, b, c] = [1, 2, 3].map(ParamIxWire);
            given!($contract, $nth, rows, a, 32, b, pages[0], c)
                .is_ok_and(|of| words::never(&of) == 0)
        };
        (concat!(stringify!($contract), " ", $nth), taken)
    }};
}

/// The same over two stores.
macro_rules! over_two_stores {
    ($contract:ident, $nth:literal) => {{
        let taken: Taken = |rows, pages| {
            let [a, b, c, d] = [1, 2, 3, 4].map(ParamIxWire);
            let of = given!($contract, $nth, rows, a, 32, b, pages[0], c, pages[1], d);
            of.is_ok_and(|of| words::never(&of) == 0)
        };
        (concat!(stringify!($contract), " ", $nth), taken)
    }};
}

#[test]
fn a_step_of_too_many_rows_is_taken_into_no_plan() {
    // FlashMLA's planner has room for so many. The others have no limit near, and are asked for the
    // most that any step has.
    let planned = [
        over_pages!(window_attention, 0),
        over_pages!(block_attention, 0),
        over_two_stores!(entries_attention, 1),
    ];
    // Over all entries of 4 a row's list has 131,072 places, so at 4,096 rows it would be 2 GiB,
    // which no signed offset of 32 bits reaches. A text with an index reads 512 chosen ones by
    // another contract.
    let listed = [over_two_stores!(entries_attention, 0)];
    let others = [
        over_pages!(query_and_kept_row, 0),
        over_pages!(keep_raw_rows, 0),
        over_pages!(keep_raw_rows, 1),
        over_pages!(kept_row_alone, 0),
        over_pages!(query_and_block, 0),
        over_two_stores!(entry_row, 0),
        over_two_stores!(split_entry_row, 0),
    ];
    let of = |most: usize| move |(name, taken): (&'static str, Taken)| (name, taken, most);
    for (name, taken, most) in planned
        .map(of(4096))
        .into_iter()
        .chain(listed.map(of(4095)))
        .chain(others.map(of(MOST_STEP_ROWS)))
    {
        assert_eq!(
            [most, most + 1].map(|rows| taken(rows, [9, 9])),
            [true, false],
            "{name}"
        );
    }
}

/// A list names a kept row by its page times the rows of a page, and its place there, in a word of
/// 32 bits.
#[test]
fn pages_whose_rows_have_no_number_are_taken_into_no_plan() {
    const MOST: usize = (1 << 31) / 128;
    // The rows of a page of the second store: 32 entries for blocks of 4, one for blocks of 128.
    let all = [
        (over_pages!(window_attention, 0), None),
        (over_two_stores!(entries_attention, 0), Some(32)),
        (over_two_stores!(entries_attention, 1), Some(1)),
    ];
    for ((name, taken), second) in all {
        assert_eq!(
            [49_152, MOST, MOST + 1].map(|pages| taken(8, [pages, 9])),
            [true, true, false],
            "{name}"
        );
        if let Some(entries) = second {
            // The launch is given the number of pages too, as a whole number of 32 bits with a
            // sign.
            let most = ((1 << 31) / entries).min(i32::MAX as usize);
            assert_eq!(
                [most, most + 1].map(|pages| taken(8, [9, pages])),
                [true, false],
                "{name}, its entries"
            );
        }
    }
}
