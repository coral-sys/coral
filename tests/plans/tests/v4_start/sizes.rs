//! The room that the target's numbers leave on a card, counted from the sizes of the pages and of
//! the weights. In a file of its own, since programs without a test harness take in
//! [`target`](crate::target) too.
use crate::target::{LONGEST, PAGES, REQUEST_SLOTS, STORES};
use coral_server_scheduling_policy::{WindowPoolSizing, Window};
use coral_test_plans::v4_slice::{CLASSES, PAGE_ROWS};

/// The layers whose attention sees the window alone, those that choose among entries of 4 words by
/// an index, and those that see all entries of 128 words.
const ALONE: u64 = 2;
const CHOOSE: u64 = 21;
const SEE_ALL: u64 = 20;
/// The bytes of a page for a layer: its rows for the window; its entries of 4 words; those of the
/// index, a row of 128 codes and a 32-bit scale each; its entries of 128 words.
const ROWS: u64 = 128 * 584;
const ENTRIES_4: u64 = 18_688;
const INDEX: u64 = 32 * 132;
const ENTRIES_128: u64 = 592;
/// The same for the raw rows that entries are made of, values and as many gates, each a 32-bit
/// float.
const RAW_4: u64 = 128 * 2 * 4 * 1_024;
const RAW_INDEX: u64 = 128 * 2 * 4 * 256;
const RAW_128: u64 = 128 * 2 * 4 * 512;

/// The bytes on each GPU of a page of each of the [`STORES`].
const PAGE_BYTES: [u64; 3] = [
    CHOOSE * (ENTRIES_4 + INDEX) + SEE_ALL * ENTRIES_128,
    (ALONE + CHOOSE + SEE_ALL) * ROWS + SEE_ALL * RAW_128,
    CHOOSE * (RAW_4 + RAW_INDEX),
];
/// What the plans of the card may take of its memory, and the weights with both tables of angles.
const LIMIT: u64 = 83_373_326_336;
const WEIGHTS: u64 = 40_840_000_000 + 2 * LONGEST * 64 * 4;

/// **The three stores have room for many texts of the longest length, and one store of all would
/// have none for a single one**: each of its pages would have the raw rows of its words too.
#[test]
fn the_longest_text_needs_stores_behind_the_window() {
    assert_eq!(PAGE_BYTES, [492_992, 13_700_096, 27_525_120]);
    let left = LIMIT - WEIGHTS;
    assert!(
        LONGEST / PAGE_ROWS * PAGE_BYTES.iter().sum::<u64>() > left,
        "one store"
    );
    let steps = CLASSES.iter().map(|c| c.tokens).max().expect("a class") as u32;
    let load = WindowPoolSizing {
        request_slots: REQUEST_SLOTS as u32,
        places: LONGEST as u32,
        ahead: 1,
        batches: 1,
        steps,
        kept: 0,
    };
    let behind = |back: u64| u64::from(Window::sized(back as u32, PAGE_ROWS as u32, load).pages);
    // Three pages for each request slot, and one for the words of a record; for 8 steps as for 128.
    let pages = STORES.map(|s| s.steps_read.map_or(PAGES, behind));
    assert_eq!((pages, behind(8)), ([49_152, 97, 97], 97));
    let bytes = pages.iter().zip(PAGE_BYTES).map(|(n, each)| n * each);
    let all: u64 = bytes.sum();
    assert_eq!(all, 28_230_388_736);
    // What is left is for the plans' own values.
    assert!(all + 14_000_000_000 < left, "{left}");
}
