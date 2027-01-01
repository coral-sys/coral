//! The rows of DeepSeek-V4-Flash on eight chips with 32 GB each, a rank a chip
//! ([`crate::pools::v4`]).
use super::*;
use crate::binaries::ranks::{v4_fed, v4_rows};
use crate::contracts::ranks::coded::all_products_in_codes;
use crate::contracts::ranks::v4_attention::{
    all_attend_entries, all_attend_entries_groups, all_attend_taken_entries,
    all_attend_taken_entries_groups, all_attend_window, all_attend_window_groups,
};
use crate::contracts::ranks::v4_entries::{all_entry_rows, all_entry_rows_of_128, all_index_entry_rows};
use crate::contracts::ranks::v4_rows::{
    all_copies, all_cut_gates_mul, all_embeds_of_one_table, all_norms_of_one_weight,
    all_experts_and_product, all_grouped_products, all_mix_in, all_mix_last, all_mix_out,
    all_mix_out_in, all_products_in_codes_summed, all_queries, all_raw_products,
    all_raw_products_of_own, all_rounded_rows, all_routes_biased, all_routes_named,
    all_turned_back,
};
use crate::contracts::ranks::v4_search::all_choices_of_entries;
use crate::contracts::ranks::v4_stores::{all_raw_rows, all_raw_rows_of_two, all_window_rows};
use crate::contracts::ranks::{all_feeds_once, all_heads_once, all_picked_heads_once, all_products};
use coral_plan_schema::binary::Binary;
use crate::pools::v4::{ENTRY_PAGES, REQUESTS, WINDOW_PAGES};

/// The row of a kernel that has the programs of `list`, by their names. A row stands where the
/// contract's text has it, and another model's rows may come to stand before it.
pub(crate) const fn row_of(launches: &[&[&Binary]], list: &[&Binary]) -> usize {
    let name = list[0].entry.as_bytes();
    let mut row = 0;
    loop {
        assert!(
            row < launches.len(),
            "no row of the kernel has these programs"
        );
        let other = launches[row][0].entry.as_bytes();
        let mut at = 0;
        while at < name.len() && at < other.len() && name[at] == other[at] {
            at += 1;
        }
        if at == name.len() && at == other.len() {
            return row;
        }
        row += 1;
    }
}

/// V4's rows of the kernels that serve other models too.
pub(crate) const PRODUCTS_4096_64: usize =
    row_of(all_products::LAUNCHES, v4_rows::PRODUCTS_4096_64);
/// The feed out of the picks that chip 0 has.
pub(crate) const FEEDS: usize = row_of(all_feeds_once::LAUNCHES, v4_fed::FEEDS_129280);
/// The head where each row gives a token.
pub(crate) const HEADS: usize = row_of(all_heads_once::LAUNCHES, v4_rows::HEADS_ONCE_129280);
/// The head over the rows that a table names.
pub(crate) const PICKED_HEADS: usize = row_of(
    all_picked_heads_once::LAUNCHES,
    v4_rows::PICKED_HEADS_ONCE_129280,
);

/// Variant `row` of a kernel that has the step's rows alone.
macro_rules! of_rows {
    ($kernel:ident, $row:expr) => {
        offered!(table_digest_of, RowSizes::Any, |n| {
            let (live, rows) = n.live("ROWS")?;
            $kernel::variant($row, live, rows)
        })
    };
}

/// Variant `row` of a kernel over one store, whose pages are `$pages` at the most, in steps of
/// `$at`.
macro_rules! of_a_store {
    ($kernel:ident, $row:literal, $pages:expr, $at:expr) => {
        offered!(table_digest_of, $at, |n| {
            let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
            let (pages, slots) = (n.param("pages")?, n.param("slots")?);
            $kernel::variant($row, live, rows, requests, reqs, pages, $pages, slots)
        })
    };
}

/// Variant `row` of a kernel over two stores: the window's, or that of the raw rows, whose pages a
/// plan counts first, and that of the entries. Both hold the same requests.
macro_rules! of_two_stores {
    ($kernel:ident, $row:literal, $at:expr) => {
        offered!(table_digest_of, $at, |n| {
            let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
            let (first, second) = (n.param("pages")?, n.param("pages_2")?);
            let slots = n.param("slots")?;
            $kernel::variant(
                $row,
                live,
                rows,
                requests,
                reqs,
                first,
                WINDOW_PAGES,
                second,
                ENTRY_PAGES,
                slots,
            )
        })
    };
}

/// The rows, in the order of the model: the word, the four copies and their mixing, an attention's
/// products, its stores, the search, the three attentions, their way back, the experts, the head.
pub(super) const ROWS: &[OfferedRow] = &[
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_feeds_once::variant(FEEDS, live, rows, n.param("prev")?, REQUESTS)
    }),
    of_rows!(all_embeds_of_one_table, 0),
    of_rows!(all_copies, 0),
    of_rows!(all_mix_in, 0),
    of_rows!(all_mix_out_in, 0),
    of_rows!(all_rounded_rows, 0),
    of_rows!(all_rounded_rows, 1),
    of_rows!(all_rounded_rows, 2),
    of_rows!(all_products_in_codes, 0),
    of_rows!(all_products_in_codes, 1),
    of_rows!(all_products_in_codes, 2),
    of_rows!(all_products_in_codes, 3),
    of_rows!(all_products_in_codes, 4),
    of_rows!(all_norms_of_one_weight, 0),
    of_rows!(all_norms_of_one_weight, 1),
    of_rows!(all_norms_of_one_weight, 2),
    of_rows!(all_queries, 0),
    of_rows!(all_raw_products, 0),
    of_rows!(all_raw_products_of_own, 0),
    of_rows!(all_raw_products_of_own, 1),
    of_rows!(all_raw_products_of_own, 2),
    of_rows!(all_products, PRODUCTS_4096_64),
    of_a_store!(all_window_rows, 0, WINDOW_PAGES, RowSizes::Any),
    of_a_store!(all_raw_rows_of_two, 0, WINDOW_PAGES, RowSizes::Any),
    of_a_store!(all_raw_rows, 0, WINDOW_PAGES, RowSizes::Any),
    of_two_stores!(all_entry_rows, 0, RowSizes::Any),
    of_two_stores!(all_entry_rows_of_128, 0, RowSizes::Any),
    of_two_stores!(all_index_entry_rows, 0, RowSizes::Any),
    of_a_store!(all_choices_of_entries, 0, ENTRY_PAGES, RowSizes::Any),
    of_a_store!(all_attend_window, 0, WINDOW_PAGES, RowSizes::OneRowEach),
    of_a_store!(
        all_attend_window_groups,
        0,
        WINDOW_PAGES,
        RowSizes::SeveralRows
    ),
    of_two_stores!(all_attend_entries, 0, RowSizes::OneRowEach),
    of_two_stores!(all_attend_entries_groups, 0, RowSizes::SeveralRows),
    of_two_stores!(all_attend_taken_entries, 0, RowSizes::OneRowEach),
    of_two_stores!(all_attend_taken_entries_groups, 0, RowSizes::SeveralRows),
    of_rows!(all_turned_back, 0),
    of_rows!(all_grouped_products, 0),
    of_rows!(all_products_in_codes_summed, 0),
    of_rows!(all_routes_named, 0),
    of_rows!(all_routes_biased, 0),
    of_rows!(all_cut_gates_mul, 0),
    of_rows!(all_experts_and_product, 0),
    of_rows!(all_mix_out, 0),
    of_rows!(all_mix_last, 0),
    offered!(table_digest_of, RowSizes::OneRowEach, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_heads_once::variant(HEADS, live, rows)
    }),
    offered!(table_digest_of, RowSizes::SeveralRows, |n| {
        let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
        all_picked_heads_once::variant(PICKED_HEADS, picked, picks, live, rows)
    }),
];

/// **The kernels of DeepSeek-V4-Flash on eight ranks, a chip each**, at the steps `sizes`, which
/// are its application's: the programs are for steps of 32 requests with 32 rows and with 1,024. A
/// row that gives no entry is left out here, and [`faults_ranks_v4`] names it.
#[must_use]
pub fn catalog_ranks_v4(sizes: &[BatchBucketWire]) -> KernelCatalogWire {
    let mut all = offer::ranks::catalog(&[ROWS], sizes);
    for e in &mut all.entries {
        e.covers.target = TARGET_V6E.into();
    }
    all
}

/// Why a row of [`catalog_ranks_v4`] gives no entry at `sizes`.
#[must_use]
pub fn faults_ranks_v4(sizes: &[BatchBucketWire]) -> Vec<String> {
    offer::ranks::faults(&[ROWS], sizes)
}
