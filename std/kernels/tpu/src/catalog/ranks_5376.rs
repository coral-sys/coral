//! **The rows of Gemma 3 27B's width over eight ranks**, each with a v6e chip
//! ([`crate::contracts::ranks`]). A row names its contract and its place in the contract's list.
use super::*;
use crate::contracts::ranks::dense::{
    all_norms_plus_one, all_picked_heads_greedy_plus_one, all_picked_heads_once_plus_one,
    all_picked_heads_plus_one,
};
use crate::contracts::ranks::windowed::{
    all_embeds_fed_by_rows, all_attend_scaled, all_attend_slid, all_embeds_by_rows, all_gelu_gates,
    all_keep_slid, all_norms_of_heads, all_scales,
};
use crate::contracts::ranks::{
    all_feeds_once, all_heads_greedy, all_heads_once, all_adds, all_angles, all_heads_sampled,
    all_keep, all_products, all_products_summed, all_turn,
};
use crate::catalog::offer::{said, RowSaid};
use crate::pools::SLOTS_4_2;
use coral_plan_schema::binary::Binary;

/// Row `$row` of the contract `$contract`, which counts the live rows of a step alone.
macro_rules! by_rows {
    ($contract:ident, $row:literal, $at:ident) => {
        offered!(table_digest_of, RowSizes::$at, |n| {
            let (live, rows) = n.live("ROWS")?;
            $contract::variant($row, live, rows)
        })
    };
}

/// Row `$row` of the head `$contract` over picked rows, for a step of `$of` rows.
macro_rules! picked {
    ($contract:ident, $row:literal, $of:literal) => {
        offered!(table_digest_of, RowSizes::SeveralOf($of), |n| {
            let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
            $contract::variant($row, picked, picks, live, rows)
        })
    };
}

/// Row `$row` of the contract `$contract` over a store of `$pages` pages. A program is built for
/// one number of pages, which its list says; a plan with another number is refused here by the
/// contract's name, and by the contract itself behind that.
macro_rules! over_pages {
    ($n:ident, $contract:ident, $row:literal, $pages:expr) => {{
        let built = |b: &&Binary| b.consts.contains(&("PAGES", $pages));
        if $contract::LAUNCHES[$row].iter().all(built) {
            let ((live, rows), (requests, reqs)) = ($n.live("ROWS")?, $n.live("REQS")?);
            let (pages, slots) = ($n.param("pages")?, $n.param("slots")?);
            $contract::variant($row, live, rows, requests, reqs, pages, $pages, slots)
        } else {
            Err(concat!(
                "no program of ",
                stringify!($contract),
                " is made for a store of so many pages"
            ))
        }
    }};
}

/// The attention of a layer that sees the whole text, in a store of `WHOLE` pages.
fn attends_row<const WHOLE: usize>(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    said(&over_pages!(n, all_attend_scaled, 0, WHOLE)?)
}

/// The store into the pool that asks. The operators are the same for both kinds of layers and a
/// need has one entry alone, so this is one row: it gives [`all_keep_slid`] for a store whose old
/// pages leave, and [`all_keep`] for one that keeps every page. It is refused where either has no
/// program, whichever store asks.
fn keeps_row<const WHOLE: usize, const WINDOW: usize>(
    n: RowNumbers<'_, '_>,
) -> Result<RowSaid, &'static str> {
    let whole = over_pages!(n, all_keep, 2, WHOLE)?;
    let window = over_pages!(n, all_keep_slid, 0, WINDOW)?;
    if n.steps_kept().is_some() {
        said(&window)
    } else {
        said(&whole)
    }
}

/// The attention with a window, in a store of `WINDOW` pages that keeps as many steps as the window
/// has.
fn attends_slid_row<const WINDOW: usize>(n: RowNumbers<'_, '_>) -> Result<RowSaid, &'static str> {
    let row = over_pages!(n, all_attend_slid, 0, WINDOW)?;
    n.keeps(row.WINDOW)?;
    said(&row)
}

/// The embedding of the host's tokens, and its scale.
const WORDS: &[OfferedRow] = &[
    by_rows!(all_embeds_by_rows, 0, Any),
    by_rows!(all_scales, 0, Any),
];

/// The token of each row, the host's or a pick of an earlier step, its embedding and the scale.
const WORDS_FED: &[OfferedRow] = &[
    offered!(table_digest_of, RowSizes::Any, |n| {
        let (live, rows) = n.live("ROWS")?;
        all_feeds_once::variant(1, live, rows, n.param("prev")?, SLOTS_4_2)
    }),
    by_rows!(all_embeds_fed_by_rows, 0, Any),
    by_rows!(all_scales, 0, Any),
];

/// The head whose token each chip gets.
const HEADS: &[OfferedRow] = &[
    by_rows!(all_heads_sampled, 1, OneRowEach),
    picked!(all_picked_heads_plus_one, 0, 128),
    picked!(all_picked_heads_plus_one, 1, 256),
    picked!(all_picked_heads_plus_one, 2, 512),
    picked!(all_picked_heads_plus_one, 3, 1024),
];

/// The head whose token stays on chip 0 for the next step: with the sampler, and behind them the
/// same for a step in which nobody draws ([`super::head_choice_v6e`]).
const HEADS_ONCE: &[OfferedRow] = &[
    by_rows!(all_heads_once, 1, OneRowEach),
    picked!(all_picked_heads_once_plus_one, 0, 128),
    picked!(all_picked_heads_once_plus_one, 1, 256),
    picked!(all_picked_heads_once_plus_one, 2, 512),
    picked!(all_picked_heads_once_plus_one, 3, 1024),
    by_rows!(all_heads_greedy, 1, OneRowEach),
    picked!(all_picked_heads_greedy_plus_one, 0, 128),
    picked!(all_picked_heads_greedy_plus_one, 1, 256),
    picked!(all_picked_heads_greedy_plus_one, 2, 512),
    picked!(all_picked_heads_greedy_plus_one, 3, 1024),
];

/// A layer up to its keys and values, which it stores.
const BEFORE_THE_STORE: &[OfferedRow] = &[
    by_rows!(all_norms_plus_one, 2, Any),
    by_rows!(all_products, 11, Any),
    by_rows!(all_products, 12, Any),
    by_rows!(all_norms_of_heads, 0, Any),
    by_rows!(all_norms_of_heads, 1, Any),
    by_rows!(all_angles, 2, Any),
    by_rows!(all_turn, 2, Any),
    by_rows!(all_turn, 4, Any),
];

/// What is behind a layer's attention: its last product, the sums and the MLP.
const BEHIND_ATTENTION: &[OfferedRow] = &[
    by_rows!(all_products_summed, 5, Any),
    by_rows!(all_adds, 3, Any),
    by_rows!(all_products, 13, Any),
    by_rows!(all_gelu_gates, 0, Any),
    by_rows!(all_products_summed, 6, Any),
];

/// The rows for stores of `WHOLE` and `WINDOW` pages.
pub(super) struct Rows<const WHOLE: usize, const WINDOW: usize>;

impl<const WHOLE: usize, const WINDOW: usize> Rows<WHOLE, WINDOW> {
    /// The lists of the form whose tokens the host gives, in the order of the model.
    pub(super) const ALL: [&'static [OfferedRow]; 5] = [
        WORDS,
        BEFORE_THE_STORE,
        Self::STORES,
        BEHIND_ATTENTION,
        HEADS,
    ];

    /// Those of the form whose tokens may come from the picks of an earlier step, on the chips. The
    /// layers are the same.
    pub(super) const FED: [&'static [OfferedRow]; 5] = [
        WORDS_FED,
        BEFORE_THE_STORE,
        Self::STORES,
        BEHIND_ATTENTION,
        HEADS_ONCE,
    ];

    /// The two stores and the attention over each.
    const STORES: &'static [OfferedRow] = &[
        offered!(table_digest_of, RowSizes::Any, keeps_row::<WHOLE, WINDOW>),
        offered!(table_digest_of, RowSizes::Any, attends_row::<WHOLE>),
        offered!(table_digest_of, RowSizes::Any, attends_slid_row::<WINDOW>),
    ];
}

/// **The kernels of Gemma 3 27B on eight ranks, a chip each, for steps of `sizes`**, over a store
/// of `WHOLE` pages for the layers that see the whole text and one of `WINDOW` pages for those with
/// a window. The caller's plan says both numbers, and no number stands here; they are constants of
/// the call because the text of an entry is asked by a plain function, which carries no value. A
/// row that gives no entry is left out here, and [`faults_ranks_5376`] names it.
#[must_use]
pub fn catalog_ranks_5376<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> KernelCatalogWire {
    v6e::of_v6e(offer::ranks::catalog(&Rows::<WHOLE, WINDOW>::ALL, sizes))
}

/// Why a row of [`catalog_ranks_5376`] gives no entry at `sizes`.
#[must_use]
pub fn faults_ranks_5376<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> Vec<String> {
    offer::ranks::faults(&Rows::<WHOLE, WINDOW>::ALL, sizes)
}

/// **The same of the form whose tokens are fed on the chips**: a step may take a row's token from
/// the picks that chip 0 kept of an earlier one. Sizes and pages are those of
/// [`catalog_ranks_5376`].
#[must_use]
pub fn catalog_ranks_5376_fed<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> KernelCatalogWire {
    v6e::of_v6e(offer::ranks::catalog(&Rows::<WHOLE, WINDOW>::FED, sizes))
}

/// Why a row of [`catalog_ranks_5376_fed`] gives no entry at `sizes`.
#[must_use]
pub fn faults_ranks_5376_fed<const WHOLE: usize, const WINDOW: usize>(
    sizes: &[BatchBucketWire],
) -> Vec<String> {
    offer::ranks::faults(&Rows::<WHOLE, WINDOW>::FED, sizes)
}

#[path = "ranks_5376_pictures.rs"]
pub(super) mod pictures;

#[cfg(test)]
#[path = "ranks_5376_tests.rs"]
mod tests;
