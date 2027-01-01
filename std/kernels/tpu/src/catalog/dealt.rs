//! **The rows of DeepSeek-V2-Lite's form in which the pages are dealt to the chips**
//! ([`crate::pools::dealt`]): what all chips need is computed once, and read through one port
//! ([`crate::contracts::dealt`]). The gate of the dense layer, whose numbers are a chip's own, is
//! that over eight ranks.
use super::*;
use crate::contracts::dealt::{
    dealt_last_norm, dealt_add, dealt_angles, dealt_attend, dealt_embed, dealt_experts,
    dealt_latent_in, dealt_norm, dealt_picked_head, dealt_picked_head_greedy, dealt_product,
    dealt_head, dealt_head_greedy, dealt_products, dealt_products_summed, dealt_routes,
};
use crate::contracts::ranks::{all_feeds_once, all_gate};
use crate::pools::dealt::{PAGES, REQUESTS, STEPS, STEPS_OF_FEW, STEPS_OF_MANY};

/// What a row gives: the variant of its kernel at the sizes that are asked.
type Row<V> = Result<V, &'static str>;

/// Variant `row` of a kernel that has the step's rows alone.
macro_rules! of_rows {
    ($kernel:ident, $row:literal) => {
        offered!(table_digest_of, RowSizes::Any, |n| {
            let (live, rows) = n.live("ROWS")?;
            $kernel::variant($row, live, rows)
        })
    };
}

fn feeds(n: RowNumbers<'_, '_>) -> Row<all_feeds_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_feeds_once::variant(4, live, rows, n.param("prev")?, REQUESTS)
}

fn latent_in(n: RowNumbers<'_, '_>) -> Row<dealt_latent_in::Variant> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    dealt_latent_in::variant(0, live, rows, requests, reqs, pages, PAGES, slots)
}

fn attend(n: RowNumbers<'_, '_>, row: usize) -> Row<dealt_attend::Variant> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    dealt_attend::variant(row, live, rows, requests, reqs, pages, PAGES, slots)
}

fn picked(n: RowNumbers<'_, '_>, row: usize) -> Row<dealt_picked_head::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    dealt_picked_head::variant(row, picked, picks, live, rows)
}

fn picked_greedy(n: RowNumbers<'_, '_>, row: usize) -> Row<dealt_picked_head_greedy::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    dealt_picked_head_greedy::variant(row, picked, picks, live, rows)
}

/// The rows, in the order of the model: the token out of an earlier step's picks, the embedding,
/// the angles, a layer's attention, the dense layer, a layer's experts, the head.
pub(super) const ROWS: &[OfferedRow] = &[
    offered!(table_digest_of, RowSizes::Any, |n| feeds(n)),
    of_rows!(dealt_embed, 0),
    of_rows!(dealt_angles, 0),
    of_rows!(dealt_norm, 0),
    of_rows!(dealt_product, 0),
    of_rows!(dealt_product, 1),
    offered!(table_digest_of, RowSizes::Any, |n| latent_in(n)),
    offered!(table_digest_of, RowSizes::Among(STEPS_OF_MANY), |n| attend(
        n, 0
    )),
    offered!(table_digest_of, RowSizes::Among(STEPS_OF_FEW), |n| attend(
        n, 1
    )),
    of_rows!(dealt_product, 2),
    of_rows!(dealt_add, 0),
    of_rows!(dealt_products, 0),
    of_rows!(all_gate, 2),
    of_rows!(dealt_products_summed, 0),
    of_rows!(dealt_routes, 0),
    of_rows!(dealt_experts, 0),
    offered!(table_digest_of, RowSizes::OneRowEach, |n| {
        let (live, rows) = n.live("ROWS")?;
        dealt_head::variant(0, live, rows)
    }),
    // Behind the last norm alone stands the choice of its rows, which has the same operator.
    offered!(
        table_digest_of,
        RowSizes::SeveralRows,
        "coral/rms-norm",
        |n| {
            let (live, rows) = n.live("ROWS")?;
            dealt_last_norm::variant(0, live, rows)
        }
    ),
    offered!(table_digest_of, RowSizes::SeveralOf(512), |n| picked(n, 0)),
    offered!(table_digest_of, RowSizes::SeveralOf(1_024), |n| picked(
        n, 1
    )),
    offered!(table_digest_of, RowSizes::SeveralOf(2_048), |n| picked(
        n, 2
    )),
    offered!(table_digest_of, RowSizes::OneRowEach, |n| {
        let (live, rows) = n.live("ROWS")?;
        dealt_head_greedy::variant(0, live, rows)
    }),
    offered!(
        table_digest_of,
        RowSizes::SeveralOf(512),
        |n| picked_greedy(n, 0)
    ),
    offered!(table_digest_of, RowSizes::SeveralOf(1_024), |n| {
        picked_greedy(n, 1)
    }),
    offered!(table_digest_of, RowSizes::SeveralOf(2_048), |n| {
        picked_greedy(n, 2)
    }),
];

/// **The kernels of DeepSeek-V2-Lite with its pages dealt to the eight chips**, at the step sizes
/// of that form ([`STEPS`]). Both kinds of its head compute the same operators, so a planner has to
/// be given the entries of one kind alone: [`super::head_choice_v6e`] tells them apart by the
/// programs' names, which are formed as Llama's. A row that gives no entry is left out here, and
/// [`faults_dealt`] names it.
#[must_use]
pub fn catalog_dealt() -> KernelCatalogWire {
    let mut all = offer::ranks::catalog(&[ROWS], STEPS);
    for e in &mut all.entries {
        e.covers.target = TARGET_V6E.into();
    }
    all
}

/// Why a row of [`catalog_dealt`] gives no entry.
#[must_use]
pub fn faults_dealt() -> Vec<String> {
    offer::ranks::faults(&[ROWS], STEPS)
}

#[cfg(test)]
#[path = "dealt_tests.rs"]
mod tests;
