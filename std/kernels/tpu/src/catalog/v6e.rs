//! The rows of Llama 3.1 8B's form for eight chips with 32 GB each ([`crate::pools::v6e`]): a rank
//! a chip, and a step that may take its tokens from the picks of the step before, on the chips.
use super::*;
use crate::contracts::ranks::{
    all_adds, all_angles, all_attend, all_embeds_fed, all_feeds_once, all_gate, all_heads_greedy,
    all_heads_once, all_keep, all_norms, all_picked_heads_greedy, all_picked_heads_once,
    all_products, all_products_summed, all_turn,
};
use crate::pools::v6e::{PAGES, REQUESTS, STEPS, STEPS_OF_FEW, STEPS_OF_MANY};
use coral_plan_schema::kernel::KernelEntryWire;

/// The device kind and architecture of these kernels: eight v6e chips as one device.
pub const TARGET_V6E: &str = "tpu:v6e:8";

/// What a row gives: the variant of its kernel at the sizes that are asked.
type Row<V> = Result<V, &'static str>;

fn feeds(n: RowNumbers<'_, '_>) -> Row<all_feeds_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_feeds_once::variant(0, live, rows, n.param("prev")?, REQUESTS)
}

fn embeds(n: RowNumbers<'_, '_>) -> Row<all_embeds_fed::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_embeds_fed::variant(0, live, rows)
}

fn angles(n: RowNumbers<'_, '_>) -> Row<all_angles::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_angles::variant(2, live, rows)
}

fn norms(n: RowNumbers<'_, '_>) -> Row<all_norms::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_norms::variant(1, live, rows)
}

fn adds(n: RowNumbers<'_, '_>) -> Row<all_adds::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_adds::variant(2, live, rows)
}

fn gates(n: RowNumbers<'_, '_>) -> Row<all_gate::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_gate::variant(1, live, rows)
}

fn heads(n: RowNumbers<'_, '_>) -> Row<all_heads_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_once::variant(0, live, rows)
}

fn greedy(n: RowNumbers<'_, '_>) -> Row<all_heads_greedy::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_greedy::variant(0, live, rows)
}

fn products(n: RowNumbers<'_, '_>, row: usize) -> Row<all_products::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_products::variant(row, live, rows)
}

fn summed(n: RowNumbers<'_, '_>, row: usize) -> Row<all_products_summed::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_products_summed::variant(row, live, rows)
}

fn turns(n: RowNumbers<'_, '_>, row: usize) -> Row<all_turn::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_turn::variant(row, live, rows)
}

fn picked(n: RowNumbers<'_, '_>, row: usize) -> Row<all_picked_heads_once::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_once::variant(row, picked, picks, live, rows)
}

fn picked_greedy(n: RowNumbers<'_, '_>, row: usize) -> Row<all_picked_heads_greedy::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_greedy::variant(row, picked, picks, live, rows)
}

fn keeps(n: RowNumbers<'_, '_>) -> Row<all_keep::Variant> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    all_keep::variant(1, live, rows, requests, reqs, pages, PAGES, slots)
}

fn attends(n: RowNumbers<'_, '_>, row: usize) -> Row<all_attend::Variant> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    all_attend::variant(row, live, rows, requests, reqs, pages, PAGES, slots)
}

/// Its rows.
pub(super) const ROWS: &[OfferedRow] = &[
    offered!(table_digest_of, RowSizes::Any, |n| feeds(n)),
    offered!(table_digest_of, RowSizes::Any, |n| embeds(n)),
    offered!(table_digest_of, RowSizes::Any, |n| angles(n)),
    offered!(table_digest_of, RowSizes::Any, |n| norms(n)),
    offered!(table_digest_of, RowSizes::Any, |n| adds(n)),
    offered!(table_digest_of, RowSizes::Any, |n| products(n, 8)),
    offered!(table_digest_of, RowSizes::Any, |n| products(n, 9)),
    offered!(table_digest_of, RowSizes::Any, |n| products(n, 10)),
    offered!(table_digest_of, RowSizes::Any, |n| summed(n, 3)),
    offered!(table_digest_of, RowSizes::Any, |n| summed(n, 4)),
    offered!(table_digest_of, RowSizes::OneRowEach, |n| heads(n)),
    offered!(table_digest_of, RowSizes::SeveralOf(512), |n| picked(n, 0)),
    offered!(table_digest_of, RowSizes::SeveralOf(1_024), |n| picked(
        n, 1
    )),
    offered!(table_digest_of, RowSizes::SeveralOf(2_048), |n| picked(
        n, 2
    )),
    offered!(table_digest_of, RowSizes::OneRowEach, |n| greedy(n)),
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
    offered!(table_digest_of, RowSizes::Any, |n| turns(n, 2)),
    offered!(table_digest_of, RowSizes::Any, |n| turns(n, 3)),
    offered!(table_digest_of, RowSizes::Any, |n| gates(n)),
    offered!(table_digest_of, RowSizes::Any, |n| keeps(n)),
    offered!(
        table_digest_of,
        RowSizes::Among(STEPS_OF_MANY),
        |n| attends(n, 1)
    ),
    offered!(table_digest_of, RowSizes::Among(STEPS_OF_FEW), |n| attends(
        n, 2
    )),
];

/// **The kernels of Llama 3.1 8B on eight ranks, a chip each, at the step sizes of its form for
/// chips with 32 GB** ([`STEPS`]). A row that gives no entry is left out here, and
/// [`faults_ranks_v6e`] names it.
#[must_use]
pub fn catalog_ranks_v6e() -> KernelCatalogWire {
    of_v6e(offer::ranks::catalog(&[ROWS], STEPS))
}

/// `all` as kernels of eight v6e chips.
pub(super) fn of_v6e(mut all: KernelCatalogWire) -> KernelCatalogWire {
    for e in &mut all.entries {
        e.covers.target = TARGET_V6E.into();
    }
    all
}

/// Which of the two heads an entry of a form for v6e is ([`catalog_ranks_v6e`]). Both
/// compute the same operators, so a planner has to be given the entries of one kind alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadChoice {
    /// The whole sampler, for any request.
    Sampled,
    /// The largest logit, for a step in which nobody draws.
    Greedy,
}

impl HeadChoice {
    /// The one whose entries a planner is not given where it plans by this one.
    #[must_use]
    pub fn other(self) -> HeadChoice {
        match self {
            HeadChoice::Sampled => HeadChoice::Greedy,
            HeadChoice::Greedy => HeadChoice::Sampled,
        }
    }
}

/// The head that `entry` is; `None`: it is none.
#[must_use]
pub fn head_choice_v6e(entry: &KernelEntryWire) -> Option<HeadChoice> {
    [
        ("heads_once_", HeadChoice::Sampled),
        ("heads_sampled_", HeadChoice::Sampled),
        ("heads_greedy_", HeadChoice::Greedy),
    ]
    .into_iter()
    .find_map(|(name, choice)| entry.id.contains(name).then_some(choice))
}

/// `all` where no entry that chooses tokens as `choice` offers a step size, for a planner that is
/// to have one kind of head. Each entry keeps its own place, by which a plan names its kernel.
#[must_use]
pub fn catalog_without(all: &KernelCatalogWire, choice: HeadChoice) -> KernelCatalogWire {
    let mut left = all.clone();
    let its = |e: &&mut KernelEntryWire| head_choice_v6e(e) == Some(choice);
    for e in left.entries.iter_mut().filter(its) {
        e.covers.buckets.clear();
    }
    left
}

/// Why a row of [`catalog_ranks_v6e`] gives no entry.
#[must_use]
pub fn faults_ranks_v6e() -> Vec<String> {
    offer::ranks::faults(&[ROWS], STEPS)
}
