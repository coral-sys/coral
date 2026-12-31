//! **What the owners of a step's pages and units promise of its batched requests** (`batch_owned`).
//! Each new token writes a cell of its own, in a page of the pool. Each batched request writes its
//! state into a unit of its own, which no other one reads or writes. The same holds of one that
//! leaves a second, mid-prompt state, whose unit is a free one. The session has the promise from
//! the invariants of its request slots and shows it where it makes the step
//! (`staged_facts::cells_given`, `request_cells::units_given`).
//!
//! So the writer of a step's block looks at none of these pages and at no unit. It compares the few
//! numbers that go with the promise ([`OwnedStores`]) with those of its plan: how many cells a page
//! has, how many pages the pool has, and how many units there are. The promise is a premise of the
//! functions that make a block, not a property of the type that holds the numbers: a caller in
//! plain Rust is not covered.
#[cfg(verus_keep_ghost)]
use super::{
    record_cells::BatchPages,
    record_states::SpecUnitWords,
    written::{
        cell_laws::cells_own,
        ways::{kept_of, last_state_unit, steps_before_intermediate_state, way_cut},
    },
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use vstd::prelude::*;

verus! {

/// A store of pages, as its owner has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnedPages {
    /// How many cells a page has.
    pub cells: u32,
    /// The pages of the pool.
    pub pages: u32,
    /// Old pages may leave a request: its list may begin after its first page.
    pub pages_may_leave: bool,
}

/// The numbers of the stores. No step changes them, and none builds a list of them.
#[derive(Clone, Copy, Debug)]
pub struct OwnedStores<'a> {
    /// Each store of pages, in the order in which the step has their lists.
    pub pages: &'a [OwnedPages],
    /// How many units the request slots have for states, including the empty one. 0: nothing is
    /// promised of the batched requests' units, as where they leave a state after each token.
    pub units: usize,
}

/// Batched request `s` has the cells of its new tokens in the pages that it lists.
// verus-lint: allow(no-new-open-spec): the term that `pages_owned` is matched on
pub open spec fn request_cells_owned(u: BatchPages, batch: Batch, o: OwnedPages, s: int) -> bool {
    let r = batch.requests@[s];
    o.cells * u.first_of(s) <= r.old && r.old + r.count <= o.cells * (u.first_of(s)
        + u.units@[s].len())
}

/// **A mid-prompt state lies after whole pages** of `steps` tokens, counted over the batched
/// request's new tokens: where the owner of the units keeps such a state, a page of the prefix
/// cache ends.
#[verifier::opaque]
pub open spec fn ways_whole(batch: Batch, steps: int) -> bool {
    forall|b: int|
        0 <= b < batch.requests@.len() ==> #[trigger] steps_before_intermediate_state(batch, b)
            % steps == 0
}

/// **One store of pages**: no two new tokens write one cell, each cell is in a page that the
/// batched request lists, and one that leaves a mid-prompt state does so after whole pages.
#[verifier::opaque]
pub open spec fn pages_owned(u: BatchPages, batch: Batch, o: OwnedPages) -> bool {
    &&& 0 < o.cells && batch.requests@.len() <= u.units@.len() && cells_own(
        u,
        batch,
        o.cells as int,
        o.pages as int,
    )
    &&& forall|s: int|
        0 <= s < batch.requests@.len() ==> #[trigger] request_cells_owned(u, batch, o, s)
    &&& forall|s: int|
        s >= batch.requests@.len() || !o.pages_may_leave ==> #[trigger] u.first_of(s) == 0
    &&& ways_whole(batch, o.cells as int)
}

/// **One store of units in which each batched request writes one**, whole: each reads a unit of the
/// store and writes one of its own, which no other one reads or writes.
#[verifier::opaque]
pub open spec fn units_owned(said: SpecUnitWords, batch: Batch, units: int) -> bool {
    let n = batch.requests@.len() as int;
    &&& said.reads.len() == n && said.writes.len() == n
    &&& forall|b: int|
        0 <= b < n ==> 1 <= (#[trigger] said.reads[b]).from < units && said.reads[b].cell == 0
    &&& forall|b: int| 0 <= b < n ==> 1 <= #[trigger] said.writes[b] < units
    &&& forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x ==> #[trigger] said.writes[b]
            != #[trigger] said.writes[x]
    &&& forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x ==> #[trigger] said.writes[b] != (
        #[trigger] said.reads[x]).from
}

/// Batched request `b` leaves a mid-prompt state exactly if it has a unit for it. The state lies
/// before its last new token. It also has a unit for its last state.
// verus-lint: allow(no-new-open-spec): the term that `ways_owned` is matched on
pub open spec fn way_own(said: SpecUnitWords, batch: Batch, units: int, b: int) -> bool {
    let w = steps_before_intermediate_state(batch, b);
    &&& batch.requests@[b].way is Some && 0 <= w < batch.requests@[b].count && (1 <= kept_of(
        said,
        b,
    )) == (0 < w)
    &&& 0 <= kept_of(said, b) < units && 1 <= last_state_unit(said, b) < units
}

/// **One store of units in which each batched request writes two**, whole. Each reads a unit of the
/// store and writes its last state into one of its own. The mid-prompt state goes to a free unit,
/// which no batched request reads and no other one writes. The table of cuts says where these
/// states lie, for every batched request that the plan has room for.
#[verifier::opaque]
pub open spec fn ways_owned(said: SpecUnitWords, batch: Batch, units: int) -> bool {
    let n = batch.requests@.len() as int;
    &&& said.reads.len() == n && said.writes.len() == n * 2 && n < said.cuts.len() && said.cuts[0]
        == 0
    &&& forall|b: int|
        0 <= b < n ==> 1 <= (#[trigger] said.reads[b]).from < units && said.reads[b].cell == 0
    &&& forall|b: int| 0 <= b < n ==> #[trigger] way_own(said, batch, units, b)
    &&& forall|b: int| 0 <= b < said.cuts.len() - 1 ==> #[trigger] way_cut(said, batch, b)
    &&& forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x && kept_of(said, b) >= 1 ==> #[trigger] kept_of(said, b)
            != #[trigger] kept_of(said, x)
    &&& forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x ==> #[trigger] last_state_unit(said, b)
            != #[trigger] last_state_unit(said, x)
    &&& forall|b: int, x: int|
        0 <= b < n && 0 <= x < n ==> #[trigger] kept_of(said, b) != #[trigger] last_state_unit(
            said,
            x,
        )
    &&& forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && kept_of(said, b) >= 1 ==> #[trigger] kept_of(said, b) != (
        #[trigger] said.reads[x]).from
    &&& forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && last_state_unit(said, x) != said.reads[x].from
            ==> #[trigger] last_state_unit(said, b) != (#[trigger] said.reads[x]).from
}

/// No batched request leaves a mid-prompt state.
#[verifier::opaque]
pub open spec fn no_ways(batch: Batch) -> bool {
    forall|b: int| 0 <= b < batch.requests@.len() ==> (#[trigger] batch.requests@[b]).way is None
}

/// **One store of units.** The table of cuts says which of the two kinds it is: a plan whose
/// batched requests leave no mid-prompt state has none.
// verus-lint: allow(no-new-open-spec): a choice between two opaque parts
pub open spec fn store_owned(said: SpecUnitWords, batch: Batch, units: int) -> bool {
    if said.cuts.len() == 0 {
        units_owned(said, batch, units) && no_ways(batch)
    } else {
        ways_owned(said, batch, units)
    }
}

/// **The promise**, for the lists `pages` and for what the stores say, `words`. A store that the
/// step's plan does not have says nothing.
#[verifier::opaque]
pub open spec fn batch_owned(
    batch: Batch,
    pages: Seq<BatchPages>,
    words: Seq<SpecUnitWords>,
    o: OwnedStores,
) -> bool {
    &&& o.pages@.len() == pages.len() && forall|e: int|
        0 <= e < pages.len() ==> pages_owned(#[trigger] pages[e], batch, o.pages@[e])
    &&& o.units > 0 ==> forall|g: int|
        0 <= g < words.len() && (#[trigger] words[g]).reads.len() > 0 ==> store_owned(
            words[g],
            batch,
            o.units as int,
        )
}

/// The promise about the cells also holds for a larger pool.
pub proof fn lemma_more_pages(u: BatchPages, batch: Batch, cells: int, pool: int, more: int)
    requires
        cells_own(u, batch, cells, pool) && pool <= more,
    ensures
        cells_own(u, batch, cells, more),
{
    reveal(cells_own);
}

} // verus!
