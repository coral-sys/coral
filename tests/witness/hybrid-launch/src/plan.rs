//! **The plans of the example, in one place**: for each store, what the plans say of it
//! (`PlanStore` with its `KeptKind`): which pairs (cell, key) a record reads, which cells its
//! events store into and which pairs it leaves, each read off the words of the store's index
//! tables in memory. A store's table for one batched request is its length, how many positions the
//! launch adds, and its units. No store describes a plan; each asks `can_bind` that the plan is
//! this one. When the plans' stores come from the plan's own data, this module is what changes.
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::{listed_units, CellList, KeptKind, PairList, PlanStore};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, le_u32, read_bytes, Args, BufferId, ItemKey, Mem, ParamId,
};
use vstd::prelude::*;

verus! {

/// The paged store's number in the session.
pub open spec fn paged_store() -> int {
    0
}

/// The recurrent store's number in the session.
pub open spec fn recurrent_store() -> int {
    1
}

/// The paged store's units (pages).
pub open spec fn paged_units() -> int {
    4
}

/// The recurrent store's units (one state each).
pub open spec fn recurrent_units() -> int {
    4
}

/// The most pages a request slot lists.
pub open spec fn list_pages() -> int {
    3
}

/// The buffer of the paged store's tables.
pub open spec fn paged_tables() -> BufferId {
    BufferId(1)
}

/// The buffer of the recurrent store's tables.
pub open spec fn recurrent_tables() -> BufferId {
    BufferId(2)
}

/// The parameter that gives the paged store's batch size.
pub open spec fn paged_batch() -> ParamId {
    ParamId(0)
}

/// The parameter that gives the recurrent store's batch size.
pub open spec fn recurrent_batch() -> ParamId {
    ParamId(1)
}

/// The key of position `i` of batched request `r`.
pub open spec fn key(r: int, i: int) -> ItemKey {
    ItemKey { group: r, index: i }
}

/// Word `j` of buffer `b`, four bytes little-endian; -1 where it is not in memory.
#[verifier::opaque]
pub open spec fn word(m: Mem, args: Args, b: BufferId, j: int) -> int {
    match read_bytes(m, addr_plus(args.base[b], 4 * j), 4) {
        Some(bs) => le_u32(bs),
        None => -1,
    }
}

/// A cell layout with `rows` cells a unit.
pub open spec fn cells_of(rows: int) -> PagedCacheLayout {
    PagedCacheLayout { layout: arbitrary(), base: 0, rows_per_page: rows, places: 1 }
}

// ---------------------------------------------------------------- The paged store's plan
/// The words of one batched request's paged table: its length, the positions added, three pages.
pub open spec fn paged_words() -> int {
    5
}

/// Batched request `r`'s length, as its table says.
pub open spec fn p_len(m: Mem, args: Args, r: int) -> int {
    word(m, args, paged_tables(), 5 * r)
}

/// How many positions the launch adds to batched request `r`, as its table says.
pub open spec fn p_new(m: Mem, args: Args, r: int) -> int {
    word(m, args, paged_tables(), 5 * r + 1)
}

/// The cell number of position `i` of batched request `r`: cell `i % 4` of the page its table's
/// page word `i / 4` names.
pub open spec fn p_cell(m: Mem, args: Args, r: int, i: int) -> int {
    4 * word(m, args, paged_tables(), 5 * r + 2 + i / 4) + i % 4
}

/// A batched request of the paged store.
pub open spec fn p_request(args: Args, r: int) -> bool {
    0 <= r < args.ints[paged_batch()]
}

/// The paged entry fact: each request reads every position it holds.
pub open spec fn paged_reads(m: Mem, args: Args) -> ISet<(int, ItemKey)> {
    ISet::new(
        |q: (int, ItemKey)|
            p_request(args, q.1.group) && 0 <= q.1.index < p_len(m, args, q.1.group) && q.0
                == p_cell(m, args, q.1.group, q.1.index),
    )
}

/// The paged events store into the cells of the positions each request adds.
#[verifier::opaque]
pub open spec fn paged_stores(m: Mem, args: Args) -> ISet<int> {
    ISet::new(
        |v: int|
            exists|r: int, i: int|
                p_request(args, r) && p_len(m, args, r) <= i < p_len(m, args, r) + p_new(m, args, r)
                    && v == #[trigger] p_cell(m, args, r, i),
    )
}

/// The paged exit fact: each added position holds the step its key names.
pub open spec fn paged_leaves(m: Mem, args: Args) -> ISet<(int, ItemKey)> {
    ISet::new(
        |q: (int, ItemKey)|
            p_request(args, q.1.group) && p_len(m, args, q.1.group) <= q.1.index < p_len(
                m,
                args,
                q.1.group,
            ) + p_new(m, args, q.1.group) && q.0 == p_cell(m, args, q.1.group, q.1.index),
    )
}

/// The paged entry fact, as a list of the plans.
pub open spec fn paged_read_list() -> PairList {
    |m: Mem, args: Args| paged_reads(m, args)
}

/// Where the paged events store, as a list of the plans.
pub open spec fn paged_store_list() -> CellList {
    |m: Mem, args: Args| paged_stores(m, args)
}

/// What the plans say of the paged store. Its kernels read only the pages of its lists.
pub open spec fn paged_kind() -> KeptKind {
    KeptKind {
        cells: cells_of(4),
        starts: |m: Mem, args: Args| true,
        reads: paged_read_list(),
        ends: |p: int| |m: Mem, args: Args| true,
        leaves: |p: int| |m: Mem, args: Args| paged_leaves(m, args),
        stores: |p: int| paged_store_list(),
        named: |p: int| listed_units(4, paged_read_list(), paged_store_list()),
    }
}

/// The paged store as the plans see it.
pub open spec fn paged_plan_store() -> PlanStore {
    PlanStore { store: paged_store(), units: paged_units(), kind: paged_kind() }
}

// ---------------------------------------------------------------- The recurrent store's plan
/// Batched request `r`'s length, as its recurrent table says.
pub open spec fn r_len(m: Mem, args: Args, r: int) -> int {
    word(m, args, recurrent_tables(), 3 * r)
}

/// How many positions the launch adds to batched request `r`, as its recurrent table says.
pub open spec fn r_new(m: Mem, args: Args, r: int) -> int {
    word(m, args, recurrent_tables(), 3 * r + 1)
}

/// The unit of batched request `r`'s state, as its recurrent table says.
pub open spec fn r_unit(m: Mem, args: Args, r: int) -> int {
    word(m, args, recurrent_tables(), 3 * r + 2)
}

/// A batched request of the recurrent store.
pub open spec fn r_request(args: Args, r: int) -> bool {
    0 <= r < args.ints[recurrent_batch()]
}

/// The recurrent entry fact: each request reads its last position, in its state's one cell.
pub open spec fn recurrent_reads(m: Mem, args: Args) -> ISet<(int, ItemKey)> {
    ISet::new(
        |q: (int, ItemKey)|
            r_request(args, q.1.group) && 0 < r_len(m, args, q.1.group) && q.1.index == r_len(
                m,
                args,
                q.1.group,
            ) - 1 && q.0 == r_unit(m, args, q.1.group),
    )
}

/// The recurrent events store into the state of each request that adds a position.
#[verifier::opaque]
pub open spec fn recurrent_stores(m: Mem, args: Args) -> ISet<int> {
    ISet::new(
        |v: int|
            exists|r: int|
                r_request(args, r) && 0 < r_new(m, args, r) && v == #[trigger] r_unit(m, args, r),
    )
}

/// The units that the recurrent tables name: the state of every batched request, whether it adds a
/// position or not. The kernels may read each.
#[verifier::opaque]
pub open spec fn recurrent_named(m: Mem, args: Args) -> ISet<int> {
    ISet::new(|u: int| exists|r: int| r_request(args, r) && u == #[trigger] r_unit(m, args, r))
}

/// The recurrent exit fact: the state holds the last position added.
pub open spec fn recurrent_leaves(m: Mem, args: Args) -> ISet<(int, ItemKey)> {
    ISet::new(
        |q: (int, ItemKey)|
            r_request(args, q.1.group) && 0 < r_new(m, args, q.1.group) && q.1.index == r_len(
                m,
                args,
                q.1.group,
            ) + r_new(m, args, q.1.group) - 1 && q.0 == r_unit(m, args, q.1.group),
    )
}

/// What the plans say of the recurrent store.
pub open spec fn recurrent_kind() -> KeptKind {
    KeptKind {
        cells: cells_of(1),
        starts: |m: Mem, args: Args| true,
        reads: |m: Mem, args: Args| recurrent_reads(m, args),
        ends: |p: int| |m: Mem, args: Args| true,
        leaves: |p: int| |m: Mem, args: Args| recurrent_leaves(m, args),
        stores: |p: int| |m: Mem, args: Args| recurrent_stores(m, args),
        named: |p: int| |m: Mem, args: Args| recurrent_named(m, args),
    }
}

/// The recurrent store as the plans see it.
pub open spec fn recurrent_plan_store() -> PlanStore {
    PlanStore { store: recurrent_store(), units: recurrent_units(), kind: recurrent_kind() }
}

/// A cell of a position that a paged request adds is one its events store into.
pub proof fn lemma_paged_stores_has(m: Mem, args: Args, r: int, i: int)
    requires
        p_request(args, r) && p_len(m, args, r) <= i < p_len(m, args, r) + p_new(m, args, r),
    ensures
        paged_stores(m, args).contains(p_cell(m, args, r, i)),
{
    reveal(paged_stores);
}

/// A cell that the paged events store into is the cell of a position some request adds.
pub proof fn paged_store_witness(m: Mem, args: Args, v: int) -> (ri: (int, int))
    requires
        paged_stores(m, args).contains(v),
    ensures
        p_request(args, ri.0) && p_len(m, args, ri.0) <= ri.1 < p_len(m, args, ri.0) + p_new(
            m,
            args,
            ri.0,
        ) && v == p_cell(m, args, ri.0, ri.1),
{
    reveal(paged_stores);
    let (r, i) = choose|r: int, i: int|
        p_request(args, r) && p_len(m, args, r) <= i < p_len(m, args, r) + p_new(m, args, r) && v
            == #[trigger] p_cell(m, args, r, i);
    (r, i)
}

/// The state of a recurrent request that adds a position is one its events store into.
pub proof fn lemma_recurrent_stores_has(m: Mem, args: Args, r: int)
    requires
        r_request(args, r) && 0 < r_new(m, args, r),
    ensures
        recurrent_stores(m, args).contains(r_unit(m, args, r)),
{
    reveal(recurrent_stores);
}

/// A unit that the recurrent events store into is the state of some request that adds a position.
pub proof fn recurrent_store_witness(m: Mem, args: Args, v: int) -> (r: int)
    requires
        recurrent_stores(m, args).contains(v),
    ensures
        r_request(args, r) && 0 < r_new(m, args, r) && v == r_unit(m, args, r),
{
    reveal(recurrent_stores);
    choose|r: int| r_request(args, r) && 0 < r_new(m, args, r) && v == #[trigger] r_unit(m, args, r)
}

/// A unit that the recurrent tables name is the state of some batched request.
pub proof fn recurrent_named_witness(m: Mem, args: Args, u: int) -> (r: int)
    requires
        recurrent_named(m, args).contains(u),
    ensures
        r_request(args, r) && u == r_unit(m, args, r),
{
    reveal(recurrent_named);
    choose|r: int| r_request(args, r) && u == #[trigger] r_unit(m, args, r)
}

} // verus!
