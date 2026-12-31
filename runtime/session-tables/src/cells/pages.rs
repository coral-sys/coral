//! **The stores that have pages.** There a record's batched requests and page table, as the session
//! lists them (`InvocationCellUse`), are a list of pairs of a cell and a step: the record reads
//! every older step of its batched requests and leaves every new one. The record may use other
//! stores too, such as one of recurrent states; nothing here speaks of those.
#[cfg(verus_keep_ghost)]
use {
    super::*,
    crate::origins::{origin_ok, origins_ok, older_steps_held, StepOrigin},
};
#[cfg(verus_keep_ghost)]
use crate::origins::{StoreCell, InvocationCellUse};
use vstd::prelude::*;

verus! {

/// `p` is the step at position `x` of batched request `s`, in the cell where it lies.
// verus-lint: allow(no-new-open-spec): the list of pairs, which the engine's join computes with
pub open spec fn at_pair(t: InvocationCellUse, s: int, x: int, p: CellStep) -> bool {
    t.lies(s, x, p.0) && t.requests[s].chain[x] == p.1
}

/// Some batched request has `p` as an older step.
#[verifier::opaque]
pub open spec fn old_pair(t: InvocationCellUse, p: CellStep) -> bool {
    exists|s: int, x: int|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && #[trigger] at_pair(t, s, x, p)
}

/// Some batched request has `p` as a new step.
#[verifier::opaque]
pub open spec fn new_pair(t: InvocationCellUse, p: CellStep) -> bool {
    exists|s: int, x: int| t.is_new_step(s, x) && #[trigger] at_pair(t, s, x, p)
}

/// **In the stores that `paged` names, `rec` is the list of `t`**: it reads exactly the older steps
/// of the batched requests and leaves exactly the new ones.
#[verifier::opaque]
pub open spec fn lists_pages(
    rec: InvocationCellAccess,
    t: InvocationCellUse,
    paged: spec_fn(int) -> bool,
) -> bool {
    forall|p: CellStep|
        #![trigger rec.reads(p)]
        #![trigger rec.leaves(p)]
        paged(p.0.store) ==> rec.reads(p) == old_pair(t, p) && rec.leaves(p) == new_pair(t, p)
}

/// Each step that the record reads from a page is in its cell: part 1 of the rule, for the pages,
/// from what the session knows of them.
pub proof fn lemma_pages_there(
    held: CellContents,
    rec: InvocationCellAccess,
    t: InvocationCellUse,
    paged: spec_fn(int) -> bool,
    p: CellStep,
)
    requires
        lists_pages(rec, t, paged),
        paged(p.0.store) && older_steps_held(held, t, p.0.store),
        rec.reads(p),
    ensures
        held(p.0) is Some && p.1 == StepId(held(p.0)->0 as nat),
{
    reveal(lists_pages);
    reveal(old_pair);
    reveal(older_steps_held);
    let (s, x) = choose|s: int, x: int|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].old && #[trigger] at_pair(t, s, x, p);
    assert(t.lies(s, x, p.0));
}

/// A cell in which the record has a new step is spoiled. So what the plan verifier says of the
/// cells without a new step gives `record_spares_other_cells`.
pub proof fn lemma_new_is_spoiled(
    rec: InvocationCellAccess,
    t: InvocationCellUse,
    paged: spec_fn(int) -> bool,
    spoils: OverwriteRule,
    c: StoreCell,
)
    requires
        lists_pages(rec, t, paged),
        paged(c.store),
        t.writes(c),
    ensures
        cell_overwritten(rec, spoils, c),
{
    reveal(lists_pages);
    reveal(cell_overwritten);
    reveal(InvocationCellUse::writes);
    let (s, x) = choose|s: int, x: int| t.is_new_step(s, x) && #[trigger] t.lies(s, x, c);
    let p = (c, t.requests[s].chain[x]);
    assert(at_pair(t, s, x, p));
    assert(new_pair(t, p)) by {
        reveal(new_pair);
    }
    assert(rec.leaves(p));
}

/// Only a cell in which the record has a new step is spoiled, if a write spoils its own cell alone.
pub proof fn lemma_overwritten_is_new(
    rec: InvocationCellAccess,
    t: InvocationCellUse,
    paged: spec_fn(int) -> bool,
    spoils: OverwriteRule,
    c: StoreCell,
)
    requires
        lists_pages(rec, t, paged),
        paged(c.store) && forall|b: StoreCell| #[trigger] spoils(b, c) ==> b == c,
        cell_overwritten(rec, spoils, c),
    ensures
        t.writes(c),
{
    reveal(lists_pages);
    reveal(cell_overwritten);
    reveal(InvocationCellUse::writes);
    let p = choose|p: CellStep| #[trigger] rec.leaves(p) && write_destroys_cell(spoils, p.0, c);
    assert(new_pair(t, p));
    reveal(new_pair);
    let (s, x) = choose|s: int, x: int| t.is_new_step(s, x) && #[trigger] at_pair(t, s, x, p);
    assert(t.lies(s, x, c));
}

/// **A cell that holds a step was written by the step's origin, and by no record since**: the first
/// `k` records are the lists `l`.
pub proof fn lemma_origin_wrote(
    h: CellHistory,
    k: int,
    l: Seq<InvocationCellUse>,
    paged: spec_fn(int) -> bool,
    held: CellContents,
    at: StoreCell,
) -> (j: int)
    requires
        0 <= k <= h.records.len() && k <= l.len(),
        origins_ok(l, k, held) && held(at) is Some && paged(at.store),
        forall|m: int|
            0 <= m < k ==> lists_pages(#[trigger] h.records[m], l[m], paged) && !h.gone.contains(m),
        forall|b: StoreCell, c: StoreCell|
            paged(c.store) && #[trigger] (h.overwrite_rule)(b, c) ==> b == c,
    ensures
        wrote_last(h, k, (at, StepId(held(at)->0 as nat)), j),
{
    let (q, p) = (held(at)->0, (at, StepId(held(at)->0 as nat)));
    let o = choose|o: StepOrigin| #[trigger] origin_ok(l, k, at, q, o);
    assert(origin_ok(l, k, at, q, o)) by {
        reveal(origins_ok);
    }
    reveal(origin_ok);
    let j = o.record;
    assert(h.records[j].leaves(p)) by {
        assert(lists_pages(h.records[j], l[j], paged));
        reveal(lists_pages);
        assert(at_pair(l[j], o.batch_index, o.at, p));
        reveal(new_pair);
    }
    assert forall|m: int| j < m < k implies !cell_overwritten(
        #[trigger] h.records[m],
        h.overwrite_rule,
        at,
    ) by {
        assert(lists_pages(h.records[m], l[m], paged));
        if cell_overwritten(h.records[m], h.overwrite_rule, at) {
            lemma_overwritten_is_new(h.records[m], l[m], paged, h.overwrite_rule, at);
        }
    }
    reveal(wrote_last);
    j
}

/// The steps that the cells of some stores hold; of any other store's cell nothing is said.
// verus-lint: allow(no-new-open-spec): one choice
pub open spec fn contents_in_stores(
    held: CellContents,
    paged: spec_fn(int) -> bool,
) -> CellContents {
    |at: StoreCell|
        if paged(at.store) {
            held(at)
        } else {
            None
        }
}

/// **What the pages hold has its last writer in the history of the pages.**
pub proof fn lemma_pages_held(
    h: CellHistory,
    l: Seq<InvocationCellUse>,
    paged: spec_fn(int) -> bool,
    held: CellContents,
)
    requires
        h.records.len() <= l.len(),
        origins_ok(l, h.records.len() as int, held),
        forall|m: int|
            0 <= m < h.records.len() ==> lists_pages(#[trigger] h.records[m], l[m], paged)
                && !h.gone.contains(m),
        forall|b: StoreCell, c: StoreCell|
            paged(c.store) && #[trigger] (h.overwrite_rule)(b, c) ==> b == c,
    ensures
        held_ok(h, contents_in_stores(held, paged)),
{
    let k = h.records.len() as int;
    let some = contents_in_stores(held, paged);
    assert forall|at: StoreCell| #![trigger some(at)] some(at) is Some implies exists|j: int|
     #[trigger]
        wrote_last(h, k, (at, StepId(some(at)->0 as nat)), j) by {
        let j = lemma_origin_wrote(h, k, l, paged, held, at);
    }
    reveal(held_ok);
}

/// **What the session proves of its pages gives `reads_found`** for record `k`, which took `t`: the
/// records before it are the lists `l`, each held cell has its origin among them, and the record's
/// older steps are in their cells. For a history of the stores with pages alone.
pub proof fn lemma_pages_found(
    h: CellHistory,
    k: int,
    l: Seq<InvocationCellUse>,
    t: InvocationCellUse,
    paged: spec_fn(int) -> bool,
    held: CellContents,
)
    requires
        0 <= k < h.records.len() && k <= l.len(),
        origins_ok(l, k, held) && forall|g: int|
            paged(g) ==> #[trigger] older_steps_held(held, t, g),
        forall|m: int|
            0 <= m < k ==> lists_pages(#[trigger] h.records[m], l[m], paged) && !h.gone.contains(m),
        lists_pages(h.records[k], t, paged) && forall|p: CellStep| #[trigger]
            h.records[k].reads(p) ==> paged(p.0.store),
        forall|b: StoreCell, c: StoreCell|
            paged(c.store) && #[trigger] (h.overwrite_rule)(b, c) ==> b == c,
    ensures
        reads_found(h, k),
{
    assert forall|p: CellStep| #[trigger] h.records[k].reads(p) implies exists|j: int| #[trigger]
        wrote_last(h, k, p, j) by {
        assert(older_steps_held(held, t, p.0.store));
        lemma_pages_there(held, h.records[k], t, paged, p);
        let j = lemma_origin_wrote(h, k, l, paged, held, p.0);
    }
    reveal(reads_found);
}

} // verus!
