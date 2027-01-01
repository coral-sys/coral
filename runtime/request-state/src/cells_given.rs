//! **What the request slots' pages say of a record is what the step's writer is promised of its
//! cells** (`written::cell_laws::cells_own`): each step writes a cell of a page of the pool, and no
//! two steps write the same one. This is a proof, so no batched request's pages need to be checked
//! at run time.
//!
//! The batched requests are at different request slots, each after its request's last step, with
//! room for its new ones. That a request slot's list has no page twice, and that the pages from its
//! open one on are its own, is the pages' own invariant (`held::holds_pages`).
//!
//! This stands beside the promise and not in `request_cells`: there `batch_fits_request_slots`,
//! which opens the request slots' invariant, would make the proof of `RequestSlotPages::take_back`
//! more expensive.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    owned_rows::{pages_owned, request_cells_owned, ways_whole, OwnedPages},
    record_cells::{cached_position_of_step, BatchPages},
    written::cell_laws::{cells_own, page_of, runs},
};
#[cfg(verus_keep_ghost)]
use crate::request_cells::{holds_pages, RequestSlotPages};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{held::lemma_own, pool::PageOwner, request_slots::holder_ids_distinct};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_is_ordered, lemma_div_multiples_vanish, lemma_fundamental_div_mod,
        lemma_fundamental_div_mod_converse, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::lemma_mul_is_commutative,
};
use vstd::prelude::*;

verus! {

/// Batched request `i` fits at its request slot: it begins after the last step that the request
/// slot has, with room for its own steps in the request slot's pages, which are the ones that it
/// lists, and the request slot has no copy in flight. `at`: the store and its cells a page.
// verus-lint: allow(no-new-open-spec): the term that `batch_fits_request_slots` is matched on
pub open spec fn batched_request_fits_request_slot(
    p: RequestSlotPages,
    at: (int, int),
    on: Seq<(usize, u64)>,
    batch: Batch,
    u: BatchPages,
    i: int,
) -> bool {
    let (q, r, list) = (
        on[i].0 as int,
        batch.requests@[i],
        p.stores().store(at.0).list(on[i].0 as int),
    );
    &&& q < p.stores().request_slot_holders().len() && p.stores().request_slot_holders()[q] is Some
        && !p.moved(q) && r.old == p.chain(q).len()
    &&& r.old + r.count <= (p.first(at.0, q) + list.len()) * at.1 && u.units@[i] == list
        && u.first_of(i) == p.first(at.0, q)
}

/// **The batched requests are at the request slots `on`**, no two at one, and the lists `u` are the
/// pages of these request slots in a store.
#[verifier::opaque]
pub open spec fn batch_fits_request_slots(
    p: RequestSlotPages,
    at: (int, int),
    on: Seq<(usize, u64)>,
    batch: Batch,
    u: BatchPages,
) -> bool {
    &&& p.inv() && 0 <= at.0 < p.stores().count() && at.1 == p.sizes()[at.0] && 0 < at.1 && on.len()
        == batch.requests@.len() <= u.units@.len()
    &&& forall|i: int|
        0 <= i < on.len() ==> #[trigger] batched_request_fits_request_slot(p, at, on, batch, u, i)
    &&& forall|i: int, j: int|
        0 <= i < j < on.len() ==> (#[trigger] on[i]).0 != (#[trigger] on[j]).0
}

/// The place in the request slot's list of the page that has step `i` of batched request `s`.
// verus-lint: allow(no-new-open-spec): one difference
pub open spec fn place_of(
    p: RequestSlotPages,
    at: (int, int),
    on: Seq<(usize, u64)>,
    batch: Batch,
    s: int,
    i: int,
) -> int {
    page_of(batch, at.1, s, i) - p.first(at.0, on[s].0 as int)
}

/// **A step writes a page that is its request slot's own**: the page lies at or after the open page
/// of the list, and before its end.
proof fn lemma_step_page(
    p: RequestSlotPages,
    at: (int, int),
    on: Seq<(usize, u64)>,
    batch: Batch,
    u: BatchPages,
    s: int,
    i: int,
)
    requires
        batch_fits_request_slots(p, at, on, batch, u) && runs(batch, s, i),
    ensures
        ({
            let (q, k) = (on[s].0 as int, place_of(p, at, on, batch, s, i));
            let (list, pool) = (p.stores().store(at.0).list(q), p.stores().store(at.0).pool());
            &&& 0 <= k < list.len() && u.page_at(s, page_of(batch, at.1, s, i)) == list[k]
                && list.no_duplicates()
            &&& list[k] < pool.pages() && pool.owner(list[k] as int) == (PageOwner::SoleWriter {
                holder: p.stores().request_slot_holders()[q]->0.holder_id,
            })
        }),
{
    reveal(batch_fits_request_slots);
    assert(batched_request_fits_request_slot(p, at, on, batch, u, s));
    let ((e, cells), q, r) = (at, on[s].0 as int, batch.requests@[s]);
    let (first, holder) = (p.first(e, q) as int, p.stores().request_slot_holders()[q]->0);
    let (list, pool, pos) = (p.stores().store(e).list(q), p.stores().store(e).pool(), r.old + i);
    p.lemma_parts();
    p.lemma_open_is(e, q);
    p.lemma_judged(q);
    p.stores().lemma_request_slot(e, q);
    let k = pos / cells - first;
    assert(holder.first_open_pages[e] <= k) by {
        lemma_div_is_ordered((first + holder.first_open_pages[e]) * cells, pos, cells);
        lemma_div_multiples_vanish(first + holder.first_open_pages[e], cells);
        lemma_mul_is_commutative(first + holder.first_open_pages[e], cells);
    }
    assert(k < list.len()) by {
        lemma_mul_is_commutative(first + list.len(), cells);
        lemma_multiply_divide_lt(pos, cells, first + list.len());
    }
    lemma_own(pool, holder.holder_id, list, holder.first_open_pages[e], k);
    assert(list.no_duplicates()) by {
        reveal(holds_pages);
    }
}

/// Two steps write two different cells.
proof fn lemma_two_cells(
    p: RequestSlotPages,
    at: (int, int),
    on: Seq<(usize, u64)>,
    batch: Batch,
    u: BatchPages,
    a: (int, int),
    b: (int, int),
)
    requires
        batch_fits_request_slots(p, at, on, batch, u) && runs(batch, a.0, a.1) && runs(
            batch,
            b.0,
            b.1,
        ) && a != b,
    ensures
        cached_position_of_step(u, a.0, batch.requests@[a.0], at.1, a.1) != cached_position_of_step(
            u,
            b.0,
            batch.requests@[b.0],
            at.1,
            b.1,
        ),
{
    lemma_step_page(p, at, on, batch, u, a.0, a.1);
    lemma_step_page(p, at, on, batch, u, b.0, b.1);
    reveal(batch_fits_request_slots);
    assert(batched_request_fits_request_slot(p, at, on, batch, u, a.0)
        && batched_request_fits_request_slot(p, at, on, batch, u, b.0));
    let (e, cells) = at;
    let (x, y) = (batch.requests@[a.0].old + a.1, batch.requests@[b.0].old + b.1);
    let (g, h) = (u.page_at(a.0, x / cells), u.page_at(b.0, y / cells));
    lemma_mod_bound(x, cells);
    lemma_mod_bound(y, cells);
    if g * cells + x % cells == h * cells + y % cells {
        // A cell's number determines its page and its place in the page.
        let v = g * cells + x % cells;
        lemma_fundamental_div_mod_converse(v, cells, g, x % cells);
        lemma_fundamental_div_mod_converse(v, cells, h, y % cells);
        if a.0 != b.0 {
            // Two request slots have two holders, and each page here belongs to one holder alone.
            let (q, t) = (on[a.0].0 as int, on[b.0].0 as int);
            assert(q != t) by {
                if a.0 < b.0 {
                    assert(on[a.0].0 != on[b.0].0);
                } else {
                    assert(on[b.0].0 != on[a.0].0);
                }
            }
            p.lemma_parts();
            p.stores().lemma_numbers();
            reveal(holder_ids_distinct);
            assert(p.stores().request_slot_holders()[q]->0.holder_id
                != p.stores().request_slot_holders()[t]->0.holder_id);
        } else {
            // It is one list, which has no page twice, so the two lie in one page at one place.
            assert(x / cells == y / cells);
            lemma_fundamental_div_mod(x, cells);
            lemma_fundamental_div_mod(y, cells);
        }
    }
}

/// **The promise for a store's cells.**
pub proof fn lemma_cells_own(
    p: RequestSlotPages,
    at: (int, int),
    on: Seq<(usize, u64)>,
    batch: Batch,
    u: BatchPages,
)
    requires
        batch_fits_request_slots(p, at, on, batch, u),
    ensures
        cells_own(u, batch, at.1, p.stores().store(at.0).pool().pages() as int),
        forall|s: int|
            0 <= s < batch.requests@.len() ==> at.1 * u.first_of(s) <= (
            #[trigger] batch.requests@[s]).old && batch.requests@[s].old + batch.requests@[s].count
                <= at.1 * (u.first_of(s) + u.units@[s].len()),
{
    assert forall|s: int, i: int| #[trigger] runs(batch, s, i) implies 0 <= u.page_at(
        s,
        page_of(batch, at.1, s, i),
    ) < p.stores().store(at.0).pool().pages() by {
        lemma_step_page(p, at, on, batch, u, s, i);
    }
    assert forall|s: int, i: int, x: int, j: int| #[trigger]
        runs(batch, s, i) && #[trigger] runs(batch, x, j) && (s != x || i
            != j) implies cached_position_of_step(u, s, batch.requests@[s], at.1, i)
        != cached_position_of_step(u, x, batch.requests@[x], at.1, j) by {
        lemma_two_cells(p, at, on, batch, u, (s, i), (x, j));
    }
    reveal(cells_own);
    assert forall|s: int| 0 <= s < batch.requests@.len() implies at.1 * u.first_of(s) <= (
    #[trigger] batch.requests@[s]).old && batch.requests@[s].old + batch.requests@[s].count <= at.1
        * (u.first_of(s) + u.units@[s].len()) by {
        reveal(batch_fits_request_slots);
        assert(batched_request_fits_request_slot(p, at, on, batch, u, s));
        let q = on[s].0 as int;
        p.lemma_request_slot_cells(at.0, q);
        p.lemma_judged(q);
        lemma_mul_is_commutative(at.1, u.first_of(s));
        lemma_mul_is_commutative(at.1, u.first_of(s) + u.units@[s].len());
    }
}

/// **The promise for a store of pages**, with the store's numbers.
pub proof fn lemma_pages_owned(
    p: RequestSlotPages,
    at: (int, int),
    on: Seq<(usize, u64)>,
    batch: Batch,
    u: BatchPages,
    o: OwnedPages,
)
    requires
        batch_fits_request_slots(p, at, on, batch, u) && forall|s: int|
            s >= batch.requests@.len() ==> #[trigger] u.first_of(s) == 0,
        o.cells == at.1 && o.pages == p.stores().store(at.0).pool().pages() && o.pages_may_leave
            == (p.back(at.0) is Some),
        ways_whole(batch, at.1),
    ensures
        pages_owned(u, batch, o),
{
    lemma_cells_own(p, at, on, batch, u);
    reveal(batch_fits_request_slots);
    reveal(pages_owned);
    assert forall|s: int| 0 <= s < batch.requests@.len() implies #[trigger] request_cells_owned(
        u,
        batch,
        o,
        s,
    ) by {
        assert(at.1 * u.first_of(s) <= batch.requests@[s].old);
    }
    assert forall|s: int|
        s >= batch.requests@.len() || !o.pages_may_leave implies #[trigger] u.first_of(s) == 0 by {
        if 0 <= s < batch.requests@.len() {
            assert(batched_request_fits_request_slot(p, at, on, batch, u, s));
            p.lemma_request_slot_cells(at.0, on[s].0 as int);
        }
    }
}

} // verus!
