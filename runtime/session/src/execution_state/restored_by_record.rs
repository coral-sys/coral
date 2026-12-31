//! **What a record that copies back brought** (`restore_fits`), which the session keeps with what
//! the record copied (`copies_written::copy_fits`): the page that came, for the batched request
//! that the record took pages for; and what the record left in each store of the library's own, a
//! state for one.
//!
//! These are refused: a page that came for another batched request, into another place, or with its
//! steps one position off (`page_restore::page_came`); a record that took new steps while its plan
//! says nothing of some layer of their store; a state of another step, or in another unit
//! (`StorePlaced::came`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "ghost types, which only proofs read"
    )
)]
use super::copies_written::{CopiesKept, CopySaid};
#[cfg(verus_keep_ghost)]
use super::copies_written::copies_go_on;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{page_restore::page_came, sources::has_new};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::untouched;
use coral_runtime_table_checks::unit_restore::UnitStore;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::nothing_taken;
use coral_runtime_session_tables::{cells::InvocationCellAccess, origins::InvocationCellUse};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restored_unit::by_number,
    page_copies::{lemma_says_number, says_page, CopyAt},
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// What record `k` took of the pages; nothing, if the list ends before it.
pub(crate) open spec fn took(z: CopiesKept, k: int) -> InvocationCellUse {
    if k < z.taken.len() {
        z.taken[k]
    } else {
        nothing_taken(|g: int| 0)
    }
}

/// What record `k` left in store `g` of the library's own; nothing, before the store has it.
pub(crate) open spec fn left_there(z: CopiesKept, k: int, g: int) -> InvocationCellAccess {
    if k < z.histories[g].records.len() {
        z.histories[g].records[k]
    } else {
        untouched()
    }
}

/// The store of cache `i`, with the number of cached positions in a page of the cache.
pub(crate) open spec fn unit_of_cache(z: CopiesKept, i: int) -> UnitStore {
    UnitStore {
        store: z.chain[z.of[i]].0,
        units: z.chain[z.of[i]].1,
        cells: z.caches[i].rows_per_page,
    }
}

/// **What the record brought back.** Where its plan names a page of some value by the record's
/// numbers, that page came back for the request (`page_came`): the record has the one batched
/// request that says so. If a record took new steps in a store, its plan says so of every cache of
/// that store: a page comes back with all the layers of its store, and leaves the other stores as
/// they were. In each store of the library's own the record left what its plan says by those
/// numbers: a state in one, or nothing.
#[verifier::opaque]
pub(crate) open spec fn restore_fits(z: CopiesKept, k: int, s: CopySaid) -> bool {
    &&& forall|a: AssertData, i: int, b: CopyAt|
        0 <= i < z.caches.len() && #[trigger] says_page(z.raw, s.plan, a, z.caches[i], b)
            ==> exists|p: int| #[trigger] page_came(s, unit_of_cache(z, i), b, took(z, k), p)
    &&& forall|i: int|
        0 <= i < z.caches.len() && has_new(took(z, k), unit_of_cache(z, i).store) ==> by_number(
            z.raw,
            s.plan,
            (#[trigger] z.caches[i]).layout.pool.0,
        )
    &&& forall|g: int| 0 <= g < z.histories.len() ==> #[trigger] (z.came)(s, g, left_there(z, k, g))
}

/// Honest: **a page of store `g` alone came back**. The plan says it of each cache of that store
/// and of no other, and the record took steps in no other store: nothing is asked of a window's
/// layers where a page of the whole chat came, and none the other way round.
proof fn lemma_one_store_restored(z: CopiesKept, k: int, s: CopySaid, g: int, p: int)
    requires
        forall|i: int|
            0 <= i < z.caches.len() ==> by_number(
                z.raw,
                s.plan,
                (#[trigger] z.caches[i]).layout.pool.0,
            ) == (unit_of_cache(z, i).store == g),
        forall|a: AssertData, i: int, b: CopyAt|
            0 <= i < z.caches.len() && unit_of_cache(z, i).store == g && #[trigger] says_page(
                z.raw,
                s.plan,
                a,
                z.caches[i],
                b,
            ) ==> page_came(s, unit_of_cache(z, i), b, took(z, k), p),
        forall|h: int| h != g ==> !#[trigger] has_new(took(z, k), h),
        forall|h: int|
            0 <= h < z.histories.len() ==> #[trigger] (z.came)(s, h, left_there(z, k, h)),
    ensures
        restore_fits(z, k, s),
{
    reveal(restore_fits);
    assert forall|a: AssertData, i: int, b: CopyAt|
        0 <= i < z.caches.len() && #[trigger] says_page(
            z.raw,
            s.plan,
            a,
            z.caches[i],
            b,
        ) implies exists|p: int| #[trigger] page_came(s, unit_of_cache(z, i), b, took(z, k), p) by {
        lemma_says_number(z.raw, s.plan, a, z.caches[i], b);
        assert(by_number(z.raw, s.plan, z.caches[i].layout.pool.0));
        assert(page_came(s, unit_of_cache(z, i), b, took(z, k), p));
    }
}

/// Lying: **one record says that every store has the steps**, and its plan brought no page of cache
/// `i`'s store. A later batched request would read a window's cell and be told that the whole
/// chat's copy wrote it.
proof fn lemma_all_stores_refused(z: CopiesKept, k: int, s: CopySaid, i: int)
    requires
        0 <= i < z.caches.len() && has_new(took(z, k), unit_of_cache(z, i).store),
        !by_number(z.raw, s.plan, z.caches[i].layout.pool.0),
    ensures
        !restore_fits(z, k, s),
{
    reveal(restore_fits);
}

/// **A call only adds records, so what a copy brought back stays.** `left_there`: a record that
/// goes only now leaves in the stores what was said of it.
pub(crate) proof fn lemma_back_goes_on(a: CopiesKept, b: CopiesKept, k: int, s: CopySaid)
    requires
        copies_go_on(a, b) && restore_fits(a, k, s),
        0 <= k <= a.kinds.len() && (k < a.kinds.len() || b.taken == a.taken),
        forall|g: int|
            0 <= g < a.histories.len() ==> #[trigger] left_there(b, k, g) == left_there(a, k, g),
    ensures
        restore_fits(b, k, s),
{
    reveal(copies_go_on);
    reveal(restore_fits);
    // The record took what it took before, or it had no batched request and still has none.
    assert(took(a, k) == took(b, k) || took(a, k).requests.len() == 0 && took(b, k).requests.len()
        == 0);
    assert forall|g: int| #[trigger] has_new(took(b, k), g) == has_new(took(a, k), g) by {
        reveal(has_new);
    }
    assert forall|g: int| 0 <= g < b.histories.len() implies #[trigger] (b.came)(
        s,
        g,
        left_there(b, k, g),
    ) by {
        assert((a.came)(s, g, left_there(a, k, g)));
    }
    assert forall|v: AssertData, i: int, c: CopyAt|
        0 <= i < b.caches.len() && #[trigger] says_page(
            b.raw,
            s.plan,
            v,
            b.caches[i],
            c,
        ) implies exists|p: int| #[trigger] page_came(s, unit_of_cache(b, i), c, took(b, k), p) by {
        assert(says_page(a.raw, s.plan, v, a.caches[i], c));
        let p = choose|p: int| #[trigger] page_came(s, unit_of_cache(a, i), c, took(a, k), p);
        assert(took(a, k).requests.len() == 1) by {
            reveal(page_came);
        }
        assert(page_came(s, unit_of_cache(b, i), c, took(b, k), p));
    }
}

} // verus!
