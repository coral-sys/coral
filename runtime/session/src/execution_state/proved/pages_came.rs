//! **A record that brings something back is what it says of itself** (`lemma_restore_fits`):
//! `RestoreContents` is what came, `copy_was_restored` says it of the engine before the call and
//! after it, and `says_what_came` is what the call shows.
//!
//! What this refuses: the record names another page than the one that came, or that page in another
//! store, or the page's steps one further on; or it leaves a state in the library's own stores and
//! says nothing of it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::{clauses::*, restored_by_record::*, copies_written::*};
#[cfg(verus_keep_ghost)]
use super::copies_kept::with_restore_applied;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::apart_rows::chain_true,
    control::prefix_cache::transfers::{
        copy_was_restored,
        took::{
            had_in, lemma_list_longer, lemma_new_of_row, lemma_page_came, lemma_row_of_page,
            record_names_page,
        },
    },
    page_restore::page_came,
    sources::has_new,
};
use coral_runtime_execution::session::control::{prefix_cache::transfers::RestoreContents, OpList};
use coral_runtime_request_state::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{input_edge, lemma_chain_low, lemma_chain_take};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restored_unit::by_number,
    page_copies::{says_page, CopyAt},
};
use vstd::prelude::*;

verus! {

/// **What the record says of itself is what came**: where its plan names a page by the record's
/// numbers, those numbers and names are that page's (`record_names_page`); where a page came, its
/// plan names a page of every cache of that page's store; and what it left in the library's own
/// stores is what its plan says there.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn says_what_came(
    z: CopiesKept,
    k: int,
    s: CopySaid,
    x: RequestSlotPages,
    c: RestoreContents,
) -> bool {
    &&& forall|a: AssertData, i: int, b: CopyAt|
        0 <= i < z.caches.len() && #[trigger] says_page(z.raw, s.plan, a, z.caches[i], b)
            ==> record_names_page(s, unit_of_cache(z, i), b, x, c)
    &&& forall|i: int|
        0 <= i < z.caches.len() && c.page_store == Some(unit_of_cache(z, i).store) ==> by_number(
            z.raw,
            s.plan,
            (#[trigger] z.caches[i]).layout.pool.0,
        )
    &&& forall|g: int| 0 <= g < z.histories.len() ==> #[trigger] (z.came)(s, g, left_there(z, k, g))
}

/// **The request slot's steps up to the end of what came**, which are all that the record names.
/// The request slot may already have further ones, in another store.
// verus-lint: allow(no-new-open-spec): the first steps of one list
pub(in crate::execution_state) open spec fn restored_steps(c: RestoreContents) -> Seq<StepId> {
    c.text.take(c.steps)
}

/// They are a chain of the run that ends with the step that was asked for.
pub(in crate::execution_state) proof fn lemma_came_chain<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
)
    requires
        copy_was_restored(old, now, c, record),
    ensures
        0 < c.steps <= c.text.len() && 0 < c.last < old.steps().step_graph().steps.len() && c.last
            <= u64::MAX,
        restored_steps(c).len() == c.steps && restored_steps(c).last() == StepId(c.last)
            && chain_true(old.steps().step_graph(), old.steps().schema(), restored_steps(c)),
{
    let (d, g, a, x) = (old.steps().step_graph(), old.steps().schema(), c.text, c.steps - 1);
    reveal(copy_was_restored);
    reveal(EngineHandle::goes_on_to);
    assert(chain_true(d, g, a) && a[x] == StepId(c.last) && a[x].0 <= u64::MAX);
    lemma_chain_take(d, a.last(), input_edge(g)->0, a, x);
    lemma_chain_low(d, a.last(), input_edge(g)->0, a, x);
    assert(restored_steps(c).last() == a[x]);
}

/// The number of steps that the request slot had in the store that the page came for is not
/// negative.
pub(in crate::execution_state) proof fn lemma_had_some<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
    g: int,
)
    requires
        copy_was_restored(old, now, c, record) && c.page_store == Some(g),
    ensures
        0 <= had_in(old.pages(), c.request_slot, g),
{
    let size = old.pages().sizes()[g] as int;
    lemma_row_of_page(old, now, c, record, g);
    vstd::arithmetic::mul::lemma_mul_nonnegative(
        had_in(old.pages(), c.request_slot, g) / size,
        size,
    );
}

/// **So the record brought back what its plan says** (`restored_by_record::restore_fits`), of the
/// session with the new pages in it.
pub(in crate::execution_state) proof fn lemma_restore_fits<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    c: RestoreContents,
    record: u64,
    said: CopySaid,
)
    requires
        copy_was_restored(old.handle, new.handle, c, record) && record == old.kinds@.len() + 1,
        says_what_came(
            with_restore_applied(old, new),
            old.kinds@.len() as int,
            said,
            old.handle.pages(),
            c,
        ),
    ensures
        restore_fits(with_restore_applied(old, new), old.kinds@.len() as int, said),
{
    let (z, n, x) = (with_restore_applied(old, new), old.kinds@.len() as int, old.handle.pages());
    lemma_list_longer(old.handle, new.handle, c, record);
    reveal(says_what_came);
    reveal(restore_fits);
    assert(took(z, n) == new.handle.taken()[record - 1]);
    assert forall|i: int|
        0 <= i < z.caches.len() && has_new(took(z, n), unit_of_cache(z, i).store) implies by_number(
        z.raw,
        said.plan,
        (#[trigger] z.caches[i]).layout.pool.0,
    ) by {
        lemma_new_of_row(old.handle, new.handle, c, record, unit_of_cache(z, i).store);
    }
    assert forall|a: AssertData, i: int, b: CopyAt|
        0 <= i < z.caches.len() && #[trigger] says_page(
            z.raw,
            said.plan,
            a,
            z.caches[i],
            b,
        ) implies exists|p: int| #[trigger]
        page_came(said, unit_of_cache(z, i), b, took(z, n), p) by {
        let u = unit_of_cache(z, i);
        lemma_page_came(old.handle, new.handle, c, record, said, u, b);
        assert(page_came(said, u, b, took(z, n), had_in(x, c.request_slot, u.store) / u.cells));
    }
}

} // verus!
