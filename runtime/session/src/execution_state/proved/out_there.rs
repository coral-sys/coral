//! **The offloaded pages are the request's** (`lemma_pages_there`, `lemma_state_there`): what the
//! engine says of what `choose_offload` chose (`offload_list_valid`) is what a record that copies
//! asks (`copied_request_there`). And after the record, a page that it copied ends at the step that
//! was given when the page was chosen (`lemma_page_filled`), so its place in the host's memory gets
//! that word.
//!
//! What this refuses: a place whose word names the record before the one that filled it; a page
//! under the number of the page after it.
use super::super::*;
use super::super::copies::{CopiedFrom, CopiedPage};
#[cfg(verus_keep_ghost)]
use super::super::{
    copies::{copy_listed, ints_written},
    copies_filled::{ends_at, filled_by_copy},
    copies_written::{said_of, CopiesKept},
};
use super::copies_fit::RequestShown;
#[cfg(verus_keep_ghost)]
use super::{
    request_named::lemma_request_named,
    copies_fit::{copied_request_there, lemma_page_ints},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{
        apart_rows::chain_true,
        prefix_cache::transfers::{FilledBy, RequestTextPages},
    },
    path::open::{
        copies::{CopyPlanContext, CopyPlans},
        copies_say::lemma_copy_numbers,
    },
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{frame_names::BatchedRequest, store_driver::unit_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    states::{state_cells, RecurrentStatePool},
    states_seen::units_since,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{
    older_steps_held, StoreCell, CellContents, InvocationCellUse, BatchedRequestChain,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::copy_numbers::numbers_of;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_bound},
    mul::lemma_mul_is_commutative,
};
use vstd::prelude::*;

verus! {

/// Where the request has its pages: one batched request, in each store along its own path. `sizes`:
/// the cells of a page, by store.
spec fn request_page_placement(w: RequestTextPages, sizes: Seq<nat>) -> InvocationCellUse {
    InvocationCellUse {
        requests: seq![BatchedRequestChain { chain: w.chain, old: w.chain.len() }],
        unit: |g: int, s: int, p: int|
            if s == 0 {
                match (w.way)(g, p) {
                    Some(device_place) => device_place as int,
                    None => -1,
                }
            } else {
                -1
            },
        cells: |g: int| sizes[g] as int,
        is_copy: false,
        leaves: true,
    }
}

/// The cells of the request's pages in store `g` hold its steps.
proof fn lemma_row_held(held: CellContents, sizes: Seq<nat>, w: RequestTextPages, g: int)
    requires
        w.pages_held(held, sizes),
    ensures
        older_steps_held(held, request_page_placement(w, sizes), g),
{
    let t = request_page_placement(w, sizes);
    reveal(older_steps_held);
    assert forall|s: int, i: int, at: StoreCell|
        0 <= s < t.requests.len() && 0 <= i < t.requests[s].old && at.store == g
            && #[trigger] t.lies(s, i, at) implies (held(at) is Some && t.requests[s].chain[i]
        == StepId(held(at)->0 as nat)) by {
        let size = sizes[g] as int;
        lemma_fundamental_div_mod(i, size);
        lemma_mod_bound(i, size);
        lemma_mul_is_commutative(size, i / size);
        w.lemma_cell(held, sizes, g, i / size, i % size);
        assert(at == StoreCell { store: g, unit: (w.way)(g, i / size)->0 as int, cell: i % size });
    }
}

/// **The pages of request `w` in store `e` of the chain's stores, each at its place, are what a
/// record that copies pages out of that store asks.**
pub(in crate::execution_state) proof fn lemma_pages_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: RequestTextPages,
    b: Batch,
    e: usize,
    pages: Seq<CopiedPage>,
) -> (request: RequestShown)
    requires
        s.holds() && w.right(s.handle.steps(), s.handle.pages()) && e
            < s.handle.chain_stores().len() && s.handle.steps().schema().values@.len() == 0,
        b.wf() && b.den() == seq![BatchedRequest { chain: w.chain, first: 0, count: 0, way: None }]
            && b.held@ == Map::<(nat, nat), StepId>::empty(),
        ({
            let k = s.handle.chain_stores()[e as int].store.0 as int;
            forall|i: int|
                0 <= i < pages.len() ==> (w.way)(k, (#[trigger] pages[i]).page as int) == Some(
                    pages[i].device_place,
                ) && pages[i].device_place < s.handle.pages().stores().store(k).pool().pages()
        }),
    ensures
        request.batch == b && copied_request_there(
            s,
            CopiedFrom::Pages { store: e },
            pages,
            request,
        ),
{
    let (x, c) = (s.handle.pages(), s.handle.chain_stores()[e as int]);
    let (k, held, sizes) = (c.store.0 as int, x.log().held, x.sizes());
    let request = RequestShown { batch: b, held, lies: request_page_placement(w, sizes) };
    s.lemma_engine_inv();
    s.handle.lemma_pages();
    x.lemma_parts();
    assert(s.state_holds() && chain_true(
        s.handle.steps().step_graph(),
        s.handle.steps().schema(),
        w.chain,
    ) && 0 < w.chain.last().0) by {
        reveal(RequestTextPages::right);
    }
    lemma_request_named(s, w.chain, b);
    assert(c.size == sizes[k] && c.units == x.stores().store(k).pool().pages());
    reveal(RequestTextPages::right);
    lemma_row_held(held, sizes, w, k);
    assert forall|i: int| 0 <= i < pages.len() implies (#[trigger] pages[i]).device_place == (
    request.lies.unit)(k, 0, pages[i].page as int) && pages[i].device_place < c.units && (
    pages[i].page + 1) * c.size <= w.chain.len() by {
        reveal(RequestTextPages::pages_held);
    }
    reveal(copied_request_there);
    request
}

/// **The state after a step of the request is what a record that copies a state asks**: the
/// session's own store saw it, since the units hold no state that it did not see.
pub(in crate::execution_state) proof fn lemma_state_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: RequestTextPages,
    b: Batch,
    pages: Seq<CopiedPage>,
    step: u64,
) -> (request: RequestShown)
    requires
        s.holds() && w.right(s.handle.steps(), s.handle.pages()) && units_since(
            s.recurrent_states.seen(),
            s.handle.pages().units(),
        ) && s.handle.steps().schema().values@.len() == 0,
        b.wf() && b.den() == seq![BatchedRequest { chain: w.chain, first: 0, count: 0, way: None }]
            && b.held@ == Map::<(nat, nat), StepId>::empty(),
        pages.len() == 1 && w.state_at(
            s.handle.pages(),
            pages[0].page as int,
            pages[0].device_place,
            step,
        ),
    ensures
        request.batch == b && copied_request_there(s, CopiedFrom::States, pages, request),
{
    let request = RequestShown {
        batch: b,
        held: s.handle.pages().log().held,
        lies: request_page_placement(w, Seq::empty()),
    };
    assert(s.state_holds() && chain_true(
        s.handle.steps().step_graph(),
        s.handle.steps().schema(),
        w.chain,
    ) && 0 < w.chain.last().0) by {
        reveal(RequestTextPages::right);
    }
    lemma_request_named(s, w.chain, b);
    reveal(units_since);
    reveal(RecurrentStatePool::no_state_new);
    let (u, now, device_place) = (
        s.recurrent_states.seen()->0,
        s.handle.pages().units()->0,
        pages[0].device_place as int,
    );
    assert(now.state_in(device_place) is Some);
    assert(u.state_in(device_place) == Some(step as nat));
    assert(state_cells(u)(unit_of(device_place)) == Some(step));
    reveal(copied_request_there);
    request
}

/// Kind `k` of the places is that of what a record copies out of `from`: the number of the store
/// with that block table, or, after all of them, that of the states.
// verus-lint: allow(no-new-open-spec): one number by two cases
pub(in crate::execution_state) open spec fn of_kind(
    x: CopyPlanContext,
    from: CopiedFrom,
    k: int,
) -> bool {
    match from {
        CopiedFrom::Pages { store } => 0 <= k < x.tables.len() && x.tables[k] == Some(store as int),
        CopiedFrom::States => k == x.tables.len(),
    }
}

/// **What the record says of page `j` is what its place is told**: the record is on the list, and
/// by its own integers that page ends at the step `step`. `of`: as in `copy_listed`.
pub(in crate::execution_state) proof fn lemma_page_filled(
    z: CopiesKept,
    copying: CopyPlans,
    of: (CopiedFrom, int),
    pages: Seq<CopiedPage>,
    request: RequestShown,
    k: int,
    by: FilledBy,
)
    requires
        copy_listed(z, copying, by.record as int, by.plan as int, of, pages, request) && of_kind(
            copying.over(),
            of.0,
            k,
        ),
        request.batch.den().len() == 1 && by.page_index < pages.len(),
        ({
            let (chain, p) = (
                request.batch.den()[0].chain,
                pages[by.page_index as int].page as int,
            );
            (p + 1) * of.1 <= chain.len() && chain[(p + 1) * of.1 - 1] == StepId(by.step as nat)
        }),
    ensures
        filled_by_copy(z, copying, k, by),
{
    reveal(copy_listed);
    reveal(filled_by_copy);
    let (r, c, j) = (by.record as int, copying.plans()[by.plan as int]->0, by.page_index as int);
    let ints = choose|ints: Seq<i64>| #[trigger]
        ints_written(c.numbers, c.rest@, pages, ints) && z.records[r].args.ints == ints_den(ints);
    lemma_copy_numbers(copying.over(), by.plan as int, c);
    reveal(numbers_of);
    assert(pages.len() == c.numbers.pages@.len()) by {
        reveal(ints_written);
    }
    assert(ints.len() == c.rest@.len()) by {
        reveal(ints_written);
    }
    lemma_page_ints(c.numbers, c.rest@, pages, ints, j);
    assert(c.rest@.len() == z.raw.plans@[by.plan as int].frame.params@.len());
    let (chain, p) = (request.batch.den()[0].chain, pages[j].page as int);
    assert(ends_at(
        chain,
        said_of(z.records[r]).ints[ParamId(c.numbers.pages@[j].first as nat)],
        c.numbers.rows as int,
        p,
        StepId(by.step as nat),
    ));
}

} // verus!
