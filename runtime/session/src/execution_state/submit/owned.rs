//! **What the request slots promise of a step's batched requests** ([`lemma_rows_owned`]): no two
//! steps write one cell, and each batched request has a unit of its own. The step's writer relies
//! on it and looks at no page and no unit (`coral_runtime_table_checks::staged_facts::owned_rows`).
//!
//! With it go the stores' sizes, which the writer compares with its plan's. The engine's handle has
//! them since its startup (`EngineHandle::owned_sizes`), so no step makes a list of them.
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::states_by_request_slot::{
    batch_in_request_slots, lemma_batch_in_request_slots, untouched::rows_named,
};
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
#[cfg(verus_keep_ghost)]
use super::cells::{request_slot_pages_listed, request_slots_paged};
#[cfg(verus_keep_ghost)]
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use super::ready::Looked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::build::{step_owned, StepInvocationInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_owned_step;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    apart_rows::{
        new_steps_of, no_intermediate_states, batched_request_in_request_slot,
        batched_requests_in_request_slots, steps_before_state, intermediate_states_fit,
        whole_pages, state_after_whole_pages,
    },
    rows::InvocationPart,
    writes::{ready, ResolvedBatchedRequests},
};
use coral_runtime_execution::session::control::{EngineHandle, OpList};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{frame_names::BatchedRequest, frame_names::told::same_rows};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::{intermediate_offset_nat, BatchEntry},
    request_cells::{
        units_given::requests_in_distinct_request_slots, RequestSlotSteps, RequestSlotPages,
    },
    staged_facts::{
        cells_given::{
            lemma_pages_owned, batched_request_fits_request_slot, batch_fits_request_slots,
        },
        owned_rows::{pages_owned, batch_owned, store_owned, ways_whole},
        record_cells::BatchPages,
        record_keys::InvocationKeys,
        record_states::SpecUnitWords,
        rows_most::most_of,
        written::ways::steps_before_intermediate_state,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    batch_named, each_has_units, keeps_in, own_units_apart, part_of, RequestStores,
};
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// These are the sizes of the handle's stores of pages (`EngineHandle::owned_sizes`).
// verus-lint: allow(no-new-open-spec): what the handle says of its list, in one word
pub(super) open(super) spec fn pages_sized<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    o: Seq<OwnedPages>,
) -> bool {
    o.len() == h.chain_stores().len() && forall|e: int|
        0 <= e < o.len() ==> {
            let s = h.chain_stores()[e];
            (#[trigger] o[e]).cells == s.size && o[e].pages == s.units && o[e].pages_may_leave == (
            h.pages().back(s.store.0 as int) is Some)
        }
}

/// **The units that the store's actions `actions` name are the batched requests' own**, in each
/// store that the plan has. `keeps`: which those are.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn state_words_match_batch<
    S: RequestStores,
>(actions: S::Actions, keeps: Seq<Option<u32>>, batch: Batch, units: int) -> bool {
    forall|g: int|
        0 <= g < keeps.len() && g < S::words_of(actions).len() && (#[trigger] keeps[g]) is Some
            ==> store_owned(S::words_of(actions)[g], batch, units)
}

/// How many units the request slots promise the batched requests of a step for their states.
/// `each`: they leave a state after each of their steps, and nothing is promised of such units, so
/// the answer is 0.
fn units_promised<O: OpList, R: StepRule<O>>(h: &EngineHandle<O, R>, each: bool) -> (n: usize)
    requires
        h.inv(),
    ensures
        n > 0 ==> !each && (h.pages().stores().units() matches Some(u) && n == u.units()),
{
    proof {
        h.lemma_pages();
    }
    let p = h.pages_ref();
    if !each && p.keeps_states() {
        p.unit_count()
    } else {
        0
    }
}

/// **What the stores promise of their own units is what the check of a block asks**, where each
/// store of the plan has `n` units.
proof fn lemma_managed_units<S: RequestStores>(
    actions: S::Actions,
    keeps: Seq<Option<u32>>,
    batch: Batch,
    units: Seq<nat>,
    n: nat,
)
    requires
        own_units_apart::<S>(actions, keeps, batch, units) && each_has_units(keeps, units, n),
    ensures
        state_words_match_batch::<S>(actions, keeps, batch, n as int),
{
    reveal(own_units_apart);
    reveal(each_has_units);
    reveal(state_words_match_batch);
    assert forall|g: int|
        0 <= g < keeps.len() && g < S::words_of(actions).len() && (
        #[trigger] keeps[g]) is Some implies store_owned(
        S::words_of(actions)[g],
        batch,
        n as int,
    ) by {
        assert(keeps_in(keeps, g as nat) == Some(1u32));
    }
}

/// **The mid-prompt states that the batched requests leave stand after whole pages of store `e`.**
/// In any other record they leave none.
proof fn lemma_ways_whole<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    of: (Seq<InvocationPart>, ResolvedBatchedRequests, Seq<BatchedRequestEnds>, Batch),
    e: int,
)
    requires
        h.inv() && of.0.len() > 0 && ready(h, of.0, of.1) && batch_as(
            h.steps(),
            of.0,
            of.1.requests@,
            of.2,
            of.3,
        ) && 0 <= e < h.pages().sizes().len() && 0 < h.pages().sizes()[e],
    ensures
        ways_whole(of.3, h.pages().sizes()[e] as int),
{
    let (parts, x, ends, batch) = of;
    let (xs, size) = (x.requests@, h.pages().sizes()[e] as int);
    lemma_batch_in_request_slots(h, parts, x, ends, batch);
    batch.lemma_batch();
    assert(batch.requests@.len() == xs.len()) by {
        reveal(batch_in_request_slots);
    }
    if let Some(w) = x.request_slots.intermediate_states {
        assert(whole_pages(h.pages(), xs)) by {
            reveal(intermediate_states_fit);
        }
    }
    assert forall|b: int|
        0 <= b < batch.requests@.len() implies #[trigger] steps_before_intermediate_state(batch, b)
        % size == 0 by {
        assert(batch.den()[b].way == intermediate_offset_nat(xs[b].steps_before_state)
            && batch.den()[b].way == intermediate_offset_nat(batch.requests@[b].way)) by {
            reveal(batch_in_request_slots);
        }
        assert(steps_before_intermediate_state(batch, b) == steps_before_state(xs[b]));
        if x.request_slots.intermediate_states is Some {
            reveal(whole_pages);
            assert(state_after_whole_pages(xs[b], size));
        } else {
            reveal(no_intermediate_states);
            vstd::arithmetic::div_mod::lemma_small_mod(0nat, size as nat);
        }
    }
    reveal(ways_whole);
}

/// Two batched requests of a record that is ready have two request slots.
pub(super) proof fn lemma_request_slots_apart<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
)
    requires
        ready(h, parts, x),
    ensures
        requests_in_distinct_request_slots(x.request_slots.slots_and_last_steps@),
{
    reveal(batched_requests_in_request_slots);
    reveal(requests_in_distinct_request_slots);
}

/// Batched request `i` goes on after its request slot's last step.
proof fn lemma_batched_request_follows_request<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    parts: Seq<InvocationPart>,
    x: ResolvedBatchedRequests,
    ends: Seq<BatchedRequestEnds>,
    batch: Batch,
    i: int,
)
    requires
        h.inv() && parts.len() > 0 && ready(h, parts, x) && batch_as(
            h.steps(),
            parts,
            x.requests@,
            ends,
            batch,
        ) && 0 <= i < x.request_slots.slots_and_last_steps@.len(),
    ensures
        batch.requests@.len() == x.request_slots.slots_and_last_steps@.len() == x.requests@.len(),
        batch.requests@[i].old == h.pages().chain(
            x.request_slots.slots_and_last_steps@[i].0 as int,
        ).len() && batch.requests@[i].count == x.requests@[i].steps.count,
{
    lemma_batch_in_request_slots(h, parts, x, ends, batch);
    batch.lemma_batch();
    let (on, xs, r) = (x.request_slots.slots_and_last_steps@, x.requests@, batch.requests@[i]);
    assert(batch.den().len() == on.len() && xs.len() == on.len() && batch.den()[i].chain
        == h.pages().chain(on[i].0 as int) + new_steps_of(xs[i].steps) && batch.den()[i].count
        == xs[i].steps.count) by {
        reveal(batch_in_request_slots);
    }
    assert(r.chain@.len() == r.old + r.count) by {
        assert(batch.wf()) by {
            reveal(batch_as);
        }
        reveal(Batch::wf);
        assert(r.wf());
        reveal(BatchEntry::wf);
    }
}

/// The request slot of a batched request has room for it in store `e` of the pages, whose pages
/// have `size` cells.
proof fn lemma_batched_request_room(
    p: RequestSlotPages,
    e: int,
    size: int,
    q: int,
    new: Seq<StepId>,
)
    requires
        p.has_room(RequestSlotSteps { request_slot: q, new }) && 0 <= q && 0 <= e
            < p.stores().count() && size == p.sizes()[e] && 0 < size,
    ensures
        q < p.stores().request_slot_holders().len() && p.stores().request_slot_holders()[q] is Some
            && !p.moved(q) && p.chain(q).len() + new.len() <= (p.first(e, q) + p.stores().store(
            e,
        ).list(q).len()) * size,
{
    reveal(RequestSlotPages::has_room);
    let s = p.stores().store(e);
    assert(0 < p.sizes()[e]);
}

/// Batched request `i` fits its request slot, in the store that `at` names, whose lists are `u`.
proof fn lemma_batched_request_in_request_slot<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    of: (Seq<InvocationPart>, ResolvedBatchedRequests, Seq<BatchedRequestEnds>, Batch),
    at: (int, int),
    u: BatchPages,
    i: int,
)
    requires
        h.inv() && of.0.len() > 0 && ready(h, of.0, of.1) && batch_as(
            h.steps(),
            of.0,
            of.1.requests@,
            of.2,
            of.3,
        ) && 0 <= i < of.1.request_slots.slots_and_last_steps@.len(),
        0 <= at.0 < h.pages().stores().count() && at.1 == h.pages().sizes()[at.0] && 0 < at.1
            && request_slot_pages_listed(
            h.pages(),
            at.0,
            of.1.request_slots.slots_and_last_steps@,
            u,
        ),
    ensures
        batched_request_fits_request_slot(
            h.pages(),
            at,
            of.1.request_slots.slots_and_last_steps@,
            of.3,
            u,
            i,
        ),
{
    let (parts, x, ends, batch) = of;
    let (p, on, xs) = (h.pages(), x.request_slots.slots_and_last_steps@, x.requests@);
    lemma_batched_request_follows_request(h, parts, x, ends, batch, i);
    let (q, new) = (on[i].0 as int, new_steps_of(xs[i].steps));
    assert(p.has_room(RequestSlotSteps { request_slot: q, new })) by {
        reveal(batched_requests_in_request_slots);
        assert(batched_request_in_request_slot(
            p,
            h.steps(),
            parts[i],
            xs[i],
            on[i],
            x.request_slots.counts@[i],
        ));
    }
    lemma_batched_request_room(p, at.0, at.1, q, new);
    assert(u.units@[i] == p.stores().store(at.0).list(q) && u.first_of(i) == p.first(at.0, q)) by {
        reveal(request_slot_pages_listed);
    }
}

/// The batched requests fit their request slots, in store `e`.
proof fn lemma_batched_requests_in_request_slots<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    of: (Seq<InvocationPart>, ResolvedBatchedRequests, Seq<BatchedRequestEnds>, Batch),
    pages: Seq<BatchPages>,
    e: int,
)
    requires
        h.inv() && of.0.len() > 0 && ready(h, of.0, of.1) && batch_as(
            h.steps(),
            of.0,
            of.1.requests@,
            of.2,
            of.3,
        ) && request_slots_paged(h, of.1.request_slots.slots_and_last_steps@, pages) && 0 <= e
            < pages.len(),
    ensures
        batch_fits_request_slots(
            h.pages(),
            (h.chain_stores()[e].store.0 as int, h.chain_stores()[e].size as int),
            of.1.request_slots.slots_and_last_steps@,
            of.3,
            pages[e],
        ),
        forall|s: int| s >= of.3.requests@.len() ==> #[trigger] pages[e].first_of(s) == 0,
{
    let (parts, x, ends, batch) = of;
    let (p, on, u) = (h.pages(), x.request_slots.slots_and_last_steps@, pages[e]);
    assert(pages.len() == h.chain_stores().len() && request_slot_pages_listed(
        p,
        h.chain_stores()[e].store.0 as int,
        on,
        u,
    )) by {
        reveal(request_slots_paged);
    }
    let at = (h.chain_stores()[e].store.0 as int, h.chain_stores()[e].size as int);
    h.lemma_pages();
    h.lemma_stores();
    assert(on.len() == parts.len() == batch.requests@.len()) by {
        h.lemma_request_slot_per_batched_request(parts, x);
        lemma_batched_request_follows_request(h, parts, x, ends, batch, 0);
    }
    assert forall|i: int| 0 <= i < on.len() implies #[trigger] batched_request_fits_request_slot(
        p,
        at,
        on,
        batch,
        u,
        i,
    ) by {
        lemma_batched_request_in_request_slot(h, of, at, u, i);
    }
    assert(on.len() <= u.units@.len() && forall|s: int|
        s >= on.len() ==> #[trigger] u.first_of(s) == 0) by {
        reveal(request_slot_pages_listed);
    }
    lemma_request_slots_apart(h, parts, x);
    assert(forall|a: int, b: int|
        0 <= a < b < on.len() ==> (#[trigger] on[a]).0 != (#[trigger] on[b]).0) by {
        reveal(requests_in_distinct_request_slots);
    }
    reveal(batch_fits_request_slots);
}

/// **The promise for the step's batched requests.** `keeps`: the stores that the plan has; `stock`:
/// how many units each has.
pub(super) proof fn lemma_rows_owned<S: RequestStores, O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    of: (Seq<InvocationPart>, ResolvedBatchedRequests, Seq<BatchedRequestEnds>, Batch),
    pages: Seq<BatchPages>,
    actions: S::Actions,
    keeps: Seq<Option<u32>>,
    stock: Seq<nat>,
    o: OwnedStores,
)
    requires
        h.inv() && of.0.len() > 0 && ready(h, of.0, of.1) && batch_as(
            h.steps(),
            of.0,
            of.1.requests@,
            of.2,
            of.3,
        ) && request_slots_paged(h, of.1.request_slots.slots_and_last_steps@, pages),
        pages_sized(h, o.pages@),
        o.units > 0 ==> state_words_match_batch::<S>(actions, keeps, of.3, o.units as int)
            && rows_named::<S>(actions, of.3.den(), keeps, stock),
    ensures
        batch_owned(of.3, pages, S::words_of(actions), o),
{
    let (parts, x, ends, batch) = of;
    assert(o.pages@.len() == pages.len()) by {
        reveal(request_slots_paged);
    }
    assert forall|e: int| 0 <= e < pages.len() implies pages_owned(
        #[trigger] pages[e],
        batch,
        o.pages@[e],
    ) by {
        lemma_batched_requests_in_request_slots(h, of, pages, e);
        h.lemma_pages();
        let s = h.chain_stores()[e];
        h.lemma_stores();
        lemma_ways_whole(h, of, s.store.0 as int);
        lemma_pages_owned(
            h.pages(),
            (s.store.0 as int, s.size as int),
            x.request_slots.slots_and_last_steps@,
            batch,
            pages[e],
            o.pages@[e],
        );
    }
    let words: Seq<SpecUnitWords> = S::words_of(actions);
    if o.units > 0 {
        // In a store that the plan does not have, there is no action.
        assert forall|g: int|
            0 <= g < words.len() && (#[trigger] words[g]).reads.len() > 0 implies store_owned(
            words[g],
            batch,
            o.units as int,
        ) by {
            reveal(rows_named);
            reveal(same_rows);
            reveal(batch_named);
            reveal(state_words_match_batch);
            let a = choose|a: Seq<BatchedRequest>| #[trigger]
                batch_named::<S>(actions, a, keeps, stock) && same_rows(a, batch.den());
            assert(words[g].reads.len() == part_of(a, keeps, g as nat).len());
            assert(words[g].reads.len() == part_of(batch.den(), keeps, g as nat).len());
            assert(keeps[g] is Some);
        }
    }
    reveal(batch_owned);
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// **The promise for the batched requests of a record that is ready.** `actions`: what it does
    /// in the library's own stores, `words`: the same as the kernels are told it; `o`: the stores'
    /// sizes.
    pub(super) proof fn lemma_step_owned(
        &self,
        of: (Seq<InvocationPart<'_>>, ResolvedBatchedRequests, Seq<BatchedRequestEnds>, Batch),
        pages: Seq<BatchPages>,
        actions: <DriverListOf<L> as StoreDrivers>::Actions,
        words: Seq<SpecUnitWords>,
        plan: usize,
        o: OwnedStores,
    )
        requires
            self.holds() && of.0.len() > 0 && ready(self.handle, of.0, of.1) && batch_as(
                self.handle.steps(),
                of.0,
                of.1.requests@,
                of.2,
                of.3,
            ) && request_slots_paged(self.handle, of.1.request_slots.slots_and_last_steps@, pages),
            words == <DriverListOf<L> as RequestStores>::words_of(actions) && rows_named::<
                DriverListOf<L>,
            >(actions, of.3.den(), self.own.keeps(plan as int), self.own.drivers().units()),
            pages_sized(self.handle, o.pages@),
            o.units > 0 ==> state_words_match_batch::<DriverListOf<L>>(
                actions,
                self.own.keeps(plan as int),
                of.3,
                o.units as int,
            ),
        ensures
            batch_owned(of.3, pages, words, o),
    {
        self.lemma_engine_inv();
        lemma_rows_owned::<DriverListOf<L>, L::Ops, R>(
            self.handle,
            of,
            pages,
            actions,
            self.own.keeps(plan as int),
            self.own.drivers().units(),
            o,
        );
    }

    /// **How many units the stores promise the batched requests of a record of plan `plan` for
    /// their states**, or 0 where nothing is promised. Who gives out the units says how many there
    /// are, and that no two batched requests share one: the request slots, or the plan's own store.
    /// `each`: the requests leave a state after each of their steps. `one`: the record is of one
    /// request and its stores were asked about no batch, so nothing is known of `batch`. `own`:
    /// what the record does in the library's own stores.
    pub(super) fn promised_units(
        &self,
        plan: usize,
        each: bool,
        one: bool,
        Ghost(own): Ghost<<DriverListOf<L> as StoreDrivers>::Actions>,
        Ghost(batch): Ghost<Batch>,
    ) -> (n: usize)
        requires
            self.holds(),
            !each ==> (self.handle.pages().stores().units() matches Some(u)
                ==> state_words_match_batch::<DriverListOf<L>>(
                own,
                self.own.keeps(plan as int),
                batch,
                u.units() as int,
            )),
            !one ==> self.handle.pages().stores().units() is None ==> own_units_apart::<
                DriverListOf<L>,
            >(own, self.own.keeps(plan as int), batch, self.own.drivers().units()),
        ensures
            !one && n > 0 ==> state_words_match_batch::<DriverListOf<L>>(
                own,
                self.own.keeps(plan as int),
                batch,
                n as int,
            ),
    {
        proof {
            self.lemma_engine_inv();
        }
        if self.handle.pages_ref().keeps_states() {
            units_promised(&self.handle, each)
        } else {
            let n = self.own.managed_units(plan);
            proof {
                if !one && n > 0 {
                    lemma_managed_units::<DriverListOf<L>>(
                        own,
                        self.own.keeps(plan as int),
                        batch,
                        self.own.drivers().units(),
                        n as nat,
                    );
                }
            }
            n
        }
    }

    /// **The promise for the step that `build` makes** of a record that was looked up, whose
    /// numbers are the batch's. A record of a single request has no batch, and promises nothing.
    pub(super) proof fn lemma_built_owned(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        batch: Batch,
        actions: <DriverListOf<L> as StoreDrivers>::Actions,
        step: StepInvocationInputs,
    )
        requires
            self.holds() && self.looked_right(plan, parts, v) && batch_as(
                self.handle.steps(),
                parts,
                v.x.requests@,
                v.ends@,
                batch,
            ) && request_slots_paged(
                self.handle,
                v.x.request_slots.slots_and_last_steps@,
                step.pages@,
            ),
            step.words.den() == <DriverListOf<L> as RequestStores>::words_of(actions),
            v.one is None ==> *step.keys == InvocationKeys::Tokens(&batch) && rows_named::<
                DriverListOf<L>,
            >(actions, batch.den(), self.own.keeps(plan as int), self.own.drivers().units()),
            v.one is Some ==> !(*step.keys is Tokens),
            most_of(step.batch_limits, batch),
            pages_sized(self.handle, step.owned.pages@),
            v.one is None && step.owned.units > 0 ==> state_words_match_batch::<DriverListOf<L>>(
                actions,
                self.own.keeps(plan as int),
                batch,
                step.owned.units as int,
            ),
        ensures
            step_owned(step),
    {
        self.lemma_block_looked(plan, parts, v);
        self.lemma_rows_ready(plan, parts, v);
        if v.one is None {
            self.lemma_step_owned(
                (parts, v.x, v.ends@, batch),
                step.pages@,
                actions,
                step.words.den(),
                plan,
                step.owned,
            );
        }
        lemma_owned_step(step);
    }
}

} // verus!
