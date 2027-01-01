//! **A record whose batched requests leave no state** (`EngineHandle::record_without_states`), as a
//! prompt's where the states follow rounds. Its plan has no store of states, so it touches none of
//! the library's own stores and is skipped there, as a load is (`StoresWithHistories::skip`). The
//! stores follow what they followed, and the launch moves no unit ([`lemma_none_units_followed`]).
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::keeps_none;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    states::units_stand,
    states_seen::lemma_stamps_twice,
    states_stamped::{lemma_stamped_on, lemma_untouched_names_no_unit},
};

verus! {

/// **After such a record the store has what the units hold**, which is what they held. `units`: as
/// the store saw them last, before the record and after it; `ends`: the numbers of the next step
/// before the record and after it, and the record's own and one more.
pub(super) proof fn lemma_none_units_followed<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    units: (RecurrentStatePool, RecurrentStatePool, RecurrentStatePool),
    there: StatesStoreHalf,
    ends: (nat, nat, u64),
)
    requires
        there.seen() == Some(units.2) && units_stand(Some(units.1), Some(units.2), -1),
        stores.0.follows(state_cells(units.1)) && states_below(units.1, ends.0) && ends.0 <= ends.1,
        stores_went(stores.0, stores.1, None),
        recorded_words_stamped::<S>(stores.0.recorded_actions(), units.0) && stamps_rise(
            units.0,
            units.1,
        ) && units.1.units() == units.0.units(),
        store_words_extended(stores.0, stores.1, None, ends.2),
    ensures
        own_followed(stores.1, there, there.name(), ends.1),
{
    let (seen, u, v) = units;
    assert(v.units() == u.units() && stamps_rise(u, v)) by {
        reveal(RecurrentStatePool::unchanged_except);
        reveal(stamps_rise);
    }
    lemma_states_stay(u, v, ends.0);
    stores.1.lemma_follows(state_cells(u), state_cells(v));
    assert(states_below(v, ends.1)) by {
        reveal(states_below);
    }
    let (a, b) = (stores.0.recorded_actions(), stores.1.recorded_actions());
    lemma_stamps_twice(seen, u, v);
    lemma_untouched_names_no_unit::<S>();
    assert(a =~= b.subrange(0, a.len() as int));
    lemma_stamped_on::<S>(a, b, seen, v);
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
    /// **What such a record does in the library's own stores: nothing.** Refused where its plan has
    /// a store after all, since the batched requests' states would then be left out.
    pub(in crate::execution_state) fn own_rows_without_state(
        &self,
        plan: usize,
        batch: &Batch,
        one: bool,
        parts: &[InvocationPart<'_>],
        x: &ResolvedBatchedRequests,
        Ghost(ends): Ghost<Seq<BatchedRequestEnds>>,
    ) -> (r: Result<<DriverListOf<L> as StoreDrivers>::Actions, CallRefusal>)
        requires
            self.holds() && x.request_slots.without_state && links_next(
                self.handle.steps(),
                parts@,
                x.requests@,
            ) && batch_as(self.handle.steps(), parts@, x.requests@, ends, *batch) && table_order(
                parts@,
            ),
        ensures
            r matches Ok(k) ==> self.own.drivers().takes(k) && batch_named::<DriverListOf<L>>(
                k,
                if one {
                    Seq::empty()
                } else {
                    batch.den()
                },
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ),
            r matches Ok(k) ==> !one ==> own_units_apart::<DriverListOf<L>>(
                k,
                self.own.keeps(plan as int),
                *batch,
                self.own.drivers().units(),
            ),
            r matches Ok(k) ==> (self.handle.pages().units() matches Some(u)
                ==> state_words_match_batch::<DriverListOf<L>>(
                k,
                self.own.keeps(plan as int),
                *batch,
                u.units() as int,
            )),
            r matches Ok(k) ==> forall|b: Seq<BatchedRequest>| #[trigger]
                self.states_from(k, x.request_slots, b),
            r is Ok ==> keeps_none(self.own.keeps(plan as int)),
            r matches Err(why) ==> !(why is Faulted) && (why is Unsupported
                ==> self.reads.flights().len() == 0),
    {
        proof {
            self.lemma_engine_inv();
            self.lemma_own_followed();
        }
        if self.own.states_a_request(plan).is_some() {
            return Err(self.stores_refuse());
        }
        let r = self.own_rows(plan, batch, one, parts, x.requests.as_slice(), Ghost(ends));
        proof {
            if r is Ok {
                let k = r->Ok_0;
                assert(state_words_match_batch::<DriverListOf<L>>(
                    k,
                    self.own.keeps(plan as int),
                    *batch,
                    self.handle.pages().units()->0.units() as int,
                )) by {
                    reveal(keeps_none);
                    reveal(state_words_match_batch);
                }
            }
        }
        r
    }

    /// **What the record of the batch `b` does in the library's own stores is right**: they take
    /// the actions `k`, which are those for the batch as they are told of it, and go on from what
    /// the request slots `at` have. A record that touches no store has a plan without any. Callers
    /// pass it on; the lemmas below open it.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn own_right_for(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        at: BatchedRequestSlots,
        b: Seq<BatchedRequest>,
        k: <DriverListOf<L> as StoreDrivers>::Actions,
    ) -> bool {
        let asked = if touches_no_store(self.handle, at) {
            b
        } else {
            asked_ahead(self.handle.steps(), links_of(parts), b)
        };
        &&& self.own.drivers().takes(k) && batch_named::<DriverListOf<L>>(
            k,
            asked,
            self.own.keeps(plan as int),
            self.own.drivers().units(),
        ) && self.states_from(k, at, asked)
        &&& if touches_no_store(self.handle, at) {
            keeps_none(self.own.keeps(plan as int))
        } else {
            one_step_at_most(self.handle.steps(), b, self.own.keeps(plan as int))
        }
    }

    /// `own_right_for` of a batch that the stores are told of as it is: the rule has one edge, or
    /// the record touches no store.
    pub(in crate::execution_state) proof fn lemma_own_as_is(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        at: BatchedRequestSlots,
        b: Seq<BatchedRequest>,
        k: <DriverListOf<L> as StoreDrivers>::Actions,
    )
        requires
            self.own.drivers().takes(k) && batch_named::<DriverListOf<L>>(
                k,
                b,
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ) && self.states_from(k, at, b),
            if touches_no_store(self.handle, at) {
                keeps_none(self.own.keeps(plan as int))
            } else {
                carries_chain(self.handle.steps().schema())
            },
        ensures
            self.own_right_for(plan, parts, at, b, k),
    {
        reveal(ExecutionState::own_right_for);
        reveal(one_step_at_most);
        lemma_asked_rows(self.handle.steps(), links_of(parts), b);
        reveal(same_rows);
    }

    /// `own_right_for` of a batch that the request slots tell the stores of.
    pub(in crate::execution_state) proof fn lemma_own_by_slots(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        at: BatchedRequestSlots,
        b: Seq<BatchedRequest>,
        k: <DriverListOf<L> as StoreDrivers>::Actions,
    )
        requires
            !touches_no_store(self.handle, at) && self.own.drivers().takes(k),
            batch_named::<DriverListOf<L>>(
                k,
                asked_ahead(self.handle.steps(), links_of(parts), b),
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ),
            self.states_from(k, at, asked_ahead(self.handle.steps(), links_of(parts), b)),
            one_step_at_most(self.handle.steps(), b, self.own.keeps(plan as int)),
        ensures
            self.own_right_for(plan, parts, at, b, k),
    {
        reveal(ExecutionState::own_right_for);
    }

    /// What `own_right_for` says.
    pub(in crate::execution_state) proof fn lemma_own_right_lines(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        at: BatchedRequestSlots,
        b: Seq<BatchedRequest>,
        k: <DriverListOf<L> as StoreDrivers>::Actions,
    )
        requires
            self.own_right_for(plan, parts, at, b, k),
        ensures
            self.own.drivers().takes(k),
            rows_named::<DriverListOf<L>>(
                k,
                b,
                self.own.keeps(plan as int),
                self.own.drivers().units(),
            ),
            touches_no_store(self.handle, at) ==> keeps_none(self.own.keeps(plan as int)),
            !touches_no_store(self.handle, at) ==> {
                let asked = asked_ahead(self.handle.steps(), links_of(parts), b);
                &&& batch_named::<DriverListOf<L>>(
                    k,
                    asked,
                    self.own.keeps(plan as int),
                    self.own.drivers().units(),
                ) && self.states_from(k, at, asked)
                &&& one_step_at_most(self.handle.steps(), b, self.own.keeps(plan as int))
            },
    {
        reveal(ExecutionState::own_right_for);
        lemma_asked_rows(self.handle.steps(), links_of(parts), b);
        reveal(same_rows);
        reveal(rows_named);
    }
}

/// **The actions are those for a batch of these rows**, whatever step the stores were told that
/// each goes on from.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn rows_named<S: RequestStores>(
    k: S::Actions,
    b: Seq<BatchedRequest>,
    keeps: Seq<Option<u32>>,
    units: Seq<nat>,
) -> bool {
    exists|a: Seq<BatchedRequest>| #[trigger]
        batch_named::<S>(k, a, keeps, units) && same_rows(a, b)
}

/// `rows_named` of the batch itself.
pub(in crate::execution_state) proof fn lemma_rows_as_is<S: RequestStores>(
    k: S::Actions,
    b: Seq<BatchedRequest>,
    keeps: Seq<Option<u32>>,
    units: Seq<nat>,
)
    requires
        batch_named::<S>(k, b, keeps, units),
    ensures
        rows_named::<S>(k, b, keeps, units),
{
    reveal(rows_named);
    assert(same_rows(b, b)) by {
        reveal(same_rows);
    }
}

} // verus!
