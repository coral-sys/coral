//! **The states on the way that a record's batched requests leave**
//! (`RequestSlotPages::record_intermediate_states`), noted at their request slots right after the
//! record's launch. The block already named their units: the next ones out of the stock, which the
//! launch left as it was. Nothing of a request slot moves, and the log lists these units among
//! those that the record wrote.
//!
//! **A unit out of the stock is nobody's**: no request slot's next record reads it, whether its
//! request is in this record or waits, and no recurrent state that stays is in it
//! (`RecurrentStatePool::lemma_stock`, `RecurrentStatePool::leave`). So a state on the way
//! overwrites nothing that anybody needs.
use super::*;
#[cfg(verus_keep_ghost)]
use super::{
    shared::{cached_cells_stay, claims_stay, lemma_same_cached},
    stamps::{noted, stamped, wrote_last},
    states::RecurrentStatePool,
};
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{lemma_same_slots_facts, same_slots, stays_cached};
#[cfg(verus_keep_ghost)]
use super::state_units::lemma_units_still_match;
#[cfg(verus_keep_ghost)]
pub use coral_memory_pools::request_slots::left::{
    is_step_left, is_step_left_by, lemma_whole_batched_requests, state_rests, state_used,
    states_after_leaving, all_steps_count,
};

verus! {

/// The units that the first `n` of such states get: the next `n` out of the stock.
#[verifier::opaque]
pub open spec fn units_of_ways(u: RecurrentStatePool, n: int) -> ISet<int> {
    ISet::new(|x: int| exists|i: int| 0 <= i < n && #[trigger] u.stock(i) == x)
}

/// The last record wrote these units too.
// verus-lint: allow(no-new-open-spec): one entry of a list
pub open spec fn noted_too(units: Seq<ISet<int>>, more: ISet<int>) -> Seq<ISet<int>> {
    units.update(units.len() - 1, units.last().union(more))
}

impl RequestSlotPages {
    /// **Record `record`, the last one that went out, left a state on the way for each of `ways`**:
    /// the request slot of a batched request of it, and the number of the step after which the
    /// state is. Each state is in a unit of its own out of the stock, and from here on a request
    /// may begin after it. It goes when its request slot is given up, unless a page of the prefix
    /// cache claims it. The caller has checked that so many units are free.
    pub fn record_intermediate_states(&mut self, ways: &[(usize, u64)], record: u64)
        requires
            old(self).inv() && old(self).stores().last_invocations().0 == record && old(
                self,
            ).stores().last_invocations().1 < record && old(self).log().taken.len() == record,
            forall|i: int|
                0 <= i < ways@.len() ==> (#[trigger] ways@[i]).0 < old(
                    self,
                ).stores().request_slot_holders().len() && old(
                    self,
                ).stores().request_slot_holders()[ways@[i].0 as int] is Some,
            old(self).units() matches Some(u) && ways@.len() <= u.free_unit_count() && forall|
                i: int,
            |
                0 <= i < ways@.len() ==> all_steps_count(u, #[trigger] ways@[i]),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).keeps_cache(
                *old(self),
            ),
            final(self).log().taken == old(self).log().taken && final(self).log().held == old(
                self,
            ).log().held,
            final(self).log().units == noted_too(
                old(self).log().units,
                units_of_ways(old(self).units()->0, ways@.len() as int),
            ),
            final(self).stores().request_slot_holders() == old(self).stores().request_slot_holders()
                && final(self).stores().last_invocations() == old(self).stores().last_invocations(),
            final(self).stores().marks() == old(self).stores().marks()
                && final(self).stores().next() == old(self).stores().next(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).stores().store(e)
                    == old(self).stores().store(e),
            final(self).units() is Some && states_after_leaving(
                old(self).units()->0,
                final(self).units()->0,
                ways@,
                ways@.len() as int,
                record,
            ),
    {
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        self.units.leave_states(ways, record);
        proof {
            self.log@ = CellLog {
                units: noted_too(was.log@.units, units_of_ways(was.units()->0, ways@.len() as int)),
                ..was.log@
            };
            was.stores.lemma_itself_but(-1);
            self.lemma_left_there(was, ways@, record);
        }
    }

    /// How many units states on the way may take in the next record: the free ones, less those that
    /// empty request slots need and those of steps that wait.
    pub fn places_for_ways(&self) -> (n: usize)
        requires
            self.inv() && self.units() is Some,
        ensures
            n <= self.units()->0.free_unit_count(),
    {
        self.units.available_state_units()
    }

    /// The log says what each record took, and no record is over that did not go out.
    pub proof fn lemma_records_below(self)
        requires
            self.inv(),
        ensures
            self.stores().last_invocations().1 <= self.stores().last_invocations().0,
    {
    }

    /// The request slot of a batched request that may go has a holder.
    pub proof fn lemma_running_request_has_request_slot(
        self,
        requests: Seq<RequestSlotSteps>,
        i: int,
    )
        requires
            0 <= i < requests.len() && self.has_room(requests[i]) && requests[i].request_slot >= 0,
        ensures
            0 <= requests[i].request_slot < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[requests[i].request_slot] is Some,
    {
        reveal(RequestSlotPages::has_room);
    }

    /// **What a launch promises still holds after its states on the way are noted**: they change
    /// nothing of a page or of a step.
    pub proof fn lemma_went_beside(
        self,
        mid: RequestSlotPages,
        was: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        record: u64,
    )
        requires
            mid.launched_from(was, requests, record) && self.same_sizes(mid),
            self.log().taken == mid.log().taken && self.log().held == mid.log().held,
            self.stores().request_slot_holders() == mid.stores().request_slot_holders()
                && self.stores().last_invocations() == mid.stores().last_invocations()
                && self.stores().marks() == mid.stores().marks() && self.stores().next()
                == mid.stores().next(),
            forall|x: int|
                0 <= x < mid.stores().request_slot_holders().len() ==> #[trigger] self.chain(x)
                    == mid.chain(x),
            forall|x: int|
                0 <= x < mid.stores().request_slot_holders().len() ==> #[trigger] self.judged_to(x)
                    == mid.judged_to(x),
            forall|e: int|
                0 <= e < mid.stores().count() ==> #[trigger] self.stores().store(e)
                    == mid.stores().store(e),
            forall|i: int|
                0 <= i < requests.len() ==> 0 <= (#[trigger] requests[i]).request_slot
                    < was.stores().request_slot_holders().len(),
        ensures
            self.launched_from(was, requests, record),
    {
        reveal(RequestSlotPages::launched_from);
        reveal(RequestSlotPages::request_slots_updated);
        reveal(RequestSlotPages::kept_stay);
        assert forall|e: int| 0 <= e < was.stores().count() implies (#[trigger] mid.stores().store(
            e,
        )).pool().pages() == was.stores().store(e).pool().pages() by {}
        Stores::lemma_names_twice(was.stores(), mid.stores(), self.stores());
        assert forall|x: int|
            0 <= x < was.stores().request_slot_holders().len() implies #[trigger] self.judged_to(x)
            == was.judged_to(x) by {
            assert(self.judged_to(x) == mid.judged_to(x));
        }
        assert forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() && (forall|s: int|
                0 <= s < requests.len() ==> (#[trigger] requests[s]).request_slot
                    != q) implies #[trigger] self.chain(q) == was.chain(q) by {
            assert(self.chain(q) == mid.chain(q));
        }
        assert forall|s: int|
            0 <= s < requests.len() && (#[trigger] requests[s]).request_slot
                >= 0 implies self.chain(requests[s].request_slot) == was.chain(
            requests[s].request_slot,
        ) + requests[s].new by {
            assert(self.chain(requests[s].request_slot) == mid.chain(requests[s].request_slot));
        }
    }

    /// What two moves in a row leave of the prefix cache, taken together.
    pub proof fn lemma_left_twice(self, mid: RequestSlotPages, was: RequestSlotPages)
        requires
            self.keeps_cache(mid) && mid.keeps_cache(was),
            self.log().held == mid.log().held && forall|e: int|
                0 <= e < mid.stores().count() ==> #[trigger] self.stores().store(e)
                    == mid.stores().store(e),
            self.stores().count() == mid.stores().count(),
        ensures
            self.keeps_cache(was),
    {
        reveal(RequestSlotPages::keeps_cache);
        reveal(cached_cells_stay);
        reveal(stays_cached);
        reveal(holder_unaffected);
        reveal(claims_stay);
    }

    /// Afterwards everything is as it was, except for the units and the log's entry for this
    /// record.
    proof fn lemma_left_there(self, was: RequestSlotPages, ways: Seq<(usize, u64)>, record: u64)
        requires
            was.inv() && self == (RequestSlotPages { units: self.units, log: self.log, ..was })
                && was.stores.last_invocations().0 == record && was.stores.last_invocations().1
                < record && was.log@.taken.len() == record,
            self.stores.inv() && self.stores.unchanged_except(was.stores, -1)
                && self.stores.request_slot_holders() == was.stores.request_slot_holders()
                && self.stores.marks() == was.stores.marks() && self.stores.last_invocations()
                == was.stores.last_invocations(),
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            was.units() is Some && self.units() is Some && states_after_leaving(
                was.units()->0,
                self.units()->0,
                ways,
                ways.len() as int,
                record,
            ) && same_slots(was.units(), self.units()),
            self.log@ == (CellLog {
                units: noted_too(was.log@.units, units_of_ways(was.units()->0, ways.len() as int)),
                ..was.log@
            }),
        ensures
            self.inv() && self.same_sizes(was) && self.keeps_cache(was),
    {
        reveal(Stores::slots_unchanged_except);
        reveal(RecurrentStatePool::unchanged_except);
        let (a, b) = (was.units()->0, self.units()->0);
        assert(b.unchanged_except(a, -1) && b.inv()) by {
            reveal(states_after_leaving);
        }
        self.lemma_same_sizes(was, -1, -1);
        lemma_same_cached(was.stores, self.stores);
        assert(claims_stay(was.units(), self.units())) by {
            reveal(claims_stay);
            reveal(states_after_leaving);
        }
        self.lemma_keeps_beside_units(was);
        self.numbers.lemma_same_lists(was.stores, self.stores);
        self.lemma_left_noted(was, ways, record);
        self.lemma_only_copies_after_move(was, -1);
        was.stores.lemma_records();
        was.lemma_units_ready();
        lemma_same_slots_facts(was.units(), self.units());
        lemma_units_still_match(self.stores, was.units(), self.units());
        crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
        assert forall|x: int|
            0 <= x
                < was.stores.request_slot_holders().len() implies #[trigger] self.state_units().unjudged(
        x) == was.state_units().unjudged(x) by {
            assert(b.slot_unchanged(a, x));
        }
        self.lemma_rounds_stay(was, -1);
        assert(self.tied_but(-1)) by {
            reveal(RequestSlotPages::tied_but);
            assert forall|x: int|
                0 <= x < self.stores.request_slot_holders().len() implies #[trigger] self.tied(
                x,
            ) by {
                assert(was.tied(x) && b.slot_unchanged(a, x));
                self.lemma_tie_stays(was, x);
            }
        }
        assert forall|e: int, x: int|
            0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
            e,
            x,
        ) by {
            assert(was.cells_right(e, x));
        }
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) && (covers(
            self.state_units().unjudged(x) as int,
            self.chains@[x].len() - self.good@[x],
        )) by {
            assert(was.ran_right(was.ran@[x], x));
            assert(covers(
                was.state_units().unjudged(x) as int,
                was.chains@[x].len() - was.good@[x],
            ));
        }
    }

    /// The log lists these units like those of the batched requests: the record was the last to use
    /// each of them.
    proof fn lemma_left_noted(self, was: RequestSlotPages, ways: Seq<(usize, u64)>, record: u64)
        requires
            was.inv() && was.log@.taken.len() == record && self.stores.last_invocations()
                == was.stores.last_invocations() && self.stores.count() == was.stores.count(),
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            was.units() is Some && self.units() is Some && states_after_leaving(
                was.units()->0,
                self.units()->0,
                ways,
                ways.len() as int,
                record,
            ) && same_slots(was.units(), self.units()),
            self.log@ == (CellLog {
                units: noted_too(was.log@.units, units_of_ways(was.units()->0, ways.len() as int)),
                ..was.log@
            }),
        ensures
            stamped(self.log@.taken, self.stores) && noted(
                self.log@.units,
                self.stores,
                self.units(),
            ) && self.log@.units.len() == self.log@.taken.len(),
    {
        let (a, b, l, m) = (was.units()->0, self.units()->0, was.log@.units, self.log@.units);
        assert(stamped(self.log@.taken, self.stores)) by {
            reveal(stamped);
            reveal(wrote_last);
        }
        assert(noted(m, self.stores, self.units())) by {
            reveal(noted);
            reveal(RecurrentStatePool::unchanged_except);
            reveal(states_after_leaving);
            assert forall|n: int, x: int|
                self.stores.last_invocations().1 <= n < m.len() && 0 <= x < b.units()
                    && #[trigger] m[n].contains(x) implies b.at(x).used >= n + 1 by {
                assert(a.at(x).used <= b.at(x).used);
                if l[n].contains(x) {
                    assert(a.at(x).used >= n + 1);
                } else {
                    reveal(units_of_ways);
                    let i = choose|i: int| 0 <= i < ways.len() && #[trigger] a.stock(i) == x;
                    assert(n == record - 1 && state_used(a, b, i, record));
                }
            }
        }
    }
}

} // verus!
