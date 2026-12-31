//! **A state that a batched request leaves in the middle of its steps**
//! ([`RecurrentStatePool::leave`]). The kernels write it beside the request's last state, after a
//! step in the middle, into a unit from the stock. Every step of such a request counts (the call
//! demands it: none waits for a verdict, and none was cut off), so the state stays for others from
//! the launch on, like one that a request slot held back
//! ([`RecurrentStatePool::offer_last_state`]). The request slot goes on from its last state in its
//! own unit.
//!
//! The block names the unit before the launch, as the next one of the stock. A launch takes no unit
//! from the stock and gives none back ([`RecurrentStatePool::same_stock`]), so the next one is the
//! same after it.
#[cfg(verus_keep_ghost)]
use super::{Lists, UnitOwner, StateUnit};
use super::{KeptUnit, RecurrentStatePool};
use vstd::prelude::*;

verus! {

impl RecurrentStatePool {
    /// Unit `u` has the state after step `n`, which stays and is offered.
    pub closed spec fn rests_in(self, u: int, n: nat) -> bool {
        exists|i: int|
            0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).unit == u && self.kept@[i].step
                == n && !self.kept@[i].gone
    }

    /// The same units are free, in the same order.
    // verus-lint: allow(no-new-open-spec): one list, which this module alone sees
    pub open(super) spec fn same_stock(self, was: RecurrentStatePool) -> bool {
        self.free@ == was.free@
    }

    /// What the stock says of the unit that comes `k` after the next one.
    pub proof fn lemma_same_stock(self, was: RecurrentStatePool)
        requires
            self.same_stock(was),
        ensures
            self.free_unit_count() == was.free_unit_count() && forall|k: int|
                0 <= k < was.free_unit_count() ==> #[trigger] self.stock(k) == was.stock(k),
    {
    }

    /// Nothing moved.
    pub proof fn lemma_unchanged_free_units(self)
        ensures
            self.same_stock(self),
    {
    }

    /// The same over two moves.
    pub proof fn lemma_stock_twice(self, mid: RecurrentStatePool, was: RecurrentStatePool)
        requires
            self.same_stock(mid) && mid.same_stock(was),
        ensures
            self.same_stock(was),
    {
    }

    /// Such a unit holds that state.
    pub proof fn lemma_rests(self, u: int, n: nat)
        requires
            self.inv() && self.rests_in(u, n),
        ensures
            0 < u < self.units() && self.state_in(u) == Some(n) && self.at(u).owner is OfferedState,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        let i = choose|i: int|
            0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).unit == u && self.kept@[i].step
                == n && !self.kept@[i].gone;
        assert(self.kept_ok(i));
    }

    /// Entries of which only the last use moved: each state is where it was.
    pub(super) proof fn lemma_rest_there(self, was: RecurrentStatePool)
        requires
            self.kept@.len() == was.kept@.len() && forall|i: int|
                0 <= i < was.kept@.len() ==> (#[trigger] self.kept@[i]).unit == was.kept@[i].unit
                    && self.kept@[i].step == was.kept@[i].step && self.kept@[i].gone
                    == was.kept@[i].gone,
        ensures
            forall|u: int, n: nat| #[trigger] was.rests_in(u, n) ==> self.rests_in(u, n),
    {
        assert forall|u: int, n: nat| #[trigger] was.rests_in(u, n) implies self.rests_in(u, n) by {
            let i = choose|i: int|
                0 <= i < was.kept@.len() && (#[trigger] was.kept@[i]).unit == u && was.kept@[i].step
                    == n && !was.kept@[i].gone;
            assert(self.kept@[i].unit == u);
        }
    }

    /// Entry `x`, which was offered no longer, left the list: each state that is offered is where
    /// it was.
    pub(super) proof fn lemma_rest_beside(self, was: RecurrentStatePool, x: int)
        requires
            0 <= x < was.kept@.len() && was.kept@[x].gone && self.kept_less(was, x),
        ensures
            forall|u: int, n: nat| #[trigger] was.rests_in(u, n) ==> self.rests_in(u, n),
    {
        let last = was.kept@.len() - 1;
        assert forall|u: int, n: nat| #[trigger] was.rests_in(u, n) implies self.rests_in(u, n) by {
            let i = choose|i: int|
                0 <= i < was.kept@.len() && (#[trigger] was.kept@[i]).unit == u && was.kept@[i].step
                    == n && !was.kept@[i].gone;
            let to = if i == last {
                x
            } else {
                i
            };
            assert(self.kept@[to] == was.kept@[i]);
        }
    }

    /// **The batched request of request slot `s` in record `record`, the last one launched, left
    /// the state after step `step` too**, in the unit that came next in the stock. From now on it
    /// stays for others, unclaimed, as one that the request slot held back. Nobody else has it, and
    /// nothing of any request slot moves. The caller has checked that a unit is free.
    pub fn leave(&mut self, s: usize, step: u64, record: u64) -> (u: usize)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).launched() == record
                && old(self).ended() < record && old(self).free_unit_count() > 0,
            old(self).unjudged_step_count(s as int) == 0 && old(self).at_batched_request_end(
                s as int,
            ),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1) && final(self).ended()
                == old(self).ended() && final(self).launched() == old(self).launched(),
            u == old(self).stock(0) && 0 < u < old(self).units() && old(self).at(
                u as int,
            ).owner is Free && old(self).at(u as int).used <= old(self).ended(),
            final(self).rests_in(u as int, step as nat) && final(self).at(u as int).written
                == record && final(self).at(u as int).used == record,
            final(self).no_state_new(*old(self), u as int),
            forall|x: int, n: nat| #[trigger]
                old(self).rests_in(x, n) ==> final(self).rests_in(x, n),
            forall|n: nat| #[trigger] final(self).offers(n) == (old(self).offers(n) || n == step),
            forall|n: nat| #[trigger] final(self).claimed(n) == old(self).claimed(n),
            forall|t: int, n: nat| #[trigger]
                final(self).unclaimed(t, n) == (old(self).unclaimed(t, n) || t == s && n == step),
            final(self).free_unit_count() + 1 == old(self).free_unit_count() && forall|k: int|
                0 <= k < final(self).free_unit_count() ==> #[trigger] final(self).stock(k) == old(
                    self,
                ).stock(k + 1),
    {
        let ghost was = *self;
        proof {
            self.lemma_stock(0);
        }
        let Some(u) = self.take_free() else {
            assert(false);
            return 0;
        };
        let ghost mid = *self;
        proof {
            assert(self.lens()) by {
                reveal(RecurrentStatePool::loose);
                reveal(RecurrentStatePool::list_entries_ok);
            }
        }
        self.place.set(u, self.kept.len());
        self.kept.push(
            KeptUnit { step, unit: u, last: record, gone: false, left_by_slot: Some(s) },
        );
        proof {
            let x = mid.unit_states@[u as int];
            self.unit_states@ = mid.unit_states@.update(
                u as int,
                StateUnit {
                    owner: UnitOwner::OfferedState { kept_index: mid.kept@.len() as int },
                    state_step: Some(step as nat),
                    written: record as nat,
                    used: record as nat,
                    before: x.used,
                },
            );
            self.lemma_left(was, mid, s, u, step, record);
        }
        u
    }

    proof fn lemma_left(
        self,
        was: RecurrentStatePool,
        mid: RecurrentStatePool,
        s: usize,
        u: usize,
        step: u64,
        record: u64,
    )
        requires
            was.inv() && was.is_allocated(s as int) && was.launched_invocation@ == record
                && was.ended < record && mid.taken(was, u),
            ({
                let at = was.kept@.len();
                self.lists() == (Lists {
                    place: mid.place@.update(u as int, at as usize),
                    kept: mid.kept@.push(
                        KeptUnit {
                            step,
                            unit: u,
                            last: record,
                            gone: false,
                            left_by_slot: Some(s),
                        },
                    ),
                    unit: mid.unit_states@.update(
                        u as int,
                        StateUnit {
                            owner: UnitOwner::OfferedState { kept_index: at as int },
                            state_step: Some(step as nat),
                            written: record as nat,
                            used: record as nat,
                            before: mid.unit_states@[u as int].used,
                        },
                    ),
                    ..mid.lists()
                })
            }),
            was.kept@.len() <= usize::MAX,
        ensures
            self.inv() && self.unchanged_except(was, -1) && self.no_state_new(was, u as int)
                && self.rests_in(u as int, step as nat),
            forall|x: int, n: nat| #[trigger] was.rests_in(x, n) ==> self.rests_in(x, n),
            forall|n: nat| #[trigger] self.offers(n) == (was.offers(n) || n == step),
            forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n),
            forall|t: int, n: nat| #[trigger]
                self.unclaimed(t, n) == (was.unclaimed(t, n) || t == s && n == step),
            self.free_unit_count() + 1 == was.free_unit_count() && forall|k: int|
                0 <= k < self.free_unit_count() ==> #[trigger] self.stock(k) == was.stock(k + 1),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        let at = was.kept@.len() as int;
        assert(self.kept@[at] == self.kept@.last() && self.kept@.last().unit == u);
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(mid.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(mid.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            if j < at {
                assert(mid.kept_ok(j));
            }
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            assert(mid.request_slot_unit_ok(t));
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(mid.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            if x != u {
                assert(mid.stands(x));
            }
        }
        self.lemma_left_said(was, s, step);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
        assert(was.unit_states@[u as int].used <= was.ended);
        assert forall|x: int| 0 <= x < was.units() implies (#[trigger] self.unit_states@[x]).used
            >= was.unit_states@[x].used by {}
        self.lemma_request_slots_stay(was, -1);
        assert(self.no_state_new(was, u as int)) by {
            reveal(RecurrentStatePool::no_state_new);
            assert forall|x: int|
                0 <= x < was.units() && x != u && #[trigger] self.state_in(
                    x,
                ) is Some implies self.state_in(x) == was.state_in(x) by {
                assert(self.unit_states@[x] == was.unit_states@[x]);
            }
        }
        assert forall|k: int| 0 <= k < self.free_unit_count() implies #[trigger] self.stock(k)
            == was.stock(k + 1) by {}
    }

    /// What is said of the states that stay when one more came.
    proof fn lemma_left_said(self, was: RecurrentStatePool, s: usize, step: u64)
        requires
            was.inv() && was.is_allocated(s as int) && self.own@ == was.own@
                && self.shared_unit_to_read@ == was.shared_unit_to_read@ && self.going@
                == was.going@ && self.ended == was.ended && self.launched_invocation@
                == was.launched_invocation@,
            self.kept@.len() == was.kept@.len() + 1 && forall|i: int|
                0 <= i < was.kept@.len() ==> #[trigger] self.kept@[i] == was.kept@[i],
            self.kept@.last().left_by_slot == Some(s) && !self.kept@.last().gone
                && self.kept@.last().step == step && self.kept@.last().last
                <= was.launched_invocation@,
        ensures
            self.tidy_but(0) && self.rests_in(self.kept@.last().unit as int, step as nat),
            forall|i: int| 0 <= i < self.kept@.len() ==> #[trigger] self.claimed_or_allocated(i),
            forall|x: int, n: nat| #[trigger] was.rests_in(x, n) ==> self.rests_in(x, n),
            forall|n: nat| #[trigger] self.offers(n) == (was.offers(n) || n == step),
            forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n),
            forall|t: int, n: nat| #[trigger]
                self.unclaimed(t, n) == (was.unclaimed(t, n) || t == s && n == step),
            self.ended <= self.launched_invocation@,
    {
        reveal(RecurrentStatePool::known);
        let at = was.kept@.len() as int;
        assert(self.kept@[at] == self.kept@.last());
        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            if j < at {
                assert(was.gone_read(j));
            }
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.release_is_pending(
            j,
        ) by {
            assert(was.release_is_pending(j));
        }
        assert forall|j: int|
            0 <= j < self.kept@.len() implies #[trigger] self.claimed_or_allocated(j) by {
            if j < at {
                assert(was.claimed_or_allocated(j));
            }
        }
        self.lemma_said_beside_last(was);
        assert forall|n: nat| #[trigger] self.offers(n) == (was.offers(n) || n == step) by {
            if was.offers(n) {
                let i = choose|i: int|
                    0 <= i < was.kept@.len() && (#[trigger] was.kept@[i]).step == n
                        && !was.kept@[i].gone;
                assert(self.kept@[i] == was.kept@[i]);
            }
            if self.offers(n) {
                let i = choose|i: int|
                    0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n
                        && !self.kept@[i].gone;
                if i < at {
                    assert(was.kept@[i] == self.kept@[i]);
                }
            }
        }
        assert forall|x: int, n: nat| #[trigger] was.rests_in(x, n) implies self.rests_in(x, n) by {
            let i = choose|i: int|
                0 <= i < was.kept@.len() && (#[trigger] was.kept@[i]).unit == x && was.kept@[i].step
                    == n && !was.kept@[i].gone;
            assert(self.kept@[i] == was.kept@[i]);
        }
    }
}

} // verus!
