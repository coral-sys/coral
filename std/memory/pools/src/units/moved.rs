//! That each move of [`RecurrentStatePool`] keeps the invariant and does what it says: one lemma a
//! move, from what it changed of the lists.
#[cfg(verus_keep_ghost)]
use super::{KeptUnit, Lists, UnitOwner, StateUnit, UnitWords};
use super::RecurrentStatePool;
use vstd::prelude::*;

verus! {

impl RecurrentStatePool {
    /// No request slot has a unit, and every unit but unit 0 is in the stock.
    pub(super) proof fn lemma_new(self)
        requires
            self.lens() && self.kept@.len() == 0 && self.going@.len() == 0 && self.ended == 0
                && self.launched_invocation@ == 0 && self.free@.len() == self.units() - 1,
            forall|i: int| 0 <= i < self.free@.len() ==> #[trigger] self.free@[i] == i + 1,
            forall|s: int|
                0 <= s < self.request_slots() ==> #[trigger] self.own@[s] == 0
                    && self.shared_unit_to_read@[s] == 0 && self.begun@[s] == false && self.last@[s]
                    == 0 && self.unjudged_step_count(s) == 0,
            forall|u: int|
                0 <= u < self.units() ==> #[trigger] self.unit_states@[u] == (StateUnit {
                    owner: if u == 0 {
                        UnitOwner::ScratchUnit
                    } else {
                        UnitOwner::Free { free_index: u - 1 }
                    },
                    state_step: None,
                    written: 0,
                    used: 0,
                    before: 0,
                }),
        ensures
            self.inv(),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        reveal(RecurrentStatePool::known);
        assert forall|s: int|
            0 <= s < self.request_slots() implies #[trigger] self.request_slot_unit_ok(s) by {
            assert(self.own@[s] == 0);
        }
        assert forall|s: int, j: int|
            0 <= s < self.request_slots() && 0 <= j < self.unjudged_step_count(
                s,
            ) implies #[trigger] self.unjudged_unit_ok(s, j) by {
            assert(self.own@[s] == 0);
        }
        assert forall|s: int| 0 <= s < self.last@.len() implies #[trigger] self.last@[s]
            <= self.launched_invocation@ by {
            assert(self.own@[s] == 0);
        }
    }

    pub(super) proof fn lemma_allocated(
        self,
        was: RecurrentStatePool,
        mid: RecurrentStatePool,
        s: usize,
        u: usize,
    )
        requires
            was.inv() && s < was.request_slots() && !was.is_allocated(s as int) && mid.taken(
                was,
                u,
            ),
            self.lists() == (Lists {
                own: mid.own@.update(s as int, u),
                begun: mid.begun@.update(s as int, false),
                last: mid.last@.update(s as int, mid.ended),
                unit: mid.unit_states@.update(
                    u as int,
                    StateUnit {
                        owner: UnitOwner::Own { request_slot: s as int },
                        state_step: None,
                        before: mid.unit_states@[u as int].used,
                        ..mid.unit_states@[u as int]
                    },
                ),
                ..mid.lists()
            }),
        ensures
            self.inv() && self.no_state_new(was, -1) && self.unchanged_except(was, s as int)
                && self.same_offers(was),
            self.is_allocated(s as int) && self.prior_step(s as int) is None && self.last(s as int)
                == self.ended() && self.next_unit_words(s as int).read_unit == self.next_unit_words(
                s as int,
            ).write_unit && self.unjudged_step_count(s as int) == 0,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.request_slot_unit_ok(s as int));
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(mid.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(mid.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(mid.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            if t != s {
                assert(mid.request_slot_unit_ok(t));
            }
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

        reveal(RecurrentStatePool::no_state_new);
        self.lemma_still_tidy(was);
        self.lemma_request_slots_stay(was, s as int);
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
    }

    pub(super) proof fn lemma_began(self, was: RecurrentStatePool, s: int, i: int)
        requires
            was.inv() && was.is_allocated(s) && was.prior_step(s) is None
                && was.unjudged_step_count(s) == 0 && 0 <= i < was.kept@.len()
                && !was.kept@[i].gone,
            self.lists() == (Lists {
                reads: was.shared_unit_to_read@.update(s, was.kept@[i].unit),
                begun: was.begun@.update(s, true),
                ..was.lists()
            }),
        ensures
            self.inv() && self.no_state_new(was, -1) && self.unchanged_except(was, s)
                && self.same_offers(was) && was.offers(was.kept@[i].step as nat),
            self.is_allocated(s) && self.prior_step(s) == Some(was.kept@[i].step as nat)
                && self.last(s) == was.last(s) && self.unjudged_step_count(s) == 0,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.kept_ok(i) && was.request_slot_unit_ok(s));
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            if t != s {
                assert(was.request_slot_unit_ok(t));
            }
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

        self.lemma_no_state(was);
        self.lemma_still_tidy(was);
        self.lemma_request_slots_stay(was, s);
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
    }

    pub(super) proof fn lemma_launch_keeps_offers(self, was: RecurrentStatePool)
        requires
            was.inv() && self.lists() == (Lists {
                launched: self.launched_invocation@,
                ..was.lists()
            }) && self.launched_invocation@ >= was.launched_invocation@,
        ensures
            self.inv() && self.same_offers(was),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            assert(was.request_slot_unit_ok(t));
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

        self.lemma_still_tidy(was);
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
    }

    pub(super) proof fn lemma_own_written(
        self,
        was: RecurrentStatePool,
        s: int,
        end: u64,
        record: u64,
    )
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) == 0 && was.ended
                < record <= was.launched_invocation@ && was.last@[s] < record,
            self.own_written(was, s, end, record),
        ensures
            self.core() && self.tidy_but(was.shared_unit_to_read@[s] as int) && self.known()
                && self.same_offers(was),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.request_slot_unit_ok(s));
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            if t != s {
                assert(was.request_slot_unit_ok(t));
            }
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

        self.lemma_read_once(was, s, was.shared_unit_to_read@[s] as int);
        self.lemma_still_theirs(was);
        reveal(RecurrentStatePool::known);
        self.lemma_known(was);
    }

    pub(super) proof fn lemma_reader(self, was: RecurrentStatePool, i: int, record: u64)
        requires
            was.inv() && 0 <= i < was.kept@.len() && was.ended < record <= was.launched_invocation@,
            ({
                let (k, u) = (was.kept@[i], was.kept@[i].unit as int);
                let last = if k.last > record {
                    k.last
                } else {
                    record
                };
                self.lists() == (Lists {
                    kept: was.kept@.update(i, KeptUnit { last, ..k }),
                    unit: was.unit_states@.update(
                        u,
                        StateUnit { used: last as nat, ..was.unit_states@[u] },
                    ),
                    ..was.lists()
                })
            }),
        ensures
            self.inv() && self.same_request_slots(was) && self.same_offers(was) && self.read_too(
                was,
                was.kept@[i].unit as int,
                record,
            ),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.kept_ok(i));
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            assert(was.request_slot_unit_ok(t));
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            assert(was.gone_read(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.release_is_pending(
            j,
        ) by {
            assert(was.release_is_pending(j));
        }
        reveal(RecurrentStatePool::known);
        assert(was.claimed_or_allocated(i));
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        self.lemma_known(was);
    }

    /// The whole launch, from its steps.
    pub(super) proof fn lemma_row_went(
        self,
        was: RecurrentStatePool,
        sent: RecurrentStatePool,
        mid: RecurrentStatePool,
        done: RecurrentStatePool,
        s: int,
    )
        requires
            was.inv() && was.is_allocated(s) && sent.same_offers(was) && sent.lists() == (Lists {
                launched: sent.launched_invocation@,
                ..was.lists()
            }),
            was.shared_unit_to_read@[s] == 0 ==> mid == sent && self == done,
            was.shared_unit_to_read@[s] > 0 ==> mid.same_offers(sent) && mid.same_request_slots(
                sent,
            ) && mid.read_too(sent, was.shared_unit_to_read@[s] as int, done.last@[s])
                && self.same_offers(done) && self.same_content(done) && self.same_request_slots(
                done,
            ) && self.free_unit_count() >= done.free_unit_count(),
            exists|end: u64| #[trigger] done.own_written(mid, s, end, done.last@[s]),
            done.same_offers(mid) && self.inv() && done.last@[s] > was.ended && done.last@[s]
                > was.last@[s],
        ensures
            self.no_state_new(was, was.own@[s] as int) && (was.state_in(was.own@[s] as int) is Some
                ==> was.begun@[s] && was.shared_unit_to_read@[s] == 0),
            self.state_in(was.own@[s] as int) == done.unit_states@[was.own@[s] as int].state_step,
            was.begun@[s] ==> was.state_in(was.reads(s) as int) == was.prior_step(s),
            self.unchanged_except(was, s) && self.same_offers(was) && self.free_unit_count()
                >= was.free_unit_count(),
            0 < was.own@[s] < was.units() && (was.shared_unit_to_read@[s] > 0
                ==> was.unit_states@[was.shared_unit_to_read@[s] as int].owner is OfferedState && 0
                < was.shared_unit_to_read@[s] < was.units() && was.shared_unit_to_read@[s]
                != was.own@[s]),
            was.at(was.own@[s] as int).owner == (UnitOwner::Own { request_slot: s }) && was.at(
                was.own@[s] as int,
            ).before <= was.ended(),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.request_slot_unit_ok(s));
        assert(self.no_state_new(was, was.own@[s] as int)) by {
            reveal(RecurrentStatePool::no_state_new);
            assert forall|u: int|
                0 <= u < was.units() && u != was.own@[s] && #[trigger] self.state_in(
                    u,
                ) is Some implies self.state_in(u) == was.state_in(u) by {
                assert(self.is_kept_for(u) && done.is_kept_for(u));
                assert(done.unit_states@[u] == mid.unit_states@[u] && mid.unit_states@[u].owner
                    == was.unit_states@[u].owner);
                assert(self.unit_states@[u].state_step == done.unit_states@[u].state_step);
            }
        }
        self.lemma_itself(-1);
        done.lemma_itself(-1);
        mid.lemma_itself(-1);
        assert forall|x: int| 0 <= x < was.units() implies (#[trigger] self.unit_states@[x]).used
            >= was.unit_states@[x].used by {
            assert(mid.unit_states@[x].used >= was.unit_states@[x].used);
        }
        self.lemma_request_slots_stay(was, s);
        mid.lemma_same_twice(sent, was);
        done.lemma_same_twice(mid, was);
        self.lemma_same_twice(done, was);
    }

    pub(super) proof fn lemma_held(
        self,
        was: RecurrentStatePool,
        mid: RecurrentStatePool,
        s: usize,
        fresh: usize,
        step: u64,
    )
        requires
            was.inv() && was.is_allocated(s as int) && was.prior_step(s as int) == Some(step as nat)
                && was.unjudged_step_count(s as int) == 0 && was.next_unit_words(s as int).read_unit
                == was.next_unit_words(s as int).write_unit,
            mid.taken(was, fresh),
            ({
                let (own, at) = (was.own@[s as int], was.kept@.len());
                self.lists() == (Lists {
                    place: mid.place@.update(own as int, at as usize),
                    kept: mid.kept@.push(
                        KeptUnit {
                            step,
                            unit: own,
                            last: was.last@[s as int],
                            gone: false,
                            left_by_slot: Some(s),
                        },
                    ),
                    own: mid.own@.update(s as int, fresh),
                    reads: mid.shared_unit_to_read@.update(s as int, own),
                    unit: Self::held(
                        mid.unit_states@,
                        own as int,
                        fresh as int,
                        s as int,
                        at as int,
                    ),
                    ..mid.lists()
                })
            }),
            was.kept@.len() <= usize::MAX,
        ensures
            self.inv() && self.no_state_new(was, -1) && self.unchanged_except(was, s as int),
            forall|n: nat| #[trigger] self.offers(n) == (was.offers(n) || n == step),
            forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n),
            forall|t: int, n: nat| #[trigger]
                self.unclaimed(t, n) == (was.unclaimed(t, n) || t == s && n == step),
            self.is_allocated(s as int) && self.prior_step(s as int) == Some(step as nat)
                && self.last(s as int) == was.last(s as int) && self.unjudged_step_count(s as int)
                == 0,
            self.next_unit_words(s as int).read_unit == was.next_unit_words(s as int).read_unit
                && self.at(self.next_unit_words(s as int).read_unit as int).owner is OfferedState,
            self.at(self.next_unit_words(s as int).read_unit as int).written == was.at(
                was.next_unit_words(s as int).read_unit as int,
            ).written,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.request_slot_unit_ok(s as int) && mid.request_slot_unit_ok(s as int));
        // A unit that stays is not the request slot's own, so the request slot reads its own.
        assert(was.shared_unit_to_read@[s as int] == 0);
        let own = was.own@[s as int];
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(mid.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(mid.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            if j < was.kept@.len() {
                assert(mid.kept_ok(j));
            }
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            if t != s {
                assert(mid.request_slot_unit_ok(t));
            }
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(mid.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            if x != fresh && x != own {
                assert(mid.stands(x));
            }
        }

        reveal(RecurrentStatePool::no_state_new);
        self.lemma_one_more(was, s);
        self.lemma_request_slots_stay(was, s as int);
        self.lemma_known(was);
    }

    /// The state of request slot `s` came to those that stay.
    pub(super) proof fn lemma_one_more(self, was: RecurrentStatePool, s: usize)
        requires
            was.inv() && s < was.request_slots() && was.shared_unit_to_read@[s as int] == 0
                && self.own@[s as int] > 0,
            self.kept@.len() == was.kept@.len() + 1 && forall|i: int|
                0 <= i < was.kept@.len() ==> #[trigger] self.kept@[i] == was.kept@[i],
            self.kept@.last().left_by_slot == Some(s) && !self.kept@.last().gone
                && self.kept@.last().last <= if was.last@[s as int] > was.ended {
                was.last@[s as int]
            } else {
                was.ended
            },
            self.going@ == was.going@ && self.ended == was.ended && self.launched_invocation
                == was.launched_invocation && self.last@ == was.last@,
            self.own@.len() == was.own@.len() && forall|t: int|
                0 <= t < was.request_slots() && t != s ==> #[trigger] self.own@[t] == was.own@[t],
            self.shared_unit_to_read@.len() == was.shared_unit_to_read@.len() && forall|t: int|
                0 <= t < was.request_slots() && t != s ==> #[trigger] self.shared_unit_to_read@[t]
                    == was.shared_unit_to_read@[t],
        ensures
            self.tidy_but(0),
            forall|i: int| 0 <= i < self.kept@.len() ==> #[trigger] self.claimed_or_allocated(i),
            forall|n: nat| #[trigger]
                self.offers(n) == (was.offers(n) || n == self.kept@.last().step),
            forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n),
            forall|t: int, n: nat| #[trigger]
                self.unclaimed(t, n) == (was.unclaimed(t, n) || t == s && n
                    == self.kept@.last().step),
            self.ended <= self.launched_invocation@,
    {
        reveal(RecurrentStatePool::known);
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        let at = was.kept@.len() as int;
        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            if j < at {
                assert(was.gone_read(j));
                if self.kept@[j].gone {
                    let t = choose|t: int|
                        0 <= t < was.shared_unit_to_read@.len()
                            && #[trigger] was.shared_unit_to_read@[t] == was.kept@[j].unit;
                    assert(self.shared_unit_to_read@[t] == self.kept@[j].unit);
                }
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
                if let Some(t) = self.kept@[j].left_by_slot {
                    if t != s {
                        assert(self.own@[t as int] == was.own@[t as int]);
                    }
                }
            } else {
                assert(was.last@[s as int] <= was.launched_invocation@);
            }
        }
        self.lemma_said_beside_last(was);
        assert forall|n: nat| #[trigger]
            self.offers(n) == (was.offers(n) || n == self.kept@.last().step) by {
            assert(self.kept@[at] == self.kept@.last());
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
    }

    pub(super) proof fn lemma_claim_right(self, was: RecurrentStatePool, x: nat)
        requires
            was.inv() && self.lists() == (Lists { kept: self.kept@, ..was.lists() })
                && self.kept@.len() == was.kept@.len(),
            forall|j: int|
                0 <= j < was.kept@.len() ==> #[trigger] self.kept@[j] == if was.kept@[j].step == x {
                    KeptUnit { left_by_slot: None, ..was.kept@[j] }
                } else {
                    was.kept@[j]
                },
        ensures
            self.inv() && self.no_state_new(was, -1) && self.unchanged_except(was, -1),
            forall|n: nat| #[trigger] self.offers(n) == was.offers(n),
            forall|n: nat| #[trigger]
                self.claimed(n) == (was.claimed(n) || n == x && was.offers(n)),
            forall|s: int, n: nat| #[trigger]
                self.unclaimed(s, n) == (was.unclaimed(s, n) && n != x),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            assert(was.request_slot_unit_ok(t));
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            assert(was.gone_read(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.release_is_pending(
            j,
        ) by {
            assert(was.release_is_pending(j));
        }
        reveal(RecurrentStatePool::known);
        assert forall|j: int|
            0 <= j < self.kept@.len() implies #[trigger] self.claimed_or_allocated(j) by {
            assert(was.claimed_or_allocated(j));
        }
        self.lemma_known(was);
        self.lemma_no_state(was);
        self.lemma_claimed(was, x);
        self.lemma_request_slots_stay(was, -1);
    }

    /// Entry `i` was marked or left the list; after it no entry of the step was offered.
    pub(super) proof fn lemma_no_later_offer(self, was: RecurrentStatePool, i: int, step: u64)
        requires
            0 <= i < was.kept@.len(),
            self.kept@ == was.kept@.update(
                i,
                KeptUnit { gone: true, left_by_slot: None, ..was.kept@[i] },
            ) || self.kept_less(was, i),
            forall|j: int|
                i < j < was.kept@.len() ==> (#[trigger] was.kept@[j]).step != step
                    || was.kept@[j].gone,
        ensures
            forall|j: int|
                i <= j < self.kept@.len() ==> (#[trigger] self.kept@[j]).step != step
                    || self.kept@[j].gone,
    {
        let n = was.kept@.len() - 1;
        assert forall|j: int| i <= j < self.kept@.len() implies (#[trigger] self.kept@[j]).step
            != step || self.kept@[j].gone by {
            if self.kept@.len() == n {
                let from = if j == i {
                    n
                } else {
                    j
                };
                assert(self.kept@[j] == was.kept@[from]);
                assert(was.kept@[from].step != step || was.kept@[from].gone);
            } else if j != i {
                assert(self.kept@[j] == was.kept@[j]);
            }
        }
    }

    /// The request slot's own unit is in nobody's hands, and the request slot has none.
    pub(super) proof fn lemma_slot_released_own_unit(self, was: RecurrentStatePool, s: int)
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) == 0,
            forall|j: int|
                0 <= j < was.kept@.len() ==> (#[trigger] was.kept@[j]).left_by_slot != Some(
                    s as usize,
                ),
            self.lists() == (Lists {
                own: was.own@.update(s, 0),
                reads: was.shared_unit_to_read@.update(s, 0),
                begun: was.begun@.update(s, false),
                unit: was.unit_states@.update(
                    was.own@[s] as int,
                    StateUnit {
                        owner: UnitOwner::ScratchUnit,
                        ..was.unit_states@[was.own@[s] as int]
                    },
                ),
                ..was.lists()
            }),
        ensures
            self.loose(was.own@[s] as int) && self.used_till(
                was.own@[s] as int,
                if was.own_ran(s) {
                    was.last@[s]
                } else {
                    0
                },
            ) && self.same_facts(was) && self.none_for(was),
            forall|j: int|
                0 <= j < was.kept@.len() && (#[trigger] was.kept@[j]).left_by_slot is Some
                    ==> self.is_allocated(was.kept@[j].left_by_slot->0 as int),
            was.shared_unit_to_read@[s] != was.own@[s] && forall|x: int|
                0 <= x < was.units() && was.unit_states@[x].owner is OfferedState
                    ==> #[trigger] self.unit_states@[x].owner == was.unit_states@[x].owner,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(was.request_slot_unit_ok(s));
        let own = was.own@[s];
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            if t != s {
                assert(was.request_slot_unit_ok(t));
            }
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() && x != own implies #[trigger] self.stands(
            x,
        ) by {
            assert(was.stands(x));
        }

        reveal(RecurrentStatePool::known);
        assert forall|j: int|
            0 <= j < was.kept@.len() && (
            #[trigger] was.kept@[j]).left_by_slot is Some implies self.is_allocated(
            was.kept@[j].left_by_slot->0 as int,
        ) by {
            assert(was.claimed_or_allocated(j));
        }
    }

    /// Request slot `s` reads nothing any more that is not its own, and unit `own` went away: of
    /// all units only the one that it read may be one that nobody needs now.
    pub(super) proof fn lemma_unread(
        self,
        was: RecurrentStatePool,
        out: RecurrentStatePool,
        s: int,
        own: usize,
        until: u64,
    )
        requires
            was.inv() && 0 <= s < was.request_slots() && self.away(out, own, until)
                && out.same_facts(was) && out.none_for(was) && out.request_slots()
                == was.request_slots(),
            out.kept@ == was.kept@ && out.going@ == was.going@ && out.ended == was.ended
                && out.launched_invocation@ == was.launched_invocation@ && out.last@ == was.last@
                && out.shared_unit_to_read@ == was.shared_unit_to_read@.update(s, 0),
            forall|j: int|
                0 <= j < was.kept@.len() && (#[trigger] was.kept@[j]).left_by_slot is Some
                    ==> out.is_allocated(was.kept@[j].left_by_slot->0 as int),
            was.shared_unit_to_read@[s] == 0 || own != was.shared_unit_to_read@[s],
            forall|x: int|
                0 <= x < was.units() && was.unit_states@[x].owner is OfferedState
                    ==> #[trigger] out.unit_states@[x].owner == was.unit_states@[x].owner,
        ensures
            self.core() && self.tidy_but(was.shared_unit_to_read@[s] as int) && self.known()
                && self.same_offers(was) && self.same_facts(was) && self.none_for(was),
            was.shared_unit_to_read@[s] > 0 ==> 0 < was.shared_unit_to_read@[s] < self.units()
                && self.unit_states@[was.shared_unit_to_read@[s] as int].owner is OfferedState,
    {
        let r = was.shared_unit_to_read@[s] as int;
        was.lemma_request_slot(s);
        out.lemma_read_once(was, s, r);
        assert forall|i: int|
            0 <= i < self.kept@.len() && self.kept@[i].unit != r implies #[trigger] self.gone_read(
            i,
        ) by {
            assert(out.gone_read(i));
        }
        assert forall|i: int| 0 <= i < self.going@.len() implies #[trigger] self.release_is_pending(
            i,
        ) by {
            if i < out.going@.len() {
                assert(out.release_is_pending(i));
            }
        }
        reveal(RecurrentStatePool::known);
        assert forall|i: int|
            0 <= i < self.kept@.len() implies #[trigger] self.claimed_or_allocated(i) by {
            assert(was.claimed_or_allocated(i));
            assert(was.kept@[i].left_by_slot is Some ==> out.is_allocated(
                was.kept@[i].left_by_slot->0 as int,
            ));
        }
        self.lemma_known(was);
        self.lemma_same_steps(out);
        self.lemma_same_twice(out, was);
        if r > 0 {
            reveal(RecurrentStatePool::core);
            reveal(RecurrentStatePool::list_entries_ok);
            reveal(RecurrentStatePool::loose);
            assert(was.request_slot_unit_ok(s));
            assert(was.stands(r));
            let at = was.unit_states@[r].owner->OfferedState_kept_index;
            assert(self.kept_ok(at));
        }
    }

    /// After a move that left what each request slot had left for others: request slot `s` has no
    /// state there that nobody claimed.
    pub(super) proof fn lemma_none_of(self, was: RecurrentStatePool, s: usize)
        requires
            self.inv() && self.same_offers(was),
            forall|j: int|
                0 <= j < was.kept@.len() ==> (#[trigger] was.kept@[j]).left_by_slot != Some(s),
        ensures
            forall|j: int|
                0 <= j < self.kept@.len() ==> (#[trigger] self.kept@[j]).left_by_slot != Some(s),
    {
        reveal(RecurrentStatePool::known);
        reveal(RecurrentStatePool::same_offers);
        assert forall|j: int| 0 <= j < self.kept@.len() implies (
        #[trigger] self.kept@[j]).left_by_slot != Some(s) by {
            if self.kept@[j].left_by_slot == Some(s) {
                assert(self.claimed_or_allocated(j));
                let n = self.kept@[j].step as nat;
                assert(self.unclaimed(s as int, n));
                assert(was.unclaimed(s as int, n));
            }
        }
    }

    pub(super) proof fn lemma_ended(
        self,
        first: RecurrentStatePool,
        was: RecurrentStatePool,
        all: RecurrentStatePool,
        away: RecurrentStatePool,
        s: usize,
    )
        requires
            first.inv() && first.is_allocated(s as int) && was.inv() && was.same_request_slots(
                first,
            ) && was.same_content(first) && was.others_say(first, s),
            forall|j: int|
                0 <= j < was.kept@.len() ==> (#[trigger] was.kept@[j]).left_by_slot != Some(s),
            all.passed(was, s as int) && all.unjudged_step_count(s as int) == 0 && self.inv()
                && away.same_offers(all) && away.same_facts(all) && away.none_for(all),
            away.lists().own == all.own@.update(s as int, 0) && away.lists().reads
                == all.shared_unit_to_read@.update(s as int, 0) && away.lists().begun
                == all.begun@.update(s as int, false),
            away.last@ == all.last@ && away.cut@ == all.cut@ && away.unjudged_units@
                == all.unjudged_units@ && away.most == all.most,
            all.shared_unit_to_read@[s as int] == 0 ==> self == away,
            all.shared_unit_to_read@[s as int] > 0 ==> self.same_offers(away) && self.same_content(
                away,
            ) && self.same_request_slots(away),
        ensures
            self.no_state_new(first, -1) && self.unchanged_except(first, s as int)
                && !self.is_allocated(s as int) && self.unjudged_step_count(s as int) == 0,
            forall|n: nat| #[trigger] self.claimed(n) == first.claimed(n),
            forall|t: int, n: nat| #[trigger]
                self.unclaimed(t, n) == (first.unclaimed(t, n) && t != s),
    {
        was.lemma_request_slots_stay(first, s as int);
        self.lemma_request_slots_stay(all, s as int);
        self.lemma_but_twice(all, was, s as int);
        self.lemma_but_twice(was, first, s as int);
        away.lemma_itself(-1);
        was.lemma_no_state(first);
        self.lemma_no_state(all);
        self.lemma_no_state_twice(all, was);
        self.lemma_no_state_twice(was, first);
        self.lemma_same_twice(away, all);
        self.lemma_same_twice(all, was);
        reveal(RecurrentStatePool::same_offers);
        assert forall|n: nat| #[trigger] self.claimed(n) == first.claimed(n) by {
            assert(self.claimed(n) == was.claimed(n));
        }
        assert forall|t: int, n: nat| #[trigger]
            self.unclaimed(t, n) == (first.unclaimed(t, n) && t != s) by {
            assert(self.unclaimed(t, n) == was.unclaimed(t, n));
        }
    }

    pub(super) proof fn lemma_over(self, was: RecurrentStatePool)
        requires
            was.inv() && self.lists() == (Lists { ended: self.ended, ..was.lists() }) && was.ended
                <= self.ended,
        ensures
            self.core(),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|j: int| 0 <= j < self.kept@.len() implies #[trigger] self.kept_ok(j) by {
            assert(was.kept_ok(j));
        }
        assert forall|t: int|
            0 <= t < self.request_slots() implies #[trigger] self.request_slot_unit_ok(t) by {
            assert(was.request_slot_unit_ok(t));
        }
        assert forall|t: int, q: int|
            0 <= t < self.request_slots() && 0 <= q < self.unjudged_step_count(
                t,
            ) implies #[trigger] self.unjudged_unit_ok(t, q) by {
            assert(was.unjudged_unit_ok(t, q));
        }
        assert forall|x: int| 0 <= x < self.units() implies #[trigger] self.stands(x) by {
            assert(was.stands(x));
        }

    }

    /// Entry `i` left the list of the units that wait, and those after it wait for a record that
    /// runs.
    pub(super) proof fn lemma_none_over(self, was: RecurrentStatePool, i: int)
        requires
            0 <= i < was.going@.len() && self.ended == was.ended && self.going@.len()
                == was.going@.len() - 1,
            forall|j: int|
                0 <= j < self.going@.len() ==> #[trigger] self.going@[j] == was.going@[if j == i {
                    was.going@.len() - 1
                } else {
                    j
                }],
            forall|j: int| i < j < was.going@.len() ==> #[trigger] was.release_is_pending(j),
        ensures
            forall|j: int| i <= j < self.going@.len() ==> #[trigger] self.release_is_pending(j),
    {
        assert forall|j: int| i <= j < self.going@.len() implies #[trigger] self.release_is_pending(
            j,
        ) by {
            assert(was.release_is_pending(
                if j == i {
                    was.going@.len() - 1
                } else {
                    j
                },
            ));
        }
    }

    /// The request slots have their units, and each state that stays is where it was: so every unit
    /// holds what it held.
    proof fn lemma_all_held(self, was: RecurrentStatePool)
        requires
            was.core() && self.core() && self.same_content(was) && self.kept@ == was.kept@,
        ensures
            self.same_unit_states(was),
    {
        reveal(RecurrentStatePool::same_unit_states);
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert forall|u: int| 0 <= u < was.units() implies #[trigger] self.state_in(u)
            == was.state_in(u) by {
            assert(self.unit_states@[u].state_step == was.unit_states@[u].state_step);
            assert(was.stands(u) && self.stands(u));
            if let UnitOwner::OfferedState { kept_index: at } = was.unit_states@[u].owner {
                assert(self.kept_ok(at));
            }
            if self.is_kept_for(u) {
                assert(was.is_kept_for(u));
            }
        }
    }

    pub(super) proof fn lemma_all_over(self, was: RecurrentStatePool, start: RecurrentStatePool)
        requires
            was.inv() && start.lists() == (Lists { ended: start.ended, ..was.lists() }) && was.ended
                <= start.ended <= was.launched_invocation@,
            self.core() && self.same_request_slots(start) && self.same_content(start) && self.kept@
                == was.kept@,
            forall|j: int| 0 <= j < self.going@.len() ==> #[trigger] self.release_is_pending(j),
        ensures
            self.inv() && self.no_state_new(was, -1) && self.same_unit_states(was)
                && self.unchanged_except(was, -1) && self.same_offers(was),
    {
        self.lemma_all_held(was);
        assert forall|j: int|
            0 <= j < self.kept@.len() && self.kept@[j].unit != 0 implies #[trigger] self.gone_read(
            j,
        ) by {
            assert(was.gone_read(j));
        }
        self.lemma_no_state(was);
        self.lemma_same_steps(was);
        self.lemma_still_theirs(was);
        self.lemma_known(was);
        self.lemma_request_slots_stay(was, -1);
    }
}

} // verus!
