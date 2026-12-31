//! What a move leaves as it was, said once for all moves: the words and the states of other request
//! slots, what is offered, and that no unit is kept back.
#[cfg(verus_keep_ghost)]
use super::{KeptUnit, UnitOwner};
use super::RecurrentStatePool;
use vstd::prelude::*;

verus! {

impl RecurrentStatePool {
    /// How many units there are, the empty one with them.
    pub fn unit_count(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.units(),
    {
        proof {
            reveal(RecurrentStatePool::core);
            reveal(RecurrentStatePool::list_entries_ok);
        }
        self.place.len()
    }

    /// What stands in the lists of request slot `s`.
    pub(super) proof fn lemma_request_slot(self, s: int)
        requires
            self.core() && 0 <= s < self.request_slots(),
        ensures
            self.lens() && self.request_slot_unit_ok(s),
            forall|j: int|
                0 <= j < self.unjudged_step_count(s) ==> #[trigger] self.unjudged_unit_ok(s, j),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
    }

    /// Nothing is said of a record after the last one that was launched.
    pub(super) proof fn lemma_known(self, was: RecurrentStatePool)
        requires
            was.known() && was.launched_invocation@ <= self.launched_invocation@ && self.ended
                <= self.launched_invocation@,
            self.last@.len() == was.last@.len() && self.unit_states@.len()
                == was.unit_states@.len(),
            forall|s: int|
                0 <= s < was.last@.len() ==> #[trigger] self.last@[s] <= self.launched_invocation@
                    || self.last@[s] == was.last@[s],
            forall|u: int|
                0 <= u < was.unit_states@.len() ==> (#[trigger] self.unit_states@[u]).used
                    <= self.launched_invocation@ || self.unit_states@[u].used
                    == was.unit_states@[u].used,
            forall|u: int|
                0 <= u < was.unit_states@.len() ==> (#[trigger] self.unit_states@[u]).written
                    <= self.launched_invocation@ || self.unit_states@[u].written
                    == was.unit_states@[u].written,
            forall|i: int| 0 <= i < self.kept@.len() ==> #[trigger] self.claimed_or_allocated(i),
        ensures
            self.known(),
    {
        reveal(RecurrentStatePool::known);
        assert forall|s: int| 0 <= s < self.last@.len() implies #[trigger] self.last@[s]
            <= self.launched_invocation@ by {
            assert(was.last@[s] <= was.launched_invocation@);
        }
        assert forall|u: int| 0 <= u < self.unit_states@.len() implies (
        #[trigger] self.unit_states@[u]).used <= self.launched_invocation@
            && self.unit_states@[u].written <= self.launched_invocation@ by {
            assert(was.unit_states@[u].used <= was.launched_invocation@);
        }
    }

    /// The states that stay are of the same request slots, and each that had a unit has it still.
    pub(super) proof fn lemma_still_theirs(self, was: RecurrentStatePool)
        requires
            was.known() && self.own@.len() == was.own@.len() && forall|t: int|
                0 <= t < was.own@.len() && was.own@[t] > 0 ==> #[trigger] self.own@[t] > 0,
            was.launched_invocation@ <= self.launched_invocation@ && self.kept@.len()
                == was.kept@.len(),
            forall|i: int|
                0 <= i < was.kept@.len() ==> (#[trigger] self.kept@[i]).left_by_slot
                    == was.kept@[i].left_by_slot && self.kept@[i].gone == was.kept@[i].gone && (
                self.kept@[i].last == was.kept@[i].last || self.kept@[i].last
                    <= self.launched_invocation@),
        ensures
            forall|i: int| 0 <= i < self.kept@.len() ==> #[trigger] self.claimed_or_allocated(i),
    {
        reveal(RecurrentStatePool::known);
        assert forall|i: int|
            0 <= i < self.kept@.len() implies #[trigger] self.claimed_or_allocated(i) by {
            assert(was.claimed_or_allocated(i));
            assert(self.kept@[i].left_by_slot == was.kept@[i].left_by_slot);
            if let Some(s) = self.kept@[i].left_by_slot {
                assert(self.own@[s as int] > 0);
            }
        }
    }

    /// Nothing moved for anybody.
    pub proof fn lemma_itself(self, s: int)
        ensures
            self.unchanged_except(self, s) && self.same_offers(self) && self.same_inside(self)
                && self.no_state_new(self, -1) && self.same_unit_states(self),
    {
        reveal(RecurrentStatePool::same_unit_states);
        reveal(RecurrentStatePool::unchanged_except);
        reveal(RecurrentStatePool::same_offers);
        reveal(RecurrentStatePool::same_unjudged_units);
        reveal(RecurrentStatePool::same_inside);
        reveal(RecurrentStatePool::no_state_new);
    }

    /// What is offered is the same over two moves.
    pub proof fn lemma_same_twice(self, mid: RecurrentStatePool, was: RecurrentStatePool)
        requires
            self.same_offers(mid) && mid.same_offers(was),
        ensures
            self.same_offers(was),
    {
        reveal(RecurrentStatePool::same_offers);
        assert forall|n: nat| #[trigger] self.offers(n) == was.offers(n) by {
            assert(self.offers(n) == mid.offers(n));
        }
        assert forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n) by {
            assert(self.claimed(n) == mid.claimed(n));
        }
        assert forall|s: int, n: nat| #[trigger] self.unclaimed(s, n) == was.unclaimed(s, n) by {
            assert(self.unclaimed(s, n) == mid.unclaimed(s, n));
        }
    }

    /// The same content, and nobody has a unit that nobody had: so no state came.
    pub(super) proof fn lemma_no_state(self, was: RecurrentStatePool)
        requires
            self.same_facts(was) && self.none_for(was),
        ensures
            self.no_state_new(was, -1),
    {
        reveal(RecurrentStatePool::no_state_new);
        assert forall|u: int|
            0 <= u < was.units() && u != -1 && #[trigger] self.state_in(
                u,
            ) is Some implies self.state_in(u) == was.state_in(u) by {
            assert(self.is_kept_for(u));
            assert(was.is_kept_for(u));
            assert(self.unit_states@[u].state_step == was.unit_states@[u].state_step);
        }
    }

    /// Each unit holds the same over two moves.
    pub proof fn lemma_held_twice(self, mid: RecurrentStatePool, was: RecurrentStatePool)
        requires
            self.same_unit_states(mid) && mid.same_unit_states(was),
        ensures
            self.same_unit_states(was),
    {
        reveal(RecurrentStatePool::same_unit_states);
        assert forall|u: int| 0 <= u < was.units() implies #[trigger] self.state_in(u)
            == was.state_in(u) by {
            assert(self.state_in(u) == mid.state_in(u));
        }
    }

    /// No state came in either of two moves.
    pub proof fn lemma_no_state_twice(self, mid: RecurrentStatePool, was: RecurrentStatePool)
        requires
            self.no_state_new(mid, -1) && mid.no_state_new(was, -1) && mid.units() == was.units(),
        ensures
            self.no_state_new(was, -1),
    {
        reveal(RecurrentStatePool::no_state_new);
        assert forall|u: int|
            0 <= u < was.units() && u != -1 && #[trigger] self.state_in(
                u,
            ) is Some implies self.state_in(u) == was.state_in(u) by {
            assert(self.state_in(u) == mid.state_in(u));
        }
    }

    /// Nothing of request slot `t` moved in either of two moves.
    pub proof fn lemma_stays_twice(self, mid: RecurrentStatePool, was: RecurrentStatePool, t: int)
        requires
            self.slot_unchanged(mid, t) && mid.slot_unchanged(was, t),
        ensures
            self.slot_unchanged(was, t),
    {
        reveal(RecurrentStatePool::same_unjudged_units);
        assert forall|j: int|
            0 <= j < was.unjudged_step_count(t) implies #[trigger] self.same_unjudged_unit(
            was,
            t,
            j,
        ) by {
            assert(mid.same_unjudged_unit(was, t, j) && self.same_unjudged_unit(mid, t, j));
        }
    }

    /// What the request slots beside `s` see is the same over two moves.
    pub proof fn lemma_but_twice(self, mid: RecurrentStatePool, was: RecurrentStatePool, s: int)
        requires
            self.unchanged_except(mid, s) && mid.unchanged_except(was, s),
        ensures
            self.unchanged_except(was, s),
    {
        reveal(RecurrentStatePool::unchanged_except);
        assert forall|t: int|
            0 <= t < was.request_slots() && t != s implies #[trigger] self.slot_unchanged(
            was,
            t,
        ) by {
            assert(self.slot_unchanged(mid, t) && mid.slot_unchanged(was, t));
            self.lemma_stays_twice(mid, was, t);
        }
        assert forall|u: int| 0 <= u < was.units() implies #[trigger] was.at(u).used <= self.at(
            u,
        ).used by {
            assert(was.at(u).used <= mid.at(u).used && mid.at(u).used <= self.at(u).used);
        }
    }

    /// Each entry of `self` but those that `skip` names is one of `was`, and the other way round:
    /// so what they say is the same, for the steps and the request slots that no skipped entry is
    /// of.
    pub(super) proof fn lemma_said(
        self,
        was: RecurrentStatePool,
        x: Option<nat>,
        to: spec_fn(int) -> int,
        from: spec_fn(int) -> int,
    )
        requires
            forall|j: int|
                0 <= j < was.kept@.len() && !(#[trigger] was.kept@[j]).gone && Some(
                    was.kept@[j].step as nat,
                ) != x ==> 0 <= to(j) < self.kept@.len() && self.kept@[to(j)].says(was.kept@[j]),
            forall|j: int|
                0 <= j < self.kept@.len() && !(#[trigger] self.kept@[j]).gone && Some(
                    self.kept@[j].step as nat,
                ) != x ==> 0 <= from(j) < was.kept@.len() && was.kept@[from(j)].says(self.kept@[j]),
        ensures
            x matches Some(n) ==> self.same_beside(was, n),
            x is None ==> self.same_offers(was),
    {
        reveal(RecurrentStatePool::same_offers);
        assert forall|n: nat| x != Some(n) implies #[trigger] self.offers(n) == was.offers(n) by {
            if was.offers(n) {
                let j = choose|j: int|
                    0 <= j < was.kept@.len() && (#[trigger] was.kept@[j]).step == n
                        && !was.kept@[j].gone;
                assert(self.kept@[to(j)].step == n);
            }
            if self.offers(n) {
                let j = choose|j: int|
                    0 <= j < self.kept@.len() && (#[trigger] self.kept@[j]).step == n
                        && !self.kept@[j].gone;
                assert(was.kept@[from(j)].step == n);
            }
        }
        assert forall|n: nat| x != Some(n) implies #[trigger] self.claimed(n) == was.claimed(n) by {
            if was.claimed(n) {
                let j = choose|j: int|
                    0 <= j < was.kept@.len() && (#[trigger] was.kept@[j]).step == n
                        && !was.kept@[j].gone && was.kept@[j].left_by_slot is None;
                assert(self.kept@[to(j)].step == n);
            }
            if self.claimed(n) {
                let j = choose|j: int|
                    0 <= j < self.kept@.len() && (#[trigger] self.kept@[j]).step == n
                        && !self.kept@[j].gone && self.kept@[j].left_by_slot is None;
                assert(was.kept@[from(j)].step == n);
            }
        }
        assert forall|s: int, n: nat| x != Some(n) implies #[trigger] self.unclaimed(s, n)
            == was.unclaimed(s, n) by {
            if was.unclaimed(s, n) {
                let j = choose|j: int|
                    0 <= j < was.kept@.len() && (#[trigger] was.kept@[j]).step == n
                        && !was.kept@[j].gone && (was.kept@[j].left_by_slot matches Some(t) && t
                        == s);
                assert(self.kept@[to(j)].step == n);
            }
            if self.unclaimed(s, n) {
                let j = choose|j: int|
                    0 <= j < self.kept@.len() && (#[trigger] self.kept@[j]).step == n
                        && !self.kept@[j].gone && (self.kept@[j].left_by_slot matches Some(t) && t
                        == s);
                assert(was.kept@[from(j)].step == n);
            }
        }
    }

    /// Each entry says the same.
    pub(super) proof fn lemma_same_steps(self, was: RecurrentStatePool)
        requires
            self.kept@.len() == was.kept@.len() && forall|i: int|
                0 <= i < was.kept@.len() ==> (#[trigger] self.kept@[i]).says(was.kept@[i]),
        ensures
            self.same_offers(was),
    {
        self.lemma_said(was, None, |j: int| j, |j: int| j);
    }

    /// The lists of the states that stay and of the units that wait are as they were, and each
    /// request slot still reads what it read: no unit is kept back.
    pub(super) proof fn lemma_still_tidy(self, was: RecurrentStatePool)
        requires
            was.tidy_but(0),
            self.kept@ == was.kept@ && self.going@ == was.going@ && self.ended == was.ended
                && self.shared_unit_to_read@.len() == was.shared_unit_to_read@.len(),
            forall|t: int|
                0 <= t < was.shared_unit_to_read@.len() && was.shared_unit_to_read@[t] > 0
                    ==> #[trigger] self.shared_unit_to_read@[t] == was.shared_unit_to_read@[t],
        ensures
            self.tidy_but(0),
    {
        assert forall|i: int|
            0 <= i < self.kept@.len() && self.kept@[i].unit != 0 implies #[trigger] self.gone_read(
            i,
        ) by {
            assert(was.gone_read(i));
            if self.kept@[i].gone {
                let s = choose|s: int|
                    0 <= s < was.shared_unit_to_read@.len()
                        && #[trigger] was.shared_unit_to_read@[s] == was.kept@[i].unit;
                assert(self.shared_unit_to_read@[s] == self.kept@[i].unit);
            }
        }
        assert forall|i: int| 0 <= i < self.going@.len() implies #[trigger] self.release_is_pending(
            i,
        ) by {
            assert(was.release_is_pending(i));
        }
    }

    /// What only request slot `s` changed leaves the others as they were.
    pub(super) proof fn lemma_request_slots_stay(self, was: RecurrentStatePool, s: int)
        requires
            was.core() && self.core() && self.request_slots() == was.request_slots() && self.units()
                == was.units() && self.most == was.most,
            forall|t: int|
                0 <= t < was.request_slots() && t != s ==> #[trigger] self.own@[t] == was.own@[t]
                    && self.shared_unit_to_read@[t] == was.shared_unit_to_read@[t] && self.last@[t]
                    == was.last@[t] && self.begun@[t] == was.begun@[t] && self.cut@[t]
                    == was.cut@[t] && self.unjudged_units@[t] == was.unjudged_units@[t],
            forall|x: int|
                0 <= x < was.units() ==> (#[trigger] self.unit_states@[x]).used
                    >= was.unit_states@[x].used,
            forall|x: int|
                0 <= x < was.units() && was.others(x, s) ==> (
                #[trigger] self.unit_states@[x]).state_step == was.unit_states@[x].state_step
                    && self.unit_states@[x].written == was.unit_states@[x].written,
        ensures
            self.unchanged_except(was, s),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::unchanged_except);
        reveal(RecurrentStatePool::same_unjudged_units);
        assert forall|t: int|
            0 <= t < was.request_slots() && t != s implies #[trigger] self.slot_unchanged(
            was,
            t,
        ) by {
            assert(was.request_slot_unit_ok(t));
            assert(self.own@[t] == was.own@[t]);
            if was.is_allocated(t) {
                let r = was.reads(t) as int;
                assert(self.unit_states@[r].state_step == was.unit_states@[r].state_step);
            }
            assert forall|j: int|
                0 <= j < was.unjudged_step_count(t) implies #[trigger] self.same_unjudged_unit(
                was,
                t,
                j,
            ) by {
                assert(was.unjudged_unit_ok(t, j));
                assert(self.unit_states@[was.unjudged_unit(t, j) as int].state_step
                    == was.unit_states@[was.unjudged_unit(t, j) as int].state_step);
            }
        }
        assert forall|u: int| 0 <= u < was.units() implies #[trigger] was.at(u).used <= self.at(
            u,
        ).used by {
            assert(self.unit_states@[u].used >= was.unit_states@[u].used);
        }
    }

    /// The unit of entry `i` is in no other entry.
    pub(super) proof fn lemma_one_place(self, i: int)
        requires
            self.core() && 0 <= i < self.kept@.len(),
        ensures
            forall|j: int|
                0 <= j < self.kept@.len() && j != i ==> (#[trigger] self.kept@[j]).unit
                    != self.kept@[i].unit,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert(self.kept_ok(i));
        assert forall|j: int| 0 <= j < self.kept@.len() && j != i implies (
        #[trigger] self.kept@[j]).unit != self.kept@[i].unit by {
            assert(self.kept_ok(j));
        }
    }

    /// An entry that was offered no longer left the list: the same states are offered.
    pub(super) proof fn lemma_less_offers(self, was: RecurrentStatePool, i: int)
        requires
            0 <= i < was.kept@.len() && was.kept@[i].gone && self.kept_less(was, i),
        ensures
            self.same_offers(was),
    {
        let n = was.kept@.len() - 1;
        self.lemma_said(
            was,
            None,
            |j: int|
                if j == n {
                    i
                } else {
                    j
                },
            |j: int|
                if j == i {
                    n
                } else {
                    j
                },
        );
    }

    /// Two moves, of which one left everything that is offered and the other all but step `x`.
    pub(super) proof fn lemma_same_and_beside(
        self,
        mid: RecurrentStatePool,
        was: RecurrentStatePool,
        x: nat,
    )
        requires
            self.same_offers(mid) || self.same_beside(mid, x),
            mid.same_beside(was, x),
        ensures
            self.same_beside(was, x),
    {
        reveal(RecurrentStatePool::same_offers);
        assert forall|n: nat| n != x implies #[trigger] self.offers(n) == was.offers(n) by {
            assert(self.offers(n) == mid.offers(n));
        }
        assert forall|n: nat| n != x implies #[trigger] self.claimed(n) == was.claimed(n) by {
            assert(self.claimed(n) == mid.claimed(n));
        }
        assert forall|s: int, n: nat| n != x implies #[trigger] self.unclaimed(s, n)
            == was.unclaimed(s, n) by {
            assert(self.unclaimed(s, n) == mid.unclaimed(s, n));
        }
    }

    /// The entries of step `x` are of no request slot any more.
    pub(super) proof fn lemma_claimed(self, was: RecurrentStatePool, x: nat)
        requires
            self.kept@.len() == was.kept@.len(),
            forall|j: int|
                0 <= j < was.kept@.len() ==> #[trigger] self.kept@[j] == if was.kept@[j].step == x {
                    KeptUnit { left_by_slot: None, ..was.kept@[j] }
                } else {
                    was.kept@[j]
                },
        ensures
            forall|n: nat| #[trigger] self.offers(n) == was.offers(n),
            forall|n: nat| #[trigger]
                self.claimed(n) == (was.claimed(n) || n == x && was.offers(n)),
            forall|s: int, n: nat| #[trigger]
                self.unclaimed(s, n) == (was.unclaimed(s, n) && n != x),
    {
        self.lemma_said(was, Some(x), |j: int| j, |j: int| j);
        if was.offers(x) {
            let i = choose|i: int|
                0 <= i < was.kept@.len() && (#[trigger] was.kept@[i]).step == x
                    && !was.kept@[i].gone;
            assert(self.kept@[i].step == x && self.kept@[i].left_by_slot is None);
        }
        if self.offers(x) {
            let i = choose|i: int|
                0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == x
                    && !self.kept@[i].gone;
            assert(was.kept@[i].step == x);
        }
    }

    pub(super) proof fn lemma_others_twice(
        self,
        mid: RecurrentStatePool,
        was: RecurrentStatePool,
        s: usize,
    )
        requires
            self.others_say(mid, s) && mid.others_say(was, s),
        ensures
            self.others_say(was, s),
    {
        assert forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n) by {
            assert(self.claimed(n) == mid.claimed(n));
        }
        assert forall|t: int, n: nat| t != s implies #[trigger] self.unclaimed(t, n)
            == was.unclaimed(t, n) by {
            assert(self.unclaimed(t, n) == mid.unclaimed(t, n));
        }
    }

    /// Entry `i`, which was request slot `s`'s, was marked or left the list; behind it no entry was
    /// the request slot's.
    pub(super) proof fn lemma_dropped(self, was: RecurrentStatePool, i: int, s: usize)
        requires
            0 <= i < was.kept@.len() && was.kept@[i].left_by_slot == Some(s),
            self.kept@ == was.kept@.update(
                i,
                KeptUnit { gone: true, left_by_slot: None, ..was.kept@[i] },
            ) || self.kept_less(was, i),
            forall|j: int|
                i < j < was.kept@.len() ==> (#[trigger] was.kept@[j]).left_by_slot != Some(s),
        ensures
            self.others_say(was, s),
            forall|j: int|
                i <= j < self.kept@.len() ==> (#[trigger] self.kept@[j]).left_by_slot != Some(s),
    {
        let n = was.kept@.len() - 1;
        let less = self.kept@.len() == n;
        assert forall|j: int| 0 <= j < was.kept@.len() && j != i implies ({
            let to = if less && j == n {
                i
            } else {
                j
            };
            0 <= to < self.kept@.len() && self.kept@[to] == #[trigger] was.kept@[j]
        }) by {
            let to = if less && j == n {
                i
            } else {
                j
            };
            assert(self.kept@[to] == was.kept@[j]);
        }
        assert forall|j: int|
            0 <= j < self.kept@.len() && !(#[trigger] self.kept@[j]).gone implies ({
            let from = if less && j == i {
                n
            } else {
                j
            };
            0 <= from < was.kept@.len() && was.kept@[from] == self.kept@[j]
        }) by {}
        assert forall|m: nat| #[trigger] self.claimed(m) == was.claimed(m) by {
            if was.claimed(m) {
                let j = choose|j: int|
                    0 <= j < was.kept@.len() && (#[trigger] was.kept@[j]).step == m
                        && !was.kept@[j].gone && was.kept@[j].left_by_slot is None;
                assert(self.kept@[if less && j == n {
                    i
                } else {
                    j
                }].step == m);
            }
            if self.claimed(m) {
                let j = choose|j: int|
                    0 <= j < self.kept@.len() && (#[trigger] self.kept@[j]).step == m
                        && !self.kept@[j].gone && self.kept@[j].left_by_slot is None;
                assert(was.kept@[if less && j == i {
                    n
                } else {
                    j
                }].step == m);
            }
        }
        assert forall|t: int, m: nat| t != s implies #[trigger] self.unclaimed(t, m)
            == was.unclaimed(t, m) by {
            if was.unclaimed(t, m) {
                let j = choose|j: int|
                    0 <= j < was.kept@.len() && (#[trigger] was.kept@[j]).step == m
                        && !was.kept@[j].gone && (was.kept@[j].left_by_slot matches Some(x) && x
                        == t);
                assert(self.kept@[if less && j == n {
                    i
                } else {
                    j
                }].step == m);
            }
            if self.unclaimed(t, m) {
                let j = choose|j: int|
                    0 <= j < self.kept@.len() && (#[trigger] self.kept@[j]).step == m
                        && !self.kept@[j].gone && (self.kept@[j].left_by_slot matches Some(x) && x
                        == t);
                assert(was.kept@[if less && j == i {
                    n
                } else {
                    j
                }].step == m);
            }
        }
    }

    /// One entry more, a request slot's.
    pub(super) proof fn lemma_said_beside_last(self, was: RecurrentStatePool)
        requires
            self.kept@.len() == was.kept@.len() + 1 && forall|i: int|
                0 <= i < was.kept@.len() ==> #[trigger] self.kept@[i] == was.kept@[i],
            self.kept@.last().left_by_slot is Some && !self.kept@.last().gone,
        ensures
            forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n),
            forall|t: int, n: nat| #[trigger]
                self.unclaimed(t, n) == (was.unclaimed(t, n) || self.kept@.last().left_by_slot->0
                    == t && n == self.kept@.last().step),
    {
        let at = was.kept@.len() as int;
        assert(self.kept@[at] == self.kept@.last());
        assert forall|n: nat| #[trigger] self.claimed(n) == was.claimed(n) by {
            if was.claimed(n) {
                let i = choose|i: int|
                    0 <= i < was.kept@.len() && (#[trigger] was.kept@[i]).step == n
                        && !was.kept@[i].gone && was.kept@[i].left_by_slot is None;
                assert(self.kept@[i] == was.kept@[i]);
            }
            if self.claimed(n) {
                let i = choose|i: int|
                    0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n
                        && !self.kept@[i].gone && self.kept@[i].left_by_slot is None;
                assert(was.kept@[i] == self.kept@[i]);
            }
        }
        assert forall|t: int, n: nat| #[trigger]
            self.unclaimed(t, n) == (was.unclaimed(t, n) || self.kept@.last().left_by_slot->0 == t
                && n == self.kept@.last().step) by {
            if was.unclaimed(t, n) {
                let i = choose|i: int|
                    0 <= i < was.kept@.len() && (#[trigger] was.kept@[i]).step == n
                        && !was.kept@[i].gone && (was.kept@[i].left_by_slot matches Some(x) && x
                        == t);
                assert(self.kept@[i] == was.kept@[i]);
            }
            if self.unclaimed(t, n) {
                let i = choose|i: int|
                    0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n
                        && !self.kept@[i].gone && (self.kept@[i].left_by_slot matches Some(x) && x
                        == t);
                if i < at {
                    assert(was.kept@[i] == self.kept@[i]);
                }
            }
        }
    }

    /// Request slot `s` has read unit `r`, or reads none that stays: of all units only `r` may be
    /// one that nobody needs now.
    pub(super) proof fn lemma_read_once(self, was: RecurrentStatePool, s: int, r: int)
        requires
            was.tidy_but(0) && 0 <= s < was.shared_unit_to_read@.len()
                && was.shared_unit_to_read@[s] == r,
            self.kept@ == was.kept@ && self.going@ == was.going@ && self.ended == was.ended
                && self.shared_unit_to_read@ == was.shared_unit_to_read@.update(s, 0),
        ensures
            self.tidy_but(r),
            self.same_offers(was),
    {
        self.lemma_same_steps(was);
        assert forall|i: int|
            0 <= i < self.kept@.len() && self.kept@[i].unit != r implies #[trigger] self.gone_read(
            i,
        ) by {
            if self.kept@[i].unit != 0 {
                assert(was.gone_read(i));
                if self.kept@[i].gone {
                    let t = choose|t: int|
                        0 <= t < was.shared_unit_to_read@.len()
                            && #[trigger] was.shared_unit_to_read@[t] == was.kept@[i].unit;
                    assert(self.shared_unit_to_read@[t] == self.kept@[i].unit);
                }
            } else if r != 0 {
                assert(self.shared_unit_to_read@[s] == 0);
            }
        }
        assert forall|i: int| 0 <= i < self.going@.len() implies #[trigger] self.release_is_pending(
            i,
        ) by {
            assert(was.release_is_pending(i));
        }
    }
}

} // verus!
