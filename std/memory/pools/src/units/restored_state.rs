//! **A state comes into a request slot's own unit by a copy**
//! ([`RecurrentStatePool::restore_state`]), and not by a record that ran its step.
use super::*;

verus! {

impl RecurrentStatePool {
    /// **Every record that used the request slot's own unit is over, while nothing ran there and no
    /// step waits for a verdict**: the unit was free when the request slot got it, and no record
    /// has used it since. So a copy may bring a state into it, whatever step runs beside.
    pub proof fn lemma_own_rests(self, s: int)
        requires
            self.inv() && self.is_allocated(s) && self.unjudged_step_count(s) == 0 && (
            self.prior_step(s) is None || self.next_unit_words(s).read_unit != self.next_unit_words(
                s,
            ).write_unit),
        ensures
            0 < self.next_unit_words(s).write_unit < self.units() && self.at(
                self.next_unit_words(s).write_unit as int,
            ).used <= self.ended(),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert(self.request_slot_unit_ok(s));
    }

    /// **The state after the older step `end` comes into the request slot's own unit, by a copy**:
    /// the request slot goes on from there, and not from the state that it was to read, if there
    /// was one. The result is the unit. The request slot must not be left before the copy has
    /// ended.
    ///
    /// A copy is no record, so nothing is said of one that wrote the unit. The request slot was in
    /// no record since it got its unit, or since its last state came to stay; that is why its last
    /// record counts as over here.
    pub fn restore_state(&mut self, s: usize, end: u64) -> (u: usize)
        requires
            old(self).inv() && old(self).is_allocated(s as int) && old(self).unjudged_step_count(
                s as int,
            ) == 0,
            // Nothing ran in its own unit.
            old(self).prior_step(s as int) is None || old(self).next_unit_words(s as int).read_unit
                != old(self).next_unit_words(s as int).write_unit,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), s as int)
                && final(self).same_offers(*old(self)) && final(self).ended() == old(self).ended()
                && final(self).launched() == old(self).launched(),
            u == old(self).next_unit_words(s as int).write_unit && final(self).next_unit_words(
                s as int,
            ) == (UnitWords { read_unit: u, has_prior_state: true, write_unit: u })
                && final(self).prior_step(s as int) == Some(end as nat),
            0 < u < old(self).units() && final(self).is_allocated(s as int)
                && final(self).unjudged_step_count(s as int) == 0 && final(self).last(s as int)
                == old(self).ended() && final(self).no_state_new(*old(self), u as int),
            final(self).at_batched_request_end(s as int) && final(self).free_unit_count() >= old(
                self,
            ).free_unit_count(),
    {
        let ghost was = *self;
        proof {
            self.lemma_request_slot(s as int);
        }
        let (own, r) = (self.own[s], self.shared_unit_to_read[s]);
        self.shared_unit_to_read.set(s, 0);
        self.begun.set(s, true);
        self.cut.set(s, false);
        self.last.set(s, self.ended);
        proof {
            self.unit_states@ = self.unit_states@.update(
                own as int,
                StateUnit { state_step: Some(end as nat), ..self.unit_states@[own as int] },
            );
            self.lemma_state_came(was, s as int, end);
        }
        let ghost came = *self;
        if r > 0 {
            self.let_out(r);
        }
        proof {
            self.lemma_state_in(was, came, s as int, end);
        }
        own
    }

    /// The state after `end` is in the request slot's own unit, which no record uses, and the
    /// request slot reads it next.
    spec fn state_is_own(self, was: RecurrentStatePool, s: int, end: u64) -> bool {
        let own = was.own@[s] as int;
        self.lists() == (Lists {
            reads: was.shared_unit_to_read@.update(s, 0),
            begun: was.begun@.update(s, true),
            cut: was.cut@.update(s, false),
            last: was.last@.update(s, was.ended),
            unit: was.unit_states@.update(
                own,
                StateUnit { state_step: Some(end as nat), ..was.unit_states@[own] },
            ),
            ..was.lists()
        })
    }

    proof fn lemma_state_came(self, was: RecurrentStatePool, s: int, end: u64)
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) == 0 && !was.own_ran(s)
                && self.state_is_own(was, s, end),
        ensures
            self.core() && self.tidy_but(was.shared_unit_to_read@[s] as int) && self.known()
                && self.same_offers(was),
            was.shared_unit_to_read@[s] > 0 ==> 0 < was.shared_unit_to_read@[s] < self.units()
                && self.unit_states@[was.shared_unit_to_read@[s] as int].owner is OfferedState
                && was.shared_unit_to_read@[s] != was.own@[s],
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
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

    proof fn lemma_state_in(
        self,
        was: RecurrentStatePool,
        came: RecurrentStatePool,
        s: int,
        end: u64,
    )
        requires
            was.inv() && was.is_allocated(s) && was.unjudged_step_count(s) == 0 && !was.own_ran(s)
                && came.state_is_own(was, s, end) && came.same_offers(was) && came.core(),
            came.tidy_but(was.shared_unit_to_read@[s] as int) && came.known(),
            was.shared_unit_to_read@[s] == 0 ==> self == came,
            was.shared_unit_to_read@[s] > 0 ==> self.inv() && self.same_offers(came)
                && self.same_content(came) && self.same_request_slots(came)
                && self.free_unit_count() >= came.free_unit_count(),
        ensures
            self.inv() && self.unchanged_except(was, s) && self.same_offers(was)
                && self.no_state_new(was, was.own@[s] as int) && self.free_unit_count()
                >= was.free_unit_count(),
            self.prior_step(s) == Some(end as nat) && self.next_unit_words(s) == (UnitWords {
                read_unit: was.own@[s],
                has_prior_state: true,
                write_unit: was.own@[s],
            }) && self.last(s) == was.ended && self.at_batched_request_end(s) && self.is_allocated(
                s,
            ) && self.unjudged_step_count(s) == 0,
    {
        was.lemma_request_slot(s);
        let own = was.own@[s] as int;
        assert(self.no_state_new(was, own)) by {
            reveal(RecurrentStatePool::no_state_new);
            assert forall|u: int|
                0 <= u < was.units() && u != own && #[trigger] self.state_in(
                    u,
                ) is Some implies self.state_in(u) == was.state_in(u) by {
                assert(self.is_kept_for(u) && came.is_kept_for(u));
                assert(came.unit_states@[u] == was.unit_states@[u]);
                assert(self.unit_states@[u].state_step == came.unit_states@[u].state_step);
            }
        }
        came.lemma_itself(-1);
        self.lemma_same_twice(came, was);
        assert forall|x: int| 0 <= x < was.units() && was.others(x, s) implies (
        #[trigger] self.unit_states@[x]).state_step == was.unit_states@[x].state_step
            && self.unit_states@[x].written == was.unit_states@[x].written by {
            assert(x != own);
            assert(came.unit_states@[x] == was.unit_states@[x]);
        }
        assert forall|x: int| 0 <= x < was.units() implies (#[trigger] self.unit_states@[x]).used
            >= was.unit_states@[x].used by {
            assert(came.unit_states@[x].used == was.unit_states@[x].used);
        }
        self.lemma_request_slots_stay(was, s);
        assert(self.unit_states@[own].state_step == came.unit_states@[own].state_step);
    }
}

} // verus!
