//! **The kept states of a session, as calls of its stores**: a request begins after one
//! ([`Stores::begin_state`]), a request slot leaves one for others ([`Stores::offer_slot_state`]),
//! and the prefix cache takes one for a page of its tree ([`Stores::claim_state`]). A model without
//! states has no units, and then nothing moves.
use super::*;

verus! {

impl Stores {
    /// How many units there are, the empty one included.
    pub fn unit_count(&self) -> (n: usize)
        requires
            self.inv() && self.units() is Some,
        ensures
            n == self.units()->0.units(),
    {
        match &self.units {
            Some(u) => u.unit_count(),
            None => 0,
        }
    }

    /// Whether the model keeps states.
    pub fn keeps_states(&self) -> (b: bool)
        ensures
            b == self.units() is Some,
    {
        self.units.is_some()
    }

    /// Whether the state after step `step` is offered, so that a request may go on from it. Always
    /// `false` where the model keeps none.
    pub fn is_state_offered(&self, step: u64) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == (self.units() matches Some(u) && u.offers(step as nat)),
    {
        match &self.units {
            Some(u) => u.is_offered(step),
            None => false,
        }
    }

    /// Whether no record on its way uses the recurrent state after step `step` that a request may
    /// begin from (`RecurrentStatePool::is_rested`).
    pub fn is_state_rested(&self, step: u64) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> (self.units() matches Some(u) ==> u.rested(step as nat)),
    {
        proof {
            self.lemma_records();
        }
        match &self.units {
            Some(u) => u.is_rested(step),
            None => true,
        }
    }

    /// Only the units moved, and only those of request slot `q`: every store is as it was, and all
    /// is right.
    pub(super) proof fn lemma_units_moved(self, was: Stores, q: int)
        requires
            was.inv() && self == (Stores { units: self.units, ..was }) && units_stand(
                was.units,
                self.units,
                q,
            ),
            self.units matches Some(u) ==> {
                &&& u.inv() && u.launched() == was.launched_invocation && u.ended()
                    == was.finished_invocation
                &&& 0 <= q < was.request_slot_holders@.len() ==> u.is_allocated(q) == (
                was.request_slot_holders@[q] is Some)
            },
        ensures
            self.inv() && self.unchanged_except(was, -1),
    {
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(holder_ids_distinct);
        reveal(moves_on);
        reveal(pass_positions_stay);
        assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
            self.request_slot_holders@,
            x,
        ) by {
            assert(was.store_right(was.request_slot_holders@, x));
        }
        if let Some(b) = self.units {
            reveal(RecurrentStatePool::unchanged_except);
            let a = was.units->0;
            assert forall|x: int|
                0 <= x < was.request_slot_holders@.len() implies #[trigger] b.is_allocated(x) == (
            was.request_slot_holders@[x] is Some) by {
                if x != q {
                    assert(b.slot_unchanged(a, x));
                    assert(a.is_allocated(x) == (was.request_slot_holders@[x] is Some));
                }
            }
        }
        self.lemma_marks_stay(was);
    }

    /// **The page that has waited longest stops waiting, and is not offered**, because the tree has
    /// a page for the same tokens from another request already. It stays its request's own.
    pub fn skip(&mut self)
        requires
            old(self).inv() && old(self).marks().len() > 0,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).next() == old(self).next(),
            final(self).marks() == old(self).marks().drop_first() && final(self).units() == old(
                self,
            ).units(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let _first = self.marks.pop_front();
        proof {
            assert(self.marks@ =~= was.marks@.drop_first());
            was.lemma_first_waits_no_more(*self);
        }
    }

    /// **The request of request slot `q` goes on from the state after step `step`**, as it does
    /// from the pages before it. `false`: the prefix cache does not hold that state, and nothing
    /// changed. Does nothing for a model without states.
    pub fn begin_state(&mut self, q: usize, step: u64) -> (ok: bool)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some,
            old(self).units() matches Some(u) ==> u.prior_step(q as int) is None,
            old(self).unjudged(q as int) == 0,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            units_stand(old(self).units(), final(self).units(), q as int) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            final(self).unjudged(q as int) == 0,
            ok == (old(self).units() matches Some(u) ==> u.claimed(step as nat)),
            ok ==> (final(self).units() matches Some(u) ==> u.prior_step(q as int) == Some(
                step as nat,
            ) && u.last(q as int) == old(self).units()->0.last(q as int)),
            !ok ==> *final(self) == *old(self),
            ok ==> (final(self).units() matches Some(u) ==> old(self).units()->0.rested(step as nat)
                ==> u.at(u.next_unit_words(q as int).read_unit as int).used
                <= final(self).last_invocations().1),
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let ok = match &mut self.units {
            Some(u) => u.resume_from_state(q, step),
            None => true,
        };
        proof {
            reveal(RecurrentStatePool::unchanged_except);
            self.lemma_units_moved(was, q as int);
            self.lemma_records();
        }
        ok
    }

    /// **The state of request slot `q`, which is the one after step `step`, stays for others**, and
    /// the request slot's next record writes another unit. Returns the unit that the state stays
    /// in, for [`Stores::state_rests_at`] and [`Stores::withdraw_offered_state_in`]. `None`, and
    /// nothing changed: the model keeps no states, the state is from the middle of a batched
    /// request, or there is no room ([`Stores::state_places`]).
    pub fn offer_slot_state(&mut self, q: usize, step: u64) -> (u: Option<usize>)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some,
            old(self).units() matches Some(u) ==> u.prior_step(q as int) == Some(step as nat)
                && u.next_unit_words(q as int).read_unit == u.next_unit_words(q as int).write_unit,
            old(self).unjudged(q as int) == 0,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            units_stand(old(self).units(), final(self).units(), q as int) && final(self).unjudged(
                q as int,
            ) == 0,
            u is None ==> *final(self) == *old(self),
            u is Some == (old(self).units() matches Some(u) && u.at_batched_request_end(q as int)
                && u.can_have(false) > 0),
            u matches Some(u) ==> old(self).units() is Some && u == (old(
                self,
            ).units()->0).next_unit_words(q as int).read_unit && unclaimed_state_offered(
                old(self).units()->0,
                final(self).units()->0,
                q as int,
                step as nat,
            ),
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let unit = match &mut self.units {
            Some(u) => u.offer_last_state(q, step),
            None => None,
        };
        proof {
            reveal(unclaimed_state_offered);
            self.lemma_units_moved(was, q as int);
        }
        unit
    }

    /// **The state after step `step` is the prefix cache's**, if it is offered: it stays when the
    /// request slot that left it ends.
    pub fn claim_state(&mut self, step: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            units_stand(old(self).units(), final(self).units(), -1),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> claimed_now(
                a,
                b,
                step as nat,
            ),
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        if let Some(u) = &mut self.units {
            u.claim_state_for_cache(step);
        }
        proof {
            reveal(claimed_now);
            self.lemma_units_moved(was, -1);
        }
    }

    /// **The state after step `step` is no longer offered**: the prefix cache let it go. Its unit
    /// is free once nobody still has to read it.
    pub fn withdraw_offered_state(&mut self, step: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            units_stand(old(self).units(), final(self).units(), -1),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> let_go_now(
                a,
                b,
                step as nat,
            ),
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        if let Some(u) = &mut self.units {
            u.withdraw_state(step);
        }
        proof {
            reveal(let_go_now);
            self.lemma_units_moved(was, -1);
        }
    }

    /// The same for the one recurrent state after step `step` that stays in unit `unit`
    /// ([`RecurrentStatePool::withdraw_state_in_unit`]), in one lookup. `false`: none is there, and
    /// nothing changed.
    pub fn withdraw_offered_state_in(&mut self, step: u64, unit: usize) -> (there: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            units_stand(old(self).units(), final(self).units(), -1),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> b.fewer_of(
                a,
                step as nat,
            ),
            !there ==> *final(self) == *old(self),
    {
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let there = match &mut self.units {
            Some(u) => u.withdraw_state_in_unit(step, unit),
            None => false,
        };
        proof {
            self.lemma_units_moved(was, -1);
        }
        there
    }

    /// **A call that names one request slot leaves the steps of every other one as they were**,
    /// judged or not.
    pub proof fn lemma_unjudged_steps(self, was: Stores, q: int)
        requires
            was.inv() && units_stand(was.units(), self.units(), q),
        ensures
            forall|x: int|
                0 <= x < was.request_slot_holders().len() && x != q ==> #[trigger] self.unjudged(x)
                    == was.unjudged(x),
    {
        reveal(RecurrentStatePool::unchanged_except);
        assert forall|x: int|
            0 <= x < was.request_slot_holders().len() && x != q implies #[trigger] self.unjudged(x)
            == was.unjudged(x) by {
            if was.units is Some {
                assert(self.units->0.slot_unchanged(was.units->0, x));
            }
        }
    }
}

/// Request slot `q` left the state after step `n` for others, and no page leads to it yet. It is
/// not from the middle of a batched request, and the request slot goes on from it itself.
#[verifier::opaque]
pub open spec fn unclaimed_state_offered(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    q: int,
    n: nat,
) -> bool {
    &&& forall|x: nat| #[trigger] now.offers(x) == (was.offers(x) || x == n)
    &&& forall|x: nat| #[trigger] now.claimed(x) == was.claimed(x)
    &&& forall|t: int, x: nat| #[trigger]
        now.unclaimed(t, x) == (was.unclaimed(t, x) || t == q && x == n)
    &&& was.at_batched_request_end(q) && now.prior_step(q) == Some(n) && now.last(q) == was.last(q)
        && now.next_unit_words(q).read_unit == was.next_unit_words(q).read_unit
}

/// The state after step `n` is the prefix cache's now, if it was offered.
#[verifier::opaque]
pub open spec fn claimed_now(was: RecurrentStatePool, now: RecurrentStatePool, n: nat) -> bool {
    &&& forall|x: nat| #[trigger] now.offers(x) == was.offers(x)
    &&& forall|x: nat| #[trigger] now.claimed(x) == (was.claimed(x) || x == n && was.offers(x))
    &&& forall|t: int, x: nat| #[trigger] now.unclaimed(t, x) == (was.unclaimed(t, x) && x != n)
}

/// The state after step `n` is no longer offered, and every other one is as before.
#[verifier::opaque]
pub open spec fn let_go_now(was: RecurrentStatePool, now: RecurrentStatePool, n: nat) -> bool {
    &&& forall|x: nat| #[trigger] now.offers(x) == (was.offers(x) && x != n)
    &&& forall|x: nat| #[trigger] now.claimed(x) == (was.claimed(x) && x != n)
    &&& forall|t: int, x: nat| #[trigger] now.unclaimed(t, x) == (was.unclaimed(t, x) && x != n)
}

} // verus!
