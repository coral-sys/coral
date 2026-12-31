//! What the invariant of [`RecurrentStatePool`] says to those who hold one: a unit that is
//! somebody's is not free, and no two request slots have the same one.
#[cfg(verus_keep_ghost)]
use super::words_apart;
#[cfg(verus_keep_ghost)]
use super::unit_owner::UnitOwner;
use super::RecurrentStatePool;
use vstd::prelude::*;

verus! {

impl RecurrentStatePool {
    /// **What a caller needs before the first launch of a record**: a record later than the last
    /// one launched is later than every request slot's last one, and than every record that wrote
    /// or used a unit.
    pub proof fn lemma_launched(self)
        requires
            self.inv(),
        ensures
            self.ended() <= self.launched(),
            forall|s: int|
                0 <= s < self.request_slots() ==> #[trigger] self.last(s) <= self.launched(),
            forall|u: int|
                0 <= u < self.units() ==> (#[trigger] self.at(u)).written <= self.launched()
                    && self.at(u).used <= self.launched(),
    {
        reveal(RecurrentStatePool::known);
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert forall|s: int| 0 <= s < self.request_slots() implies #[trigger] self.last(s)
            <= self.launched() by {
            assert(self.last@[s] <= self.launched_invocation@);
        }
        assert forall|u: int| 0 <= u < self.units() implies (#[trigger] self.at(u)).written
            <= self.launched() && self.at(u).used <= self.launched() by {
            assert(self.unit_states@[u].used <= self.launched_invocation@);
        }
    }

    /// **What the invariant is for**: a unit that a record in flight uses is not free, and when a
    /// request slot got a unit, every record that had used it before has ended.
    pub proof fn lemma_not_free(self, u: int)
        requires
            self.inv(),
            0 <= u < self.units(),
        ensures
            self.at(u).used > self.ended() ==> !(self.at(u).owner is Free),
            self.at(u).owner is Own || self.at(u).owner is UnjudgedStep ==> self.at(u).before
                <= self.ended(),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(self.stands(u));
        if let UnitOwner::Free { free_index: at } = self.unit_states@[u].owner {
            assert(self.free_ok(at));
        }
        if let UnitOwner::Own { request_slot } = self.unit_states@[u].owner {
            assert(self.request_slot_unit_ok(request_slot));
        }
        if let UnitOwner::UnjudgedStep { request_slot, step_index: at } =
            self.unit_states@[u].owner {
            assert(self.unjudged_unit_ok(request_slot, at));
        }
    }

    /// **No unit waits for a record that has ended**, or for another record than its last use.
    pub proof fn lemma_none_kept_back(self, u: int)
        requires
            self.inv(),
            0 <= u < self.units() && self.at(u).owner is Going,
        ensures
            self.ended() < self.at(u).used <= self.launched(),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        self.lemma_launched();
        assert(self.stands(u));
        let i = self.unit_states@[u].owner->Going_release_index;
        assert(self.going_ok(i) && self.release_is_pending(i));
    }

    /// **When every record is over no unit waits any more**: what a verdict or an end gave back is
    /// free then.
    pub proof fn lemma_none_waits(self, u: int)
        requires
            self.inv() && self.ended() == self.launched() && 0 <= u < self.units(),
        ensures
            !(self.at(u).owner is Going),
    {
        if self.at(u).owner is Going {
            self.lemma_none_kept_back(u);
        }
    }

    /// **What a caller knows of a request slot's words before its launch**: both units are of the
    /// store, and no record later than the last one launched wrote the unit that is read. The
    /// request slot's last record is not later than that one either.
    pub proof fn lemma_words(self, s: int)
        requires
            self.inv() && self.is_allocated(s),
        ensures
            0 < self.next_unit_words(s).read_unit < self.units() && 0 < self.next_unit_words(
                s,
            ).write_unit < self.units(),
            self.at(self.next_unit_words(s).read_unit as int).written <= self.launched()
                && self.last(s) <= self.launched(),
            self.next_unit_words(s).has_prior_state == (self.prior_step(s) is Some),
            // Without a state before it, the request slot reads the unit that it writes.
            !self.next_unit_words(s).has_prior_state ==> self.next_unit_words(s).read_unit
                == self.next_unit_words(s).write_unit,
    {
        self.lemma_launched();
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(self.request_slot_unit_ok(s));
        assert(self.at(self.next_unit_words(s).read_unit as int).written <= self.launched());
        assert(self.last(s) <= self.launched());
    }

    /// **What a request slot reads and writes next, as states**: the unit that it reads holds the
    /// state after the step before, or nothing if there is none. The unit that it writes holds
    /// nothing, or that same state.
    pub proof fn lemma_reads(self, s: int)
        requires
            self.inv() && self.is_allocated(s),
        ensures
            self.state_in(self.next_unit_words(s).read_unit as int) == self.prior_step(s),
            self.state_in(self.next_unit_words(s).write_unit as int) is Some
                ==> self.next_unit_words(s).has_prior_state && self.next_unit_words(s).read_unit
                == self.next_unit_words(s).write_unit,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert(self.request_slot_unit_ok(s));
    }

    /// A free unit is one of the store's, and holds no state.
    pub proof fn lemma_stock(self, k: int)
        requires
            self.inv() && 0 <= k < self.free_unit_count(),
        ensures
            0 < self.stock(k) < self.units() && self.state_in(self.stock(k) as int) is None,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert(self.free_ok(self.free@.len() - 1 - k));
    }

    /// **Each state that is offered is the prefix cache's, or of one request slot that has a
    /// unit.**
    pub proof fn lemma_whose(self, n: nat)
        requires
            self.inv(),
        ensures
            self.offers(n) == (self.claimed(n) || exists|s: int| #[trigger] self.unclaimed(s, n)),
            forall|s: int| #[trigger] self.unclaimed(s, n) ==> self.is_allocated(s),
    {
        reveal(RecurrentStatePool::known);
        if self.offers(n) {
            let i = choose|i: int|
                0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n
                    && !self.kept@[i].gone;
            if let Some(s) = self.kept@[i].left_by_slot {
                assert(self.unclaimed(s as int, n));
            }
        }
        assert forall|s: int| #[trigger] self.unclaimed(s, n) implies self.is_allocated(s) by {
            let i = choose|i: int|
                0 <= i < self.kept@.len() && (#[trigger] self.kept@[i]).step == n
                    && !self.kept@[i].gone && (self.kept@[i].left_by_slot matches Some(t) && t
                    == s);
            assert(self.claimed_or_allocated(i));
        }
    }

    /// **The words of two request slots are apart**, whichever record they go into. A launch
    /// changes no other request slot's words, so those of all batched requests of a record are
    /// apart.
    pub proof fn lemma_apart(self, s: int, t: int)
        requires
            self.inv() && self.is_allocated(s) && self.is_allocated(t) && s != t,
        ensures
            words_apart(self.next_unit_words(s), self.next_unit_words(t)),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(self.request_slot_unit_ok(s) && self.request_slot_unit_ok(t));
    }

    /// **The unit of a step that is not judged is used for nothing else**: no request slot reads or
    /// writes it next, not even `s`, and it holds no other such step.
    pub proof fn lemma_spares_apart(self, s: int, j: int, t: int)
        requires
            self.inv() && self.is_allocated(s) && self.is_allocated(t) && 0 <= j
                < self.unjudged_step_count(s),
        ensures
            0 < self.unjudged_unit(s, j) < self.units() && self.unjudged_step_count(s)
                <= self.most(),
            self.at(self.unjudged_unit(s, j) as int).owner == (UnitOwner::UnjudgedStep {
                request_slot: s,
                step_index: j,
            }) && self.at(self.unjudged_unit(s, j) as int).written == self.last(s),
            self.at(self.unjudged_unit(s, j) as int).used == self.last(s) && self.at(
                self.unjudged_unit(s, j) as int,
            ).before <= self.ended(),
            self.unjudged_unit(s, j) != self.next_unit_words(t).read_unit && self.unjudged_unit(
                s,
                j,
            ) != self.next_unit_words(t).write_unit,
            forall|k: int|
                0 <= k < self.unjudged_step_count(t) && (t != s || k != j)
                    ==> #[trigger] self.unjudged_unit(t, k) != self.unjudged_unit(s, j),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(self.request_slot_unit_ok(s) && self.request_slot_unit_ok(t)
            && self.unjudged_unit_ok(s, j));
        assert forall|k: int|
            0 <= k < self.unjudged_step_count(t) && (t != s || k
                != j) implies #[trigger] self.unjudged_unit(t, k) != self.unjudged_unit(s, j) by {
            assert(self.unjudged_unit_ok(t, k));
        }
    }

    /// No request slot has more such steps than the plan allows.
    pub proof fn lemma_waits(self, s: int)
        requires
            self.inv() && 0 <= s < self.request_slots(),
        ensures
            self.unjudged_step_count(s) <= self.most() && (!self.is_allocated(s)
                ==> self.unjudged_step_count(s) == 0),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        reveal(RecurrentStatePool::loose);
        assert(self.request_slot_unit_ok(s));
    }
}

} // verus!
