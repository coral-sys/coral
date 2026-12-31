//! **The states that a record's batched requests leave in the middle of their steps, as a call of
//! the stores** ([`Stores::leave_states`]), right after the record's launch.
#[cfg(verus_keep_ghost)]
use super::super::units::UnitOwner;
use super::*;

verus! {

/// **Each of the first `n` of `ways`, a request slot and a step, has its state in a unit of its
/// own**, taken in their order from the stock. The state is offered and unclaimed, and every other
/// state is where it was. No request slot's next record changed.
#[verifier::opaque]
pub open spec fn states_after_leaving(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    ways: Seq<(usize, u64)>,
    n: int,
    record: u64,
) -> bool {
    &&& now.inv() && now.unchanged_except(was, -1) && now.ended() == was.ended() && now.launched()
        == was.launched() && now.units() == was.units() && now.request_slots()
        == was.request_slots()
    &&& now.free_unit_count() + n == was.free_unit_count() && forall|k: int|
        0 <= k < now.free_unit_count() ==> #[trigger] now.stock(k) == was.stock(k + n)
    &&& forall|i: int| 0 <= i < n ==> #[trigger] state_rests(was, now, ways, i)
    &&& forall|i: int| 0 <= i < n ==> #[trigger] state_used(was, now, i, record)
    &&& forall|u: int|
        0 <= u < was.units() && (forall|i: int| 0 <= i < n ==> u != #[trigger] was.stock(i)) && (
        #[trigger] now.state_in(u)) is Some ==> now.state_in(u) == was.state_in(u)
    &&& forall|x: int, s: nat| #[trigger] was.rests_in(x, s) ==> now.rests_in(x, s)
    &&& forall|s: nat| #[trigger] now.claimed(s) == was.claimed(s)
    &&& forall|s: nat| #[trigger] now.offers(s) == (was.offers(s) || is_step_left(ways, n, s))
    &&& forall|q: int, s: nat| #[trigger]
        now.unclaimed(q, s) == (was.unclaimed(q, s) || is_step_left_by(ways, n, q, s))
}

/// State `i` of them rests in its unit.
// verus-lint: allow(no-new-open-spec): one state, by a name to find it with
pub open spec fn state_rests(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    ways: Seq<(usize, u64)>,
    i: int,
) -> bool {
    now.rests_in(was.stock(i) as int, ways[i].1 as nat)
}

/// The unit of state `i` of them was used last by their record.
// verus-lint: allow(no-new-open-spec): one number, by a name to find it with
pub open spec fn state_used(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    i: int,
    record: u64,
) -> bool {
    now.at(was.stock(i) as int).used >= record
}

/// One of them is after step `s`.
#[verifier::opaque]
pub open spec fn is_step_left(ways: Seq<(usize, u64)>, n: int, s: nat) -> bool {
    exists|i: int| 0 <= i < n && (#[trigger] ways[i]).1 == s
}

/// One of them, of request slot `q`, is.
#[verifier::opaque]
pub open spec fn is_step_left_by(ways: Seq<(usize, u64)>, n: int, q: int, s: nat) -> bool {
    exists|i: int| 0 <= i < n && (#[trigger] ways[i]).0 == q && ways[i].1 == s
}

/// **Every step of the batched request that `w` belongs to counts**: none waits for a verdict, and
/// none was cut off.
// verus-lint: allow(no-new-open-spec): what a call demands of one request slot, by a name
pub open spec fn all_steps_count(u: RecurrentStatePool, w: (usize, u64)) -> bool {
    u.unjudged_step_count(w.0 as int) == 0 && u.at_batched_request_end(w.0 as int)
}

/// This holds of each batched request that a plain launch sent: its steps are no proposed tokens.
pub proof fn lemma_whole_batched_requests(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    words: Seq<UnitWords>,
    record: u64,
    i: int,
    w: (usize, u64),
)
    requires
        units_went(was, now, rows, rows.len() as int, words, record) && 0 <= i < rows.len() && w.0
            == rows[i].0,
    ensures
        all_steps_count(now, w),
{
    reveal(units_went);
}

/// None yet.
proof fn lemma_none_left(u: RecurrentStatePool, ways: Seq<(usize, u64)>, record: u64)
    requires
        u.inv(),
    ensures
        states_after_leaving(u, u, ways, 0, record),
{
    reveal(states_after_leaving);
    reveal(is_step_left);
    reveal(is_step_left_by);
    u.lemma_itself(-1);
}

/// One more.
proof fn lemma_one_left(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    now: RecurrentStatePool,
    ways: Seq<(usize, u64)>,
    i: int,
    record: u64,
)
    requires
        0 <= i < ways.len() && states_after_leaving(was, before, ways, i, record)
            && before.free_unit_count() > 0,
        now.inv() && now.unchanged_except(before, -1) && now.ended() == before.ended()
            && now.launched() == before.launched(),
        now.rests_in(before.stock(0) as int, ways[i].1 as nat) && now.at(
            before.stock(0) as int,
        ).used == record && now.no_state_new(before, before.stock(0) as int),
        forall|x: int, s: nat| #[trigger] before.rests_in(x, s) ==> now.rests_in(x, s),
        forall|s: nat| #[trigger] now.offers(s) == (before.offers(s) || s == ways[i].1),
        forall|s: nat| #[trigger] now.claimed(s) == before.claimed(s),
        forall|q: int, s: nat| #[trigger]
            now.unclaimed(q, s) == (before.unclaimed(q, s) || q == ways[i].0 && s == ways[i].1),
        now.free_unit_count() + 1 == before.free_unit_count() && forall|k: int|
            0 <= k < now.free_unit_count() ==> #[trigger] now.stock(k) == before.stock(k + 1),
    ensures
        states_after_leaving(was, now, ways, i + 1, record),
{
    reveal(states_after_leaving);
    reveal(is_step_left);
    reveal(is_step_left_by);
    now.lemma_but_twice(before, was, -1);
    reveal(RecurrentStatePool::unchanged_except);
    assert(before.stock(0) == was.stock(i));
    assert forall|k: int| 0 <= k < now.free_unit_count() implies #[trigger] now.stock(k)
        == was.stock(k + (i + 1)) by {
        assert(before.stock(k + 1) == was.stock(k + 1 + i));
    }
    assert forall|x: int| 0 <= x < i + 1 implies #[trigger] state_rests(was, now, ways, x) by {
        if x < i {
            assert(state_rests(was, before, ways, x));
        }
    }
    assert forall|x: int| 0 <= x < i + 1 implies #[trigger] state_used(was, now, x, record) by {
        if x < i {
            assert(state_used(was, before, x, record) && state_rests(was, before, ways, x));
            before.lemma_rests(was.stock(x) as int, ways[x].1 as nat);
            assert(before.at(was.stock(x) as int).used <= now.at(was.stock(x) as int).used);
        }
    }
    assert forall|u: int|
        0 <= u < was.units() && (forall|x: int| 0 <= x < i + 1 ==> u != #[trigger] was.stock(x))
            && (#[trigger] now.state_in(u)) is Some implies now.state_in(u) == was.state_in(u) by {
        reveal(RecurrentStatePool::no_state_new);
        assert(u != was.stock(i));
        assert(now.state_in(u) == before.state_in(u));
        assert forall|x: int| 0 <= x < i implies u != #[trigger] was.stock(x) by {}
    }
    assert forall|s: nat| #[trigger]
        now.offers(s) == (was.offers(s) || is_step_left(ways, i + 1, s)) by {
        assert(before.offers(s) == (was.offers(s) || is_step_left(ways, i, s)));
        if is_step_left(ways, i, s) {
            let x = choose|x: int| 0 <= x < i && (#[trigger] ways[x]).1 == s;
            assert(ways[x].1 == s && x < i + 1);
        }
        if s == ways[i].1 {
            assert(is_step_left(ways, i + 1, s));
        }
    }
    assert forall|q: int, s: nat| #[trigger]
        now.unclaimed(q, s) == (was.unclaimed(q, s) || is_step_left_by(ways, i + 1, q, s)) by {
        assert(before.unclaimed(q, s) == (was.unclaimed(q, s) || is_step_left_by(ways, i, q, s)));
        if is_step_left_by(ways, i, q, s) {
            let x = choose|x: int| 0 <= x < i && (#[trigger] ways[x]).0 == q && ways[x].1 == s;
            assert(ways[x].0 == q && x < i + 1);
        }
        if q == ways[i].0 && s == ways[i].1 {
            assert(is_step_left_by(ways, i + 1, q, s));
        }
    }
}

impl Stores {
    /// **Record `record`, the last one launched, left a state in the middle of a batched request
    /// for each of `ways`**: the request slot, and the step after which the state is. Each has a
    /// unit from the stock, the next one for the first of them, and is offered from now on
    /// ([`RecurrentStatePool::leave`]). Does nothing where the model keeps no recurrent states.
    pub fn leave_states(&mut self, ways: &[(usize, u64)], record: u64)
        requires
            old(self).inv() && old(self).last_invocations().0 == record && old(
                self,
            ).last_invocations().1 < record,
            forall|i: int|
                0 <= i < ways@.len() ==> (#[trigger] ways@[i]).0 < old(
                    self,
                ).request_slot_holders().len() && old(
                    self,
                ).request_slot_holders()[ways@[i].0 as int] is Some,
            old(self).units() matches Some(u) ==> ways@.len() <= u.free_unit_count() && forall|
                i: int,
            |
                0 <= i < ways@.len() ==> all_steps_count(u, #[trigger] ways@[i]),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            final(self).last_invocations() == old(self).last_invocations()
                && final(self).units() is Some == old(self).units() is Some,
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            old(self).units() is Some ==> states_after_leaving(
                old(self).units()->0,
                final(self).units()->0,
                ways@,
                ways@.len() as int,
                record,
            ),
    {
        let ghost was = *self;
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        if let Some(u) = &mut self.units {
            let ghost first = *u;
            let mut i: usize = 0;
            proof {
                lemma_none_left(first, ways@, record);
                assert forall|x: int| 0 <= x < ways@.len() implies first.is_allocated(
                    (#[trigger] ways@[x]).0 as int,
                ) && ways@[x].0 < first.request_slots() && all_steps_count(first, ways@[x]) by {
                    assert(first.is_allocated(ways@[x].0 as int) == (
                    was.request_slot_holders@[ways@[x].0 as int] is Some));
                }
            }
            while i < ways.len()
                invariant
                    i <= ways@.len() <= first.free_unit_count() && first.launched() == record
                        && first.ended() < record && states_after_leaving(
                        first,
                        *u,
                        ways@,
                        i as int,
                        record,
                    ),
                    forall|x: int|
                        0 <= x < ways@.len() ==> first.is_allocated((#[trigger] ways@[x]).0 as int)
                            && ways@[x].0 < first.request_slots() && all_steps_count(
                            first,
                            ways@[x],
                        ),
                decreases ways@.len() - i,
            {
                let (q, step) = ways[i];
                let ghost before = *u;
                proof {
                    reveal(states_after_leaving);
                    reveal(RecurrentStatePool::unchanged_except);
                    assert(ways@[i as int].0 == q);
                    assert(before.slot_unchanged(first, q as int));
                }
                let _unit = u.leave(q, step, record);
                proof {
                    lemma_one_left(first, before, *u, ways@, i as int, record);
                }
                i += 1;
            }
        }
        proof {
            if self.units is Some {
                reveal(states_after_leaving);
                reveal(RecurrentStatePool::unchanged_except);
            }
            self.lemma_states_beside(was);
        }
    }

    /// How many units can be had for states that stay, beside those that empty request slots need
    /// and those of steps that wait (`RecurrentStatePool::available_units_now`). 0 where the model
    /// keeps no recurrent states.
    pub fn available_state_units(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            self.units() matches Some(u) ==> n <= u.free_unit_count(),
    {
        match &self.units {
            Some(u) => u.available_units_now(false),
            None => 0,
        }
    }

    /// Only the units moved, and no request slot's: every store is as it was, and all is right.
    proof fn lemma_states_beside(self, was: Stores)
        requires
            was.inv() && self == (Stores { units: self.units, ..was }) && self.units is Some
                == was.units is Some,
            self.units matches Some(u) ==> u.inv() && u.launched() == was.launched_invocation
                && u.ended() == was.finished_invocation && u.unchanged_except(was.units->0, -1),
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
                assert(b.slot_unchanged(a, x));
                assert(a.is_allocated(x) == (was.request_slot_holders@[x] is Some));
            }
        }
        self.lemma_marks_stay(was);
    }
}

} // verus!
