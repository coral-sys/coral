//! **The states that a record's batched requests leave in the middle of their steps, as a call of
//! units** ([`super::StateUnits::leave_states`]), right after the record's launch.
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
pub(super) proof fn lemma_none_left(u: RecurrentStatePool, ways: Seq<(usize, u64)>, record: u64)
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
pub(super) proof fn lemma_one_left(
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

} // verus!
