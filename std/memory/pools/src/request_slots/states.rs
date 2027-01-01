//! **The units of a session's recurrent states, as a store of their own** ([`StateUnits`]), beside
//! the page stores ([`Stores`]). A request begins after a kept state
//! ([`StateUnits::begin_state`]), a request slot leaves one for others
//! ([`StateUnits::offer_slot_state`]), and the prefix cache takes one for a page of its tree
//! ([`StateUnits::claim_state`]). A model without states has no units, and then nothing moves.
//!
//! The units know request slots by number alone. That a request slot has a unit exactly while it
//! has a holder, and that units and pages count the same records, is the rule of the composition
//! that holds both (`RequestSlotPages` in `runtime/request-state`), not of either store.
#[cfg(verus_keep_ghost)]
use super::added_states::*;
#[cfg(verus_keep_ghost)]
use super::left::{all_steps_count, lemma_none_left, lemma_one_left, states_after_leaving};
#[cfg(verus_keep_ghost)]
use super::proposed_steps::{
    judged_now, lemma_may_go, lemma_none_went, lemma_one_waits, lemma_steps_in,
    step_count_of_first, steps_went,
};
#[cfg(verus_keep_ghost)]
use super::restored::state_restored_into_unit;
use super::*;
use crate::cached::{release_evicted_states, CachedPages, EvictedPage};
#[cfg(verus_keep_ghost)]
use crate::cached::{cache_after_eviction as left, states_right};
use crate::units::StateReadUnit;
use coral_collections::ragged::Ragged;

verus! {

/// **The units of the recurrent states**, or none where the model keeps no state.
pub struct StateUnits {
    units: Option<RecurrentStatePool>,
}

/// The units are there as before, only `q` of their request slots moved, and no state came.
// verus-lint: allow(no-new-open-spec): the units there or not there
pub open spec fn units_stand(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
    q: int,
) -> bool {
    match (was, now) {
        (Some(a), Some(b)) => b.unchanged_except(a, q) && b.no_state_new(a, -1),
        (None, None) => true,
        _ => false,
    }
}

/// The same states are offered as before.
// verus-lint: allow(no-new-open-spec): the units there or not there
pub open spec fn same_states(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
) -> bool {
    match (was, now) {
        (Some(a), Some(b)) => b.same_offers(a),
        _ => true,
    }
}

/// The units moved, but no request slot got a unit or lost one, and no record was counted. A
/// call that says it keeps the units fitting the request slots (`units_match_slots` of the
/// composition). Closed: `lemma_same_slots_intro` makes it, `lemma_same_slots_facts` reads it.
pub closed spec fn same_slots(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
) -> bool {
    &&& was is Some == now is Some
    &&& (was, now) matches (Some(a), Some(b)) ==> b.inv() && b.request_slots() == a.request_slots()
        && b.launched() == a.launched() && b.ended() == a.ended() && forall|q: int|
        0 <= q < a.request_slots() ==> #[trigger] b.is_allocated(q) == a.is_allocated(q)
}

/// **The units keep their request slots** when both are there or both are not, and the second
/// is well formed with the same request slots given and the same records counted.
pub proof fn lemma_same_slots_intro(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
)
    requires
        was is Some == now is Some,
        (was, now) matches (Some(a), Some(b)) ==> b.inv() && b.request_slots() == a.request_slots()
            && b.launched() == a.launched() && b.ended() == a.ended() && forall|q: int|
            0 <= q < a.request_slots() ==> #[trigger] b.is_allocated(q) == a.is_allocated(q),
    ensures
        same_slots(was, now),
{
}

/// What `same_slots` says, unfolded.
pub proof fn lemma_same_slots_facts(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
)
    requires
        same_slots(was, now),
    ensures
        was is Some == now is Some,
        (was, now) matches (Some(a), Some(b)) ==> b.inv() && b.request_slots() == a.request_slots()
            && b.launched() == a.launched() && b.ended() == a.ended() && forall|q: int|
            0 <= q < a.request_slots() ==> #[trigger] b.is_allocated(q) == a.is_allocated(q),
{
}

/// Well formed units keep their request slots when they do not move.
pub proof fn lemma_same_slots_itself(u: Option<RecurrentStatePool>)
    requires
        u matches Some(a) ==> a.inv(),
    ensures
        same_slots(u, u),
{
}

/// `same_slots` twice, one after the other.
pub proof fn lemma_same_slots_twice(
    a: Option<RecurrentStatePool>,
    b: Option<RecurrentStatePool>,
    c: Option<RecurrentStatePool>,
)
    requires
        same_slots(a, b) && same_slots(b, c),
    ensures
        same_slots(a, c),
{
    if let (Some(x), Some(y), Some(z)) = (a, b, c) {
        assert forall|q: int| 0 <= q < x.request_slots() implies #[trigger] z.is_allocated(q)
            == x.is_allocated(q) by {
            assert(y.is_allocated(q) == x.is_allocated(q));
        }
    }
}

/// The first `n` batched requests of record `record` have their units: `words` says what each reads
/// and writes, and the record uses both now. A request slot without a batched request among them is
/// as it was.
#[verifier::opaque]
pub open spec fn units_went(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    n: int,
    words: Seq<UnitWords>,
    record: u64,
) -> bool {
    &&& now.inv() && now.request_slots() == was.request_slots() && now.units() == was.units()
        && now.most() == was.most() && now.free_unit_count() >= was.free_unit_count()
        && now.same_offers(was) && now.ended() == was.ended() && words.len() == n
    &&& now.same_stock(was) && forall|u: int, s: nat| #[trigger]
        was.rests_in(u, s) ==> now.rests_in(u, s)
    &&& now.launched() == if n > 0 {
        record as nat
    } else {
        was.launched()
    }
    &&& forall|q: int|
        0 <= q < was.request_slots() ==> #[trigger] now.is_allocated(q) == was.is_allocated(q)
            && now.unjudged_step_count(q) == was.unjudged_step_count(q)
    &&& forall|q: int|
        0 <= q < was.request_slots() && (forall|i: int| 0 <= i < n ==> (#[trigger] rows[i]).0 != q)
            ==> #[trigger] now.slot_unchanged(was, q)
    &&& forall|u: int| 0 <= u < was.units() ==> was.at(u).used <= (#[trigger] now.at(u)).used
    &&& now.same_offers(was)
    &&& forall|i: int|
        0 <= i < n ==> {
            let q = (#[trigger] rows[i]).0 as int;
            &&& words[i] == was.next_unit_words(q) && now.prior_step(q) == Some(rows[i].1 as nat)
                && now.last(q) == record && now.unjudged_step_count(q) == 0
                && now.at_batched_request_end(q)
            &&& now.at(words[i].read_unit as int).used >= record && now.at(
                words[i].write_unit as int,
            ).used >= record
        }
}

/// One more batched request.
proof fn lemma_one_went(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    i: int,
    words: Seq<UnitWords>,
    record: u64,
)
    requires
        was.inv() && 0 <= i < rows.len() && rows[i].0 < was.request_slots() && was.is_allocated(
            rows[i].0 as int,
        ) && was.launched() < record,
        forall|x: int|
            0 <= x < rows.len() ==> (#[trigger] rows[x]).0 < was.request_slots()
                && was.is_allocated(rows[x].0 as int),
        forall|x: int, y: int|
            0 <= x < y < rows.len() ==> (#[trigger] rows[x]).0 != (#[trigger] rows[y]).0,
        words.len() == i + 1 && units_went(was, before, rows, i, words.drop_last(), record),
        now.inv() && now.unchanged_except(before, rows[i].0 as int) && now.ended() == before.ended()
            && now.launched() == record && now.free_unit_count() >= before.free_unit_count()
            && now.same_offers(before) && now.same_stock(before),
        forall|u: int, s: nat| #[trigger] before.rests_in(u, s) ==> now.rests_in(u, s),
        words[i] == before.next_unit_words(rows[i].0 as int) && now.is_allocated(rows[i].0 as int)
            && now.unjudged_step_count(rows[i].0 as int) == was.unjudged_step_count(
            rows[i].0 as int,
        ) && now.unjudged_step_count(rows[i].0 as int) == 0 && now.at_batched_request_end(
            rows[i].0 as int,
        ),
        now.prior_step(rows[i].0 as int) == Some(rows[i].1 as nat) && now.last(rows[i].0 as int)
            == record,
        now.at(words[i].read_unit as int).used >= record && now.at(words[i].write_unit as int).used
            >= record,
    ensures
        units_went(was, now, rows, i + 1, words, record),
{
    reveal(units_went);
    reveal(RecurrentStatePool::unchanged_except);
    now.lemma_same_twice(before, was);
    now.lemma_stock_twice(before, was);
    let s = rows[i].0 as int;
    assert(before.slot_unchanged(was, s)) by {
        assert forall|x: int| 0 <= x < i implies (#[trigger] rows[x]).0 != s by {
            assert(rows[x].0 != rows[i].0);
        }
    }
    assert forall|q: int| 0 <= q < was.request_slots() implies #[trigger] now.is_allocated(q)
        == was.is_allocated(q) && now.unjudged_step_count(q) == was.unjudged_step_count(q) by {
        assert(before.is_allocated(q) == was.is_allocated(q));
        if q != s {
            assert(now.slot_unchanged(before, q));
        }
    }
    assert forall|q: int|
        0 <= q < was.request_slots() && (forall|x: int|
            0 <= x < i + 1 ==> (#[trigger] rows[x]).0 != q) implies #[trigger] now.slot_unchanged(
        was,
        q,
    ) by {
        assert(rows[i].0 != q);
        assert(before.slot_unchanged(was, q));
        assert(now.slot_unchanged(before, q));
        now.lemma_stays_twice(before, was, q);
    }
    assert forall|u: int| 0 <= u < was.units() implies was.at(u).used <= (#[trigger] now.at(
        u,
    )).used by {
        assert(was.at(u).used <= before.at(u).used);
        assert(before.at(u).used <= now.at(u).used);
    }
    assert forall|x: int| 0 <= x < i + 1 implies {
        let q = (#[trigger] rows[x]).0 as int;
        &&& words[x] == was.next_unit_words(q) && now.prior_step(q) == Some(rows[x].1 as nat)
            && now.last(q) == record && now.unjudged_step_count(q) == 0
            && now.at_batched_request_end(q)
        &&& now.at(words[x].read_unit as int).used >= record && now.at(
            words[x].write_unit as int,
        ).used >= record
    } by {
        if x < i {
            let q = rows[x].0 as int;
            assert(words.drop_last()[x] == words[x]);
            assert(rows[x].0 != rows[i].0);
            assert(now.slot_unchanged(before, q));
            was.lemma_words(q);
            assert(before.at(words[x].read_unit as int).used <= now.at(
                words[x].read_unit as int,
            ).used);
            assert(before.at(words[x].write_unit as int).used <= now.at(
                words[x].write_unit as int,
            ).used);
        }
    }
}

/// **No request slot got a unit or lost one** where only request slot `q` moved and kept or
/// lacked its unit as before.
proof fn lemma_allocation_kept(a: RecurrentStatePool, b: RecurrentStatePool, q: int)
    requires
        b.unchanged_except(a, q),
        0 <= q < a.request_slots() ==> b.is_allocated(q) == a.is_allocated(q),
    ensures
        b.request_slots() == a.request_slots(),
        forall|t: int|
            0 <= t < a.request_slots() ==> #[trigger] b.is_allocated(t) == a.is_allocated(t),
{
    reveal(RecurrentStatePool::unchanged_except);
    assert forall|t: int| 0 <= t < a.request_slots() implies #[trigger] b.is_allocated(t)
        == a.is_allocated(t) by {
        if t != q {
            assert(b.slot_unchanged(a, t));
        }
    }
}

/// `same_slots` of two such units, if no record was counted.
proof fn lemma_same_slots(was: Option<RecurrentStatePool>, now: Option<RecurrentStatePool>, q: int)
    requires
        was is Some == now is Some,
        (was, now) matches (Some(a), Some(b)) ==> b.inv() && b.unchanged_except(a, q)
            && b.launched() == a.launched() && b.ended() == a.ended() && (0 <= q < a.request_slots()
            ==> b.is_allocated(q) == a.is_allocated(q)),
    ensures
        same_slots(was, now),
{
    if let (Some(a), Some(b)) = (was, now) {
        lemma_allocation_kept(a, b, q);
    }
}

/// **Request slot `q` got a holder or lost it**, and has a unit exactly while it has a holder. So
/// this holds of all request slots. The composition of the pages and the units calls it after a
/// request slot is given or given back.
pub proof fn lemma_units_but(
    a: RecurrentStatePool,
    b: RecurrentStatePool,
    was: Seq<Option<RequestSlotHolder>>,
    now: Seq<Option<RequestSlotHolder>>,
    q: int,
)
    requires
        a.request_slots() == was.len() && now.len() == was.len() && b.unchanged_except(a, q) && 0
            <= q < was.len(),
        forall|x: int| 0 <= x < was.len() ==> #[trigger] a.is_allocated(x) == (was[x] is Some),
        forall|x: int| 0 <= x < was.len() && x != q ==> #[trigger] now[x] == was[x],
        b.is_allocated(q) == (now[q] is Some),
    ensures
        forall|x: int| 0 <= x < now.len() ==> #[trigger] b.is_allocated(x) == (now[x] is Some),
{
    reveal(RecurrentStatePool::unchanged_except);
    assert forall|x: int| 0 <= x < now.len() implies #[trigger] b.is_allocated(x) == (
    now[x] is Some) by {
        if x != q {
            assert(b.slot_unchanged(a, x));
            assert(a.is_allocated(x) == (was[x] is Some));
        }
    }
}

impl StateUnits {
    /// The units. `None`: the model keeps no states.
    pub closed spec fn units(self) -> Option<RecurrentStatePool> {
        self.units
    }

    /// The units are well formed.
    // verus-lint: allow(no-new-open-spec): the units there or not there
    pub open spec fn inv(self) -> bool {
        self.units() matches Some(u) ==> u.inv()
    }

    /// Request slot `q` has a unit, where the model keeps states. The composition says it for each
    /// request slot that has a holder.
    // verus-lint: allow(no-new-open-spec): the units there or not there
    pub open spec fn allocated(self, q: int) -> bool {
        self.units() matches Some(u) ==> 0 <= q < u.request_slots() && u.is_allocated(q)
    }

    /// How many steps of the request in request slot `q` are in flight and not judged. A plan
    /// without proposed tokens has none.
    // verus-lint: allow(no-new-open-spec): the units there or not there
    pub open spec fn unjudged(self, q: int) -> nat {
        match self.units() {
            Some(u) => u.unjudged_step_count(q),
            None => 0,
        }
    }

    /// No record below `record` was launched or ended among the units.
    // verus-lint: allow(no-new-open-spec): the units there or not there
    pub open spec fn before_record(self, record: u64) -> bool {
        self.units() matches Some(u) ==> u.launched() < record && u.ended() < record
    }

    /// **The units of a session with `request_slots` empty request slots**, if the model keeps
    /// states (`units`): how many units there are, how many steps a batched request may have that
    /// may not all count, and how many such steps the batched requests of one record have
    /// together. No unit holds a state, and none is offered.
    pub fn new(request_slots: usize, units: Option<(usize, usize, usize)>) -> (s: StateUnits)
        requires
            units matches Some((n, _, _)) ==> n > 0,
        ensures
            s.inv() && s.units() is Some == units is Some,
            s.units() matches Some(u) ==> u.request_slots() == request_slots && u.launched() == 0
                && u.ended() == 0 && forall|q: int|
                0 <= q < request_slots ==> !#[trigger] u.is_allocated(q),
            forall|q: int| 0 <= q < request_slots ==> #[trigger] s.unjudged(q) == 0,
            (s.units(), units) matches (Some(u), Some((n, steps, _))) ==> u.units() == n && u.most()
                == steps,
            s.units() matches Some(u) ==> forall|x: int|
                0 <= x < u.units() ==> (#[trigger] u.state_in(x)) is None,
            s.units() matches Some(u) ==> (forall|n: nat| !#[trigger] u.offers(n)) && (forall|
                n: nat,
            |
                !#[trigger] u.claimed(n)) && (forall|q: int, n: nat| !#[trigger] u.unclaimed(q, n)),
    {
        #[allow(clippy::manual_map, reason = "a closure would need contracts of its own")]
        let units = match units {
            Some((n, steps, apart)) => {
                let made = RecurrentStatePool::new(n, request_slots, steps, apart);
                assert forall|x: nat| !#[trigger] made.offers(x) by {
                    let c = made.claimed(x);
                }
                assert forall|x: nat| !#[trigger] made.claimed(x) by {
                    let o = made.offers(x);
                }
                Some(made)
            },
            None => None,
        };
        let ghost g = units;
        proof {
            if let Some(u) = g {
                assert forall|q: int| 0 <= q < request_slots implies #[trigger] (StateUnits {
                    units,
                }).unjudged(q) == 0 by {
                    assert(!u.is_allocated(q));
                }
            }
        }
        StateUnits { units }
    }

    // ------------------------------------------------------------ Looks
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

    /// How many units there are. 0: the model keeps no states.
    pub fn all_units(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == (match self.units() {
                Some(u) => u.units(),
                None => 0,
            }),
    {
        match &self.units {
            Some(u) => u.all_units(),
            None => 0,
        }
    }

    /// Whether the number of every unit fits 32 bits.
    pub fn units_fit(&self) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == (self.units() matches Some(u) ==> u.units() <= u32::MAX),
    {
        match &self.units {
            Some(u) => u.all_units() <= u32::MAX as usize,
            None => true,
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
        match &self.units {
            Some(u) => u.is_rested(step),
            None => true,
        }
    }

    /// How many units are free. A caller asks this before a record whose batched requests have
    /// steps that may not count, for all of those steps together.
    pub fn free_units(&self) -> (n: usize)
        ensures
            n == (match self.units() {
                Some(u) => u.free_unit_count(),
                None => 0,
            }),
    {
        match &self.units {
            Some(u) => u.free_units(),
            None => 0,
        }
    }

    /// How many units can be had now for a recurrent state that is to stay, or, for `for_request`,
    /// for a new request (`RecurrentStatePool::can_have`). 0 where the model keeps none.
    pub fn state_places(&self, for_request: bool) -> (n: usize)
        ensures
            n == (match self.units() {
                Some(u) => u.can_have(for_request),
                None => 0,
            }),
    {
        match &self.units {
            Some(u) => u.available_units_now(for_request),
            None => 0,
        }
    }

    /// How many units can be had for states that stay, beside those that empty request slots need
    /// and those of steps that wait (`RecurrentStatePool::available_units_now`). 0 where the model
    /// keeps none.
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

    /// The unit in which the recurrent state after step `step` stays
    /// ([`RecurrentStatePool::unit_of`]). `None`: it does not, or the model keeps none.
    pub fn state_unit(&self, step: u64) -> (u: Option<usize>)
        ensures
            u is Some == (self.units() matches Some(x) && x.offers(step as nat)),
    {
        match &self.units {
            Some(u) => u.unit_of(step),
            None => None,
        }
    }

    /// The recurrent state after step `step` stays in unit `unit`, by one look
    /// ([`RecurrentStatePool::state_is_in_unit`]).
    pub fn state_is_in_state_unit(&self, step: u64, unit: usize) -> (b: bool) {
        match &self.units {
            Some(u) => u.state_is_in_unit(step, unit),
            None => false,
        }
    }

    /// The same, and its unit would be free at once ([`RecurrentStatePool::rests_at`]).
    pub fn state_rests_at(&self, step: u64, unit: usize) -> (b: bool) {
        match &self.units {
            Some(u) => u.rests_at(step, unit),
            None => false,
        }
    }

    /// How many steps a row may have of which not every one counts. 0 where the model keeps no
    /// states.
    pub fn most_steps(&self) -> (n: usize)
        ensures
            n == (match self.units() {
                Some(u) => u.most(),
                None => 0,
            }),
    {
        match &self.units {
            Some(u) => u.most_steps(),
            None => 0,
        }
    }

    /// The words of the next record of request slot `q`, before it goes
    /// ([`StateUnits::launch`]). Only where the model keeps states.
    pub fn read_next_unit_words(&self, q: usize) -> (w: UnitWords)
        requires
            self.inv() && self.units() is Some && self.allocated(q as int),
        ensures
            w == self.units()->0.next_unit_words(q as int) && w.has_prior_state == (
            self.units()->0.prior_step(q as int) is Some),
    {
        match &self.units {
            Some(u) => u.read_next_unit_words(q),
            None => UnitWords { read_unit: 0, has_prior_state: false, write_unit: 0 },
        }
    }

    /// The unit that request slot `q` goes on from, if its number fits 32 bits. `None`: the model
    /// keeps no states.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    pub fn read_unit(&self, q: usize) -> (u: Option<u32>)
        requires
            self.inv() && self.allocated(q as int) && (self.units() matches Some(u) ==> u.units()
                <= u32::MAX),
        ensures
            u is Some == self.units() is Some && (u matches Some(n) ==> n == (
            self.units()->0).next_unit_words(q as int).read_unit),
    {
        match &self.units {
            Some(u) => Some(u.read_next_unit_words(q).read_unit as u32),
            None => None,
        }
    }

    /// The unit that step `k` of the next record's rows gets, counted over all of them in their
    /// order ([`StateUnits::note_proposed_launch`]).
    pub fn next_unit(&self, k: usize) -> (u: usize)
        requires
            self.units() matches Some(u) && k < u.free_unit_count(),
        ensures
            u == self.units()->0.stock(k as int),
    {
        match &self.units {
            Some(u) => u.next_unit(k),
            None => 0,
        }
    }

    /// The units of the steps of request slot `q` that are not judged, in their order. None where
    /// the model keeps no states.
    pub fn unjudged_step_units(&self, q: usize) -> (units: &[usize])
        requires
            self.inv() && self.allocated(q as int),
        ensures
            units@.len() == self.unjudged(q as int) && forall|j: int|
                0 <= j < units@.len() ==> #[trigger] units@[j] == self.units()->0.unjudged_unit(
                    q as int,
                    j,
                ),
    {
        match &self.units {
            Some(u) => u.unjudged_units_of(q),
            None => &[],
        }
    }

    // ------------------------------------------------------------ A request slot comes and goes
    /// **The empty request slot `q` gets a unit**, where the model keeps states. With `again` the
    /// request is the one that just left the request slot, and it takes any free unit
    /// (`RecurrentStatePool::try_reallocate`). `false`: no unit is free, and nothing changed.
    pub fn allocate(&mut self, q: usize, again: bool) -> (ok: bool)
        requires
            old(self).inv() && (old(self).units() matches Some(u) ==> q < u.request_slots()
                && !u.is_allocated(q as int)),
        ensures
            final(self).inv(),
            ok == (old(self).units() matches Some(u) ==> if again {
                u.free_unit_count() > 0
            } else {
                u.can_have(true) > 0
            }),
            !ok ==> *final(self) == *old(self),
            ok ==> units_stand(old(self).units(), final(self).units(), q as int) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            ok ==> final(self).allocated(q as int),
            ok ==> (final(self).units() matches Some(u) ==> u.prior_step(q as int) is None
                && u.last(q as int) == u.ended() && u.launched() == old(self).units()->0.launched()
                && u.ended() == old(self).units()->0.ended()) && final(self).unjudged(q as int)
                == 0,
    {
        if let Some(u) = &mut self.units {
            let there = if again {
                u.try_reallocate(q)
            } else {
                u.try_allocate(q)
            };
            if !there {
                return false;
            }
        }
        proof {
            reveal(RecurrentStatePool::unchanged_except);
        }
        true
    }

    /// **The request slot `q` gives back its unit.** The state that it left for others stays, now
    /// nobody's.
    pub fn release(&mut self, q: usize)
        requires
            old(self).inv() && old(self).allocated(q as int),
        ensures
            final(self).inv() && units_stand(old(self).units(), final(self).units(), q as int),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> {
                &&& !b.is_allocated(q as int) && b.launched() == a.launched() && b.ended()
                    == a.ended()
                &&& forall|n: nat| #[trigger] b.claimed(n) == a.claimed(n)
                &&& forall|t: int, n: nat| #[trigger]
                    b.unclaimed(t, n) == (a.unclaimed(t, n) && t != q)
            },
            final(self).unjudged(q as int) == 0,
    {
        if let Some(u) = &mut self.units {
            u.end(q);
        }
    }

    // ------------------------------------------------------------ Records
    /// **Record `record` goes out**, with a batched request for each of `rows` (its request slot,
    /// and the step at its end). `words` gets the units of each, for the block. None of these
    /// units is given to anybody else before the record is over.
    pub fn launch(&mut self, record: u64, rows: &[(usize, u64)], words: &mut Vec<UnitWords>)
        requires
            old(self).inv() && old(self).before_record(record),
            old(self).units() is Some ==> rows@.len() > 0,
            forall|i: int|
                0 <= i < rows@.len() ==> old(self).allocated((#[trigger] rows@[i]).0 as int) && old(
                    self,
                ).unjudged(rows@[i].0 as int) == 0,
            forall|i: int, j: int|
                0 <= i < j < rows@.len() ==> (#[trigger] rows@[i]).0 != (#[trigger] rows@[j]).0,
        ensures
            final(self).inv() && final(self).units() is Some == old(self).units() is Some,
            old(self).units() is Some ==> units_went(
                old(self).units()->0,
                final(self).units()->0,
                rows@,
                rows@.len() as int,
                final(words)@,
                record,
            ) && states_came(old(self).units()->0, final(self).units()->0, rows@, final(words)@),
    {
        words.clear();
        if let Some(u) = &mut self.units {
            let ghost first = *u;
            let mut i: usize = 0;
            proof {
                first.lemma_itself(-1);
                lemma_none_came(first, rows@, words@);
                assert forall|x: int|
                    0 <= x < first.request_slots() implies #[trigger] first.slot_unchanged(
                    first,
                    x,
                ) by {
                    reveal(RecurrentStatePool::same_unjudged_units);
                }
                first.lemma_unchanged_free_units();
                assert(first.same_offers(first)) by {
                    reveal(RecurrentStatePool::same_offers);
                }
                reveal(units_went);
            }
            while i < rows.len()
                invariant
                    i <= rows@.len() && first.inv() && first.launched() < record && first.ended()
                        < record,
                    forall|x: int|
                        0 <= x < rows@.len() ==> (#[trigger] rows@[x]).0 < first.request_slots()
                            && first.is_allocated(rows@[x].0 as int) && first.unjudged_step_count(
                            rows@[x].0 as int,
                        ) == 0,
                    forall|x: int, y: int|
                        0 <= x < y < rows@.len() ==> (#[trigger] rows@[x]).0 != (
                        #[trigger] rows@[y]).0,
                    units_went(first, *u, rows@, i as int, words@, record) && states_came(
                        first,
                        *u,
                        rows@,
                        words@,
                    ) && words@.len() == i,
                decreases rows@.len() - i,
            {
                proof {
                    reveal(units_went);
                }
                let (q, end) = rows[i];
                let ghost before = *u;
                let ghost had = words@;
                proof {
                    assert(before.slot_unchanged(first, q as int)) by {
                        assert forall|x: int| 0 <= x < i implies (#[trigger] rows@[x]).0 != q by {
                            assert(rows@[i as int].0 == q);
                        }
                    }
                    first.lemma_launched();
                    first.lemma_words(q as int);
                    assert(first.last(q as int) <= first.launched());
                }
                let w = u.launch(q, end, record);
                words.push(w);
                proof {
                    lemma_one_went(first, before, *u, rows@, i as int, words@, record);
                    assert(words@.drop_last() =~= had);
                    lemma_one_came(first, before, *u, rows@, words@);
                }
                i += 1;
            }
        }
    }

    /// **Record `record` goes out without a batched request**: it names no unit, and the units
    /// only count it.
    pub fn launch_reads(&mut self, record: u64)
        requires
            old(self).inv() && old(self).before_record(record),
        ensures
            final(self).inv() && units_stand(old(self).units(), final(self).units(), -1)
                && same_states(old(self).units(), final(self).units()),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> b.launched()
                == record && b.ended() == a.ended() && b.request_slots() == a.request_slots()
                && forall|q: int|
                0 <= q < a.request_slots() ==> #[trigger] b.is_allocated(q) == a.is_allocated(q),
    {
        let ghost was = self.units;
        if let Some(u) = &mut self.units {
            u.record_without_state(record);
        }
        proof {
            if let (Some(a), Some(b)) = (was, self.units()) {
                lemma_allocation_kept(a, b, -1);
            }
        }
    }

    /// **Record `record` goes out, and of its rows not every step may count.** `rows`: the request
    /// slot of each row; `ends`: its steps; `reads` gets what each row reads. What its steps write
    /// says [`StateUnits::unjudged_step_units`].
    pub fn note_proposed_launch(
        &mut self,
        record: u64,
        rows: &[usize],
        ends: &Ragged<u64>,
        reads: &mut Vec<StateReadUnit>,
    )
        requires
            old(self).inv() && old(self).before_record(record),
            forall|i: int|
                0 <= i < rows@.len() ==> old(self).allocated(#[trigger] rows@[i] as int) && old(
                    self,
                ).unjudged(rows@[i] as int) == 0,
            forall|i: int, j: int|
                0 <= i < j < rows@.len() ==> #[trigger] rows@[i] != #[trigger] rows@[j],
            old(self).units() matches Some(u) ==> {
                &&& rows@.len() > 0 && ends@.len() == rows@.len() && step_count_of_first(
                    *ends,
                    rows@.len() as int,
                ) <= u.free_unit_count()
                &&& forall|i: int|
                    0 <= i < ends@.len() ==> 1 <= (#[trigger] ends@[i]).len() <= u.most()
            },
        ensures
            final(self).inv() && final(self).units() is Some == old(self).units() is Some,
            old(self).units() is Some ==> final(reads)@.len() == rows@.len() && steps_went(
                old(self).units()->0,
                final(self).units()->0,
                rows@,
                *ends,
                final(reads)@,
                record,
            ),
            old(self).units() is Some ==> step_states_came(
                old(self).units()->0,
                final(self).units()->0,
                rows@,
                rows@.len() as int,
            ),
    {
        reads.clear();
        if let Some(u) = &mut self.units {
            let ghost first = *u;
            let mut i: usize = 0;
            proof {
                lemma_none_went(first, rows@, *ends, reads@, record);
                reveal(step_states_came);
            }
            while i < rows.len()
                invariant
                    i <= rows@.len() && first.inv() && first.launched() < record && ends@.len()
                        == rows@.len() && step_count_of_first(*ends, rows@.len() as int)
                        <= first.free_unit_count(),
                    forall|x: int|
                        0 <= x < rows@.len() ==> #[trigger] rows@[x] < first.request_slots()
                            && first.is_allocated(rows@[x] as int) && first.unjudged_step_count(
                            rows@[x] as int,
                        ) == 0,
                    forall|x: int, y: int|
                        0 <= x < y < rows@.len() ==> #[trigger] rows@[x] != #[trigger] rows@[y],
                    forall|x: int|
                        0 <= x < ends@.len() ==> 1 <= (#[trigger] ends@[x]).len() <= first.most(),
                    step_states_came(first, *u, rows@, i as int),
                    reads@.len() == i && steps_went(first, *u, rows@, *ends, reads@, record)
                        && u.free_unit_count() + step_count_of_first(*ends, i as int)
                        == first.free_unit_count(),
                decreases rows@.len() - i,
            {
                let ghost before = *u;
                let ghost had = reads@;
                proof {
                    lemma_steps_in(*ends, i + 1, rows@.len() as int);
                    lemma_may_go(first, before, rows@, *ends, had, record);
                }
                let w = u.launch_proposed_steps(rows[i], ends.row(i), record);
                reads.push(w);
                proof {
                    assert(reads@.drop_last() =~= had);
                    lemma_one_waits(first, before, *u, rows@, *ends, reads@, record);
                    lemma_one_step_came(first, before, *u, rows@, i as int);
                }
                i += 1;
            }
            proof {
                reveal(steps_went);
            }
        }
    }

    /// **Record `record` is over, and with it every earlier one**: what waited for them is free.
    pub fn finish(&mut self, record: u64)
        requires
            old(self).inv() && (old(self).units() matches Some(u) ==> u.ended() <= record
                <= u.launched()),
        ensures
            final(self).inv() && units_stand(old(self).units(), final(self).units(), -1)
                && same_states(old(self).units(), final(self).units()),
            // What this record was the last to use is free, and no unit holds another state.
            (old(self).units(), final(self).units()) matches (Some(a), Some(b))
                ==> b.free_unit_count() >= a.free_unit_count() && b.same_unit_states(a) && b.ended()
                == record && b.launched() == a.launched() && b.request_slots() == a.request_slots()
                && forall|q: int|
                0 <= q < a.request_slots() ==> #[trigger] b.is_allocated(q) == a.is_allocated(q),
    {
        let ghost was = self.units;
        if let Some(u) = &mut self.units {
            u.finish_invocations_in_units(record);
        }
        proof {
            if let (Some(a), Some(b)) = (was, self.units()) {
                lemma_allocation_kept(a, b, -1);
            }
        }
    }

    /// **Record `record`, the last one launched, left a state in the middle of a batched request
    /// for each of `ways`**: the request slot, and the step after which the state is. Each has a
    /// unit from the stock, the next one for the first of them, and is offered from now on
    /// ([`RecurrentStatePool::leave`]). Does nothing where the model keeps no recurrent states.
    pub fn leave_states(&mut self, ways: &[(usize, u64)], record: u64)
        requires
            old(self).inv(),
            old(self).units() matches Some(u) ==> u.launched() == record && u.ended() < record,
            forall|i: int|
                0 <= i < ways@.len() ==> old(self).allocated((#[trigger] ways@[i]).0 as int),
            old(self).units() matches Some(u) ==> ways@.len() <= u.free_unit_count() && forall|
                i: int,
            |
                0 <= i < ways@.len() ==> all_steps_count(u, #[trigger] ways@[i]),
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv() && final(self).units() is Some == old(self).units() is Some,
            old(self).units() is Some ==> states_after_leaving(
                old(self).units()->0,
                final(self).units()->0,
                ways@,
                ways@.len() as int,
                record,
            ),
    {
        let ghost was = self.units;
        if let Some(u) = &mut self.units {
            let ghost first = *u;
            let mut i: usize = 0;
            proof {
                lemma_none_left(first, ways@, record);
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
            proof {
                reveal(states_after_leaving);
                lemma_same_slots(was, Some(*u), -1);
            }
        }
        proof {
            lemma_same_slots(was, self.units(), -1);
        }
    }

    // ------------------------------------------------------------ Verdicts
    /// **The first `m` steps of the row of request slot `q` count, and no more**: it goes on from
    /// the state after the last of them. Those of the other steps go, each when its last record is
    /// over.
    pub fn accept_steps_state(&mut self, q: usize, m: usize)
        requires
            old(self).inv() && old(self).allocated(q as int),
            old(self).units() is Some ==> 1 <= m <= old(self).unjudged(q as int),
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv() && units_stand(old(self).units(), final(self).units(), q as int)
                && same_states(old(self).units(), final(self).units()) && final(self).unjudged(
                q as int,
            ) == 0,
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> judged_now(
                a,
                b,
                q as int,
                m as int,
            ) && b.is_allocated(q as int) && b.launched() == a.launched() && b.ended() == a.ended(),
    {
        let ghost was = self.units;
        if let Some(u) = &mut self.units {
            u.judged(q, m);
        }
        proof {
            reveal(judged_now);
            lemma_same_slots(was, self.units(), q as int);
        }
    }

    // ------------------------------------------------------------ Kept states
    /// **The request of request slot `q` goes on from the state after step `step`**, as it does
    /// from the pages before it. `false`: the prefix cache does not hold that state, and nothing
    /// changed. Does nothing for a model without states.
    pub fn begin_state(&mut self, q: usize, step: u64) -> (ok: bool)
        requires
            old(self).inv() && old(self).allocated(q as int),
            old(self).units() matches Some(u) ==> u.prior_step(q as int) is None,
            old(self).unjudged(q as int) == 0,
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv(),
            units_stand(old(self).units(), final(self).units(), q as int) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            final(self).unjudged(q as int) == 0 && final(self).allocated(q as int),
            ok == (old(self).units() matches Some(u) ==> u.claimed(step as nat)),
            ok ==> (final(self).units() matches Some(u) ==> u.prior_step(q as int) == Some(
                step as nat,
            ) && u.last(q as int) == old(self).units()->0.last(q as int)),
            !ok ==> *final(self) == *old(self),
            ok ==> (final(self).units() matches Some(u) ==> old(self).units()->0.rested(step as nat)
                ==> u.at(u.next_unit_words(q as int).read_unit as int).used <= u.ended()),
    {
        let ghost was = self.units;
        let ok = match &mut self.units {
            Some(u) => u.resume_from_state(q, step),
            None => true,
        };
        proof {
            reveal(RecurrentStatePool::unchanged_except);
            lemma_same_slots(was, self.units(), q as int);
        }
        ok
    }

    /// **The state of request slot `q`, which is the one after step `step`, stays for others**, and
    /// the request slot's next record writes another unit. Returns the unit that the state stays
    /// in, for [`StateUnits::state_rests_at`] and [`StateUnits::withdraw_offered_state_in`].
    /// `None`, and nothing changed: the model keeps no states, the state is from the middle of a
    /// batched request, or there is no room ([`StateUnits::state_places`]).
    pub fn offer_slot_state(&mut self, q: usize, step: u64) -> (u: Option<usize>)
        requires
            old(self).inv() && old(self).allocated(q as int),
            old(self).units() matches Some(u) ==> u.prior_step(q as int) == Some(step as nat)
                && u.next_unit_words(q as int).read_unit == u.next_unit_words(q as int).write_unit,
            old(self).unjudged(q as int) == 0,
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv(),
            units_stand(old(self).units(), final(self).units(), q as int) && final(self).unjudged(
                q as int,
            ) == 0 && final(self).allocated(q as int),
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
        let ghost was = self.units;
        let unit = match &mut self.units {
            Some(u) => u.offer_last_state(q, step),
            None => None,
        };
        proof {
            reveal(unclaimed_state_offered);
            reveal(RecurrentStatePool::unchanged_except);
            lemma_same_slots(was, self.units(), q as int);
        }
        unit
    }

    /// **The state after step `step` is the prefix cache's**, if it is offered: it stays when the
    /// request slot that left it ends.
    pub fn claim_state(&mut self, step: u64)
        requires
            old(self).inv(),
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv(),
            units_stand(old(self).units(), final(self).units(), -1),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> claimed_now(
                a,
                b,
                step as nat,
            ),
    {
        let ghost was = self.units;
        if let Some(u) = &mut self.units {
            u.claim_state_for_cache(step);
        }
        proof {
            reveal(claimed_now);
            lemma_same_slots(was, self.units(), -1);
        }
    }

    /// **The state after step `step` is no longer offered**: the prefix cache let it go. Its unit
    /// is free once nobody still has to read it.
    pub fn withdraw_offered_state(&mut self, step: u64)
        requires
            old(self).inv(),
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv(),
            units_stand(old(self).units(), final(self).units(), -1),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> let_go_now(
                a,
                b,
                step as nat,
            ),
    {
        let ghost was = self.units;
        if let Some(u) = &mut self.units {
            u.withdraw_state(step);
        }
        proof {
            reveal(let_go_now);
            lemma_same_slots(was, self.units(), -1);
        }
    }

    /// The same for the one recurrent state after step `step` that stays in unit `unit`
    /// ([`RecurrentStatePool::withdraw_state_in_unit`]), in one lookup. `false`: none is there, and
    /// nothing changed.
    pub fn withdraw_offered_state_in(&mut self, step: u64, unit: usize) -> (there: bool)
        requires
            old(self).inv(),
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv(),
            units_stand(old(self).units(), final(self).units(), -1),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> b.fewer_of(
                a,
                step as nat,
            ),
            !there ==> *final(self) == *old(self),
    {
        let ghost was = self.units;
        let there = match &mut self.units {
            Some(u) => u.withdraw_state_in_unit(step, unit),
            None => false,
        };
        proof {
            lemma_same_slots(was, self.units(), -1);
        }
        there
    }

    /// **The states after the pages `gone` go too**: the units no longer hold them for the cache.
    /// Does nothing where the model keeps none.
    pub fn release_states_of_evicted(
        &mut self,
        gone: &[EvictedPage],
        Ghost(a): Ghost<CachedPages>,
        Ghost(b): Ghost<CachedPages>,
    )
        requires
            old(self).inv() && left(a, b, gone@),
            old(self).units() matches Some(u) ==> states_right(u, a),
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv(),
            units_stand(old(self).units(), final(self).units(), -1),
            final(self).units() matches Some(u) ==> states_right(u, b) && forall|p: int| #[trigger]
                a.contains_key(p) && !b.contains_key(p) ==> (a[p].state_step matches Some(s)
                    ==> !u.offers(s)),
    {
        let ghost was = self.units;
        if let Some(u) = &mut self.units {
            release_evicted_states(u, gone, Ghost(a), Ghost(b));
        }
        proof {
            lemma_same_slots(was, self.units(), -1);
        }
    }

    /// The recurrent state after the older step `end` comes into request slot `q`'s own unit, by a
    /// copy ([`RecurrentStatePool::restore_state`]). Returns the unit. `None`: the model keeps no
    /// recurrent states.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    pub fn restore_state(&mut self, q: usize, end: u64) -> (u: Option<usize>)
        requires
            old(self).inv() && old(self).allocated(q as int) && old(self).unjudged(q as int) == 0,
            old(self).units() matches Some(u) ==> u.prior_step(q as int) is None
                || u.next_unit_words(q as int).read_unit != u.next_unit_words(q as int).write_unit,
        ensures
            same_slots(old(self).units(), final(self).units()),
            final(self).inv(),
            u is Some == old(self).units() is Some && final(self).units() is Some == old(
                self,
            ).units() is Some && final(self).unjudged(q as int) == 0 && final(self).allocated(
                q as int,
            ),
            u is None ==> *final(self) == *old(self),
            (old(self).units(), final(self).units(), u) matches (Some(a), Some(b), Some(u))
                ==> state_restored_into_unit(a, b, q as int, end as nat, u as int) && b.launched()
                == a.launched() && b.ended() == a.ended(),
    {
        let ghost was = self.units;
        let u = match &mut self.units {
            Some(u) => Some(u.restore_state(q, end)),
            None => None,
        };
        proof {
            lemma_same_slots(was, self.units(), q as int);
        }
        u
    }

    /// **A call that names one request slot leaves the steps of every other one as they were**,
    /// judged or not.
    pub proof fn lemma_unjudged_steps(self, was: StateUnits, q: int)
        requires
            units_stand(was.units(), self.units(), q),
        ensures
            forall|x: int|
                x != q && (was.units() matches Some(u) ==> 0 <= x < u.request_slots())
                    ==> #[trigger] self.unjudged(x) == was.unjudged(x),
    {
        reveal(RecurrentStatePool::unchanged_except);
        assert forall|x: int|
            x != q && (was.units() matches Some(u) ==> 0 <= x
                < u.request_slots()) implies #[trigger] self.unjudged(x) == was.unjudged(x) by {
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
