//! **The recurrent states of the request slots are those of their steps**
//! (`RequestSlotPages::tied`). The unit that a request slot goes on from has the state after its
//! last step. If steps of its last batched request wait for a verdict, it has the state of the step
//! before them, and the states that they left are each in a unit of their own. The units say which
//! step number each of them holds (`coral_memory_pools::units`), and the request slot's chain says
//! which steps the request ran. So the session only has to know that nothing waits at a request
//! slot, and then knows what the next batched request reads (`RequestSlotPages::lemma_state_step`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::states_seen::{lemma_stamps_twice, stamps_rise};
#[cfg(verus_keep_ghost)]
use super::state_units::lemma_units_still_match;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    request_slots::{
        proposed_steps::{judged_now, batched_request_waits, step_waits, steps_went},
        states::unclaimed_state_offered,
        lemma_same_slots_facts, same_slots, units_stand,
    },
    units::RecurrentStatePool,
};
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;

verus! {

/// Two such moves of request slot `q`, one after the other.
pub(super) proof fn lemma_units_twice(
    a: Option<RecurrentStatePool>,
    b: Option<RecurrentStatePool>,
    c: Option<RecurrentStatePool>,
    q: int,
)
    requires
        units_stand(a, b, q) && units_stand(b, c, q),
    ensures
        units_stand(a, c, q),
{
    if let (Some(x), Some(y), Some(z)) = (a, b, c) {
        reveal(RecurrentStatePool::unchanged_except);
        reveal(RecurrentStatePool::no_state_new);
        assert forall|t: int|
            0 <= t < x.request_slots() && t != q implies #[trigger] z.slot_unchanged(x, t) by {
            assert(y.slot_unchanged(x, t) && z.slot_unchanged(y, t));
            reveal(RecurrentStatePool::same_unjudged_units);
            assert forall|j: int|
                0 <= j < x.unjudged_step_count(t) implies #[trigger] z.same_unjudged_unit(
                x,
                t,
                j,
            ) by {
                assert(y.same_unjudged_unit(x, t, j) && z.same_unjudged_unit(y, t, j));
            }
        }
        assert forall|u: int| 0 <= u < x.units() implies #[trigger] x.at(u).used <= z.at(
            u,
        ).used by {
            assert(x.at(u).used <= y.at(u).used && y.at(u).used <= z.at(u).used);
        }
    }
}

impl RequestSlotPages {
    /// How many of the steps `c` of request slot `q` wait for a verdict with a state: none, or all
    /// that are not judged.
    pub(super) open spec fn waiting_steps(self, q: int, c: Seq<StepId>) -> int {
        match self.units() {
            Some(u) => if u.unjudged_step_count(q) == 0 {
                0
            } else {
                c.len() - self.good@[q]
            },
            None => 0,
        }
    }

    /// **The states of request slot `q` are those of the steps `c`.** The last of these, all that
    /// are not judged, may wait for a verdict, with a state after each of them or after the last
    /// alone, each in a unit of its own ([`covers`]). The unit that the request slot goes on from
    /// has the state after the step before them, or none if there is no such step.
    ///
    /// Where the request slots follow rounds, the steps of the pages say nothing of the state: the
    /// unit has the state of the last round, and none waits.
    pub(super) open spec fn tied_to(self, q: int, c: Seq<StepId>) -> bool {
        self.units() matches Some(u) ==> (self.stores.request_slot_holders()[q] is Some
            ==> if self.by_round {
            u.unjudged_step_count(q) == 0 && u.prior_step(q) == self.last_round(q)
        } else {
            let n = u.unjudged_step_count(q) as int;
            let k = self.waiting_steps(q, c);
            &&& covers(n, k) && 0 <= k <= c.len() && u.prior_step(q) == if c.len() == k {
                None::<nat>
            } else {
                Some(c[c.len() - k - 1].0)
            }
            &&& forall|j: int|
                0 <= j < n ==> u.state_in(#[trigger] u.unjudged_unit(q, j) as int) == Some(
                    c[c.len() - k + covered(n, k, j)].0,
                )
        })
    }

    /// The states are those of the request slot's steps, unless something that a copy brings is
    /// still missing: then the unit says nothing of them.
    pub(super) open spec fn tied(self, q: int) -> bool {
        self.ran@[q].bare || self.tied_to(q, self.chains@[q])
    }

    /// This is true at every request slot but `x`.
    #[verifier::opaque]
    pub(super) open spec fn tied_but(self, x: int) -> bool {
        forall|q: int|
            0 <= q < self.stores.request_slot_holders().len() && q != x ==> #[trigger] self.tied(q)
    }

    /// **No unit holds a state that it did not hold before**, and none forgets the last record that
    /// used it. This is true of every call but a launch. So the caller that tells the session's
    /// store of the states goes on with what it had (`states::lemma_states_stay`).
    // verus-lint: allow(no-new-open-spec): the units there or not there
    pub open spec fn adds_no_state(self, was: RequestSlotPages) -> bool {
        match (was.units(), self.units()) {
            (Some(a), Some(b)) => b.no_state_new(a, -1) && b.units() == a.units() && stamps_rise(
                a,
                b,
            ),
            (None, None) => true,
            _ => false,
        }
    }

    /// It holds if nothing moved.
    pub proof fn lemma_no_state_itself(self)
        ensures
            self.adds_no_state(self),
    {
        reveal(RecurrentStatePool::no_state_new);
        reveal(stamps_rise);
    }

    /// It holds if the units stand as they did.
    pub proof fn lemma_no_state_stands(self, was: RequestSlotPages, q: int)
        requires
            units_stand(was.units(), self.units(), q),
        ensures
            self.adds_no_state(was),
    {
        reveal(RecurrentStatePool::unchanged_except);
        reveal(stamps_rise);
    }

    /// Two such calls, one after the other.
    pub proof fn lemma_no_state_twice(a: RequestSlotPages, b: RequestSlotPages, c: RequestSlotPages)
        requires
            b.adds_no_state(a) && c.adds_no_state(b),
        ensures
            c.adds_no_state(a),
    {
        reveal(RecurrentStatePool::no_state_new);
        if let (Some(x), Some(y), Some(z)) = (a.units(), b.units(), c.units()) {
            lemma_stamps_twice(x, y, z);
        }
    }

    /// **What the next batched request of request slot `q` reads is the state after its last
    /// step**, if none of its steps waits for a verdict.
    pub proof fn lemma_state_step(self, q: int)
        requires
            self.inv() && 0 <= q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q] is Some && self.state_units().unjudged(q)
                == 0 && !self.moved(q) && !self.follows_rounds(),
        ensures
            self.units() matches Some(u) ==> u.prior_step(q) == if self.chain(q).len() == 0 {
                None::<nat>
            } else {
                Some(self.chain(q).last().0)
            },
    {
        reveal(RequestSlotPages::tied_but);
        assert(self.tied(q));
    }

    /// Whether the model keeps states.
    pub fn keeps_states(&self) -> (b: bool)
        ensures
            b == self.units() is Some,
    {
        self.units.keeps_states()
    }

    /// How many units there are, including the empty one.
    pub fn unit_count(&self) -> (n: usize)
        requires
            self.inv() && self.units() is Some,
        ensures
            n == self.units()->0.units(),
    {
        proof {
            self.lemma_parts();
        }
        self.units.unit_count()
    }

    /// The words of the next record of request slot `q`, before it goes
    /// (`RequestSlotPages::launch`).
    pub fn read_next_unit_words(&self, q: usize) -> (w: UnitWords)
        requires
            self.inv() && self.units() is Some && q < self.stores().request_slot_holders().len()
                && self.stores().request_slot_holders()[q as int] is Some,
        ensures
            w == self.units()->0.next_unit_words(q as int),
    {
        proof {
            self.lemma_units_ready();
        }
        self.units.read_next_unit_words(q)
    }

    /// **Keeps the state after the last step of request slot `q`**, so that a request may begin
    /// after it: the request slot's next record writes into another unit. Returns the unit that the
    /// state stays in. `None`, and nothing changed: the request slot has run nothing, a step of it
    /// waits for a verdict, the state is kept already, or no unit is free except those that empty
    /// request slots need. Nor is one kept where the request slots follow rounds, since no request
    /// may begin after a round of another one.
    pub fn keep_state(&mut self, q: usize) -> (u: Option<usize>)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).same_sizes(*old(self)) && final(self).log() == old(
                self,
            ).log() && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders(),
            final(self).stores().last_invocations() == old(self).stores().last_invocations()
                && final(self).stores().marks() == old(self).stores().marks()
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
            final(self).adds_no_state(*old(self)) && final(self).keeps_cache(*old(self)),
            u is None ==> *final(self) == *old(self),
            u is Some ==> q < old(self).stores().request_slot_holders().len() && old(self).chain(
                q as int,
            ).len() > 0 && final(self).units() is Some && final(self).units()->0.offers(
                old(self).chain(q as int).last().0,
            ),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        if self.by_round || !self.keeps_states() || !self.is_assigned(q) {
            return None;
        }
        let r = self.ran[q];
        assert(self.ran_right(r, q as int));
        if r.steps == 0 || r.waits > 0 || r.moved {
            return None;
        }
        let w = self.read_next_unit_words(q);
        if w.read_unit != w.write_unit {
            return None;
        }
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        proof {
            self.lemma_state_step(q as int);
        }
        let unit = self.units.offer_slot_state(q, r.last);
        proof {
            if unit is Some {
                was.stores.lemma_itself_but(-1);
                self.lemma_kept(was, q as int, r.last as nat);
            }
        }
        unit
    }

    /// Afterwards everything is as it was, except for the units.
    proof fn lemma_kept(self, was: RequestSlotPages, q: int, step: nat)
        requires
            was.inv() && self == (RequestSlotPages { units: self.units, ..was }) && 0 <= q
                < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is Some && !was.ran@[q].moved
                && !was.by_round,
            self.stores.inv() && self.stores.unchanged_except(was.stores, -1)
                && self.stores.request_slot_holders() == was.stores.request_slot_holders()
                && self.stores.marks() == was.stores.marks(),
            forall|e: int|
                0 <= e < was.stores.count() ==> #[trigger] self.stores.store(e) == was.stores.store(
                    e,
                ),
            units_stand(was.units(), self.units(), q) && self.state_units().unjudged(q) == 0
                && was.state_units().unjudged(q) == 0 && same_slots(was.units(), self.units()),
            was.units() is Some && self.units() is Some && was.units()->0.prior_step(q) == Some(
                step,
            ) && unclaimed_state_offered(was.units()->0, self.units()->0, q, step),
        ensures
            self.inv() && self.same_sizes(was) && self.adds_no_state(was) && self.keeps_cache(was)
                && self.units()->0.offers(step),
    {
        reveal(Stores::slots_unchanged_except);
        reveal(unclaimed_state_offered);
        assert(was.transfers_right(was.transfers@[q], q));
        was.lemma_units_ready();
        lemma_same_slots_facts(was.units(), self.units());
        lemma_units_still_match(self.stores, was.units(), self.units());
        crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
        self.lemma_same_sizes(was, -1, q);
        self.lemma_unjudged_kept(was, q);
        lemma_same_cached(was.stores, self.stores);
        assert(claims_stay(was.units(), self.units())) by {
            reveal(claims_stay);
        }
        self.lemma_keeps_by_log(was);
        self.numbers.lemma_same_lists(was.stores, self.stores);
        self.lemma_ties_stay(was, q);
        self.lemma_rounds_stay(was, -1);
        self.lemma_stamps_stay(was);
        self.lemma_only_copies_after_move(was, -1);
        assert(was.tied(q)) by {
            reveal(RequestSlotPages::tied_but);
        }
        self.lemma_ties_all(q);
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

    // ---------------------------------------------------------------- What each call shows
    /// Empty request slots have no states to tie.
    pub(super) proof fn lemma_nobody_tied(self)
        requires
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len()
                    ==> #[trigger] self.stores.request_slot_holders()[q] is None,
        ensures
            self.tied_but(-1),
    {
        reveal(RequestSlotPages::tied_but);
    }

    /// If it is also true at request slot `q`, it is true at all of them.
    pub(super) proof fn lemma_ties_all(self, q: int)
        requires
            self.tied_but(q) && (0 <= q < self.stores.request_slot_holders().len() ==> self.tied(
                q,
            )),
        ensures
            self.tied_but(-1),
    {
        reveal(RequestSlotPages::tied_but);
    }

    /// It stays true at a request slot whose unit and steps did not move.
    pub(super) proof fn lemma_tie_stays(self, was: RequestSlotPages, q: int)
        requires
            units_match_slots(was.stores, was.units()) && self.state_units().inv(),
            was.stores.inv() && self.stores.inv() && was.tied(q) && self.chains@[q]
                == was.chains@[q] && self.ran@[q].bare == was.ran@[q].bare,
            0 <= q < was.stores.request_slot_holders().len()
                == self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[q] is Some
                == was.stores.request_slot_holders()[q] is Some,
            (was.units(), self.units()) matches (Some(a), Some(b)) ==> b.slot_unchanged(a, q),
            was.units() is Some == self.units() is Some && (self.good@[q] == was.good@[q]
                || was.state_units().unjudged(q) == 0),
            self.by_round == was.by_round && self.rounds@[q] == was.rounds@[q],
        ensures
            self.tied(q),
    {
        if let (Some(a), Some(b)) = (was.units(), self.units()) {
            if was.stores.request_slot_holders()[q] is Some && !was.ran@[q].bare {
                was.stores.lemma_records();
                crate::request_cells::state_units::lemma_units_match_facts(was.stores, was.units());
                self.stores.lemma_records();
                let (n, c) = (a.unjudged_step_count(q) as int, self.chains@[q]);
                let k = was.waiting_steps(q, c);
                assert(b.unjudged_step_count(q) == a.unjudged_step_count(q) && self.waiting_steps(
                    q,
                    c,
                ) == k);
                assert forall|j: int| 0 <= j < n implies b.state_in(
                    #[trigger] b.unjudged_unit(q, j) as int,
                ) == Some(c[c.len() - k + covered(n, k, j)].0) by {
                    reveal(RecurrentStatePool::same_unjudged_units);
                    assert(b.same_unjudged_unit(a, q, j));
                    a.lemma_spares_apart(q, j, q);
                    b.lemma_spares_apart(q, j, q);
                    assert(a.state_in(a.unjudged_unit(q, j) as int) == Some(
                        c[c.len() - k + covered(n, k, j)].0,
                    ));
                }
            }
        }
    }

    /// **What every call but a launch shows of the request slots other than `q`**, and of all
    /// states.
    pub(super) proof fn lemma_ties_stay(self, was: RequestSlotPages, q: int)
        requires
            units_match_slots(was.stores, was.units()) && self.state_units().inv(),
            was.stores.inv() && self.stores.inv() && (was.tied_but(-1) || was.tied_but(q)),
            was.units() == self.units() || units_stand(was.units(), self.units(), q),
            self.stores.request_slot_holders().len() == was.stores.request_slot_holders().len(),
            forall|x: int|
                0 <= x < was.stores.request_slot_holders().len() && x != q ==> (
                #[trigger] self.stores.request_slot_holders()[x] is Some) == (
                was.stores.request_slot_holders()[x] is Some) && self.chains@[x] == was.chains@[x]
                    && self.ran@[x].bare == was.ran@[x].bare && (self.good@[x] == was.good@[x]
                    || was.state_units().unjudged(x) == 0) && self.rounds@[x] == was.rounds@[x],
            self.by_round == was.by_round,
        ensures
            (0 <= q < was.stores.request_slot_holders().len() ==> (
            self.stores.request_slot_holders()[q] is Some) == (
            was.stores.request_slot_holders()[q] is Some)) && self.stores.last_invocations()
                == was.stores.last_invocations() && (was.units() == self.units() || same_slots(
                was.units(),
                self.units(),
            )) ==> units_match_slots(self.stores, self.units()),
            self.tied_but(q) && self.adds_no_state(was),
            was.rounds_right() && self.rounds_kept(was, q) ==> self.rounds_right(),
    {
        if (0 <= q < was.stores.request_slot_holders().len() ==> (
        self.stores.request_slot_holders()[q] is Some) == (
        was.stores.request_slot_holders()[q] is Some)) && self.stores.last_invocations()
            == was.stores.last_invocations() && (was.units() == self.units() || same_slots(
            was.units(),
            self.units(),
        )) {
            crate::request_cells::state_units::lemma_units_by_holders(
                (was.stores, was.units()),
                (self.stores, self.units()),
            );
        }
        if was.rounds_right() && self.rounds_kept(was, q) {
            self.lemma_rounds_stay(was, q);
        }
        reveal(RequestSlotPages::tied_but);
        reveal(RecurrentStatePool::unchanged_except);
        was.stores.lemma_records();
        crate::request_cells::state_units::lemma_units_match_facts(was.stores, was.units());
        if was.units() == self.units() {
            self.lemma_no_state_same(was);
        } else {
            self.lemma_no_state_stands(was, q);
        }
        assert forall|x: int|
            0 <= x < self.stores.request_slot_holders().len() && x
                != q implies #[trigger] self.tied(x) by {
            assert(was.tied(x));
            assert(self.stores.request_slot_holders()[x] is Some
                == was.stores.request_slot_holders()[x] is Some);
            if let (Some(a), Some(b)) = (was.units(), self.units()) {
                assert(b.slot_unchanged(a, x)) by {
                    if a == b {
                        reveal(RecurrentStatePool::same_unjudged_units);
                    }
                }
            }
            self.lemma_tie_stays(was, x);
        }
    }

    proof fn lemma_no_state_same(self, was: RequestSlotPages)
        requires
            was.units() == self.units(),
        ensures
            self.adds_no_state(was),
    {
        reveal(RecurrentStatePool::no_state_new);
        reveal(stamps_rise);
    }

    /// Batched request `s` is the one of request slot `q`, or there is none.
    proof fn lemma_one_batched_request(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        record: u64,
        q: int,
    ) -> (s: int)
        requires
            now.launched_from(self, requests, record) && 0 <= q
                < self.stores.request_slot_holders().len(),
        ensures
            0 <= s < requests.len() ==> requests[s].request_slot == q && now.chains@[q]
                == self.chains@[q] + requests[s].new,
            !(0 <= s < requests.len()) ==> now.chains@[q] == self.chains@[q] && forall|k: int|
                0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q,
    {
        reveal(RequestSlotPages::launched_from);
        reveal(RequestSlotPages::request_slots_updated);
        if exists|k: int| 0 <= k < requests.len() && (#[trigger] requests[k]).request_slot == q {
            let k = choose|k: int|
                0 <= k < requests.len() && (#[trigger] requests[k]).request_slot == q;
            assert(now.chain(requests[k].request_slot) == self.chain(requests[k].request_slot)
                + requests[k].new);
            k
        } else {
            assert(now.chain(q) == self.chain(q));
            -1
        }
    }

    /// **After a launch**: the request slot of each batched request goes on from the state after
    /// its last step.
    pub(super) proof fn lemma_ties_went(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        units: Seq<(usize, u64)>,
        words: Seq<UnitWords>,
        record: u64,
    )
        requires
            self.inv() && now.stores.inv() && now.launched_from(self, requests, record),
            now.units() is Some == self.units() is Some && units.len() == requests.len(),
            self.units() is Some ==> units_went(
                self.units()->0,
                now.units()->0,
                units,
                units.len() as int,
                words,
                record,
            ),
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot == units[s].0 && requests[s].new.len() > 0
                    && requests[s].new.last().0 == units[s].1,
            // Where the request slots follow rounds, each batched request's is its last step.
            now.rounds_went(self, requests),
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.ran@[q] == self.ran@[q],
        ensures
            now.tied_but(-1),
    {
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::launched_from);
        reveal(RequestSlotPages::request_slots_updated);
        reveal(RequestSlotPages::tied_but);
        self.lemma_rounds_len();
        self.stores.lemma_records();
        self.lemma_units_ready();
        assert forall|q: int|
            0 <= q < now.stores.request_slot_holders().len() implies #[trigger] now.tied(q) by {
            assert(self.tied(q));
            let s = self.lemma_one_batched_request(now, requests, record, q);
            if let (Some(a), Some(b)) = (self.units(), now.units()) {
                reveal(units_went);
                if 0 <= s < requests.len() {
                    assert(self.has_room(requests[s]) && a.is_allocated(q) && units[s].0 == q);
                    assert(b.prior_step(units[s].0 as int) == Some(units[s].1 as nat));
                    assert(q < self.stores.request_slot_holders().len() == a.request_slots());
                    assert(b.is_allocated(q) == a.is_allocated(q));
                    assert(b.unjudged_step_count(q) == a.unjudged_step_count(q)
                        && self.state_units().unjudged(q) == 0);
                    let c = now.chains@[q];
                    assert(c[c.len() - 1] == requests[s].new.last());
                } else {
                    assert forall|i: int| 0 <= i < units.len() implies (#[trigger] units[i]).0
                        != q by {
                        assert(requests[i].request_slot != q);
                    }
                    assert(b.slot_unchanged(a, q));
                    assert(now.judged_to(q) == self.judged_to(q));
                    now.lemma_tie_stays(self, q);
                }
            }
        }
    }

    /// **After a launch whose steps wait**: the request slot's own unit is as it was, and each
    /// state that the new steps left is in a unit of its own.
    pub(super) proof fn lemma_ties_wait(
        self,
        now: RequestSlotPages,
        requests: Seq<RequestSlotSteps>,
        request_slots: Seq<usize>,
        ends: Ragged<u64>,
        reads: Seq<StateReadUnit>,
        record: u64,
    )
        requires
            units_match_slots(now.stores, now.units()),
            self.inv() && now.stores.inv() && now.launched_from(self, requests, record),
            now.units() is Some == self.units() is Some && request_slots.len() == requests.len()
                && ends@.len() == requests.len(),
            self.units() is Some ==> reads.len() == requests.len() && steps_went(
                self.units()->0,
                now.units()->0,
                request_slots,
                ends,
                reads,
                record,
            ),
            forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s])
                    && requests[s].request_slot == request_slots[s] && leave_states(
                    requests[s].new,
                    ends@[s],
                ) && self.judged_to(requests[s].request_slot) == self.chain(
                    requests[s].request_slot,
                ).len(),
            now.good == self.good && now.by_round == self.by_round && !self.by_round && now.rounds@
                == self.rounds@,
            forall|q: int|
                0 <= q < self.stores.request_slot_holders().len() && (forall|k: int|
                    0 <= k < requests.len() ==> (#[trigger] requests[k]).request_slot != q)
                    ==> #[trigger] now.ran@[q] == self.ran@[q],
        ensures
            now.tied_but(-1),
    {
        reveal(leave_states);
        reveal(RequestSlotPages::has_room);
        reveal(RequestSlotPages::launched_from);
        reveal(RequestSlotPages::request_slots_updated);
        reveal(RequestSlotPages::tied_but);
        self.stores.lemma_records();
        self.lemma_units_ready();
        now.stores.lemma_records();
        crate::request_cells::state_units::lemma_units_match_facts(now.stores, now.units());
        assert forall|q: int|
            0 <= q < now.stores.request_slot_holders().len() implies #[trigger] now.tied(q) by {
            assert(self.tied(q));
            let s = self.lemma_one_batched_request(now, requests, record, q);
            if let (Some(a), Some(b)) = (self.units(), now.units()) {
                reveal(steps_went);
                if 0 <= s < requests.len() {
                    assert(self.has_room(requests[s]) && request_slots[s] == q && b.is_allocated(q)
                        == a.is_allocated(q));
                    assert(batched_request_waits(
                        a,
                        b,
                        request_slots[s] as int,
                        ends@[s],
                        reads[s],
                        record,
                    ));
                    reveal(batched_request_waits);
                    let (c, n, k) = (
                        now.chains@[q],
                        ends@[s].len() as int,
                        requests[s].new.len() as int,
                    );
                    assert(now.waiting_steps(q, c) == k);
                    assert forall|j: int| 0 <= j < n implies b.state_in(
                        #[trigger] b.unjudged_unit(q, j) as int,
                    ) == Some(c[c.len() - k + covered(n, k, j)].0) by {
                        assert(step_waits(a, b, b.unjudged_unit(q, j) as int, ends@[s][j], record));
                        b.lemma_spares_apart(q, j, q);
                        assert(c[c.len() - k + covered(n, k, j)] == requests[s].new[covered(
                            n,
                            k,
                            j,
                        )]);
                    }
                } else {
                    assert forall|i: int| 0 <= i < reads.len() implies #[trigger] request_slots[i]
                        != q by {
                        assert(requests[i].request_slot != q);
                    }
                    assert(b.slot_unchanged(a, q));
                    assert(now.judged_to(q) == self.judged_to(q));
                    now.lemma_tie_stays(self, q);
                }
            }
        }
    }

    /// **After the verdict on its states** request slot `q` goes on from the state of the last step
    /// that counts: `m.1` steps count, and the state of the last of them is the `m.0`-th that
    /// waited.
    pub(super) proof fn lemma_ties_judged(self, was: RequestSlotPages, q: int, m: (int, int))
        requires
            same_slots(was.units(), self.units()),
            was.inv() && self.stores.inv() && 0 <= q < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is Some
                && self.stores.request_slot_holders() == was.stores.request_slot_holders()
                && self.chains == was.chains,
            self == (RequestSlotPages { units: self.units, ran: self.ran, ..was }) && self.ran@
                == was.ran@.update(q, RequestProgress { waits: 0, ..was.ran@[q] }),
            units_stand(was.units(), self.units(), q),
            (was.units(), self.units()) matches (Some(a), Some(b)) ==> judged_now(a, b, q, m.0),
            self.good == was.good && 0 <= m.1 && was.good@[q] + m.1 <= was.chains@[q].len(),
            // In a model without states none waits, and there it may be that none of the steps
            // counts.
            was.units() matches Some(a) ==> 0 < m.1 && m.0 == (if a.unjudged_step_count(q) == 1 {
                1
            } else {
                m.1
            }) && (a.unjudged_step_count(q) == 1 ==> was.good@[q] + m.1 == was.chains@[q].len()),
        ensures
            self.tied_but(q) && self.adds_no_state(was) && self.tied_to(
                q,
                self.chains@[q].take(was.good@[q] + m.1),
            ),
    {
        was.lemma_units_ready();
        lemma_same_slots_facts(was.units(), self.units());
        crate::request_cells::state_units::lemma_units_still_match(
            self.stores,
            was.units(),
            self.units(),
        );
        crate::request_cells::state_units::lemma_units_match_facts(self.stores, self.units());
        self.lemma_ties_stay(was, q);
        assert(was.tied(q)) by {
            reveal(RequestSlotPages::tied_but);
        }
        was.stores.lemma_records();
        was.lemma_units_ready();
        if let (Some(a), Some(b)) = (was.units(), self.units()) {
            reveal(judged_now);
            // Steps wait at this request slot, so they ran there.
            assert(was.ran_right(was.ran@[q], q));
            assert(covers(was.state_units().unjudged(q) as int, was.chains@[q].len() - was.good@[q])
                && was.state_units().unjudged(q) == a.unjudged_step_count(q));
            let (c, n, k) = (
                was.chains@[q],
                a.unjudged_step_count(q) as int,
                was.waiting_steps(q, was.chains@[q]),
            );
            assert(k == c.len() - was.good@[q] && covered(n, k, m.0 - 1) == m.1 - 1);
            assert(a.state_in(a.unjudged_unit(q, m.0 - 1) as int) == Some(
                c[c.len() - k + covered(n, k, m.0 - 1)].0,
            ));
            assert(b.prior_step(q) == a.at(a.unjudged_unit(q, m.0 - 1) as int).state_step);
        }
    }

    /// **Control: a verdict in the middle of a piece is refused.** The piece ran `k` steps and left
    /// one state, that of the last one. A request slot that goes on after the first `m` of them
    /// from that state is not tied to its steps.
    proof fn control_a_piece_goes_on_early(self, was: RequestSlotPages, q: int, m: int)
        requires
            was.inv() && self.stores.inv() && 0 <= q < was.stores.request_slot_holders().len()
                && was.stores.request_slot_holders()[q] is Some
                && self.stores.request_slot_holders() == was.stores.request_slot_holders(),
            was.units() matches Some(a) && self.units() matches Some(b) && a.unjudged_step_count(q)
                == 1 && judged_now(a, b, q, 1) && !self.by_round,
            0 < m && was.good@[q] + m < was.chains@[q].len() && was.chains@[q][was.good@[q] + m
                - 1].0 != was.chains@[q].last().0,
        ensures
            !self.tied_to(q, was.chains@[q].take(was.good@[q] + m)),
    {
        assert(was.tied(q)) by {
            reveal(RequestSlotPages::tied_but);
        }
        was.stores.lemma_records();
        was.lemma_units_ready();
        reveal(judged_now);
        let (a, b, c) = (was.units()->0, self.units()->0, was.chains@[q]);
        assert(covers(was.state_units().unjudged(q) as int, c.len() - was.good@[q])
            && was.state_units().unjudged(q) == a.unjudged_step_count(q));
        let k = was.waiting_steps(q, c);
        // Steps wait at this request slot, so they ran there.
        assert(was.ran_right(was.ran@[q], q));
        assert(k == c.len() - was.good@[q] && covered(1, k, 0) == k - 1);
        assert(a.state_in(a.unjudged_unit(q, 0) as int) == Some(
            c[c.len() - k + covered(1, k, 0)].0,
        ));
        assert(b.prior_step(q) == Some(c.last().0));
        let d = c.take(was.good@[q] + m);
        assert(d[d.len() - 1] == c[was.good@[q] + m - 1]);
    }
}

} // verus!
